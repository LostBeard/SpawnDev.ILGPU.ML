using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// Rotary Position Embedding (RoPE) GPU kernel.
/// Applies rotation-based position encoding to query and key tensors.
/// Used by LLaMA, Mistral, gemma, GPT-J/NeoX-family and modern transformers.
///
/// Two pairing STYLES exist in the wild and produce different layouts:
/// - NeoX / split-half (LLaMA, Mistral, gemma; the default here):
///     pair = (x[i], x[i + rotaryDim/2]) for i in [0, rotaryDim/2)
/// - GPT-J / interleaved:
///     pair = (x[2i], x[2i+1]) for i in [0, rotaryDim/2)
/// Both rotate each pair by θ_i = position / base^(2i / rotaryDim):
///     x0' = x0·cos θ − x1·sin θ ; x1' = x0·sin θ + x1·cos θ
///
/// PER-CALL parameters (gemma4 needs them per LAYER - 5:1 SWA/global interleave uses
/// base 10000 on local layers and 1000000 on global layers; the graph wiring selects
/// and passes them, this kernel just honors the arguments):
/// - ropeBase: the θ base for this call (ctor value is only the default).
/// - rotaryDim: rotate only the first rotaryDim dims of each head; pass-through the
///   rest (partial rotary, e.g. GPT-NeoX 25%). Must be even; rotaryDim == headDim
///   is the usual full rotation.
/// - interleaved: pairing style (false = NeoX split-half, matching the previous
///   behavior of this kernel; its earlier doc described the interleaved form while
///   implementing split-half - the flag makes both real and the docs honest).
///
/// Key property: dot(RoPE(q,pos_q), RoPE(k,pos_k)) depends only on (pos_q − pos_k),
/// giving relative position awareness without explicit position embeddings.
/// </summary>
public class RoPEKernel : IDisposable
{
    private readonly Accelerator _accelerator;
    private readonly float _base;

    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, int, int, int, float, int, int, int,
        ArrayView1D<float, Stride1D.Dense>, int>? _ropeKernel;

    // Shared 1-element {1f} buffer bound as freq_factors when none are provided; the
    // kernel reads index i * hasFactors, so the absent case always reads this 1.0
    // (branch-free - no kernel variant, no in-kernel branching).
    private MemoryBuffer1D<float, Stride1D.Dense>? _onesBuf;

    public RoPEKernel(Accelerator accelerator, float ropeBase = 10000f)
    {
        _accelerator = accelerator;
        _base = ropeBase;
    }

    /// <summary>
    /// Apply RoPE with the constructor base, full head dim, NeoX style - the original
    /// API, behavior unchanged.
    /// input [numPositions, headDim] → output [numPositions, headDim];
    /// positions are startPosition, startPosition+1, ...
    /// </summary>
    public void Apply(
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> output,
        int numPositions, int headDim, int startPosition = 0) =>
        Apply(input, output, numPositions, headDim, startPosition,
            _base, headDim, interleaved: false);

    /// <summary>
    /// Apply RoPE with per-call base / partial rotary / pairing style (see class doc).
    /// </summary>
    public void Apply(
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> output,
        int numPositions, int headDim, int startPosition,
        float ropeBase, int rotaryDim, bool interleaved) =>
        Apply(input, output, numPositions, headDim, startPosition,
            ropeBase, rotaryDim, interleaved, rowsPerPosition: 1);

    /// <summary>
    /// Apply RoPE where each SEQUENCE position spans several consecutive [headDim] rows -
    /// the multi-head pre-transpose layout [seq, heads, headDim] passes
    /// rowsPerPosition = heads, so all of a position's heads rotate by that position's
    /// angle (sequence position = rowIndex / rowsPerPosition + startPosition).
    /// numPositions counts ROWS here (seq * heads), matching the input's row count.
    /// </summary>
    public void Apply(
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> output,
        int numPositions, int headDim, int startPosition,
        float ropeBase, int rotaryDim, bool interleaved, int rowsPerPosition) =>
        Apply(input, output, numPositions, headDim, startPosition,
            ropeBase, rotaryDim, interleaved, rowsPerPosition, freqFactors: null);

    /// <summary>
    /// Apply RoPE with optional per-pair FREQUENCY FACTORS (NTK / proportional rope):
    /// <paramref name="freqFactors"/> has rotaryDim/2 entries and the pair angle becomes
    /// θ_i = position · base^(−2i/rotaryDim) / freqFactors[i] - ggml semantics
    /// (theta_base is DIVIDED by the factor; verified verbatim against llama.cpp's rope
    /// kernels, `freq_factors[i0/2]`, 2026-06-11). gemma4 global layers carry
    /// rope_freqs.weight; sliding layers pass null (= all-ones behavior).
    /// </summary>
    public void Apply(
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> output,
        int numPositions, int headDim, int startPosition,
        float ropeBase, int rotaryDim, bool interleaved, int rowsPerPosition,
        ArrayView1D<float, Stride1D.Dense>? freqFactors) =>
        Turn(input, output, numPositions, headDim, startPosition, ropeBase, rotaryDim, interleaved, rowsPerPosition, freqFactors);

    /// <summary><see cref="Apply(ArrayView1D{float, Stride1D.Dense}, ArrayView1D{float, Stride1D.Dense}, int, int, int, float, int, bool, int, ArrayView1D{float, Stride1D.Dense}?)"/>, and the <see cref="Stretch"/> behind it where a prompt's angles come from a table:
    /// it is the same for both values of a pair, so the sines and cosines carry it. True: done; false: the caller stretches the rows.</summary>
    /// <param name="factorsStay">The factors are constants of a model: a table made with them may be used again.</param>
    internal bool Turn(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, int numPositions, int headDim, int startPosition, float ropeBase, int rotaryDim, bool interleaved, int rowsPerPosition,
        ArrayView1D<float, Stride1D.Dense>? freqFactors, float stretch = 0f, int stretchEvery = 1, bool factorsStay = false)
    {
        if (rotaryDim <= 0 || rotaryDim > headDim || (rotaryDim & 1) != 0)
            throw new ArgumentOutOfRangeException(nameof(rotaryDim),
                $"rotaryDim must be even and in (0, headDim]; got {rotaryDim} for headDim {headDim}");
        if (rowsPerPosition <= 0)
            throw new ArgumentOutOfRangeException(nameof(rowsPerPosition));
        if (freqFactors.HasValue && freqFactors.Value.Length < rotaryDim / 2)
            throw new ArgumentOutOfRangeException(nameof(freqFactors),
                $"freqFactors must have rotaryDim/2 = {rotaryDim / 2} entries; got {freqFactors.Value.Length}");

        if (_onesBuf == null)
        {
            _onesBuf = _accelerator.Allocate1D(new[] { 1f });
        }
        var ffView = freqFactors ?? _onesBuf.View;
        int hasFactors = freqFactors.HasValue ? 1 : 0;

        int positions = numPositions / rowsPerPosition;      // numPositions counts rows
        if (AnglesFirst && rowsPerPosition > 1 && positions >= AnglesFirstPositions && numPositions == positions * rowsPerPosition && _accelerator.AcceleratorType != AcceleratorType.WebGL)
        {
            bool folds = stretch > 0f && rotaryDim == headDim; var angles = AnglesOf(positions, rotaryDim, startPosition, ropeBase, freqFactors, folds ? stretch : 0f, stretchEvery, factorsStay);
            if (!TryTurnWide(input, default, output, default, angles, numPositions, 0, headDim, rotaryDim, interleaved, rowsPerPosition, 1)) ApplyTable(input, output, angles, numPositions, headDim, rotaryDim, interleaved, rowsPerPosition);
            return folds || stretch <= 0f;
        }
        // One thread per scalar output (gather, not scatter — WebGL TF compatible).
        _ropeKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D,
            ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
            int, int, int, float, int, int, int,
            ArrayView1D<float, Stride1D.Dense>, int>(RoPEImpl);
        _ropeKernel(numPositions * headDim, input, output,
            numPositions, headDim, startPosition, ropeBase, rotaryDim,
            interleaved ? 1 : 0, rowsPerPosition, ffView, hasFactors);
        return stretch <= 0f;
    }

    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, RoPEPairShape, int, ArrayView1D<float, Stride1D.Dense>>? _pairKernel;
    // The position is no field: a recorded step moves plain numbers from token to token, and on WebGPU it does not see what is in a struct (a replayed step kept the position it was recorded at, 2026-12-29).
    public struct RoPEPairShape { public int QCount, Count, D, Turned, Interleaved, QRows, KRows, HasFactors; public float Base; }

    /// <summary>A block's queries and keys in one launch (a small launch costs about 6 us on an RTX 4070 whatever it does), with the bits of two calls of <see cref="Apply(ArrayView1D{float, Stride1D.Dense}, ArrayView1D{float, Stride1D.Dense}, int, int, int, float, int, bool, int, ArrayView1D{float, Stride1D.Dense}?)"/>.
    /// WebGL, whose threads write to one place each, makes the two calls.</summary>
    public void ApplyPair(ArrayView1D<float, Stride1D.Dense> q, ArrayView1D<float, Stride1D.Dense> k, ArrayView1D<float, Stride1D.Dense> qOut, ArrayView1D<float, Stride1D.Dense> kOut, int qRows, int kRows, int headDim, int startPosition, float ropeBase, int rotaryDim, bool interleaved,
        int qRowsPerPosition, int kRowsPerPosition, ArrayView1D<float, Stride1D.Dense>? freqFactors)
        => TurnPair(q, k, qOut, kOut, qRows, kRows, headDim, startPosition, ropeBase, rotaryDim, interleaved, qRowsPerPosition, kRowsPerPosition, freqFactors);

    /// <summary>The same with the <see cref="Stretch"/> of both, as <see cref="Turn"/> has it. True: done; false: the caller stretches the rows.</summary>
    internal bool TurnPair(ArrayView1D<float, Stride1D.Dense> q, ArrayView1D<float, Stride1D.Dense> k, ArrayView1D<float, Stride1D.Dense> qOut, ArrayView1D<float, Stride1D.Dense> kOut, int qRows, int kRows, int headDim, int startPosition, float ropeBase, int rotaryDim, bool interleaved,
        int qRowsPerPosition, int kRowsPerPosition, ArrayView1D<float, Stride1D.Dense>? freqFactors, float stretch = 0f, int stretchEvery = 1, bool factorsStay = false)
    {
        if (_accelerator.AcceleratorType == AcceleratorType.WebGL)
        {
            Apply(q, qOut, qRows, headDim, startPosition, ropeBase, rotaryDim, interleaved, qRowsPerPosition, freqFactors); Apply(k, kOut, kRows, headDim, startPosition, ropeBase, rotaryDim, interleaved, kRowsPerPosition, freqFactors); return stretch <= 0f;
        }
        if (rotaryDim <= 0 || rotaryDim > headDim || (rotaryDim & 1) != 0) throw new ArgumentOutOfRangeException(nameof(rotaryDim), $"rotaryDim must be even and in (0, headDim]; got {rotaryDim} for headDim {headDim}");
        if (qRowsPerPosition <= 0 || kRowsPerPosition <= 0) throw new ArgumentOutOfRangeException(nameof(qRowsPerPosition));
        if (freqFactors.HasValue && freqFactors.Value.Length < rotaryDim / 2) throw new ArgumentOutOfRangeException(nameof(freqFactors), $"freqFactors must have rotaryDim/2 = {rotaryDim / 2} entries; got {freqFactors.Value.Length}");
        _onesBuf ??= _accelerator.Allocate1D(new[] { 1f });
        int positions = qRows / qRowsPerPosition;
        if (AnglesFirst && positions >= AnglesFirstPositions && qRows == positions * qRowsPerPosition && kRows == positions * kRowsPerPosition)
        {
            bool folds = stretch > 0f && rotaryDim == headDim; var angles = AnglesOf(positions, rotaryDim, startPosition, ropeBase, freqFactors, folds ? stretch : 0f, stretchEvery, factorsStay);
            if (TryTurnWide(q, k, qOut, kOut, angles, qRows, kRows, headDim, rotaryDim, interleaved, qRowsPerPosition, kRowsPerPosition)) return folds || stretch <= 0f;
            (_pairTableKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, RoPEPairShape>(PairTableImpl))((qRows + kRows) * headDim, q, k, qOut, kOut, angles,
                new RoPEPairShape { QCount = qRows * headDim, Count = (qRows + kRows) * headDim, D = headDim, Turned = rotaryDim, Interleaved = interleaved ? 1 : 0, QRows = qRowsPerPosition, KRows = kRowsPerPosition, HasFactors = freqFactors.HasValue ? 1 : 0, Base = ropeBase });
            return folds || stretch <= 0f;
        }
        (_pairKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, RoPEPairShape, int, ArrayView1D<float, Stride1D.Dense>>(PairImpl))(
            (qRows + kRows) * headDim, q, k, qOut, kOut, new RoPEPairShape { QCount = qRows * headDim, Count = (qRows + kRows) * headDim, D = headDim, Turned = rotaryDim, Interleaved = interleaved ? 1 : 0, QRows = qRowsPerPosition, KRows = kRowsPerPosition, HasFactors = freqFactors.HasValue ? 1 : 0, Base = ropeBase },
            startPosition, freqFactors ?? _onesBuf.View);
        return stretch <= 0f;
    }

    /// <summary>
    /// A prompt's angles in a launch of their own: every head of a position turns by the same ones, and each value of each head worked out a power, a sine and a cosine for itself (Ministral 3 3B, 256 tokens, 32 + 8 heads, RTX 4070: 3.4 of
    /// 61 ms). The same formula, so the same bits. Env GGUF_ROPE_ANGLES=0 is the A/B.
    /// </summary>
    internal static bool AnglesFirst = Environment.GetEnvironmentVariable("GGUF_ROPE_ANGLES") != "0";
    /// <summary>From how many positions on: a step of one token stays one launch. (32 until 2027-01-01: Ministral 3 3B turned queries and keys of 16 tokens in 12 us each, where an RTX 4070 launch takes 5.)</summary>
    internal const int AnglesFirstPositions = 8;
    private MemoryBuffer1D<float, Stride1D.Dense>? _angles;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, int, int, float, ArrayView1D<float, Stride1D.Dense>, int, float, int>? _anglesKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, RoPEPairShape>? _pairTableKernel;

    /// <summary>A prompt's table of angles serves all layers of a run that ask for the same one. Env GGUF_ROPE_KEEP=0 is the A/B.</summary>
    internal static bool KeepAngles = Environment.GetEnvironmentVariable("GGUF_ROPE_KEEP") != "0";
    private const int KeptTables = 4;       // a run has up to three kinds of turns: Gemma's near and far layers, Mistral 3's queries with a stretch and keys without
    private readonly MemoryBuffer1D<float, Stride1D.Dense>?[] _keptAngles = new MemoryBuffer1D<float, Stride1D.Dense>?[KeptTables]; private readonly List<MemoryBuffer1D<float, Stride1D.Dense>> _retiredAngles = new();
    private readonly (int Positions, int Turned, int Start, float Base, MemoryBuffer? Factors, long FactorsAt, float Stretch, int Every)?[] _keptKeys = new (int, int, int, float, MemoryBuffer?, long, float, int)?[KeptTables]; private int _nextTable;
    /// <summary>Tables worked out for <see cref="KeepAngles"/> (tests).</summary>
    internal long AnglesKept { get; private set; }

    private ArrayView1D<float, Stride1D.Dense> AnglesOf(int positions, int rotaryDim, int startPosition, float ropeBase, ArrayView1D<float, Stride1D.Dense>? freqFactors, float stretch, int stretchEvery, bool factorsStay)
    {
        long values = (long)positions * rotaryDim;
        // not in a step that is being recorded: its replay would work out another table behind this one's back, or none
        if (KeepAngles && (freqFactors == null || factorsStay) && !FusedAttentionKernel.UseStableCaptureSlots)
        {
            var key = (positions, rotaryDim, startPosition, ropeBase, freqFactors is { } f ? ((IContiguousArrayView)f.BaseView).Buffer : null, freqFactors is { } g ? ((IContiguousArrayView)g.BaseView).IndexInBytes : 0L, stretch, stretchEvery);
            for (int i = 0; i < KeptTables; i++) if (_keptKeys[i] == key) return _keptAngles[i]!.View;
            int at = _nextTable; _nextTable = (at + 1) % KeptTables; ref var kept = ref _keptAngles[at];
            if (kept == null || kept.Length < values) { if (kept != null) _retiredAngles.Add(kept); kept = _accelerator.Allocate1D<float>(Math.Max(values, 2 * (kept?.Length ?? 0))); }      // launches under way may still read the smaller one
            Work(kept); _keptKeys[at] = key; AnglesKept++; return kept.View;
        }
        if (_angles == null || _angles.Length < (long)positions * rotaryDim) { _angles?.Dispose(); _angles = _accelerator.Allocate1D<float>((long)positions * rotaryDim); }
        Work(_angles); return _angles.View;

        void Work(MemoryBuffer1D<float, Stride1D.Dense> table) => (_anglesKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, int, int, float, ArrayView1D<float, Stride1D.Dense>, int, float, int>(AnglesImpl))(
            positions * rotaryDim, table.View, rotaryDim, startPosition, ropeBase, freqFactors ?? _onesBuf!.View, freqFactors.HasValue ? 1 : 0, stretch, stretchEvery);
    }

    private Action<Index1D, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, int, int, int, int>? _wideKernel;
    /// <summary>A prompt's turn with four pairs a thread (CUDA). Env GGUF_ROPE_WIDE=0 is the A/B.</summary>
    internal static bool WideTurns = Environment.GetEnvironmentVariable("GGUF_ROPE_WIDE") != "0";
    /// <summary>Calls that ran on it (tests).</summary>
    internal long WideTurnCalls { get; private set; }

    /// <summary>Queries and keys (kRows = 0: one of them only) turned whole, halves apart, by a table of angles, four pairs a thread: with the bits of a thread a value; false, and nothing launched, where it does not apply.</summary>
    private bool TryTurnWide(ArrayView1D<float, Stride1D.Dense> q, ArrayView1D<float, Stride1D.Dense> k, ArrayView1D<float, Stride1D.Dense> qOut, ArrayView1D<float, Stride1D.Dense> kOut, ArrayView1D<float, Stride1D.Dense> table, int qRows, int kRows, int D, int turned, bool interleaved, int qRowsPerPosition, int kRowsPerPosition)
    {
        static bool On16(ArrayView1D<float, Stride1D.Dense> v) => (((IContiguousArrayView)v.BaseView).IndexInBytes & 15) == 0;
        if (!WideTurns || _accelerator.AcceleratorType != AcceleratorType.Cuda || interleaved || turned != D || D % 8 != 0 || !On16(q) || !On16(qOut) || !On16(table) || kRows > 0 && (!On16(k) || !On16(kOut))) return false;
        if (kRows == 0) { k = q; kOut = qOut; }
        static ArrayView<F4> Fours(ArrayView1D<float, Stride1D.Dense> v) => v.SubView(0, v.Length & ~3L).BaseView.Cast<F4>();
        _wideKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, int, int, int, int>(WideImpl);
        _wideKernel((qRows + kRows) * (D / 8), Fours(q), Fours(k), Fours(qOut), Fours(kOut), Fours(table), qRows * (D / 8), D / 8, qRowsPerPosition, kRowsPerPosition); WideTurnCalls++; return true;
    }

    private static void WideImpl(Index1D i, ArrayView<F4> q, ArrayView<F4> k, ArrayView<F4> qOut, ArrayView<F4> kOut, ArrayView<F4> table, int qCount, int half, int qRows, int kRows)
    {
        bool key = i >= qCount; int at = key ? i - qCount : i, row = at / half, lane = at - row * half, from = row * 2 * half + lane, angle = row / (key ? kRows : qRows) * 2 * half + lane;
        F4 c = table.AsAligned16()[angle], s = table.AsAligned16()[angle + half], x0, x1; if (key) { x0 = k.AsAligned16()[from]; x1 = k.AsAligned16()[from + half]; } else { x0 = q.AsAligned16()[from]; x1 = q.AsAligned16()[from + half]; }
        var first = new F4 { A = x0.A * c.A - x1.A * s.A, B = x0.B * c.B - x1.B * s.B, C = x0.C * c.C - x1.C * s.C, D = x0.D * c.D - x1.D * s.D };
        var second = new F4 { A = x0.A * s.A + x1.A * c.A, B = x0.B * s.B + x1.B * c.B, C = x0.C * s.C + x1.C * c.C, D = x0.D * s.D + x1.D * c.D };
        if (key) { kOut.AsAligned16()[from] = first; kOut.AsAligned16()[from + half] = second; } else { qOut.AsAligned16()[from] = first; qOut.AsAligned16()[from + half] = second; }
    }

    // a position's cosines, then its sines, as ApplyTable has them
    private static void AnglesImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> table, int turned, int start, float ropeBase, ArrayView1D<float, Stride1D.Dense> freqFactors, int hasFactors, float stretch, int every)
    {
        int at = i / turned, place = i - at * turned, half = turned / 2; bool sine = place >= half; int lane = sine ? place - half : place;
        float theta = (at + start) * (1f / MathF.Pow(ropeBase, 2f * lane / (float)turned)) / freqFactors[lane * hasFactors];
        table[i] = (sine ? MathF.Sin(theta) : MathF.Cos(theta)) * (1f + stretch * MathF.Log(1 + (at + start) / every));
    }

    // PairImpl with the angles from the table
    private static void PairTableImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> q, ArrayView1D<float, Stride1D.Dense> k, ArrayView1D<float, Stride1D.Dense> qOut, ArrayView1D<float, Stride1D.Dense> kOut, ArrayView1D<float, Stride1D.Dense> table, RoPEPairShape s)
    {
        if (i >= s.Count) return;
        bool key = i >= s.QCount; int at = key ? i - s.QCount : i, row = at / s.D, place = at - row * s.D, from = row * s.D, half = s.Turned / 2;
        int lane = s.Interleaved == 1 ? place >> 1 : place >= half ? place - half : place; bool turned = place < s.Turned, second = s.Interleaved == 1 ? (place & 1) == 1 : place >= half;
        int i0 = turned ? from + (s.Interleaved == 1 ? 2 * lane : lane) : at, i1 = turned ? from + (s.Interleaved == 1 ? 2 * lane + 1 : lane + half) : at;
        float x0, x1; if (key) { x0 = k[i0]; x1 = k[i1]; } else { x0 = q[i0]; x1 = q[i1]; }
        float result = x0;
        if (turned)
        {
            int angle = row / (key ? s.KRows : s.QRows) * s.Turned + lane; float cos = table[angle], sin = table[angle + half];
            result = second ? x0 * sin + x1 * cos : x0 * cos - x1 * sin;
        }
        if (key) kOut[at] = result; else qOut[at] = result;
    }

    // RoPEImpl for value i of the queries, then of the keys
    private static void PairImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> q, ArrayView1D<float, Stride1D.Dense> k, ArrayView1D<float, Stride1D.Dense> qOut, ArrayView1D<float, Stride1D.Dense> kOut, RoPEPairShape s, int start, ArrayView1D<float, Stride1D.Dense> freqFactors)
    {
        if (i >= s.Count) return;
        bool key = i >= s.QCount; int at = key ? i - s.QCount : i, row = at / s.D, place = at - row * s.D, from = row * s.D, half = s.Turned / 2;
        int lane = s.Interleaved == 1 ? place >> 1 : place >= half ? place - half : place; bool turned = place < s.Turned, second = s.Interleaved == 1 ? (place & 1) == 1 : place >= half;
        int i0 = turned ? from + (s.Interleaved == 1 ? 2 * lane : lane) : at, i1 = turned ? from + (s.Interleaved == 1 ? 2 * lane + 1 : lane + half) : at;
        float x0, x1; if (key) { x0 = k[i0]; x1 = k[i1]; } else { x0 = q[i0]; x1 = q[i1]; }
        float result = x0;
        if (turned)
        {
            float theta = (row / (key ? s.KRows : s.QRows) + start) * (1f / MathF.Pow(s.Base, 2f * lane / (float)s.Turned)) / freqFactors[lane * s.HasFactors], cos = MathF.Cos(theta), sin = MathF.Sin(theta);
            result = second ? x0 * sin + x1 * cos : x0 * cos - x1 * sin;
        }
        if (key) kOut[at] = result; else qOut[at] = result;
    }

    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>? _tableKernel;

    /// <summary>
    /// RoPE with the angles from a table: positions that are not one running number (a picture's rows and columns, Qwen's three-part positions). <paramref name="table"/> is [positions, rotaryDim]: the cosines of a
    /// position's rotaryDim / 2 pairs, then their sines, computed by the caller on the host (sin and cos of large angles are inexact on some GPUs). Row r of the input takes position r / rowsPerPosition.
    /// </summary>
    /// <param name="interleaved">The two values of a pair are neighbours (else half of rotaryDim apart).</param>
    public void ApplyTable(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<float, Stride1D.Dense> table, int rows, int headDim, int rotaryDim, bool interleaved, int rowsPerPosition)
        => ApplyTable(input, output, table, rows, headDim, rotaryDim, interleaved ? 1 : rotaryDim / 2, rowsPerPosition);

    /// <summary>The same for pairs of any distance.</summary>
    /// <param name="apart">How far apart the two values of a pair are: 1 for neighbours, rotaryDim / 2 for halves, rotaryDim / 4 where each half of a head is turned by itself (Gemma 4's pictures: one half by the column, one by the row).
    /// Pairs count from the first value on, whatever the distance.</param>
    public void ApplyTable(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<float, Stride1D.Dense> table, int rows, int headDim, int rotaryDim, int apart, int rowsPerPosition)
    {
        if (rotaryDim <= 0 || rotaryDim > headDim || (rotaryDim & 1) != 0) throw new ArgumentOutOfRangeException(nameof(rotaryDim), $"rotaryDim must be even and in (0, headDim]; got {rotaryDim} for headDim {headDim}");
        if (apart <= 0 || rotaryDim % (2 * (long)apart) != 0) throw new ArgumentOutOfRangeException(nameof(apart), $"{rotaryDim} values are no whole number of pairs that lie {apart} apart");
        if (rowsPerPosition <= 0 || rows % rowsPerPosition != 0) throw new ArgumentOutOfRangeException(nameof(rowsPerPosition), $"{rows} rows are no whole number of positions of {rowsPerPosition} rows");
        if (table.Length < (long)(rows / rowsPerPosition) * rotaryDim) throw new ArgumentException($"the table has {table.Length} values, {rows / rowsPerPosition} positions need {(long)(rows / rowsPerPosition) * rotaryDim}", nameof(table));
        _tableKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>(TableImpl);
        _tableKernel(rows * headDim, input, output, table, headDim, rotaryDim, apart, rowsPerPosition);
    }

    private static void TableImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<float, Stride1D.Dense> table, int D, int rotDim, int apart, int rowsPerPos)
    {
        int row = idx / D, k = idx - row * D;
        if (k >= rotDim) { output[idx] = input[idx]; return; }
        int part = k / apart, place = k - part * apart, pairs = part >> 1; bool second = (part & 1) == 1;
        int first = row * D + 2 * pairs * apart + place, at = row / rowsPerPos * rotDim + pairs * apart + place;
        float x0 = input[first], x1 = input[first + apart], cos = table[at], sin = table[at + rotDim / 2];
        output[idx] = second ? x0 * sin + x1 * cos : x0 * cos - x1 * sin;
    }

    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, int, int, float>? _scaleTurnedKernel;

    /// <summary>The first <paramref name="rotaryDim"/> values of every row [rows, headDim] times <paramref name="factor"/>: the magnitude of YaRN and LongRoPE where the rest of a head is not turned.</summary>
    public void ScaleTurned(ArrayView1D<float, Stride1D.Dense> data, int rows, int headDim, int rotaryDim, float factor)
    {
        _scaleTurnedKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, int, int, float>(ScaleTurnedImpl);
        _scaleTurnedKernel(rows * headDim, data, headDim, rotaryDim, factor);
    }

    // every thread writes its own element: WebGL has no way to leave one out
    private static void ScaleTurnedImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> data, int headDim, int rotaryDim, float factor) => data[i] *= i % headDim < rotaryDim ? factor : 1f;

    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, int, int, int, float, int>? _stretchKernel;

    /// <summary>Rows [rows, headDim] times 1 + <paramref name="stretch"/> * ln(1 + position / <paramref name="every"/>), the quotient in whole steps: attention that stays sharp over long contexts (Mistral 3's attention temperature).</summary>
    public void Stretch(ArrayView1D<float, Stride1D.Dense> data, int rows, int headDim, int startPosition, int rowsPerPosition, float stretch, int every)
    {
        if (rowsPerPosition <= 0 || every <= 0) throw new ArgumentOutOfRangeException(nameof(every), $"{rowsPerPosition} rows a position, a step every {every}");
        _stretchKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, int, int, int, float, int>(StretchImpl);
        _stretchKernel(rows * headDim, data, headDim, startPosition, rowsPerPosition, stretch, every);
    }

    private static void StretchImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> data, int headDim, int startPosition, int rowsPerPosition, float stretch, int every)
        => data[i] *= 1f + stretch * MathF.Log(1 + (i / headDim / rowsPerPosition + startPosition) / every);

    public void Dispose()
    {
        _onesBuf?.Dispose();
        _onesBuf = null;
        _angles?.Dispose(); _angles = null; foreach (var table in _keptAngles) table?.Dispose(); Array.Clear(_keptAngles); Array.Clear(_keptKeys); foreach (var old in _retiredAngles) old.Dispose(); _retiredAngles.Clear();
    }

    /// <summary>Apply RoPE in-place (original API).</summary>
    public void ApplyInPlace(
        ArrayView1D<float, Stride1D.Dense> data,
        int numPositions, int headDim, int startPosition = 0) =>
        Apply(data, data, numPositions, headDim, startPosition);

    /// <summary>Apply RoPE in-place with per-call parameters.</summary>
    public void ApplyInPlace(
        ArrayView1D<float, Stride1D.Dense> data,
        int numPositions, int headDim, int startPosition,
        float ropeBase, int rotaryDim, bool interleaved) =>
        Apply(data, data, numPositions, headDim, startPosition, ropeBase, rotaryDim, interleaved);

    internal static void RoPEImpl(Index1D idx,
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> output,
        int numPos, int D, int startPos, float ropeBase, int rotDim, int interleaved,
        int rowsPerPos, ArrayView1D<float, Stride1D.Dense> freqFactors, int hasFactors)
    {
        // idx = (row * D + k). Branch shape: the pass-through/rotate split and the
        // style selects below are TOP-LEVEL (not inside any loop) - safe for the
        // WebGL emitter (cf. the loop-body branch explosion documented on
        // FusedDequantMatMul; this kernel has no loops at all).
        int k = idx % D;
        int pos = (idx / D) / rowsPerPos + startPos;
        int rowStart = (idx / D) * D;

        if (k >= rotDim)
        {
            // Partial rotary: dims beyond rotaryDim pass through unchanged.
            output[idx] = input[idx];
            return;
        }

        int half = rotDim / 2;

        // Pair geometry per style:
        // NeoX (interleaved=0): lane i = k % half; x0 at i, x1 at i + half; k >= half is the second element.
        // GPT-J (interleaved=1): lane i = k / 2;   x0 at 2i, x1 at 2i+1;   odd k is the second element.
        int laneNeoX = k >= half ? k - half : k;
        int laneJ = k >> 1;
        int i = interleaved == 1 ? laneJ : laneNeoX;
        int x0Idx = interleaved == 1 ? 2 * laneJ : laneNeoX;
        int x1Idx = interleaved == 1 ? 2 * laneJ + 1 : laneNeoX + half;
        bool second = interleaved == 1 ? (k & 1) == 1 : k >= half;

        // θ = pos / (base^(2i / rotaryDim) · freqFactor_i) - ggml DIVIDES theta by the
        // per-pair factor (NTK / proportional rope). Absent factors: hasFactors = 0
        // makes every lane read freqFactors[0] = 1.0 from the shared ones-buffer
        // (index arithmetic, no branch).
        float freqExp = 2f * i / (float)rotDim;
        float invFreq = 1f / MathF.Pow(ropeBase, freqExp);
        float ff = freqFactors[i * hasFactors];
        float theta = pos * invFreq / ff;
        float cosTheta = MathF.Cos(theta);
        float sinTheta = MathF.Sin(theta);

        float x0 = input[rowStart + x0Idx];
        float x1 = input[rowStart + x1Idx];
        output[idx] = second ? (x0 * sinTheta + x1 * cosTheta)
                             : (x0 * cosTheta - x1 * sinTheta);
    }
}
