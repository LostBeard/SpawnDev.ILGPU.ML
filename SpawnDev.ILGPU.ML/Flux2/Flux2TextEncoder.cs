using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.SkinTokens;
using SpawnDev.ILGPU.ML.Trellis2;

namespace SpawnDev.ILGPU.ML.Flux2;

using FV = ArrayView1D<float, Stride1D.Dense>;

/// <summary>
/// FLUX.2 klein's text encoder: Qwen3-4B (36 layers, width 2560, 32 query heads and 8 key/value heads of 128, per-head RMS norm on q and k, rotary positions with theta 1e6, SwiGLU of 9728)
/// run over the chat-templated prompt padded to 512 tokens. The pipeline never uses the model's output: it reads the hidden states after layers 9, 18 and 27 and stacks them into one
/// [512, 3 * 2560 = 7680] conditioning matrix, so only the first 27 layers are loaded and run (no final norm, no head).
/// <code>
/// h = embed(ids)
/// 27 x { h += o_proj(attention(rope(qk_norm(qkv(rms(h))))))  ;  h += down(swiglu(gate_up(rms'(h)))) }       causal, padding keys masked
/// out[:, 0:2560] = h after layer 9,   out[:, 2560:5120] = after layer 18,   out[:, 5120:7680] = after layer 27
/// </code>
/// bf16 weights, fp32 activations (<see cref="DiTKernels"/>). Weights from tools/unirig-harness/reference/export_flux2.py (text_encoder.safetensors).
/// Checked against the reference's own prompt embeddings (golden_klein.py).
/// <para>The same class runs the other Qwen text encoders ComfyUI's templates use, sized from the weights: Z-Image reads Qwen3-4B after layer 35; Qwen-Image reads Qwen2.5-VL-7B's
/// language model (28 layers, width 3584, 28 / 4 heads, biases on q / k / v, no q / k norms) after its final norm, from 8-bit float matrices with one scale each that stay 8-bit
/// on the device (q, k, v and gate, up then run as separate GEMMs: their scales differ).</para>
/// </summary>
public sealed class Flux2TextEncoder : IDisposable
{
    // FLUX.2 klein's encoder (Qwen3-4B, first 27 layers)
    public const int Layers = 27, Hidden = 2560, QHeads = 32, KvHeads = 8, HeadDim = 128, Rep = QHeads / KvHeads, Inter = 9728, SeqLen = 512;
    public const int QCols = QHeads * HeadDim, KvCols = KvHeads * HeadDim, QkvCols = QCols + 2 * KvCols;
    public const float RopeTheta = 1_000_000f, RmsEps = 1e-6f;
    /// <summary>Width of the conditioning rows: three hidden states side by side.</summary>
    public const int EmbedWidth = 3 * Hidden;

    private readonly int[] _taps;
    private readonly int _layers, _hidden, _qHeads, _kvHeads, _inter, _qCols, _kvCols, _qkvCols;
    private readonly bool _qkNorm, _fusedQkv, _fusedGateUp, _qkvBias, _finalNorm;

    /// <summary>How many layers run (the last tap).</summary>
    public int LayerCount => _layers;
    /// <summary>This model's hidden width (FLUX.2 / Z-Image: 2560; Qwen-Image: 3584).</summary>
    public int HiddenSize => _hidden;
    /// <summary>Width of this encoder's conditioning rows: one hidden state per tap (FLUX.2: <see cref="EmbedWidth"/>).</summary>
    public int Width => _taps.Length * _hidden;

    private readonly Accelerator _acc;
    private readonly Flux2Weights _w;
    private readonly DiTKernels _k;
    private readonly SkinTokensKernels _u;
    private readonly Flux2Kernels _f;
    private readonly List<IDisposable> _owned = new();
    private readonly MemoryBuffer1D<float, Stride1D.Dense> _h, _hn, _qkv, _attn, _proj, _gateUp, _act, _scores, _kc, _vc, _dummy, _cos, _sin, _out, _part, _xs;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _ids;
    private readonly float[] _invFreqHost;
    private readonly int _maxTokens;
    private int _n;                                                                     // this call's rows (ids.Length)
    private bool _plainTables;                                                          // the device tables hold the text-only (1D) positions

    /// <summary>
    /// Round the rotary table to bf16 as a model converted with <c>.to(bfloat16)</c> does. The reference loads the checkpoint with <c>dtype=bfloat16</c>; <see cref="RopeTable"/> tells which of the two
    /// matches (tests/golden decide; the default is what matches).
    /// </summary>
    public static bool RoundRopeToBf16 = false;

    public Flux2TextEncoder(Accelerator accelerator, Flux2Weights weights) : this(accelerator, weights, new[] { 9, 18, 27 }) { }

    /// <summary>
    /// The same stack reading the hidden states after the given layers (1-based, ascending), side by side: FLUX.2 { 9, 18, 27 }; Z-Image { 35 } (the reference's
    /// <c>hidden_states[-2]</c> of the 36-layer model, no final norm). The weights must hold the first <c>tapAfterLayer[^1]</c> layers. <paramref name="finalNorm"/>: the last tap
    /// goes through the model's final RMS norm (<c>norm.weight</c>), as Hugging Face's last hidden state does (Qwen-Image reads it after all 28 layers).
    /// <paramref name="maxTokens"/>: the most ids one <see cref="Encode(int[], int)"/> takes (every buffer is sized for it; each call computes only its own ids). FLUX.2 / Z-Image pass a padded
    /// <see cref="SeqLen"/>; Qwen-Image passes the prompt's own length (ComfyUI encodes any length), and Qwen-Image Edit the prompt plus its pictures' rows.
    /// </summary>
    public Flux2TextEncoder(Accelerator accelerator, Flux2Weights weights, int[] tapAfterLayer, bool finalNorm = false, int maxTokens = SeqLen)
    {
        if (tapAfterLayer.Length == 0 || tapAfterLayer[0] < 1 || tapAfterLayer.Zip(tapAfterLayer.Skip(1)).Any(p => p.Second <= p.First)) throw new ArgumentException("taps: ascending 1-based layer numbers", nameof(tapAfterLayer));
        if (maxTokens < 1) throw new ArgumentOutOfRangeException(nameof(maxTokens), "at least 1");
        _acc = accelerator; _w = weights; _taps = (int[])tapAfterLayer.Clone(); _layers = _taps[^1]; _finalNorm = finalNorm; _maxTokens = _n = maxTokens;
        // the dimensions, from layer 0's tensors (fused by the adapters when they could be: q | k | v and gate | up of one precision and scale)
        _fusedQkv = weights.Has("layers.0.self_attn.qkv_proj.weight"); _fusedGateUp = weights.Has("layers.0.mlp.gate_up_proj.weight");
        _hidden = weights.Shape("layers.0.input_layernorm.weight")[0];
        if (_fusedQkv)
        {
            // the fused form: the adapter's (it records the split it fused: any Qwen3 size) or our export's (Qwen3-4B)
            int rows = weights.Shape("layers.0.self_attn.qkv_proj.weight")[0];
            if (weights.FusedQkvSplit is (int q, int kv)) { if (q + 2 * kv != rows) throw new InvalidDataException($"fused q|k|v has {rows} rows, the recorded split {q} | {kv} | {kv}"); _qCols = q; _kvCols = kv; }
            else if (_hidden == Hidden && rows == QkvCols) { _qCols = QCols; _kvCols = KvCols; }
            else throw new NotSupportedException($"a fused q|k|v ({rows} rows, hidden {_hidden}) without a recorded split and not Qwen3-4B's");
        }
        else { _qCols = weights.Shape("layers.0.self_attn.q_proj.weight")[0]; _kvCols = weights.Shape("layers.0.self_attn.k_proj.weight")[0]; }
        _qkvCols = _qCols + 2 * _kvCols; _qHeads = _qCols / HeadDim; _kvHeads = _kvCols / HeadDim;
        _inter = _fusedGateUp ? weights.Shape("layers.0.mlp.gate_up_proj.weight")[0] / 2 : weights.Shape("layers.0.mlp.gate_proj.weight")[0];
        _qkNorm = weights.Has("layers.0.self_attn.q_norm.weight");
        _qkvBias = weights.Has("layers.0.self_attn.q_proj.bias") || weights.Has("layers.0.self_attn.qkv_proj.bias");
        if (_finalNorm && !weights.Has("norm.weight")) throw new InvalidDataException("finalNorm: the weights hold no norm.weight");

        _k = new DiTKernels(accelerator); _u = new SkinTokensKernels(accelerator); _f = new Flux2Kernels(accelerator);
        long T = _maxTokens;
        _h = Alloc<float>(T * _hidden); _hn = Alloc<float>(T * _hidden); _qkv = Alloc<float>(T * _qkvCols); _attn = Alloc<float>(T * _qCols);
        _proj = Alloc<float>(T * _hidden); _gateUp = Alloc<float>(T * 2 * _inter); _act = Alloc<float>(T * _inter);
        _scores = Alloc<float>((long)_qHeads * T * T); _kc = Alloc<float>(T * _kvCols); _vc = Alloc<float>(T * _kvCols);
        _dummy = Alloc<float>(1); _out = Alloc<float>(T * Width); _ids = Alloc<int>(T);
        _cos = Alloc<float>(T * (HeadDim / 2)); _sin = Alloc<float>(T * (HeadDim / 2));
        _part = Alloc<float>(_fusedQkv && _fusedGateUp ? 1 : T * Math.Max(_qCols, _inter));
        // a scaled 8-bit file (ComfyUI's fp8_scaled: Qwen-Image's Qwen2.5-VL) multiplies each matrix's input by the matrix's scale (Flux2Weights.MatrixExact): one buffer of the widest input
        _xs = Alloc<float>(_w.ActivationScale(_fusedQkv ? "layers.0.self_attn.qkv_proj.weight" : "layers.0.self_attn.q_proj.weight") != 1f ? T * Math.Max(Math.Max(_hidden, _qCols), _inter) : 1);
        _invFreqHost = RopeTable();
        UploadRope(MRopePositions(_maxTokens, Array.Empty<(int, int, int)>())); _plainTables = true;
    }

    /// <summary>
    /// CUDA: fp32-class activations through the tensor-core GEMMs (<see cref="DiTKernels.PreciseActivations"/>). Off by default here (FLUX.2's reference is a bf16 run); the encoders of
    /// models checked against ComfyUI's fp32 runs turn it on (Z-Image, Qwen-Image). Other backends compute in fp32 either way.
    /// </summary>
    public bool PreciseActivations { get => _k.PreciseActivations; set => _k.PreciseActivations = value; }

    // nn.Linear over this call's rows; an 8-bit scaled matrix runs exact: its unscaled decode, with the input times its scale
    private void Lin(FV x, string weight, ArrayView1D<BFloat16, Stride1D.Dense>? bias, FV o, int K, int N)
    {
        float s = _w.ActivationScale(weight);
        if (s != 1f) { var xs = _xs.View.SubView(0, (long)_n * K); _f.ScaleInto(x, xs, s, _n * K); x = xs; }
        _k.Linear(x, _w.MatrixExact(weight), bias, o, _n, K, N);
    }

    private static float[] RopeTable()
    {
        if (RoundRopeToBf16) return SkinTokensKernels.RopeTable(RopeTheta, HeadDim);
        var t = new float[HeadDim / 2];
        for (int k = 0; k < t.Length; k++) t[k] = 1f / MathF.Pow(RopeTheta, (2f * k) / HeadDim);
        return t;
    }

    private MemoryBuffer1D<T, Stride1D.Dense> Alloc<T>(long n) where T : unmanaged { var b = _acc.Allocate1D<T>(Math.Max(1, n)); _owned.Add(b); return b; }

    // the rotary tables for pos.Length / 3 rows at (t, h, w) positions (host cos / sin: GPU sin / cos are inexact at large angles on the browser backends)
    private void UploadRope(int[] pos)
    {
        int rows = pos.Length / 3;
        var (c, s) = SkinTokensKernels.AxesRopeTables(pos, rows, 3, _invFreqHost, MRopeT, MRopeT + MRopeH);
        _cos.View.SubView(0, c.Length).CopyFromCPU(c); _sin.View.SubView(0, s.Length).CopyFromCPU(s);
    }

    /// <summary>The conditioning rows of the last <see cref="Encode(int[], int)"/>: [ids.Length, <see cref="Width"/>] on the device (the buffer holds <see cref="MaxTokens"/> rows).</summary>
    public FV Output => _out.View;

    /// <summary>The most ids one <see cref="Encode(int[], int)"/> takes (the constructor's maxTokens; FLUX.2's padded 512 by default).</summary>
    public int MaxTokens => _maxTokens;

    /// <summary>Intermediate checkpoints for tests: called with the name and the device view after the embedding ("embed") and after every layer ("layer{n}", 1-based) with the live rows.</summary>
    public Action<string, FV, int, int>? Probe;

    // a projection whose output is a column range of a wider matrix: its own GEMM, then copied into place (a fused matrix's GEMM writes the whole row at once)
    private void LinearInto(FV x, string name, FV dst, int K, int N, int dstStride, int dstOff)
    {
        ArrayView1D<BFloat16, Stride1D.Dense>? bias = _w.Has(name + ".bias") ? _w.Vector(name + ".bias") : null;
        Lin(x, name + ".weight", bias, _part.View, K, N);
        _f.CopyCols(_part.View, dst, _n, N, N, dstStride, dstOff);
    }

    /// <summary>
    /// Encode one prompt: <paramref name="ids"/> is 1 to <see cref="MaxTokens"/> token ids, the first <paramref name="real"/> of them the prompt and any after it padding (keys masked;
    /// FLUX.2 reads its padded 512 rows, Qwen-Image passes just the prompt). Returns the conditioning matrix on the device (also <see cref="Output"/>), [ids.Length, <see cref="Width"/>]
    /// row-major. The rows of the prompt do not depend on how much padding follows.
    /// </summary>
    public FV Encode(int[] ids, int real) => Encode(ids, real, null);

    /// <summary>Qwen2.5-VL's M-RoPE sections: of the 64 rotary pairs, 0-15 turn by the temporal position, 16-39 by the row, 40-63 by the column.</summary>
    public const int MRopeT = 16, MRopeH = 24, MRopeW = 24;

    /// <summary>
    /// Qwen2.5-VL's 3D positions (transformers' <c>get_rope_index</c>) for <paramref name="length"/> tokens with pictures in them: a text token has the running position p on all three
    /// axes and p += 1; a picture of merged grid (rows, cols) starting at token <c>Start</c> gives its token (y, x) the positions (p, p + y, p + x), then p += max(rows, cols).
    /// [length * 3] as (t, h, w) per token. Without pictures every axis is the token index (plain 1D RoPE).
    /// </summary>
    public static int[] MRopePositions(int length, IReadOnlyList<(int Start, int MergedRows, int MergedCols)> pictures)
    {
        var pos = new int[length * 3];
        var byStart = pictures.OrderBy(q => q.Start).ToList();
        int p = 0, i = 0, next = 0;
        while (i < length)
        {
            if (next < byStart.Count && byStart[next].Start < i) throw new ArgumentException("pictures overlap");
            if (next < byStart.Count && byStart[next].Start == i)
            {
                var (start, gh, gw) = byStart[next++];
                if (gh <= 0 || gw <= 0 || start + gh * gw > length) throw new ArgumentException($"a picture at {start} of {gh} x {gw} runs past {length} tokens");
                for (int y = 0; y < gh; y++) for (int x = 0; x < gw; x++) { int t = start + y * gw + x; pos[t * 3] = p; pos[t * 3 + 1] = p + y; pos[t * 3 + 2] = p + x; }
                i += gh * gw; p += Math.Max(gh, gw);
                continue;
            }
            pos[i * 3] = pos[i * 3 + 1] = pos[i * 3 + 2] = p++;
            i++;
        }
        if (next < byStart.Count) throw new ArgumentException($"a picture starts at or past {length}");
        return pos;
    }

    /// <summary>
    /// Encode one padded prompt with pictures in it (Qwen-Image Edit's TextEncodeQwenImageEditPlus): <paramref name="ids"/> holds a placeholder id for every merged picture token
    /// (Hugging Face expands <c>&lt;|image_pad|&gt;</c> the same way); after the embedding those rows are replaced by the picture's rows from <see cref="QwenImage.QwenVisionEncoder"/>
    /// ([MergedRows * MergedCols, hidden] each), and the rotary positions are <see cref="MRopePositions"/>. Null or no pictures: the text-only path.
    /// </summary>
    public FV Encode(int[] ids, int real, IReadOnlyList<(int Start, FV Rows, int MergedRows, int MergedCols)>? pictures)
    {
        int n = ids.Length;
        if (n < 1 || n > _maxTokens) throw new ArgumentException($"1 to {_maxTokens} token ids (this encoder's maxTokens), got {n}");
        if (real < 1 || real > n) throw new ArgumentOutOfRangeException(nameof(real), $"1 to {n}");
        _n = n;
        int H = _hidden, rep = _qHeads / _kvHeads;
        bool mrope = pictures != null && pictures.Count > 0;
        _ids.View.SubView(0, n).CopyFromCPU(ids);                                         // the buffer holds MaxTokens ids; this call uses the first n
        _w.Embed(_ids.View, "embed_tokens.weight", _h.View, n, H);
        if (mrope)
        {
            foreach (var (start, rows, gh, gw) in pictures!)
            {
                long count = (long)gh * gw;
                if (start < 0 || start + count > real) throw new ArgumentException($"a picture at {start} of {gh} x {gw} tokens runs past the prompt's {real} tokens");
                if (rows.Length < count * H) throw new ArgumentException($"picture rows: fewer than {count} x {H} values");
                _h.View.SubView(start * (long)H, count * H).CopyFrom(rows.SubView(0, count * H));
            }
            UploadRope(MRopePositions(n, pictures!.Select(q => (q.Start, q.MergedRows, q.MergedCols)).ToList())); _plainTables = false;
        }
        else if (!_plainTables) { UploadRope(MRopePositions(_maxTokens, Array.Empty<(int, int, int)>())); _plainTables = true; }   // the text-only table for every length: its first n rows
        Probe?.Invoke("embed", _h.View, n, H);
        int tap = 0;
        for (int l = 0; l < _layers; l++)
        {
            string b = $"layers.{l}.";
            _u.RmsNorm(_h.View, _hn.View, _w.Vector(b + "input_layernorm.weight"), n, H, RmsEps);
            if (_fusedQkv) Lin(_hn.View, b + "self_attn.qkv_proj.weight", _qkvBias ? _w.Vector(b + "self_attn.qkv_proj.bias") : null, _qkv.View, H, _qkvCols);
            else
            {
                LinearInto(_hn.View, b + "self_attn.q_proj", _qkv.View, H, _qCols, _qkvCols, 0);
                LinearInto(_hn.View, b + "self_attn.k_proj", _qkv.View, H, _kvCols, _qkvCols, _qCols);
                LinearInto(_hn.View, b + "self_attn.v_proj", _qkv.View, H, _kvCols, _qkvCols, _qCols + _kvCols);
            }
            if (_qkNorm)
            {
                _u.RmsNormHeads(_qkv.View, _w.Vector(b + "self_attn.q_norm.weight"), n, _qkvCols, 0, _qHeads, HeadDim, RmsEps);
                _u.RmsNormHeads(_qkv.View, _w.Vector(b + "self_attn.k_norm.weight"), n, _qkvCols, _qCols, _kvHeads, HeadDim, RmsEps);
            }
            _u.RopeTables(_qkv.View, _cos.View, _sin.View, n, _qkvCols, 0, _qHeads, HeadDim);
            _u.RopeTables(_qkv.View, _cos.View, _sin.View, n, _qkvCols, _qCols, _kvHeads, HeadDim);
            _u.StoreKv(_qkv.View, _kc.View, _vc.View, 0, n, _qCols, _kvCols);
            _f.PaddedCausalGqa(_qkv.View, _kc.View, _vc.View, _scores.View, _attn.View, n, real, _qHeads, HeadDim, rep);
            Lin(_attn.View, b + "self_attn.o_proj.weight", null, _proj.View, _qCols, H);
            _k.GateResidual(_h.View, _proj.View, _dummy.View, -1, n * H, H);
            _u.RmsNorm(_h.View, _hn.View, _w.Vector(b + "post_attention_layernorm.weight"), n, H, RmsEps);
            if (_fusedGateUp) Lin(_hn.View, b + "mlp.gate_up_proj.weight", null, _gateUp.View, H, 2 * _inter);
            else
            {
                LinearInto(_hn.View, b + "mlp.gate_proj", _gateUp.View, H, _inter, 2 * _inter, 0);
                LinearInto(_hn.View, b + "mlp.up_proj", _gateUp.View, H, _inter, 2 * _inter, _inter);
            }
            _u.Swiglu(_gateUp.View, _act.View, n, _inter);
            Lin(_act.View, b + "mlp.down_proj.weight", null, _proj.View, _inter, H);
            _k.GateResidual(_h.View, _proj.View, _dummy.View, -1, n * H, H);
            Probe?.Invoke($"layer{l + 1}", _h.View, n, H);
            // one command buffer per layer in the browser (DeviceSync.Submit; a no-op elsewhere). 2026-11-23, Lore: FLUX.2 Klein lost the WebGPU
            // device on an RX 590 in Chrome ~20 s into a page's FIRST run, 2 of 17 (DXGI_ERROR_DEVICE_HUNG) - the only run that encodes the prompt
            // (later runs reuse its embeddings): the whole encoder (27 layers x 512 tokens, ~2.7 TFLOP) went to the GPU as ONE command buffer and
            // a slow card runs that past the 2 s watchdog. Same fix as the transformer's per block (5.8.26).
            _acc.Submit();
            if (tap < _taps.Length && l + 1 == _taps[tap])
            {
                var src = _h.View;
                if (_finalNorm && tap == _taps.Length - 1) { _u.RmsNorm(_h.View, _hn.View, _w.Vector("norm.weight"), n, H, RmsEps); src = _hn.View; }
                _f.CopyCols(src, _out.View, n, H, H, Width, tap * H);
                tap++;
            }
        }
        return _out.View;
    }

    public void Dispose()
    {
        foreach (var o in _owned) o.Dispose();
        _owned.Clear();
        _k.Dispose();
        _u.Dispose();
    }
}
