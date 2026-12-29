using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Trellis2;

namespace SpawnDev.ILGPU.ML.StableDiffusion;

using FV = ArrayView1D<float, Stride1D.Dense>;
using Buf = MemoryBuffer1D<float, Stride1D.Dense>;

/// <summary>
/// The Stable Diffusion VAE (LDM <c>AutoencoderKL</c>, read from the single-file checkpoint's <c>first_stage_model.*</c> tensors; SD 1.x, SD 2.x and SDXL share the layout):
/// <see cref="DecodeAsync(float[], int, int, CancellationToken)"/> turns a latent [4, h, w] into a picture [3, 8h, 8w] in [-1, 1] (not clamped), <see cref="EncodeAsync(float[], int, int, CancellationToken)"/>
/// turns a picture into the posterior MEAN [4, H/8, W/8]. Both work on the UNSCALED latent: the caller multiplies by <see cref="SdCheckpoint.LatentScale"/> (0.18215 SD 1.x / 2.x,
/// 0.13025 SDXL) after encoding and divides by it before decoding, as ComfyUI does. Activations are channel-last fp32 and every convolution keeps them fp32 (the portable tiled
/// GEMM, fp16 weights): SDXL's VAE overflows fp16 activations. The mid-block attention (one head over every latent pixel) is two chunked GEMMs.
/// </summary>
public sealed partial class SdVae : IDisposable
{
    private bool _ownsWeights;            // loaded alone (LoadAsync): Dispose frees the weights too
    private readonly Accelerator _acc;
    private readonly SdWeights _w;
    private readonly SdKernels _k;
    private readonly DiTKernels _dk;
    private readonly Dictionary<(int, int, int, int, int, int, int, int), MemoryBuffer1D<int, Stride1D.Dense>> _tables = new();
    private readonly Dictionary<int, Buf> _slots = new();
    private readonly Dictionary<int, MemoryBuffer1D<global::ILGPU.Half, Stride1D.Dense>> _hslots = new();
    private readonly List<IDisposable> _retired = new();

    /// <summary>Latent channels (4).</summary>
    public int LatentChannels { get; }
    /// <summary>The number of resolution levels (4: an 8x reduction).</summary>
    public int Levels { get; }
    public bool HasDecoder { get; }
    public bool HasEncoder { get; }

    /// <summary>Test hook: (stage name, activation view [pixels, C] channel-last, height, width, channels); valid only during the call. Decoder: post_quant_conv, dec_mid, dec_up_N;
    /// encoder: enc_down_I_block_J, enc_down_I_downsample, enc_mid_block_1 / enc_mid_attn_1 / enc_mid_block_2, enc_norm_out_silu, enc_conv_out (the moments).</summary>
    public Action<string, FV, int, int, int>? Tap { get; set; }

    /// <summary>
    /// Write this VAE as a .safetensors file with LDM names and no prefix (<c>encoder.* / decoder.* / quant_conv.* / post_quant_conv.*</c>: ComfyUI's VAESave, read back by
    /// <see cref="LoadAsync(Accelerator, Stream, string, Action{string, double}?, CancellationToken)"/> and ComfyUI's VAELoader).
    /// </summary>
    public Task SaveAsync(Stream target, SdSaveOptions? options = null, CancellationToken cancellationToken = default)
        => SdSafeTensorsWriter.WriteAsync(_acc, target, SdSafeTensorsWriter.Ldm(_w, ""), options ?? new SdSaveOptions(), false, cancellationToken);

    internal SdWeights Weights => _w;

    public SdVae(Accelerator accelerator, SdWeights weights)
    {
        _acc = accelerator; _w = weights; _k = new SdKernels(accelerator); _dk = new DiTKernels(accelerator);
        HasDecoder = weights.Has("decoder.conv_in.weight");
        HasEncoder = weights.Has("encoder.conv_in.weight");
        LatentChannels = HasDecoder ? weights.Shape("decoder.conv_in.weight")[1] : weights.Shape("encoder.conv_out.weight")[0] / 2;   // the moments: mean | log-variance
        int levels = 0;
        while (weights.Has($"decoder.up.{levels}.block.0.conv1.weight") || weights.Has($"encoder.down.{levels}.block.0.conv1.weight")) levels++;
        Levels = levels;
    }

    private FV Slot(int slot, long n)
    {
        if (!_slots.TryGetValue(slot, out var b) || b.Length < n)
        {
            if (b != null) _retired.Add(b);
            b = _acc.Allocate1D<float>(Math.Max(n, 64));
            _slots[slot] = b;
        }
        return b.View.SubView(0, n);
    }
    private ArrayView1D<global::ILGPU.Half, Stride1D.Dense> HSlot(int slot, long n)
    {
        if (!_hslots.TryGetValue(slot, out var b) || b.Length < n)
        {
            if (b != null) _retired.Add(b);
            b = _acc.Allocate1D<global::ILGPU.Half>(Math.Max(n, 64));
            _hslots[slot] = b;
        }
        return b.View.SubView(0, n);
    }
    private const int SlotA = 0, SlotB = 1, SlotNorm = 2, SlotT = 3, SlotShort = 4, SlotQkv = 5, SlotQ = 6, SlotScores = 7, SlotAttn = 8, SlotIn = 9, SlotOut = 10, SlotHostIn = 11, SlotHostOut = 12;

    private ArrayView1D<int, Stride1D.Dense> Table(int inH, int inW, int outH, int outW, int k, int stride, int pad, int up)
    {
        var key = (inH, inW, outH, outW, k, stride, pad, up);
        if (_tables.TryGetValue(key, out var t)) return t.View;
        t = _acc.Allocate1D<int>((long)outH * outW * 27);
        _k.BuildTable(t.View, inH, inW, outH, outW, k, stride, pad, up);
        _tables[key] = t;
        return t.View;
    }

    private void Conv3(string name, FV x, FV y, int H, int W, int cin, int cout)
        => _k.Conv(x, Table(H, W, H, W, 3, 1, 1, 1), _w[name + ".weight"], _w[name + ".bias"], y, H * W, cin, cout, 9, exact: true, _w.Lo(name + ".weight"), _w.Lo(name + ".bias"));

    private void Conv1(string name, FV x, FV y, int rows, int cin, int cout, int H, int W)
        => _k.Conv(x, Table(H, W, H, W, 1, 1, 0, 1), _w[name + ".weight"], _w[name + ".bias"], y, rows, cin, cout, 1, exact: true, _w.Lo(name + ".weight"), _w.Lo(name + ".bias"));

    private FV Other(FV cur)
    {
        var a = _slots.GetValueOrDefault(SlotA); IContiguousArrayView cv = cur.BaseView;
        return a != null && cv.Buffer == ((IContiguousArrayView)a.View.BaseView).Buffer ? _slots[SlotB].View : _slots[SlotA].View;
    }

    /// <summary>ResnetBlock (no time embedding): x [rows, cin] -> dst [rows, cout]; dst must not alias x.</summary>
    private void Resnet(string p, FV x, FV dst, int H, int W, int cin, int cout)
    {
        int rows = H * W;
        var n = Slot(SlotNorm, (long)rows * Math.Max(cin, cout));
        var nIn = n.SubView(0, (long)rows * cin);
        Gn(x, nIn, p + "norm1.", rows, cin, silu: true);
        var c1 = Slot(SlotT, (long)rows * cout);
        Conv3(p + "conv1", nIn, c1, H, W, cin, cout);
        var nOut = n.SubView(0, (long)rows * cout);
        Gn(c1, nOut, p + "norm2.", rows, cout, silu: true);
        Conv3(p + "conv2", nOut, dst, H, W, cout, cout);
        if (_w.Has(p + "nin_shortcut.weight"))
        {
            var s = Slot(SlotShort, (long)rows * cout);
            Conv1(p + "nin_shortcut", x, s, rows, cin, cout, H, W);
            _k.AddInPlace(dst, s, (long)rows * cout);
        }
        else _k.AddInPlace(dst, x, (long)rows * cout);
    }

    /// <summary>AttnBlock: one head of width C over every pixel, x [rows, C] -> dst [rows, C].</summary>
    private void Attn(string p, FV x, FV dst, int H, int W, int C)
    {
        int rows = H * W;
        var n = Slot(SlotNorm, (long)rows * C);
        Gn(x, n, p + "norm.", rows, C, silu: false);
        var qkv = Slot(SlotQkv, (long)rows * 3 * C);
        Conv1(p + "qkv", n, qkv, rows, C, 3 * C, H, W);
        // the score chunk: at most ~2^26 floats (256 MB) of scores per GEMM pair
        int chunk = (int)Math.Max(64, Math.Min(rows, (1L << 26) / rows));
        var a = Slot(SlotAttn, (long)rows * C);
        _k.SingleHeadAttention(qkv, a, rows, C, HSlot(0, (long)rows * C), HSlot(1, (long)rows * C), Slot(SlotQ, (long)chunk * C), Slot(SlotScores, (long)chunk * rows), chunk);
        Conv1(p + "proj_out", a, dst, rows, C, C, H, W);
        _k.AddInPlace(dst, x, (long)rows * C);
    }

    /// <summary>GroupNorm(32, eps 1e-6) with the full-precision parameters when the file stored them as fp32 (<see cref="SdWeights.F32"/>), the fp16 ones otherwise.</summary>
    private void Gn(FV x, FV o, string p, int rows, int C, bool silu)
    {
        if (_w.F32(p + "weight") is { } g && _w.F32(p + "bias") is { } b) _k.GroupNorm(x, o, g, b, rows, C, 32, 1e-6f, silu);
        else _k.GroupNorm(x, o, _w[p + "weight"], _w[p + "bias"], rows, C, 32, 1e-6f, silu);
    }

    private FV Mid(string p, FV cur, int H, int W, int C, long maxElems, string? tap = null)
    {
        var d1 = Other(cur).SubView(0, (long)H * W * C);
        Resnet(p + "block_1.", cur, d1, H, W, C, C);
        if (tap != null) Tap?.Invoke(tap + "block_1", d1, H, W, C);
        var d2 = Other(d1).SubView(0, (long)H * W * C);
        Attn(p + "attn_1.", d1, d2, H, W, C);
        if (tap != null) Tap?.Invoke(tap + "attn_1", d2, H, W, C);
        var d3 = Other(d2).SubView(0, (long)H * W * C);
        Resnet(p + "block_2.", d2, d3, H, W, C, C);
        if (tap != null) Tap?.Invoke(tap + "block_2", d3, H, W, C);
        return d3;
    }

    // ---------------------------------------------------------------------------------------------------
    // decode
    // ---------------------------------------------------------------------------------------------------

    /// <summary>
    /// Decode on the device: <paramref name="latent"/> [4, h, w] channel-first, UNSCALED (the sampler's latent divided by <see cref="SdCheckpoint.LatentScale"/>);
    /// <paramref name="image"/> receives [3, 8h, 8w] channel-first in [-1, 1] (not clamped).
    /// </summary>
    public async Task DecodeAsync(FV latent, int h, int w, FV image, CancellationToken cancellationToken = default)
    {
        if (!HasDecoder) throw new InvalidOperationException("this checkpoint's VAE has no decoder");
        int L = LatentChannels;
        int topC = _w.Shape("decoder.conv_in.weight")[0];
        Slot(SlotA, (long)h * w * topC); Slot(SlotB, (long)h * w * topC);      // the mid block's work slots (latent resolution); the up levels run on row bands
        var steps = UpSteps(h, w, topC);
        await EnsureBandsAsync(PlanBands(steps, out _));
        int rows = h * w;
        var zin = Slot(SlotIn, (long)rows * L);
        _dk.Transpose(latent, zin, L, rows);
        var z = zin;
        if (_w.Has("post_quant_conv.weight"))                // FLUX.1's autoencoder has none (ae.safetensors): the latent goes straight into conv_in
        {
            z = Slot(SlotT, (long)rows * L);
            Conv1("post_quant_conv", zin, z, rows, L, L, h, w);
        }
        Tap?.Invoke("post_quant_conv", z, h, w, L);
        var cur = Slot(SlotA, (long)rows * topC);
        Conv3("decoder.conv_in", z, cur, h, w, L, topC);
        cur = Mid("decoder.mid.", cur, h, w, topC, 0);
        Tap?.Invoke("dec_mid", cur, h, w, topC);
        if (_acc.IsBrowser()) await _acc.SynchronizeAsync();
        var o = await RunBandsAsync(steps, cur, cancellationToken);
        _dk.Transpose(o, image, steps[^1].H * steps[^1].W, steps[^1].Cout);
    }

    // ---------------------------------------------------------------------------------------------------
    // the full-resolution levels (decoder up, encoder down) as ROW BANDS (12-07 size audit: the two full-size work slots of H W 256 floats passed WebGPU's 2 GiB buffer limit from
    // ~2.1 MP, and GroupNorm's dispatch size wrapped int above 8.4 MP). GroupNorm is global per map, so the maps are held whole but as bands, each
    // band a buffer within the limit: a 3 x 3 conv gathers its input rows plus a one-row halo from the bands (normalising them on the way: the
    // normalised map is never stored), the statistics sum chunks of whole rows (SdKernels.GroupNormStatsBands). Every value is the same sum as one
    // band computes: any banding is bit-identical. Three full maps live at once (was five: the norm and shortcut slots are per piece now).
    // ---------------------------------------------------------------------------------------------------

    /// <summary>The largest buffer (bytes) one row band may be; null: 512 MB or the device's limit (<see cref="Accelerator.MaxBufferLengthInBytes"/>) if smaller. Internal: a test forces several bands.</summary>
    internal long? BandBytesOverride { get; set; }

    // 2^27 floats (512 MB) a band by default, also where the buffer limit is far larger (CUDA): the per-piece scratch (a gathered, normalised input and the
    // shortcut) is one band, so a one-band decode of a big picture would hold two more whole maps. Any band height gives the same bits.
    private const long DefaultBandFloats = 1L << 27;

    /// <summary>The row bands the last decode's largest map used (1: the whole map in one buffer).</summary>
    public int LastBandCount { get; private set; }

    private const int BandA = 0, BandB = 1, BandT = 2;
    private readonly Dictionary<int, Buf[]> _bands = new();
    private Buf? _halo, _shortPiece;
    private MemoryBuffer1D<int, Stride1D.Dense>? _btable;
    private long _bandCap;                                   // floats a band buffer (and a piece's gathered input) may hold

    // In: the first map from a flat buffer (Prefix "": a copy; else that 3 x 3 conv, e.g. encoder.conv_in); Out: decoder.norm_out + conv_out into a flat
    // buffer; ToFlat: the last map into a flat buffer (the encoder's mid block); Tap: the hook name for the step's output (single-band runs only)
    private enum StepKind { In, Res, Up, Down, LevelEnd, Out, ToFlat }
    private readonly record struct Step(StepKind Kind, string Prefix, int H, int W, int Cin, int Cout, int In, int Out, int Level, string? Tap = null);

    private readonly record struct BandMap(int Slot, int H, int W, int C, int R)
    {
        public int Count => (H + R - 1) / R;
        public int Row0(int b) => b * R;
        public int Rows(int b) => Math.Min(R, H - b * R);
    }

    // a map's band height: as many rows as a band buffer holds, a multiple of the GroupNorm chunk (so the statistics sum as one band's do)
    private BandMap Map(int slot, int H, int W, int C)
    {
        long perRow = (long)W * C;
        int unit = SdKernels.GnChunkRows(W, C, 32);
        long fit = _bandCap / perRow / unit * unit;
        if (fit < unit) throw new InvalidOperationException($"the VAE decode cannot band a {W}-pixel-wide map of {C} channels: {unit} rows ({unit * perRow * 4L:N0} bytes) exceed the {_bandCap * 4L:N0}-byte buffer limit");
        return new BandMap(slot, H, W, C, (int)Math.Min(H, fit));
    }
    private FV Band(BandMap m, int b) => _bands[m.Slot][b].View.SubView(0, (long)m.Rows(b) * m.W * m.C);

    // output rows a piece computes: its gathered input (rows + the halo, at the widest channel count it reads) within a band buffer
    private int PieceRows(int R, int W, int c) => (int)Math.Max(1, Math.Min(R, _bandCap / ((long)W * c) - 2));
    private int UpPieceRows(int R, int inW, int c) => (int)Math.Max(1, Math.Min(R, 2 * (_bandCap / ((long)inW * c) - 2)));
    private int DownPieceRows(int R, int inW, int c) => (int)Math.Max(1, Math.Min(R, (_bandCap / ((long)inW * c) - 1) / 2));

    private List<Step> UpSteps(int h, int w, int topC)
    {
        var steps = new List<Step> { new(StepKind.In, "", h, w, 0, topC, -1, BandA, 0) }; int H = h, W = w, C = topC, s = BandA, k = 0;
        for (int i = Levels - 1; i >= 0; i--, k++)
        {
            for (int j = 0; _w.Has($"decoder.up.{i}.block.{j}.conv1.weight"); j++)
            {
                string p = $"decoder.up.{i}.block.{j}.";
                int cout = _w.Shape(p + "conv1.weight")[0];
                steps.Add(new Step(StepKind.Res, p, H, W, C, cout, s, 1 - s, k)); s = 1 - s; C = cout;
            }
            if (_w.Has($"decoder.up.{i}.upsample.conv.weight"))
            {
                steps.Add(new Step(StepKind.Up, $"decoder.up.{i}.upsample.conv", H, W, C, C, s, 1 - s, k)); s = 1 - s; H *= 2; W *= 2;
            }
            steps.Add(new Step(StepKind.LevelEnd, "", H, W, C, C, s, s, k, $"dec_up_{k}"));
        }
        steps.Add(new Step(StepKind.Out, "decoder.", H, W, C, _w.Shape("decoder.conv_out.weight")[0], s, -1, k));
        return steps;
    }

    private List<Step> DownSteps(int H, int W, int inC, int c0)
    {
        var steps = new List<Step> { new(StepKind.In, "encoder.conv_in", H, W, inC, c0, -1, BandA, 0) }; int C = c0, s = BandA;
        for (int i = 0; i < Levels; i++)
        {
            for (int j = 0; _w.Has($"encoder.down.{i}.block.{j}.conv1.weight"); j++)
            {
                string p = $"encoder.down.{i}.block.{j}.";
                int cout = _w.Shape(p + "conv1.weight")[0];
                steps.Add(new Step(StepKind.Res, p, H, W, C, cout, s, 1 - s, i, $"enc_down_{i}_block_{j}")); s = 1 - s; C = cout;
            }
            if (_w.Has($"encoder.down.{i}.downsample.conv.weight"))
            {
                steps.Add(new Step(StepKind.Down, $"encoder.down.{i}.downsample.conv", H, W, C, C, s, 1 - s, i, $"enc_down_{i}_downsample")); s = 1 - s; H /= 2; W /= 2;
            }
            steps.Add(new Step(StepKind.LevelEnd, "", H, W, C, C, s, s, i));
        }
        steps.Add(new Step(StepKind.ToFlat, "", H, W, C, C, s, -1, Levels));
        return steps;
    }

    private void TapMap(string? tap, BandMap m) { if (tap != null && m.Count == 1) Tap?.Invoke(tap, Band(m, 0), m.H, m.W, m.C); }   // (a banded run has no whole map to tap)

    // runs the banded steps; flat: the In step's source; returns the Out / ToFlat step's flat buffer
    private async Task<FV> RunBandsAsync(List<Step> steps, FV flat, CancellationToken ct)
    {
        FV result = flat;
        foreach (var st in steps)
        {
            switch (st.Kind)
            {
                case StepKind.In:
                    {
                        var m = Map(st.Out, st.H, st.W, st.Cout);
                        long rowF = (long)st.W * st.Cout;
                        for (int b = 0; b < m.Count; b++)
                        {
                            if (st.Prefix.Length == 0) { Band(m, b).CopyFrom(flat.SubView(m.Row0(b) * rowF, m.Rows(b) * rowF)); continue; }
                            var tb = _btable!.View.SubView(0, (long)m.Rows(b) * st.W * 27);
                            _k.BuildBandTable(tb, 0, st.H, st.W, m.Row0(b), m.Rows(b), st.H, st.W, 3, 1, 1, 1);
                            _k.Conv(flat, tb, _w[st.Prefix + ".weight"], _w[st.Prefix + ".bias"], Band(m, b), m.Rows(b) * st.W, st.Cin, st.Cout, 9, exact: true, _w.Lo(st.Prefix + ".weight"), _w.Lo(st.Prefix + ".bias"));
                            _acc.Submit();
                        }
                        TapMap(st.Tap, m);
                    }
                    break;
                case StepKind.Res:
                    ResBands(st);
                    TapMap(st.Tap, Map(st.Out, st.H, st.W, st.Cout));
                    if (_acc.IsBrowser()) await _acc.SynchronizeAsync();
                    break;
                case StepKind.Up:
                    UpBands(st);
                    break;
                case StepKind.Down:
                    DownBands(st);
                    TapMap(st.Tap, Map(st.Out, st.H / 2, st.W / 2, st.Cout));
                    break;
                case StepKind.LevelEnd:
                    TapMap(st.Tap, Map(st.In, st.H, st.W, st.Cin));
                    if (_acc.IsBrowser()) await _acc.SynchronizeAsync();
                    ct.ThrowIfCancellationRequested();
                    break;
                case StepKind.Out:
                    {
                        var x = Map(st.In, st.H, st.W, st.Cin);
                        StatsBands(x);
                        var o = Slot(SlotOut, (long)st.H * st.W * st.Cout);
                        int P = PieceRows(st.H, st.W, st.Cin);
                        for (int o0 = 0; o0 < st.H; o0 += P)
                        {
                            int o1 = Math.Min(st.H, o0 + P);
                            ConvPiece(x, st.Prefix + "norm_out.", st.Prefix + "conv_out", o.SubView((long)o0 * st.W * st.Cout, (long)(o1 - o0) * st.W * st.Cout), o0, o1, st.Cout);
                        }
                        result = o;
                    }
                    break;
                case StepKind.ToFlat:
                    {
                        var m = Map(st.In, st.H, st.W, st.Cin);
                        var f = Slot(SlotA, (long)st.H * st.W * st.Cin);
                        long rowF = (long)st.W * st.Cin;
                        for (int b = 0; b < m.Count; b++) f.SubView(m.Row0(b) * rowF, m.Rows(b) * rowF).CopyFrom(Band(m, b));
                        result = f;
                    }
                    break;
            }
        }
        return result;
    }

    // every buffer the banded levels need, from the same maps and pieces the run uses: slot -> (buffers, floats each), and the per-piece scratch
    private (Dictionary<int, (int Count, long Floats)> Slots, long Halo, long Short, long Table) PlanBands(List<Step> steps, out long bytes)
    {
        _bandCap = Math.Min(SpawnDev.ILGPU.ML.Ltx.LtxDecodeTiling.Limit(_acc, BandBytesOverride) / 4, BandBytesOverride.HasValue ? long.MaxValue : DefaultBandFloats);
        var slots = new Dictionary<int, (int Count, long Floats)>();
        long halo = 1, shrt = 1, table = 1; int most = 1;
        void Use(BandMap m)
        {
            var e = slots.GetValueOrDefault(m.Slot);
            slots[m.Slot] = (Math.Max(e.Count, m.Count), Math.Max(e.Floats, (long)m.R * m.W * m.C));
            most = Math.Max(most, m.Count);
        }
        foreach (var st in steps)
        {
            if (st.Kind == StepKind.In)
            {
                var m = Map(st.Out, st.H, st.W, st.Cout);
                Use(m);
                if (st.Prefix.Length > 0) table = Math.Max(table, (long)m.R * st.W * 27);
            }
            else if (st.Kind == StepKind.ToFlat) Use(Map(st.In, st.H, st.W, st.Cin));
            else if (st.Kind == StepKind.Down)
            {
                var x = Map(st.In, st.H, st.W, st.Cin); var d = Map(st.Out, st.H / 2, st.W / 2, st.Cin);
                Use(x); Use(d);
                int p = DownPieceRows(d.R, st.W, st.Cin);
                halo = Math.Max(halo, (long)Math.Min(st.H, 2 * p + 1) * st.W * st.Cin);
                table = Math.Max(table, (long)p * (st.W / 2) * 27);
            }
            else if (st.Kind == StepKind.Res)
            {
                var x = Map(st.In, st.H, st.W, st.Cin); var t = Map(BandT, st.H, st.W, st.Cout); var d = Map(st.Out, st.H, st.W, st.Cout);
                Use(x); Use(t); Use(d);
                int p1 = PieceRows(t.R, st.W, st.Cin), p2 = PieceRows(d.R, st.W, Math.Max(st.Cin, st.Cout));
                halo = Math.Max(halo, Math.Max((long)Math.Min(st.H, p1 + 2) * st.W * st.Cin, Math.Max((long)Math.Min(st.H, p2 + 2) * st.W * st.Cout, (long)p2 * st.W * st.Cin)));
                shrt = Math.Max(shrt, (long)p2 * st.W * st.Cout);
                table = Math.Max(table, (long)Math.Max(p1, p2) * st.W * 27);
            }
            else if (st.Kind == StepKind.Up)
            {
                var x = Map(st.In, st.H, st.W, st.Cin); var d = Map(st.Out, 2 * st.H, 2 * st.W, st.Cin);
                Use(x); Use(d);
                int p = UpPieceRows(d.R, st.W, st.Cin);
                halo = Math.Max(halo, (long)Math.Min(st.H, p / 2 + 2) * st.W * st.Cin);
                table = Math.Max(table, (long)p * 2 * st.W * 27);
            }
            else if (st.Kind == StepKind.Out)
            {
                Use(Map(st.In, st.H, st.W, st.Cin));
                int p = PieceRows(st.H, st.W, st.Cin);
                halo = Math.Max(halo, (long)Math.Min(st.H, p + 2) * st.W * st.Cin);
                table = Math.Max(table, (long)p * st.W * 27);
            }
        }
        LastBandCount = most;
        long floats = halo + shrt + table;
        foreach (var e in slots.Values) floats += e.Count * e.Floats;
        bytes = 4 * floats;
        return (slots, halo, shrt, table);
    }

    // allocate what the plan needs; growing frees the old buffers after a full wait (no queued work may still read them)
    private async Task EnsureBandsAsync((Dictionary<int, (int Count, long Floats)> Slots, long Halo, long Short, long Table) plan)
    {
        bool grow = (_halo?.Length ?? 0) < plan.Halo || (_shortPiece?.Length ?? 0) < plan.Short || (_btable?.Length ?? 0) < plan.Table;
        foreach (var (slot, e) in plan.Slots)
            if (!_bands.TryGetValue(slot, out var have) || have.Length < e.Count || have[0].Length < e.Floats) grow = true;
        if (!grow) return;
        await _acc.SynchronizeAsync();
        FreeBands();
        foreach (var (slot, e) in plan.Slots)
        {
            var bufs = new Buf[e.Count];
            for (int b = 0; b < e.Count; b++) bufs[b] = _acc.Allocate1D<float>(e.Floats);
            _bands[slot] = bufs;
        }
        _halo = _acc.Allocate1D<float>(plan.Halo); _shortPiece = _acc.Allocate1D<float>(plan.Short); _btable = _acc.Allocate1D<int>(plan.Table);
    }

    private void FreeBands()
    {
        foreach (var bufs in _bands.Values) foreach (var b in bufs) b.Dispose();
        _bands.Clear();
        _halo?.Dispose(); _shortPiece?.Dispose(); _btable?.Dispose();
        _halo = null; _shortPiece = null; _btable = null;
    }

    private void StatsBands(BandMap m)
    {
        var list = new (FV, int)[m.Count];
        for (int b = 0; b < m.Count; b++) list[b] = (Band(m, b), m.Rows(b) * m.W);
        _k.GroupNormStatsBands(list, m.W, m.C, 32, 1e-6f);
    }

    // the rows [r0, r1) of a banded map into dst (contiguous), GroupNorm + SiLU applied with the last statistics when gn is a norm prefix
    private void Gather(BandMap m, int r0, int r1, FV dst, string? gn)
    {
        long rowF = (long)m.W * m.C;
        for (int b = r0 / m.R; b < m.Count && m.Row0(b) < r1; b++)
        {
            int a = Math.Max(r0, m.Row0(b)), e = Math.Min(r1, m.Row0(b) + m.Rows(b));
            var src = Band(m, b).SubView((a - m.Row0(b)) * rowF, (e - a) * rowF);
            var to = dst.SubView((a - r0) * rowF, (e - a) * rowF);
            if (gn == null) to.CopyFrom(src);
            else if (_w.F32(gn + "weight") is { } g && _w.F32(gn + "bias") is { } bb) _k.GroupNormApply(src, to, g, bb, (e - a) * m.W, m.C, 32, silu: true);
            else _k.GroupNormApply(src, to, _w[gn + "weight"], _w[gn + "bias"], (e - a) * m.W, m.C, 32, silu: true);
        }
    }

    // a 3 x 3 conv (pad 1) of the normalised map x into the output rows [o0, o1) (out: those rows, cout channels)
    private void ConvPiece(BandMap x, string gn, string conv, FV o, int o0, int o1, int cout)
    {
        int i0 = Math.Max(0, o0 - 1), i1 = Math.Min(x.H, o1 + 1);
        var hin = _halo!.View.SubView(0, (long)(i1 - i0) * x.W * x.C);
        Gather(x, i0, i1, hin, gn);
        var tb = _btable!.View.SubView(0, (long)(o1 - o0) * x.W * 27);
        _k.BuildBandTable(tb, i0, x.H, x.W, o0, o1 - o0, x.H, x.W, 3, 1, 1, 1);
        _k.Conv(hin, tb, _w[conv + ".weight"], _w[conv + ".bias"], o, (o1 - o0) * x.W, x.C, cout, 9, exact: true, _w.Lo(conv + ".weight"), _w.Lo(conv + ".bias"));
        _acc.Submit();                                                                     // browser: a piece per command buffer (the ~2 s GPU watchdog)
    }

    private IEnumerable<(int Band, int O0, int O1)> Pieces(BandMap d, int P)
    {
        for (int b = 0; b < d.Count; b++)
            for (int o0 = d.Row0(b), end = d.Row0(b) + d.Rows(b); o0 < end; o0 += P) yield return (b, o0, Math.Min(end, o0 + P));
    }
    private FV PieceView(BandMap d, int b, int o0, int o1) => Band(d, b).SubView((long)(o0 - d.Row0(b)) * d.W * d.C, (long)(o1 - o0) * d.W * d.C);

    /// <summary>ResnetBlock on row bands: x (slot In, cin) -> dst (slot Out, cout) through T; the same values as <see cref="Resnet"/> computes from one band.</summary>
    private void ResBands(Step st)
    {
        string p = st.Prefix; int W = st.W;
        var x = Map(st.In, st.H, W, st.Cin); var t = Map(BandT, st.H, W, st.Cout); var d = Map(st.Out, st.H, W, st.Cout);
        StatsBands(x);
        int p1 = PieceRows(t.R, W, st.Cin);
        foreach (var (b, o0, o1) in Pieces(t, p1)) ConvPiece(x, p + "norm1.", p + "conv1", PieceView(t, b, o0, o1), o0, o1, st.Cout);
        StatsBands(t);
        bool shortcut = _w.Has(p + "nin_shortcut.weight");
        int p2 = PieceRows(d.R, W, Math.Max(st.Cin, st.Cout));
        foreach (var (b, o0, o1) in Pieces(d, p2))
        {
            var dst = PieceView(d, b, o0, o1);
            ConvPiece(t, p + "norm2.", p + "conv2", dst, o0, o1, st.Cout);
            long n = (long)(o1 - o0) * W * st.Cout;
            if (shortcut)
            {
                var xin = _halo!.View.SubView(0, (long)(o1 - o0) * W * st.Cin);
                Gather(x, o0, o1, xin, null);
                var tb = _btable!.View.SubView(0, (long)(o1 - o0) * W * 27);
                _k.BuildBandTable(tb, o0, st.H, W, o0, o1 - o0, st.H, W, 1, 0, 1, 1);
                var sp = _shortPiece!.View.SubView(0, n);
                _k.Conv(xin, tb, _w[p + "nin_shortcut.weight"], _w[p + "nin_shortcut.bias"], sp, (o1 - o0) * W, st.Cin, st.Cout, 1, exact: true, _w.Lo(p + "nin_shortcut.weight"), _w.Lo(p + "nin_shortcut.bias"));
                _k.AddInPlace(dst, sp, n);
            }
            else _k.AddInPlace(dst, PieceView(x, b, o0, o1), n);                          // cin == cout: x has d's bands
        }
    }

    /// <summary>The level's nearest 2x upsample + 3 x 3 conv on row bands: x (H, W) -> dst (2H, 2W).</summary>
    private void UpBands(Step st)
    {
        var x = Map(st.In, st.H, st.W, st.Cin); var d = Map(st.Out, 2 * st.H, 2 * st.W, st.Cin);
        int P = UpPieceRows(d.R, st.W, st.Cin);
        foreach (var (b, o0, o1) in Pieces(d, P))
        {
            var (f, l) = SdKernels.UpsampleSourceRows(st.H, 2 * st.H, o0, o1);
            var hin = _halo!.View.SubView(0, (long)(l + 1 - f) * st.W * st.Cin);
            Gather(x, f, l + 1, hin, null);
            var tb = _btable!.View.SubView(0, (long)(o1 - o0) * 2 * st.W * 27);
            _k.BuildBandTable(tb, f, st.H, st.W, o0, o1 - o0, 2 * st.H, 2 * st.W, 3, 1, 2, 1);
            _k.Conv(hin, tb, _w[st.Prefix + ".weight"], _w[st.Prefix + ".bias"], PieceView(d, b, o0, o1), (o1 - o0) * 2 * st.W, st.Cin, st.Cin, 9, exact: true, _w.Lo(st.Prefix + ".weight"), _w.Lo(st.Prefix + ".bias"));
            _acc.Submit();
        }
    }

    /// <summary>The level's downsample on row bands: pad (0, 1, 0, 1) and a 3 x 3 conv of stride 2, x (H, W) -> dst (H / 2, W / 2).</summary>
    private void DownBands(Step st)
    {
        int oh = st.H / 2, ow = st.W / 2;
        var x = Map(st.In, st.H, st.W, st.Cin); var d = Map(st.Out, oh, ow, st.Cin);
        int P = DownPieceRows(d.R, st.W, st.Cin);
        foreach (var (b, o0, o1) in Pieces(d, P))
        {
            int i0 = 2 * o0, i1 = Math.Min(st.H, 2 * o1 + 1);
            var hin = _halo!.View.SubView(0, (long)(i1 - i0) * st.W * st.Cin);
            Gather(x, i0, i1, hin, null);
            var tb = _btable!.View.SubView(0, (long)(o1 - o0) * ow * 27);
            _k.BuildBandTable(tb, i0, st.H, st.W, o0, o1 - o0, oh, ow, 3, 0, 1, 2);
            _k.Conv(hin, tb, _w[st.Prefix + ".weight"], _w[st.Prefix + ".bias"], PieceView(d, b, o0, o1), (o1 - o0) * ow, st.Cin, st.Cin, 9, exact: true, _w.Lo(st.Prefix + ".weight"), _w.Lo(st.Prefix + ".bias"));
            _acc.Submit();
        }
    }

    /// <summary>
    /// The device memory (bytes) the encoder's full-resolution levels hold for an [H, W] picture (row bands and per-piece scratch, at the band size this
    /// device's buffer limit allows). See <see cref="DecodeBandBytes"/>.
    /// </summary>
    public long EncodeBandBytes(int H, int W)
    {
        PlanBands(DownSteps(H, W, _w.Shape("encoder.conv_in.weight")[1], _w.Shape("encoder.conv_in.weight")[0]), out long bytes);
        return bytes;
    }

    /// <summary>
    /// The device memory (bytes) the decoder's up levels hold for an [h, w] latent: the row bands of the three maps that live at once and the per-piece
    /// scratch, at the band size this device's buffer limit allows. The mid block and the output add about h w (8 C + 3 * 64 * 2) floats more.
    /// A pipeline checks it against the free memory before sampling.
    /// </summary>
    public long DecodeBandBytes(int h, int w)
    {
        int topC = _w.Shape("decoder.conv_in.weight")[0];
        PlanBands(UpSteps(h, w, topC), out long bytes);
        return bytes;
    }

    /// <summary>
    /// Decode to ComfyUI's IMAGE on the device (rule 4): <paramref name="latent"/> [4, h, w] UNSCALED (read, not modified); returns [8h, 8w, 3] channel-last in 0..1
    /// = clamp((x + 1) / 2, 0, 1) (ComfyUI's VAEDecode) in a buffer the caller owns.
    /// </summary>
    public async Task<Buf> DecodeImage01Async(FV latent, int h, int w, CancellationToken cancellationToken = default)
    {
        int f = 1 << (Levels - 1);
        long px = (long)h * f * w * f;
        var img = Slot(SlotHostOut, 3 * px);
        await DecodeAsync(latent, h, w, img, cancellationToken);
        var o = _acc.Allocate1D<float>(3 * px);
        (_ik ??= new ImageTensorKernels(_acc)).ToImage01(img, o.View, 1, (int)px);
        await _acc.SynchronizeAsync();
        return o;
    }

    /// <summary><see cref="EncodeAsync(FV, int, int, FV, CancellationToken)"/> from ComfyUI's IMAGE: <paramref name="image"/> [H, W, 3] channel-last in 0..1 on the device (x * 2 - 1).</summary>
    public async Task EncodeImage01Async(FV image, int H, int W, FV mean, CancellationToken cancellationToken = default)
    {
        if (image.Length != 3L * H * W) throw new ArgumentException($"the IMAGE must be [{H}, {W}, 3]");
        var xin = Slot(SlotHostIn, 3L * H * W);
        (_ik ??= new ImageTensorKernels(_acc)).FromImage01(image, xin, 1, H * W);
        await EncodeAsync(xin, H, W, mean, cancellationToken);
    }
    private ImageTensorKernels? _ik;

    /// <summary>Decode from a host array: <paramref name="latent"/> [4, h, w] UNSCALED; returns [3, 8h, 8w] in [-1, 1] (not clamped).</summary>
    public async Task<float[]> DecodeAsync(float[] latent, int h, int w, CancellationToken cancellationToken = default)
    {
        if (latent.Length != (long)LatentChannels * h * w) throw new ArgumentException($"the latent must be [{LatentChannels}, {h}, {w}]");
        var zin = Slot(SlotHostIn, latent.Length); zin.CopyFromCPU(latent);
        int f = 1 << (Levels - 1);
        var img = Slot(SlotHostOut, 3L * h * f * w * f);
        await DecodeAsync(zin, h, w, img, cancellationToken);
        await _acc.SynchronizeAsync();
        return await img.CopyToHostAsync();
    }

    // ---------------------------------------------------------------------------------------------------
    // encode
    // ---------------------------------------------------------------------------------------------------

    /// <summary>
    /// Encode on the device: <paramref name="image"/> [3, H, W] channel-first in [-1, 1] (H and W multiples of 8); <paramref name="mean"/> receives the posterior mean
    /// [4, H/8, W/8] channel-first, UNSCALED (multiply by <see cref="SdCheckpoint.LatentScale"/> for the sampler).
    /// </summary>
    public async Task EncodeAsync(FV image, int H, int W, FV mean, CancellationToken cancellationToken = default)
    {
        if (!HasEncoder) throw new InvalidOperationException("this checkpoint's VAE has no encoder");
        int f = 1 << (Levels - 1);
        if (H % f != 0 || W % f != 0) throw new ArgumentException($"the picture sides must be multiples of {f}");
        int inC = _w.Shape("encoder.conv_in.weight")[1], c0 = _w.Shape("encoder.conv_in.weight")[0];
        var steps = DownSteps(H, W, inC, c0);
        int Hc = steps[^1].H, Wc = steps[^1].W, C = steps[^1].Cin;
        Slot(SlotA, (long)Hc * Wc * C); Slot(SlotB, (long)Hc * Wc * C);       // the mid block's work slots (latent resolution); the down levels run on row bands
        await EnsureBandsAsync(PlanBands(steps, out _));
        int rows = H * W;
        var xin = Slot(SlotIn, (long)rows * inC);
        _dk.Transpose(image, xin, inC, rows);
        var cur = await RunBandsAsync(steps, xin, cancellationToken);
        cur = Mid("encoder.mid.", cur, Hc, Wc, C, 0, "enc_mid_");
        var n = Slot(SlotNorm, (long)Hc * Wc * C);
        Gn(cur, n, "encoder.norm_out.", Hc * Wc, C, silu: true);
        Tap?.Invoke("enc_norm_out_silu", n, Hc, Wc, C);                     // GroupNorm and SiLU fused: a hook on the reference's norm_out module sees it before the SiLU
        int momC = _w.Shape("encoder.conv_out.weight")[0];
        var mom = Slot(SlotT, (long)Hc * Wc * momC);
        Conv3("encoder.conv_out", n, mom, Hc, Wc, C, momC);
        Tap?.Invoke("enc_conv_out", mom, Hc, Wc, momC);
        var q = mom;
        if (_w.Has("quant_conv.weight"))                     // FLUX.1's autoencoder has none: the moments are encoder.conv_out's output
        {
            q = Slot(SlotOut, (long)Hc * Wc * momC);
            Conv1("quant_conv", mom, q, Hc * Wc, momC, momC, Hc, Wc);
        }
        // the mean is the first half of the moments' channels: channel-last [rows, 2L] -> channel-first [2L, rows], whose first L rows are the mean
        var t = Slot(SlotQkv, (long)Hc * Wc * momC);
        _dk.Transpose(q, t, Hc * Wc, momC);
        mean.SubView(0, (long)LatentChannels * Hc * Wc).CopyFrom(t.SubView(0, (long)LatentChannels * Hc * Wc));
    }

    /// <summary>Encode from a host array: <paramref name="image"/> [3, H, W] in [-1, 1]; returns the UNSCALED posterior mean [4, H/8, W/8].</summary>
    public async Task<float[]> EncodeAsync(float[] image, int H, int W, CancellationToken cancellationToken = default)
    {
        if (image.Length != 3L * H * W) throw new ArgumentException($"the picture must be [3, {H}, {W}]");
        var xin = Slot(SlotHostIn, image.Length); xin.CopyFromCPU(image);
        int f = 1 << (Levels - 1);
        var m = Slot(SlotHostOut, (long)LatentChannels * (H / f) * (W / f));
        await EncodeAsync(xin, H, W, m, cancellationToken);
        await _acc.SynchronizeAsync();
        return await m.CopyToHostAsync();
    }

    public void Dispose()
    {
        foreach (var b in _slots.Values) b.Dispose();
        _slots.Clear();
        foreach (var b in _hslots.Values) b.Dispose();
        _hslots.Clear();
        foreach (var r in _retired) r.Dispose();
        _retired.Clear();
        FreeBands();
        foreach (var t in _tables.Values) t.Dispose();
        _tables.Clear();
        if (_ownsWeights) _w.Dispose();
        _dk.Dispose();
        _k.Dispose();
    }
}
