using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;
using System.Runtime.InteropServices;
using FV = ILGPU.Runtime.ArrayView1D<float, ILGPU.Stride1D.Dense>;

namespace SpawnDev.ILGPU.ML.Qwen3Tts;

/// <summary>
/// The Qwen3-TTS 12 Hz speech tokenizer's DECODER (the vocoder): 16 codes per 80 ms frame → 24 kHz audio, 1920 samples per frame. Its weights are in
/// cstr's qwen3-tts-tokenizer-12hz GGUF (general.architecture = "qwen3tts_tokenizer", codec.dec.*), not in the talker's file.
/// <list type="number">
/// <item>Split RVQ: codebook 0 → a 1×1 conv, codebooks 1..15 summed → another 1×1 conv, added (codebooks are stored already divided by their usage).</item>
/// <item>pre_conv: causal conv k3, 512 → 1024.</item>
/// <item>A transformer, 512 wide: in_proj, 8 layers (RMSNorm, 16 heads × 64, NeoX RoPE θ 1e4, causal attention over a 72-frame window, SwiGLU, a learned
/// per-channel scale on both residual branches), final RMSNorm, out_proj back to 1024.</item>
/// <item>Twice: causal transposed conv ×2, then a ConvNeXt block (depthwise causal conv k7, LayerNorm, 1024 → 4096 → 1024 with exact GELU, scaled residual).</item>
/// <item>in_conv k7 1024 → 1536, then four blocks of Snake, causal transposed conv ×r (r = 8, 5, 4, 3; the channels halve) and three residual units
/// (Snake, conv k7 dilated 1 / 3 / 9, Snake, conv k1, added); Snake, out_conv k7 → 1 channel, clamped to [-1, 1].</item>
/// </list>
/// Every convolution is causal: zero padding on the left only, and the transposed ones drop their last K − stride samples. Snake is
/// x + sin²(e^a·x) / (e^b + 1e-9), from the log-scale parameters as stored. Convolution weights are in PyTorch's order (conv [out, in/groups, k],
/// transposed [in, out, k]), the order <see cref="Conv1DKernel"/> and <see cref="ConvTranspose1DKernel"/> read, and go to the device as F32; the
/// transformer's and ConvNeXt's linear layers stay quantized (<see cref="FusedDequantMatMul"/>). Activations are channel-major [C, T] on the conv side
/// and sequence-major [T, C] in the transformer and the ConvNeXt MLP.
/// <para>Checked against the reference decoder (QwenTtsPort's CodecDecoder, 54 dB against Qwen's ONNX export): all 253 of cstr's codec.dec.* tensors equal
/// the reference's after the layout changes above.</para>
/// </summary>
public sealed class Qwen3TtsCodec : IDisposable
{
    sealed record Conv(MemoryBuffer1D<float, Stride1D.Dense> W, MemoryBuffer1D<float, Stride1D.Dense> B, int Cin, int Cout, int K);
    sealed record Linear((MemoryBuffer1D<byte, Stride1D.Dense> Buf, GGMLType Type) W, MemoryBuffer1D<float, Stride1D.Dense>? B, int Cin, int Cout);
    sealed record Snake(MemoryBuffer1D<float, Stride1D.Dense> Alpha, MemoryBuffer1D<float, Stride1D.Dense> InvBeta);
    sealed record Layer(MemoryBuffer1D<float, Stride1D.Dense> AttnNorm, Linear Q, Linear K, Linear V, Linear O, MemoryBuffer1D<float, Stride1D.Dense> AttnScale,
        MemoryBuffer1D<float, Stride1D.Dense> FfnNorm, Linear Gate, Linear Up, Linear Down, MemoryBuffer1D<float, Stride1D.Dense> FfnScale);
    sealed record UpStage(Conv TConv, int Stride, Conv Dw, MemoryBuffer1D<float, Stride1D.Dense> NormW, MemoryBuffer1D<float, Stride1D.Dense> NormB, Linear Pw1, Linear Pw2,
        MemoryBuffer1D<float, Stride1D.Dense> Gamma);
    sealed record Residual(Snake Act1, Conv Conv1, int Dilation, Snake Act2, Conv Conv2);
    sealed record DecBlock(Snake Act, Conv TConv, int Stride, Residual[] Units);

    readonly Accelerator _acc;
    readonly List<IDisposable> _owned;
    readonly MemoryBuffer1D<float, Stride1D.Dense> _books;
    readonly Conv _firstProj, _restProj, _preConv, _inConv, _outConv;
    readonly Linear _inProj, _outProj;
    readonly Layer[] _layers;
    readonly MemoryBuffer1D<float, Stride1D.Dense> _finalNorm;
    readonly UpStage[] _up;
    readonly DecBlock[] _blocks;
    readonly Snake _outSnake;
    readonly int _heads, _headDim, _window;
    readonly float _ropeTheta, _rmsEps;

    readonly Conv1DKernel _conv;
    readonly ConvTranspose1DKernel _tconv;
    readonly FusedDequantMatMul _matmul;
    readonly ElementWiseKernels _ew;
    readonly ActivationKernels _act;
    readonly NormalizationKernels _norm;
    readonly LayerNormKernel _ln;
    readonly RoPEKernel _rope;
    readonly FusedAttentionKernel _attn;
    readonly TransposeKernel _transpose;
    readonly SnakeKernel _snake;
    readonly Action<Index1D, FV, FV, FV, int, int, int, int, int> _sumCodes;
    readonly Action<Index1D, FV, FV> _add;
    readonly Action<Index1D, FV, FV, FV, int> _scaleAdd;
    readonly Action<Index1D, FV, FV, FV, int, int> _scaleAddTransposed;
    readonly Action<Index1D, FV> _clamp;

    /// <summary>Codebooks per frame (16).</summary>
    public int Codebooks { get; }
    /// <summary>Codes per codebook (2048).</summary>
    public int CodebookSize { get; }
    /// <summary>Output samples per frame: the product of every upsampling stride (1920).</summary>
    public int SamplesPerFrame { get; }
    /// <summary>Output sample rate (24000).</summary>
    public int SampleRate { get; }

    Qwen3TtsCodec(Accelerator acc, List<IDisposable> owned, MemoryBuffer1D<float, Stride1D.Dense> books, int codebooks, int codebookSize,
        Conv firstProj, Conv restProj, Conv preConv, Linear inProj, Layer[] layers, MemoryBuffer1D<float, Stride1D.Dense> finalNorm, Linear outProj,
        UpStage[] up, Conv inConv, DecBlock[] blocks, Snake outSnake, Conv outConv, int heads, int headDim, int window, float ropeTheta, float rmsEps, int sampleRate)
    {
        _acc = acc; _owned = owned; _books = books; Codebooks = codebooks; CodebookSize = codebookSize;
        _firstProj = firstProj; _restProj = restProj; _preConv = preConv; _inProj = inProj; _layers = layers; _finalNorm = finalNorm; _outProj = outProj;
        _up = up; _inConv = inConv; _blocks = blocks; _outSnake = outSnake; _outConv = outConv;
        _heads = heads; _headDim = headDim; _window = window; _ropeTheta = ropeTheta; _rmsEps = rmsEps; SampleRate = sampleRate;
        SamplesPerFrame = up.Aggregate(1, (a, u) => a * u.Stride) * blocks.Aggregate(1, (a, b) => a * b.Stride);

        _conv = new Conv1DKernel(acc); _tconv = new ConvTranspose1DKernel(acc); _matmul = new FusedDequantMatMul(acc);
        _ew = new ElementWiseKernels(acc); _act = new ActivationKernels(acc); _norm = new NormalizationKernels(acc); _ln = new LayerNormKernel(acc);
        _rope = new RoPEKernel(acc, ropeTheta); _attn = new FusedAttentionKernel(acc); _transpose = new TransposeKernel(acc); _snake = new SnakeKernel(acc);
        _sumCodes = acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, FV, int, int, int, int, int>(SumCodesImpl);
        _add = acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV>(AddImpl);
        _scaleAdd = acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, FV, int>(ScaleAddImpl);
        _scaleAddTransposed = acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, FV, int, int>(ScaleAddTransposedImpl);
        _clamp = acc.LoadAutoGroupedStreamKernel<Index1D, FV>(ClampImpl);
    }

    /// <summary>Load the decoder from cstr's speech-tokenizer GGUF. Sizes come from the tensor shapes; the strides, attention window, head size, RoPE base and
    /// RMSNorm epsilon from its qwen3tts_codec.dec.* keys (Qwen's values when a key is missing). The stream must be seekable; it is only read here.</summary>
    public static async Task<Qwen3TtsCodec> LoadAsync(Accelerator acc, Stream gguf, GGUFModel? header = null, CancellationToken ct = default)
    {
        if (!gguf.CanSeek) throw new ArgumentException("the GGUF stream must be seekable: each tensor is read at its offset", nameof(gguf));
        header ??= await GGUFParser.ParseHeaderAsync(gguf, ct).ConfigureAwait(false);
        const string P = "codec.dec.", M = "qwen3tts_codec.dec.";
        if (header.FindTensor(P + "rvq_first.codebook") == null)
            throw new NotSupportedException($"{header.Name}: no {P}rvq_first.codebook; the codec is read from cstr's qwen3-tts-tokenizer-12hz GGUF (general.architecture = \"qwen3tts_tokenizer\")");
        var owned = new List<IDisposable>();

        GGUFTensorInfo Find(string name) => header.FindTensor(name) ?? throw new InvalidDataException($"{header.Name}: no {name}");
        long[] Dims(string name) => Find(name).Dimensions.Select(d => (long)d).ToArray();
        int Int(string key, int fallback) => header.Metadata.TryGetValue(key, out var v) && v is not null && v is not string && v is not System.Collections.IEnumerable ? Convert.ToInt32(v) : fallback;
        float Float(string key, float fallback) => header.Metadata.TryGetValue(key, out var v) && v is not null && v is not string && v is not System.Collections.IEnumerable ? Convert.ToSingle(v) : fallback;
        int[] Ints(string key, int[] fallback) => header.Metadata.TryGetValue(key, out var v) && v is System.Collections.IEnumerable e && v is not string
            ? e.Cast<object>().Select(o => Convert.ToInt32(o)).ToArray() : fallback;

        async Task<float[]> Host(string name)
        {
            var t = Find(name);
            long n = t.Dimensions.Aggregate(1L, (a, b) => a * (long)b);
            var bytes = new byte[GGMLTypes.TypeSize(t.Type, n)];
            gguf.Seek(header.GetTensorDataOffset(t), SeekOrigin.Begin);
            await gguf.ReadExactlyAsync(bytes, ct).ConfigureAwait(false);
            return t.Type switch
            {
                GGMLType.F32 => MemoryMarshal.Cast<byte, float>(bytes).ToArray(),
                GGMLType.F16 => MemoryMarshal.Cast<byte, System.Half>(bytes).ToArray().Select(h => (float)h).ToArray(),
                _ => throw new NotSupportedException($"{name} is {t.Type}; the codec reads its convolutions and vectors as F32 or F16"),
            };
        }
        async Task<MemoryBuffer1D<float, Stride1D.Dense>> Up(float[] data) { var b = acc.Allocate1D(data); owned.Add(b); await Task.CompletedTask; return b; }
        async Task<MemoryBuffer1D<float, Stride1D.Dense>> Vec(string name, int length)
        {
            var d = Dims(name);
            if (d.Aggregate(1L, (a, b) => a * b) != length) throw new InvalidDataException($"{name} is [{string.Join(",", d)}], not {length} long");
            return await Up(await Host(name));
        }
        // conv [K, Cin/groups, Cout] innermost first = PyTorch [Cout, Cin/groups, K]; transposed [K, Cout, Cin] = [Cin, Cout, K]; out_conv drops its Cout of 1.
        async Task<Conv> ConvW(string w, string b, bool transposed = false)
        {
            var d = Dims(w);
            int K = (int)d[0], Cin, Cout;
            if (d.Length == 2) { Cin = (int)d[1]; Cout = 1; }
            else if (transposed) { Cout = (int)d[1]; Cin = (int)d[2]; }
            else { Cin = (int)d[1]; Cout = (int)d[2]; }
            var wb = await Up(await Host(w));
            var bb = b == "" ? await Up(new float[Cout]) : await Vec(b, Cout);
            return new Conv(wb, bb, Cin, Cout, K);
        }
        async Task<Linear> Lin(string w, string? b, int cin, int cout)
        {
            var t = Find(w);
            if (t.Dimensions[0] != cin || t.Dimensions[1] != cout) throw new InvalidDataException($"{w} is [{string.Join(",", t.Dimensions)}], not [{cin},{cout}]");
            if (!FusedDequantMatMul.Accepts(t.Type)) throw new NotSupportedException($"{w} is {t.Type}, which the quantized matmul does not read");
            long n = GGMLTypes.TypeSize(t.Type, (long)cin * cout);
            var buf = acc.Allocate1D<byte>((n + 3) / 4 * 4);     // padded: the kernels read the blocks as int words
            owned.Add(buf);
            gguf.Seek(header.GetTensorDataOffset(t), SeekOrigin.Begin);
            await buf.View.SubView(0, n).CopyFromStreamAsync(gguf, 16 << 20, ct).ConfigureAwait(false);
            return new Linear((buf, t.Type), b == null ? null : await Vec(b, cout), cin, cout);
        }
        async Task<Snake> SnakeW(string a, string b, int channels)
        {
            var alpha = (await Host(a)).Select(MathF.Exp).ToArray();
            var invBeta = (await Host(b)).Select(x => 1f / (MathF.Exp(x) + 1e-9f)).ToArray();
            if (alpha.Length != channels || invBeta.Length != channels) throw new InvalidDataException($"{a} / {b} are not {channels} long");
            return new Snake(await Up(alpha), await Up(invBeta));
        }

        try
        {
            // 1. RVQ: all codebooks in one buffer [Q][size][dim].
            var cb0 = Dims(P + "rvq_first.codebook");
            int cbDim = (int)cb0[0], cbSize = (int)cb0[1];
            int rest = 0;
            while (header.FindTensor($"{P}rvq_rest.{rest}.codebook") != null) rest++;
            int Q = rest + 1;
            var books = new float[(long)Q * cbSize * cbDim];
            for (int q = 0; q < Q; q++)
            {
                string name = q == 0 ? P + "rvq_first.codebook" : $"{P}rvq_rest.{q - 1}.codebook";
                var d = Dims(name);
                if (d[0] != cbDim || d[1] != cbSize) throw new InvalidDataException($"{name} is [{string.Join(",", d)}], not [{cbDim},{cbSize}]");
                (await Host(name)).CopyTo(books, (long)q * cbSize * cbDim);
            }
            var booksBuf = await Up(books);
            var firstProj = await ConvW(P + "rvq_first.out_proj_w", "");
            var restProj = await ConvW(P + "rvq_rest.out_proj_w", "");
            if (firstProj.Cin != cbDim || restProj.Cin != cbDim || restProj.Cout != firstProj.Cout || firstProj.K != 1)
                throw new InvalidDataException($"{header.Name}: the RVQ output projections do not take {cbDim} to one width");

            // 2. pre_conv
            var preConv = await ConvW(P + "pre_conv_w", P + "pre_conv_b");
            if (preConv.Cin != firstProj.Cout) throw new InvalidDataException($"{header.Name}: pre_conv takes {preConv.Cin}, the RVQ gives {firstProj.Cout}");
            int latent = preConv.Cout;

            // 3. transformer
            const string X = P + "xfmr.";
            int hidden = (int)Dims(X + "in_proj_w")[1];
            var inProj = await Lin(X + "in_proj_w", X + "in_proj_b", latent, hidden);
            int qkv = (int)Dims(X + "blk.0.attn_q_w")[1], ffn = (int)Dims(X + "blk.0.ffn_gate_w")[1];
            int headDim = Int(M + "head_dim", 64);
            if (qkv % headDim != 0) throw new InvalidDataException($"{header.Name}: attention width {qkv} is not a whole number of {headDim}-wide heads");
            int layerCount = 0;
            while (header.FindTensor($"{X}blk.{layerCount}.attn_q_w") != null) layerCount++;
            var layers = new Layer[layerCount];
            for (int l = 0; l < layerCount; l++)
            {
                string p = $"{X}blk.{l}.";
                layers[l] = new Layer(await Vec(p + "attn_norm_w", hidden), await Lin(p + "attn_q_w", null, hidden, qkv), await Lin(p + "attn_k_w", null, hidden, qkv),
                    await Lin(p + "attn_v_w", null, hidden, qkv), await Lin(p + "attn_o_w", null, qkv, hidden), await Vec(p + "attn_ls_w", hidden),
                    await Vec(p + "ffn_norm_w", hidden), await Lin(p + "ffn_gate_w", null, hidden, ffn), await Lin(p + "ffn_up_w", null, hidden, ffn),
                    await Lin(p + "ffn_down_w", null, ffn, hidden), await Vec(p + "ffn_ls_w", hidden));
            }
            var finalNorm = await Vec(X + "norm_w", hidden);
            var outProj = await Lin(X + "out_proj_w", X + "out_proj_b", hidden, latent);

            // 4. upsampling: transposed conv (kernel = stride) + ConvNeXt
            int upCount = 0;
            while (header.FindTensor($"{P}up.{upCount}.tconv_w") != null) upCount++;
            var ratios = Ints(M + "upsampling_ratios", Enumerable.Repeat(2, upCount).ToArray());
            if (ratios.Length != upCount) throw new InvalidDataException($"{header.Name}: {upCount} upsampling stages, {ratios.Length} ratios");
            var up = new UpStage[upCount];
            for (int u = 0; u < upCount; u++)
            {
                string p = $"{P}up.{u}.";
                var tc = await ConvW(p + "tconv_w", p + "tconv_b", transposed: true);
                var dw = await ConvW(p + "cnx.dw_w", p + "cnx.dw_b");
                if (tc.Cin != latent || tc.Cout != latent || dw.Cin != 1 || dw.Cout != latent) throw new InvalidDataException($"{header.Name}: upsampling stage {u} is not {latent} wide");
                int mid = (int)Dims(p + "cnx.pw1_w")[1];
                up[u] = new UpStage(tc, ratios[u], dw, await Vec(p + "cnx.norm_w", latent), await Vec(p + "cnx.norm_b", latent),
                    await Lin(p + "cnx.pw1_w", p + "cnx.pw1_b", latent, mid), await Lin(p + "cnx.pw2_w", p + "cnx.pw2_b", mid, latent), await Vec(p + "cnx.gamma", latent));
            }

            // 5. decoder blocks
            var inConv = await ConvW(P + "in_conv_w", P + "in_conv_b");
            if (inConv.Cin != latent) throw new InvalidDataException($"{header.Name}: in_conv takes {inConv.Cin}, the upsampler gives {latent}");
            int blockCount = 0;
            while (header.FindTensor($"{P}blk.{blockCount}.tconv_w") != null) blockCount++;
            var rates = Ints(M + "upsample_rates", new[] { 8, 5, 4, 3 });
            if (rates.Length != blockCount) throw new InvalidDataException($"{header.Name}: {blockCount} decoder blocks, {rates.Length} upsample rates");
            var blocks = new DecBlock[blockCount];
            int C = inConv.Cout;
            for (int b = 0; b < blockCount; b++)
            {
                string p = $"{P}blk.{b}.";
                var act = await SnakeW(p + "snake_a", p + "snake_b", C);
                var tc = await ConvW(p + "tconv_w", p + "tconv_b", transposed: true);
                if (tc.Cin != C || tc.K < rates[b]) throw new InvalidDataException($"{header.Name}: decoder block {b} transposed conv is [{tc.K},{tc.Cout},{tc.Cin}] for {C} channels at rate {rates[b]}");
                C = tc.Cout;
                int unitCount = 0;
                while (header.FindTensor($"{p}res.{unitCount}.conv1_w") != null) unitCount++;
                var units = new Residual[unitCount];
                for (int r = 0; r < unitCount; r++)
                {
                    string q = $"{p}res.{r}.";
                    units[r] = new Residual(await SnakeW(q + "act1_a", q + "act1_b", C), await ConvW(q + "conv1_w", q + "conv1_b"),
                        (int)Math.Pow(3, r), await SnakeW(q + "act2_a", q + "act2_b", C), await ConvW(q + "conv2_w", q + "conv2_b"));
                }
                blocks[b] = new DecBlock(act, tc, rates[b], units);
            }
            var outSnake = await SnakeW(P + "out_snake_a", P + "out_snake_b", C);
            var outConv = await ConvW(P + "out_conv_w", P + "out_conv_b");
            if (outConv.Cin != C || outConv.Cout != 1) throw new InvalidDataException($"{header.Name}: out_conv is {outConv.Cin} → {outConv.Cout}, want {C} → 1");

            return new Qwen3TtsCodec(acc, owned, booksBuf, Q, cbSize, firstProj, restProj, preConv, inProj, layers, finalNorm, outProj, up, inConv, blocks, outSnake, outConv,
                qkv / headDim, headDim, Int(M + "sliding_window", 72), Float(M + "rope_theta", 10000f), Float(M + "rms_norm_eps", 1e-5f),
                Int("qwen3tts_codec.output_sample_rate", 24000));
        }
        catch
        {
            foreach (var o in owned) o.Dispose();
            throw;
        }
    }

    /// <summary>
    /// codes[q][t] (<see cref="Codebooks"/> rows of frames, each 0 .. <see cref="CodebookSize"/> − 1) → the waveform, frames × <see cref="SamplesPerFrame"/>
    /// samples in [-1, 1]. The whole sequence is decoded at once (the attention window and the causal convolutions only look back).
    /// </summary>
    public async Task<float[]> DecodeAsync(int[][] codes)
    {
        if (codes.Length != Codebooks) throw new ArgumentException($"{codes.Length} codebooks, the decoder reads {Codebooks}", nameof(codes));
        int T = codes[0].Length;
        if (T == 0) return Array.Empty<float>();
        var flat = new float[Codebooks * T];
        for (int q = 0; q < Codebooks; q++)
        {
            if (codes[q].Length != T) throw new ArgumentException($"codebook {q} has {codes[q].Length} frames, codebook 0 has {T}", nameof(codes));
            for (int t = 0; t < T; t++)
            {
                int c = codes[q][t];
                if ((uint)c >= (uint)CodebookSize) throw new ArgumentOutOfRangeException(nameof(codes), $"code {c} at codebook {q}, frame {t}");
                flat[q * T + t] = c;
            }
        }

        var temp = new List<MemoryBuffer1D<float, Stride1D.Dense>>();
        FV Scratch(long n) { var b = _acc.Allocate1D<float>(Math.Max(n, 1)); temp.Add(b); return b.View.SubView(0, n); }
        try
        {
            var codesBuf = _acc.Allocate1D(flat); temp.Add(codesBuf);
            int cbDim = _firstProj.Cin, vq = _firstProj.Cout;

            // 1. RVQ
            var look = Scratch((long)cbDim * T);
            var x = Scratch((long)vq * T); var y = Scratch((long)vq * T);
            _sumCodes(cbDim * T, _books.View, codesBuf.View, look, T, CodebookSize, cbDim, 0, 1);
            ConvCausal(look, _firstProj, x, T);
            _sumCodes(cbDim * T, _books.View, codesBuf.View, look, T, CodebookSize, cbDim, 1, Codebooks);
            ConvCausal(look, _restProj, y, T);
            _add(vq * T, x, y);

            // 2. pre_conv → [latent, T]
            int latent = _preConv.Cout;
            var lat = Scratch((long)latent * T);
            ConvCausal(x, _preConv, lat, T);

            // 3. transformer, sequence-major
            int hidden = _inProj.Cout, qkv = _heads * _headDim, ffn = _layers.Length > 0 ? _layers[0].Gate.Cout : 1;
            var seq = Scratch((long)T * latent);
            _transpose.Transpose(lat, seq, new[] { latent, T }, new[] { 1, 0 });
            var h = Scratch((long)T * hidden); var n = Scratch((long)T * hidden); var o = Scratch((long)T * hidden);
            var q = Scratch((long)T * qkv); var k = Scratch((long)T * qkv); var qr = Scratch((long)T * qkv); var kr = Scratch((long)T * qkv); var v = Scratch((long)T * qkv); var att = Scratch((long)T * qkv);
            var gate = Scratch((long)T * ffn); var upv = Scratch((long)T * ffn); var mid = Scratch((long)T * ffn);
            Mul(seq, _inProj, h, T);
            foreach (var L in _layers)
            {
                _norm.RMSNorm(h, n, L.AttnNorm.View, T, hidden, _rmsEps);
                Mul(n, L.Q, q, T); Mul(n, L.K, k, T); Mul(n, L.V, v, T);
                _rope.Apply(q, qr, T * _heads, _headDim, 0, _ropeTheta, _headDim, interleaved: false, rowsPerPosition: _heads);
                _rope.Apply(k, kr, T * _heads, _headDim, 0, _ropeTheta, _headDim, interleaved: false, rowsPerPosition: _heads);
                _attn.Forward(qr, kr, v, att, _heads, _heads, T, T, _headDim, causal: true, window: _window, kvOffset: 0, scale: 0f,
                    seqMajorOut: true, seqMajorQ: true, seqMajorKV: true);
                Mul(att, L.O, o, T);
                _scaleAdd(T * hidden, h, o, L.AttnScale.View, hidden);
                _norm.RMSNorm(h, n, L.FfnNorm.View, T, hidden, _rmsEps);
                Mul(n, L.Gate, gate, T); Mul(n, L.Up, upv, T);
                _act.SwiGLU(gate, upv, mid, T * ffn);
                Mul(mid, L.Down, o, T);
                _scaleAdd(T * hidden, h, o, L.FfnScale.View, hidden);
            }
            _norm.RMSNorm(h, n, _finalNorm.View, T, hidden, _rmsEps);
            Mul(n, _outProj, seq, T);
            _transpose.Transpose(seq, lat, new[] { T, latent }, new[] { 1, 0 });

            // 4. upsampling, channel-major
            var cur = lat; int C = latent;
            foreach (var u in _up)
            {
                var z = Scratch((long)C * T * u.Stride);
                TConvCausal(cur, u.TConv, z, T, u.Stride);
                T *= u.Stride; cur = z;
                var dw = Scratch((long)C * T);
                _conv.Forward(cur, u.Dw.W.View, u.Dw.B.View, dw, C, T, C, u.Dw.K, stride: 1, padding: u.Dw.K - 1, dilation: 1, groups: C, batch: 1, outputLength: T);
                var rows = Scratch((long)T * C);
                _transpose.Transpose(dw, rows, new[] { C, T }, new[] { 1, 0 });
                _ln.Forward(rows, dw, u.NormW.View, u.NormB.View, T, C, 1e-6f);     // dw now holds [T, C]
                var wide = Scratch((long)T * u.Pw1.Cout);
                Mul(dw, u.Pw1, wide, T);
                _ew.GELUInPlace(wide, T * u.Pw1.Cout);
                Mul(wide, u.Pw2, rows, T);
                _scaleAddTransposed(C * T, cur, rows, u.Gamma.View, C, T);
            }

            // 5. decoder
            var dec = Scratch((long)_inConv.Cout * T);
            ConvCausal(cur, _inConv, dec, T);
            cur = dec; C = _inConv.Cout;
            foreach (var b in _blocks)
            {
                ApplySnake(cur, cur, b.Act, C, T);
                int Cout = b.TConv.Cout;
                var z = Scratch((long)Cout * T * b.Stride);
                TConvCausal(cur, b.TConv, z, T, b.Stride);
                T *= b.Stride; C = Cout; cur = z;
                var snakeOut = Scratch((long)C * T); var convOut = Scratch((long)C * T);
                foreach (var r in b.Units)
                {
                    ApplySnake(cur, snakeOut, r.Act1, C, T);
                    ConvCausal(snakeOut, r.Conv1, convOut, T, r.Dilation);
                    ApplySnake(convOut, convOut, r.Act2, C, T);
                    ConvCausal(convOut, r.Conv2, snakeOut, T);
                    _add(C * T, cur, snakeOut);
                }
            }
            ApplySnake(cur, cur, _outSnake, C, T);
            var wav = Scratch(T);
            ConvCausal(cur, _outConv, wav, T);
            _clamp(T, wav);
            return await SpawnDev.ILGPU.SpawnDevContextExtensions.CopyToHostAsync<float>(wav);
        }
        finally
        {
            foreach (var b in temp) b.Dispose();
        }
    }

    /// <summary>Causal conv, stride 1: K − 1 dilated taps of zeros on the left only (the right padding the symmetric form would add is cut by the output length).</summary>
    void ConvCausal(FV x, Conv c, FV y, int T, int dilation = 1)
        => _conv.Forward(x, c.W.View, c.B.View, y, c.Cin, T, c.Cout, c.K, stride: 1, padding: (c.K - 1) * dilation, dilation: dilation, groups: 1, batch: 1, outputLength: T);

    /// <summary>Causal transposed conv: the full output, (T − 1)·s + K, without its last K − s samples = T·s.</summary>
    void TConvCausal(FV x, Conv c, FV y, int T, int stride)
        => _tconv.Forward(x, c.W.View, c.B.View, y, 1, c.Cin, T, c.Cout, c.K, stride: stride, padBegin: 0, padEnd: c.K - stride);

    void Mul(FV x, Linear l, FV y, int rows)
    {
        _matmul.Forward(x, l.W.Buf.View, y, rows, l.Cin, l.Cout, l.W.Type);
        if (l.B != null) _ew.AddBias(y, l.B.View, rows * l.Cout, l.Cout);
    }

    /// <summary>dst[d, t] = Σ over codebooks q0 .. q1 − 1 of books[q][codes[q, t]][d]: the RVQ lookup, written channel-major.</summary>
    static void SumCodesImpl(Index1D i, FV books, FV codes, FV dst, int T, int size, int dim, int q0, int q1)
    {
        int d = i / T, t = i - d * T;
        float s = 0f;
        for (int q = q0; q < q1; q++) s += books[(q * size + (int)codes[q * T + t]) * dim + d];
        dst[i] = s;
    }

    /// <summary>Snake on channel-major [C, T] (<see cref="SnakeKernel"/>). x and y may be the same view.</summary>
    void ApplySnake(FV x, FV y, Snake act, int C, int T)
    {
        long n = (long)C * T;
        _snake.Forward(x.SubView(0, n), y.SubView(0, n), act.Alpha.View, act.InvBeta.View, C, T);
    }

    static void AddImpl(Index1D i, FV acc, FV x) => acc[i] += x[i];

    /// <summary>Sequence-major [T, C]: h += scale[c]·o (a layer-scaled residual).</summary>
    static void ScaleAddImpl(Index1D i, FV h, FV o, FV scale, int C) => h[i] += scale[i % C] * o[i];

    /// <summary>x channel-major [C, T] += gamma[c]·z[t, c] with z sequence-major (the ConvNeXt residual).</summary>
    static void ScaleAddTransposedImpl(Index1D i, FV x, FV z, FV gamma, int C, int T)
    {
        int c = i / T, t = i - c * T;
        x[i] += gamma[c] * z[t * C + c];
    }

    static void ClampImpl(Index1D i, FV x)
    {
        float v = x[i];
        x[i] = v < -1f ? -1f : v > 1f ? 1f : v;
    }

    public void Dispose()
    {
        foreach (var o in _owned) o.Dispose();
        _conv.Dispose(); _tconv.Dispose(); _matmul.Dispose(); _ew.Dispose(); _norm.Dispose(); _ln.Dispose(); _rope.Dispose(); _attn.Dispose(); _transpose.Dispose();
    }
}
