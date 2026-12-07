using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Trellis2;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// <see cref="DiTKernels.Linear"/> in row chunks (12-07 audit: past int.MaxValue elements its fallback's int M * N extent wrapped silently; FLUX.2's single-block projection is 27,648 wide)
    /// against one call, with the chunk limit lowered so the chunked path runs at a size a device holds: 300 rows in chunks of 70 (the last 20, still on the same kernel family: GEMV is below
    /// 4 rows, the tensor cores from 16), bias and GELU on. Bit for bit: each row is the same sum in either case. Red check: a chunk loop that skips its last partial chunk leaves rows at zero.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task DiT_Linear_RowChunks_MatchOneCall() => await RunTest(async accelerator =>
    {
        const int M = 300, K = 256, N = 192;
        var rng = new Random(9);
        var x = new float[M * K]; for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);
        var wf = new BFloat16[N * K]; for (int i = 0; i < wf.Length; i++) wf[i] = (BFloat16)(float)((rng.NextDouble() * 2 - 1) * 0.1);
        var bf = new BFloat16[N]; for (int i = 0; i < N; i++) bf[i] = (BFloat16)(float)(rng.NextDouble() - 0.5);
        var dk = new DiTKernels(accelerator);
        using var xd = accelerator.Allocate1D(x); using var wd = accelerator.Allocate1D(wf); using var bd = accelerator.Allocate1D(bf);
        using var whole = accelerator.Allocate1D<float>(M * N); using var chunked = accelerator.Allocate1D<float>(M * N); using var byWork = accelerator.Allocate1D<float>(M * N);
        long saved = DiTKernels.LinearChunkElements, savedWork = DiTKernels.MaxLinearFlopsPerSubmit;
        try
        {
            dk.Linear(xd.View, wd.View, bd.View, whole.View, M, K, N, DiTKernels.Act.GeluTanh);
            DiTKernels.LinearChunkElements = 70L * K;                                       // rows = 70K / max(K, N) = 70
            dk.Linear(xd.View, wd.View, bd.View, chunked.View, M, K, N, DiTKernels.Act.GeluTanh);
            DiTKernels.LinearChunkElements = saved;
            DiTKernels.MaxLinearFlopsPerSubmit = 70L * 2 * K * N;                           // browser: 70 rows a command buffer (the GPU watchdog cap); desktop: no effect
            dk.Linear(xd.View, wd.View, bd.View, byWork.View, M, K, N, DiTKernels.Act.GeluTanh);
        }
        finally { DiTKernels.LinearChunkElements = saved; DiTKernels.MaxLinearFlopsPerSubmit = savedWork; }
        await accelerator.SynchronizeAsync();
        var a = await whole.View.CopyToHostAsync(); var b = await chunked.View.CopyToHostAsync(); var c = await byWork.View.CopyToHostAsync();
        int differ = 0, differWork = 0; double mag = 0;
        for (int i = 0; i < a.Length; i++)
        {
            if (BitConverter.SingleToInt32Bits(a[i]) != BitConverter.SingleToInt32Bits(b[i])) differ++;
            if (BitConverter.SingleToInt32Bits(a[i]) != BitConverter.SingleToInt32Bits(c[i])) differWork++;
            mag = Math.Max(mag, Math.Abs(a[i]));
        }
        string line = $"{M} x {K} -> {N} in chunks of 70 rows: {differ} of {a.Length} values differ; by the per-submit work cap: {differWork} differ (max |x| {mag:F3})";
        Console.WriteLine("[DiT] linear row chunks " + accelerator.AcceleratorType + ": " + line);
        if (differ != 0 || differWork != 0 || mag < 0.01) throw new Exception("chunked Linear differs from one call: " + line);
        return line;
    });
    /// <summary>
    /// <see cref="SparseKernels.ConvTaps"/> under the browser's per-submit work cap (12-07: an LTX VAE convolution at 704x480 x 121 is ~2.3 TFLOP in one command buffer, past the
    /// Windows GPU watchdog on an RTX 2060): 500 output rows, 27 taps (some -1: padding), 64 -> 32 channels, the cap forced to 70 rows a submission, against the same call uncapped.
    /// Bit for bit (each output row reads its own table rows). On desktop the cap does not apply: the two calls are the same.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task ConvTaps_BrowserSubmitChunks_MatchOneCall() => await RunTest(async accelerator =>
    {
        const int M = 500, taps = 27, cin = 64, cout = 32;
        var rng = new Random(13);
        var x = new float[M * cin]; for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);
        var nbr = new int[M * taps]; for (int i = 0; i < nbr.Length; i++) nbr[i] = rng.Next(8) == 0 ? -1 : rng.Next(M);
        var w = new global::ILGPU.Half[cout * taps * cin]; for (int i = 0; i < w.Length; i++) w[i] = (global::ILGPU.Half)(float)((rng.NextDouble() * 2 - 1) * 0.05);
        var b = new global::ILGPU.Half[cout]; for (int i = 0; i < b.Length; i++) b[i] = (global::ILGPU.Half)(float)(rng.NextDouble() - 0.5);
        var sk = new SparseKernels(accelerator);
        using var xd = accelerator.Allocate1D(x); using var nd = accelerator.Allocate1D(nbr); using var wd = accelerator.Allocate1D(w); using var bd = accelerator.Allocate1D(b);
        using var one = accelerator.Allocate1D<float>(M * cout); using var chunked = accelerator.Allocate1D<float>(M * cout);
        long saved = DiTKernels.MaxLinearFlopsPerSubmit;
        try
        {
            sk.ConvTaps(xd.View, nd.View, wd.View, bd.View, one.View, M, cin, cout, taps);
            DiTKernels.MaxLinearFlopsPerSubmit = 70L * 2 * taps * cin * cout;
            sk.ConvTaps(xd.View, nd.View, wd.View, bd.View, chunked.View, M, cin, cout, taps);
        }
        finally { DiTKernels.MaxLinearFlopsPerSubmit = saved; }
        await accelerator.SynchronizeAsync();
        var a1 = await one.View.CopyToHostAsync(); var a2 = await chunked.View.CopyToHostAsync();
        int differ = 0; double mag = 0;
        for (int i = 0; i < a1.Length; i++) { if (BitConverter.SingleToInt32Bits(a1[i]) != BitConverter.SingleToInt32Bits(a2[i])) differ++; mag = Math.Max(mag, Math.Abs(a1[i])); }
        string line = $"{M} rows x {taps} taps, {cin} -> {cout}, 70 rows a submission: {differ} of {a1.Length} values differ (max |x| {mag:F3})";
        Console.WriteLine("[DiT] conv submit chunks " + accelerator.AcceleratorType + ": " + line);
        if (differ != 0 || mag < 0.01) throw new Exception("chunked ConvTaps differs from one call: " + line);
        return line;
    });
    /// <summary>
    /// <see cref="DiTKernels.ReferenceAttention"/> in query chunks (12-07 audit: WebGL has no flash attention and an H x N^2 score buffer passed its 1 GiB at ~4.7k tokens; callers now
    /// size it with <see cref="DiTKernels.ScoresElements"/>): 200 queries x 200 keys x 4 heads of 64, self-attention packed in one buffer, with a scores buffer of 37 query rows against
    /// the full one. Bit for bit: each row's scores, softmax and output are its own. Red check: a chunk that keeps the first rows' query offset repeats them.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task DiT_ReferenceAttention_QueryChunks_MatchWhole() => await RunTest(async accelerator =>
    {
        const int N = 200, H = 4, D = 64, C = H * D;
        var rng = new Random(17);
        var qkv = new float[N * 3 * C]; for (int i = 0; i < qkv.Length; i++) qkv[i] = (float)(rng.NextDouble() * 2 - 1);
        var dk = new DiTKernels(accelerator);
        using var qd = accelerator.Allocate1D(qkv);
        using var full = accelerator.Allocate1D<float>((long)H * N * N); using var part = accelerator.Allocate1D<float>((long)H * N * 37);
        using var o1 = accelerator.Allocate1D<float>(N * C); using var o2 = accelerator.Allocate1D<float>(N * C);
        dk.ReferenceAttention(qd.View, 3 * C, 0, qd.View, 3 * C, C, 2 * C, full.View, o1.View, N, N, H, D);
        dk.ReferenceAttention(qd.View, 3 * C, 0, qd.View, 3 * C, C, 2 * C, part.View, o2.View, N, N, H, D);
        await accelerator.SynchronizeAsync();
        var a1 = await o1.View.CopyToHostAsync(); var a2 = await o2.View.CopyToHostAsync();
        int differ = 0; double mag = 0;
        for (int i = 0; i < a1.Length; i++) { if (BitConverter.SingleToInt32Bits(a1[i]) != BitConverter.SingleToInt32Bits(a2[i])) differ++; mag = Math.Max(mag, Math.Abs(a1[i])); }
        // and both against attention computed on the host in double (WebGL runs its own flat softmax: chunks agreeing with each other would not show a wrong one)
        double worst = 0;
        for (int i = 0; i < N; i++)
            for (int h = 0; h < H; h++)
            {
                var sc = new double[N]; double mx = double.NegativeInfinity;
                for (int j = 0; j < N; j++)
                {
                    double acc = 0; for (int d = 0; d < D; d++) acc += (double)qkv[i * 3 * C + h * D + d] * qkv[j * 3 * C + C + h * D + d];
                    sc[j] = acc / Math.Sqrt(D); mx = Math.Max(mx, sc[j]);
                }
                double sum = 0; for (int j = 0; j < N; j++) { sc[j] = Math.Exp(sc[j] - mx); sum += sc[j]; }
                for (int d = 0; d < D; d++)
                {
                    double acc = 0; for (int j = 0; j < N; j++) acc += sc[j] / sum * qkv[j * 3 * C + 2 * C + h * D + d];
                    worst = Math.Max(worst, Math.Abs(acc - a1[(i * H + h) * D + d]));
                }
            }
        string line = $"{N} x {N} x {H} heads, scores for 37 query rows: {differ} of {a1.Length} values differ (max |x| {mag:F3}); vs the host in double max |d| {worst:E2}";
        Console.WriteLine("[DiT] reference attention chunks " + accelerator.AcceleratorType + ": " + line);
        if (differ != 0 || mag < 0.01 || worst > 1e-4) throw new Exception("chunked reference attention differs from the whole or the host: " + line);
        return line;
    });

    /// <summary>
    /// 12-07 size audit: TRELLIS.2's texture bake holds 6 floats a texel twice, so <c>TextureSize</c> above 9,459 failed on WebGPU (2 GiB buffers) after the
    /// whole generation. <see cref="TextureBaker.MaxTextureSize"/> is the bound from this device's buffer limit and int dispatch sizes; the check rejects the
    /// size one past it and accepts it, and WebGPU's 2,147,483,644-byte limit gives 9,459.
    /// </summary>
    [TestMethod]
    public async Task Trellis2_TextureSize_BoundFromDeviceLimit() => await RunTest(async accelerator =>
    {
        await Task.CompletedTask;
        int max = TextureBaker.MaxTextureSize(accelerator);
        long limit = Math.Min(accelerator.MaxBufferLengthInBytes, 4L * int.MaxValue) & ~3L;
        long texels = (long)max * max, next = (long)(max + 1) * (max + 1);
        Ur_Expect(texels * 6 * 4 <= limit && texels * 6 <= int.MaxValue, $"{max}: {texels * 24:N0} bytes a buffer, limit {limit:N0}");
        Ur_Expect(next * 6 * 4 > limit || next * 6 > int.MaxValue, $"{max + 1} would fit too: the bound is not the largest");
        TextureBaker.CheckTextureSize(accelerator, max);
        bool threw = false;
        try { TextureBaker.CheckTextureSize(accelerator, max + 1); } catch (ArgumentOutOfRangeException) { threw = true; }
        Ur_Expect(threw, $"TextureSize {max + 1} was accepted");
        if (accelerator.MaxBufferLengthInBytes == 2147483644L) Ur_Expect(max == 9459, $"WebGPU's 2 GiB limit gave {max}, not 9,459");
        string line = $"{accelerator.AcceleratorType}: buffer limit {accelerator.MaxBufferLengthInBytes:N0} bytes -> largest TextureSize {max:N0}";
        Console.WriteLine("[Trellis2] " + line);
        return line;
    });

    /// <summary>
    /// 12-07 size audit: <see cref="Ltx2.Ltx2Transformer.CheckTokens"/> states LTX-2's real bound before the weights load: 1920 x 1088 x 121 with guidance
    /// (32,640 video tokens, batch 2) fits every device with 2 GiB buffers; the largest token count it accepts fits (B x tokens x 4096 floats within the
    /// limit and int), and one more is rejected.
    /// </summary>
    [TestMethod]
    public async Task Ltx2_CheckTokens_StatesTheBound() => await RunTest(async accelerator =>
    {
        await Task.CompletedTask;
        Ltx2.Ltx2Transformer.CheckTokens(accelerator, 2, 32640, 126, 1024);
        long limitFloats = Math.Min(Math.Min(accelerator.MaxBufferLengthInBytes, 4L * int.MaxValue) / 4, int.MaxValue);
        int most = (int)Math.Min(limitFloats / (2L * 4096), int.MaxValue);
        Ltx2.Ltx2Transformer.CheckTokens(accelerator, 2, most, 126, 1024);
        bool threw = false;
        try { Ltx2.Ltx2Transformer.CheckTokens(accelerator, 2, most + 1, 126, 1024); } catch (ArgumentOutOfRangeException) { threw = true; }
        Ur_Expect(threw, $"{most + 1:N0} video tokens at batch 2 were accepted");
        string line = $"{accelerator.AcceleratorType}: LTX-2 accepts up to {most:N0} video tokens a stream at batch 2 (1920 x 1088 x 121 = 32,640)";
        Console.WriteLine("[Ltx2] " + line);
        return line;
    });
}
