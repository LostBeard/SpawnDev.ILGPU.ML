using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// Winograd F(2x2, 3x3) (Conv2DKernel.UseWinograd3x3, 12-11) must be AT LEAST AS ACCURATE as the direct large kernel it replaces: both against an fp64 reference,
    /// on a fixed sample of outputs (the full fp64 conv is too slow in the browser's test host). Shapes: SD 1.5's 320 -> 320 (24 x 24), an odd one (64 -> 136,
    /// 13 x 11, batch 2, ReLU: partial 2x2 tiles at both edges, batches, the fused activation) and a pad-0 one (40 -> 72, 9 x 10). numpy (the plan's "Winograd"
    /// section) puts Winograd at 0.30-0.55x the direct max error; held here to max and RMS error no worse than direct's. It must really have run Winograd.
    /// </summary>
    [TestMethod]
    public async Task Conv_Winograd3x3_AtLeastAsAccurateAsDirect() => await RunTest(async accelerator =>
    {
        if (accelerator.MaxNumThreadsPerGroup < 256 || accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("256-thread groups");
        var conv = new Conv2DKernel(accelerator);
        bool savedWg = Conv2DKernel.UseWinograd3x3;
        bool savedOwn = Kernels.WasmGemm.Enabled;   // Wasm has its own convolutions (Conv2DKernel.Wasm*): off, so this route runs there too
        long savedCap = Conv2DKernel.WinogradScratchMaxBytes, savedCapU = Conv2DKernel.WinogradWeightScratchMaxBytes;
        int savedBelow = Conv2DKernel.LargeSplitKBelowGroups, savedMin = Conv2DKernel.LargeTileMinGroups, savedSmall = Conv2DKernel.SmallTileMaxGroups;
        var report = new List<string>();
        var rng = new Random(9090);
        float[] R(long n, double scale) { var a = new float[n]; for (long i = 0; i < n; i++) a[i] = (float)((rng.NextDouble() * 2 - 1) * scale); return a; }
        try
        {
            Kernels.WasmGemm.Enabled = false;
            Conv2DKernel.LargeTileMinGroups = 0; Conv2DKernel.SmallTileMaxGroups = 0;   // every shape reaches the large route (where Winograd sits)
            Conv2DKernel.LargeSplitKBelowGroups = 0;                                     // the direct reference is the unsplit kernel
            var shapes = new (int InC, int OutC, int H, int W, int Batch, int Pad, int Act)[]
            {
                (320, 320, 24, 24, 1, 1, Conv2DKernel.ActNone),
                (64, 136, 13, 11, 2, 1, Conv2DKernel.ActRelu),
                (40, 72, 9, 10, 1, 0, Conv2DKernel.ActNone),
                (64, 96, 30, 34, 1, 1, Conv2DKernel.ActNone),   // 255 tiles: 2 chunks under the test's cap (the transformed weights are small beside the tiles)
            };
            foreach (var (inC, outC, H, W, batch, pad, act) in shapes)
            {
                if (accelerator.AcceleratorType is AcceleratorType.Wasm or AcceleratorType.CPU && inC > 100) { report.Add($"{inC}->{outC} skipped on {accelerator.AcceleratorType} (size)"); continue; }
                int outH = H + 2 * pad - 2, outW = W + 2 * pad - 2;
                long outLen = (long)batch * outC * outH * outW;
                var hx = R((long)batch * inC * H * W, 1.0);
                var hw = R((long)outC * inC * 9, 1.0 / Math.Sqrt(inC * 9));
                var hb = R(outC, 0.1);
                using var x = accelerator.Allocate1D(hx);
                using var wt = accelerator.Allocate1D(hw);
                using var b = accelerator.Allocate1D(hb);
                using var yD = accelerator.Allocate1D<float>(outLen);
                using var yW = accelerator.Allocate1D<float>(outLen);
                Conv2DKernel.UseWinograd3x3 = false;
                conv.ForwardPadded(x.View, wt.View, b.View, yD.View, inC, H, W, outC, 3, 3, 1, pad, pad, pad, pad, batch: batch, activation: act);
                long before = conv.WinogradCalls;
                Conv2DKernel.UseWinograd3x3 = true;
                conv.ForwardPadded(x.View, wt.View, b.View, yW.View, inC, H, W, outC, 3, 3, 1, pad, pad, pad, pad, batch: batch, activation: act);
                long ran = conv.WinogradCalls - before;
                var dD = await yD.View.CopyToHostAsync(); var dW = await yW.View.CopyToHostAsync();
                if (ran != 1) throw new Exception($"{inC}->{outC} {H}x{W}: Winograd ran {ran} times (want 1) on {accelerator.AcceleratorType}");
                // the same conv with the scratch capped so the tiles run in several chunks (the SD VAE's big convs): the same bits (the chunks split N, not the sums)
                long tiles = (long)batch * ((outH + 1) / 2) * ((outW + 1) / 2);
                long chunksBefore = conv.WinogradChunks;
                Conv2DKernel.WinogradScratchMaxBytes = 16L * Math.Max(inC, outC) * 128 * sizeof(float);   // 128 tiles a chunk (the weights have their own cap)
                using var yC = accelerator.Allocate1D<float>(outLen);
                conv.ForwardPadded(x.View, wt.View, b.View, yC.View, inC, H, W, outC, 3, 3, 1, pad, pad, pad, pad, batch: batch, activation: act);
                Conv2DKernel.WinogradScratchMaxBytes = savedCap;
                long chunks = conv.WinogradChunks - chunksBefore;
                var dC = await yC.View.CopyToHostAsync();
                int chunkDiffer = 0;
                for (long i = 0; i < outLen; i++) if (BitConverter.SingleToInt32Bits(dC[i]) != BitConverter.SingleToInt32Bits(dW[i])) chunkDiffer++;
                // the chunk the kernel picks: the cap over 16 x max(C, O) floats a tile, a multiple of 128 when it does not take every tile
                long capElems = 16L * Math.Max(inC, outC) * 128, tc = Math.Min(tiles, capElems / (16L * Math.Max(inC, outC)));
                if (tc < tiles) tc -= tc % 128;
                long wantChunks = (tiles + tc - 1) / tc;
                if (chunks != wantChunks) throw new Exception($"{inC}->{outC} {H}x{W}: capped scratch ran {chunks} chunks, want {wantChunks} ({tiles} tiles)");
                if (chunkDiffer != 0) throw new Exception($"{inC}->{outC} {H}x{W}: {chunkDiffer} of {outLen} outputs differ between chunked and one-piece Winograd on {accelerator.AcceleratorType}");
                // ReleaseScratch (InferenceSession.ReleaseWorkingMemory) after every launch finished (the readbacks above): it frees memory, and the next conv
                // allocates again and gives the same bits
                long freedScratch = conv.ReleaseScratch();
                if (freedScratch <= 0) throw new Exception($"{inC}->{outC} {H}x{W}: ReleaseScratch freed nothing after a Winograd conv on {accelerator.AcceleratorType}");
                using var yR = accelerator.Allocate1D<float>(outLen);
                conv.ForwardPadded(x.View, wt.View, b.View, yR.View, inC, H, W, outC, 3, 3, 1, pad, pad, pad, pad, batch: batch, activation: act);
                var dR = await yR.View.CopyToHostAsync();
                int releaseDiffer = 0;
                for (long i = 0; i < outLen; i++) if (BitConverter.SingleToInt32Bits(dR[i]) != BitConverter.SingleToInt32Bits(dW[i])) releaseDiffer++;
                if (releaseDiffer != 0) throw new Exception($"{inC}->{outC} {H}x{W}: {releaseDiffer} of {outLen} outputs differ after ReleaseScratch on {accelerator.AcceleratorType}");

                // fp64 reference on a fixed sample of outputs (every output when small)
                int samples = (int)Math.Min(outLen, 3000);
                var srng = new Random(4242);
                double eD = 0, eW = 0, sD = 0, sW = 0, sR = 0, maxRef = 1e-30;
                for (int s = 0; s < samples; s++)
                {
                    long idx = outLen <= 3000 ? s : (long)(srng.NextDouble() * outLen);
                    int ox = (int)(idx % outW); long r1 = idx / outW; int oy = (int)(r1 % outH); long r2 = r1 / outH; int oc = (int)(r2 % outC); int bi = (int)(r2 / outC);
                    double acc = hb[oc];
                    for (int ic = 0; ic < inC; ic++)
                        for (int ky = 0; ky < 3; ky++)
                        {
                            int iy = oy + ky - pad; if (iy < 0 || iy >= H) continue;
                            for (int kx = 0; kx < 3; kx++)
                            {
                                int ix = ox + kx - pad; if (ix < 0 || ix >= W) continue;
                                acc += (double)hw[((long)oc * inC + ic) * 9 + ky * 3 + kx] * hx[(((long)bi * inC + ic) * H + iy) * W + ix];
                            }
                        }
                    if (act == Conv2DKernel.ActRelu && acc < 0) acc = 0;
                    double ed = Math.Abs(dD[idx] - acc), ew = Math.Abs(dW[idx] - acc);
                    eD = Math.Max(eD, ed); eW = Math.Max(eW, ew); sD += ed * ed; sW += ew * ew; sR += acc * acc; maxRef = Math.Max(maxRef, Math.Abs(acc));
                }
                double rmsD = Math.Sqrt(sD / samples), rmsW = Math.Sqrt(sW / samples), rmsR = Math.Sqrt(sR / samples) + 1e-30;
                string line = $"{inC}->{outC} {H}x{W} b{batch} p{pad} ({chunks} chunks capped, bitwise = one piece): max err direct {eD / maxRef:E2} Winograd {eW / maxRef:E2}, rms direct {rmsD / rmsR:E2} Winograd {rmsW / rmsR:E2} ({samples} samples)";
                if (!(eW <= eD) || !(rmsW <= rmsD)) throw new Exception($"Winograd less accurate than direct on {accelerator.AcceleratorType}: {line}");
                report.Add(line);
            }
        }
        finally
        {
            Kernels.WasmGemm.Enabled = savedOwn; Conv2DKernel.UseWinograd3x3 = savedWg; Conv2DKernel.WinogradScratchMaxBytes = savedCap; Conv2DKernel.WinogradWeightScratchMaxBytes = savedCapU; Conv2DKernel.LargeSplitKBelowGroups = savedBelow; Conv2DKernel.LargeTileMinGroups = savedMin; Conv2DKernel.SmallTileMaxGroups = savedSmall;
            conv.Dispose();
        }
        return string.Join("; ", report);
    });

    /// <summary>
    /// A scratch buffer that a larger one replaced used to stay until the kernel was disposed (12-12). It is counted now and can be freed once the queued work is done, without touching the scratch in use: the same convolution
    /// computes the same bits afterwards and replaces nothing more. Added 2026-12-30 (Depth Anything V2 on WebGPU held 70 MB of them after its first run).
    /// </summary>
    [TestMethod]
    public async Task Conv_RetiredScratch_IsFreed_SameBits() => await RunTest(async accelerator =>
    {
        if (accelerator.MaxNumThreadsPerGroup < 256 || accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("256-thread groups");
        var registry = new Operators.OperatorRegistry(accelerator); var conv = registry.Conv2D; var rng = new Random(77); const int inC = 64, outC = 96;
        float[] R(long n, double scale) { var a = new float[n]; for (long i = 0; i < n; i++) a[i] = (float)((rng.NextDouble() * 2 - 1) * scale); return a; }
        var saved = (Conv2DKernel.UseWinograd3x3, Kernels.WasmGemm.Enabled, Conv2DKernel.LargeTileMinGroups, Conv2DKernel.SmallTileMaxGroups, Conv2DKernel.LargeSplitKBelowGroups);
        try
        {
            (Conv2DKernel.UseWinograd3x3, Kernels.WasmGemm.Enabled, Conv2DKernel.LargeTileMinGroups, Conv2DKernel.SmallTileMaxGroups, Conv2DKernel.LargeSplitKBelowGroups) = (true, false, 0, 0, 0);
            using var wt = accelerator.Allocate1D(R(outC * inC * 9, 1.0 / Math.Sqrt(inC * 9))); using var b = accelerator.Allocate1D(R(outC, 0.1));
            async Task<float[]> Run(float[] hx, int H, int W)
            {
                using var x = accelerator.Allocate1D(hx); using var y = accelerator.Allocate1D<float>((long)outC * H * W);
                conv.ForwardPadded(x.View, wt.View, b.View, y.View, inC, H, W, outC, 3, 3, 1, 1, 1, 1, 1, batch: 1, activation: Conv2DKernel.ActNone);
                return await y.View.CopyToHostAsync();
            }
            var large = R(inC * 30 * 34, 1.0);
            await Run(R(inC * 14 * 14, 1.0), 14, 14); var before = await Run(large, 30, 34);
            long retired = conv.RetiredScratchBytes; if (retired == 0) throw new Exception("the larger convolution replaced no scratch: the test does not reach the case");
            await accelerator.SynchronizeAsync();
            registry.PinScratch(+1);   // a captured graph may have been recorded with the replaced buffers
            if (registry.RetiredScratchBytes != 0 || registry.FreeRetiredScratch() != 0 || conv.RetiredScratchBytes != retired) throw new Exception("replaced scratch was freed while a captured graph binds the kernels' scratch");
            registry.PinScratch(-1);
            long freed = registry.FreeRetiredScratch();
            if (freed != retired || conv.RetiredScratchBytes != 0) throw new Exception($"freed {freed:N0} of {retired:N0} bytes, {conv.RetiredScratchBytes:N0} left");
            var after = await Run(large, 30, 34);
            for (int i = 0; i < before.Length; i++) if (BitConverter.SingleToInt32Bits(before[i]) != BitConverter.SingleToInt32Bits(after[i])) throw new Exception($"[{i}] = {after[i]:R}, before {before[i]:R}");
            if (conv.RetiredScratchBytes != 0) throw new Exception("the same convolution replaced a scratch again");
            return $"{accelerator.AcceleratorType}: freed {freed >> 10} KiB, the same bits";
        }
        finally { conv.ReleaseScratch(); (Conv2DKernel.UseWinograd3x3, Kernels.WasmGemm.Enabled, Conv2DKernel.LargeTileMinGroups, Conv2DKernel.SmallTileMaxGroups, Conv2DKernel.LargeSplitKBelowGroups) = saved; }
    });

    /// <summary>On an iPhone the Winograd scratch is a quarter as large: a large convolution runs in more chunks there and computes the same bits. Elsewhere nothing changes. Added 2026-12-30.</summary>
    [TestMethod]
    public async Task Conv_WinogradScratch_IsSmallerOnAPhone_SameBits() => await RunTest(async accelerator =>
    {
        if (accelerator.MaxNumThreadsPerGroup < 256 || accelerator.AcceleratorType is AcceleratorType.WebGL or AcceleratorType.Wasm or AcceleratorType.CPU) throw new UnsupportedTestException("256-thread groups, and a size for a GPU");
        const int inC = 64, outC = 96, side = 160; var rng = new Random(78);
        float[] R(long n, double scale) { var a = new float[n]; for (long i = 0; i < n; i++) a[i] = (float)((rng.NextDouble() * 2 - 1) * scale); return a; }
        var saved = (Conv2DKernel.UseWinograd3x3, Conv2DKernel.LargeTileMinGroups, Conv2DKernel.SmallTileMaxGroups, WebKitDevices.Instead);
        try
        {
            (Conv2DKernel.UseWinograd3x3, Conv2DKernel.LargeTileMinGroups, Conv2DKernel.SmallTileMaxGroups) = (true, 0, 0);
            using var x = accelerator.Allocate1D(R((long)inC * side * side, 1.0)); using var wt = accelerator.Allocate1D(R(outC * inC * 9, 1.0 / Math.Sqrt(inC * 9))); using var b = accelerator.Allocate1D(R(outC, 0.1));
            async Task<(float[] Y, long Chunks, long Bytes)> Run(WebKitDevice device)
            {
                WebKitDevices.Instead = device; var conv = new Conv2DKernel(accelerator); using var y = accelerator.Allocate1D<float>((long)outC * side * side);
                conv.ForwardPadded(x.View, wt.View, b.View, y.View, inC, side, side, outC, 3, 3, 1, 1, 1, 1, 1, batch: 1, activation: Conv2DKernel.ActNone);
                var got = await y.View.CopyToHostAsync(); if (conv.WinogradCalls != 1) throw new Exception($"Winograd ran {conv.WinogradCalls} times, expected 1"); return (got, conv.WinogradChunks, conv.ReleaseScratch());
            }
            var other = await Run(WebKitDevice.None); var phone = await Run(WebKitDevice.Phone);
            if (phone.Chunks <= other.Chunks || phone.Bytes >= other.Bytes) throw new Exception($"a phone runs {phone.Chunks} chunks with {phone.Bytes >> 20} MB of scratch, others {other.Chunks} with {other.Bytes >> 20} MB");
            if (phone.Bytes > 2 * Conv2DKernel.WinogradScratchSmallDeviceBytes + (4L << 20)) throw new Exception($"{phone.Bytes:N0} bytes of scratch on a phone");
            for (int i = 0; i < other.Y.Length; i++) if (BitConverter.SingleToInt32Bits(other.Y[i]) != BitConverter.SingleToInt32Bits(phone.Y[i])) throw new Exception($"[{i}] = {phone.Y[i]:R} on a phone, {other.Y[i]:R} elsewhere");
            return $"{accelerator.AcceleratorType}: scratch {other.Bytes >> 20} -> {phone.Bytes >> 20} MB, chunks {other.Chunks} -> {phone.Chunks}, the same bits";
        }
        finally { (Conv2DKernel.UseWinograd3x3, Conv2DKernel.LargeTileMinGroups, Conv2DKernel.SmallTileMaxGroups, WebKitDevices.Instead) = saved; }
    });
}
