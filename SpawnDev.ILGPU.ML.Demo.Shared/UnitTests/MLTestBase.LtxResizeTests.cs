using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Ltx;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// LtxRequest.ResizeToRequest's kernels (12-13: the official multi-scale recipe resizes the second pass's frames to the request with F.interpolate bilinear, align_corners false, on
    /// the clamped 0..1 frames) against torch 2.14's own F.interpolate: values sampled from torch's output (scratchpad resize/torch_ref.py, same deterministic input) for a downscale
    /// at TJ's 1344x960 -> 1024x768 ratio (1/8 size), a 30x42 -> 24x32 downscale over 3 frames and a 20x30 -> 33x47 upscale. All three result forms: [-1, 1] planes (the host path),
    /// NHWC 0..1 (device frames) and packed RGBA8 in both roundings (Truncate01 = the official uint8 save), each frame of a multi-frame chunk.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task<string> Ltx_ResizeToRequest_MatchesTorchInterpolate() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is AcceleratorType.WebGL or AcceleratorType.Wasm) throw new UnsupportedTestException("LTX runs on WebGPU and the desktop backends");
        var lk = new LtxKernels(accelerator);
        var cases = new (int F, int sH, int sW, int oH, int oW, int[] Idx, float[] Val)[]
        {
            (3, 30, 42, 24, 32, new int[] { 0, 160, 167, 196, 200, 224, 297, 339, 408, 418, 422, 626, 677, 692, 721, 820, 871, 927, 1065, 1137, 1289, 1416, 1511, 1544, 1558, 1566, 1594, 1626, 1646, 1715, 1816, 1898, 1980, 2081, 2127, 2146, 2191, 2432, 2433, 2443, 2457, 2504, 2619, 2687, 2764, 2784, 2786, 2870, 2871, 2971, 3140, 3174, 3317, 3340, 3451, 3468, 3478, 3497, 3549, 3667, 3686, 3892, 3929, 3976, 3982, 4069, 4170, 4191, 4219, 4530, 4533, 4615, 4658, 4722, 4776, 4832, 4994, 4996, 5060, 5418, 5426, 5494, 5668, 5925, 5945, 6010, 6095, 6193, 6316, 6402, 6445, 6623, 6639, 6804, 6835, 6911 },
                new float[] { 0.10851562f, 0.36679098f, 0.5507051f, 0.6149785f, 0.5543008f, 0.59124213f, 0.54727536f, 0.439666f, 0.3509316f, 0.55899024f, 0.6128711f, 0.67785347f, 0.58516407f, 0.5746289f, 0.38791406f, 0.33514845f, 0.58435154f, 0.50919724f, 0.26200974f, 0.7543613f, 0.79918367f, 0.38877532f, 0.70973635f, 0.6742129f, 0.15174216f, 0.3075449f, 0.41066012f, 0.4478476f, 0.57993555f, 0.27881247f, 0.52706635f, 0.5015273f, 0.7529336f, 0.469166f, 0.653125f, 0.8657187f, 0.48119727f, 0.7459942f, 0.32540235f, 0.24941796f, 0.6566641f, 0.5464394f, 0.6011016f, 0.752246f, 0.61515623f, 0.2673828f, 0.23778318f, 0.75280267f, 0.3508574f, 0.3625527f, 0.32604295f, 0.52576756f, 0.24973242f, 0.9141719f, 0.337f, 0.5496933f, 0.44182026f, 0.7902617f, 0.48590034f, 0.68067575f, 0.90654296f, 0.6864316f, 0.28519723f, 0.503209f, 0.35436326f, 0.40493748f, 0.58750975f, 0.59577924f, 0.6930937f, 0.34279102f, 0.56324804f, 0.2726699f, 0.3930683f, 0.6362636f, 0.6309999f, 0.24679294f, 0.3998496f, 0.53588474f, 0.55398625f, 0.51374996f, 0.67125f, 0.90600973f, 0.6399258f, 0.42474023f, 0.24002734f, 0.7361504f, 0.6459179f, 0.36365038f, 0.69399995f, 0.23822069f, 0.5482441f, 0.42265424f, 0.8253691f, 0.53238475f, 0.25095117f, 0.386875f }),
            (2, 20, 30, 33, 47, new int[] { 0, 177, 275, 295, 302, 434, 646, 722, 830, 965, 979, 1014, 1170, 1173, 1313, 1344, 1424, 1528, 1540, 1722, 1738, 2051, 2322, 2355, 2396, 2456, 2499, 2597, 2613, 2621, 2742, 2803, 2913, 2923, 3028, 3108, 3143, 3197, 3308, 3401, 3664, 3709, 3758, 3762, 3772, 3833, 3950, 4078, 4099, 4147, 4457, 4524, 4528, 4639, 4664, 4866, 4953, 4976, 5098, 5216, 5221, 5348, 5393, 5409, 5531, 5658, 5670, 5676, 5982, 6072, 6146, 6408, 6517, 6523, 6649, 6691, 6790, 6828, 6937, 7075, 7181, 7230, 7496, 7575, 7891, 7893, 7938, 7986, 8202, 8278, 8456, 8606, 8617, 8806, 8925, 9218, 9305 },
                new float[] { 0.0f, 0.75407016f, 0.38943046f, 0.18305242f, 0.582127f, 0.8092587f, 0.1346504f, 0.74527705f, 0.2651614f, 0.2451041f, 0.7750561f, 0.3948375f, 0.2785247f, 0.7892567f, 0.44347316f, 0.34971184f, 0.6738812f, 0.49251032f, 0.8336384f, 0.49400598f, 0.4839318f, 0.25196105f, 0.5124869f, 0.23646754f, 0.10606098f, 0.55736005f, 0.8047267f, 0.44008732f, 0.49475732f, 0.17118815f, 0.03635724f, 0.79541504f, 0.70715904f, 0.68141913f, 0.7158542f, 0.27909565f, 0.62169117f, 0.4709703f, 0.24102251f, 0.89386094f, 0.46710363f, 0.62232614f, 0.39521053f, 0.7011714f, 0.66331464f, 0.22187296f, 0.6228447f, 0.16940212f, 0.8419961f, 0.30944267f, 0.2833288f, 0.620842f, 0.91353035f, 0.109590635f, 0.87987226f, 0.33386227f, 0.68673867f, 0.31081665f, 0.6533756f, 0.011931807f, 0.7204146f, 0.28408018f, 0.7968993f, 0.6215531f, 0.1856637f, 0.4707423f, 0.8118696f, 0.938714f, 0.2550524f, 0.46332812f, 0.59152466f, 0.5887663f, 0.33674395f, 0.5073074f, 0.5638757f, 0.5827316f, 0.4466029f, 0.70672214f, 0.4998936f, 0.8923358f, 0.6341804f, 0.3779652f, 0.21720892f, 0.26981843f, 0.5162246f, 0.9656762f, 0.47713366f, 0.66655344f, 0.7656738f, 0.3415237f, 0.27564433f, 0.9914209f, 0.009528715f, 0.42005023f, 0.8516129f, 0.7602055f, 0.20549998f }),
            (1, 120, 168, 96, 128, new int[] { 0, 62, 206, 1139, 1305, 1336, 1429, 1459, 2146, 3197, 3338, 3555, 4876, 5075, 5222, 5602, 6029, 6284, 7232, 7266, 7347, 8652, 9118, 10073, 10128, 11518, 11668, 12504, 12566, 12797, 12863, 13165, 13254, 13438, 13952, 14954, 15777, 15917, 16198, 16346, 17486, 18298, 18491, 18552, 18926, 19112, 19246, 19291, 19736, 20187, 20360, 20588, 20647, 20877, 21091, 21215, 21407, 21504, 21571, 21635, 21642, 22691, 22932, 23054, 23498, 24062, 24529, 24607, 25082, 25217, 25479, 26300, 26745, 27701, 28084, 28342, 28524, 29028, 29152, 30238, 30519, 31606, 31986, 32267, 32639, 32832, 32834, 32905, 33085, 33645, 34336, 35209, 35796, 35822, 35890, 36533, 36548, 36863 },
                new float[] { 0.044640623f, 0.29106247f, 0.7548125f, 0.032910146f, 0.060271464f, 0.31454295f, 0.6699375f, 0.36018747f, 0.37856248f, 0.77970505f, 0.14474803f, 0.08980469f, 0.45731246f, 0.3531875f, 0.85304296f, 0.7933125f, 0.8014609f, 0.89272267f, 0.7792578f, 0.32606247f, 0.044150382f, 0.14586715f, 0.6183125f, 0.57018745f, 0.15767577f, 0.3838125f, 0.1991914f, 0.52556247f, 0.838662f, 0.20093748f, 0.21639061f, 0.33218747f, 0.16331248f, 0.21406248f, 0.5780625f, 0.6666582f, 0.23284763f, 0.732457f, 0.38358006f, 0.7630156f, 0.42756245f, 0.38556248f, 0.38064063f, 0.81789446f, 0.29290038f, 0.36947265f, 0.67956245f, 0.22590624f, 0.54131246f, 0.37307027f, 0.33382812f, 0.19808005f, 0.22718748f, 0.31293747f, 0.053937458f, 0.7241875f, 0.93782425f, 0.7632344f, 0.042330075f, 0.108187474f, 0.65867186f, 0.6876445f, 0.6666426f, 0.8025195f, 0.7349746f, 0.55531245f, 0.41443747f, 0.12557812f, 0.7286719f, 0.6991758f, 0.44768745f, 0.63283986f, 0.16636324f, 0.58068746f, 0.55706245f, 0.5936367f, 0.9053125f, 0.15956834f, 0.65793353f, 0.5104297f, 0.3222617f, 0.7473632f, 0.5378125f, 0.60693747f, 0.2635195f, 0.70976365f, 0.63406247f, 0.4109375f, 0.7215625f, 0.13112304f, 0.6704843f, 0.6874375f, 0.5080625f, 0.7198125f, 0.2889023f, 0.37151363f, 0.59463084f, 0.315416f })
        };
        var notes = new List<string>();
        foreach (var (F, sH, sW, oH, oW, idx, val) in cases)
        {
            long n = 3L * F * sH * sW;
            var v = new float[n];
            for (long i = 0; i < n; i++) v[i] = (float)(i * 7919 % 2401) / 1000f - 1.2f;   // the reference script's input, float32
            int op = oH * oW;
            using var video = accelerator.Allocate1D(v);
            using var planes = accelerator.Allocate1D<float>(3L * op);
            using var nhwc = accelerator.Allocate1D<float>(3L * F * op);
            using var rgbaR = accelerator.Allocate1D<int>(op);
            using var rgbaT = accelerator.Allocate1D<int>(op);
            lk.ChunkFramesNhwc01Resized(video.View, nhwc.View, F, 0, F, sH, sW, oH, oW, 0);
            var gotNhwc = await nhwc.View.CopyToHostAsync();
            double errP = 0, errN = 0, shifted = 0; int byteMiss = 0, bytesChecked = 0;
            for (int f = 0; f < F; f++)
            {
                lk.FramePlanesResized(video.View, planes.View, F, f, sH, sW, oH, oW);
                lk.FrameRgbaResized(video.View, rgbaR.View, F, sH, sW, f, oH, oW, RgbaRounding.Round);
                lk.FrameRgbaResized(video.View, rgbaT.View, F, sH, sW, f, oH, oW, RgbaRounding.Truncate01);
                var gotP = await planes.View.CopyToHostAsync(); var gotR = await rgbaR.View.CopyToHostAsync(); var gotT = await rgbaT.View.CopyToHostAsync();
                for (int k = 0; k < idx.Length; k++)
                {
                    int e = idx[k], c = e / (F * op), rest = e - c * F * op, ff = rest / op, p = rest - ff * op;   // torch's [3, F, oH, oW]
                    if (ff != f) continue;
                    double want = val[k];
                    errP = Math.Max(errP, Math.Abs((gotP[c * op + p] + 1.0) / 2.0 - want));
                    errN = Math.Max(errN, Math.Abs(gotNhwc[((long)f * op + p) * 3 + c] - want));
                    if (p + 1 < op) shifted = Math.Max(shifted, Math.Abs(gotNhwc[((long)f * op + p + 1) * 3 + c] - want));
                    // bytes: exact unless 255 x sits within 1e-4 of a rounding edge (float32 noise between torch's CPU kernel and a GPU may cross it)
                    double t = 255.0 * want;
                    int wantT = (int)t, wantR = (int)Math.Round(t, MidpointRounding.ToEven);
                    int gT = (gotT[p] >> (8 * c)) & 255, gR = (gotR[p] >> (8 * c)) & 255;
                    bool edgeT = Math.Abs(t - Math.Round(t)) < 1e-4, edgeR = Math.Abs(t - Math.Floor(t) - 0.5) < 1e-4;
                    bytesChecked += 2;
                    if (gT != wantT && !(edgeT && Math.Abs(gT - wantT) <= 1)) byteMiss++;
                    if (gR != wantR && !(edgeR && Math.Abs(gR - wantR) <= 1)) byteMiss++;
                    if (((gotT[p] >> 24) & 255) != 255) throw new Exception("alpha must be 255");
                }
            }
            string name = $"{F}x{sW}x{sH}->{oW}x{oH}";
            if (errP > 1e-6 || errN > 1e-6) throw new Exception($"{name}: max |err| vs torch planes {errP:E2}, NHWC {errN:E2} on {accelerator.AcceleratorType}");
            if (byteMiss > 0) throw new Exception($"{name}: {byteMiss} of {bytesChecked} RGBA bytes differ from torch's on {accelerator.AcceleratorType}");
            if (!(shifted > 1e-3)) throw new Exception($"{name}: the reference does not tell neighbouring pixels apart (max |diff| {shifted:E2}): the comparison cannot fail");
            notes.Add($"{name} planes {errP:E1} NHWC {errN:E1}, {bytesChecked} bytes exact");
        }
        return "resize vs torch F.interpolate: " + string.Join("; ", notes);
    });
    /// <summary>
    /// The decode front ends with <see cref="LtxVae.ResizeTo"/> (LtxDecodeTiling: host floats, host RGBA, device NHWC parts, device RGBA parts) fed by a stand-in decode core that hands
    /// the video over in uneven chunks of whole frames (as the tiled decode does), into parts smaller than the clip: every form equals the per-frame resize kernels on the whole video,
    /// frame for frame, so the resize sees each frame once, at its own index, whatever the chunk and part boundaries.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task<string> Ltx_ResizeToRequest_FrontEnds_ChunksAndParts() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is AcceleratorType.WebGL or AcceleratorType.Wasm) throw new UnsupportedTestException("LTX runs on WebGPU and the desktop backends");
        const int Fz = 3, h = 2, w = 3, oW = 70, oH = 50;                     // 17 frames of 96x64 -> 70x50
        int frames = 8 * (Fz - 1) + 1, sH = 32 * h, sW = 32 * w, sp = sH * sW, op = oH * oW;
        var v = new float[3L * frames * sp];
        for (long i = 0; i < v.Length; i++) v[i] = (float)(i * 7919 % 2401) / 1000f - 1.2f;
        using var whole = accelerator.Allocate1D(v);
        var lk = new LtxKernels(accelerator);
        using var pool = new ActivationPool(accelerator);
        var tiler = new LtxDecodeTiling(accelerator, lk, pool, () => { });
        // the stand-in decode: chunks of 5, 7 and 5 frames, each [3, count, sH, sW] in a buffer of its own
        Func<long, Func<ArrayView1D<float, Stride1D.Dense>, int, int, Task>, Task> core = async (sinkBytes, sink) =>
        {
            foreach (var (first, count) in new[] { (0, 5), (5, 7), (12, 5) })
            {
                var c = new float[3L * count * sp];
                for (int ch = 0; ch < 3; ch++) Array.Copy(v, ((long)ch * frames + first) * sp, c, (long)ch * count * sp, (long)count * sp);
                using var cb = accelerator.Allocate1D(c);
                await sink(cb.View, first, count);
                await accelerator.SynchronizeAsync();
            }
        };
        // the expected frames: the kernels on the whole video, a frame at a time
        using var exP = accelerator.Allocate1D<float>(3L * op); using var exR = accelerator.Allocate1D<int>(op); using var exN = accelerator.Allocate1D<float>(3L * frames * op);
        lk.ChunkFramesNhwc01Resized(whole.View, exN.View, frames, 0, frames, sH, sW, oH, oW, 0);
        var wantN = await exN.View.CopyToHostAsync();
        var hostF = await tiler.HostAsync(Fz, h, w, core, (oW, oH));
        var hostRgba = await tiler.RgbaAsync(Fz, h, w, core, (oW, oH));
        var parts = await tiler.PartsAsync(Fz, h, w, 12L * op * 4, false, "parts", core, (oW, oH));                 // 4 frames a part
        var rparts = await tiler.RgbaPartsAsync(Fz, h, w, 4L * op * 6, core, null, RgbaRounding.Truncate01, (oW, oH)); // 6 frames a part
        if (hostF.Length != 3L * frames * op || hostRgba.Length != frames || parts.Count != 5 || rparts.Count != 3) throw new Exception($"shapes: host {hostF.Length}, rgba {hostRgba.Length}, parts {parts.Count}, rgba parts {rparts.Count}");
        var partN = new List<float[]>(); foreach (var p in parts) partN.Add(await p.View.CopyToHostAsync());
        var partR = new List<int[]>(); foreach (var p in rparts) partR.Add(await p.View.CopyToHostAsync());
        for (int f = 0; f < frames; f++)
        {
            lk.FramePlanesResized(whole.View, exP.View, frames, f, sH, sW, oH, oW);
            var wantP = await exP.View.CopyToHostAsync();
            lk.FrameRgbaResized(whole.View, exR.View, frames, sH, sW, f, oH, oW, RgbaRounding.Round);
            var wantR = await exR.View.CopyToHostAsync();
            lk.FrameRgbaResized(whole.View, exR.View, frames, sH, sW, f, oH, oW, RgbaRounding.Truncate01);
            var wantT = await exR.View.CopyToHostAsync();
            for (int p = 0; p < op; p++)
            {
                for (int c = 0; c < 3; c++)
                {
                    if (hostF[((long)c * frames + f) * op + p] != wantP[c * op + p]) throw new Exception($"host floats differ at frame {f} pixel {p} channel {c}");
                    if (partN[f / 4][((long)(f % 4) * op + p) * 3 + c] != wantN[((long)f * op + p) * 3 + c]) throw new Exception($"NHWC parts differ at frame {f} pixel {p} channel {c}");
                }
                if (BitConverter.ToInt32(hostRgba[f], 4 * p) != wantR[p]) throw new Exception($"host RGBA differs at frame {f} pixel {p}");
                if (partR[f / 6][(f % 6) * op + p] != wantT[p]) throw new Exception($"RGBA parts differ at frame {f} pixel {p}");
            }
        }
        foreach (var p in parts) p.Dispose(); foreach (var p in rparts) p.Dispose();
        return $"{frames} frames {sW}x{sH} -> {oW}x{oH} in chunks 5/7/5: host floats, host RGBA, 5 NHWC parts, 3 RGBA parts = the per-frame kernels exactly";
    });
}
