using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Kernels;

public sealed partial class GatedDeltaNetKernel
{
    /// <summary>The processor's own kernel (default on; tests and comparisons turn it off, or GGUF_PROCESSOR_SCAN=0).</summary>
    public static bool EnableProcessorScan = Environment.GetEnvironmentVariable("GGUF_PROCESSOR_SCAN") != "0";
    private const int Lanes = 8, LanesMostKeys = 512;
    private Action<KernelConfig, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int, int, float>? _lanesKernel, _lanesPacesKernel;

    private void ScanOnProcessor(ArrayView1D<float, Stride1D.Dense> qkv, ArrayView1D<float, Stride1D.Dense> a, ArrayView1D<float, Stride1D.Dense> b, ArrayView1D<float, Stride1D.Dense> ssmA, ArrayView1D<float, Stride1D.Dense> ssmDt, ArrayView1D<float, Stride1D.Dense> outp, ArrayView1D<float, Stride1D.Dense> state,
        int seq, int numKHeads, int headKDim, int numVHeads, int headVDim, int sideBySide, float forget)
    {
        var kernel = forget == 0f ? _lanesKernel ??= _accelerator.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int, int, float>(ScanLanesImpl<HeadFades>)
            : _lanesPacesKernel ??= _accelerator.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int, int, float>(ScanLanesImpl<ChannelsFade>);
        kernel(new KernelConfig(numVHeads * ((headVDim + Lanes - 1) / Lanes), Lanes), qkv, a, b, ssmA, ssmDt, outp, state, seq, numKHeads, headKDim, numVHeads, headVDim, sideBySide, forget);
    }

    /// <summary>How the state fades before a token's first step: a head as a whole, or each channel of its keys at its own pace.</summary>
    private interface IFades
    {
        /// <summary>What the whole head keeps; the token's numbers begin at <paramref name="at"/>, the head's own at <paramref name="own"/>.</summary>
        static abstract float Head(ArrayView1D<float, Stride1D.Dense> a, ArrayView1D<float, Stride1D.Dense> dt, int at, int own, float coefficient, float forget);
        /// <summary>What a channel keeps of <paramref name="s"/> on top of it.</summary>
        static abstract float Channel(float s, ArrayView1D<float, Stride1D.Dense> a, ArrayView1D<float, Stride1D.Dense> dt, int at, int own, int step, float coefficient, float forget);
    }
    private struct HeadFades : IFades
    {
        public static float Head(ArrayView1D<float, Stride1D.Dense> a, ArrayView1D<float, Stride1D.Dense> dt, int at, int own, float coefficient, float forget) => Left(a[at] + dt[own], coefficient, forget);
        public static float Channel(float s, ArrayView1D<float, Stride1D.Dense> a, ArrayView1D<float, Stride1D.Dense> dt, int at, int own, int step, float coefficient, float forget) => s;
    }
    private struct ChannelsFade : IFades
    {
        public static float Head(ArrayView1D<float, Stride1D.Dense> a, ArrayView1D<float, Stride1D.Dense> dt, int at, int own, float coefficient, float forget) => 1f;
        public static float Channel(float s, ArrayView1D<float, Stride1D.Dense> a, ArrayView1D<float, Stride1D.Dense> dt, int at, int own, int step, float coefficient, float forget) => step == 0 ? s * Left(a[at] + dt[own], coefficient, forget) : s;
    }

    /// <summary>
    /// The recurrence on the processor: a group is eight values of one head, a lane each. Their part of the state stands side by side in shared memory for the whole call, so a load of it is one vector, and q, k and the gates are the
    /// same number for all lanes. One walk through the state a step: what the step before has learned is added, it fades, and both products are summed. With S' that state, out = S'q + delta (k q), as in <see cref="ScanGroupImpl"/>.
    /// No exp or log in a branch of the loop over the keys, also in one that never runs: up to ILGPU 5.4.102-local.3 Velocity computes the block for every key and throws the numbers away (found by Data, 12-28). With both ways to fade in one kernel it was no faster than <see cref="ScanImpl"/>.
    /// </summary>
    private static void ScanLanesImpl<TFades>(ArrayView1D<float, Stride1D.Dense> qkv, ArrayView1D<float, Stride1D.Dense> a, ArrayView1D<float, Stride1D.Dense> b, ArrayView1D<float, Stride1D.Dense> ssmA, ArrayView1D<float, Stride1D.Dense> ssmDt, ArrayView1D<float, Stride1D.Dense> outp, ArrayView1D<float, Stride1D.Dense> state,
        int seq, int numKHeads, int headKDim, int numVHeads, int headVDim, int sideBySide, float forget) where TFades : struct, IFades
    {
        int steps = (sideBySide >> 16) + 1; sideBySide &= 0xFFFF;
        int perHead = (headVDim + Lanes - 1) / Lanes, lane = Group.IdxX, hv = Grid.IdxX / perHead, first = (Grid.IdxX - hv * perHead) * Lanes, kh = hv / sideBySide % numKHeads;
        bool active = first + lane < headVDim; int vd = active ? first + lane : first;       // lanes past the last value do the first one's work again and store nothing
        int sBase = (hv * headVDim + vd) * headKDim, qDim = numKHeads * headKDim, vFrom = (1 + steps) * qDim, width = vFrom + steps * numVHeads * headVDim, paces = forget == 0f ? 1 : headKDim;
        float aCoeff = ssmA[hv], qScale = 1f / MathF.Sqrt(headKDim);
        var s = SharedMemory.Allocate<float>(LanesMostKeys * Lanes);
        for (int k = 0; k < headKDim; k++) s[k * Lanes + lane] = state[sBase + k];
        float learned = 0f;       // of the step before: with its key, what is still to be added to the state
        for (int n = 0; n < seq * steps; n++)
        {
            int t = n / steps, step = n - t * steps, qTok = t * width + kh * headKDim, kTok = qTok + (1 + step) * qDim, pTok = (t * numVHeads + hv) * paces;
            int last = Math.Max(n - 1, 0), tLast = last / steps, kLast = tLast * width + kh * headKDim + (1 + last - tLast * steps) * qDim;
            float left = step == 0 ? TFades.Head(a, ssmDt, pTok, hv * paces, aCoeff, forget) : 1f;
            float kv0 = 0f, kv1 = 0f, sq0 = 0f, sq1 = 0f, kq0 = 0f, kq1 = 0f;
            for (int k = 0; k < headKDim; k += 2)
            {
                float s0 = float.MultiplyAddEstimate(qkv[kLast + k], learned, s[k * Lanes + lane]) * left, s1 = float.MultiplyAddEstimate(qkv[kLast + k + 1], learned, s[k * Lanes + Lanes + lane]) * left;
                s0 = TFades.Channel(s0, a, ssmDt, pTok + k, hv * paces + k, step, aCoeff, forget); s1 = TFades.Channel(s1, a, ssmDt, pTok + k + 1, hv * paces + k + 1, step, aCoeff, forget);
                s[k * Lanes + lane] = s0; s[k * Lanes + Lanes + lane] = s1;
                float k0 = qkv[kTok + k], k1 = qkv[kTok + k + 1], q0 = qkv[qTok + k], q1 = qkv[qTok + k + 1];
                kv0 = float.MultiplyAddEstimate(s0, k0, kv0); sq0 = float.MultiplyAddEstimate(s0, q0, sq0); kq0 = float.MultiplyAddEstimate(k0, q0, kq0);
                kv1 = float.MultiplyAddEstimate(s1, k1, kv1); sq1 = float.MultiplyAddEstimate(s1, q1, sq1); kq1 = float.MultiplyAddEstimate(k1, q1, kq1);
            }
            learned = (qkv[t * width + vFrom + (step * numVHeads + hv) * headVDim + vd] - (kv0 + kv1)) / (1f + MathF.Exp(-b[n * numVHeads + hv]));
            if (step == steps - 1 && active) outp[(t * numVHeads + hv) * headVDim + vd] = float.MultiplyAddEstimate(learned, kq0 + kq1, sq0 + sq1) * qScale;
        }
        int end = (seq - 1) * width + kh * headKDim + steps * qDim;       // the last step's key
        if (active) for (int k = 0; k < headKDim; k++) state[sBase + k] = float.MultiplyAddEstimate(qkv[end + k], learned, s[k * Lanes + lane]);
    }
}
