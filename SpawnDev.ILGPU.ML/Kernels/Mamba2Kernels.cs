using ILGPU;
using ILGPU.Runtime;
using V = ILGPU.Runtime.ArrayView1D<float, ILGPU.Stride1D.Dense>;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// The sizes of a Mamba 2 mixer. A token's row of the projection that feeds it is [gate | x | B | C | step]: <see cref="Inner"/> values that gate the output, as many that go through the state, <see cref="Groups"/> x
/// <see cref="States"/> values each for what a token writes into the state (B) and what it reads from it (C), and a step for each head.
/// </summary>
public readonly record struct Mamba2Sizes(int Inner, int Heads, int Groups, int States, int Taps)
{
    /// <summary>The channels that go through the short convolution: x, B and C.</summary>
    public int Channels => Inner + 2 * Groups * States;
    /// <summary>The values of a token in the projection.</summary>
    public int Row => Inner + Channels + Heads;
    /// <summary>The rows of the projection that the convolution looks back.</summary>
    public int Before => Taps - 1;
}

/// <summary>
/// The mixer of Mamba 2 (Dao and Gu 2024, "Transformers are SSMs"), as Granite 4 H, Falcon-H1 and Nemotron-H have it. Each of the Inner channels keeps States numbers, and a token t changes them and reads them once:
/// <code>
///   step  = softplus(row_t.step[h] + stepBias[h])       h: the channel's head
///   S     = S * exp(step * a[h]) + B_t[g] * x_t * step  g: the head's group, a &lt; 0
///   out_t = (sum(S * C_t[g]) + skip[h] * x_t) * silu(gate_t)
/// </code>
/// x, B and C come out of a causal convolution over the last Taps tokens with SiLU behind it. The formulas are those of llama.cpp's build_mamba2_layer and ggml's ssm_scan (MIT).
/// The state is one buffer [Inner, States] that <see cref="Scan"/> goes on from and leaves as it is after the last token, so a decoded token costs the same at every position (<see cref="RecurrentStateCache"/>).
/// </summary>
public sealed class Mamba2Kernels : IDisposable
{
    private readonly Accelerator _accelerator;
    public Mamba2Kernels(Accelerator accelerator) => _accelerator = accelerator;

    private Action<Index1D, V, V, V, V, V, int, int, int, int>? _conv;
    private Action<KernelConfig, V, V, V, V, V, V, V, int, int, int, int, int>? _scanGroup;
    private Action<Index1D, V, V, V, V, V, V, V, int, int, int, int, int>? _scan;
    private Action<Index1D, V, V, V, V, int, int, int>? _steps;
    private Action<Index1D, V, V, int, int, int, int, int>? _cross;
    private Action<Index1D, V, V, V, V, V, V, V, int, int, int, int, int, int>? _read;
    private Action<Index1D, V, V, V, int, int, int, int, int, int>? _write;

    /// <summary>x, B and C of every token: [seq, Channels] = silu(convolution of the last Taps rows + bias). <paramref name="rows"/> is the projection [seq, Row], <paramref name="before"/> the Taps - 1 rows in front of it, oldest first,
    /// <paramref name="weight"/> [Channels, Taps] with the oldest row's weight first.</summary>
    public void Convolve(V rows, V before, V weight, V bias, V output, int seq, Mamba2Sizes s)
    {
        _conv ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, V, V, int, int, int, int>(ConvolveImpl);
        _conv(seq * s.Channels, rows, before, weight, bias, output, s.Channels, s.Taps, s.Row, s.Inner);
    }

    private static void ConvolveImpl(Index1D index, V rows, V before, V weight, V bias, V output, int channels, int taps, int row, int first)
    {
        int t = index / channels, c = index % channels;
        float sum = 0f;
        for (int j = 0; j < taps; j++)
        {
            int at = t - (taps - 1) + j;
            float x = at >= 0 ? rows[at * row + first + c] : before[(taps - 1 + at) * row + first + c];
            sum = float.MultiplyAddEstimate(weight[c * taps + j], x, sum);
        }
        sum += bias[c];
        output[index] = Silu(sum);
    }

    /// <summary>The state goes through <paramref name="seq"/> tokens. <paramref name="mixed"/> is what <see cref="Convolve"/> gave, <paramref name="rows"/> the projection (its gate and its steps are read),
    /// <paramref name="stepBias"/>, <paramref name="a"/> and <paramref name="skip"/> have a value for each head. <paramref name="output"/>: [seq, Inner].</summary>
    public void Scan(V rows, V mixed, V stepBias, V a, V skip, V output, V state, int seq, Mamba2Sizes s)
    {
        if (s.States <= Lanes * ScanGroup && HyperConnectionKernels.UseGroups(_accelerator))
        {
            int width = s.Inner / s.Heads, channels = Lanes / Across(s.States);
            _scanGroup ??= _accelerator.LoadStreamKernel<V, V, V, V, V, V, V, int, int, int, int, int>(ScanGroupImpl);
            _scanGroup(new KernelConfig(s.Heads * ((width + channels - 1) / channels), ScanGroup), rows, mixed, stepBias, a, skip, output, state, seq, s.Inner, s.Heads, s.Groups, s.States);
            return;
        }
        if (_accelerator.AcceleratorType == AcceleratorType.WebGL) { ScanInParts(rows, mixed, stepBias, a, skip, output, state, seq, s); return; }
        _scan ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, V, V, V, V, int, int, int, int, int>(ScanImpl);
        _scan(s.Inner, rows, mixed, stepBias, a, skip, output, state, seq, s.Inner, s.Heads, s.Groups, s.States);
    }

    private static float Silu(float x) => x / (1f + MathF.Exp(-x));

    /// <summary>ln(1 + e^x). The steps of Mamba are small (0.001 to 0.1 at the start of a training), where 1 + e^x has lost up to half of e^x's digits: for e^x below 1 the series of 2 artanh(e^x / (2 + e^x)), which is the same.</summary>
    internal static float Softplus(float x)
    {
        float e = MathF.Exp(Math.Min(x, 20f));
        float z = e / (2f + e), q = z * z, small = 2f * z * (1f + q * (1f / 3f + q * (1f / 5f + q * (1f / 7f + q * (1f / 9f + q * (1f / 11f + q * (1f / 13f)))))));
        return x > 20f ? x : e < 1f ? small : MathF.Log(1f + e);
    }

    // ---- CUDA, OpenCL, WebGPU: a group of 128 threads holds up to 512 numbers of the state in registers, from the first token to the last: four channels of a head where each has up to 128, two with up to 256, one with up to 512
    private const int ScanGroup = 128, Lanes = 4, Parts = 8;

    /// <summary>How many numbers of one channel a thread holds.</summary>
    private static int Across(int states) => states <= ScanGroup ? 1 : states <= 2 * ScanGroup ? 2 : 4;

    private static void ScanGroupImpl(V rows, V mixed, V stepBias, V a, V skip, V output, V state, int seq, int inner, int heads, int groups, int states)
    {
        const int G = ScanGroup;
        int across = Across(states), channels = Lanes / across, width = inner / heads, perHead = (width + channels - 1) / channels, tid = Group.IdxX;
        int h = Grid.IdxX / perHead, first = Grid.IdxX % perHead * channels, have = Math.Min(channels, width - first), channel = h * width + first;
        int all = inner + 2 * groups * states, row = inner + all + heads, g = h / (heads / groups), sAt = channel * states;
        // lane l: number tid + (l % across) * 128 of channel l / across
        int c1 = across == 1 ? tid : tid + G, c2 = across == 4 ? tid + 2 * G : tid, c3 = across == 4 ? tid + 3 * G : across == 2 ? tid + G : tid;
        int r1 = across == 1 ? 1 : 0, r2 = across == 4 ? 0 : 2 / across, r3 = across == 4 ? 0 : 3 / across;
        bool has0 = tid < states, has1 = c1 < states && r1 < have, has2 = c2 < states && r2 < have, has3 = c3 < states && r3 < have;
        float s0 = 0f, s1 = 0f, s2 = 0f, s3 = 0f;
        if (has0) s0 = state[sAt + tid];
        if (has1) s1 = state[sAt + r1 * states + c1];
        if (has2) s2 = state[sAt + r2 * states + c2];
        if (has3) s3 = state[sAt + r3 * states + c3];
        float rate = a[h], late = stepBias[h], past = skip[h];
        var sh = SharedMemory.Allocate<float>(Lanes * G);
        for (int t = 0; t < seq; t++)
        {
            int at = t * all, b = at + inner + g * states, c = b + groups * states;
            float step = Softplus(rows[t * row + inner + all + h] + late), decay = MathF.Exp(step * rate);
            float x0 = mixed[at + channel] * step, x1 = 0f, x2 = 0f, x3 = 0f;
            if (have > 1) x1 = mixed[at + channel + 1] * step;
            if (have > 2) x2 = mixed[at + channel + 2] * step;
            if (have > 3) x3 = mixed[at + channel + 3] * step;
            float in0 = 0f, out0 = 0f;
            if (has0) { in0 = mixed[b + tid]; out0 = mixed[c + tid]; }
            float in1 = in0, out1 = out0, in2 = in0, out2 = out0, in3 = in0, out3 = out0;
            if (across > 1)
            {
                in1 = 0f; out1 = 0f; in3 = 0f; out3 = 0f;
                if (has1) { in1 = mixed[b + c1]; out1 = mixed[c + c1]; }
                if (across == 4)
                {
                    in2 = 0f; out2 = 0f;
                    if (has2) { in2 = mixed[b + c2]; out2 = mixed[c + c2]; }
                    if (has3) { in3 = mixed[b + c3]; out3 = mixed[c + c3]; }
                }
                else if (has3) { in3 = mixed[b + c3]; out3 = mixed[c + c3]; }
            }
            float y1 = across == 1 ? x1 : x0, y2 = across == 1 ? x2 : across == 2 ? x1 : x0, y3 = across == 1 ? x3 : across == 2 ? x1 : x0;
            s0 = float.MultiplyAddEstimate(s0, decay, in0 * x0); s1 = float.MultiplyAddEstimate(s1, decay, in1 * y1);
            s2 = float.MultiplyAddEstimate(s2, decay, in2 * y2); s3 = float.MultiplyAddEstimate(s3, decay, in3 * y3);
            sh[tid] = s0 * out0; sh[G + tid] = s1 * out1; sh[2 * G + tid] = s2 * out2; sh[3 * G + tid] = s3 * out3;
            Group.Barrier();
            // the sum of each lane: 128 -> 8 -> 1
            if (tid < Lanes * Parts)
            {
                int own = tid / Parts * G + tid % Parts;
                float part = 0f;
                for (int i = 0; i < G; i += Parts) part += sh[own + i];
                sh[own] = part;
            }
            Group.Barrier();
            if (tid < Lanes)
            {
                float sum = 0f;
                for (int i = 0; i < Parts; i++) sum += sh[tid * G + i];
                sh[tid * G] = sum;
            }
            Group.Barrier();
            if (tid < have)
            {
                float sum = 0f;
                for (int i = 0; i < across; i++) sum += sh[(tid * across + i) * G];
                output[t * inner + channel + tid] = (sum + past * mixed[at + channel + tid]) * Silu(rows[t * row + channel + tid]);
            }
            Group.Barrier();       // the sums are read: the next token may write over them
        }
        if (has0) state[sAt + tid] = s0;
        if (has1) state[sAt + r1 * states + c1] = s1;
        if (has2) state[sAt + r2 * states + c2] = s2;
        if (has3) state[sAt + r3 * states + c3] = s3;
    }

    // ---- processor, Wasm: a thread for each channel, which writes all of its numbers
    private static void ScanImpl(Index1D channel, V rows, V mixed, V stepBias, V a, V skip, V output, V state, int seq, int inner, int heads, int groups, int states)
    {
        int h = channel / (inner / heads), g = h / (heads / groups), all = inner + 2 * groups * states, row = inner + all + heads, sAt = channel * states;
        float rate = a[h], late = stepBias[h], past = skip[h];
        for (int t = 0; t < seq; t++)
        {
            int at = t * all, b = at + inner + g * states, c = b + groups * states;
            float step = Softplus(rows[t * row + inner + all + h] + late), decay = MathF.Exp(step * rate), x = mixed[at + channel], scaled = x * step, sum = 0f;
            for (int i = 0; i < states; i++)
            {
                float s = float.MultiplyAddEstimate(state[sAt + i], decay, mixed[b + i] * scaled);
                state[sAt + i] = s;
                sum = float.MultiplyAddEstimate(s, mixed[c + i], sum);
            }
            output[t * inner + channel] = (sum + past * x) * Silu(rows[t * row + channel]);
        }
    }

    // ---- WebGL: a thread writes one number, so none can carry a state along. With P(k,t) the product of the decays behind token k up to t, and S the state in front of the part:
    //      sum(S_t * C_t) = P(-1,t) sum(S * C_t) + sum over k <= t of x_k step_k P(k,t) (B_k * C_t)
    //      which needs the products B_k * C_t of a group once for all its channels. The state behind the part is the same sum with 1 in place of C.
    private const int PartTokens = 16;
    private MemoryBuffer1D<float, Stride1D.Dense>? _stepsOf, _crossOf;       // written anew for every part

    private void ScanInParts(V rows, V mixed, V stepBias, V a, V skip, V output, V state, int seq, Mamba2Sizes s)
    {
        _steps ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, V, int, int, int>(StepsImpl);
        _cross ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, int, int, int, int, int>(CrossImpl);
        _read ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, V, V, V, V, int, int, int, int, int, int>(ReadImpl);
        _write ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, int, int, int, int, int, int>(WriteImpl);
        V Room(ref MemoryBuffer1D<float, Stride1D.Dense>? of, int values)
        {
            if (of == null || of.Length < values) { of?.Dispose(); of = _accelerator.Allocate1D<float>(values); }
            return of.View;
        }
        V steps = Room(ref _stepsOf, 2 * PartTokens * s.Heads), cross = Room(ref _crossOf, PartTokens * PartTokens * s.Groups);
        for (int t0 = 0; t0 < seq; t0 += PartTokens)
        {
            int n = Math.Min(PartTokens, seq - t0);
            _steps(2 * n * s.Heads, rows, stepBias, a, steps, t0 * s.Row + s.Inner + s.Channels, s.Row, s.Heads);
            _cross(n * n * s.Groups, mixed, cross, t0 * s.Channels + s.Inner, s.Channels, n, s.Groups, s.States);
            _read(n * s.Inner, rows, mixed, steps, cross, skip, state, output.SubView(t0 * (long)s.Inner, n * (long)s.Inner), t0, n, s.Inner, s.Heads, s.Groups, s.States);
            _write(s.Inner * s.States, mixed, steps, state, t0, n, s.Inner, s.Heads, s.Groups, s.States);
        }
    }

    /// <summary>[token, head, 2]: the step, and the factor that the state keeps.</summary>
    private static void StepsImpl(Index1D index, V rows, V stepBias, V a, V steps, int first, int row, int heads)
    {
        int h = index / 2 % heads, t = index / 2 / heads;
        float step = Softplus(rows[first + t * row + h] + stepBias[h]);
        steps[index] = index % 2 == 0 ? step : MathF.Exp(step * a[h]);
    }

    /// <summary>[token t, token k, group]: B_k * C_t, for k &lt;= t.</summary>
    private static void CrossImpl(Index1D index, V mixed, V cross, int first, int all, int n, int groups, int states)
    {
        int g = index % groups, k = index / groups % n, t = index / groups / n;
        float sum = 0f;
        int b = first + k * all + g * states, c = first + t * all + (groups + g) * states;
        if (k <= t)
            for (int i = 0; i < states; i++) sum = float.MultiplyAddEstimate(mixed[b + i], mixed[c + i], sum);
        cross[index] = sum;
    }

    private static void ReadImpl(Index1D index, V rows, V mixed, V steps, V cross, V skip, V state, V output, int t0, int n, int inner, int heads, int groups, int states)
    {
        int channel = index % inner, t = index / inner, h = channel / (inner / heads), g = h / (heads / groups), all = inner + 2 * groups * states, row = inner + all + heads;
        float keeps = 1f, sum = 0f, before = 0f;
        for (int back = 0; back <= t; back++)
        {
            int k = t - back, of = 2 * (k * heads + h);
            sum += mixed[(t0 + k) * all + channel] * steps[of] * keeps * cross[(t * n + k) * groups + g];
            keeps *= steps[of + 1];
        }
        int c = (t0 + t) * all + inner + (groups + g) * states;
        for (int i = 0; i < states; i++) before = float.MultiplyAddEstimate(state[channel * states + i], mixed[c + i], before);
        output[index] = (before * keeps + sum + skip[h] * mixed[(t0 + t) * all + channel]) * Silu(rows[(t0 + t) * row + channel]);
    }

    private static void WriteImpl(Index1D index, V mixed, V steps, V state, int t0, int n, int inner, int heads, int groups, int states)
    {
        int i = index % states, channel = index / states, h = channel / (inner / heads), g = h / (heads / groups), all = inner + 2 * groups * states;
        float s = state[index];
        for (int k = 0; k < n; k++)
        {
            int of = 2 * (k * heads + h), at = (t0 + k) * all;
            s = float.MultiplyAddEstimate(s, steps[of + 1], mixed[at + inner + g * states + i] * (mixed[at + channel] * steps[of]));
        }
        state[index] = s;
    }

    public void Dispose() { _stepsOf?.Dispose(); _crossOf?.Dispose(); _stepsOf = _crossOf = null; }
}
