using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Operators;
using SpawnDev.ILGPU.ML.Tensors;
using System;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

/// <summary>
/// Gate for the recurrent operators (LSTM, GRU, RNN) against onnxruntime.
///
/// <para>
/// WHY THIS FILE EXISTS: all three were listed in <c>OperatorRegistry.BuiltinOpTypes</c> and produced
/// NOTHING for any real model. Each opened with
/// <c>if (wVals == null || rVals == null) return;</c> / <c>if (xVals == null) return;</c>, where the values
/// came from <c>ctx.TryGetInputValues</c> - which reads COMPILE-TIME CONSTANTS ONLY. X is the runtime
/// input, so it was always null and the operator returned having left its output buffer untouched. No
/// exception, no warning, just whatever happened to be in the buffer. Found by
/// <c>tools/audit-operator-support.cs</c>, not by any test.
/// </para>
///
/// <para>
/// ⚠️ THE FIXTURE FEEDS X AS A GRAPH INPUT, and that is the whole point. A fixture whose X was a constant
/// would take the one branch that always worked and prove nothing - the same trap as testing a resampler
/// with audio already at the target rate. Weights stay initializers, which is how a real model ships them.
/// </para>
///
/// <para>
/// The expected values come from onnxruntime (<c>tools/gen_lstm_reference.py</c>), so this is an
/// independent target rather than our own arithmetic agreeing with itself.
/// </para>
/// </summary>
public abstract partial class MLTestBase
{
    private async Task RecurrentMatchesOnnxRuntime(string kind)
    {
        var http = GetHttpClient();
        if (http == null) throw new UnsupportedTestException("HttpClient not available");

        var slug = kind.ToLowerInvariant();
        var json = await http.GetStringAsync($"references/recurrent/tiny_{slug}.json");
        using var doc = JsonDocument.Parse(json);
        var root = doc.RootElement;

        int seq = root.GetProperty("seq").GetInt32();
        int batch = root.GetProperty("batch").GetInt32();
        int inputSize = root.GetProperty("input_size").GetInt32();
        int hidden = root.GetProperty("hidden_size").GetInt32();
        var x = root.GetProperty("X").EnumerateArray().Select(e => (float)e.GetDouble()).ToArray();

        var modelBytes = await http.GetByteArrayAsync($"references/recurrent/tiny_{slug}.onnx");

        await RunTest(async accelerator =>
        {
            using var session = InferenceSession.CreateFromFile(accelerator, modelBytes,
                inputShapes: new System.Collections.Generic.Dictionary<string, int[]>
                {
                    ["X"] = new[] { seq, batch, inputSize },
                });

            using var xBuf = accelerator.Allocate1D(x);
            var outputs = await session.RunAsync(new System.Collections.Generic.Dictionary<string, Tensor>
            {
                ["X"] = new Tensor(xBuf.View, new[] { seq, batch, inputSize }),
            });

            // Y_h is the state every consumer actually reads, and it depends on every timestep, so a
            // partially-run recurrence cannot match it by luck.
            foreach (var name in new[] { "Y_h", "Y" })
            {
                if (!root.GetProperty("outputs").TryGetProperty(name, out var expectedEl)) continue;
                var expected = expectedEl.EnumerateArray().Select(e => (float)e.GetDouble()).ToArray();
                if (!outputs.TryGetValue(name, out var gotTensor))
                    throw new Exception($"{kind}: session produced no output named '{name}'");

                int count = Math.Min(gotTensor.ElementCount, expected.Length);
                if (count < expected.Length)
                    throw new Exception($"{kind} {name}: output holds {gotTensor.ElementCount} values, "
                                      + $"expected {expected.Length}");
                using var host = accelerator.Allocate1D<float>(count);
                await host.View.CopyFromAsync(gotTensor.Data.SubView(0, count));
                await accelerator.SynchronizeAsync();
                var got = await host.CopyToHostAsync<float>(0, count);

                // An untouched output buffer is all zeros, which is the pre-fix behaviour - call it out by
                // name rather than reporting a generic mismatch.
                bool allZero = got.Take(expected.Length).All(v => v == 0f);
                if (allZero && expected.Any(v => Math.Abs(v) > 1e-6f))
                    throw new Exception(
                        $"{kind} {name} is ALL ZEROS - the operator never computed. This is the exact "
                        + "failure this test exists for: TryGetInputValues returns compile-time constants "
                        + "only, so a runtime X reads as null.");

                double worst = 0; int worstAt = -1;
                for (int i = 0; i < expected.Length; i++)
                {
                    double d = Math.Abs(got[i] - expected[i]);
                    if (d > worst) { worst = d; worstAt = i; }
                }
                if (worst > 2e-4)
                    throw new Exception($"{kind} {name}: max |d| {worst:E3} at {worstAt} "
                                      + $"(ORT {expected[worstAt]:F6} vs ours {got[worstAt]:F6})");

                Console.WriteLine($"[Recurrent] {kind} {name}: {expected.Length} values, max |d| {worst:E2}");
            }
        });
    }

    /// <summary>
    /// Bias AND peepholes, both directions, against the ONNX equations on the host. The peepholes share the bias buffer on the device (11 storage bindings on
    /// WebGPU before that; an Apple GPU binds 10, so Kokoro failed on every Mac, 2026-12-16), and no reference model here has peepholes.
    /// </summary>
    [TestMethod(Timeout = 60000)]
    public async Task Recurrent_LSTM_PeepholesAndBias_MatchesHost() => await RunTest(async accelerator =>
    {
        const int seq = 5, batch = 2, I = 3, H = 4, dirs = 2;
        var rnd = new Random(7);
        float[] R(int n, float s) => Enumerable.Range(0, n).Select(_ => (float)(rnd.NextDouble() * 2 - 1) * s).ToArray();
        var x = R(seq * batch * I, 1.5f); var w = R(dirs * 4 * H * I, 0.7f); var r = R(dirs * 4 * H * H, 0.5f); var b = R(dirs * 8 * H, 0.4f); var p = R(dirs * 3 * H, 0.6f);

        var y = new float[seq * dirs * batch * H];
        static double Sig(double v) => 1 / (1 + Math.Exp(-v));
        for (int d = 0; d < dirs; d++)
            for (int n = 0; n < batch; n++)
            {
                var h = new double[H]; var c = new double[H];
                for (int s = 0; s < seq; s++)
                {
                    int t = d == 1 ? seq - 1 - s : s;
                    var nh = new double[H];
                    for (int j = 0; j < H; j++)
                    {
                        double Gate(int g)   // i, o, f, c
                        {
                            double v = b[d * 8 * H + g * H + j] + b[d * 8 * H + (4 + g) * H + j];
                            for (int k = 0; k < I; k++) v += x[(t * batch + n) * I + k] * w[(d * 4 * H + g * H + j) * I + k];
                            for (int k = 0; k < H; k++) v += h[k] * r[(d * 4 * H + g * H + j) * H + k];
                            return v;
                        }
                        int P = d * 3 * H;   // P_i, P_o, P_f
                        double it = Sig(Gate(0) + p[P + j] * c[j]), ft = Sig(Gate(2) + p[P + 2 * H + j] * c[j]);
                        double cn = ft * c[j] + it * Math.Tanh(Gate(3));
                        nh[j] = Sig(Gate(1) + p[P + H + j] * cn) * Math.Tanh(cn);
                        c[j] = cn;
                    }
                    h = nh;
                    for (int j = 0; j < H; j++) y[((t * dirs + d) * batch + n) * H + j] = (float)h[j];
                }
            }

        using var xB = accelerator.Allocate1D(x); using var wB = accelerator.Allocate1D(w); using var rB = accelerator.Allocate1D(r);
        using var bB = accelerator.Allocate1D(b); using var pB = accelerator.Allocate1D(p); using var yB = accelerator.Allocate1D<float>(y.Length);
        using var reg = new OperatorRegistry(accelerator);
        using var pool = new BufferPool(accelerator);
        var ctx = new OnnxOpContext
        {
            Inputs = new Tensor[]
            {
                new Tensor(xB.View, new[] { seq, batch, I }), new Tensor(wB.View, new[] { dirs, 4 * H, I }), new Tensor(rB.View, new[] { dirs, 4 * H, H }),
                new Tensor(bB.View, new[] { dirs, 8 * H }), null!, null!, null!, new Tensor(pB.View, new[] { dirs, 3 * H }),
            },
            Outputs = new[] { new Tensor(yB.View, new[] { seq, dirs, batch, H }) },
            Attributes = new System.Collections.Generic.Dictionary<string, object> { ["hidden_size"] = (long)H, ["direction"] = "bidirectional" },
            Pool = pool,
            InputNames = new[] { "X", "W", "R", "B", "", "", "", "P" },
            ConstantValues = new System.Collections.Generic.Dictionary<string, float[]>(),
        };
        await reg.Resolve("LSTM")!.ExecuteAsync(ctx);
        await accelerator.SynchronizeAsync();
        var got = await yB.CopyToHostAsync<float>(0, y.Length);
        int at = Enumerable.Range(0, y.Length).MaxBy(i => Math.Abs(got[i] - y[i]));
        if (!(Math.Abs(got[at] - y[at]) <= 2e-5f)) throw new Exception($"LSTM with peepholes: Y[{at}] is {got[at]:G6}, the ONNX equations give {y[at]:G6}");
    });

    [TestMethod(Timeout = 180000)]
    public async Task Recurrent_LSTM_MatchesOnnxRuntime() => await RecurrentMatchesOnnxRuntime("LSTM");

    [TestMethod(Timeout = 180000)]
    public async Task Recurrent_GRU_MatchesOnnxRuntime() => await RecurrentMatchesOnnxRuntime("GRU");

    [TestMethod(Timeout = 180000)]
    public async Task Recurrent_RNN_MatchesOnnxRuntime() => await RecurrentMatchesOnnxRuntime("RNN");
}
