using System.Text.Json;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML;
using SpawnDev.ILGPU.ML.Graph;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// No recorded plan may stand in for a MoE graph. The router's top-k is read back and picks the expert slices the following dispatches bind, so a
    /// plan recorded on input A can only replay A's experts. Without the refusal CUDA crashed the process and WebGPU raised a GPU error here. Input A routes to experts {0, 1} and input B to
    /// {2, 3}; a <see cref="SessionGraphCapture"/> warmed on A must return the direct forward's exact bits for B, and every capture must refuse the
    /// session. (12-21: none of them did; found from Lore's question about gpt-oss and <see cref="WebGPUDecodeCapture"/>.)
    /// </summary>
    [TestMethod]
    public async Task MoE_Capture_IsRefused_RoutingFollowsTheInput() => await RunTest(async accelerator =>
    {
        const int nEmbd = 8, nFf = 16, nExpert = 4, topK = 2;
        // router row e = 4 * unit vector e: a token's expert scores are 4 x its first nExpert values
        var gateInp = new float[nExpert * nEmbd];
        for (int e = 0; e < nExpert; e++) gateInp[e * nEmbd + e] = 4f;
        var xA = new[] { 1.0f, 0.8f, -1.0f, -0.9f, 0.3f, -0.2f, 0.5f, 0.1f };
        var xB = new[] { -1.0f, -0.9f, 1.0f, 0.8f, 0.3f, -0.2f, 0.5f, 0.1f };

        static JsonElement J(int v) => JsonSerializer.SerializeToElement(v);
        var graph = new ModelGraph
        {
            Name = "moe_capture",
            Inputs = new() { new() { Name = "x", Shape = new[] { 1, nEmbd } } },
            Outputs = new() { new() { Name = "y", Shape = new[] { 1, nEmbd } } },
            Initializers = new()
            {
                ["gate_inp"] = new[] { nExpert, nEmbd }, ["gate_inp_b"] = new[] { nExpert },
                ["gate_exps"] = new[] { nExpert, nFf, nEmbd }, ["gate_exps_b"] = new[] { nFf, nExpert },
                ["up_exps"] = new[] { nExpert, nFf, nEmbd }, ["up_exps_b"] = new[] { nFf, nExpert },
                ["down_exps"] = new[] { nExpert, nEmbd, nFf }, ["down_exps_b"] = new[] { nEmbd, nExpert },
            },
            Nodes = new()
            {
                new()
                {
                    OpType = "MoE",
                    Inputs = { "x", "gate_inp", "gate_inp_b", "gate_exps", "gate_exps_b", "up_exps", "up_exps_b", "down_exps", "down_exps_b" },
                    Outputs = { "y" },
                    Attributes = new() { ["n_expert"] = J(nExpert), ["n_expert_used"] = J(topK), ["n_ff"] = J(nFf) },
                },
            },
        };
        using var pool = new BufferPool(accelerator);
        var weights = new Dictionary<string, Tensor>
        {
            ["gate_inp"] = pool.AllocatePermanent(gateInp, new[] { nExpert, nEmbd }),
            ["gate_inp_b"] = pool.AllocatePermanent(new float[nExpert], new[] { nExpert }),
            ["gate_exps"] = pool.AllocatePermanent(RandomFloats(nExpert * nFf * nEmbd, seed: 301), new[] { nExpert, nFf, nEmbd }),
            ["gate_exps_b"] = pool.AllocatePermanent(RandomFloats(nFf * nExpert, seed: 302), new[] { nFf, nExpert }),
            ["up_exps"] = pool.AllocatePermanent(RandomFloats(nExpert * nFf * nEmbd, seed: 303), new[] { nExpert, nFf, nEmbd }),
            ["up_exps_b"] = pool.AllocatePermanent(RandomFloats(nFf * nExpert, seed: 304), new[] { nFf, nExpert }),
            ["down_exps"] = pool.AllocatePermanent(RandomFloats(nExpert * nEmbd * nFf, seed: 305), new[] { nExpert, nEmbd, nFf }),
            ["down_exps_b"] = pool.AllocatePermanent(RandomFloats(nEmbd * nExpert, seed: 306), new[] { nEmbd, nExpert }),
        };
        using var session = InferenceSession.Create(accelerator, graph, weights);
        using var inBuf = accelerator.Allocate1D<float>(nEmbd);
        async Task<float[]> Run(Func<Dictionary<string, Tensor>, Task<Dictionary<string, Tensor>>> run, float[] x)
        {
            inBuf.CopyFromCPU(x);
            var outs = await run(new() { ["x"] = new Tensor(inBuf.View, new[] { 1, nEmbd }) });
            return await outs["y"].Data.SubView(0, nEmbd).CopyToHostAsync();
        }
        static bool Same(float[] a, float[] b)
        {
            for (int i = 0; i < a.Length; i++)
                if (BitConverter.SingleToInt32Bits(a[i]) != BitConverter.SingleToInt32Bits(b[i])) return false;
            return true;
        }

        var directA = await Run(session.RunAsync, xA);
        var directB = await Run(session.RunAsync, xB);
        if (Same(directA, directB)) throw new Exception("inputs A and B gave the same output: the routing check proves nothing");

        bool canCapture = accelerator.AcceleratorType is AcceleratorType.Cuda or AcceleratorType.WebGPU;
        using (var capture = new SessionGraphCapture(session, accelerator))
        {
            for (int i = 0; i < 3; i++)
                if (!Same(await Run(capture.RunAsync, xA), directA))
                    throw new Exception($"wrapper call {i} on input A differs from the direct forward ({capture.CaptureStatus})");
            // the output first: with the refusal gone this is the line that shows the wrong answer, not just a flag
            var gotB = await Run(capture.RunAsync, xB);
            if (!Same(gotB, directB))
                throw new Exception($"after {(capture.IsCaptured ? "a capture" : "direct runs")} on input A, input B gave [{string.Join(", ", gotB.Take(4))}, ...], "
                    + $"the direct forward gives [{string.Join(", ", directB.Take(4))}, ...] ({capture.CaptureStatus})");
            if (capture.IsCaptured) throw new Exception($"a MoE graph was captured ({capture.CaptureStatus})");
            if (canCapture && !capture.CaptureStatus.Contains("MoE")) throw new Exception($"the refusal does not name the operator: {capture.CaptureStatus}");
        }

        // the entry points callers use without the wrapper
        var inputs = new Dictionary<string, Tensor> { ["x"] = new Tensor(inBuf.View, new[] { 1, nEmbd }) };
        if (accelerator.AcceleratorType == AcceleratorType.Cuda)
        {
            using var c = await CudaGraphCapture.TryCaptureAsync(session, inputs);
            if (c != null) throw new Exception("CudaGraphCapture captured a MoE graph");
        }
        if (accelerator.AcceleratorType == AcceleratorType.WebGPU)
        {
            using var g = await WebGPUGraphCapture.TryCaptureAsync(session, inputs);
            if (g != null) throw new Exception("WebGPUGraphCapture captured a MoE graph");
            using var d = await WebGPUDecodeCapture.TryCaptureAsync(session, 0f);
            if (d != null) throw new Exception("WebGPUDecodeCapture captured a MoE graph");
        }
    });
}
