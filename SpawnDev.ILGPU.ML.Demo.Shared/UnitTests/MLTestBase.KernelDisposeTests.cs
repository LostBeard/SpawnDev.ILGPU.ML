using System.Collections;
using System.Reflection;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.SkinTokens;
using SpawnDev.ILGPU.ML.StableDiffusion;
using SpawnDev.ILGPU.ML.Trellis2;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// The kernel classes of the picture and video models free the buffers they made for themselves (stand-ins for missing operands, padded biases, sums of a group norm) when they are disposed, and work again afterwards. Before
    /// 5.8.88 nobody could free them: they stayed on the device until a garbage collection (found by Data with LTX-Video).
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task KernelClasses_FreeTheirOwnBuffers() => await RunTest(async accelerator =>
    {
        const int M = 8, K = 64, N = 3; bool webgl = accelerator.AcceleratorType == AcceleratorType.WebGL; var rng = new Random(88); float R() => (float)(rng.NextDouble() * 2 - 1);
        using var x = accelerator.Allocate1D(Enumerable.Range(0, M * K).Select(_ => R()).ToArray()); using var w = accelerator.Allocate1D(Enumerable.Range(0, N * K).Select(_ => (global::ILGPU.Half)R()).ToArray());
        using var bias = accelerator.Allocate1D(Enumerable.Range(0, N).Select(_ => (global::ILGPU.Half)R()).ToArray()); using var w16 = accelerator.Allocate1D(Enumerable.Range(0, N * K).Select(_ => (BFloat16)R()).ToArray());
        using var scale = accelerator.Allocate1D(Enumerable.Repeat(1f, K).ToArray()); using var shift = accelerator.Allocate1D(new float[K]);
        using var product = accelerator.Allocate1D<float>(M * N); using var normed = accelerator.Allocate1D<float>(M * K); using var row = accelerator.Allocate1D<float>(N);
        var sd = new SdKernels(accelerator); var skin = new SkinTokensKernels(accelerator);

        async Task<float[]> Run()
        {
            sd.Linear(x.View, w.View, bias.View, product.View, M, K, N);             // three biases: an odd number, so they are padded
            skin.Gemv(x.View.SubView(0, K), w16.View, null, row.View, K, N);         // no bias: a stand-in
            if (!webgl) sd.GroupNorm(x.View, normed.View, scale.View, shift.View, M, K, 4, 1e-5f, false);
            var all = (await product.View.CopyToHostAsync()).Concat(await row.View.CopyToHostAsync());
            return (webgl ? all : all.Concat(await normed.View.CopyToHostAsync())).ToArray();
        }
        static List<MemoryBuffer> Held(object kernels)
        {
            var held = new List<MemoryBuffer>();
            foreach (var field in kernels.GetType().GetFields(BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public))
                switch (field.GetValue(kernels))
                {
                    case MemoryBuffer b: held.Add(b); break;
                    case IDictionary d: held.AddRange(d.Values.OfType<MemoryBuffer>()); break;
                }
            return held;
        }
        List<MemoryBuffer> All() => Held(sd).Concat(Held(sd.Sparse)).Concat(Held(skin)).ToList();

        var first = await Run(); if (!first.All(float.IsFinite) || first.All(v => v == 0)) throw new Exception("the kernels gave no result");
        for (int turn = 0; turn < 2; turn++)                                         // the second time: with buffers made after a Dispose
        {
            var held = All(); if (held.Count < 2) throw new Exception($"turn {turn}: the kernels hold {held.Count} buffers, so this looks at nothing");
            sd.Dispose(); skin.Dispose();
            int alive = held.Count(b => !b.IsDisposed), kept = All().Count; if (alive != 0 || kept != 0) throw new Exception($"turn {turn}: of {held.Count} buffers {alive} are not freed, {kept} are still referred to");
            var again = await Run(); if (!again.AsSpan().SequenceEqual(first)) throw new Exception($"turn {turn}: other results after a Dispose");
        }
        sd.Dispose(); skin.Dispose();
    });
}
