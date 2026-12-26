using SpawnDev.UnitTesting;
using SpawnDev.ILGPU.ML.GGUF;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

// NOT TO COMMIT: which weight type's kernels are too much for a software renderer
public abstract partial class MLTestBase
{
    [TestMethod(Timeout = 300000)] public Task PtqTrial_A() => QuadProducts(new[] { GGMLType.PTQ1_0 });
    [TestMethod(Timeout = 300000)] public Task PtqTrial_B() => QuadProducts(new[] { GGMLType.TQ2_0 });
    [TestMethod(Timeout = 300000)] public Task PtqTrial_C() => QuadProducts(new[] { GGMLType.Q1_0 });
    [TestMethod(Timeout = 300000)] public Task PtqTrial_D() => QuadProducts(new[] { GGMLType.Q2_0 });
    [TestMethod(Timeout = 300000)] public Task PtqTrial_E() => QuadProducts(new[] { GGMLType.NVFP4 });
    [TestMethod(Timeout = 300000)] public Task PtqTrial_F() => QuadProducts(new[] { GGMLType.Q5_1 });
    [TestMethod(Timeout = 300000)] public Task PtqTrial_G() => QuadProducts(new[] { GGMLType.F8_E4M3 });
}
