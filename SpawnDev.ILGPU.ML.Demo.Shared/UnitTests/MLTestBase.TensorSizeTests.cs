using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>A shape of more values than an int counts gets no memory and no tensor: its product wraps around (65536 x 65537 to 65536), and a kernel would write far behind the end. A shape with a 0 in it is empty however large its other sides are.</summary>
    [TestMethod]
    public async Task StrangersFiles_ShapeThatWrapsAround() => await RunTest(accelerator =>
    {
        int[][] wrap = [[65536, 65537], [65536, 65536], [2, 1 << 30], [46341, 46341, 1], [-65536, 65537]]; using var pool = new BufferPool(accelerator); using var some = accelerator.Allocate1D<float>(65536);
        foreach (var shape in wrap)
        {
            var ways = new (string How, Action Try)[] { ("counted", () => TensorHelpers.ElementCount(shape)), ("rented", () => pool.Rent(shape)), ("allocated", () => pool.AllocatePermanent(shape)), ("a tensor", () => _ = new Tensor(some.View, shape)) };
            foreach (var (how, t) in ways) { bool refused = false; try { t(); } catch (OverflowException) { refused = true; } if (!refused) throw new Exception($"({string.Join(", ", shape)}) was {how}"); }
        }
        foreach (var (shape, want) in new (int[], int)[] { ([], 1), ([7], 7), ([2, 3, 4], 24), ([1, 65536], 65536), ([65536, 65536, 0], 0), ([0, 5], 0), ([-1, 3], -3), ([int.MaxValue], int.MaxValue) })
            if (TensorHelpers.ElementCount(shape) is var got && got != want) throw new Exception($"({string.Join(", ", shape)}) counts {got}, it is {want}");
        return Task.CompletedTask;
    });
}
