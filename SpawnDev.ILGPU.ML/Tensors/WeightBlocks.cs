using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Tensors;

/// <summary>
/// Puts the matrices of a GGUF model together in few large buffers. A driver hands out memory in steps: with CUDA a buffer of more than 1 MB takes whole pieces of 2 MB (measured 2026-12-28 on an RTX 4070: 2.5 MB take 4), so that a model of
/// 760 tensors took 520 MB more than it has. Each matrix starts at a multiple of 256 bytes. Only for CUDA and OpenCL: WebGPU does not let one buffer be read and written in one kernel, and the other backends round nothing.
/// </summary>
internal sealed class WeightBlocks
{
    /// <summary>Bytes of a full buffer. One matrix larger than this has a buffer of its own.</summary>
    internal const long Most = 256L << 20;
    private const int Step = 256;

    private readonly Accelerator _accelerator;
    private readonly List<MemoryBuffer1D<byte, Stride1D.Dense>> _owned;
    private readonly Dictionary<long, (int Block, long At, int Length)> _places = new();
    private readonly List<long> _sizes = new();
    private readonly Dictionary<int, MemoryBuffer1D<byte, Stride1D.Dense>> _blocks = new();

    /// <summary>How many buffers the matrices lie in.</summary>
    internal int Count => _sizes.Count;

    private WeightBlocks(Accelerator accelerator, List<MemoryBuffer1D<byte, Stride1D.Dense>> owned) { _accelerator = accelerator; _owned = owned; }

    /// <summary>A place for every matrix, or null where each keeps its own buffer.</summary>
    /// <param name="matrices">Where each starts in the file, and its bytes. One that is named twice (tied weights) gets one place.</param>
    /// <param name="owned">Gets the buffers as they are made; its owner disposes them.</param>
    internal static WeightBlocks? For(Accelerator accelerator, IEnumerable<(long Offset, int Bytes)> matrices, List<MemoryBuffer1D<byte, Stride1D.Dense>> owned)
    {
        if (!InferenceSession.ShareWeightBuffers || accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.OpenCL)) return null;
        var made = new WeightBlocks(accelerator, owned);
        foreach (var (offset, bytes) in matrices.Where(m => m.Bytes > 0 && m.Bytes <= Most).DistinctBy(m => m.Offset).OrderBy(m => m.Offset))
        {
            int length = (bytes + 3) & ~3; long at = made._sizes.Count == 0 ? Most : (made._sizes[^1] + Step - 1) / Step * Step;
            if (at + length > Most) { made._sizes.Add(0); at = 0; }
            made._places[offset] = (made._sizes.Count - 1, at, length); made._sizes[^1] = at + length;
        }
        return made._places.Count == 0 ? null : made;
    }

    /// <summary>The place of the matrix that starts there in the file; false when it needs a buffer of its own.</summary>
    internal bool TryTake(long offset, int bytes, out ArrayView1D<byte, Stride1D.Dense> view)
    {
        view = default; if (!_places.TryGetValue(offset, out var place) || place.Length != ((bytes + 3) & ~3)) return false;
        if (!_blocks.TryGetValue(place.Block, out var block)) { _blocks[place.Block] = block = _accelerator.Allocate1D<byte>(_sizes[place.Block]); _owned.Add(block); }
        view = block.View.SubView(place.At, place.Length); return true;
    }
}
