using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;

namespace SpawnDev.ILGPU.ML;

/// <summary>
/// How many tokens of a prompt run in one part, so that no single launch keeps the device longer than about <see cref="MostMs"/>. Windows resets a graphics card that is busy for 2 seconds with one piece of work, and everything on
/// it is lost: 1,700 tokens of a 1.2B model in one piece did that to a GeForce 940MX. A fast card reads a thousand rows together in a few milliseconds, and small parts would only slow it down.
/// The first part is as large as a slow device manages by arithmetic; after it the measured times decide. The sizes are powers of two, because a graph is prepared for every new one.
/// </summary>
/// <param name="largestMatrix">Values in the model's largest matrix that all rows of a prompt are multiplied with.</param>
internal sealed class PromptParts(long largestMatrix)
{
    /// <summary>The smallest part, a whole tile of the products with many rows: below that the matrices go to slower kernels. MEASURED 2026-12-26 on an Intel HD 620, LFM2 1.2B in parts of 32: 1.8 times as slow as it can be.</summary>
    internal const int Least = 64;
    /// <summary>What the longest launch of a part may take: a quarter of what Windows allows, because other programs use the device too.</summary>
    internal const double MostMs = 500;
    /// <summary>How far a prompt is queued ahead of the device while it runs in measured parts: less than <see cref="MostMs"/>, or a time between two waits would say nothing about a single launch.
    /// Parts stop growing when this and one launch together take more than half of <see cref="MostMs"/>, so with 150 a launch that takes less than 100 ms never ends the growth.</summary>
    internal const double AheadMs = 150;
    /// <summary>Multiplications and additions a second of a device that is slow for a graphics card of today (a GeForce 940MX or an Intel HD 620 reach more with products of many rows).</summary>
    private const double SlowDevice = 3e10;

    private readonly HashSet<int> _known = new();       // sizes that ran before
    // Parts whose time is known: the tokens and the work of an attention over all tokens before (both as powers of two), and whether it was a full part, whose time may let the next ones grow
    private readonly HashSet<(int Rows, int Work, bool Full)> _timed = new();
    private bool IsFull(int rows, int most) => rows >= Math.Min(Rows, most);
    private static (int, int, bool) Kind(int rows, long end, bool full) => (System.Numerics.BitOperations.Log2((uint)rows), System.Numerics.BitOperations.Log2((ulong)(rows * end)), full);

    /// <summary>Tokens of a full part, as far as it is known now.</summary>
    public int Rows { get; private set; } = Math.Max(Least, PowerOfTwo(SlowDevice * MostMs / 1000 / (2.0 * Math.Max(1, largestMatrix))));

    /// <summary>
    /// The parts for a model on this device, or null: the processor, Velocity and Wasm have nobody who resets them, and there the caller's own limit is enough.
    /// </summary>
    public static PromptParts? For(Accelerator accelerator, GGUFModel model) => accelerator.AcceleratorType is AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.WebGPU or AcceleratorType.WebGL
        ? new(model.Tensors.Where(t => t.Name.StartsWith("blk.", StringComparison.Ordinal) && t.Dimensions.Length == 2).Select(t => (long)model.GetTensorElementCount(t)).DefaultIfEmpty(1).Max()) : null;

    /// <summary>Tokens of the next part when <paramref name="left"/> are still to be read and the caller allows <paramref name="most"/>. Before anything ran, twice a part goes in one piece: the arithmetic leaves room for that, and a short prompt is then one graph.</summary>
    public int Next(int left, int most) => left <= Math.Min(_known.Count == 0 ? 2L * Rows : Rows, most) ? left : Math.Min(Rows, most);

    /// <summary>
    /// Whether to time a part of <paramref name="rows"/> tokens that ends at token <paramref name="end"/> of the context: not when one like it was timed before. Timing a part means to wait for the device many times while it runs, and every
    /// short prompt paid for that (a GeForce 940MX: 12 % of 1.2 s).
    /// </summary>
    public bool Learns(int rows, long end, int most) => rows >= Least && !_timed.Contains(Kind(rows, end, IsFull(rows, most)));

    /// <summary>
    /// A part of <paramref name="rows"/> tokens up to token <paramref name="end"/> of the context ran where the caller allows <paramref name="most"/>, and between two waits for the device passed at most <paramref name="longestMs"/>
    /// (0: it was never waited for). A full part that was quick makes the next one larger. One that took too long makes it smaller, but not the first part of a size: kernels are compiled while it runs, which takes seconds in a browser
    /// and says nothing about the device.
    /// </summary>
    public void Ran(int rows, long end, int most, double longestMs)
    {
        bool first = _known.Add(rows), full = IsFull(rows, most), slow = longestMs > MostMs; int fits = PowerOfTwo(longestMs <= 0 ? 4.0 * rows : rows * MostMs / longestMs);
        if (full && fits > Rows) Rows = fits;
        else if (!first && slow) Rows = Math.Max(Least, Math.Min(Rows, fits));
        if (slow && (first || Rows > Least)) return;        // the next one like it is timed again: without the compiling, or as a smaller part
        _timed.Add(Kind(rows, end, false));
        if (full && !first) _timed.Add(Kind(rows, end, true));      // the first time of a full part may hide that larger ones fit
    }

    private static int PowerOfTwo(double most) { int p = 1; while (p * 2L <= most && p < 1 << 20) p *= 2; return p; }
}
