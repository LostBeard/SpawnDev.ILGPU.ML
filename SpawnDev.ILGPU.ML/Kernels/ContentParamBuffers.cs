using ILGPU;
using ILGPU.Runtime;
using System.Runtime.InteropServices;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// Content-addressed, WRITE-ONCE device copies of small kernel params arrays (strides, shapes, counts).
/// <para>
/// A params array is a pure function of the op's shapes, so one device buffer per distinct content can serve
/// every call with that content, forever: it is uploaded once at creation and never written again. That makes it
/// safe on every backend without a sync point - a dispatch still pending in an un-submitted WebGPU encoder, on the
/// Wasm worker pool, or recorded into a captured dispatch plan always reads exactly the params it was issued with,
/// because nothing ever overwrites or frees that buffer before <see cref="Dispose"/>.
/// </para>
/// <para>
/// Replaces the per-call "allocate a FRESH buffer, retire the previous one to a list freed in Dispose()" pattern,
/// which was race-free but grew without bound: every call leaked one buffer for the kernel instance's lifetime.
/// SpawnScene's TruckFull depth cascade (83 DAv3 passes on one pipeline) accumulated ~19,000 of them - ~234 per
/// pass from Broadcast/Slice/Gather alone - and the browser GPU process died out of memory (2026-09-27).
/// With content addressing a fixed-shape model stops allocating after its first pass; a dynamic-shape model holds
/// one buffer per DISTINCT params content, never more buffers than the old pattern did.
/// </para>
/// </summary>
internal sealed class ContentParamBuffers<T> : IDisposable where T : unmanaged
{
    readonly Accelerator _accelerator;
    readonly Dictionary<T[], ArrayView1D<T, Stride1D.Dense>> _byContent = new(BitwiseContentComparer.Instance);
    readonly List<MemoryBuffer1D<T, Stride1D.Dense>> _buffers = new();
    // CUDA: a page on the device and one of page-locked memory beside it, both written once, place by place. An upload from an ordinary array waits until the device has run everything that is queued, and a prompt of a new length
    // brings about a hundred new tables: Gemma 4 E2B read 256 tokens in 36 ms instead of 16, and 12 of them were these waits (RTX 4070, 2027-01-01).
    const int PageBytes = 1 << 14, BeforePages = 8;      // (most kernels never see more than a few tables: those get a buffer of their own size)
    readonly List<PageLockedArray1D<T>> _hostPages = new();
    MemoryBuffer1D<T, Stride1D.Dense>? _page; T[]? _host; int _used;
    readonly object _lock = new();

    public ContentParamBuffers(Accelerator accelerator) => _accelerator = accelerator;

    /// <summary>Distinct params contents held.</summary>
    public int Count { get { lock (_lock) return _byContent.Count; } }

    /// <summary>
    /// A device view holding exactly <paramref name="data"/>. The first request for a content allocates and uploads it;
    /// later requests return the same buffer. The caller may reuse or mutate <paramref name="data"/> afterwards.
    /// </summary>
    public ArrayView1D<T, Stride1D.Dense> Get(T[] data)
    {
        lock (_lock)
        {
            if (!_byContent.TryGetValue(data, out var view))
            {
                if (!TryPlace(data, out view)) { var buf = _accelerator.Allocate1D(data); _buffers.Add(buf); view = buf.View; }
                _byContent.Add((T[])data.Clone(), view);   // own the key: a caller mutating its array must not corrupt the lookup
            }
            return view;
        }
    }

    /// <summary>Device bytes held.</summary>
    public long Bytes { get { lock (_lock) return _buffers.Sum(b => b.LengthInBytes); } }

    private bool TryPlace(T[] data, out ArrayView1D<T, Stride1D.Dense> view)
    {
        view = default; int size = global::ILGPU.Interop.SizeOf<T>(), room = PageBytes / size, step = Math.Max(1, 16 / size);
        // (a copy queued on a stream that records would run only with the recording)
        if (_byContent.Count < BeforePages || data.Length == 0 || data.Length > room / 4 || _accelerator is not global::ILGPU.Runtime.Cuda.CudaAccelerator || _accelerator.DefaultStream is not global::ILGPU.Runtime.Cuda.CudaStream { CaptureStatus: global::ILGPU.Runtime.Cuda.CudaStreamCaptureStatus.None }) return false;
        if (_page == null || _used + data.Length > room)
        {
            var host = _accelerator.AllocatePageLocked1D<T>(room, uninitialized: true); _hostPages.Add(host); _host = host.GetArray();
            _page = _accelerator.Allocate1D<T>(room); _buffers.Add(_page); _used = 0;
        }
        data.CopyTo(_host!, _used); view = _page.View.SubView(_used, data.Length);
        view.BaseView.CopyFromCPUUnsafeAsync(ref _host![_used], data.Length);
        _used = (_used + data.Length + step - 1) / step * step;
        return true;
    }

    public void Dispose()
    {
        lock (_lock)
        {
            if (_hostPages.Count > 0) _accelerator.Synchronize();      // the device reads the page-locked pages
            foreach (var buf in _buffers) buf.Dispose();
            foreach (var host in _hostPages) host.Dispose();
            _byContent.Clear(); _buffers.Clear(); _hostPages.Clear(); _page = null; _host = null; _used = 0;
        }
    }

    /// <summary>Bitwise equality, so float params compare by representation (NaN == NaN, -0 != +0) like the device sees them.</summary>
    sealed class BitwiseContentComparer : IEqualityComparer<T[]>
    {
        public static readonly BitwiseContentComparer Instance = new();

        public bool Equals(T[]? x, T[]? y)
        {
            if (ReferenceEquals(x, y)) return true;
            if (x == null || y == null || x.Length != y.Length) return false;
            return MemoryMarshal.AsBytes(x.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(y.AsSpan()));
        }

        public int GetHashCode(T[] obj)
        {
            var h = new HashCode();
            h.AddBytes(MemoryMarshal.AsBytes(obj.AsSpan()));
            return h.ToHashCode();
        }
    }
}
