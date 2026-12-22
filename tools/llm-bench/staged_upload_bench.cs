#:project ../../SpawnDev.ILGPU.ML/SpawnDev.ILGPU.ML.csproj
#:property PublishAot=false
#:property AllowUnsafeBlocks=true
// Experts that do not fit in page-locked memory (Windows lets a process lock about half of the RAM) are uploaded from pageable arrays: the driver copies them through a small buffer
// of its own, and on Lore's PC that takes 494 us for 2.2 MB where page-locked memory takes 267. Is a page-locked RING of our own faster, filled by threads of ours while the card
// reads what is filled already? n pieces of 2.2 MB from random places of a large array to the device on a second stream; the time until the last byte is there, and how long the
// calling thread was busy.
//
//   dotnet run staged_upload_bench.cs -c Release -- [source GB=2] [rounds=9]
using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;
using SpawnDev.ILGPU.ML;
using System.Diagnostics;
using System.Runtime.CompilerServices;

double gb = args.Length > 0 ? double.Parse(args[0], System.Globalization.CultureInfo.InvariantCulture) : 2;
int rounds = args.Length > 1 ? int.Parse(args[1]) : 9;
const int Piece = 2_228_224;            // an expert of Qwen4: gate and up in Q4_K, down in Q6_K, padded
using var context = MLContext.Create().ToContext();
using var acc = context.GetCudaDevices()[0].CreateCudaAccelerator(context);
int places = (int)(gb * 1e9 / Piece);
var pageable = Enumerable.Range(0, places).Select(_ => GC.AllocateUninitializedArray<byte>(Piece, pinned: true)).ToArray();
using var lockedBuffer = acc.AllocatePageLocked1D<byte>((long)Math.Min(places, 230) * Piece, uninitialized: true);
var locked = lockedBuffer.GetArray();
var rng = new Random(1);
foreach (var a in pageable) for (int i = 0; i < Piece; i += 512) a[i] = (byte)rng.Next();        // touched, or the pages do not exist yet
for (int i = 0; i < locked.Length; i += 512) locked[i] = (byte)rng.Next();
using var side = (CudaStream)acc.CreateStream();
using var device = acc.Allocate1D<byte>(230L * Piece);
int[] counts = { 1, 2, 4, 16, 64, 230 };
Console.WriteLine($"{acc.Name}, {Environment.ProcessorCount} threads, {places} places of {Piece} bytes; median of {rounds}, us a piece until all are there (us a piece the caller is busy)");
Console.WriteLine($"{"",-44}" + string.Concat(counts.Select(n => $"{n,16}")));

(double Done, double Busy) Median(int n, Action<int[]> send)
{
    var done = new List<double>(); var busy = new List<double>();
    for (int r = 0; r <= rounds; r++)
    {
        var from = Enumerable.Range(0, n).Select(_ => rng.Next(places)).ToArray();
        side.Synchronize();
        long t0 = Stopwatch.GetTimestamp();
        send(from);
        double b = Stopwatch.GetElapsedTime(t0).TotalMicroseconds;
        side.Synchronize();
        if (r == 0) continue;           // warm-up
        done.Add(Stopwatch.GetElapsedTime(t0).TotalMicroseconds / n); busy.Add(b / n);
    }
    done.Sort(); busy.Sort();
    return (done[rounds / 2], busy[rounds / 2]);
}
void Row(string name, Action<int[]> send) => Console.WriteLine($"{name,-44}" + string.Concat(counts.Select(n => { var (d, b) = Median(n, send); return $"{$"{d:F0} ({b:F0})",16}"; })));

for (int again = 0; again < 2; again++)
{
    Row("page-locked", from => { for (int i = 0; i < from.Length; i++) device.View.SubView((long)i * Piece, Piece).BaseView.CopyFromCPUUnsafeAsync(side, ref locked[(long)(from[i] % 230 % (locked.Length / Piece)) * Piece], Piece); });
    Row("pageable", from => { for (int i = 0; i < from.Length; i++) device.View.SubView((long)i * Piece, Piece).BaseView.CopyFromCPUUnsafeAsync(side, ref pageable[from[i]][0], Piece); });
    foreach (var (chunkKb, slots) in new[] { (256, 16), (1024, 8), (Piece / 1024, 8) })
        foreach (int threads in new[] { 0, 1, 2, 3 })
            using (var ring = new Ring(acc, side, chunkKb * 1024, slots, threads))
                Row($"ring of {slots} x {chunkKb} KB, {(threads == 0 ? "the caller copies" : $"{threads} copy threads")}", from => ring.Send(from.Select(f => pageable[f]).ToArray(), device.View, Piece));
}

/// <summary>A page-locked ring: copy threads fill its slots, the caller sends each filled slot to the device in order and frees the slots the device has read.</summary>
sealed class Ring : IDisposable
{
    readonly CudaStream _side; readonly PageLockedArray1D<byte> _buffer; readonly byte[] _ring; readonly int _chunk, _slots; readonly IntPtr[] _events; readonly Thread[] _threads;
    byte[][] _from = Array.Empty<byte[]>(); int _piece, _chunks, _perPiece;
    int _next, _freed, _job, _working; readonly int[] _filled; volatile bool _stop;

    public Ring(CudaAccelerator acc, CudaStream side, int chunk, int slots, int threads)
    {
        _side = side; _chunk = chunk; _slots = slots; _events = new IntPtr[slots]; _filled = new int[slots];
        _buffer = acc.AllocatePageLocked1D<byte>((long)chunk * slots, uninitialized: true); _ring = _buffer.GetArray();
        for (int i = 0; i < slots; i++) CudaException.ThrowIfFailed(CudaAPI.CurrentAPI.CreateEvent(out _events[i], CudaEventFlags.CU_EVENT_DISABLE_TIMING));
        _threads = Enumerable.Range(0, threads).Select(_ => new Thread(Work) { IsBackground = true }).ToArray();
        foreach (var t in _threads) t.Start();
    }

    int Length(int c) => Math.Min(_chunk, _piece - c % _perPiece * _chunk);
    void Fill(int c) { int s = c % _slots; Array.Copy(_from[c / _perPiece], c % _perPiece * _chunk, _ring, (long)s * _chunk, Length(c)); Volatile.Write(ref _filled[s], c + 1); }

    void Work()
    {
        for (int seen = 0; ; seen++)
        {
            while (Volatile.Read(ref _job) == seen) { if (_stop) return; Thread.SpinWait(20); }
            for (int c; (c = Interlocked.Increment(ref _next) - 1) < _chunks;)
            {
                while (c - Volatile.Read(ref _freed) >= _slots) Thread.SpinWait(20);
                Fill(c);
            }
            Interlocked.Decrement(ref _working);
        }
    }

    public void Send(byte[][] from, ArrayView1D<byte, Stride1D.Dense> to, int piece)
    {
        _from = from; _piece = piece; _perPiece = (piece + _chunk - 1) / _chunk; _chunks = from.Length * _perPiece; _next = 0; _freed = 0; Array.Clear(_filled);
        _working = _threads.Length; Interlocked.Increment(ref _job);
        for (int c = 0; c < _chunks; c++)
        {
            int s = c % _slots;
            if (_threads.Length == 0) { while (c - _freed >= _slots) Free(c); Fill(c); }
            else while (Volatile.Read(ref _filled[s]) != c + 1) Free(c);
            to.SubView((long)(c / _perPiece) * piece + c % _perPiece * _chunk, Length(c)).BaseView.CopyFromCPUUnsafeAsync(_side, ref _ring[(long)s * _chunk], Length(c));
            CudaException.ThrowIfFailed(CudaAPI.CurrentAPI.RecordEvent(_events[s], _side.StreamPtr));
        }
        while (Volatile.Read(ref _working) > 0) Thread.SpinWait(20);
    }

    // the oldest slot that was sent (before chunk `sent`), if the device has read it
    void Free(int sent)
    {
        if (_freed < sent && CudaAPI.CurrentAPI.QueryEvent(_events[_freed % _slots]) == CudaError.CUDA_SUCCESS) Volatile.Write(ref _freed, _freed + 1); else Thread.SpinWait(20);
    }

    public void Dispose()
    {
        _stop = true; foreach (var t in _threads) t.Join();
        _side.Synchronize(); foreach (var e in _events) CudaAPI.CurrentAPI.DestroyEvent(e);
        _buffer.Dispose();
    }
}
