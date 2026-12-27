namespace SpawnDev.ILGPU.ML.Hub;

/// <summary>
/// The body of an HTTP response whose reads do not wait forever: a read that gets no byte for <c>limit</c> throws an <see cref="IOException"/> (its inner
/// exception is a <see cref="TimeoutException"/>), which <see cref="ModelDownloadRetry"/> takes for a broken connection and resumes from. The clock starts
/// again with every read, so a slow transfer that is moving never trips it.
/// </summary>
/// <remarks>
/// Every body read with <see cref="HttpCompletionOption.ResponseHeadersRead"/> needs it: <see cref="HttpClient.Timeout"/> stops applying once the headers
/// have arrived, and neither HttpClient nor TCP notices a host that keeps the connection open and sends nothing. (2026-12-26, the gate of 5.8.86: the
/// headers of a 522 KB file came, then not one byte in ten minutes. <see cref="HttpRangeStream"/> had learned the same on 2026-11-01, for itself only.)
/// </remarks>
internal sealed class StallLimitedStream(Stream body, TimeSpan limit, string what) : Stream
{
    /// <summary>The limit where a caller sets none: what <see cref="HttpRangeStream.StallTimeout"/> has.</summary>
    internal static readonly TimeSpan DefaultLimit = TimeSpan.FromSeconds(60);

    private CancellationTokenSource _clock = new();     // one for all reads: a fast download reads thousands of times a second

    public override async ValueTask<int> ReadAsync(Memory<byte> buffer, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        var clock = _clock;
        try
        {
            using var caller = cancellationToken.UnsafeRegister(static c => ((CancellationTokenSource)c!).Cancel(), clock);
            clock.CancelAfter(limit);
            return await body.ReadAsync(buffer, clock.Token).ConfigureAwait(false);
        }
        catch (Exception ex) when (clock.IsCancellationRequested)
        {
            cancellationToken.ThrowIfCancellationRequested();       // the caller stopped it, not the clock
            throw new IOException($"{what}: no bytes for {limit.TotalSeconds:0.#} s", new TimeoutException("The host keeps the connection open and sends nothing.", ex));
        }
        finally
        {
            if (!clock.TryReset()) { clock.Dispose(); _clock = new(); }     // it ran out, perhaps at the very moment the bytes came
        }
    }

    public override Task<int> ReadAsync(byte[] buffer, int offset, int count, CancellationToken cancellationToken)
        => ReadAsync(buffer.AsMemory(offset, count), cancellationToken).AsTask();

    /// <summary>Not limited: a synchronous read cannot be stopped. Nothing in the library reads a response this way.</summary>
    public override int Read(byte[] buffer, int offset, int count) => body.Read(buffer, offset, count);

    public override bool CanRead => body.CanRead;
    public override bool CanSeek => false;
    public override bool CanWrite => false;
    public override long Length => body.Length;
    public override long Position { get => body.Position; set => throw new NotSupportedException(); }
    public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();
    public override void SetLength(long value) => throw new NotSupportedException();
    public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();
    public override void Flush() { }

    protected override void Dispose(bool disposing)
    {
        if (disposing) { body.Dispose(); _clock.Dispose(); }
        base.Dispose(disposing);
    }

    public override async ValueTask DisposeAsync()
    {
        await body.DisposeAsync().ConfigureAwait(false); _clock.Dispose();
        GC.SuppressFinalize(this);
    }
}
