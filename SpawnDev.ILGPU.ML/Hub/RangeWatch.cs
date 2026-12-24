namespace SpawnDev.ILGPU.ML.Hub;

/// <summary>
/// Asks for a part of a file a second time when nothing has arrived for too long, and takes whichever answer comes first.
/// </summary>
/// <remarks>
/// A connection can go silent without an error: no byte, and no failure a retry could act on (Tuvok, 2026-12-24: four ranges of the picture page's download stood still for 43 seconds). Silent and slow look alike from here, because a range shows nothing
/// until it is complete. So the first request is never given up for being late: it goes on beside the second, and a slow line loses nothing it has fetched. When the second wins, the first was silent, and the ranges asked for before it are asked for again at
/// once. When the first wins, the line is slow, and the watch waits twice as long before it asks again. It never counts as a failed attempt.
/// </remarks>
internal sealed class RangeWatch(TimeSpan askAgainAfter)
{
    private long _arrived = Environment.TickCount64, _silentBefore = long.MinValue, _recentMs;
    private double _patience = 1;

    /// <summary>Second requests made.</summary>
    public int Asked { get; private set; }
    /// <summary>Second requests that were answered first: the one before them was silent.</summary>
    public int Won { get; private set; }
    /// <summary>How long nothing may arrive before the next part is asked for again: 15 seconds by default, longer on a line whose parts take long.</summary>
    public double LimitMs => Math.Max(askAgainAfter.TotalMilliseconds, 4.0 * _recentMs) * _patience;

    private sealed record Request<T>(Task<T> Task, CancellationTokenSource Stop, long Began);

    /// <param name="ask">Asks for the part; called again for a second request (the argument says so). The token stops this one request.</param>
    /// <param name="isNext">True while this part is the one everything waits for. Only that one is asked for twice; four late ranges on a slow line would double its load otherwise.</param>
    /// <param name="drop">Gets the answer that came too late.</param>
    /// <param name="ct">Ends the whole wait at once, also when a request does not answer to its token.</param>
    public async Task<T> RunAsync<T>(Func<bool, CancellationToken, Task<T>> ask, Func<bool> isNext, Action<T> drop, CancellationToken ct)
    {
        var open = new List<Request<T>>(2);
        void Ask() { var stop = CancellationTokenSource.CreateLinkedTokenSource(ct); open.Add(new(ask(open.Count > 0, stop.Token), stop, Environment.TickCount64)); }
        void GiveUp(Request<T> r)
        {
            open.Remove(r); r.Stop.Cancel(); r.Stop.Dispose();
            _ = r.Task.ContinueWith(t => { if (t.IsCompletedSuccessfully) drop(t.Result); else _ = t.Exception; }, TaskScheduler.Default);
        }
        try
        {
            Ask(); long began = open[0].Began; var look = TimeSpan.FromMilliseconds(Math.Clamp(askAgainAfter.TotalMilliseconds / 4, 10, 1000));
            while (true)
            {
                await Task.WhenAny(open.Select(r => (Task)r.Task).Append(Task.Delay(look, ct))).ConfigureAwait(false);
                ct.ThrowIfCancellationRequested();
                long now = Environment.TickCount64;
                if (open.Find(r => r.Task.IsCompleted) is { } done)
                {
                    if (!done.Task.IsCompletedSuccessfully && open.Count > 1) { GiveUp(done); continue; }      // the other one can still make it
                    open.Remove(done); done.Stop.Dispose(); var result = await done.Task.ConfigureAwait(false);
                    _arrived = now; _recentMs = now - done.Began;
                    if (done.Began > began) { Won++; _silentBefore = Math.Max(_silentBefore, done.Began); }
                    else if (open.Count > 0) _patience *= 2;
                    return result;
                }
                bool overtaken = open.Count == 1 && began < _silentBefore;
                if (!overtaken && !(isNext() && now - Math.Max(_arrived, open[^1].Began) > LimitMs)) continue;
                if (open.Count > 1) GiveUp(open[1]);      // the second one is silent as well; the first keeps its chance
                Asked++; Ask();
            }
        }
        finally { while (open.Count > 0) GiveUp(open[^1]); }
    }
}
