namespace SpawnDev.ILGPU.ML.Graph;

/// <summary>
/// A run and the loop that drives it take turns: the loop lets the run go on and waits until it pauses, the run pauses and waits until it may go on. One loop and one run; each may be on any thread.
/// </summary>
internal sealed class TurnTaking
{
    private TaskCompletionSource? _go, _paused;

    /// <summary>The loop, before it starts the run or lets it go on: the task that completes at the run's next pause.</summary>
    public Task NextPause() => (_paused = new(TaskCreationOptions.RunContinuationsAsynchronously)).Task;

    /// <summary>The loop: the paused run goes on. After <see cref="NextPause"/>.</summary>
    public void Go() { var go = _go!; _go = null; go.SetResult(); }

    /// <summary>The run: it pauses here until <see cref="Go"/>.</summary>
    public Task PauseAsync()
    {
        // In a local: as soon as the pause is known, the loop may come back on another thread, call Go and clear the field. Until 2026-12-29 the field was read after that: a long prompt of Qwen4 ended with a
        // NullReferenceException now and then (Lore; since 5.8.86, desktop only: a browser page has one thread here).
        var go = _go = new(TaskCreationOptions.RunContinuationsAsynchronously);
        _paused!.SetResult();
        return go.Task;
    }

    /// <summary>The loop: the paused run ends with <paramref name="why"/>. False when it does not wait.</summary>
    public bool Stop(Exception why) { if (_go == null) return false; var go = _go; _go = null; go.SetException(why); return true; }
}
