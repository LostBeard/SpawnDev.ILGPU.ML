using System.Diagnostics;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML;

/// <summary>
/// Keeps the host at most about <see cref="MostAheadMs"/> ahead of the device while it queues a prompt that can be cancelled. Everything used to be queued at once, so a cancelled request was only noticed when the whole
/// prompt had been read: 823 s for 12,320 tokens on an Intel HD 620, and the next request waited for it. The caller counts work in a unit of its own (rows times layers, rows times nodes of a graph); what a unit takes is
/// measured at every wait, so a device that is fast for the prompt is hardly ever waited for.
/// </summary>
/// <param name="accelerator">The device.</param>
/// <param name="firstWait">After how many pieces of work to wait as long as nothing is measured yet.</param>
internal sealed class PromptPace(Accelerator accelerator, int firstWait)
{
    /// <summary>How far ahead of the device the host may be, by the last measurement; at least one piece of work. 0: a wait after every piece.</summary>
    public double MostAheadMs { get; set; } = PromptParts.AheadMs;
    /// <summary>Waits so far (tests).</summary>
    public int Waits { get; private set; }

    private double _longest;
    /// <summary>The longest time between two waits since the last call, so no launch took longer. 0: it was never waited for.</summary>
    public double TakeLongest() { double l = _longest; _longest = 0; return l; }

    private double _msPerUnit, _work;      // measured, 0 = not yet; launched since the last wait
    private int _pieces;
    private long _since;

    /// <summary>A prompt begins: nothing of it is launched.</summary>
    public void Begin() { _work = 0; _pieces = 0; _since = Stopwatch.GetTimestamp(); }

    /// <summary>A piece of <paramref name="work"/> units was launched. Waits for the device when enough is queued.</summary>
    public async ValueTask LaunchedAsync(double work)
    {
        _work += work; _pieces++;
        if (MostAheadMs > 0 && (_msPerUnit == 0 ? _pieces < firstWait : _work * _msPerUnit < MostAheadMs)) return;
        await WaitAsync().ConfigureAwait(false);
    }

    /// <summary>Nothing may be queued now: the time that the host takes before the next piece is not the device's.</summary>
    public void Prepared() { if (_work == 0) _since = Stopwatch.GetTimestamp(); }

    /// <summary>Waits for what is queued, if anything is.</summary>
    public async ValueTask WaitAsync()
    {
        if (_work == 0) return;
        await accelerator.SynchronizeAsync().ConfigureAwait(false);
        double ms = Stopwatch.GetElapsedTime(_since).TotalMilliseconds; _longest = Math.Max(_longest, ms);
        // pieces of the same size in units take different times (an attention, an addition), and the first ones compile kernels: the estimate rises at once and falls slowly
        _msPerUnit = Math.Max(Math.Max(1e-9, ms / _work), _msPerUnit / 2);
        Waits++; Begin();
    }
}
