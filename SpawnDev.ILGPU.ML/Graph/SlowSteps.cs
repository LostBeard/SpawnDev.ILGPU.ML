namespace SpawnDev.ILGPU.ML.Graph;

/// <summary>
/// Which steps of a model keep the device busy longest. Windows resets the driver of a graphics card when one launch takes longer than about two seconds, and the error then names whatever waited for the device next, not the
/// step that was too long. With <see cref="Report"/> set, the executor waits after every step (so a run is slower) and writes the longest ones when the run ends. On a card that resets, run a small input and scale up:
/// attention grows with the square of the length.
/// </summary>
public static class SlowSteps
{
    /// <summary>How many steps to name after every run; 0 is off. The environment variable <c>ML_SLOW_STEPS</c> sets it for a program that is already built.</summary>
    public static int Report { get; set; } = int.TryParse(Environment.GetEnvironmentVariable("ML_SLOW_STEPS"), out int steps) ? steps : 0;

    /// <summary>Where the lines go: the console, unless set.</summary>
    public static Action<string> Log { get; set; } = Console.WriteLine;

    private static readonly AsyncLocal<Run?> _now = new();

    /// <summary>The run the current step belongs to, or null.</summary>
    internal static Run? Now => _now.Value;

    /// <summary>Starts a run. Null when nothing is asked for, and in the body of an If or a Loop, whose steps belong to the run around it.</summary>
    internal static Run? Begin() => Report > 0 && _now.Value == null ? _now.Value = new Run() : null;

    internal sealed class Run : IDisposable
    {
        private readonly List<(double Waited, double Launching, string What)> _steps = new();
        private double _waited; private int _count;

        /// <summary>One step: how long the device needed after it was launched, and how long launching took (which includes building its kernel the first time).</summary>
        internal void Add(double waited, double launching, string what)
        {
            _waited += waited; _count++;
            if (_steps.Count >= Report && waited <= _steps[^1].Waited) return;
            int at = _steps.FindIndex(s => s.Waited < waited); _steps.Insert(at < 0 ? _steps.Count : at, (waited, launching, what)); if (_steps.Count > Report) _steps.RemoveAt(_steps.Count - 1);
        }

        /// <summary>Writes the report.</summary>
        public void Dispose()
        {
            _now.Value = null; if (_count == 0) return;
            Log($"[ML] {_count} steps, the device was waited for {_waited:F0} ms; the longest: " + string.Join("; ", _steps.Select(s => $"{s.Waited:F1} ms (launched in {s.Launching:F1}) {s.What}")));
        }
    }
}
