using Microsoft.Playwright;

namespace PlaywrightMultiTest
{
    public static class IPageExtensions
    {
        /// <summary>
        /// Polls <paramref name="condition"/> until it is true or <paramref name="timeoutMs"/> passes. Each poll is bounded by the time left:
        /// a page whose main thread never yields (a busy loop) never answers an evaluate, and an unbounded <c>await condition()</c> then held
        /// the whole lane past the deadline (2026-12-15, run 155: one test's renderer spun at 100% for 63 min and the 600 s cap never fired).
        /// </summary>
        public static async Task WaitForConditionAsync(this IPage page, Func<Task<bool>> condition, int timeoutMs = 600_000)
        {
            var sw = System.Diagnostics.Stopwatch.StartNew();
            while (sw.ElapsedMilliseconds < timeoutMs)
            {
                var poll = condition();
                var left = Math.Max(1, timeoutMs - (int)sw.ElapsedMilliseconds);
                if (await Task.WhenAny(poll, Task.Delay(left)).ConfigureAwait(false) != poll)
                    throw new TimeoutException($"Condition was not met within {timeoutMs / 1000} s: the page stopped answering (its main thread never yields: a busy loop?).");
                if (await poll.ConfigureAwait(false)) return;
                await Task.Delay(100).ConfigureAwait(false); // Polling interval
            }
            throw new TimeoutException("Condition was not met within the timeout.");
        }
    }
}
