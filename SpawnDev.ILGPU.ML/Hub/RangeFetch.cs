using SpawnDev.SpawnJS;
using SpawnDev.SpawnJS.JSObjects;

namespace SpawnDev.ILGPU.ML.Hub;

/// <summary>
/// The browser's fetch for a RANGE of a file whose address may redirect. Safari leaves the Range header out when it follows a redirect, also one on the same host: the answer is then 200 with the whole file. MEASURED on real devices (Seven,
/// 2026-12-30: Safari 17.3 and 27, iPhone 17 with iOS 26; Chrome and Firefox keep it): a range of a Hugging Face file, whose address always redirects, brought the whole file. A resumed download began at byte 0 every time, and
/// <see cref="FetchRangeStream"/> read gigabytes into memory for one piece. So such an answer is given up before its body is read, and the address it came from is asked for the range itself.
/// </summary>
internal static class RangeFetch
{
    /// <summary>Tests: a redirect loses the range here as in Safari.</summary>
    internal static bool LosesRangeAtRedirects;
    /// <summary>Ranges that a redirect lost and that were asked for again (tests, diagnostics).</summary>
    internal static int AskedAgain;

    /// <summary>
    /// Fetches <paramref name="url"/> with <paramref name="options"/>, whose headers have a Range. The answer, and the address the file really has: behind a redirect the one it led to, otherwise <paramref name="url"/>. The caller disposes the answer.
    /// </summary>
    public static async Task<(Response Answer, string Landed)> AskAsync(SpawnJSRuntime js, string url, FetchOptions options)
    {
        var answer = LosesRangeAtRedirects ? await AsSafariAsync(js, url, options).ConfigureAwait(false) : await js.Fetch(url, options).ConfigureAwait(false);
        string landed = answer.Redirected && !string.IsNullOrEmpty(answer.Url) ? answer.Url : url;
        if ((int)answer.Status != 200 || landed == url) return (answer, landed);
        // The whole file though a part was asked for: lost on the way, or the file is another one by now (If-Range), or the host knows no ranges. The address itself says which: in the last two cases it answers 200 again.
        await GiveUpAsync(answer).ConfigureAwait(false); AskedAgain++;
        return (await js.Fetch(landed, options).ConfigureAwait(false), landed);
    }

    // Disposing the answer lets go of the object only: its body would go on arriving.
    private static async Task GiveUpAsync(Response answer)
    {
        try { using var body = answer.Body; if (body != null) await body.Cancel().ConfigureAwait(false); } catch { /* it had ended */ }
        answer.Dispose();
    }

    private static async Task<Response> AsSafariAsync(SpawnJSRuntime js, string url, FetchOptions options)
    {
        var headers = options.Headers; options.Headers = null;
        Response answer; try { answer = await js.Fetch(url, options).ConfigureAwait(false); } finally { options.Headers = headers; }
        if (answer.Redirected) return answer;
        await GiveUpAsync(answer).ConfigureAwait(false); return await js.Fetch(url, options).ConfigureAwait(false);
    }
}
