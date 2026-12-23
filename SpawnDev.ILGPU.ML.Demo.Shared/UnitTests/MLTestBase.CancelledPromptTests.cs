using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Pipelines;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// A prompt that is cancelled while <see cref="GgufBatchDecoder"/> reads it: nothing more is queued, and the cache keeps the chunks that were complete, no more. The same prompt then goes on from
    /// there with the same logits, bit for bit, and another prompt that shares its beginning gets the tokens a fresh read gives. A token that is cancelled already changes nothing. How often the host waits
    /// for the device: at every layer when the device is slow for the limit, never when it is fast, never without a token that can be cancelled. Tiny Llama, chunks of 8.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task GgufBatchDecoder_CancelledPrompt_GoesOnWhereItStopped() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.WebGPU))
            throw new UnsupportedTestException("the batch decoder's backends (CUDA, OpenCL, WebGPU)");
        var assets = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        using var dec = await GgufBatchDecoder.CreateAsync(accelerator, new MemoryStream(await assets.GetByteArrayAsync("test-train/tiny-llama-f16.gguf")), 64, 1, null);
        if (dec.Layers < 2) throw new Exception("the test needs a model with two layers");
        const int Chunk = 8, N = 40, New = 8; dec.PrefillChunk = Chunk; var none = new HashSet<int>(); int last = dec.Layers - 1;
        var prompt = Enumerable.Range(0, N).Select(i => (i * 37 + 5) % dec.Vocab).ToArray();
        var other = prompt[..20].Concat(Enumerable.Range(0, 20).Select(i => (i * 53 + 11) % dec.Vocab)).ToArray();      // shares 20 tokens: two chunks and a half
        if (other[20] == prompt[20]) throw new Exception("the two prompts share more than 20 tokens");
        async Task<int[]> Answer(int[] ids, bool reuse, CancellationToken ct = default) => (await dec.GenerateAsync(ids, 1, New, 0f, 1f, 1, none, ct: ct, reusePrefix: reuse))[0];
        async Task<float[]> Logits(int[] ids, bool reuse) { await dec.PrefillAsync(ids, 0f, reuse); return await dec.ReadLogitsAsync(); }
        var wantLogits = await Logits(prompt, false); var want = await Answer(prompt, false); var wantOther = await Answer(other, false);
        if (want.SequenceEqual(wantOther)) throw new Exception("both prompts have the same answer: the test would see nothing");
        if (dec.PromptWaits != 0) throw new Exception($"{dec.PromptWaits} waits in prompts nobody can cancel");

        var seen = new List<(int Position, int Layer)>();
        // reads `ids` and cancels right behind one layer of one chunk
        async Task Stop(int[] ids, int position, int layer)
        {
            using var stop = new CancellationTokenSource(); seen.Clear();
            dec.PromptLayerQueued = (p, l) => { seen.Add((p, l)); if (p == position && l == layer) stop.Cancel(); };
            try { await ExpectThrows<OperationCanceledException>($"cancelled at {position}, layer {layer}", () => Answer(ids, true, stop.Token)); }
            finally { dec.PromptLayerQueued = null; }
            if (seen.Count == 0 || seen[^1] != (position, layer)) throw new Exception($"cancelled at {position}, layer {layer}, but went on to {(seen.Count == 0 ? "nothing" : seen[^1])}");
        }
        void Kept(string what, int rows) { if (dec.LastReusedPrefix != rows) throw new Exception($"{what}: {dec.LastReusedPrefix} tokens were kept, expected {rows}"); }
        void Same<T>(string what, T[] got, T[] expected) where T : IEquatable<T> { if (!got.AsSpan().SequenceEqual(expected)) throw new Exception($"{what}: not what a fresh read gives"); }

        foreach (double limit in new[] { 0.0, 1e12 })      // the host waits at every layer; then, knowing the device, never
        {
            string at = $"at most {limit:G3} ms ahead, "; dec.MostAheadMs = limit;
            await Logits(prompt, false);                                  // leaves no beginning to keep
            await Stop(prompt, 16, 0);                                    // in the third chunk: two are complete
            Same(at + "the same prompt", await Logits(prompt, true), wantLogits); Kept(at + "the same prompt", 16);
            await Stop(prompt, 16, 0);
            Same(at + "another prompt", await Answer(other, true), wantOther); Kept(at + "another prompt", 16);      // it shares 20 tokens, but the third chunk is not whole
            await Answer(prompt, false); await Stop(other, 20, 0);        // in the first chunk behind a kept beginning: only that is left
            Same(at + "the prompt before", await Answer(prompt, true), want); Kept(at + "the prompt before", 20);
            await Answer(other, false); await Stop(prompt, 20 + Chunk, last);      // behind a chunk's last layer: it counts
            Same(at + "stopped between two chunks", await Answer(prompt, true), want); Kept(at + "stopped between two chunks", 20 + 2 * Chunk);
            using var over = new CancellationTokenSource(); over.Cancel();
            await ExpectThrows<OperationCanceledException>("a token that is cancelled already", () => Answer(other, true, over.Token));
            Same(at + "after a request that never began", await Answer(prompt, true), want); Kept(at + "after a request that never began", N - 1);
        }

        using var can = new CancellationTokenSource(); int layers = N / Chunk * dec.Layers;
        foreach (var (limit, waits) in new[] { (0.0, layers), (1e12, 0) })
        {
            dec.MostAheadMs = limit; int before = dec.PromptWaits;
            Same($"at most {limit:G3} ms ahead", await Answer(prompt, false, can.Token), want);
            if (dec.PromptWaits - before != waits) throw new Exception($"at most {limit:G3} ms ahead: {dec.PromptWaits - before} waits, expected {waits}");
        }
        Console.WriteLine($"[cancelled prompt] {accelerator.AcceleratorType}: {dec.Layers} layers, stops in and between chunks, the same answers");
    });
}
