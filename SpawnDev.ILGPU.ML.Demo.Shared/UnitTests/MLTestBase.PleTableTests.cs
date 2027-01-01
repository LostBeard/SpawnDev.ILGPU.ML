using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Pipelines;
using SpawnDev.ILGPU.ML.Preprocessing;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// Gemma 4's per-layer table on the device (<see cref="PleEmbedSource.OnDevice"/>): a chat has the tokens it has with the rows from the host, its steps run ahead, and the memory is given back when somebody needs it, between two answers and
    /// in the middle of one, without another token. It comes by itself where the device says that there is room, and only there.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task<string> GgufGenerator_PerLayerTable_OnTheDevice_SameTokens() => await RunTestWithResult(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.WebGPU or AcceleratorType.Cuda)) throw new UnsupportedTestException("the table goes to the device where steps are recorded: WebGPU, CUDA");
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available"); var file = await http.GetByteArrayAsync("test-models/gemma4e-tiny.gguf");
        var saved = PleEmbedSource.OnDevice; var budget = accelerator.DeviceMemoryBudgetBytes; const int Long = 32;
        async Task<(string[] Said, int Ahead, long[] Table)> Chat(bool? onDevice, string takeBack = "")
        {
            PleEmbedSource.OnDevice = onDevice; using var gen = await GgufGenerator.CreateAsync(accelerator, new MemoryStream(file), 256, ownsStream: true, drafts: false, engine: GgufEngine.Generator);
            var context = Enumerable.Range(0, 12).Select(i => 3 + 7 * i % 40).ToList(); var said = new List<string>(); var table = new List<long> { gen.SpareDeviceBytes }; int ahead = 0;
            for (int question = 0; question < 3; question++)
            {
                if (question == 1 && takeBack == "between") { PleEmbedSource.OnDevice = false; accelerator.ReclaimDeviceMemory(long.MaxValue); if (gen.SpareDeviceBytes != 0) throw new Exception("the table was not given back between two answers"); }
                int n = 0; var r = await gen.GenerateAsync(context.ToArray(), new GenerationConfig { MaxNewTokens = Long, IgnoreEos = true }, onDelta: _ =>
                {
                    if (question == 1 && takeBack == "within" && ++n == 9) { PleEmbedSource.OnDevice = false; accelerator.ReclaimDeviceMemory(long.MaxValue); if (gen.SpareDeviceBytes == 0) throw new Exception("the table went while a step may have been reading it"); }
                    return Task.CompletedTask;
                });
                if (question == 1 && takeBack == "within" && n < 9) throw new Exception($"the answer came in {n} parts: nothing was taken back, this tests nothing");
                said.Add(string.Join(' ', r.GeneratedTokenIds!)); table.Add(gen.SpareDeviceBytes); ahead = Math.Max(ahead, gen.StepsRunAhead); context.AddRange(r.GeneratedTokenIds!); context.AddRange(new[] { 5 + question, 9, 11 });
            }
            return (said.ToArray(), ahead, table.ToArray());
        }
        try
        {
            var host = await Chat(false); if (host.Table.Any(t => t != 0) || host.Ahead != 0) throw new Exception($"without the table: {string.Join(' ', host.Table)} bytes, {host.Ahead} steps ahead");
            if (host.Said.Max(s => s.Split(' ').Distinct().Count()) < 3) throw new Exception($"the answers say next to nothing, this tests nothing: {string.Join(" | ", host.Said)}");
            var device = await Chat(true); var between = await Chat(true, "between"); var within = await Chat(true, "within");
            foreach (var (name, chat) in new[] { ("on the device", device), ("given back between two answers", between), ("given back within an answer", within) })
            {
                for (int i = 0; i < 3; i++) if (chat.Said[i] != host.Said[i]) throw new Exception($"{name}, answer {i + 1}:\n  {chat.Said[i]}\nwith the rows from the host\n  {host.Said[i]}");
                if (chat.Table[0] == 0 || chat.Ahead < Long - 6) throw new Exception($"{name}: {chat.Table[0]} bytes at first, {chat.Ahead} steps ahead");
            }
            if (device.Table.Any(t => t != device.Table[0])) throw new Exception($"the table did not stay: {string.Join(' ', device.Table)}");
            if (between.Table[2] != 0 || within.Table[1] == 0 || within.Table[2] != 0) throw new Exception($"given back too late: between {string.Join(' ', between.Table)}, within {string.Join(' ', within.Table)}");
            // by itself: with room, and without
            accelerator.DeviceMemoryBudgetBytes = accelerator.AllocatedDeviceBytes + (2L << 30); var room = await Chat(null); accelerator.DeviceMemoryBudgetBytes = accelerator.AllocatedDeviceBytes + (60L << 20); var none = await Chat(null);
            if (room.Table[0] == 0 || none.Table[0] != 0) throw new Exception($"by itself: {room.Table[0]} bytes with room, {none.Table[0]} without");
            if (!room.Said.SequenceEqual(host.Said) || !none.Said.SequenceEqual(host.Said)) throw new Exception("other tokens when the device decides");
            return $"same tokens, {device.Table[0]:N0} bytes, {device.Ahead} steps ahead, {within.Ahead} in a chat whose table goes within an answer";
        }
        finally { PleEmbedSource.OnDevice = saved; accelerator.DeviceMemoryBudgetBytes = budget; }
    });

    /// <summary>
    /// In the browser the table of a model in the browser's cache comes behind the load: an answer that begins before it is there has the same tokens, its step is recorded once it is, and memory that somebody asks for while it comes is given
    /// back.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task<string> GgufGenerator_PerLayerTable_BehindTheLoad_SameTokens() => await RunTestWithResult(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.WebGPU) throw new UnsupportedTestException("a table that comes behind the load: WebGPU, from the browser's cache");
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available"); var file = await http.GetByteArrayAsync("test-models/gemma4e-tiny.gguf"); const string Key = "gemma4e-tiny.gguf"; const int Long = 48, Held = 9;
        using var cache = new Hub.OpfsModelCache(RequireBrowserRuntime()) { CacheDirectoryName = "ilgpu-ml-test-behind", PartBytes = 64 * 1024 }; if (!await cache.IsAvailableAsync()) throw new UnsupportedTestException("no OPFS");
        var saved = PleEmbedSource.OnDevice; var prompt = Enumerable.Range(0, 12).Select(i => 3 + 7 * i % 40).ToArray();
        // hold: the table waits until the answer has so many tokens; ask: its memory is asked for then
        async Task<(string Said, bool ComesAtFirst, bool RecordedBefore, bool Recorded, long Table)> Answer(bool? onDevice, bool hold, bool ask = false)
        {
            PleEmbedSource.OnDevice = onDevice; var held = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously); PleEmbedSource.HeldBack = hold ? held.Task : null;
            try
            {
                using var gen = await GgufGenerator.CreateAsync(accelerator, await cache.OpenCachedAsync(Key) ?? throw new Exception("not in the cache"), 256, ownsStream: true, drafts: false, engine: GgufEngine.Generator);
                bool comes = !gen.RestOfTheLoad.IsCompleted, before = false; int n = 0;
                var r = await gen.GenerateAsync(prompt, new GenerationConfig { MaxNewTokens = Long, IgnoreEos = true }, onDelta: async _ =>
                {
                    if (!hold || ++n != Held) return;
                    before = gen.HasRecordedStep; if (ask) { accelerator.ReclaimDeviceMemory(long.MaxValue); PleEmbedSource.OnDevice = false; }
                    held.TrySetResult(); await gen.RestOfTheLoad;
                });
                if (hold && n < Held) throw new Exception($"the answer came in {n} parts: the table was never let go, this tests nothing");
                await gen.RestOfTheLoad; return (string.Join(' ', r.GeneratedTokenIds!), comes, before, gen.HasRecordedStep, gen.SpareDeviceBytes);
            }
            finally { held.TrySetResult(); PleEmbedSource.HeldBack = null; }
        }
        try
        {
            await using (var bytes = new MemoryStream(file)) await ((Hub.IModelStore)cache).PutAsync(Key, bytes);
            int calls = Hub.OpfsEntryStream.RangeCalls; var host = await Answer(false, false); var late = await Answer(true, true); var asked = await Answer(true, true, ask: true); var soon = await Answer(true, false);
            if (Hub.OpfsEntryStream.RangeCalls == calls) throw new Exception("nothing was read in ranges");
            if (host.Said.Split(' ').Distinct().Count() < 3) throw new Exception($"the answer says next to nothing, this tests nothing: {host.Said}");
            foreach (var (name, a) in new[] { ("a table that comes in the middle", late), ("one whose memory is asked for while it comes", asked), ("one that comes at once", soon) }) if (a.Said != host.Said) throw new Exception($"{name}:\n  {a.Said}\nwith the rows from the file\n  {host.Said}");
            if (host.Table != 0 || !late.ComesAtFirst || late.RecordedBefore || !late.Recorded || late.Table == 0) throw new Exception($"in the middle: comes behind the load {late.ComesAtFirst}, recorded before it {late.RecordedBefore}, after it {late.Recorded}, {late.Table} bytes; without {host.Table}");
            if (!asked.ComesAtFirst || asked.RecordedBefore || asked.Table != 0) throw new Exception($"asked for while it came: {asked.Table} bytes stay, comes behind the load {asked.ComesAtFirst}, recorded before {asked.RecordedBefore}");
            if (soon.Table != late.Table || !soon.Recorded) throw new Exception($"at once: {soon.Table} bytes, recorded {soon.Recorded}");
            return $"same tokens, {late.Table:N0} bytes behind the load";
        }
        finally { PleEmbedSource.OnDevice = saved; try { await cache.ClearAllAsync(); } catch { } }
    });
}
