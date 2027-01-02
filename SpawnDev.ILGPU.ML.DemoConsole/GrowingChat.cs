using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;
using SpawnDev.ILGPU.ML;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Pipelines;
using SpawnDev.ILGPU.ML.Preprocessing;

/// <summary>
/// A chat of a real mixture of experts whose K/V store grows with it (CUDA): over the first 4,096 tokens one by one, over 8,192, to some ten thousand, saved, a short chat (the store shrinks), back from the file, and a short one again.
/// GGUFGROWS &lt;model.gguf&gt; [context=65536] [long=41000] [nodrafts]. Run it a second time with GGUF_MOE_IN_PLACE=0, where the store is whole from the start: the lines that begin with "ANSWER" have to be the same.
/// Ends with 1 when a write took memory that nobody had asked for, or when the store did not grow and shrink.
/// </summary>
static class GrowingChat
{
    public static async Task<int> Run(string[] args)
    {
        int Of(string name, int otherwise) => int.Parse(args.FirstOrDefault(a => a.StartsWith(name + "="))?[(name.Length + 1)..] ?? otherwise.ToString()); int context = Of("context", 65536), far = Of("long", 41000);
        using var ctx = MLContext.Create().ToContext(); using var acc = ctx.CreateCudaAccelerator(0); var clock = System.Diagnostics.Stopwatch.StartNew(); long Free() => acc.TryGetFreeMemory(out long f) ? f >> 20 : -1;
        using var gen = await GgufGenerator.CreateAsync(acc, GGUFSplitStream.OpenFile(args[1]), context, ownsStream: true, drafts: args.Contains("nodrafts") ? false : null, kvPrecision: args.Contains("kv=q8") ? SpawnDev.ILGPU.ML.Kernels.KVCachePrecision.Q8 : SpawnDev.ILGPU.ML.Kernels.KVCachePrecision.F16); var session = gen.Session!; bool grows = session.StoreGrows; long least = long.MaxValue;
        string Memory() { long taken = acc.AllocatedDeviceBytes >> 20, free = Free(); least = Math.Min(least, free); return $"room for {session.MappedTokens:N0} tokens, pool {(session.Experts?.DeviceBytes ?? 0) >> 20:N0} MB, allocated {taken:N0}, free {free:N0}"; }
        Console.WriteLine($"# {Path.GetFileName(args[1])}, loaded in {clock.Elapsed.TotalSeconds:F0} s for {context:N0} tokens, {(session.HasMtp ? "with" : "without")} the draft block; the store of {gen.KvPrecision} {(grows ? "grows" : "is whole")}; {Memory()}");

        // a log book nobody has learned by heart, another one for the short chats
        int[] Book(int seed, int tokens)
        {
            var r = new Random(seed); string[] words = ["harbour", "lantern", "orchard", "ledger", "quarry", "meadow", "copper", "window", "bridge", "kettle", "garden", "market"]; var text = new System.Text.StringBuilder(); var ids = Array.Empty<int>();
            for (int day = 1; ids.Length < tokens; day++) { text.Append($"Day {day}: the keeper wrote about the {words[r.Next(12)]} and the {words[r.Next(12)]}, and counted {r.Next(100, 1000)} boats.\n"); if (day % 200 == 0 || tokens < 2000) ids = gen.Tokenizer.Encode(text.ToString()); }
            return ids[..tokens];
        }
        var book = Book(7, far + 1000); var chat = new List<int>(); int most = 0;
        async Task Answer(string name, int[] prompt, int wanted)
        {
            clock.Restart(); double first = 0; var a = await gen.GenerateAsync(prompt, new GenerationConfig { MaxNewTokens = wanted, Strategy = "greedy", IgnoreEos = true }, onDelta: _ => { if (first == 0) first = clock.Elapsed.TotalSeconds; return Task.CompletedTask; });
            double all = clock.Elapsed.TotalSeconds; chat = prompt.Concat(a.GeneratedTokenIds).ToList(); most = Math.Max(most, session.MappedTokens); ulong hash = 14695981039346656037; foreach (int id in a.GeneratedTokenIds) hash = (hash ^ (uint)id) * 1099511628211;
            Console.WriteLine($"ANSWER {name}: {prompt.Length:N0} tokens, {a.GeneratedTokenIds.Length} written, {hash:x16}"); var d = gen.LastDrafts;
            Console.WriteLine($"   {gen.LastReusedPrefix:N0} were there, first word after {first:F2} s, then {(all - first) * 1000 / Math.Max(1, a.GeneratedTokenIds.Length - 1):F1} ms a token{(d is { } x ? $", drafts {x.Right} of {x.Drafted}" : "")}; {Memory()}");
        }
        int[] On(int upto) => chat.Concat(book[chat.Count..upto]).ToArray();
        await Answer("a short chat", book[..300], 200);
        await Answer("over 4,096, one by one", On(4060), 100);
        await Answer("over 8,192", On(8300), 64);
        await Answer("a long text", On(far), 64); int grown = session.MappedTokens;
        string file = Path.Combine(Path.GetTempPath(), $"growing-chat-{Environment.ProcessId}.kv"); int saved;
        try
        {
            clock.Restart(); await using (var to = File.Create(file)) saved = await gen.SavePrefixAsync(to, model: "growing-chat"); Console.WriteLine($"ANSWER saved: {saved:N0} tokens"); Console.WriteLine($"   {new FileInfo(file).Length >> 20:N0} MB in {clock.Elapsed.TotalSeconds:F1} s"); var before = chat.ToArray();
            await Answer("a short chat behind the long one", Book(8, 300), 400); int shrunk = session.MappedTokens;
            clock.Restart(); int came; await using (var from = File.OpenRead(file)) came = await gen.LoadPrefixAsync(from, model: "growing-chat"); Console.WriteLine($"ANSWER back from the file: {came:N0} tokens"); Console.WriteLine($"   in {clock.Elapsed.TotalSeconds:F1} s; {Memory()}");
            chat = before.ToList(); await Answer("the long chat goes on", On(far + 300), 64);
            await Answer("a short chat at the end", Book(9, 300), 400); int unasked = session.RowsUnasked;
            Console.WriteLine($"# {unasked} writes took memory unasked; {session.Experts?.ResizedInPlace ?? 0} changes of the pool; at least {least:N0} MB were free");
            return unasked > 0 || grows && (grown < far || shrunk > grown - 4096 || session.MappedTokens > grown - 4096) ? 1 : 0;
        }
        finally { File.Delete(file); }
    }
}
