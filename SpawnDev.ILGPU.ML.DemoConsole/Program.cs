using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.CPU;
using ILGPU.Runtime.Cuda;
using SpawnDev.ILGPU.ML;
using SpawnDev.ILGPU.ML.DemoConsole;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;
using System.Reflection;
using System.Text.Json;

// Auto-flush stdout so PlaywrightMultiTest sees output immediately
Console.SetOut(new StreamWriter(Console.OpenStandardOutput()) { AutoFlush = true });
// compiled kernels stay on disk between two starts, as in SpawnDev.AI's server and BrainSpawn (off here, so that a start is measured with its compilation)
if (Environment.GetEnvironmentVariable("GGUF_KERNEL_STORE") == "1") SpawnDev.ILGPU.CudaKernelStore.Enabled = SpawnDev.ILGPU.OpenCLKernelStore.Enabled = true;

// Offline WGSL of an ML kernel (no GPU: SpawnDev.ILGPU's ShaderCompiler against the WebGPUFull profile), to read or feed to naga.exe; diagnostics on stderr.
//   dotnet run --project SpawnDev.ILGPU.ML.DemoConsole -c Release -- WGSLDUMP SpawnDev.ILGPU.ML.Pipelines.FaceKernels DecodeImpl <out.wgsl> [grouped]
if (args.Length >= 4 && args[0] == "WGSLDUMP")
{
    // ML, the generated kernels' own assembly (TiledGemm, MmaGemm, the tiled attention), then the repros here
    var type = new[] { typeof(SpawnDev.ILGPU.ML.InferenceSession).Assembly, System.Reflection.Assembly.Load("SpawnDev.ILGPU.ML.Kernels"), typeof(WgslRepro).Assembly }.Select(a => a.GetType(args[1])).FirstOrDefault(t => t != null)
        ?? throw new TypeLoadException($"{args[1]} is in none of ML, ML.Kernels, DemoConsole");
    var method = type.GetMethod(args[2], System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.NonPublic)
        ?? throw new MissingMethodException(args[1], args[2]);
    var gen = SpawnDev.ILGPU.ShaderCompiler.Generate(method, args[3].EndsWith(".glsl") ? SpawnDev.ILGPU.CapabilityProfiles.WebGL2Baseline : SpawnDev.ILGPU.CapabilityProfiles.WebGPUFull /* out file .glsl: WebGL */, null, explicitlyGrouped: args.Length > 4 && args[4] == "grouped");
    File.WriteAllText(args[3], gen.Source ?? "");
    foreach (var d in gen.Diagnostics) Console.Error.WriteLine($"{d}");
    Console.WriteLine($"WGSLDUMP {args[1]}.{args[2]} -> {args[3]} ({(gen.Source ?? "").Length} chars, {gen.Diagnostics.Count} diagnostics)");
    return 0;
}

// Qwen4's n-gram table (PLE): what gathering the rows of a prefill costs from disk. Every trial reads rows no other trial read (random token ids), so the
// file cache does not answer for the disk; the last line repeats one trial from the cache.
//   dotnet run --project SpawnDev.ILGPU.ML.DemoConsole -c Release -- PLEROWS <model.gguf> [tokens=2048]
if (args.Length >= 2 && args[0] == "PLEROWS")
{
    int count = args.Length > 2 ? int.Parse(args[2]) : 2048;
    await using var source = SpawnDev.ILGPU.ML.GGUF.GGUFSplitStream.OpenFile(args[1]);
    var gguf = await SpawnDev.ILGPU.ML.GGUF.GGUFParser.ParseHeaderAsync(source); gguf.SourceStream = source;
    var ple = SpawnDev.ILGPU.ML.GGUF.PleEmbedSource.TryCreate(gguf) ?? throw new Exception("no PLE table in this model");
    var table = gguf.Tensors.First(t => t.Name == "per_layer_token_embd.weight");
    int vocab = gguf.GetMetadataStringArray("tokenizer.ggml.tokens")?.Length ?? 248320;
    int seed = Environment.TickCount;
    int[] Rows() { var rnd = new Random(seed++); return ple.Rows(Enumerable.Range(0, count).Select(_ => rnd.Next(vocab)).ToArray(), 0); }
    Console.WriteLine($"{table.Type} table of {table.Dimensions[1]:N0} rows; {count} tokens = {count * ple.Heads:N0} rows");
    var sw = new System.Diagnostics.Stopwatch();
    int[] last = Rows();
    foreach (int inFlight in new[] { 1, 8, 32, 128, 1, 8, 32, 128 })
    {
        last = Rows();
        if (inFlight == 1) last = last[..Math.Min(last.Length, 4096)];   // one at a time is slow: a sample
        sw.Restart(); await gguf.GetTensorRowsFloat32Async(table, last, inFlight: inFlight); sw.Stop();
        Console.WriteLine($"{inFlight,4} in flight: {last.Length,6:N0} rows {sw.Elapsed.TotalMilliseconds,8:F0} ms  {sw.Elapsed.TotalMilliseconds * 1000 / last.Length,7:F1} us/row");
    }
    sw.Restart(); await gguf.GetTensorRowsFloat32Async(table, last); sw.Stop();
    Console.WriteLine($"same rows again (file cache): {sw.Elapsed.TotalMilliseconds:F0} ms");
    for (int i = 0; i < 3; i++)   // a decode step: 16 rows
    {
        var one = Rows()[..ple.Heads];
        sw.Restart(); await gguf.GetTensorRowsFloat32Async(table, one); sw.Stop();
        Console.WriteLine($"one token ({one.Length} rows): {sw.Elapsed.TotalMilliseconds:F2} ms");
    }
    return 0;
}

// A GGUF's byte-level BPE against ids from llama.cpp (tools/qwen4exp-ref/make_tokenizer_fixture.py --merges 0 --texts corpus.json: the full vocabulary).
//   dotnet run --project SpawnDev.ILGPU.ML.DemoConsole -c Release -- BPECHECK <model.gguf> <expected.json>
if (args.Length >= 3 && args[0] == "BPECHECK")
{
    using var fs = File.OpenRead(args[1]);
    var gguf = SpawnDev.ILGPU.ML.GGUF.GGUFParser.ParseHeader(fs);
    var expected = JsonDocument.Parse(File.ReadAllText(args[2])).RootElement;
    var texts = expected.GetProperty("texts").EnumerateArray().Select(t => t.GetString()!).ToArray();
    int bad = 0;
    foreach (var pre in expected.GetProperty("ids").EnumerateObject())
    {
        gguf.Metadata["tokenizer.ggml.pre"] = pre.Name;
        var tok = SpawnDev.ILGPU.ML.Preprocessing.SentencePieceTokenizer.FromGGUF(gguf)!;
        var sw = System.Diagnostics.Stopwatch.StartNew();
        int n = 0, wrong = 0; long ids = 0;
        foreach (var w in pre.Value.EnumerateArray())
        {
            var want = w.EnumerateArray().Select(v => v.GetInt32()).ToArray(); var got = tok.Encode(texts[n]); ids += got.Length;
            if (!got.SequenceEqual(want) && wrong++ < 12)
            {
                int at = 0; while (at < got.Length && at < want.Length && got[at] == want[at]) at++;
                string P(int[] a) => JsonSerializer.Serialize(string.Join("|", a.Skip(Math.Max(0, at - 2)).Take(8).Select(i => tok.Decode(new[] { i }))));
                Console.WriteLine($"  text {n}, id {at}: got {P(got)}, llama.cpp {P(want)}");
            }
            n++;
        }
        bad += wrong;
        Console.WriteLine($"{pre.Name}: {n - wrong} of {n} texts equal, {ids:N0} ids in {sw.ElapsedMilliseconds} ms");
    }
    return bad == 0 ? 0 : 1;
}

// Greedy answers about pictures against llama.cpp's (tools/qwen4exp-ref/picture_llama.py): GGUFPICTURE <model.gguf> <pictures.json> CUDA <kv: f32|bf16> mmproj=<file> [drafts: with them, then without and with them in turns] [cache=<MB>] [dump=<folder>: the first token's logits, and the prompt's experts, int16 [tokens, blocks, top k]] [encode=<width>x<height>: only a made-up picture of that size through the tower, beside the loaded model] [rows: the pictures' rows from <name>.rows.npy, llama.cpp's own (vision_llama.py --ppm)]
if (args.Length >= 6 && args[0] == "GGUFPICTURE")
{
    using var ctx = MLContext.Create().ToContext(); using var acc = ctx.CreateCudaAccelerator(0); var clock = System.Diagnostics.Stopwatch.StartNew();
    string mmproj = args.First(a => a.StartsWith("mmproj="))[7..]; long? cache = args.FirstOrDefault(a => a.StartsWith("cache=")) is string mb ? long.Parse(mb[6..]) << 20 : null;
    using var tower = File.OpenRead(mmproj); var file = SpawnDev.ILGPU.ML.GGUF.GGUFSplitStream.OpenFile(args[1]);
    using var gen = await SpawnDev.ILGPU.ML.Pipelines.GgufGenerator.CreateAsync(acc, file, int.Parse(args.FirstOrDefault(x => x.StartsWith("ctx="))?[4..] ?? "2048"), ownsStream: true, expertCacheBytes: cache, drafts: args.Contains("drafts"), mmproj: tower);
    var tok = SpawnDev.ILGPU.ML.Preprocessing.SentencePieceTokenizer.FromGGUF(gen.Gguf)!; acc.TryGetFreeMemory(out long free);
    Console.WriteLine($"# {acc.Name}, load {clock.Elapsed.TotalSeconds:F1} s, {free >> 20} MB free on the card"); string folder = Path.GetDirectoryName(args[2])!; var seen = new Dictionary<string, SpawnDev.ILGPU.ML.Pipelines.EncodedPicture>(); int same = 0, all = 0, drafted = 0;
    if (gen.Vision is SpawnDev.ILGPU.ML.Pipelines.Gemma3VisionEncoder lines) lines.EmptyLines = false;       // llama.cpp's prompts have none
    if (args.FirstOrDefault(a => a.StartsWith("encode=")) is string largest)
    {
        int[] side = largest[7..].Split('x').Select(int.Parse).ToArray(); var rgb = new byte[3 * side[0] * side[1]]; var (fw, fh) = gen.Vision!.FitSize(side[0], side[1]);
        for (int i = 0; i < rgb.Length; i++) { int px = i / 3; rgb[i] = (byte)((px % side[0] / 7 * (i % 3 + 1) + px / side[0] / 5) & 255); }
        for (int run = 0; run < 2; run++)
        {
            clock.Restart(); using var one = await gen.Vision.EncodeAsync(rgb, side[0], side[1]); await acc.SynchronizeAsync(); double ms = clock.Elapsed.TotalMilliseconds; acc.TryGetFreeMemory(out long left);
            using var read = acc.Allocate1D<float>(one.Rows.Length); read.View.CopyFrom(one.Rows); var v = read.GetAsArray1D(); if (v.Any(f => !float.IsFinite(f))) throw new Exception("the tower's values are not finite");
            Console.WriteLine($"encode {side[0]} x {side[1]} as {fw} x {fh}, {one.Tokens} tokens: {ms:F0} ms, {left >> 20} MB free behind it, values {Math.Sqrt(v.Average(f => (double)f * f)):F4} rms");
        }
        return 0;
    }
    // f32: the first token's logits only, with a K/V store in fp32 (the generator's own is bf16)
    using var fp32 = args[4] == "f32" ? new SpawnDev.ILGPU.ML.Kernels.GGUFDecodeKVCache(acc, SpawnDev.ILGPU.ML.GGUF.GGUFGraphBuilder.GetKvCacheGeometry(gen.Gguf).Item1, SpawnDev.ILGPU.ML.GGUF.GGUFGraphBuilder.GetKvCacheGeometry(gen.Gguf).Item2, 512, SpawnDev.ILGPU.ML.Kernels.KVCachePrecision.F32) : null;
    if (fp32 != null) gen.Session.EnableGGUFDecode(fp32);
    foreach (var c in JsonDocument.Parse(File.ReadAllText(args[2])).RootElement.EnumerateArray())
    {
        var shown = new List<SpawnDev.ILGPU.ML.Pipelines.EncodedPicture>(); string sizes = "";
        foreach (string name in c.GetProperty("pictures").EnumerateArray().Select(p => p.GetString()!))
        {
            if (!seen.TryGetValue(name, out var picture))
            {
                var raw = File.ReadAllBytes(Path.Combine(folder, name + ".ppm")); int at = 0; string Word() { while (raw[at] <= 32) at++; int from = at; while (raw[at] > 32) at++; return System.Text.Encoding.ASCII.GetString(raw, from, at - from); }
                if (Word() != "P6") throw new InvalidDataException($"{name}.ppm is no P6"); int w = int.Parse(Word()), h = int.Parse(Word()); if (Word() != "255") throw new InvalidDataException($"{name}.ppm: levels"); at++;
                clock.Restart(); seen[name] = picture = await gen.Vision!.EncodeAsync(raw[at..], w, h);
                if (args.Contains("rows"))
                {
                    var npy = File.ReadAllBytes(Path.Combine(folder, name + ".rows.npy")); var theirs = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(npy.AsSpan(10 + BitConverter.ToUInt16(npy, 8))).ToArray();
                    using var read = acc.Allocate1D<float>(picture.Rows.Length); read.View.CopyFrom(picture.Rows); var ours = read.GetAsArray1D(); if (theirs.Length != ours.Length) throw new InvalidDataException($"{name}: {theirs.Length} values, ours {ours.Length}");
                    Console.WriteLine($"   {name}: llama.cpp's rows are {Math.Sqrt(ours.Zip(theirs).Average(p => Math.Pow(p.First - p.Second, 2))):E2} rms from ours, of {Math.Sqrt(ours.Average(v => (double)v * v)):F4}");
                    seen[name] = picture = new(acc.Allocate1D(theirs), picture.TokenRows, picture.TokenColumns, name);
                } sizes += $" {name} {w} x {h} -> {picture.TokenRows} x {picture.TokenColumns} tokens in {clock.Elapsed.TotalMilliseconds:F0} ms;";
            }
            shown.Add(picture);
        }
        var want = c.GetProperty("tokens").EnumerateArray().Select(t => t.GetInt32()).ToArray(); var lead = c.GetProperty("lead").EnumerateArray().Select(l => l.GetDouble()).ToArray();
        var asked = SpawnDev.ILGPU.ML.Preprocessing.ChatTemplates.BuildChatPrompt(gen.Gguf, tok, new[] { ("user", c.GetProperty("question").GetString()!) }, thinking: false, pictures: new[] { shown.Count });
        var (prompt, ends) = asked;
        // the first token's log-probabilities against llama.cpp's best hundred
        if (c.TryGetProperty("first", out var first))
        {
            var (ids, _, places) = gen.PlacePictures(prompt, shown); gen.Session.ResetGGUFDecode(); gen.Session.SetPictures(places); using var x = acc.Allocate1D(ids.Select(i => (float)i).ToArray());
            var chosen = new Dictionary<string, List<int>>();   // by block (its router's name), in the order the blocks first run; a long prompt's parts take turns, but each block sees them in order
            if (args.Any(a => a.StartsWith("dump="))) SpawnDev.ILGPU.ML.Operators.MoEOperator.Trace = (router, _, _, _, experts) => { if (!chosen.TryGetValue(router, out var own)) chosen[router] = own = new(); own.AddRange(experts); };
            var l = (await gen.Session.RunDecodeStepAsync(new() { ["input_ids"] = new Tensor(x.View, new[] { 1, ids.Length }, "input_ids") }))["logits"]; SpawnDev.ILGPU.ML.Operators.MoEOperator.Trace = null; using var read = acc.Allocate1D<float>(l.Shape[^1]); read.View.CopyFrom(l.Data.SubView(l.ElementCount - read.Length, read.Length)); var logits = read.GetAsArray1D();
            double top = logits.Max(), sum = top + Math.Log(logits.Sum(v => Math.Exp(v - top))), big = 0, square = 0; int count = 0;
            foreach (var e in first.EnumerateObject()) { double d = logits[int.Parse(e.Name)] - sum - e.Value.GetDouble(); big = Math.Max(big, Math.Abs(d)); square += d * d; count++; }
            Console.WriteLine($"   {c.GetProperty("name").GetString()}, first token: log-probabilities of llama.cpp's best {count} are {Math.Sqrt(square / count):F4} rms from ours, {big:F4} at most");
            if (args.FirstOrDefault(a => a.StartsWith("dump=")) is string to)
            {
                string at = $"{to[5..]}/{c.GetProperty("name").GetString()}"; File.WriteAllBytes(at + ".logits", System.Runtime.InteropServices.MemoryMarshal.AsBytes(logits.AsSpan()).ToArray());
                File.WriteAllText(at + ".json", JsonSerializer.Serialize(new { ids, pictures = places.Select(p => new[] { p.Start, p.Rows, p.Columns }) }));
                var own = chosen.Values.ToArray(); int k = own.Length == 0 ? 0 : own[0].Count / ids.Length;
                if (own.Any(o => o.Count != ids.Length * k)) throw new Exception($"{c.GetProperty("name").GetString()}: experts by block {string.Join(", ", own.Select(o => o.Count))} for {ids.Length} tokens");
                if (k > 0) File.WriteAllBytes(at + ".experts", System.Runtime.InteropServices.MemoryMarshal.AsBytes(Enumerable.Range(0, ids.Length).SelectMany(t => own.SelectMany(o => o.GetRange(t * k, k))).Select(e => (short)e).ToArray().AsSpan()).ToArray());
            }
        }
        if (fp32 != null) continue;
        var r = await gen.GenerateAsync(prompt, new() { MaxNewTokens = want.Length }, stopTokenIds: ends, pictures: shown); var got = r.GeneratedTokenIds; int n = 0;
        while (n < got.Length && n < want.Length && got[n] == want[n]) n++;
        int stop = want.Length > got.Length && n == got.Length ? want.Length - n : 0;       // llama.cpp's list ends with the token that ends the turn
        bool equal = n == want.Length || stop == 1; if (equal) same++; all++;
        Console.WriteLine($"{c.GetProperty("name").GetString()}:{sizes} prompt {(shown.Count > 0 ? gen.PlacePictures(prompt, shown).Ids.Length : prompt.Length)} tokens (llama.cpp {c.GetProperty("prompt_tokens").GetInt32()}), first token {r.Stats?.TimeToFirstTokenMs:F0} ms, then {(r.Stats is { GeneratedTokens: > 1 } st ? st.DecodeMs / (st.GeneratedTokens - 1) : 0):F1} ms a token{(gen.LastDrafts is { } made ? $" ({made.Steps} steps, {made.Right} of {made.Drafted} drafts right)" : "")}; "
            + (equal ? $"all {want.Length} tokens equal" : $"equal up to token {n} of {want.Length}, where llama.cpp's lead was {(n < lead.Length ? lead[n] : 0):F3}") + $"\n   ours: {JsonSerializer.Serialize(r.Text)}");
        if (!equal) Console.WriteLine($"   llama.cpp: {JsonSerializer.Serialize(c.GetProperty("text").GetString())}");
        if (args.Contains("drafts"))      // the same answer without drafts and with them, in turns: every token has to be the same
        {
            var ms = new Dictionary<bool, List<double>> { [false] = new(), [true] = new() }; (int Steps, int Drafted, int Right) counts = default;
            foreach (bool on in new[] { false, true, false, true })
            {
                gen.UseDrafts = on; var again = await gen.GenerateAsync(prompt, new() { MaxNewTokens = want.Length }, stopTokenIds: tok.Encode("<|im_end|>") is { Length: 1 } e ? e : null, pictures: shown);
                if (!again.GeneratedTokenIds.SequenceEqual(got)) { drafted++; Console.WriteLine($"   DIFFERENT with drafts {on}: {JsonSerializer.Serialize(again.Text)}"); }
                if (again.Stats is { GeneratedTokens: > 1 } t) ms[on].Add(t.DecodeMs / (t.GeneratedTokens - 1)); if (on && gen.LastDrafts is { } l) counts = l;
            }
            gen.UseDrafts = true; Console.WriteLine($"   drafts off / on: {string.Join(", ", ms[false].Select(m => $"{m:F1}"))} / {string.Join(", ", ms[true].Select(m => $"{m:F1}"))} ms a token; {got.Length} tokens in {counts.Steps} steps, {counts.Right} of {counts.Drafted} drafts right");
        }
    }
    foreach (var p in seen.Values) p.Dispose();
    if (drafted > 0) { Console.WriteLine($"DRAFTS CHANGED {drafted} ANSWERS"); return 1; }
    if (fp32 != null) { gen.Session.DisableGGUFDecode(); return 0; }
    Console.WriteLine($"TOTAL: {same} of {all} answers the same"); return 0;
}

// Qwen3-VL's / Qwen4's vision tower against its numpy reference: GGUFVISION <mmproj.gguf> <qwen4_vision_ref.py --dump .npz> [CUDA|CPU|OPENCL] [times]
if (args.Length >= 3 && args[0] == "GGUFVISION")
{
    using var zip = System.IO.Compression.ZipFile.OpenRead(args[2]);
    byte[] Entry(string name) { using var from = (zip.GetEntry(name + ".npy") ?? throw new InvalidDataException($"no '{name}' in {args[2]}")).Open(); using var ms = new MemoryStream(); from.CopyTo(ms); return ms.ToArray(); }
    (byte[] Data, int[] Shape) Npy(string name)
    {
        var raw = Entry(name); int head = BitConverter.ToUInt16(raw, 8); string text = System.Text.Encoding.ASCII.GetString(raw, 10, head);
        if (raw[6] != 1 || text.Contains("'fortran_order': True")) throw new InvalidDataException($"'{name}' is no plain .npy");
        return (raw[(10 + head)..], System.Text.RegularExpressions.Regex.Match(text, @"'shape': \(([^)]*)\)").Groups[1].Value.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).Select(int.Parse).ToArray());
    }
    var (rgb, size) = Npy("picture"); var (raw, outShape) = Npy("out"); var want = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(raw).ToArray();
    string on = args.Length > 3 ? args[3].ToUpperInvariant() : "CUDA";
    using var ctx = MLContext.Create().ToContext();
    using var acc = on == "CPU" ? ctx.GetPreferredDevice(preferCPU: true).CreateAccelerator(ctx) : ctx.Devices.First(d => d.AcceleratorType.ToString().Equals(on, StringComparison.OrdinalIgnoreCase)).CreateAccelerator(ctx);
    var clock = System.Diagnostics.Stopwatch.StartNew(); using var file = File.OpenRead(args[1]);
    using var tower = await SpawnDev.ILGPU.ML.Pipelines.Qwen3VisionEncoder.CreateAsync(acc, file);
    Console.WriteLine($"# {acc.Name} ({acc.AcceleratorType}), load {clock.Elapsed.TotalSeconds:F1} s; picture {size[1]} x {size[0]} -> {string.Join(" x ", outShape)}");
    for (int run = 0; run < (args.Length > 4 ? int.Parse(args[4]) : 2); run++)
    {
        clock.Restart(); using var encoded = await tower.EncodeExactAsync(rgb, size[1], size[0]); double ms = clock.Elapsed.TotalMilliseconds; int tr = encoded.TokenRows, tc = encoded.TokenColumns;
        using var read = acc.Allocate1D<float>(encoded.Rows.Length); read.View.CopyFrom(encoded.Rows); var got = read.GetAsArray1D(); int wide = outShape[1]; double sum = 0, big = 0, all = 0, cosine = 2;
        for (int r = 0; r < outShape[0]; r++)
        {
            double dot = 0, a = 0, b = 0;
            for (int i = r * wide; i < (r + 1) * wide; i++) { double d = got[i] - want[i]; sum += d * d; big = Math.Max(big, Math.Abs(d)); all += (double)want[i] * want[i]; dot += (double)got[i] * want[i]; a += (double)got[i] * got[i]; b += (double)want[i] * want[i]; }
            cosine = Math.Min(cosine, dot / Math.Sqrt(a * b));
        }
        Console.WriteLine($"run {run}: {tr} x {tc} tokens in {ms:F0} ms; difference rms {Math.Sqrt(sum / want.Length):E2} of {Math.Sqrt(all / want.Length):F4}, largest {big:E2}, smallest cosine of a token {cosine:F7}");
    }
    return 0;
}

// A model's own answers to a list of questions, each in files of its own: <name>.txt to read, and <name>.ids for GGUFFORCED trace= texts=, the tokens as the model saw them, chat format included (first line: how many of them are the prompt). warm-up.ids is
// what GgufTextGenerationPipeline.WarmUpAsync does. GGUFANSWERS <model.gguf> <questions.txt: name|question in every line> <folder> [CUDA|OPENCL] [tokens=<n>] [cache=<MB>] [plain: without thinking] [infile: the experts stay in the file]
if (args.Length >= 4 && args[0] == "GGUFANSWERS")
{
    // infile: a mixture of experts leaves its experts in the file, as in a browser, and takes no host memory for them (a PC with 16 GB)
    if (args.Contains("infile")) SpawnDev.ILGPU.ML.Kernels.ExpertStore.StayInFile = true;
    using var ctx = MLContext.Create().ToContext(); using var acc = args.Contains("OPENCL") ? ctx.Devices.First(d => d.AcceleratorType == AcceleratorType.OpenCL).CreateAccelerator(ctx) : ctx.CreateCudaAccelerator(0);
    int tokens = int.Parse(args.FirstOrDefault(a => a.StartsWith("tokens="))?[7..] ?? "600"); long? cache = args.FirstOrDefault(a => a.StartsWith("cache=")) is string mb ? long.Parse(mb[6..]) << 20 : null; Directory.CreateDirectory(args[3]);
    var clock = System.Diagnostics.Stopwatch.StartNew(); using var chat = await SpawnDev.ILGPU.ML.Pipelines.GgufTextGenerationPipeline.CreateFromFileAsync(acc, args[1], tokens + 512, expertCacheBytes: cache, passes: args.FirstOrDefault(a => a.StartsWith("passes=")) is string loops ? int.Parse(loops[7..]) : null); Console.WriteLine($"# {acc.Name}, load {clock.Elapsed.TotalSeconds:F1} s");
    var gen = chat.Generator; var questions = File.ReadAllLines(args[2]).Where(l => l.Contains('|')).Select(l => (Name: l[..l.IndexOf('|')].Trim(), Text: l[(l.IndexOf('|') + 1)..].Trim(), Thinks: !args.Contains("plain"), Tokens: tokens)).Append(("warm-up", "Tell me in three sentences what you can do.", false, 16));
    foreach (var (name, question, thinks, most) in questions)
    {
        var (prompt, stops) = SpawnDev.ILGPU.ML.Preprocessing.ChatTemplates.BuildChatPrompt(gen.Gguf, gen.Tokenizer, new[] { ("user", question) }, thinks); clock.Restart();
        var r = await gen.GenerateAsync(prompt, new SpawnDev.ILGPU.ML.Preprocessing.GenerationConfig { MaxNewTokens = most, Strategy = "greedy" }, stopTokenIds: stops);
        File.WriteAllText(Path.Combine(args[3], name + ".txt"), question + "\n\n" + r.Text); File.WriteAllText(Path.Combine(args[3], name + ".ids"), prompt.Length + "\n" + string.Join(",", prompt.Concat(r.GeneratedTokenIds)));
        Console.WriteLine($"{name}: {prompt.Length} + {r.GeneratedTokenIds.Length} tokens in {clock.Elapsed.TotalSeconds:F1} s, {r.Text.Length} characters: {r.Text[..Math.Min(90, r.Text.Length)].ReplaceLineEndings(" ")}");
    }
    using (var me = System.Diagnostics.Process.GetCurrentProcess()) Console.WriteLine($"# memory of this process: working set at most {me.PeakWorkingSet64 >> 20} MB, private at most {me.PeakPagedMemorySize64 >> 20} MB");
    return 0;
}

// What a context length costs a chat, and whether the start of a long text is still known: GGUFCONTEXT <model.gguf> <context tokens> [prompt=<tokens>: about so long a text] [short: a short chat instead, a warm-up and two measured answers] [nodrafts: without the model's MTP block] [cache=<MB>] [header: only what the file's header says]
// The text is a log of numbered days with a random number in each; the questions ask for day 3 and for a day in the middle. Everything on the device: K/V store by its geometry, the generator's and the accelerator's own counts, the experts' pool, nvidia-smi's peak.
if (args.Length >= 3 && args[0] == "GGUFCONTEXT")
{
    int context = int.Parse(args[2]), wanted = int.Parse(args.FirstOrDefault(a => a.StartsWith("prompt="))?[7..] ?? "0"); long? cache = args.FirstOrDefault(a => a.StartsWith("cache=")) is string mb ? long.Parse(mb[6..]) << 20 : null;
    using (var head = SpawnDev.ILGPU.ML.GGUF.GGUFSplitStream.OpenFile(args[1]))
    {
        var m = await SpawnDev.ILGPU.ML.GGUF.GGUFParser.ParseHeaderAsync(head); var (h, d) = SpawnDev.ILGPU.ML.GGUF.GGUFGraphBuilder.GetKvCacheGeometry(m); long values = h.Zip(d, (x, y) => 2L * x * y).Sum();
        Console.WriteLine($"# {m.Name} ({m.Architecture}): {h.Count(x => x > 0)} of {h.Length} blocks have a K/V store, {values:N0} values a token = {values * 2:N0} bytes in 16 bits; {context:N0} tokens {values * 2 * context / 1048576.0:N0} MB; the file says at most {m.GetMetadataInt($"{m.Architecture}.context_length", 0):N0} tokens");
    }
    if (args.Contains("trace")) SpawnDev.ILGPU.ML.InferenceSession.TraceWeightLoad = true;
    if (args.Contains("header")) return 0;
    using var ctx = MLContext.Create().ToContext(); using var acc = ctx.CreateCudaAccelerator(0); long Free() => acc.TryGetFreeMemory(out long f) ? f >> 20 : -1; int peak = 0;
    using var smi = System.Diagnostics.Process.Start(new System.Diagnostics.ProcessStartInfo("nvidia-smi", "--query-gpu=memory.used --format=csv,noheader,nounits -lms 200") { RedirectStandardOutput = true, UseShellExecute = false })!; smi.OutputDataReceived += (_, e) => { if (int.TryParse(e.Data?.Trim(), out var used)) peak = Math.Max(peak, used); }; smi.BeginOutputReadLine();
    try
    {
        var clock = System.Diagnostics.Stopwatch.StartNew(); Console.WriteLine($"# {acc.Name}, {Free():N0} MB free before the load"); using var gen = await SpawnDev.ILGPU.ML.Pipelines.GgufGenerator.CreateAsync(acc, SpawnDev.ILGPU.ML.GGUF.GGUFSplitStream.OpenFile(args[1]), context, ownsStream: true, expertCacheBytes: cache, drafts: args.Contains("nodrafts") ? false : null); acc.Synchronize();
        long misses = 0, ahead = 0, sent = 0; string Moved() { if (gen.Session?.Experts is not { } e) return ""; var t = $"experts uploaded: {e.Misses - misses:N0} when needed, {e.SentAhead - ahead:N0} ahead, {(e.UploadedBytes - sent) / 1e9:F1} GB"; (misses, ahead, sent) = (e.Misses, e.SentAhead, e.UploadedBytes); return t; }
        string Drafts() => gen.LastDrafts is { } d ? $"drafts: {d.Right} of {d.Drafted} right in {d.Steps} steps" : "no drafts";
        Console.WriteLine($"# loaded ({(gen.Session?.HasMtp == true ? "with" : "without")} the MTP block) for {context:N0} tokens in {clock.Elapsed.TotalSeconds:F1} s: the generator holds {gen.DeviceBytes >> 20:N0} MB, allocated {acc.AllocatedDeviceBytes >> 20:N0} MB, experts' pool {(gen.Session?.Experts?.DeviceBytes ?? 0) >> 20:N0} MB, {Free():N0} MB free, nvidia-smi's peak {peak:N0} MB"); peak = 0;
        if (args.Contains("short"))
            foreach (var (name, question) in new[] { ("warm-up", "Say hello in one sentence."), ("text", "Write a text about the sea, in about 250 words."), ("code", "Write a C# method that returns whether a string is a palindrome, ignoring case and everything that isn't a letter or digit. Then explain it in three sentences.") })
            {
                var (prompt, stops) = SpawnDev.ILGPU.ML.Preprocessing.ChatTemplates.BuildChatPrompt(gen.Gguf, gen.Tokenizer, new[] { ("user", question) }, false); double first = 0; int count = 0; Moved(); clock.Restart();
                var a = await gen.GenerateAsync(prompt, new SpawnDev.ILGPU.ML.Preprocessing.GenerationConfig { MaxNewTokens = 400, Strategy = "greedy" }, stopTokenIds: stops, onDelta: _ => { if (count++ == 0) first = clock.Elapsed.TotalSeconds; return Task.CompletedTask; }); double all = clock.Elapsed.TotalSeconds;
                Console.WriteLine($"{name}: {prompt.Length} tokens, first word after {first:F1} s, then {(all - first) * 1000 / Math.Max(1, a.GeneratedTokenIds.Length - 1):F1} ms a token over {a.GeneratedTokenIds.Length} = {(a.GeneratedTokenIds.Length - 1) / (all - first):F1} a second; {Drafts()}; {Moved()} | pool {(gen.Session?.Experts?.DeviceBytes ?? 0) >> 20:N0} MB, {Free():N0} MB free, nvidia-smi's peak {peak:N0} MB"); peak = 0;
            }
        if (wanted > 0)
        {
            var r = new Random(7); var lines = new List<string>(); string[] words = ["harbour", "lantern", "orchard", "ledger", "quarry", "meadow", "copper", "window", "bridge", "kettle", "garden", "market"]; var boats = new List<int>(); int have = 0;
            while (have < wanted) { int day = lines.Count + 1; boats.Add(r.Next(100, 1000)); lines.Add($"Day {day}: the keeper wrote about the {words[r.Next(12)]} and the {words[r.Next(12)]}, and counted {boats[^1]} boats."); if (lines.Count % 50 == 0 || lines.Count == 1) have = gen.Tokenizer.Encode(string.Join("\n", lines)).Length; }
            foreach (int day in args.Contains("once") ? new[] { 3 } : new[] { 3, boats.Count / 2 })
            {
                var (prompt, stops) = SpawnDev.ILGPU.ML.Preprocessing.ChatTemplates.BuildChatPrompt(gen.Gguf, gen.Tokenizer, new[] { ("user", "Here is a log book.\n\n" + string.Join("\n", lines) + $"\n\nHow many boats did the keeper count on day {day}? Answer in one sentence, then describe in about 80 words what such a keeper does all day.") }, false);
                double first = 0; int count = 0; string reading = ""; Moved(); clock.Restart(); var a = await gen.GenerateAsync(prompt, new SpawnDev.ILGPU.ML.Preprocessing.GenerationConfig { MaxNewTokens = 200, Strategy = "greedy" }, stopTokenIds: stops, onDelta: _ => { if (count++ == 0) { first = clock.Elapsed.TotalSeconds; reading = Moved(); } return Task.CompletedTask; }); double all = clock.Elapsed.TotalSeconds;
                Console.WriteLine($"day {day} of {boats.Count}: {prompt.Length:N0} tokens read in {first:F1} s ({prompt.Length / first:F0} a second), then {(all - first) * 1000 / Math.Max(1, a.GeneratedTokenIds.Length - 1):F0} ms a token over {a.GeneratedTokenIds.Length}; {(a.Text.Contains(boats[day - 1].ToString()) ? "RIGHT" : "WRONG")}, it is {boats[day - 1]}: {a.Text[..Math.Min(110, a.Text.Length)].ReplaceLineEndings(" ")} | {Drafts()}; reading: {reading}; writing: {Moved()} | pool {(gen.Session?.Experts?.DeviceBytes ?? 0) >> 20:N0} MB, {Free():N0} MB free, nvidia-smi's peak {peak:N0} MB"); peak = 0;
            }
        }
        return 0;
    }
    finally { try { smi.Kill(); } catch { } }
}

// Device memory of the vision tower for a picture of a given size: GGUFVISIONMEM <mmproj.gguf> <width> <height> [CUDA|OPENCL] [times] [model=<model.gguf>: beside this language model and its experts]
// peak: the most the accelerator had allocated during the run, over what was there before it; kept: what is still there after the picture was disposed
if (args.Length >= 4 && args[0] == "GGUFVISIONMEM")
{
    int width = int.Parse(args[2]), height = int.Parse(args[3]), times = args.Skip(4).Select(a => int.TryParse(a, out int n) ? n : 0).FirstOrDefault(n => n > 0, 3); string on = args.Skip(4).Any(a => a.Equals("OPENCL", StringComparison.OrdinalIgnoreCase)) ? "OpenCL" : "Cuda";
    using var ctx = MLContext.Create().ToContext(); using var acc = ctx.Devices.First(d => d.AcceleratorType.ToString() == on).CreateAccelerator(ctx); using var file = File.OpenRead(args[1]); long Free() => acc.TryGetFreeMemory(out long f) ? f >> 20 : -1;
    string? modelPath = args.FirstOrDefault(a => a.StartsWith("model="))?[6..]; Console.WriteLine($"# {acc.Name} ({on}), {acc.MemorySize >> 20} MB, {Free()} MB free before the load");
    using var gen = modelPath == null ? null : await SpawnDev.ILGPU.ML.Pipelines.GgufGenerator.CreateAsync(acc, SpawnDev.ILGPU.ML.GGUF.GGUFSplitStream.OpenFile(modelPath), 4096, ownsStream: true, mmproj: file);
    using var own = gen == null ? await SpawnDev.ILGPU.ML.Pipelines.Qwen3VisionEncoder.CreateAsync(acc, file) : null; var tower = gen?.Vision ?? own!; acc.Synchronize();
    Console.WriteLine($"# loaded: {acc.AllocatedDeviceBytes >> 20} MB allocated, the tower {tower.DeviceBytes >> 20} MB, {Free()} MB free");
    var rgb = new byte[3 * width * height]; new Random(1).NextBytes(rgb); var clock = new System.Diagnostics.Stopwatch();
    for (int run = 0; run < times; run++)
    {
        long before = acc.AllocatedDeviceBytes, peak = before, least = Free(); bool done = false;
        var watch = new Thread(() => { while (!Volatile.Read(ref done)) { peak = Math.Max(peak, acc.AllocatedDeviceBytes); Thread.Sleep(1); } }); watch.Start();
        int tokens; double ms;
        try { clock.Restart(); using var picture = await tower.EncodeAsync(rgb, width, height); ms = clock.Elapsed.TotalMilliseconds; tokens = picture.Tokens; } finally { Volatile.Write(ref done, true); watch.Join(); }
        acc.Synchronize(); Console.WriteLine($"run {run}: {width} x {height} -> {tokens} tokens in {ms:F0} ms; peak +{(peak - before) >> 20} MB, kept {(acc.AllocatedDeviceBytes - before) >> 10} KB; {least} MB free before, {Free()} after");
    }
    return 0;
}

// The experts' pool while a vision tower comes, reads a picture and goes again, three times: GGUFTOWERROUND <model.gguf> <mmproj.gguf>. The pool behind the first time and behind the third should be the one before it.
if (args.Length >= 3 && args[0] == "GGUFTOWERROUND")      // [context: a longer one leaves less for the experts] [long=<tokens>: before the first tower the rows of such a chat are taken, which then have to go]
{
    int context = args.Length > 3 ? int.Parse(args[3]) : 4096; SpawnDev.ILGPU.ML.InferenceSession.TraceWeightLoad = args.Contains("trace");
    using var ctx = MLContext.Create().ToContext(); using var acc = ctx.CreateCudaAccelerator(0); long Free() => acc.TryGetFreeMemory(out long f) ? f >> 20 : -1; var rng = new Random(5);
    using var gen = await SpawnDev.ILGPU.ML.Pipelines.GgufGenerator.CreateAsync(acc, SpawnDev.ILGPU.ML.GGUF.GGUFSplitStream.OpenFile(args[1]), context, ownsStream: true, drafts: false, pictures: true); using var tower = File.OpenRead(args[2]);
    var tok = SpawnDev.ILGPU.ML.Preprocessing.SentencePieceTokenizer.FromGGUF(gen.Gguf)!; if (!tok.TryGetId(SpawnDev.ILGPU.ML.GGUF.GGUFGraphBuilder.PictureToken(gen.Gguf), out int pad)) throw new Exception("the model has no picture token");
    var rgb = new byte[3 * 640 * 480]; rng.NextBytes(rgb); int[] Words(int n) => Enumerable.Range(0, n).Select(_ => rng.Next(1000, 20000)).ToArray(); var config = new SpawnDev.ILGPU.ML.Preprocessing.GenerationConfig { MaxNewTokens = 8, IgnoreEos = true };
    void Say(string what) => Console.WriteLine($"  {what,-34} {gen.Session.MappedTokens,7:N0} tokens, experts {gen.ExpertMemoryBytes >> 20,6:N0} MB, {Free(),6:N0} MB free, {acc.AllocatedDeviceBytes >> 20,6:N0} MB allocated");
    Say("loaded"); await gen.GenerateAsync(Words(1500), config); Say("a prompt of 1,500 tokens");
    int longChat = args.FirstOrDefault(a => a.StartsWith("long=")) is { } l ? int.Parse(l[5..]) : 0; var answer = (await gen.GenerateAsync(Words(1500), config)).GeneratedTokenIds; Say("another prompt");
    for (int round = 1; round <= 3; round++)
    {
        if (longChat > 0) { await gen.Session.RoomForAsync(longChat); Say($"{round}: room for {longChat:N0} tokens"); }
        await gen.AddVisionAsync(tower, contextGoes: _ => { Console.WriteLine($"  {round}: the context of {gen.ContextTokenIds.Length:N0} tokens goes"); return Task.CompletedTask; }); Say($"{round}: the tower has come");
        if (longChat > 0) Console.WriteLine($"  {round}: beside the tower fit 2,000 tokens {gen.VisionFitsBeside(2000)}, {longChat:N0} tokens {gen.VisionFitsBeside(longChat)}");
        using var picture = await gen.Vision!.EncodeAsync(rgb, 640, 480); await gen.GenerateAsync(Words(20).Append(pad).Concat(Words(20)).ToArray(), config, pictures: new[] { picture }); Say($"{round}: a picture of {picture.Tokens} tokens");
        await gen.RemoveVisionAsync(); Say($"{round}: the tower has gone"); await gen.GenerateAsync(Words(1500), config); Say($"{round}: a prompt of 1,500 tokens");
    }
    return 0;
}

// What a launch costs on the Velocity backend, by the number of threads: VELLAUNCH. Medians, alone and with pauses of 50 and 400 us between them (a chat model computes on the host in between). "steps": a thread that works for a while;
// a launch is cut into blocks of eight threads a worker, so 16 threads keep two workers busy and 96 twelve. VELLAUNCH exp: small launches of a kernel with exp and tanh, which never run as .NET code.
if (args.Length >= 1 && args[0] == "VELLAUNCH")
{
    using var ctx = MLContext.Create().ToContext(); using var acc = (ILGPU.Runtime.Velocity.VelocityAccelerator)ctx.Devices.First(d => d.AcceleratorType == AcceleratorType.Velocity).CreateAccelerator(ctx); acc.AdaptiveHostLaunches = false;
    using var x = acc.Allocate1D<float>(1 << 20); var add = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>>((i, v) => v[i] = v[i] * 0.5f + 1f);
    var work = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, int>((i, v, steps) => { float a = v[i]; for (int s = 0; s < steps; s++) a = a * 0.5f + 1f; v[i] = a; });
    if (args.Length > 1 && args[1] == "exp") add = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>>((i, v) => v[i] = MathF.Exp(-v[i]) + MathF.Tanh(v[i]));
    foreach (var (n, steps) in args.Length > 1 && args[1] == "exp" ? new[] { (1, 0), (8, 0), (32, 0), (64, 0), (72, 0), (1536, 0) } : new[] { (8, 0), (72, 0), (256, 0), (1536, 0), (6144, 0), (65536, 0), (1 << 20, 0), (8, 4000), (16, 4000), (24, 4000), (96, 4000) })
        foreach (int pause in new[] { 0, 50, 400 })
        {
            if (steps > 0) acc.HostLaunchMaxThreads = 0;      // by default launches of up to 64 threads run as .NET code, without the workers
            int runs = pause == 400 || n == 1 << 20 ? 1000 : 2000, warm = runs / 10; var times = new List<double>();
            for (int run = 0; run < runs + warm; run++)
            {
                long until = System.Diagnostics.Stopwatch.GetTimestamp() + pause * System.Diagnostics.Stopwatch.Frequency / 1000000; while (System.Diagnostics.Stopwatch.GetTimestamp() < until) ;
                var clock = System.Diagnostics.Stopwatch.StartNew(); if (steps == 0) add(n, x.View); else work(n, x.View, steps); acc.Synchronize(); if (run >= warm) times.Add(clock.Elapsed.TotalMicroseconds);
            }
            times.Sort(); Console.WriteLine($"{n,8} threads{(steps > 0 ? $" of {steps} steps" : ""),-15}, pause {pause,3} us: {times[runs / 2],7:F1} us (a tenth below {times[runs / 10],6:F1}, a tenth above {times[runs * 9 / 10],6:F1})");
        }
    return 0;
}

// The parts of a Gated DeltaNet at Dory 2.0's sizes on the Velocity backend: VELGDN [tokens] [runs]. Median of the runs after a warm-up.
if (args.Length >= 1 && args[0] == "VELGDN")
{
    int T = args.Length > 1 ? int.Parse(args[1]) : 64, runs = args.Length > 2 ? int.Parse(args[2]) : 15; const int KH = 8, KD = 64, VH = 96, VD = 32, Steps = 3, L = 4; int C = (1 + Steps) * KH * KD + Steps * VH * VD, vDim = VH * VD;
    using var ctx = MLContext.Create().ToContext(); using var acc = ctx.Devices.First(d => d.AcceleratorType == AcceleratorType.Velocity).CreateAccelerator(ctx); var rng = new Random(3);
    MemoryBuffer1D<float, Stride1D.Dense> R(int n, double by = 1) => acc.Allocate1D(Enumerable.Range(0, n).Select(_ => (float)((rng.NextDouble() - 0.5) * by)).ToArray());
    using var x = R(T * C); using var w = R(C * L); using var hist = R((L - 1) * C); using var mixed = R(T * C); using var qa = R(T * VH); using var qb = R(T * Steps * VH); using var sa = R(VH); using var sd = R(VH); using var z = R(T * vDim); using var o = R(T * vDim); using var o2 = R(T * vDim); using var st = R(VH * VD * KD, 0.1); using var nw = R(vDim);
    using var ops = new SpawnDev.ILGPU.ML.Kernels.GatedDeltaNetOps(acc); using var scan = new SpawnDev.ILGPU.ML.Kernels.GatedDeltaNetKernel(acc);
    void Time(string name, Action act) { var times = new List<double>(); for (int run = 0; run < runs + 12; run++) { var clock = System.Diagnostics.Stopwatch.StartNew(); act(); acc.Synchronize(); if (run >= 12) times.Add(clock.Elapsed.TotalMilliseconds); } times.Sort(); Console.WriteLine($"{T,4} tokens {name,-28} {times[times.Count / 2],9:F3} ms"); }
    Time("convolution", () => ops.CausalConvSiluWithHistory(x.View, w.View, hist.View, mixed.View, T, C, L));
    Time("norm of q and k", () => ops.L2NormHeads(mixed.View, T * (1 + Steps) * KH, KD, (1 + Steps) * KH, C));
    foreach (bool own in new[] { false, true }) { SpawnDev.ILGPU.ML.Kernels.GatedDeltaNetKernel.EnableProcessorScan = own; Time(own ? "scan, the processor's" : "scan, general", () => { ops.Zero(st.View, VH * VD * KD); scan.Forward(mixed.View, qa.View, qb.View, sa.View, sd.View, o.View, st.View, T, KH, KD, VH, VD, 12, 0f, Steps); }); }
    Time("gate, then norm", () => ops.GateThenRmsNorm(o.View, nw.View, z.View, o2.View, T * KH, vDim / KH, KH, 1e-6f));
    return 0;
}

// The attention alone on the Velocity backend, by the type of the store and the numbers of queries and keys: VELATT [heads] [width] [runs]. Median of the runs after a warm-up.
if (args.Length >= 1 && args[0] == "VELATT")
{
    int heads = args.Length > 1 ? int.Parse(args[1]) : 14, width = args.Length > 2 ? int.Parse(args[2]) : 64, runs = args.Length > 3 ? int.Parse(args[3]) : 40; const int Most = 1024;
    using var ctx = MLContext.Create().ToContext(); using var acc = ctx.Devices.First(d => d.AcceleratorType == AcceleratorType.Velocity).CreateAccelerator(ctx); var rng = new Random(3);
    var f = Enumerable.Range(0, heads * Most * width).Select(_ => (float)(rng.NextDouble() - 0.5)).ToArray(); using var q = acc.Allocate1D(f); using var k32 = acc.Allocate1D(f); using var k16 = acc.Allocate1D(Array.ConvertAll(f, v => (BFloat16)v)); using var o = acc.Allocate1D<float>(f.Length);
    if (acc is ILGPU.Runtime.Velocity.VelocityAccelerator velocity) velocity.AdaptiveHostLaunches = false;
    foreach (var (own, one) in new[] { (true, true), (true, false), (false, false) })
        foreach (var (queries, keys) in new[] { (1, 8), (1, 128), (1, 1024), (128, 128) })
            foreach (bool half in new[] { false, true })
            {
                SpawnDev.ILGPU.ML.Kernels.FusedAttentionKernel.EnableProcessorAttention = own; SpawnDev.ILGPU.ML.Kernels.FusedAttentionKernel.EnableProcessorOneQuery = own && one; using var kernel = new SpawnDev.ILGPU.ML.Kernels.FusedAttentionKernel(acc); var times = new List<double>();
                for (int run = 0; run < runs + 30; run++)
                {
                    var clock = System.Diagnostics.Stopwatch.StartNew();
                    if (half) kernel.ForwardStrided<BFloat16>(q.View, k16.View, k16.View, o.View, heads, heads, queries, keys, width, true, 1 << 30, keys - queries, 0f, Most * width);
                    else kernel.ForwardStrided<float>(q.View, k32.View, k32.View, o.View, heads, heads, queries, keys, width, true, 1 << 30, keys - queries, 0f, Most * width);
                    acc.Synchronize(); if (run >= 30) times.Add(clock.Elapsed.TotalMilliseconds);
                }
                times.Sort(); double ms = times[times.Count / 2], macs = 2.0 * heads * width * (queries == 1 ? keys : queries * (keys + 1) / 2.0);
                Console.WriteLine($"{(one ? "one query" : own ? "own      " : "general  ")} {(half ? "bf16" : "fp32")} {queries,4} queries {keys,5} keys: {ms * 1000,8:F0} us, {macs / ms / 1e6,6:F1} billion a second");
            }
    return 0;
}

// Rows of a model's per-layer table out of its file, without a card: PLETAKE <model.gguf> [tokens,tokens,... | near]: rows nobody has asked for yet, the same again (from the system's file cache).
if (args.Length >= 2 && args[0] == "PLETAKE")
{
    using var file = SpawnDev.ILGPU.ML.GGUF.GGUFSplitStream.OpenFile(args[1]); var model = await SpawnDev.ILGPU.ML.GGUF.GGUFParser.ParseHeaderAsync(file); model.SourceStream = file; var table = SpawnDev.ILGPU.ML.GGUF.PleEmbedSource.TryCreate(model) ?? throw new Exception("no per-layer table");
    var rng = new Random(Environment.TickCount); Console.WriteLine($"# {Path.GetFileName(args[1])}: {table.Dim} values a token, {table.Type}, as in the file: {table.Packed}, read ahead possible: {table.CanReadAhead}");
    double Ms(Action what) { long t = System.Diagnostics.Stopwatch.GetTimestamp(); what(); return System.Diagnostics.Stopwatch.GetElapsedTime(t).TotalMilliseconds; }
    // "near": first the file's pages leave the system's cache (Windows drops them when a file is opened without buffering), then the table is read as behind a load
    if (args.Contains("near"))
    {
        file.Dispose(); using (new FileStream(args[1], FileMode.Open, FileAccess.Read, FileShare.Read, 0, (FileOptions)0x20000000)) { }
        using var again = File.Open(args[1], FileMode.Open, FileAccess.Read, FileShare.Read); model.SourceStream = again; var ids = Enumerable.Range(0, 1024).Select(_ => rng.Next(1000, 200000)).ToArray();
        double cold = Ms(() => table.PackedOf(ids, 0)); var clock = System.Diagnostics.Stopwatch.StartNew(); using var read = table.BringNear(); Console.WriteLine($"  1,024 new rows without the file cache: {cold:F1} ms");
        if (read == null) { Console.WriteLine("  the table is not brought near: not enough free memory, or switched off"); return 0; }
        ids = Enumerable.Range(0, 1024).Select(_ => rng.Next(1000, 200000)).ToArray(); double beside = Ms(() => table.PackedOf(ids, 0)); long got = await read.Done; Console.WriteLine($"  beside the read of the table: {beside:F1} ms; the table: {got >> 20:N0} MB in {clock.Elapsed.TotalSeconds:F2} s");
        ids = Enumerable.Range(0, 1024).Select(_ => rng.Next(1000, 200000)).ToArray(); Console.WriteLine($"  1,024 new rows after it: {Ms(() => table.PackedOf(ids, 0)):F1} ms"); return 0;
    }
    foreach (int n in (args.ElementAtOrDefault(2) ?? "1,64,250,300,1024").Split(',').Select(int.Parse))
    {
        var fresh = new List<double>(); var again = new List<double>(); long bytes = 0;
        for (int r = 0; r < 7; r++) { var ids = Enumerable.Range(0, n).Select(_ => rng.Next(1000, 200000)).ToArray(); fresh.Add(Ms(() => bytes = table.PackedOf(ids, 0).Bytes.Length)); again.Add(Ms(() => table.PackedOf(ids, 0))); }
        fresh.Sort(); again.Sort(); Console.WriteLine($"  {n,5} tokens, {bytes / 1048576.0,6:F2} MB: new rows {fresh[3],7:F2} ms ({fresh[0]:F2} to {fresh[6]:F2}), the same again {again[3],7:F2} ms");
    }
    return 0;
}

// How fast a model reads and writes: GGUFSPEED <model.gguf> [CUDA|OPENCL|VELOCITY] [prompt=<tokens>] [new=<tokens>] [context=<tokens the chat can hold; as many as needed>] [rounds=<n>] [seed=<n>] [trials=0] [engine=generator] [same] [parts] [each] [card] [list: with card, every launch of the last token] [flush: what makes the experts' steps shorter, by turns] [replay] [wait] [host] [vary | vary=<how many lengths>] [stops] [text]. The first round warms up (kernels, .NET's compiler) and is printed, not counted; the median of the others counts.
// Every round reads another prompt of made-up tokens, so nothing is reused; "same" gives every round the same one, "each" lists the time of every round by operator (with a wait after every node), "card" (CUDA, OpenCL) what the card itself spends on one token, by operator, without waits. trials=0: Velocity does not try now and then whether a kernel is faster as plain .NET code. The settings come from the environment, for example GGUF_PROCESSOR_ROWS=0.
if (args.Length >= 2 && args[0] == "GGUFSPEED")
{
    int Of(string name, int otherwise) => int.Parse(args.FirstOrDefault(a => a.StartsWith(name + "="))?[(name.Length + 1)..] ?? otherwise.ToString()); int prompt = Of("prompt", 256), most = Of("new", 32), rounds = Of("rounds", 4), seed = Of("seed", 100); bool each = args.Contains("each"), same = args.Contains("same");
    string on = args.Skip(2).FirstOrDefault(a => !a.Contains('=') && a is not ("parts" or "each" or "same" or "card" or "list" or "flush" or "cardprompt" or "replay" or "recorded" or "order" or "between" or "peaks" or "host"))?.ToUpperInvariant() ?? "VELOCITY"; using var ctx = (args.Contains("card") || args.Contains("cardprompt") ? MLContext.Create().Profiling() : MLContext.Create()).ToContext();
    using var acc = ctx.Devices.First(d => d.AcceleratorType.ToString().Equals(on, StringComparison.OrdinalIgnoreCase)).CreateAccelerator(ctx); var clock = System.Diagnostics.Stopwatch.StartNew(); if (acc is ILGPU.Runtime.Velocity.VelocityAccelerator velocity) velocity.AdaptiveHostLaunches = Of("trials", 1) != 0;
    SpawnDev.ILGPU.ML.Pipelines.GgufBatchDecoder.KeepRecordedSteps = args.Contains("recorded");
    using var gen = await SpawnDev.ILGPU.ML.Pipelines.GgufGenerator.CreateAsync(acc, SpawnDev.ILGPU.ML.GGUF.GGUFSplitStream.OpenFile(args[1]), Math.Max(Of("context", 0), prompt + most + 8), ownsStream: true, engine: args.Contains("engine=generator") ? SpawnDev.ILGPU.ML.Pipelines.GgufEngine.Generator : SpawnDev.ILGPU.ML.Pipelines.GgufEngine.Auto, kvPrecision: args.Contains("kv=q8") ? SpawnDev.ILGPU.ML.Kernels.KVCachePrecision.Q8 : SpawnDev.ILGPU.ML.Kernels.KVCachePrecision.F16); acc.Synchronize(); Console.WriteLine($"# K/V store {gen.KvPrecision}");
    if (args.Contains("wait")) gen.StepsAhead = false;      // each token is read before the next step is queued
    Console.WriteLine($"# {Path.GetFileName(args[1])} on {acc.Name} ({acc.AcceleratorType}), {gen.Engine}, loaded in {clock.Elapsed.TotalSeconds:F1} s; {prompt} tokens read, {most} written, context {Math.Max(Of("context", 0), prompt + most + 8)}; rows of eight: {SpawnDev.ILGPU.ML.Kernels.InterleavedRows.Enabled}");
    var read = new List<double>(); var write = new List<double>(); string? text = null; long hadMisses = 0, hadAhead = 0, hadBytes = 0;
    int asked = prompt, lengths = args.Contains("vary") ? 12 : Of("vary", 1); bool stops = args.Contains("stops"), deltas = args.Contains("text");      // as an app has them: another length each time, tokens that would end the answer, text handed on piece by piece
    for (int round = 0; round < rounds; round++)
    {
        prompt = asked + round * 7 % lengths;
        if (args.Contains("flush") && round > 0) { SpawnDev.ILGPU.ML.Operators.MoEOperator.FlushBehindReadback = (round - 1) % 4 > 0; SpawnDev.ILGPU.ML.Kernels.FusedDequantMatMul.FittingCells = (round - 1) % 4 > 1; SpawnDev.ILGPU.ML.Operators.MoEOperator.ReadQueued = (round - 1) % 4 > 2; Console.Write($"flush {(round - 1) % 4}, "); }      // by turns: 0 as before, 1 a flush behind the first product, 2 and the shared memory that fits, 3 and the scores read through page-locked memory
        var rng = new Random(same ? seed : seed + round); var ids = Enumerable.Range(0, prompt).Select(_ => rng.Next(1000, 20000)).ToArray(); if (same) SpawnDev.ILGPU.ML.Pipelines.GgufGenerator.EnablePrefixCache = false;
        if (each) { SpawnDev.ILGPU.ML.Graph.GraphExecutor.PerOpSync = true; SpawnDev.ILGPU.ML.Graph.GraphExecutor.CapturedNodeTimingsMs = new(); }
        var r = await gen.GenerateAsync(ids, new SpawnDev.ILGPU.ML.Preprocessing.GenerationConfig { MaxNewTokens = most, Strategy = "greedy", IgnoreEos = true }, stopTokenIds: stops ? new[] { 3 } : null, onDelta: deltas ? _ => Task.CompletedTask : null); var t = r.Stats!; if (gen.LastReusedPrefix != 0) throw new Exception("tokens were reused"); if (t.GeneratedTokens != most) throw new Exception($"{t.GeneratedTokens} tokens written instead of {most}: no speed to be told from that");
        double reads = prompt / t.TimeToFirstTokenMs * 1000, writes = t.GeneratedTokens > 1 ? (t.GeneratedTokens - 1) / (t.TotalMs - t.TimeToFirstTokenMs) * 1000 : 0; text ??= string.Join(" ", r.GeneratedTokenIds.Take(12));
        Console.WriteLine($"round {round}: reads {reads:F1} tok/s, writes {writes:F2} tok/s ({t.GeneratedTokens} tokens){(round == 0 ? "  (warm-up)" : "")}{Uploads()}"); if (round > 0) { read.Add(reads); if (writes > 0) write.Add(writes); }
        if (each) { Console.WriteLine("   " + string.Join(", ", SpawnDev.ILGPU.ML.Graph.GraphExecutor.CapturedNodeTimingsMs!.GroupBy(x => x.Key.Split('_')[1]).OrderByDescending(g => g.Sum(x => x.Value)).Take(5).Select(g => $"{g.Key} {g.Sum(x => x.Value):F0} ms (slowest {g.MaxBy(x => x.Value).Key} {g.Max(x => x.Value):F1})"))); var slow = SpawnDev.ILGPU.ML.Graph.GraphExecutor.CapturedNodeTimingsMs!.Where(x => x.Value > 40).ToArray(); Console.WriteLine($"   {slow.Length} nodes over 40 ms: {string.Join(", ", slow.Take(12).Select(x => $"{x.Key} {x.Value:F0}"))}; collections {GC.CollectionCount(0)}/{GC.CollectionCount(1)}/{GC.CollectionCount(2)}, paused {GC.GetTotalPauseDuration().TotalMilliseconds:F0} ms in all, {Environment.WorkingSet >> 20} MB in memory, {System.Runtime.JitInfo.GetCompiledMethodCount()} methods built in {System.Runtime.JitInfo.GetCompilationTime().TotalMilliseconds:F0} ms"); SpawnDev.ILGPU.ML.Graph.GraphExecutor.PerOpSync = false; SpawnDev.ILGPU.ML.Graph.GraphExecutor.CapturedNodeTimingsMs = null; }
    }
    // a mixture of experts that do not all fit: what this round (its prompt and what it wrote) brought to the device
    string Uploads() { if (gen.Engine == SpawnDev.ILGPU.ML.Pipelines.GgufEngine.BatchDecoder || gen.Session?.Experts is not { } e) return ""; var t = $"; experts uploaded: {e.Misses - hadMisses:N0} when needed, {e.SentAhead - hadAhead:N0} ahead, {(e.UploadedBytes - hadBytes) / 1e9:F2} GB"; (hadMisses, hadAhead, hadBytes) = (e.Misses, e.SentAhead, e.UploadedBytes); return t; }
    double Middle(List<double> v) { if (v.Count == 0) return 0; v.Sort(); return v.Count % 2 == 1 ? v[v.Count / 2] : (v[v.Count / 2 - 1] + v[v.Count / 2]) / 2; }
    Console.WriteLine($"MEDIAN reads {Middle(read):F1} tok/s, writes {Middle(write):F2} tok/s; first tokens of round 0: {text}");
    if (args.Contains("host"))       // the session engine: what the host does while it queues a prompt, by phase of the executor's loop and by operator; 40 prompts, the middle half of them
    {
        var seen = new List<(double Ms, double[] Phases, Dictionary<string, SpawnDev.ILGPU.ML.Graph.GraphExecutor.OpProfileEntry> Ops)>();
        for (int i = 0; i < 40; i++)
        {
            var rng = new Random(5000 + i); var ids = Enumerable.Range(0, prompt).Select(_ => rng.Next(1000, 20000)).ToArray(); var ops = new Dictionary<string, SpawnDev.ILGPU.ML.Graph.GraphExecutor.OpProfileEntry>(); SpawnDev.ILGPU.ML.Graph.GraphExecutor.OpProfile = ops;
            var r = await gen.GenerateAsync(ids, new SpawnDev.ILGPU.ML.Preprocessing.GenerationConfig { MaxNewTokens = 1, Strategy = "greedy", IgnoreEos = true }); SpawnDev.ILGPU.ML.Graph.GraphExecutor.OpProfile = null; seen.Add((r.Stats!.TimeToFirstTokenMs, SpawnDev.ILGPU.ML.Graph.GraphExecutor.OpPhaseMs.ToArray(), ops));
        }
        seen.Sort((a, c) => a.Ms.CompareTo(c.Ms)); Console.WriteLine($"HOST: first token after {seen[0].Ms:F2} ms at best, {seen[20].Ms:F2} in the middle, {seen[39].Ms:F2} at worst");
        foreach (var (name, part) in new[] { ("the middle half", seen.Skip(10).Take(20).ToList()), ("the slowest five", seen.Skip(35).ToList()) })
        {
            Console.WriteLine($" {name}: {part.Average(x => x.Ms):F2} ms; phases {string.Join(", ", SpawnDev.ILGPU.ML.Graph.GraphExecutor.OpPhaseNames.Select((n, i) => (n, part.Average(x => x.Phases[i]))).Where(x => x.Item2 > .01).Select(x => $"{x.n} {x.Item2:F2}"))}");
            foreach (var g in part.SelectMany(x => x.Ops).GroupBy(x => x.Key).OrderByDescending(g => g.Sum(x => x.Value.WallMs)).Take(22)) Console.WriteLine($"   {g.Key,-26} {g.Sum(x => x.Value.Count) / (double)part.Count,6:F0} nodes {g.Sum(x => x.Value.WallMs) / part.Count,7:F3} ms, {1000 * g.Sum(x => x.Value.WallMs) / g.Sum(x => x.Value.Count),6:F1} us each, in launches {g.Sum(x => x.Value.LaunchMs) / part.Count,6:F3}, {g.Sum(x => x.Value.AllocBytes) / g.Sum(x => x.Value.Count),6:F0} bytes each");
        }
    }
    if (args.Contains("parts"))      // where the time of a prompt and of one token goes, by operator: with a wait after every node, so the sum is larger than a token's time
    {
        SpawnDev.ILGPU.ML.Graph.GraphExecutor.PerOpSync = true;
        foreach (int tokens in new[] { 1, 4 })
        {
            var rng = new Random(900 + tokens); var ids = Enumerable.Range(0, prompt).Select(_ => rng.Next(1000, 20000)).ToArray(); SpawnDev.ILGPU.ML.Graph.GraphExecutor.CapturedNodeTimingsMs = new();
            await gen.GenerateAsync(ids, new SpawnDev.ILGPU.ML.Preprocessing.GenerationConfig { MaxNewTokens = tokens, Strategy = "greedy", IgnoreEos = true }); var times = SpawnDev.ILGPU.ML.Graph.GraphExecutor.CapturedNodeTimingsMs!; double all = times.Values.Sum();
            Console.WriteLine($"PARTS of {(tokens == 1 ? $"a prompt of {prompt}" : "one token")}: {all:F0} ms in {times.Count} nodes");
            foreach (var g in times.GroupBy(t => t.Key.Split('_')[1]).OrderByDescending(g => g.Sum(t => t.Value)).Take(12)) Console.WriteLine($"  {g.Key,-22} {g.Sum(t => t.Value),8:F1} ms {100 * g.Sum(t => t.Value) / all,5:F1}%  {g.Count(),4} nodes, the slowest {g.Max(t => t.Value):F2} ms ({g.MaxBy(t => t.Value).Key})");
            foreach (var g in times.Where(t => t.Key.Contains("_MatMul_")).GroupBy(t => System.Text.RegularExpressions.Regex.Replace(t.Key[(t.Key.IndexOf("_MatMul_") + 8)..], @"\d+", "#")).OrderByDescending(g => g.Sum(t => t.Value)).Take(12)) Console.WriteLine($"    MatMul {g.Key,-20} {g.Sum(t => t.Value),8:F2} ms, {g.Count(),3} nodes, median {g.Select(t => t.Value).Order().ElementAt(g.Count() / 2):F3} ms");
        }
        SpawnDev.ILGPU.ML.Graph.GraphExecutor.PerOpSync = false; SpawnDev.ILGPU.ML.Graph.GraphExecutor.CapturedNodeTimingsMs = null;
    }
    if (args.Contains("peaks"))       // the largest number each kind of product was given in a prompt of real text (text=<file>, its first tokens): fp16 ends at 65,504
    {
        var ids = gen.Tokenizer.Encode(File.ReadAllText(args.First(a => a.StartsWith("text="))[5..])).Take(prompt).ToArray(); var peaks = new Dictionary<string, (float Most, int Row, int Times, int Over)>(); SpawnDev.ILGPU.ML.Pipelines.GgufGenerator.EnablePrefixCache = false;
        SpawnDev.ILGPU.ML.Kernels.FusedDequantMatMul.InputSeen = (name, x) =>
        {
            acc.Synchronize(); var v = x.GetAsArray1D(); int at = 0; for (int i = 1; i < v.Length; i++) if (!(MathF.Abs(v[i]) <= MathF.Abs(v[at]))) at = i; float most = MathF.Abs(v[at]);
            var p = peaks.GetValueOrDefault(name); int K = int.Parse(name.Split(' ')[1]); peaks[name] = (most > p.Most || !float.IsFinite(most) ? most : p.Most, most > p.Most ? at / K : p.Row, p.Times + 1, p.Over + (most <= 65504f ? 0 : 1));
        };
        var r = await gen.GenerateAsync(ids, new SpawnDev.ILGPU.ML.Preprocessing.GenerationConfig { MaxNewTokens = 2, Strategy = "greedy", IgnoreEos = true }); SpawnDev.ILGPU.ML.Kernels.FusedDequantMatMul.InputSeen = null;
        Console.WriteLine($"PEAKS of {ids.Length} tokens of text:"); foreach (var (name, p) in peaks.OrderByDescending(p => p.Value.Most)) Console.WriteLine($"  {name,-24} {p.Most,12:F1} at row {p.Row}, {p.Times} products, {p.Over} of them above 65,504");
    }
    if (args.Contains("recorded"))    // CUDA: the recorded step of the last answer, whole and by kernel: each kind of launch by itself, with the arguments the step gave it, as often as needed for 300 launches in one graph. No host, no waits in between
    {
        var made = gen.RecordedStep as SpawnDev.ILGPU.ML.CudaDecodeCapture; if ((made?.Recorded ?? gen.BatchDecoder?.RecordedCudaStep) is not { } recorded) Console.WriteLine($"RECORDED: no recorded step ({SpawnDev.ILGPU.ML.CudaDecodeCapture.LastRefusal})");
        else
        {
            var stream = (ILGPU.Runtime.Cuda.CudaStream)acc.DefaultStream; var (graph, whole) = recorded; double token = 1000 / Middle(write);
            double Fastest(ILGPU.Runtime.Cuda.CudaGraphExec e, int times) { e.Launch(stream); stream.Synchronize(); double best = 1e9; for (int r = 0; r < 6; r++) { long t = System.Diagnostics.Stopwatch.GetTimestamp(); for (int i = 0; i < times; i++) e.Launch(stream); stream.Synchronize(); best = Math.Min(best, System.Diagnostics.Stopwatch.GetElapsedTime(t).TotalMilliseconds / times); } return best; }
            // what small copies between two recorded steps cost: 20 steps, each followed by it
            if (args.Contains("between"))
            {
                var cuda = (ILGPU.Runtime.Cuda.CudaAccelerator)acc; using var some = acc.Allocate1D<int>(256); some.MemSetToZero(); using var locked = acc.AllocatePageLocked1D<int>(256); var host = locked.GetArray(); var plain = new int[32]; var api = ILGPU.Runtime.Cuda.CudaAPI.CurrentAPI;
                using var bound = cuda.BindScoped(); api.CreateEvent(out var ev, ILGPU.Runtime.Cuda.CudaEventFlags.CU_EVENT_DISABLE_TIMING); var one = some.View.SubView(0, 1); var many = some.View.SubView(0, 32);
                void To(ILGPU.Runtime.ArrayView1D<int, ILGPU.Stride1D.Dense> v) => v.BaseView.CopyFromCPUUnsafeAsync(stream, ref host[0], v.Length); void From() => one.BaseView.CopyToCPUUnsafeAsync(stream, ref host[64], 1); void Event() => api.RecordEvent(ev, stream.StreamPtr);
                var ways = new (string Name, Action Do)[] { ("nothing", () => { }), ("an event", Event), ("a memset of 4 bytes", () => api.Memset(some.NativePtr, 1, new IntPtr(4), stream)), ("4 bytes up", () => To(one)), ("128 bytes up", () => To(many)), ("4 and 128 bytes up", () => { To(one); To(many); }),
                    ("the same with events", () => { To(one); Event(); To(many); Event(); }), ("4 bytes down", From), ("4 bytes down with an event", () => { From(); Event(); }), ("up, up, down, events", () => { To(one); Event(); To(many); Event(); From(); Event(); }),
                    ("a wait", () => stream.Synchronize()), ("a wait, 4 bytes from ordinary memory", () => { stream.Synchronize(); one.CopyFromCPU(plain.AsSpan(0, 1).ToArray()); }), ("ordinary 4 and 128 up, 4 down", () => { one.CopyFromCPU(plain.AsSpan(0, 1).ToArray()); many.CopyFromCPU(plain); one.CopyToCPU(plain.AsSpan(0, 1).ToArray()); }) };
                var least = ways.Select(_ => 1e9).ToArray();
                for (int r = 0; r < 6; r++) for (int w = 0; w < ways.Length; w++) { stream.Synchronize(); long t = System.Diagnostics.Stopwatch.GetTimestamp(); for (int i = 0; i < 20; i++) { whole.Launch(stream); ways[w].Do(); } stream.Synchronize(); least[w] = Math.Min(least[w], System.Diagnostics.Stopwatch.GetElapsedTime(t).TotalMilliseconds / 20); }
                for (int w = 0; w < ways.Length; w++) Console.WriteLine($"BETWEEN {ways[w].Name,-40} {least[w]:F3} ms a step, {1000 * (least[w] - least[0]):F0} us more than nothing");
                api.DestroyEvent(ev);
                // a chat: the next step is queued before the token of the step before it is waited for (or after)
                using var ring = acc.Allocate1D<int>(256); int[] got = new int[1]; var kinds = new (string Name, bool Ahead, bool Blocking, bool Pool, bool Copies, bool DeviceCopy)[] { ("waits for each token", false, false, false, true, true), ("ahead, spinning", true, false, false, true, true), ("ahead, blocking", true, true, false, true, true),
                    ("ahead, blocking, on a thread of the pool", true, true, true, true, true), ("ahead, spinning, on a thread of the pool", true, false, true, true, true), ("ahead, blocking, no copies", true, true, false, false, false), ("ahead, spinning, no copies", true, false, false, false, false), ("ahead, spinning, no device copy", true, false, false, true, false) };
                foreach (var kind in kinds.Concat(kinds))
                {
                    var done = new IntPtr[2]; for (int i = 0; i < 2; i++) api.CreateEvent(out done[i], ILGPU.Runtime.Cuda.CudaEventFlags.CU_EVENT_DISABLE_TIMING | (kind.Blocking ? ILGPU.Runtime.Cuda.CudaEventFlags.CU_EVENT_BLOCKING_SYNC : 0)); double best = 1e9;
                    void Wait(int i) { if (kind.Pool) Task.Run(() => { using var b = cuda.BindScoped(); api.SynchronizeEvent(done[i]); }).Wait(); else api.SynchronizeEvent(done[i]); }
                    for (int r = 0; r < 5; r++)
                    {
                        stream.Synchronize(); long t = System.Diagnostics.Stopwatch.GetTimestamp();
                        for (int i = 0; i < 24; i++) { if (kind.Copies) { To(one); To(many); } whole.Launch(stream); if (kind.DeviceCopy) ring.View.SubView(0, 1).CopyFrom(one); if (kind.Copies) From(); api.RecordEvent(done[i & 1], stream.StreamPtr); if (kind.Ahead) { if (i > 0) Wait((i - 1) & 1); } else Wait(i & 1); }
                        stream.Synchronize(); best = Math.Min(best, System.Diagnostics.Stopwatch.GetElapsedTime(t).TotalMilliseconds / 24);
                    }
                    Console.WriteLine($"BETWEEN chat, {kind.Name,-44} {best:F3} ms a token"); foreach (var d in done) api.DestroyEvent(d);
                }
            }
            double all = Fastest(whole, 10), alone = Fastest(whole, 1); var launches = graph.Operations.Where(o => o.Kind == ILGPU.Runtime.Cuda.CudaGraphOperationKind.Launch).ToList(); var rows = new List<(string Name, int Count, double Us)>(); using var own = (ILGPU.Runtime.Cuda.CudaStream)acc.CreateStream();
            foreach (var kind in launches.GroupBy(o => (o.Kernel!.CompiledKernel.Name, Grid: o.GridDim.ToString(), Group: o.GroupDim.ToString())))
            {
                var some = kind.ToList(); int turns = Math.Max(1, 300 / some.Count); own.BeginCapture(ILGPU.Runtime.Cuda.CudaStreamCaptureMode.ThreadLocal);
                for (int i = 0; i < turns; i++) foreach (var o in some) RecordedLaunch.Again(o, own);
                using var g = own.EndCapture(); using var e = g.Instantiate(); e.Upload(stream); rows.Add(($"{kind.Key.Name} {kind.Key.Grid} x {kind.Key.Group}", some.Count, Fastest(e, 2) * 1000 / turns / some.Count));
            }
            double sum = rows.Sum(r => r.Us * r.Count) / 1000;
            if (made != null) Console.WriteLine($"steps queued ahead in the last answer: {gen.StepsRunAhead}; the host, the last token: patches {made.LastPatchMs:F3} ms (input {made.LastPatchSplitMs.Input:F3}, values {made.LastPatchSplitMs.Scalars:F3}, {made.PatchCounts.Slots} buffers {made.LastPatchSplitMs.Slots:F3}), launch and next values {made.LastReplayMs:F3}, wait {made.LastSyncMs:F3}");
            Console.WriteLine($"RECORDED step of {graph.Operations.Count} operations ({launches.Count} launches): {all:F2} ms behind one another, {alone:F2} ms with a wait after it; a token of the chat takes {token:F2} ms. By kernel, {sum:F2} ms:");
            foreach (var r in rows.OrderByDescending(r => r.Us * r.Count).Take(Of("lines", 24))) Console.WriteLine($"  {r.Us * r.Count / 1000,6:F3} ms, {r.Count,3} times {r.Us,6:F2} us  {r.Name}");
            // what is no launch, with its neighbours; "order": every operation in its order
            var ops = graph.Operations; string Said(int i) => i < 0 || i >= ops.Count ? "-" : ops[i].Kind == ILGPU.Runtime.Cuda.CudaGraphOperationKind.Launch ? ops[i].Kernel!.CompiledKernel.Name.Replace("Kernel_", "") : $"{ops[i].Kind} {ops[i].LengthInBytes:N0} bytes";
            foreach (var g in Enumerable.Range(0, ops.Count).Where(i => ops[i].Kind != ILGPU.Runtime.Cuda.CudaGraphOperationKind.Launch).GroupBy(i => $"{Said(i)}, between {Said(i - 1)} and {Said(i + 1)}").OrderByDescending(g => g.Count())) Console.WriteLine($"  no launch: {g.Count(),3} times {g.Key}");
            if (args.Contains("order")) for (int i = 0; i < ops.Count; i++) Console.WriteLine($"  {i,4} {Said(i)} {(ops[i].Kind == ILGPU.Runtime.Cuda.CudaGraphOperationKind.Launch ? $"{ops[i].GridDim} x {ops[i].GroupDim}" : "")}");
        }
    }
    if (args.Contains("replay"))      // CUDA: what one token would take without the host's part: one step of the general engine recorded and replayed as it is (always the same token at the same place), next to the same step launched as usual
    {
        var s = gen.Session; int at = s.DecodePastLen; using var token = acc.Allocate1D(new[] { 1234f }); var input = new Dictionary<string, SpawnDev.ILGPU.ML.Tensors.Tensor> { ["input_ids"] = new(token.View, new[] { 1, 1 }, "input_ids") };
        Task<Dictionary<string, SpawnDev.ILGPU.ML.Tensors.Tensor>> Step(Dictionary<string, SpawnDev.ILGPU.ML.Tensors.Tensor> x) { s.SetGGUFDecodePastLen(at); return s.RunDecodeStepAsync(x); }
        static float[] Last(Dictionary<string, SpawnDev.ILGPU.ML.Tensors.Tensor> o) { var t = o.TryGetValue("logits", out var l) ? l : o.Values.First(); return t.Data.SubView(t.ElementCount - t.Shape[^1], t.Shape[^1]).GetAsArray1D(); }
        async Task<double> TimeAsync(Func<Task> what) { var ms = new List<double>(); for (int i = 0; i < 60; i++) { long t = System.Diagnostics.Stopwatch.GetTimestamp(); await what(); acc.Synchronize(); if (i >= 10) ms.Add(System.Diagnostics.Stopwatch.GetElapsedTime(t).TotalMilliseconds); } return Middle(ms); }
        using var ple = s.PleSource == null ? null : new SpawnDev.ILGPU.ML.Operators.PleStep(acc, 1234); s.PleStep = ple; double usual = await TimeAsync(() => Step(input)); var expected = Last(await Step(input));
        using var made = await SpawnDev.ILGPU.ML.CudaGraphCapture.TryCaptureAsync(s, input, null, Step);
        if (made == null) Console.WriteLine($"REPLAY refused: {SpawnDev.ILGPU.ML.CudaGraphCapture.LastRefusalReason}; as usual {usual:F2} ms");
        else { var none = new Dictionary<string, SpawnDev.ILGPU.ML.Tensors.Tensor>(); double replayed = await TimeAsync(() => made.ReplayAsync(none)); var got = Last(await made.ReplayAsync(none)); Console.WriteLine($"REPLAY one token of the general engine at {at}: as usual {usual:F2} ms, recorded {replayed:F2} ms (without choosing the word); logits {(got.AsSpan().SequenceEqual(expected) ? "the same bits" : $"differ by at most {got.Zip(expected, (x, y) => Math.Abs(x - y)).Max():E1}")}"); }
        s.PleStep = null;
    }
    // one marker behind every node, read when all is done: nothing waits for the card that would not wait anyway. "card": the last graph runs of 12 more tokens, each kind of graph by itself (a draft's is another one). "cardprompt": the runs of five more prompts
    foreach (bool ofPrompt in new[] { false, true }.Where(p => args.Contains(p ? "cardprompt" : "card")))
    {
        var rng = new Random(seed); var ids = Enumerable.Range(0, prompt).Select(_ => rng.Next(1000, 20000)).ToArray(); var marks = new List<(string Name, long Host, ProfilingMarker At)>(); acc.Synchronize();
        var began = acc.DefaultStream.AddProfilingMarker(); acc.Synchronize(); long zero = System.Diagnostics.Stopwatch.GetTimestamp(); SpawnDev.ILGPU.ML.Graph.CardMarks.List = marks;
        for (int i = 0; i < (ofPrompt ? 5 : 1); i++)
        {
            if (i > 0) ids = Enumerable.Range(0, prompt).Select(_ => rng.Next(1000, 20000)).ToArray();
            await gen.GenerateAsync(ids, new SpawnDev.ILGPU.ML.Preprocessing.GenerationConfig { MaxNewTokens = ofPrompt ? 1 : 12, Strategy = "greedy", IgnoreEos = true });
        }
        SpawnDev.ILGPU.ML.Graph.CardMarks.List = null; acc.Synchronize();
        var at = marks.Select(m => (m.Name, Host: System.Diagnostics.Stopwatch.GetElapsedTime(zero, m.Host).TotalMilliseconds, Card: m.At.MeasureFrom(began).TotalMilliseconds)).ToList();
        var starts = at.Select((m, i) => (m, i)).Where(x => x.m.Name.StartsWith("000_")).Select(x => x.i).Append(at.Count).ToList(); var runs = starts.Zip(starts.Skip(1)).Select(r => at.GetRange(r.First, r.Second - r.First)).Skip(ofPrompt ? 0 : 1).ToList(); if (ofPrompt) Console.WriteLine($"PROMPTS of {prompt}: {runs.Count / 5.0:F1} graph runs each");
        foreach (var kind in runs.GroupBy(r => r.Count(m => char.IsAsciiDigit(m.Name[0]))))
        {
            var last = kind.TakeLast(5).ToList(); var spent = new Dictionary<string, (double Busy, double Idle, int Count, double Host, int Empty)>(); var products = new Dictionary<string, (double Ms, int Count)>(); double whole = last.Average(r => r[^1].Card - r[0].Card);
            foreach (var run in last)
                for (int i = 1; i < run.Count; i++)      // the card can begin only when the host has begun to launch: what lies before that it had nothing to do
                {
                    double from = Math.Max(run[i - 1].Card, Math.Min(run[i - 1].Host, run[i].Card)), idle = from - run[i - 1].Card; string name = char.IsAsciiDigit(run[i].Name[0]) ? run[i].Name.Split('_')[1] == "MoE" ? "MoE: down" : run[i].Name.Split('_')[1] : run[i].Name.Split('|')[0];
                    if (name is "MatMul" or "FusedLinear") { string what = "  " + (run[i].Name.Contains('|') ? run[i].Name.Split('|')[1] : System.Text.RegularExpressions.Regex.Replace(run[i].Name[4..], @"\d+", "#")); var o = products.GetValueOrDefault(what); products[what] = (o.Ms + run[i].Card - from, o.Count + 1); }
                    var s = spent.GetValueOrDefault(name); spent[name] = (s.Busy + run[i].Card - from, s.Idle + idle, s.Count + 1, s.Host + run[i].Host - run[i - 1].Host, s.Empty + (run[i].Card - run[i].Host < 0.02 ? 1 : 0));
                }
            int n = last.Count; Console.WriteLine($"CARD, a graph of {kind.Key} nodes, mean of its last {n} runs: {whole:F1} ms, of them {spent.Values.Sum(s => s.Idle) / n:F1} ms without work");
            foreach (var (name, s) in spent.OrderByDescending(s => s.Value.Busy).Take(24)) Console.WriteLine($"  {name,-52} {s.Busy / n,7:F2} ms, {s.Count / n,4} times, {1000 * s.Busy / s.Count,7:F1} us each, {s.Idle / n,6:F2} ms without work before; the host {s.Host / n,6:F2} ms, {s.Empty / n,3} times the card had caught up with it (then most of the time is the host's)");
            // single nodes that took far longer than the others of their kind, of the last run: what waited there, the card or the host?
            var run0 = last[^1]; var nodes = Enumerable.Range(1, run0.Count - 1).Select(i => (run0[i].Name, Card: run0[i].Card - run0[i - 1].Card, Host: run0[i].Host - run0[i - 1].Host, At: run0[i].Card - run0[0].Card, Ahead: run0[i].Card - run0[i].Host)).ToList();
            if (args.Contains("list")) foreach (var m in nodes) Console.WriteLine($"  launched: {m.Name,-80} the card {m.Card * 1000,7:F1} us, the host {m.Host * 1000,7:F1}, {m.At,7:F3} ms after the beginning");
            foreach (var m in nodes.OrderByDescending(m => m.Card).Take(args.Contains("each") ? 40 : 6)) Console.WriteLine($"  slowest: {m.Name,-80} the card {m.Card,7:F3} ms, the host {m.Host,7:F3}, {m.At,7:F2} ms after the beginning, the host was {m.Ahead:F2} ms ahead");
            foreach (var (what, p) in products.OrderByDescending(p => p.Value.Ms).Take(24)) Console.WriteLine($"  {what,-64} {p.Ms / n,7:F2} ms, {p.Count / n,4} times, {1000 * p.Ms / p.Count,7:F1} us each");
        }
        began.Dispose(); foreach (var m in marks) m.At.Dispose();
    }
    return 0;
}

// Does a small launch use the whole card? GROUPSIZES [CUDA|OPENCL] [own] (own: ILGPU's own power, sine and cosine in place of NVIDIA's library, as on a machine without the CUDA toolkit): RoPE and an addition over few and many values, with the group size ILGPU chooses and with smaller ones; the card's own time of a launch, and whether the values are the same bits.
if (args.Length >= 1 && args[0] == "GROUPSIZES")
{
    string on = args.Skip(1).FirstOrDefault(a => a != "own")?.ToUpperInvariant() ?? "CUDA"; bool own = args.Contains("own"); using var ctx = (own ? Context.Create().LibDevice("", "").AllAccelerators().EnableAlgorithms().EnableFloatingPointContraction() : MLContext.Create()).Profiling().ToContext(); using var acc = ctx.Devices.First(d => d.AcceleratorType.ToString().Equals(on, StringComparison.OrdinalIgnoreCase)).CreateAccelerator(ctx);
    const int Head = 256, Most = 1 << 20; var rng = new Random(1); var from = new float[Most]; for (int i = 0; i < Most; i++) from[i] = rng.NextSingle() * 2 - 1;
    using var x = acc.Allocate1D(from); using var y = acc.Allocate1D<float>(Most); using var ones = acc.Allocate1D(new[] { 1f }); Console.WriteLine($"# {acc.Name} ({acc.AcceleratorType}), {acc.MaxNumThreadsPerGroup} threads in a group at most, {(own ? "own math functions" : "math functions as usual")}; us a launch, median of 5 times 200 launches");
    static void AddOne(Index1D i, ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<float, Stride1D.Dense> y) => y[i] = x[i] + 1f;
    var expected = new Dictionary<(string, int), float[]>();
    foreach (int group in new[] { 0, 1024, 512, 256, 128, 64, 32 })
    {
        var rope = group == 0 ? acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, float, int, int, int, ArrayView1D<float, Stride1D.Dense>, int>(SpawnDev.ILGPU.ML.Kernels.RoPEKernel.RoPEImpl)
            : acc.LoadImplicitlyGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, float, int, int, int, ArrayView1D<float, Stride1D.Dense>, int>(SpawnDev.ILGPU.ML.Kernels.RoPEKernel.RoPEImpl, group);
        var add = group == 0 ? acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(AddOne) : acc.LoadImplicitlyGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(AddOne, group);
        var line = new System.Text.StringBuilder($"{(group == 0 ? "chosen" : group),7}:");
        foreach (var name in new[] { "RoPE", "add" })
            foreach (int n in new[] { 256, 2048, 16384, 1 << 20 })
            {
                void Launch() { if (name == "RoPE") rope(n, x.View, y.View, n / Head, Head, 1000, 10000f, Head, 0, 8, ones.View, 0); else add(n, x.View, y.View); }
                Launch(); acc.Synchronize(); var got = y.View.SubView(0, n).GetAsArray1D(); if (group == 0) expected[(name, n)] = got; bool same = System.Runtime.InteropServices.MemoryMarshal.AsBytes<float>(got).SequenceEqual(System.Runtime.InteropServices.MemoryMarshal.AsBytes<float>(expected[(name, n)]));
                var times = new List<double>(); for (int round = 0; round < 5; round++) { using var a = acc.DefaultStream.AddProfilingMarker(); for (int i = 0; i < 200; i++) Launch(); using var b = acc.DefaultStream.AddProfilingMarker(); acc.Synchronize(); times.Add(b.MeasureFrom(a).TotalMilliseconds * 5); }
                times.Sort(); line.Append($"  {name} {n} {times[2],6:F1}{(same ? "" : " OTHER BITS")}");
            }
        Console.WriteLine(line);
    }
    return 0;
}

// A long system text kept in a file (GgufGenerator.SavePrefixAsync): GGUFPREFIX <model.gguf> <text file> [CUDA|OPENCL|VELOCITY] [chars=8000] [new=24]
// One generator answers two questions behind the text and saves its beginning; a new one loads the file and answers them again. Printed: times to the first token, the file's size, and whether the answers are the same.
if (args.Length >= 3 && args[0] == "GGUFPREFIX")
{
    int Of(string name, int otherwise) => int.Parse(args.FirstOrDefault(a => a.StartsWith(name + "="))?[(name.Length + 1)..] ?? otherwise.ToString()); string on = args.Skip(3).FirstOrDefault(a => !a.Contains('='))?.ToUpperInvariant() ?? "CUDA";
    using var ctx = MLContext.Create().ToContext(); using var acc = ctx.Devices.First(d => d.AcceleratorType.ToString().Equals(on, StringComparison.OrdinalIgnoreCase)).CreateAccelerator(ctx); var clock = System.Diagnostics.Stopwatch.StartNew();
    string text = await File.ReadAllTextAsync(args[2]); text = text[..Math.Min(text.Length, Of("chars", 8000))]; var answers = new List<string>[] { new(), new() }; string file = Path.GetTempFileName(); int at = 0; bool same = true;
    try
    {
        for (int round = 0; round < 2; round++)
        {
            clock.Restart(); using var gen = await SpawnDev.ILGPU.ML.Pipelines.GgufGenerator.CreateAsync(acc, SpawnDev.ILGPU.ML.GGUF.GGUFSplitStream.OpenFile(args[1]), 8192, ownsStream: true); acc.Synchronize(); var tok = SpawnDev.ILGPU.ML.Preprocessing.SentencePieceTokenizer.FromGGUF(gen.Gguf)!;
            Console.WriteLine($"{(round == 0 ? $"# {Path.GetFileName(args[1])} on {acc.Name} ({acc.AcceleratorType}), {gen.Engine}: " : "a new generator: ")}made in {clock.Elapsed.TotalSeconds:F1} s");
            int[] Ids(string question) => SpawnDev.ILGPU.ML.Preprocessing.ChatTemplates.BuildChatPrompt(gen.Gguf, tok, new[] { ("system", text), ("user", question) }, false).PromptIds;
            if (round == 1) { clock.Restart(); await using var from = File.OpenRead(file); int came = await gen.LoadPrefixAsync(from); acc.Synchronize(); Console.WriteLine($"loaded {came} tokens in {clock.Elapsed.TotalMilliseconds:F0} ms"); if (came != at) same = false; }
            foreach (string question in new[] { "What is this text about? One sentence.", "Which words are used most in it? Name three." })
            {
                var ids = Ids(question); var r = await gen.GenerateAsync(ids, new SpawnDev.ILGPU.ML.Preprocessing.GenerationConfig { MaxNewTokens = Of("new", 24), Strategy = "greedy" }); string said = string.Join(" ", r.GeneratedTokenIds); answers[round].Add(said);
                Console.WriteLine($"  {ids.Length} tokens, {gen.LastReusedPrefix} of them not read again: first token after {r.Stats!.TimeToFirstTokenMs:F0} ms");
            }
            if (round == 1) break;
            var one = Ids("What"); var two = Ids("Name"); int common = 0; while (common < Math.Min(one.Length, two.Length) && one[common] == two[common]) common++;
            clock.Restart(); await using (var to = File.Create(file)) at = await gen.SavePrefixAsync(to, common); Console.WriteLine($"saved {at} tokens in {clock.Elapsed.TotalMilliseconds:F0} ms, {new FileInfo(file).Length / 1e6:F1} MB");
        }
    }
    finally { File.Delete(file); }
    same &= at > 0 && answers[0].SequenceEqual(answers[1]); Console.WriteLine(same ? "SAME answers" : $"OTHER answers:\n{string.Join("\n", answers[0])}\n{string.Join("\n", answers[1])}"); return same ? 0 : 1;
}

// One row times a Q8_0 matrix on the Velocity backend, today's kernel against one without barriers and AVX2 by hand (VelocityGemvBench): VELGEMV [outputs] [inputs] [runs]
if (args.Length >= 1 && args[0] == "VELGEMV") return await VelocityGemvBench.RunAsync(args);

// What a step of several tokens costs next to a step of one (can drafts pay?): GGUFROWS <model.gguf> [CUDA|OPENCL] [at=<tokens before>] [rounds=<n>] (CheckRows.cs)
if (args.Length >= 2 && args[0] == "GGUFROWS") return await CheckRows.Run(args);
// The same prompt cut at other places: how far the scores are apart. GGUFCUTS <model.gguf> [tokens=4060] [context=65536] (PromptCuts.cs)
if (args.Length >= 2 && args[0] == "GGUFCUTS") return await PromptCuts.Run(args);
// A real chat whose K/V store grows and shrinks, to compare with one that is whole: GGUFGROWS <model.gguf> [context=65536] [long=41000] [nodrafts] (GrowingChat.cs)
if (args.Length >= 2 && args[0] == "GGUFGROWS") return await GrowingChat.Run(args);
// How fast a model writes when its tokens are drawn, as in a chat: GGUFDRAWS <model.gguf> [new=256] [rounds=3] [temperature=0.8] [top=0.95] [penalty=1.1] (DrawSpeed.cs)
if (args.Length >= 2 && args[0] == "GGUFDRAWS") return await DrawSpeed.RunAsync(args);

// How many tokens of an answer could be guessed from the chat itself: GGUFGUESS <model.gguf> <questions file> [CUDA|OPENCL] [new=<tokens>] (GuessCount.cs; tools/llm-bench/guess-questions.txt)
if (args.Length >= 3 && args[0] == "GGUFGUESS") return await GuessCount.Run(args);
// A chat model with a draft model beside it (Gemma 4) against the same model alone: GGUFDRAFTS <model.gguf> <draft.gguf> [tokens=256] [context=2048] [OPENCL] [ways=sure:most,...] (DraftSpeed.cs)
if (args.Length >= 3 && args[0] == "GGUFDRAFTS") return await DraftSpeed.RunAsync(args);

// Does a model read the same text twice with the same bits, and if not, which step is the first to differ: GGUFREPEAT <model.gguf> <text file>:<tokens> [passes=4] [store=f32|f16] [free] (free: no step is recorded, only the last bits: recording waits for the card after every step, which can hide a race) [junk=<byte>] (fills most of the free memory with it before the model is loaded and before each pass: another answer means that something reads memory nobody has written) [names] (the last 24 steps recorded)
if (args.Length >= 3 && args[0] == "GGUFREPEAT")
{
    using var ctx = MLContext.Create().ToContext(); using Accelerator acc = ctx.CreateCudaAccelerator(0);
    int cut = args[2].LastIndexOf(':'), count = int.Parse(args[2][(cut + 1)..]), passes = int.Parse(args.FirstOrDefault(a => a.StartsWith("passes="))?[7..] ?? "4");
    int junk = int.Parse(args.FirstOrDefault(a => a.StartsWith("junk="))?[5..] ?? "-1");
    void Junk() { if (junk < 0) return; var held = new List<MemoryBuffer1D<byte, Stride1D.Dense>>(); try { for (int i = 0; i < 12; i++) { var one = acc.Allocate1D<byte>(512L << 20); one.View.MemSet((byte)junk); held.Add(one); } } catch (Exception) { } acc.Synchronize(); Console.WriteLine($"  {held.Count * 512} MB filled with {junk}"); foreach (var one in held) one.Dispose(); }
    Junk(); using var session = await InferenceSession.CreateFromGGUFFileAsync(acc, args[1], lastPositionLogits: true, contextTokens: count + 16); session.OutputsLiveUntilNextRun = true; if (!args.Contains("parts")) session.Parts = null;      // the parts of a prompt follow the time of the ones before, and another cut rounds another way: "parts" leaves that on
    var gguf = session.GgufModel!; var ids = SpawnDev.ILGPU.ML.Preprocessing.SentencePieceTokenizer.FromGGUF(gguf)!.Encode(File.ReadAllText(args[2][..cut]))[..count];
    static ulong Hash(float[] some) { ulong h = 14695981039346656037; foreach (float x in some) h = (h ^ BitConverter.SingleToUInt32Bits(x)) * 1099511628211; return h; }
    var before = new Dictionary<string, (ulong Bits, float[] Values)>(); SpawnDev.ILGPU.ML.Graph.GraphExecutor.CaptureMaxElements = int.MaxValue;
    for (int pass = 0; pass < passes; pass++)
    {
        if (args.Contains("everypass")) Junk(); var seen = args.Contains("free") ? null : new Dictionary<string, float[]>(); SpawnDev.ILGPU.ML.Graph.GraphExecutor.CapturedOutputs = seen;
        using var kv = SpawnDev.ILGPU.ML.Kernels.GGUFDecodeKVCache.ForModel(acc, gguf, count + 16, args.Contains("store=f16") ? SpawnDev.ILGPU.ML.Kernels.KVCachePrecision.F16 : SpawnDev.ILGPU.ML.Kernels.KVCachePrecision.F32); session.EnableGGUFDecode(kv);
        using var input = acc.Allocate1D(ids.Select(i => (float)i).ToArray()); var o = await session.RunDecodeStepAsync(new Dictionary<string, Tensor> { ["input_ids"] = new Tensor(input.View, new[] { 1, count }, "input_ids") });
        var l = o["logits"]; using var last = acc.Allocate1D<float>(l.ElementCount); last.View.CopyFrom(l.Data.SubView(0, l.ElementCount)); acc.Synchronize(); Console.WriteLine($"pass {pass}: logits {Hash(last.GetAsArray1D()):x16}, {seen?.Count ?? 0} steps recorded; the last product: {session.RegisteredOperators.FusedDequant.LastRowsKernel} | {session.RegisteredOperators.FusedDequant.LastGemmKernel}, {session.RegisteredOperators.FusedDequant.PairsTaken} rows found rounded, {session.RegisteredOperators.FusedDequant.PairLaunches} rounded for a product");
        if (pass == 0 && args.Contains("names")) foreach (string name in seen!.Keys.TakeLast(24)) Console.WriteLine("  " + name);
        int shown = 0;
        foreach (var (name, values) in seen ?? new())
        {
            ulong bits = Hash(values);
            if (before.TryGetValue(name, out var old) && old.Bits != bits && shown++ < 6)
            {
                int first = Enumerable.Range(0, values.Length).First(i => BitConverter.SingleToUInt32Bits(values[i]) != BitConverter.SingleToUInt32Bits(old.Values[i])), many = Enumerable.Range(0, values.Length).Count(i => values[i] != old.Values[i]);
                Console.WriteLine($"  {name}: {many} of {values.Length} values differ, the first at {first}: {old.Values[first]:G9} and {values[first]:G9}; largest difference {Enumerable.Range(0, values.Length).Max(i => Math.Abs((double)values[i] - old.Values[i])):E2}");
            }
            before[name] = (bits, values);
        }
        if (seen != null && pass > 0) Console.WriteLine($"  {shown} steps differ from the pass before");
    }
    return 0;
}

// What the precision of the K/V store does to a model's answers: GGUFKVDIST <model.gguf> <text file>:<tokens> [CUDA|OPENCL] [prompt=<tokens>] [stores=f16,bf16,q8,q4,tq3...tq8,qjl4,act8,token8] (token8: single tokens as a browser has them on packed dot products. Roundings of 8 bits flip with the last bits of anything before them, so one text says little: 2,000 tokens of one gave 2.4E-3 or 4.8E-3 for the same setting; take ten texts and more; KvRounding.cs: what stores of fewer bits would keep; act8: the fp32 store, and each product's input rounded to 8 bits as with GGUF_INT8_ACT=1, which is llama.cpp's way; rows8: the fp32 store and the kernels in use by default, prompts with 8-bit inputs where that is faster, tokens with 16-bit ones; packed: the fp32 store, and a token's row on packed dot products with 16-bit inputs, FusedDequantMatMul.PackedRows; alike16 / alike8: the fp32 store, and the kernels of a model with drafts, FusedDequantMatMul.TokensAlike, with 16-bit / 8-bit inputs; written / half: the fp32 store, and the prompt over weights written out as fp16 with the tensor cores' sums in fp32 / fp16; in16 / act16: the fp32 store, and the prompt's products as they are by default / with GGUF_ACT16=1, all of them against the plain fp32 kernels; round8: the fp32 store, and every product's input rounded as llama.cpp does, no joined launches: the yardstick (round8p / round8t: only several rows / only single ones); browserp / browsert: as browser, 8 bits for the prompt / the single tokens only; browser / browser16: the fp32 store, and a browser's kernels, prompts on packed dot products (PromptDots) with 8-bit / 16-bit inputs and single tokens likewise; rows8+16: the same over the fp16 store, where a prompt's attention runs on the tensor cores; with 16h its values are added up in fp16, with 16w in fp32: act8+16h is llama.cpp's way as a whole)
// The text's first tokens (prompt=128) are read at once, the others one at a time, with a store in fp32, bf16 and fp16. Printed for the short formats against fp32: how far the chances of the next token move (KL divergence, and the largest
// difference among fp32's best 20), how often another token comes first, the time of a token; and the largest key and value of the whole store: fp16 ends at 65,504, what is larger is cut there.
if (args.Length >= 3 && args[0] == "GGUFKVDIST")
{
    using var ctx = MLContext.Create().ToContext();
    using Accelerator acc = args.Contains("OPENCL") ? ctx.Devices.First(d => d.AcceleratorType == AcceleratorType.OpenCL).CreateAccelerator(ctx) : ctx.CreateCudaAccelerator(0);
    int cut = args[2].LastIndexOf(':'), count = int.Parse(args[2][(cut + 1)..]), first = int.Parse(args.FirstOrDefault(a => a.StartsWith("prompt="))?[7..] ?? "128");
    using var session = await InferenceSession.CreateFromGGUFFileAsync(acc, args[1], lastPositionLogits: true, contextTokens: count + 16); session.OutputsLiveUntilNextRun = true; session.Parts = null;      // the same parts in every pass (GGUFREPEAT)
    var gguf = session.GgufModel!; var ids = SpawnDev.ILGPU.ML.Preprocessing.SentencePieceTokenizer.FromGGUF(gguf)!.Encode(File.ReadAllText(args[2][..cut])); if (ids.Length < count) throw new Exception($"the text has {ids.Length} tokens"); ids = ids[..count];
    Console.WriteLine($"# {gguf.Name} ({gguf.Architecture}), {Path.GetFileName(args[1])[..Math.Min(40, Path.GetFileName(args[1]).Length)]}, {acc.AcceleratorType}, {first} + {count - first} tokens");
    float[][]? truth = null;
    var stores = (args.FirstOrDefault(a => a.StartsWith("stores="))?[7..] ?? "bf16,f16").Split(','); if (stores.Any(s => s[0] is 'q' or 't' && s != "token8")) KvRounding.Check();
    foreach (string given in stores.Prepend("f32"))
    {
        bool over16 = given.Contains("+16"); string store = given.Split('+')[0]; SpawnDev.ILGPU.ML.Kernels.PromptCores.ExactSums = given.EndsWith("+16h") ? false : given.EndsWith("+16w") ? true : null;
        if (store == "f32") { var (heads, widths) = SpawnDev.ILGPU.ML.GGUF.GGUFGraphBuilder.GetKvCacheGeometry(gguf); Console.WriteLine($"  store: {string.Join(", ", heads.Zip(widths).Where(b => b.First > 0).GroupBy(b => b).Select(g => $"{g.Count()} blocks of {g.Key.First} heads x {g.Key.Second}"))}"); }
        int all8 = store switch { "round8" => 3, "round8p" => 1, "round8t" => 2, _ => 0 }; SpawnDev.ILGPU.ML.Kernels.FusedDequantMatMul.RoundAll = all8; SpawnDev.ILGPU.ML.Kernels.FusedDequantMatMul.RoundedInputs.Clear(); bool web = store is "browser" or "browser16" or "browserp" or "browsert"; bool act8 = all8 > 0 || web || store is "act8" or "rows8" or "act16" or "in16" or "row16" or "packed" or "written" or "half" or "alike8" or "alike16" or "token8"; SpawnDev.ILGPU.ML.Kernels.FusedDequantMatMul.OneTokenIn8Bits = store is "token8" or "browser" or "browsert"; (SpawnDev.ILGPU.ML.Kernels.FusedDequantMatMul.PromptDots, SpawnDev.ILGPU.ML.Kernels.FusedDequantMatMul.PromptBytes) = store is "browser" or "browserp" ? (true, true) : web ? (true, false) : ((bool?)null, (bool?)null); SpawnDev.ILGPU.ML.Kernels.FusedDequantMatMul.PackedRows = store is "packed" or "alike8" or "alike16"; session.TokensAlike = store is "alike8" or "alike16"; SpawnDev.ILGPU.ML.Kernels.FusedDequantMatMul.HalfSums = store == "half" ? 1 : 0; SpawnDev.ILGPU.ML.Kernels.FusedDequantMatMul.MmaScratchMinRows = store is "written" or "half" ? 1 : null; SpawnDev.ILGPU.ML.Kernels.FusedDequantMatMul.Row16 = store is "row16" or "rows8" ? 8 : 0; SpawnDev.ILGPU.ML.Kernels.FusedDequantMatMul.Int8ActGemv = SpawnDev.ILGPU.ML.Kernels.FusedDequantMatMul.Int8ActOthers = store == "act8"; SpawnDev.ILGPU.ML.Kernels.FusedDequantMatMul.Act16 = store == "rows8" ? null : store is "act16" or "row16"; SpawnDev.ILGPU.ML.Kernels.FusedDequantMatMul.Rounding = store is "rows8" or "alike8" || web && store != "browser16" ? SpawnDev.ILGPU.ML.Kernels.ProductRounding.LikeLlamaCpp : SpawnDev.ILGPU.ML.Kernels.ProductRounding.Exact;
        SpawnDev.ILGPU.ML.Kernels.FusedDequantMatMul.EnableMmaGemm = store != "f32" && !web && all8 == 0 || store == "f32" && !stores.Any(s => s.StartsWith("browser") || s.StartsWith("round8") || s is "rows8" or "in16" or "act16" or "row16" or "packed" or "written" or "half" or "alike8" or "alike16" or "token8");
        var precision = over16 ? SpawnDev.ILGPU.ML.Kernels.KVCachePrecision.F16 : store == "f32" || act8 ? SpawnDev.ILGPU.ML.Kernels.KVCachePrecision.F32 : store == "store8" ? SpawnDev.ILGPU.ML.Kernels.KVCachePrecision.Q8 : store == "bf16" ? SpawnDev.ILGPU.ML.Kernels.KVCachePrecision.BF16 : SpawnDev.ILGPU.ML.Kernels.KVCachePrecision.F16; var rounding = !act8 && store[0] is ('q' or 't') ? new KvRounding(store) : null;
        using var kv = SpawnDev.ILGPU.ML.Kernels.GGUFDecodeKVCache.ForModel(acc, gguf, count + 16, precision); if (rounding != null) kv.RowFilter = rounding.Apply; session.EnableGGUFDecode(kv); var rows = new List<float[]>(); var times = new List<double>();
        try
        {
            for (int at = 0; at < count; at = Math.Max(at + 1, first))
            {
                var part = at == 0 ? ids[..first] : ids[at..(at + 1)]; var clock = System.Diagnostics.Stopwatch.StartNew();
                using var input = acc.Allocate1D(part.Select(i => (float)i).ToArray()); var o = await session.RunDecodeStepAsync(new Dictionary<string, Tensor> { ["input_ids"] = new Tensor(input.View, new[] { 1, part.Length }, "input_ids") });
                var l = o["logits"]; int vocab = l.Shape[^1]; using var last = acc.Allocate1D<float>(vocab); last.View.CopyFrom(l.Data.SubView(l.ElementCount - vocab, vocab)); var row = last.GetAsArray1D(); if (at > 0) times.Add(clock.Elapsed.TotalMilliseconds);
                double most = row.Max(), sum = 0; foreach (float x in row) sum += Math.Exp(x - most); float whole = (float)(Math.Log(sum) + most); for (int i = 0; i < vocab; i++) row[i] -= whole; rows.Add(row);
            }
            string Bits(IEnumerable<float[]> some) { ulong h = 14695981039346656037; foreach (var r in some) foreach (float x in r) h = (h ^ BitConverter.SingleToUInt32Bits(x)) * 1099511628211; return h.ToString("x16")[..8]; }
            Console.WriteLine($"  {given}: bits {Bits(rows.Take(1))} after the prompt, {Bits(rows)} in all; the text's own next token comes first {Enumerable.Range(0, rows.Count).Count(s => first + s < count && System.Array.IndexOf(rows[s], rows[s].Max()) == ids[first + s])} of {count - first} times");      // the same in two runs, or something is not deterministic
            if (truth == null)
            {
                truth = rows.ToArray(); double keys = 0, values = 0; int keyBlock = 0, valueBlock = 0;
                for (int block = 0; block < kv.NumLayers; block++)
                {
                    if (kv.KvHeads(block) == 0) continue;
                    async Task<double> Largest(Task<ArrayView1D<float, Stride1D.Dense>> pack) { var view = await pack; acc.Synchronize(); using var copy = acc.Allocate1D<float>(view.Length); copy.View.CopyFrom(view); return copy.GetAsArray1D().Max(x => Math.Abs((double)x)); }      // NaN never wins a Max of doubles, but it would show in the scores
                    double k = await Largest(kv.PackedKAsync(block, count)), v = await Largest(kv.PackedVAsync(block, count)); if (k > keys) (keys, keyBlock) = (k, block); if (v > values) (values, valueBlock) = (v, block);
                }
                Console.WriteLine($"  largest key {keys:G4} (block {keyBlock}), largest value {values:G4} (block {valueBlock}); fp16 holds up to 65,504: {(Math.Max(keys, values) > 65504 ? "CUT" : $"{65504 / Math.Max(keys, values):F0} times that")}");
                Console.WriteLine($"  fp32: {times.Order().ElementAt(times.Count / 2):F1} ms a token"); continue;
            }
            double kl = 0, worstKl = 0, far = 0; int other = 0, clear = 0; var each = new List<double>();
            for (int s = 0; s < rows.Count; s++)
            {
                double d = 0; for (int i = 0; i < rows[s].Length; i++) { double chance = Math.Exp(truth[s][i]); if (chance > 0) d += chance * (truth[s][i] - rows[s][i]); }
                kl += d; each.Add(d); worstKl = Math.Max(worstKl, d); var best = Enumerable.Range(0, truth[s].Length).OrderByDescending(i => truth[s][i]).Take(20).ToArray(); far = Math.Max(far, best.Max(i => Math.Abs(truth[s][i] - rows[s][i])));
                if (Array.IndexOf(rows[s], rows[s].Max()) != best[0]) { other++; if (truth[s][best[0]] - truth[s][best[1]] >= .1f) clear++; }
            }
            Console.WriteLine($"  {given,-8}: KL {kl / rows.Count:E2} on average, {each.Order().Take(each.Count - (each.Count + 99) / 100).DefaultIfEmpty().Average():E2} without the worst 1 %, {worstKl:E2} at most; largest difference among the best 20: {far:F4}; another token first in {other} of {rows.Count} ({clear} of them with a lead of 0.1 or more); {times.Order().ElementAt(times.Count / 2):F1} ms a token");
        }
        finally { if (SpawnDev.ILGPU.ML.Kernels.FusedDequantMatMul.RoundAll != 0) Console.WriteLine($"  {given} rounded " + string.Join(", ", SpawnDev.ILGPU.ML.Kernels.FusedDequantMatMul.RoundedInputs.Select(t => $"{t.Value} products of {t.Key}"))); SpawnDev.ILGPU.ML.Kernels.FusedDequantMatMul.RoundAll = 0; SpawnDev.ILGPU.ML.Kernels.FusedDequantMatMul.OneTokenIn8Bits = null; (SpawnDev.ILGPU.ML.Kernels.FusedDequantMatMul.PromptDots, SpawnDev.ILGPU.ML.Kernels.FusedDequantMatMul.PromptBytes) = (null, null); session.DisableGGUFDecode(); if (SpawnDev.ILGPU.ML.Kernels.FusedDequantMatMul.Int8ActGemv) Console.WriteLine("  act8 rounded besides single rows of Q4_K and Q6_K: " + string.Join(", ", SpawnDev.ILGPU.ML.Kernels.FusedDequantMatMul.RoundedInputs.Select(t => $"{t.Value} products of {t.Key}"))); SpawnDev.ILGPU.ML.Kernels.FusedDequantMatMul.Int8ActGemv = false; session.TokensAlike = false; }
    }
    return 0;
}

// One prefill pass of a GGUF from a path: the top log-probabilities of the last position in the format of tools/qwen4exp-ref/qwen4exp_ref.py, to compare the two.
//   dotnet run --project SpawnDev.ILGPU.ML.DemoConsole -c Release -- GGUFTOP <model.gguf> <id,id,...|text:...> [CUDA|CPU] [top=20]
if (args.Length >= 3 && args[0] == "GGUFTOP")
{
    using var ctx = MLContext.Create().ToContext();
    using Accelerator acc = args.Length > 3 && args[3].Equals("CPU", StringComparison.OrdinalIgnoreCase) ? MLContext.CreateCpuAccelerator(ctx) : ctx.CreateCudaAccelerator(0);
    int top = args.Length > 4 ? int.Parse(args[4]) : 20;
    var sw = System.Diagnostics.Stopwatch.StartNew();
    using var session = await InferenceSession.CreateFromGGUFFileAsync(acc, args[1]);
    var gguf = session.GgufModel!;
    var tok = SpawnDev.ILGPU.ML.Preprocessing.SentencePieceTokenizer.FromGGUF(gguf)!;
    var ids = args[2].StartsWith("text:") ? tok.Encode(args[2][5..]) : args[2].Split(',').Select(int.Parse).ToArray();
    Console.WriteLine($"# {acc.Name} ({acc.AcceleratorType}), load {sw.Elapsed.TotalSeconds:F1} s, ids {string.Join(",", ids)}");
    using var input = acc.Allocate1D(ids.Select(i => (float)i).ToArray());
    for (int pass = 0; pass < 2; pass++)   // the second pass without kernel compiles
    {
        sw.Restart();
        var o = await session.RunAsync(new Dictionary<string, Tensor> { ["input_ids"] = new Tensor(input.View, new[] { 1, ids.Length }, "input_ids") });
        var logits = o.TryGetValue("logits", out var l) ? l : o.Values.First();
        int vocab = logits.Shape[^1];
        using var row = acc.Allocate1D<float>(vocab);
        row.View.CopyFrom(logits.Data.SubView((ids.Length - 1L) * vocab, vocab));
        acc.Synchronize();
        var x = row.GetAsArray1D();
        Console.WriteLine($"# pass {pass}: {sw.Elapsed.TotalMilliseconds:F0} ms");
        if (pass == 0) continue;
        double max = x.Max(), z = Math.Log(x.Sum(v => Math.Exp(v - max))) + max;
        foreach (int i in Enumerable.Range(0, vocab).OrderByDescending(i => x[i]).Take(top)) Console.WriteLine($"{i}\t{x[i] - z:F5}\t{tok.Decode(new[] { i })}");
    }
    return 0;
}

// A GGUF model's KV-cache decode against llama.cpp's greedy tokens (tools/qwen4exp-ref/greedy_llama.py), teacher-forced: llama.cpp's tokens are fed, and at every
// position our top token and the log-probability of llama.cpp's token are compared. llama.cpp quantizes activations, so a small lead may flip; a clear one may not.
// Also: prefill and per-token times, and the card's peak memory in each phase (nvidia-smi, all processes, every 100 ms).
//   dotnet run --project SpawnDev.ILGPU.ML.DemoConsole -c Release -- GGUFFORCED <model.gguf> <greedy.json> [CUDA|CPU] [f32|bf16 = the K/V store] [self = also against one pass without the decode state]
//     [profile = where a decode step goes, instead of the comparison; with prefill = where the file's last prompt goes, or with text=<file>:<n> that text's first n tokens; and with moe = by the parts of
//     each MoE block, CUDA: what the device computes, waits for uploads, or waits for the host] [profile ab=<Class>.<Field> = a public static bool of the library, off against on, in turns]
//     [mtp=<n>: loads the model's MTP block and drafts up to n tokens at every token of the file's answers: how many are right by position, tokens a step for each draft length; record=<file.json>: the hits and
//      the chance the block gives each draft, for a simulation of when to stop]
//     [rounds=<sure>:<most>[:<tokens>] [sample=<temperature>:<top p>,...]: generation with the block's drafts against one token at a time, by the clock; bits=2,4,8 text=<file>:<n>: has a token in a check step of several the bits it has alone?]
//     [trace=<path prefix> texts=<file>,<file>,...:<n>: which experts the first n tokens of each text pick, <prefix><file name>.npy, tokens x blocks x experts, for the simulations of the expert pool. A file <name>.ids of GGUFANSWERS: its tokens, at most n]
//     [scores=1 with texts=: also the router's scores for all experts, <prefix><file name>-scores.npy, fp16, tokens x blocks x 256: 31 MB for 1,500 tokens]
//     [group=1,2,4 text=<file>:<n>: what a step of so many tokens costs; grow=<n> text=...: whether n decoded tokens take device memory]
//     [dump=<path prefix>: the logits after each prompt and after its last fed token as raw fp32, <prefix><case name>.prompt|last.f32, for a comparison over the whole vocabulary]
//     [trace=<path prefix>: of every decoded token the input of each MoE block, <prefix>moe-inputs.npy fp16 [tokens, blocks, n_embd], and its experts, <prefix>experts.npy int16 [tokens, blocks, k];
//      and the experts of the prompts' tokens, <prefix>prompt-experts.npy, the same shape, all prompts one after another; a prompt or a last part of ONE token counts as decoded]
//     [chunk=<tokens>: a longer prompt runs in parts of that many; without it as the library chooses]
//     [cache=<MB> of device memory for the experts of a mixture-of-experts model; without it the library chooses]
if (args.Length >= 3 && args[0] == "GGUFFORCED")
{
    using var ctx = (args.Contains("moe") ? MLContext.Create().Profiling() : MLContext.Create()).ToContext();
    string backend = args.Length > 3 ? args[3].ToUpperInvariant() : "CUDA"; bool cuda = backend != "CPU";      // CUDA, OPENCL or CPU; the card's memory by nvidia-smi either way
    using Accelerator acc = backend == "OPENCL" ? ctx.Devices.First(d => d.AcceleratorType == AcceleratorType.OpenCL).CreateAccelerator(ctx) : cuda ? ctx.CreateCudaAccelerator(0) : MLContext.CreateCpuAccelerator(ctx);
    var precision = (args.Length > 4 ? args[4] : "") switch { "bf16" => SpawnDev.ILGPU.ML.Kernels.KVCachePrecision.BF16, "q8" => SpawnDev.ILGPU.ML.Kernels.KVCachePrecision.Q8, "f16" => SpawnDev.ILGPU.ML.Kernels.KVCachePrecision.F16, _ => SpawnDev.ILGPU.ML.Kernels.KVCachePrecision.F32 };
    bool self = args.Contains("self");
    // logits of the last position only, as the chat consumers do: for every position they are 1 GB per 1,000 tokens with a 248,320-token vocabulary
    // (measured, 1,000 tokens: 2.7 GB of card memory for a prefill against 0.4 GB); the one-pass comparison (self) needs them all
    long? expertBytes = args.FirstOrDefault(a => a.StartsWith("cache=")) is string cache ? long.Parse(cache[6..]) << 20 : null;
    int peak = 0;
    System.Diagnostics.Process? smi = null;
    if (cuda)
        try
        {
            smi = System.Diagnostics.Process.Start(new System.Diagnostics.ProcessStartInfo("nvidia-smi", "--query-gpu=memory.used --format=csv,noheader,nounits -lms 100") { RedirectStandardOutput = true, UseShellExecute = false })!;
            smi.OutputDataReceived += (_, e) => { if (int.TryParse(e.Data?.Trim(), out var mb)) { int p; while (mb > (p = Volatile.Read(ref peak)) && Interlocked.CompareExchange(ref peak, mb, p) != p) { } } };
            smi.BeginOutputReadLine();
        }
        catch (System.ComponentModel.Win32Exception) { smi = null; }   // no nvidia-smi: no memory figures
    async Task<string> Peak() { if (smi == null) return "?"; await Task.Delay(250); return $"{Interlocked.Exchange(ref peak, 0):N0} MB"; }
    try
    {
        Console.WriteLine($"# {acc.Name} ({acc.AcceleratorType}), K/V {precision}, card memory before the load {await Peak()}");
        var sw = System.Diagnostics.Stopwatch.StartNew();
        int longest = JsonDocument.Parse(File.ReadAllText(args[2])).RootElement.EnumerateArray().Max(e => e.GetProperty("prompt").GetArrayLength() + e.GetProperty("tokens").GetArrayLength());
        string? text = args.FirstOrDefault(a => a.StartsWith("text="))?[5..]; int textTokens = text == null ? 0 : int.Parse(text[(text.LastIndexOf(':') + 1)..]);
        if (args.FirstOrDefault(a => a.StartsWith("texts=")) is string several) textTokens = Math.Max(textTokens, int.Parse(several[(several.LastIndexOf(':') + 1)..]));
        int context = Math.Max(1024, (Math.Max(longest, textTokens) + 1023) / 1024 * 1024);
        // passes=<n>: a looped model with another number of passes than its file says
        SpawnDev.ILGPU.ML.GGUF.GGUFModel? header = null; using var stream = args.FirstOrDefault(a => a.StartsWith("passes=")) is null ? null : File.OpenRead(args[1]);
        if (stream != null) { header = await SpawnDev.ILGPU.ML.GGUF.GGUFParser.ParseHeaderAsync(stream); header.Passes = int.Parse(args.First(a => a.StartsWith("passes="))[7..]); stream.Position = 0; }
        using var session = stream != null ? await InferenceSession.CreateFromGGUFStreamAsync(acc, stream, parsedHeader: header, lastPositionLogits: !self, contextTokens: context, kvPrecision: precision)
            : await InferenceSession.CreateFromGGUFFileAsync(acc, args[1], expertCacheBytes: expertBytes, lastPositionLogits: !self, contextTokens: context, kvPrecision: precision, withMtp: args.Any(a => a.StartsWith("mtp=") || a.StartsWith("rounds=") || a.StartsWith("bits=") || a.StartsWith("sample=")));
        if (args.FirstOrDefault(a => a.StartsWith("chunk=")) is string parts) session.PromptChunk = int.Parse(parts[6..]);
        long hits = 0, misses = 0, sent = 0, sentUsed = 0, uploaded = 0;
        string Experts()   // hits and misses since the last call
        {
            if (session.Experts is not { } e) return "";
            var t = $", experts {e.Hits - hits:N0} hits {e.Misses - misses:N0} misses, {e.SentAhead - sent:N0} sent ahead {e.SentAheadUsed - sentUsed:N0} of them used, {(e.UploadedBytes - uploaded) / 1e9:F1} GB uploaded";
            hits = e.Hits; misses = e.Misses; sent = e.SentAhead; sentUsed = e.SentAheadUsed; uploaded = e.UploadedBytes;
            return t;
        }
        Console.WriteLine($"# load {sw.Elapsed.TotalSeconds:F1} s, peak {await Peak()}");
        var gguf = session.GgufModel!;
        var (kvHeads, headDims) = SpawnDev.ILGPU.ML.GGUF.GGUFGraphBuilder.GetKvCacheGeometry(gguf);
        using var kv = new SpawnDev.ILGPU.ML.Kernels.GGUFDecodeKVCache(acc, kvHeads, headDims, maxSeqLen: context, precision: precision);
        session.EnableGGUFDecode(kv);
        session.OutputsLiveUntilNextRun = true;   // a run's logits go back to the pool with the next run; without it every step keeps 1 MB of the card
        var tok = SpawnDev.ILGPU.ML.Preprocessing.SentencePieceTokenizer.FromGGUF(gguf)!;
        long ranAt = 0, waitedAt = 0;   // when the last step's run returned, and when the device was done with it
        async Task<float[]> Step(int[] ids)
        {
            using var input = acc.Allocate1D(ids.Select(i => (float)i).ToArray());
            var o = await session.RunDecodeStepAsync(new Dictionary<string, Tensor> { ["input_ids"] = new Tensor(input.View, new[] { 1, ids.Length }, "input_ids") });
            ranAt = System.Diagnostics.Stopwatch.GetTimestamp();
            var logits = o.TryGetValue("logits", out var l) ? l : o.Values.First();
            int vocab = logits.Shape[^1], rows = logits.ElementCount / vocab;   // a decode-mode run may return only the last row
            using var last = acc.Allocate1D<float>(vocab);
            last.View.CopyFrom(logits.Data.SubView((rows - 1L) * vocab, vocab));
            acc.Synchronize();
            waitedAt = System.Diagnostics.Stopwatch.GetTimestamp();
            return last.GetAsArray1D();
        }
        if (args.FirstOrDefault(a => a.StartsWith("bits="))?[5..] is string sizesText)   // has a token in a check step of several the bits it has in a step of its own? bits=2,4,8 text=<file>:<n>
        {
            var ids = tok.Encode(File.ReadAllText(text![..text!.LastIndexOf(':')]))[..textTokens]; const int prefix = 100;
            async Task<(float[] Logits, float[] Residual)> Run(int[] t, bool check)
            {
                using var input = acc.Allocate1D(t.Select(i => (float)i).ToArray()); var x = new Tensor(input.View, new[] { 1, t.Length }, "input_ids");
                var o = check ? await session.RunCheckStepAsync(x) : await session.RunDecodeStepAsync(new() { ["input_ids"] = x });
                float[] Host(Tensor y) { using var r = acc.Allocate1D<float>(y.ElementCount); r.View.CopyFrom(y.Data.SubView(0, y.ElementCount)); return r.GetAsArray1D(); }
                return (Host(o["logits"]), Host(o[session.TrunkResidualName!]));
            }
            var alone = new List<(float[] Logits, float[] Residual)>();
            session.ResetGGUFDecode(); await Run(ids[..prefix], false); for (int i = prefix; i < ids.Length; i++) alone.Add(await Run(new[] { ids[i] }, false));
            foreach (int m in sizesText.Split(',').Select(int.Parse))
            {
                session.ResetGGUFDecode(); await Run(ids[..prefix], false); int rows = 0, sameL = 0, sameH = 0; double apart = 0;
                for (int at = prefix; at + m <= ids.Length; at += m)
                {
                    var (l, h) = await Run(ids[at..(at + m)], true); int vocab = l.Length / m, wide = h.Length / m;
                    for (int r = 0; r < m; r++, rows++)
                    {
                        var (al, ah) = alone[at - prefix + r];
                        bool Same(ReadOnlySpan<float> a, ReadOnlySpan<float> b) => System.Runtime.InteropServices.MemoryMarshal.AsBytes(a).SequenceEqual(System.Runtime.InteropServices.MemoryMarshal.AsBytes(b));
                        if (Same(l.AsSpan(r * vocab, vocab), al)) sameL++; if (Same(h.AsSpan(r * wide, wide), ah)) sameH++;
                        for (int v = 0; v < vocab; v++) apart = Math.Max(apart, Math.Abs(l[r * vocab + v] - al[v]));
                    }
                }
                Console.WriteLine($"{m} tokens a step: {sameH} of {rows} rows have the residual's bits, {sameL} the logits' bits; largest logit difference {apart:E1}");
            }
            if (!args.Any(a => a.StartsWith("rounds="))) return 0;
        }
        if (args.FirstOrDefault(a => a.StartsWith("rounds="))?[7..] is string how)   // generation with the MTP block's drafts against one token at a time, by the clock: rounds=<sure>:<most>[:<tokens>]
        {
            var h = how.Split(':'); double sure = double.Parse(h[0], System.Globalization.CultureInfo.InvariantCulture); int most = int.Parse(h[1]), count = h.Length > 2 ? int.Parse(h[2]) : 160; double plainAll = 0, draftAll = 0; using var finder = new SpawnDev.ILGPU.ML.Kernels.TopChance(acc);
            var cases = JsonDocument.Parse(File.ReadAllText(args[2])).RootElement.EnumerateArray().Select(c => (Name: c.GetProperty("name").GetString(), Prompt: c.GetProperty("prompt").EnumerateArray().Select(v => v.GetInt32()).ToArray())).ToArray();
            // sample=<temperature>:<top p>[,...]: tokens drawn on the card, the same random numbers with and without drafts
            using var sampler = new SpawnDev.ILGPU.ML.Kernels.DeviceSampler(acc); int noCandidate = 0;
            foreach (var setting in (args.FirstOrDefault(a => a.StartsWith("sample="))?[7..] ?? "").Split(','))
            {
            float[]? draw = setting == "" ? null : setting.Split(':').Select(v => float.Parse(v, System.Globalization.CultureInfo.InvariantCulture)).ToArray(); plainAll = draftAll = 0; var random = new Random(1);
            async Task<int> Choose(ArrayView1D<float, Stride1D.Dense> row, int vocab)
            {
                if (draw == null) return (await finder.TopAsync(row, 1, vocab))[0].Index;
                double u = random.NextDouble();
                sampler.Stage(SpawnDev.ILGPU.ML.Kernels.DeviceSampler.Strategy.TopP, draw[0], draw[1], 0, u, Array.Empty<int>(), 1f);
                int token = await sampler.SampleAsync(row, vocab); if (token >= 0) return token;
                noCandidate++; using var r = acc.Allocate1D<float>(vocab); r.View.CopyFrom(row.SubView(0, vocab));
                return SpawnDev.ILGPU.ML.Preprocessing.TextGenerationSampler.TopP(r.GetAsArray1D(), draw[1], draw[0], new Random((int)(u * int.MaxValue)));
            }
            if (draw != null) Console.WriteLine($"temperature {draw[0]}, top p {draw[1]}:");
            for (int round = 0; round < 2; round++)      // the first compiles
                foreach (var (name, prompt) in round == 0 ? cases[..1] : cases)
                {
                    var plain = new List<int>(); var drafted = new List<int>(); double plainMs = 0, draftMs = 0; InferenceSession.MtpRounds? rounds = null; long m0 = 0, m1 = 0;
                    foreach (bool with in round == 0 || Array.FindIndex(cases, c => c.Name == name) % 2 == 0 ? new[] { false, true } : new[] { true, false })      // in turns: the second finds the text's experts on the card
                    {
                        session.ResetGGUFDecode(); long before = session.Experts?.Misses ?? 0; random = new Random(name!.Length + 100);
                        if (with)
                        {
                            rounds = new InferenceSession.MtpRounds(session) { Sure = sure, Most = most, Choose = draw == null ? null : Choose };
                            drafted.Add(await rounds.StartAsync(prompt)); sw.Restart();
                            while (drafted.Count < count) drafted.AddRange(await rounds.NextAsync());
                            draftMs = sw.Elapsed.TotalMilliseconds / (drafted.Count - 1); m1 = (session.Experts?.Misses ?? 0) - before;
                        }
                        else
                        {
                            async Task<int> Greedy(int[] t)      // the best token found on the card, as the rounds do it: reading a row of logits takes 1-2 ms
                            {
                                using var ids = acc.Allocate1D(t.Select(i => (float)i).ToArray());
                                var l = (await session.RunDecodeStepAsync(new() { ["input_ids"] = new Tensor(ids.View, new[] { 1, t.Length }, "input_ids") }))["logits"]; int vocab = l.Shape[^1];
                                return await Choose(l.Data.SubView(l.ElementCount - vocab, vocab), vocab);
                            }
                            plain.Add(await Greedy(prompt)); sw.Restart(); double end = 0;
                            while (plain.Count < count) { plain.Add(await Greedy(new[] { plain[^1] })); end = sw.Elapsed.TotalMilliseconds; }
                            plainMs = end / (plain.Count - 1); m0 = (session.Experts?.Misses ?? 0) - before;
                        }
                    }
                    if (round == 0) continue;
                    int same = 0; while (same < count && plain[same] == drafted[same]) same++;
                    plainAll += plainMs; draftAll += draftMs;
                    Console.WriteLine($"{name}: one at a time {plainMs:F1} ms a token, with drafts {draftMs:F1} ({plainMs / draftMs:F2}x); {rounds!.Steps} steps for {drafted.Count} tokens, {rounds.Right} of {rounds.Drafted} drafts right; misses {m0:N0} / {m1:N0}; "
                        + $"a step: first draft {rounds.FirstDraftMs / rounds.Steps:F1} ms, more {rounds.MoreDraftsMs / rounds.Steps:F1}, check {rounds.CheckMs / rounds.Steps:F1}, reading it {rounds.ReadCheckMs / rounds.Steps:F1}, taking back {rounds.TakeBackMs / rounds.Steps:F1}; "
                        + (same == count ? "the same tokens" : $"the same tokens up to {same}: {JsonSerializer.Serialize(tok.Decode(plain.Skip(same).Take(4).ToArray()))} / {JsonSerializer.Serialize(tok.Decode(drafted.Skip(same).Take(4).ToArray()))}"));
                }
            Console.WriteLine($"mean: {plainAll / cases.Length:F1} / {draftAll / cases.Length:F1} ms a token" + (noCandidate > 0 ? $"; {noCandidate} draws on the host" : ""));
            }
            return 0;
        }
        if (args.FirstOrDefault(a => a.StartsWith("mtp="))?[4..] is string drafts)   // how many of the MTP block's drafts are right: at every token of the file's answers the block drafts up to <mtp=n> tokens
        {
            if (!session.HasMtp) throw new NotSupportedException("the model has no MTP block");
            int n = int.Parse(drafts), vocab = 0; double sure = 0;
            int Top(Tensor t) { using var r = acc.Allocate1D<float>(vocab = t.Shape[^1]); r.View.CopyFrom(t.Data.SubView(t.ElementCount - vocab, vocab)); var l = r.GetAsArray1D(); int b = 0; for (int v = 1; v < l.Length; v++) if (l[v] > l[b]) b = v; double z = 0; foreach (float v in l) z += Math.Exp(v - l[b]); sure = 1 / z; return b; }
            var recorded = new List<object>();
            async Task<Tensor> Feed(int[] ids) { using var input = acc.Allocate1D(ids.Select(i => (float)i).ToArray()); return (await session.RunDecodeStepAsync(new Dictionary<string, Tensor> { ["input_ids"] = new Tensor(input.View, new[] { 1, ids.Length }, "input_ids") }))[session.TrunkResidualName!]; }
            foreach (var c in JsonDocument.Parse(File.ReadAllText(args[2])).RootElement.EnumerateArray())
            {
                int[] prompt = c.GetProperty("prompt").EnumerateArray().Select(v => v.GetInt32()).ToArray(), tokens = c.GetProperty("tokens").EnumerateArray().Select(v => v.GetInt32()).ToArray();
                session.ResetGGUFDecode();
                var h = await Feed(prompt); int wide = h.Shape[^1], at = prompt.Length;
                using var last = acc.Allocate1D<float>(wide); last.View.CopyFrom(h.Data.SubView((at - 1L) * wide, wide));
                using (var shifted = acc.Allocate1D<float>((long)at * wide)) using (var ids = acc.Allocate1D(prompt.Select(i => (float)i).ToArray()))
                {
                    shifted.View.SubView(0, wide).MemSetToZero(); if (at > 1) shifted.View.SubView(wide, (at - 1L) * wide).CopyFrom(h.Data.SubView(0, (at - 1L) * wide));
                    await session.RunMtpAsync(new Tensor(ids.View, new[] { 1, at }, "input_ids"), new Tensor(shifted.View, new[] { 1, at, wide }, "h"), 0);
                }
                var right = new int[tokens.Length - 1]; var chances = right.Select(_ => new List<double>()).ToArray(); var draftMs = new List<double>();
                for (int i = 0; i + 1 < tokens.Length; i++)
                {
                    sw.Restart(); int next = tokens[i]; Tensor from = new(last.View, new[] { 1, 1, wide }, "h"); bool good = true;
                    for (int k = 0; k < n && i + k + 1 < tokens.Length; k++)
                    {
                        using var one = acc.Allocate1D(new[] { (float)next });
                        var (l, own) = await session.RunMtpAsync(new Tensor(one.View, new[] { 1, 1 }, "input_ids"), from, at + i + k);
                        if (k == 0) session.KeepMtp();
                        next = Top(l); from = own; chances[i].Add(Math.Round(sure, 4));
                        if (good && next == tokens[i + k + 1]) right[i]++; else good = false;
                    }
                    session.TakeBackMtp(); draftMs.Add(sw.Elapsed.TotalMilliseconds / n);
                    last.View.CopyFrom((await Feed(new[] { tokens[i] })).Data.SubView(0, wide));
                }
                string line = "";
                for (int m = 1; m <= n; m++)
                {
                    int steps = 0; for (int i = 0; i < right.Length; i += 1 + Math.Min(m, right[i])) steps++;
                    line += $"  {m}: {right.Count(r => r >= m) / (double)right.Length:P0}, {right.Length / (double)steps:F2} tokens a step;";
                }
                recorded.Add(new { name = c.GetProperty("name").GetString(), right, chances });
                if (args.FirstOrDefault(a => a.StartsWith("record=")) is string record) File.WriteAllText(record[7..], JsonSerializer.Serialize(recorded));   // for a simulation of when to stop drafting
                Console.WriteLine($"{c.GetProperty("name").GetString()}: drafts right up to position{line} a draft {draftMs.Skip(3).Order().ElementAt(draftMs.Count / 2 - 2):F1} ms");
            }
            return 0;
        }
        if (args.FirstOrDefault(a => a.StartsWith("grow="))?[5..] is string grow)   // does a long chat take more and more device memory? so many decoded tokens of the text, one at a time
        {
            var ids = tok.Encode(File.ReadAllText(text![..text!.LastIndexOf(':')]))[..textTokens]; int prefix = 100, count = int.Parse(grow);
            await Step(ids[..prefix]); acc.TryGetFreeMemory(out long start);
            for (int i = 0; i < count; i++)
            {
                sw.Restart(); await Step(new[] { ids[prefix + i] });
                if ((i + 1) % 100 != 0) continue;
                acc.TryGetFreeMemory(out long free);
                Console.WriteLine($"  after {i + 1,5} tokens: {(start - free) / 1048576.0,7:F1} MB more than after the prompt, {sw.Elapsed.TotalMilliseconds:F1} ms the last token");
            }
            return 0;
        }
        if (args.FirstOrDefault(a => a.StartsWith("group="))?[6..] is string groups)   // what a step with several tokens costs (speculative decoding): the text's tokens in groups of each size in turn, no token twice
        {
            var sizes = groups.Split(',').Select(int.Parse).ToArray(); const int prefix = 400, share = 24;
            var ids = tok.Encode(File.ReadAllText(text![..text!.LastIndexOf(':')]))[..textTokens];
            session.ResetGGUFDecode(); await Step(ids[..prefix]); Experts();
            var ms = sizes.ToDictionary(m => m, _ => new List<double>()); var missed = sizes.ToDictionary(m => m, _ => 0L); int at = prefix; Dictionary<int, List<double>> first = sizes.ToDictionary(m => m, _ => new List<double>()), second = sizes.ToDictionary(m => m, _ => new List<double>());
            var why = new Dictionary<(int M, int Which), List<(double Ms, long Misses, int Allocs, double AllocMs, int Gcs)>>();      // the first, the second and the later steps of a size
            for (int round = 0; at + sizes.Length * share <= ids.Length; round++)
            {
                if (round > 1)
                {
                    acc.TryGetFreeMemory(out long free);
                    Console.WriteLine($"  round {round - 1}, up to token {at,5}: ms a step {string.Join(" / ", sizes.Select(m => ms[m].TakeLast(share / m).Average().ToString("F0")))}; {free >> 20} MB free on the card, {GC.CollectionCount(2)} full collections, {GC.GetTotalPauseDuration().TotalMilliseconds:F0} ms of pauses");
                }
                foreach (int m in sizes)
                    for (int done = 0; done + m <= share; done += m, at += m)
                    {
                        long before = session.Experts?.Misses ?? 0; int allocs = BufferPool.TotalDeviceAllocations; double allocMs = BufferPool.TotalDeviceAllocationMs; int gcs = GC.CollectionCount(0);
                        sw.Restart(); await Step(ids[at..(at + m)]);
                        if (round == 0) continue;                       // compiles
                        int which = Math.Min(done / m, 2); if (!why.TryGetValue((m, which), out var w)) why[(m, which)] = w = new();
                        w.Add((sw.Elapsed.TotalMilliseconds, (session.Experts?.Misses ?? 0) - before, BufferPool.TotalDeviceAllocations - allocs, BufferPool.TotalDeviceAllocationMs - allocMs, GC.CollectionCount(0) - gcs));
                        if (done == 0) first[m].Add(sw.Elapsed.TotalMilliseconds); else if (done == m) second[m].Add(sw.Elapsed.TotalMilliseconds);
                        ms[m].Add(sw.Elapsed.TotalMilliseconds); missed[m] += (session.Experts?.Misses ?? 0) - before;
                    }
            }
            foreach (int m in sizes)
            {
                var t = ms[m].Order().ToArray();
                Console.WriteLine($"{m} tokens a step: {t.Length,4} steps, median {t[t.Length / 2],6:F1} ms, mean {t.Average(),6:F1} ms = {t.Average() / m,5:F1} a token, {missed[m] / (double)t.Length,6:F1} misses a step; right after a step of another size {first[m].Average():F0} ms, the one after it {second[m].Average():F0}");
            }
            foreach (int m in sizes)
                Console.WriteLine($"  {m} tokens: " + string.Join(" | ", why.Where(e => e.Key.M == m).OrderBy(e => e.Key.Which).Select(e => $"{(e.Key.Which == 0 ? "first" : e.Key.Which == 1 ? "second" : "later")} {e.Value.Average(v => v.Ms):F1} ms, {e.Value.Average(v => v.Misses):F0} misses, "
                    + $"{e.Value.Average(v => v.Allocs):F1} new buffers in {e.Value.Average(v => v.AllocMs):F1} ms, {e.Value.Average(v => v.Gcs):F1} GCs")));
            return 0;
        }
        if (args.Contains("profile"))   // where a decode step goes: by op type, by block, and the nodes outside the blocks (what does not grow with the block count)
        {
            bool prefill = args.Contains("prefill");   // the prompt of the file's last entry, from an empty state every time, instead of one token
            var cases = JsonDocument.Parse(File.ReadAllText(args[2])).RootElement;
            var c = cases[prefill ? cases.GetArrayLength() - 1 : 0];
            var promptIds = c.GetProperty("prompt").EnumerateArray().Select(v => v.GetInt32()).ToArray();
            if (text != null)
            {
                promptIds = tok.Encode(File.ReadAllText(text[..text.LastIndexOf(':')])).Take(textTokens).ToArray();
                if (promptIds.Length < textTokens) throw new ArgumentException($"{text}: the text has {promptIds.Length} tokens");
            }
            var feed = new Queue<int>(c.GetProperty("tokens").EnumerateArray().Select(v => v.GetInt32()));
            int Next() { int t = feed.Dequeue(); feed.Enqueue(t); return t; }
            int width = args.FirstOrDefault(a => a.StartsWith("step="))?[5..] is string w ? int.Parse(w) : 1;   // tokens a decode step
            Task<float[]> One() { if (!prefill) return Step(Enumerable.Range(0, width).Select(_ => Next()).ToArray()); session.ResetGGUFDecode(); return Step(promptIds); }
            int few = prefill ? 5 : 20;
            await Step(promptIds);
            for (int i = 0; i < few / 2; i++) await One();
            async Task<double> Median(int n)
            {
                var ms = new List<double>();
                for (int i = 0; i < n; i++) { sw.Restart(); await One(); ms.Add(sw.Elapsed.TotalMilliseconds); }
                return ms.Order().ElementAt(n / 2);
            }
            Experts();
            Console.WriteLine($"{(prefill ? $"prefill of {promptIds.Length} tokens" : "decode steps")}, baseline: median of {few} {await Median(few):F1} ms{Experts()}");
            if (args.FirstOrDefault(a => a.StartsWith("ab=")) is string ab)   // one switch on and off in turns inside one process: separate runs differ by more than a kernel saves
            {
                var flag = typeof(InferenceSession).Assembly.GetTypes().Where(t => t.Name == ab[3..].Split('.')[0]).Select(t => t.GetField(ab[3..].Split('.')[1])).FirstOrDefault(f => f is { IsStatic: true } && f.FieldType == typeof(bool))
                    ?? throw new ArgumentException($"{ab}: no public static bool of that name (ab=<Class>.<Field>)");
                for (int round = 0; round < 3; round++)
                {
                    var t = new[] { new List<double>(), new List<double>() };
                    for (int i = 0; i < (prefill ? 24 : 300); i++)
                    {
                        int on = (i >> 1) & 1;   // pairs of steps: the second of each pair is measured, so a switch never lands inside a measurement
                        flag.SetValue(null, on == 1);
                        long a0 = System.Diagnostics.Stopwatch.GetTimestamp(); await One();
                        if ((i & 1) == 1) t[on].Add(System.Diagnostics.Stopwatch.GetElapsedTime(a0, waitedAt).TotalMilliseconds);
                    }
                    string Q(List<double> l) { var q = l.Order().ToArray(); return $"median {q[q.Length / 2]:F3} ms, quartiles {q[q.Length / 4]:F3} - {q[q.Length * 3 / 4]:F3}"; }
                    Console.WriteLine($"round {round}: off {Q(t[0])};  on {Q(t[1])}");
                }
                return 0;
            }
            if (args.Contains("moe") && prefill && cuda)
            {
                var store = session.Experts ?? throw new ArgumentException("moe: this model has no expert store");
                for (int run = 0; run < 3; run++)
                {
                    var marks = new List<(string Name, int Block, long Host, ProfilingMarker At)>();
                    void Mark(string name, int block) => marks.Add((name, block, System.Diagnostics.Stopwatch.GetTimestamp(), acc.DefaultStream.AddProfilingMarker()));
                    Experts();
                    SpawnDev.ILGPU.ML.Kernels.ExpertStore.Mark = Mark;
                    Mark("start", -1);
                    try { await One(); Mark("end", -1); } finally { SpawnDev.ILGPU.ML.Kernels.ExpertStore.Mark = null; }
                    // what lies between a point and the next one, on the device and on the host
                    string What(int i) => marks[i].Name switch
                    {
                        "start" or "done" => "other layers launched", "read" => "waiting for the routing", "routed" => "the host plans the batches", "batch" => "uploads launched", "send" => "uploads sent ahead",
                        "wait" => store.IsPageLocked(marks[i].Block) ? "the device waits, page-locked block" : "the device waits, pageable block", _ => "experts launched",
                    };
                    var sums = new Dictionary<string, (double Device, double Host, int Count)>();
                    for (int i = 0; i + 1 < marks.Count; i++)
                    {
                        var (d, h, n) = sums.GetValueOrDefault(What(i));
                        sums[What(i)] = (d + marks[i + 1].At.MeasureFrom(marks[i].At).TotalMilliseconds, h + System.Diagnostics.Stopwatch.GetElapsedTime(marks[i].Host, marks[i + 1].Host).TotalMilliseconds, n + 1);
                    }
                    Console.WriteLine($"\n=== prompt of {promptIds.Length} tokens, {marks[^1].At.MeasureFrom(marks[0].At).TotalSeconds:F2} s; {store.Slots} slots{Experts()}");
                    foreach (var (what, (d, h, n)) in sums.OrderByDescending(s => s.Value.Device)) Console.WriteLine($"  {what,-36} device {d,8:F0} ms   host {h,8:F0} ms   n={n}");
                    foreach (var m in marks) m.At.Dispose();
                }
                return 0;
            }
            foreach (bool sync in new[] { false, true })
            {
                var perNode = new Dictionary<string, List<double>>(); var marks = new Dictionary<string, List<double>>(); var step = new List<double>();
                SpawnDev.ILGPU.ML.Graph.GraphExecutor.PerOpSync = sync;
                for (int i = 0; i < (prefill ? 3 : 9); i++)
                {
                    SpawnDev.ILGPU.ML.Graph.GraphExecutor.CapturedNodeTimingsMs = new(); SpawnDev.ILGPU.ML.Graph.GraphExecutor.CapturedNodeEnds = new();
                    long from = System.Diagnostics.Stopwatch.GetTimestamp();
                    sw.Restart(); await One(); step.Add(sw.Elapsed.TotalMilliseconds);
                    foreach (var (k, ms) in SpawnDev.ILGPU.ML.Graph.GraphExecutor.CapturedNodeTimingsMs!) (perNode.TryGetValue(k, out var l) ? l : perNode[k] = new()).Add(ms);
                    // the step cut at the nodes that wait for the device by themselves (MoE's routing readback): the real time of each stretch
                    void Mark(string name, double ms) => (marks.TryGetValue(name, out var l) ? l : marks[name] = new()).Add(ms);
                    foreach (var (k, at) in SpawnDev.ILGPU.ML.Graph.GraphExecutor.CapturedNodeEnds!.Where(k => k.Key.Contains("_MoE_")).OrderBy(k => k.Value))
                    { Mark("to the end of " + k, System.Diagnostics.Stopwatch.GetElapsedTime(from, at).TotalMilliseconds); from = at; }
                    long end = System.Diagnostics.Stopwatch.GetTimestamp();
                    foreach (var (name, at) in new[] { ("last node launched", SpawnDev.ILGPU.ML.Graph.GraphExecutor.CapturedNodeEnds!.Values.Max()), ("run returned", ranAt), ("device done", waitedAt), ("logits on the host (this tool's copy)", end) })
                    { Mark(name, System.Diagnostics.Stopwatch.GetElapsedTime(from, at).TotalMilliseconds); from = at; }
                }
                SpawnDev.ILGPU.ML.Graph.GraphExecutor.CapturedNodeTimingsMs = null; SpawnDev.ILGPU.ML.Graph.GraphExecutor.CapturedNodeEnds = null; SpawnDev.ILGPU.ML.Graph.GraphExecutor.PerOpSync = false;
                var node = perNode.ToDictionary(k => k.Key, k => k.Value.Order().ElementAt(k.Value.Count / 2));
                double sum = node.Values.Sum();
                string Op(string k) => k.Split('_', 3) is { Length: >= 2 } a ? a[1] : k;
                string Block(string k) => System.Text.RegularExpressions.Regex.Match(k, @"bl(?:k[._]|ock_)(\d+)") is { Success: true } m ? "block " + m.Groups[1].Value : "outside";
                Console.WriteLine($"\n=== {(sync ? "a wait after every node: device time per node, waits included" : "host time per node, no waits")}: step {step.Order().ElementAt(step.Count / 2):F1} ms, {node.Count} nodes {sum:F2} ms (medians of {step.Count}){Experts()}");
                foreach (var g in node.GroupBy(k => Op(k.Key)).OrderByDescending(g => g.Sum(k => k.Value)))
                    Console.WriteLine($"  {g.Key,-22} {g.Sum(k => k.Value),7:F2} ms  n={g.Count(),3}  {100 * g.Sum(k => k.Value) / sum,5:F1} %   by block: {string.Join("  ", g.GroupBy(k => Block(k.Key)).OrderBy(b => b.Key).Select(b => $"{b.Key} {b.Sum(k => k.Value):F2}"))}");
                Console.WriteLine("  sums: " + string.Join(", ", node.GroupBy(k => Block(k.Key)).OrderBy(b => b.Key).Select(b => $"{b.Key} {b.Sum(k => k.Value):F2} ms in {b.Count()} nodes")));
                Console.WriteLine("  outside the blocks: " + string.Join(", ", node.Where(k => Block(k.Key) == "outside").OrderByDescending(k => k.Value).Select(k => $"{k.Key} {k.Value:F2}")));
                if (!sync) Console.WriteLine("  timeline: " + string.Join(", ", marks.Select(m => $"{m.Key} {m.Value.Order().ElementAt(m.Value.Count / 2):F2} ms")));
                Console.WriteLine("  ten largest: " + string.Join(", ", node.OrderByDescending(k => k.Value).Take(10).Select(k => $"{k.Key} {k.Value:F2}")));
            }
            Console.WriteLine($"\nbaseline again: median of {few} {await Median(few):F1} ms{Experts()}");
            return 0;
        }
        string? trace = args.FirstOrDefault(a => a.StartsWith("trace="))?[6..]; var moeInputs = new List<System.Half[]>(); var moeExperts = new List<short[]>();
        var promptRuns = new Dictionary<string, List<short[]>>();   // by block (its router's name), one row a token: the parts of a long prompt take turns, but each block sees them in order
        if (trace != null)
            SpawnDev.ILGPU.ML.Operators.MoEOperator.Trace = (router, x, rows, n, experts) =>
            {
                if (rows != 1)
                {
                    if (!promptRuns.TryGetValue(router, out var own)) promptRuns[router] = own = new();
                    int k = experts.Length / rows;
                    for (int t = 0; t < rows; t++) own.Add(System.Array.ConvertAll(experts[(t * k)..((t + 1) * k)], e => (short)e));
                    return;
                }
                var host = new float[n]; x.SubView(0, n).CopyToCPU(host);
                moeInputs.Add(System.Array.ConvertAll(host, v => (System.Half)v)); moeExperts.Add(System.Array.ConvertAll(experts, e => (short)e));
            };
        void Npy<T>(string path, string type, List<T[]> rows, int blocks) where T : unmanaged
        {
            using var f = File.Create(path);
            string head = $"{{'descr': '{type}', 'fortran_order': False, 'shape': ({rows.Count / blocks}, {blocks}, {rows[0].Length}), }}";
            head = head.PadRight((10 + head.Length + 1 + 63) / 64 * 64 - 11) + "\n";
            f.Write(new byte[] { 0x93, (byte)'N', (byte)'U', (byte)'M', (byte)'P', (byte)'Y', 1, 0, (byte)(head.Length & 255), (byte)(head.Length >> 8) }); f.Write(System.Text.Encoding.ASCII.GetBytes(head));
            foreach (var r in rows) f.Write(System.Runtime.InteropServices.MemoryMarshal.AsBytes<T>(r));
        }
        if (trace != null && args.FirstOrDefault(a => a.StartsWith("texts="))?[6..] is string texts)      // the experts of whole texts, each read as one prompt of its own: a token picks the same ones as when it is decoded
        {
            int atMost = int.Parse(texts[(texts.LastIndexOf(':') + 1)..]); var files = texts[..texts.LastIndexOf(':')].Split(',');
            var scores = new Dictionary<string, List<System.Half[]>>(); bool withScores = args.Contains("scores=1");
            if (withScores) SpawnDev.ILGPU.ML.Operators.MoEOperator.TraceScores = (router, all) =>
            {
                if (!scores.TryGetValue(router, out var own)) scores[router] = own = new(); const int Wide = 256;
                for (int t = 0; t < all.Length / Wide; t++) own.Add(System.Array.ConvertAll(all[(t * Wide)..((t + 1) * Wide)], v => (System.Half)v));
            };
            foreach (var file in files)
            {
                scores.Clear(); var ids = file.EndsWith(".ids") ? File.ReadAllLines(file)[1].Split(',').Select(int.Parse).ToArray() : tok.Encode(File.ReadAllText(file)); int each = file.EndsWith(".ids") ? Math.Min(atMost, ids.Length) : atMost;
                if (ids.Length < each) throw new Exception($"{file} has {ids.Length} tokens, {each} wanted");
                promptRuns.Clear(); session.ResetGGUFDecode(); sw.Restart(); await Step(ids[..each]); var own = promptRuns.Values.ToArray();
                if (own.Length == 0 || own.Any(r => r.Count != each)) throw new Exception($"{file}: tokens by block {string.Join(", ", own.Select(r => r.Count))}");
                string to = $"{trace}{Path.GetFileNameWithoutExtension(file)}.npy"; Npy(to, "<i2", Enumerable.Range(0, each).SelectMany(t => own.Select(r => r[t])).ToList(), own.Length);
                if (withScores) { var s = promptRuns.Keys.Select(k => scores[k]).ToArray(); if (s.Any(r => r.Count != each)) throw new Exception($"{file}: scores by block {string.Join(", ", s.Select(r => r.Count))}"); Npy(to[..^4] + "-scores.npy", "<f2", Enumerable.Range(0, each).SelectMany(t => s.Select(r => r[t])).ToList(), s.Length); }
                Console.WriteLine($"trace: {each} tokens x {own.Length} blocks of {Path.GetFileName(file)} in {to}, {sw.Elapsed.TotalSeconds:F1} s");
            }
            SpawnDev.ILGPU.ML.Operators.MoEOperator.Trace = null; SpawnDev.ILGPU.ML.Operators.MoEOperator.TraceScores = null; return 0;
        }
        int clear = 0, clearAgree = 0, all = 0, agree = 0; double worst = 0;
        foreach (var c in JsonDocument.Parse(File.ReadAllText(args[2])).RootElement.EnumerateArray())
        {
            int[] I(string k) => c.GetProperty(k).EnumerateArray().Select(v => v.GetInt32()).ToArray();
            int[] prompt = I("prompt"), tokens = I("tokens");
            var lp = c.GetProperty("logprob").EnumerateArray().Select(v => v.GetDouble()).ToArray();
            var lead = c.GetProperty("top5").EnumerateArray().Select(t => t[0][1].GetDouble() - t[1][1].GetDouble()).ToArray();
            tokens = tokens[..Math.Min(tokens.Length, Math.Min(lp.Length, lead.Length))];   // the server can return a token without its probabilities
            var steps = new List<float[]>();
            session.ResetGGUFDecode();
            sw.Restart(); var x = await Step(prompt); double prefillMs = sw.Elapsed.TotalMilliseconds; string prefillPeak = await Peak() + Experts();
            void Dump(string when) { if (args.FirstOrDefault(a => a.StartsWith("dump=")) is string dump) File.WriteAllBytes($"{dump[5..]}{c.GetProperty("name").GetString()}.{when}.f32", System.Runtime.InteropServices.MemoryMarshal.AsBytes<float>(x).ToArray()); }
            Dump("prompt");
            var times = new List<double>(); int same = 0, worstAt = 0; double diff = 0; var flips = new List<string>();
            for (int i = 0; i < tokens.Length; i++)
            {
                if (self) steps.Add(x);
                int best = 0; for (int v = 1; v < x.Length; v++) if (x[v] > x[best]) best = v;
                double max = x[best], z = 0; foreach (var v in x) z += Math.Exp(v - max);
                double d = Math.Abs(x[tokens[i]] - max - Math.Log(z) - lp[i]);
                if (d > diff) { diff = d; worstAt = i; } all++;
                if (best == tokens[i]) { same++; agree++; } else flips.Add($"{i}: {JsonSerializer.Serialize(tok.Decode(new[] { best }))} for {JsonSerializer.Serialize(tok.Decode(new[] { tokens[i] }))} (lead {lead[i]:F2})");
                if (lead[i] >= 0.5) { clear++; if (best == tokens[i]) clearAgree++; }
                if (i + 1 == tokens.Length) break;
                sw.Restart(); x = await Step(new[] { tokens[i] }); times.Add(sw.Elapsed.TotalMilliseconds);
            }
            Dump("last");
            worst = Math.Max(worst, diff);
            var sorted = times.Skip(2).OrderBy(t => t).ToArray();   // the first steps compile
            Console.WriteLine($"{c.GetProperty("name").GetString()}: {same} of {tokens.Length} top tokens equal, largest log-probability difference {diff:F3} (step {worstAt}); prefill {prompt.Length} tokens {prefillMs:F0} ms (peak {prefillPeak}), "
                + $"decode median {(sorted.Length > 0 ? sorted[sorted.Length / 2] : 0):F1} ms a token, mean {(sorted.Length > 0 ? sorted.Average() : 0):F1} (peak {await Peak()}{Experts()})" + (flips.Count > 0 ? "\n    " + string.Join("\n    ", flips.Take(8)) : ""));
            if (self)   // the same tokens in one pass without the decode state: every step's logits must equal that pass (which is checked against the numpy reference)
            {
                session.DisableGGUFDecode();
                var ids = prompt.Concat(tokens[..^1]).ToArray();
                using var input = acc.Allocate1D(ids.Select(i => (float)i).ToArray());
                var o = await session.RunAsync(new Dictionary<string, Tensor> { ["input_ids"] = new Tensor(input.View, new[] { 1, ids.Length }, "input_ids") });
                var logits = o.TryGetValue("logits", out var l) ? l : o.Values.First();
                int vocab = logits.Shape[^1]; double most = 0; int at = 0, tops = 0;
                using var row = acc.Allocate1D<float>(vocab);
                for (int i = 0; i < tokens.Length; i++)
                {
                    row.View.CopyFrom(logits.Data.SubView((prompt.Length - 1L + i) * vocab, vocab)); acc.Synchronize();
                    var w = row.GetAsArray1D(); int bw = 0, bs = 0;
                    for (int v = 0; v < vocab; v++)
                    {
                        double e = Math.Abs(w[v] - steps[i][v]); if (e > most) { most = e; at = i; }
                        if (w[v] > w[bw]) bw = v; if (steps[i][v] > steps[i][bs]) bs = v;
                    }
                    if (bw == bs) tops++;
                }
                Console.WriteLine($"    decode against one pass over the same {ids.Length} tokens: {tops} of {tokens.Length} top tokens equal, largest logit difference {most:E2} (step {at})");
                session.EnableGGUFDecode(kv);
            }
        }
        if (trace != null)
        {
            SpawnDev.ILGPU.ML.Operators.MoEOperator.Trace = null;
            int blocks = Enumerable.Range(0, (int)(gguf.GetMetadataInt($"{gguf.Architecture}.block_count") - gguf.GetMetadataInt($"{gguf.Architecture}.nextn_predict_layers"))).Count(l => gguf.Tensors.Any(t => t.Name == $"blk.{l}.ffn_gate_exps.weight"));
            if (moeInputs.Count == 0 || moeInputs.Count % blocks != 0) throw new Exception($"trace: {moeInputs.Count} MoE runs for {blocks} blocks");
            Npy(trace + "moe-inputs.npy", "<f2", moeInputs, blocks); Npy(trace + "experts.npy", "<i2", moeExperts, blocks);
            if (promptRuns.Count > 0)
            {
                var own = promptRuns.Values.ToArray();   // in the order the blocks first ran
                if (own.Length != blocks || own.Any(r => r.Count != own[0].Count)) throw new Exception($"trace: prompt tokens by block {string.Join(", ", own.Select(r => r.Count))}, {blocks} blocks");
                Npy(trace + "prompt-experts.npy", "<i2", Enumerable.Range(0, own[0].Count).SelectMany(t => own.Select(r => r[t])).ToList(), blocks);
                Console.WriteLine($"trace: prompts of {own[0].Count} tokens in {trace}prompt-experts.npy");
            }
            Console.WriteLine($"trace: {moeInputs.Count / blocks} tokens x {blocks} MoE blocks in {trace}moe-inputs.npy and {trace}experts.npy");
        }
        Console.WriteLine($"TOTAL: {agree} of {all} equal; with a lead of 0.5 or more {clearAgree} of {clear}; largest log-probability difference {worst:F3}");
        return clearAgree == clear ? 0 : 1;
    }
    finally { try { smi?.Kill(); } catch { } }
}

// Live-bug probes (NOT PMT): dump box geometry for /face portrait and /detect street.
//   dotnet run --project SpawnDev.ILGPU.ML.DemoConsole -c Release -- FACEDETECT [CUDA]
//   dotnet run --project SpawnDev.ILGPU.ML.DemoConsole -c Release -- DETECTPROBE [CUDA]
if (args.Length >= 1 && (args[0] == "FACEDETECT" || args[0] == "DETECTPROBE"))
{
    var mode = args[0];
    var backend = args.Length > 1 ? args[1].ToUpperInvariant() : "CUDA";
    using var ctx = MLContext.Create().ToContext();
    using Accelerator acc = backend == "CPU"
        ? MLContext.CreateCpuAccelerator(ctx)
        : ctx.CreateCudaAccelerator(0);
    Console.WriteLine($"{mode} backend={acc.AcceleratorType}");

    if (mode == "FACEDETECT")
    {
        var modelPath = Path.GetFullPath("SpawnDev.ILGPU.ML.Demo/wwwroot/models/blaze-face/model.tflite");
        var rgbaPath = Path.GetFullPath("SpawnDev.ILGPU.ML.Demo/wwwroot/samples/portrait_rgba.bin");
        var modelBytes = await File.ReadAllBytesAsync(modelPath);
        var bin = await File.ReadAllBytesAsync(rgbaPath);
        int w = BitConverter.ToInt32(bin, 0), h = BitConverter.ToInt32(bin, 4);
        var pixels = new int[w * h];
        Buffer.BlockCopy(bin, 8, pixels, 0, w * h * 4);
        using var session = InferenceSession.CreateFromFile(acc, modelBytes);
        using var pipeline = new SpawnDev.ILGPU.ML.Pipelines.FaceDetectionPipeline(session, acc);
        var result = await pipeline.DetectAsync(pixels, w, h);
        Console.WriteLine($"portrait {w}x{h}: faces={result.FaceCount} in {result.InferenceTimeMs:F1}ms");
        foreach (var f in result.Faces)
        {
            Console.WriteLine($"  conf={f.Confidence:P1} box=({f.X:F1},{f.Y:F1},{f.Width:F1}x{f.Height:F1})");
            if (f.Landmarks != null && f.Landmarks.Count > 0)
                Console.WriteLine($"    landmarks=[{string.Join("; ", f.Landmarks.Select(p => $"({p.X:F0},{p.Y:F0})"))}]");
        }
        // Machine-readable dump for oracle A/B (tools/_scratch/oracle_face_detect.py).
        {
            var dumpPath = Path.GetFullPath("_scratch/ours_face_portrait.json");
            Directory.CreateDirectory(Path.GetDirectoryName(dumpPath)!);
            var dump = new
            {
                engine = "SpawnDev.ILGPU.ML",
                backend = acc.AcceleratorType.ToString(),
                image = "samples/portrait.jpg",
                width = w,
                height = h,
                faces = result.Faces.Select(f => new
                {
                    conf = f.Confidence,
                    x = f.X,
                    y = f.Y,
                    w = f.Width,
                    h = f.Height,
                    landmarks = f.Landmarks.Select(p => new[] { p.X, p.Y }).ToArray(),
                }).ToArray(),
            };
            await File.WriteAllTextAsync(dumpPath, System.Text.Json.JsonSerializer.Serialize(dump,
                new System.Text.Json.JsonSerializerOptions { WriteIndented = true }));
            Console.WriteLine($"  wrote {dumpPath}");
        }
        // Portrait face is roughly centered; a useful box should cover image center.
        if (result.FaceCount > 0)
        {
            var top = result.Faces[0];
            float cx = top.X + top.Width / 2, cy = top.Y + top.Height / 2;
            bool coversCenter = top.X < w * 0.5f && top.X + top.Width > w * 0.5f
                && top.Y < h * 0.5f && top.Y + top.Height > h * 0.45f;
            Console.WriteLine($"  topCenter=({cx:F0},{cy:F0}) coversImgCenter={coversCenter}");
        }
    }
    else
    {
        var modelPath = Path.GetFullPath("SpawnDev.ILGPU.ML.Demo/wwwroot/models/yolov8n/model.onnx");
        var rgbaPath = Path.GetFullPath("SpawnDev.ILGPU.ML.Demo/wwwroot/samples/street_rgba.bin");
        if (!File.Exists(modelPath) || !File.Exists(rgbaPath))
        {
            Console.WriteLine($"MISSING model={File.Exists(modelPath)} rgba={File.Exists(rgbaPath)} ({rgbaPath})");
            return 1;
        }
        var bin = await File.ReadAllBytesAsync(rgbaPath);
        int w = BitConverter.ToInt32(bin, 0), h = BitConverter.ToInt32(bin, 4);
        var pixels = new int[w * h];
        Buffer.BlockCopy(bin, 8, pixels, 0, w * h * 4);
        using var session = InferenceSession.CreateFromOnnx(acc, await File.ReadAllBytesAsync(modelPath));
        using var pipeline = new SpawnDev.ILGPU.ML.Pipelines.ObjectDetectionPipeline(session, acc);
        var result = await pipeline.DetectAsync(pixels, w, h, confidenceThreshold: 0.5f);
        Console.WriteLine($"street {w}x{h}: objects={result.Objects.Length} in {result.InferenceTimeMs:F1}ms");
        foreach (var o in result.Objects.Take(15))
            Console.WriteLine($"  {o.Label} {o.Confidence:P0} box=({o.X:F0},{o.Y:F0},{o.Width:F0}x{o.Height:F0})");
        {
            var dumpPath = Path.GetFullPath("_scratch/ours_detect_street.json");
            Directory.CreateDirectory(Path.GetDirectoryName(dumpPath)!);
            var dump = new
            {
                engine = "SpawnDev.ILGPU.ML",
                backend = acc.AcceleratorType.ToString(),
                image = "samples/street.jpg",
                width = w,
                height = h,
                confThreshold = 0.5f,
                objects = result.Objects.Select(o => new
                {
                    label = o.Label,
                    classId = o.ClassId,
                    conf = o.Confidence,
                    x = o.X,
                    y = o.Y,
                    w = o.Width,
                    h = o.Height,
                }).ToArray(),
            };
            await File.WriteAllTextAsync(dumpPath, System.Text.Json.JsonSerializer.Serialize(dump,
                new System.Text.Json.JsonSerializerOptions { WriteIndented = true }));
            Console.WriteLine($"  wrote {dumpPath}");
        }    }
    return 0;
}

// BlazeFace TFLite parity probe (NOT a PMT test):
//   dotnet run --project SpawnDev.ILGPU.ML.DemoConsole -c Release -- BLAZEDIFF [CUDA|CPU]
if (args.Length >= 1 && args[0] == "BLAZEDIFF")
{
    var backend = args.Length > 1 ? args[1].ToUpperInvariant() : "CUDA";
    var modelPath = Path.GetFullPath("SpawnDev.ILGPU.ML.Demo/wwwroot/models/blaze-face/model.tflite");
    var refDir = Path.GetFullPath("SpawnDev.ILGPU.ML.Demo/wwwroot/references/blaze-face");
    var modelBytes = await File.ReadAllBytesAsync(modelPath);
    var (graph, _) = SpawnDev.ILGPU.ML.TFLite.TFLiteLoader.LoadModel(modelBytes);
    var hist = graph.Nodes.GroupBy(n => n.OpType).OrderByDescending(g => g.Count())
        .Select(g => $"{g.Key}:{g.Count()}");
    Console.WriteLine($"BLAZEDIFF model={modelBytes.Length}B nodes={graph.Nodes.Count}");
    Console.WriteLine($"  ops: {string.Join(" ", hist)}");
    Console.WriteLine($"  Relu={graph.Nodes.Count(n => n.OpType == "Relu")} Clip={graph.Nodes.Count(n => n.OpType == "Clip")} PRelu={graph.Nodes.Count(n => n.OpType == "PRelu")} pre_act={graph.Nodes.Count(n => n.Outputs.Any(o => o.Contains("_pre_act")))}");

    // Raw fused-activation field probe for first few CONV / DEPTHWISE / ADD
    var parsed = SpawnDev.ILGPU.ML.TFLite.TFLiteParser.Parse(modelBytes);
    var sg = parsed.Subgraphs[0];
    var fb = new SpawnDev.ILGPU.ML.TFLite.FlatBufferReader(parsed.RawData);
    int shown = 0;
    for (int oi = 0; oi < sg.Operators.Length && shown < 24; oi++)
    {
        var op = sg.Operators[oi];
        int bc = parsed.OperatorCodes[op.OpcodeIndex].BuiltinCode;
        if (bc is not (3 or 4 or 0 or 18 or 9)) continue; // Conv, Depthwise, Add, Mul, FC
        int off = op.BuiltinOptionsOffset;
        if (off == 0) { Console.WriteLine($"  raw#{oi} bc={bc} no options"); shown++; continue; }
        // Field indices: Conv fused=3; Depthwise fused=4 (depth_mult=3); Add/Mul/FC fused=0
        int f0 = fb.ReadFieldByte(off, 0);
        int f3 = fb.ReadFieldByte(off, 3);
        int f4 = fb.ReadFieldByte(off, 4);
        Console.WriteLine($"  raw#{oi} bc={bc} f0={f0} f3={f3} f4={f4}");
        shown++;
    }

    ILGPU.Context ctx;
    Accelerator acc;
    if (backend == "CUDA")
    {
        ctx = MLContext.Create().ToContext();
        acc = ctx.CreateCudaAccelerator(0);
    }
    else
    {
        ctx = MLContext.Create().ToContext();
        acc = MLContext.CreateCpuAccelerator(ctx);
    }
    using (ctx)
    using (acc)
    {
        using var session = InferenceSession.CreateFromFile(acc, modelBytes);
        Console.WriteLine($"  session nodes={session.NodeCount} outs=[{string.Join(",", session.OutputNames)}]");
        var inBytes = await File.ReadAllBytesAsync(Path.Combine(refDir, "cat_input.bin"));
        var input = new float[inBytes.Length / 4];
        Buffer.BlockCopy(inBytes, 0, input, 0, inBytes.Length);
        using var inBuf = acc.Allocate1D(input);
        var outputs = await session.RunAsync(new Dictionary<string, Tensor>
        {
            [session.InputNames[0]] = new Tensor(inBuf.View, new[] { 1, 128, 128, 3 })
        });
        static float[] Load(string p)
        {
            var b = File.ReadAllBytes(p);
            var f = new float[b.Length / 4];
            Buffer.BlockCopy(b, 0, f, 0, b.Length);
            return f;
        }
        static void Report(string name, float[] act, float[] exp)
        {
            int n = Math.Min(act.Length, exp.Length);
            double sumSq = 0, sumDiff = 0, sumAE = 0, sumA = 0, sumE = 0, sumAE2 = 0;
            float minA = float.PositiveInfinity, maxA = float.NegativeInfinity;
            float minE = float.PositiveInfinity, maxE = float.NegativeInfinity;
            for (int i = 0; i < n; i++)
            {
                float a = act[i], e = exp[i];
                if (a < minA) minA = a; if (a > maxA) maxA = a;
                if (e < minE) minE = e; if (e > maxE) maxE = e;
                sumSq += e * e; sumDiff += (a - e) * (a - e); sumAE += a * e;
                sumA += a; sumE += e; sumAE2 += a * a;
            }
            double rel = Math.Sqrt(sumDiff / Math.Max(1e-12, sumSq));
            double meanA = sumA / n, meanE = sumE / n;
            double cov = sumAE / n - meanA * meanE;
            double varA = sumAE2 / n - meanA * meanA, varE = sumSq / n - meanE * meanE;
            double corr = cov / Math.Max(1e-12, Math.Sqrt(Math.Max(0, varA * varE)));
            Console.WriteLine($"  {name}: n={n} relRMS={rel:E3} corr={corr:F4} act=[{minA:F3},{maxA:F3}] exp=[{minE:F3},{maxE:F3}]");
        }
        async Task<float[]> Read(Tensor t, int n)
        {
            using var buf = acc.Allocate1D<float>(n);
            new ElementWiseKernels(acc).Scale(t.Data.SubView(0, n), buf.View, n, 1f);
            await acc.SynchronizeAsync();
            return await buf.CopyToHostAsync<float>(0, n);
        }
        var clsName = session.OutputNames.First(n => n.Contains("classif", StringComparison.OrdinalIgnoreCase));
        var regName = session.OutputNames.First(n => n.Contains("regress", StringComparison.OrdinalIgnoreCase));
        var actCls = await Read(outputs[clsName], 896);
        var actReg = await Read(outputs[regName], 896 * 16);
        Report("classificators", actCls, Load(Path.Combine(refDir, "cat_output_classificators.bin")));
        Report("regressors", actReg, Load(Path.Combine(refDir, "cat_output_regressors.bin")));
    }
    return 0;
}

// Investigation diagnostic (NOT a PMT test): can this engine run a given ONNX model at all?
//
// 🔴 WHY IT EXISTS. "Should we replace ZipVoice with something faster" is not answerable by opinion. The
// engine either has the operators a candidate model needs or it does not, and that is a fact readable
// from the file in a second - as opposed to discovering it partway through a port. Reports the ops used,
// which are unsupported, and the node count, which is what actually costs time in a browser (MEASURED
// ~1 ms per node of host orchestration, so node count IS the speed estimate).
//
//   dotnet run --project SpawnDev.ILGPU.ML.DemoConsole -- OPCHECK <path-to.onnx>
if (args.Length > 1 && args[0] == "OPCHECK")
{
    var path = args[1];
    if (!File.Exists(path)) { Console.WriteLine($"OPCHECK: no such file: {path}"); return 1; }
    var bytes = await File.ReadAllBytesAsync(path);
    Console.WriteLine($"OPCHECK {path} ({bytes.Length / 1048576.0:F1} MB)");
    var inspection = SpawnDev.ILGPU.ML.Onnx.ModelInspectorHelper.Inspect(bytes);
    var compat = SpawnDev.ILGPU.ML.Onnx.ModelInspectorHelper.CheckCompatibility(bytes);
    Console.WriteLine($"  graph      : {inspection.GraphName}");
    Console.WriteLine($"  producer   : {inspection.ProducerName} {inspection.ProducerVersion}");
    Console.WriteLine($"  opset      : {inspection.OpsetVersion}");
    Console.WriteLine($"  NODES      : {inspection.NodeCount}   <- ~1 ms each of host time in a browser");
    Console.WriteLine($"  ops used   : {compat.TotalOpsUsed}");
    Console.WriteLine($"  supported  : {compat.SupportedOps.Length} ({compat.CompatibilityPercent:F1}%)");
    Console.WriteLine(compat.UnsupportedOps.Length == 0
        ? "  UNSUPPORTED: none - this engine can run every operator in the graph"
        : $"  UNSUPPORTED: {string.Join(", ", compat.UnsupportedOps)}");
    // The signature is what a port actually hinges on: operator coverage says the graph can RUN, the
    // inputs say what has to be built to feed it (a phonemizer, a style vector, a tokenizer).
    foreach (var t in inspection.Inputs)
        Console.WriteLine($"  IN   {t.Name} : {t.DataType} [{string.Join(",", t.Shape)}]");
    foreach (var t in inspection.Outputs)
        Console.WriteLine($"  OUT  {t.Name} : {t.DataType} [{string.Join(",", t.Shape)}]");
    return 0;
}

// Investigation diagnostic (NOT a PMT test): run a one-node model built by tools/op-oracle.mjs through
// OUR engine and diff against onnxruntime's answer for the identical inputs.
//
// 🔴 THE GENERAL FORM OF THE ONLY QUESTION THAT MATTERS while porting a model: does this operator, as WE
// implement it, agree with the spec? Our own unit tests compare against a CPU reference we wrote, which
// shares any misreading. This compares against the reference implementation, end to end through our
// shape inference, our compiler and our kernel - the whole path a real graph takes.
//
//   dotnet run --project SpawnDev.ILGPU.ML.DemoConsole -- ONNXDIFF <oracle-dir> [CPU|CUDA]
if (args.Length > 1 && args[0] == "ONNXDIFF")
{
    var odir = args[1];
    var obackend = args.Length > 2 ? args[2].ToUpperInvariant() : "CPU";
    static float[] LoadF32(string p)
    {
        var b = File.ReadAllBytes(p);
        var f = new float[b.Length / 4];
        Buffer.BlockCopy(b, 0, f, 0, b.Length);
        return f;
    }
    using var ometa = JsonDocument.Parse(await File.ReadAllTextAsync(Path.Combine(odir, "meta.json")));
    var oroot = ometa.RootElement;
    var oexpected = LoadF32(Path.Combine(odir, "expected.f32"));

    ILGPU.Context? octx = null;
    ILGPU.Runtime.Accelerator? oacc = null;
    try
    {
        if (obackend == "CUDA")
        {
            octx = MLContext.Create().ToContext();
            var od = octx.GetCudaDevices();
            if (od.Count == 0) { octx.Dispose(); octx = null; } else oacc = od[0].CreateCudaAccelerator(octx);
        }
        if (oacc == null) { octx ??= MLContext.CreateContext(); oacc = MLContext.CreateCpuAccelerator(octx); }

        // ⚠️ CreateFromOnnx, not CreateFromFile: the format sniffer mis-detects a MINIMAL one-node model as
        // CoreML and dies in the wrong parser ("Unknown wire type: 3"). The file is known-ONNX here, so
        // there is nothing to detect - and a sniffer that is wrong on small files is its own bug, not
        // something this diagnostic should route around silently.
        using var osession = InferenceSession.CreateFromOnnx(oacc,
            await File.ReadAllBytesAsync(Path.Combine(odir, "model.onnx")));
        var oinputs = new Dictionary<string, SpawnDev.ILGPU.ML.Tensors.Tensor>();
        var obufs = new List<IDisposable>();
        foreach (var f in oroot.GetProperty("feeds").EnumerateArray())
        {
            var fname = f.GetProperty("name").GetString()!;
            var fdims = f.GetProperty("dims").EnumerateArray().Select(d => d.GetInt32()).ToArray();
            var fdata = LoadF32(Path.Combine(odir, $"{fname}.f32"));
            var fbuf = oacc.Allocate1D<float>(fdata.Length);
            fbuf.View.CopyFromCPU(fdata);
            obufs.Add(fbuf);
            oinputs[fname] = new SpawnDev.ILGPU.ML.Tensors.Tensor(fbuf.View, fdims);
        }
        var oout = await osession.RunAsync(oinputs);
        var otensor = oout[osession.OutputNames[0]];
        var ogot = new float[otensor.ElementCount];
        otensor.Data.SubView(0, ogot.Length).CopyToCPU(ogot);
        foreach (var d in obufs) d.Dispose();

        var oexpDims = string.Join(",", oroot.GetProperty("outputDims").EnumerateArray().Select(d => d.GetInt32()));
        Console.WriteLine($"ONNXDIFF {oroot.GetProperty("op").GetString()} on {oacc.AcceleratorType}: "
                        + $"ours [{string.Join(",", otensor.Shape)}] ({ogot.Length}) vs ORT [{oexpDims}] ({oexpected.Length})");
        if (ogot.Length != oexpected.Length)
        {
            Console.WriteLine("ONNXDIFF MISMATCH - different element counts, so this is a SHAPE bug, not arithmetic");
            return 1;
        }
        double omax = 0; int oworst = -1;
        for (var i = 0; i < ogot.Length; i++)
        {
            var d = Math.Abs(ogot[i] - oexpected[i]);
            if (d > omax) { omax = d; oworst = i; }
        }
        Console.WriteLine($"ONNXDIFF ours first 8: {string.Join(" ", ogot.Take(8).Select(v => v.ToString("0.#####")))}");
        Console.WriteLine($"ONNXDIFF ORT  first 8: {string.Join(" ", oexpected.Take(8).Select(v => v.ToString("0.#####")))}");
        Console.WriteLine($"ONNXDIFF max|diff| {omax:E3} at index {oworst}");
        Console.WriteLine(omax < 1e-4 ? "ONNXDIFF MATCH" : "ONNXDIFF MISMATCH");
        return omax < 1e-4 ? 0 : 1;
    }
    finally { oacc?.Dispose(); octx?.Dispose(); }
}

// Investigation diagnostic (NOT a PMT test): run a WHOLE single-input ONNX model through OUR engine on one f32 input
// and diff every output against onnxruntime's, saved as <refDir>/<outputName>.bin (raw f32). The model-scale sibling of
// ONNXDIFF: it is how a port fails first (a shape bug deep in the graph), with ML_TRACE_SHAPES to find the node.
//   dotnet run --project SpawnDev.ILGPU.ML.DemoConsole -c Release -- MODELDIFF <model.onnx> <input.f32> <d0,d1,..> <refDir> [CPU|CUDA|OPENCL] [noopt|opt] [capture]
if (args.Length > 4 && args[0] == "MODELDIFF")
{
    var mbackend = args.Length > 5 ? args[5].ToUpperInvariant() : "CUDA";
    bool mopt = !(args.Length > 6 && args[6] == "noopt");
    bool mcap = args.Length > 7 && args[7] == "capture";   // run through SessionGraphCapture (records, then replays)
    var mdims = args[3].Split(',').Select(int.Parse).ToArray();
    static float[] MLoad(string p) { var b = File.ReadAllBytes(p); var f = new float[b.Length / 4]; Buffer.BlockCopy(b, 0, f, 0, b.Length); return f; }
    var minput = MLoad(args[2]);
    ILGPU.Context? mctx = null;
    ILGPU.Runtime.Accelerator? macc = null;
    try
    {
        if (mbackend is "CUDA" or "OPENCL")
        {
            mctx = MLContext.Create().ToContext();
            if (mbackend == "CUDA") { var dd = mctx.GetCudaDevices(); if (dd.Count > 0) macc = dd[0].CreateCudaAccelerator(mctx); }
            else macc = ILGPU.Runtime.OpenCL.CLContextExtensions.CreateCLAccelerator(mctx, 0);
            if (macc == null) { Console.WriteLine($"MODELDIFF: no {mbackend} device"); return 1; }
        }
        else { mctx = MLContext.CreateContext(); macc = MLContext.CreateCpuAccelerator(mctx); }
        var minName = SpawnDev.ILGPU.ML.Onnx.ModelInspectorHelper.Inspect(await File.ReadAllBytesAsync(args[1])).Inputs[0].Name;
        var mt0 = System.Diagnostics.Stopwatch.StartNew();
        using var msession = InferenceSession.CreateFromOnnx(macc, await File.ReadAllBytesAsync(args[1]),
            inputShapes: new Dictionary<string, int[]> { [minName] = mdims }, enableOptimization: mopt);
        Console.WriteLine($"MODELDIFF {Path.GetFileName(args[1])} on {macc.AcceleratorType} (optimize={mopt}): load {mt0.ElapsedMilliseconds} ms");
        using var mbuf = macc.Allocate1D(minput);
        int mrc = 0;
        using var mcapture = mcap ? new SpawnDev.ILGPU.ML.Graph.SessionGraphCapture(msession, macc) : null;
        if (mcap && Environment.GetEnvironmentVariable("ML_CAPTURE_TRACE") is { Length: > 0 } mtrace) { File.Delete(mtrace); SpawnDev.ILGPU.ML.Graph.GraphExecutor.CaptureTraceFile = mtrace; }
        int mreps = mcap ? 5 : 2;
        for (int rep = 0; rep < mreps; rep++)
        {
            mt0.Restart();
            var mfeeds = new Dictionary<string, Tensor> { [minName] = new Tensor(mbuf.View, mdims) };
            var mout = mcapture != null ? await mcapture.RunAsync(mfeeds) : await msession.RunAsync(mfeeds);
            await macc.SynchronizeAsync();
            Console.WriteLine($"MODELDIFF run {rep}: {mt0.ElapsedMilliseconds} ms{(mcapture != null ? $" capture: {mcapture.CaptureStatus}, replayed={mcapture.LastRunReplayed}" : "")}");
            if (rep < mreps - 1) continue;
            foreach (var oname in msession.OutputNames)
            {
                var ot = mout[oname];
                var got = new float[ot.ElementCount];
                ot.Data.SubView(0, got.Length).CopyToCPU(got);
                var rp = Path.Combine(args[4], oname + ".bin");
                if (!File.Exists(rp)) { Console.WriteLine($"  {oname} [{string.Join(",", ot.Shape)}] (no reference)"); continue; }
                var exp = MLoad(rp);
                if (exp.Length != got.Length) { Console.WriteLine($"  {oname} [{string.Join(",", ot.Shape)}] ELEMENT COUNT {got.Length} vs ORT {exp.Length}"); mrc = 1; continue; }
                double max = 0; int worst = 0;
                for (int i = 0; i < got.Length; i++) { var d = Math.Abs(got[i] - exp[i]); if (!(d <= max)) { max = d; worst = i; } }
                Console.WriteLine($"  {oname} [{string.Join(",", ot.Shape)}] max|diff| {max:E3} at {worst} (ours {got[worst]:G6}, ORT {exp[worst]:G6})");
                if (!(max < 1e-2)) mrc = 1;
            }
        }
        Console.WriteLine(mrc == 0 ? "MODELDIFF MATCH" : "MODELDIFF MISMATCH");
        return mrc;
    }
    finally { macc?.Dispose(); mctx?.Dispose(); }
}

// Investigation diagnostic (NOT a PMT test): run OUR ConvTranspose1D on the exact inputs
// tools/op-oracle.mjs gave onnxruntime, and diff.
//
// 🔴 WHY IT IS NOT ENOUGH TO HAVE UNIT TESTS. MLTestBase.ConvTranspose1DTests compares this kernel against
// a CPU reference I wrote from the same reading of the spec - so a misread weight layout would satisfy
// both and look green. ORT is the independent authority.
//
//   dotnet run --project SpawnDev.ILGPU.ML.DemoConsole -- CT1DDIFF <oracle-dir> <inC> <inL> <outC> <kL> <stride>
if (args.Length > 6 && args[0] == "CT1DDIFF")
{
    var dir = args[1];
    int dInC = int.Parse(args[2]), dInL = int.Parse(args[3]);
    int dOutC = int.Parse(args[4]), dKL = int.Parse(args[5]), dStride = int.Parse(args[6]);
    static float[] LoadF32(string p)
    {
        var b = File.ReadAllBytes(p);
        var f = new float[b.Length / 4];
        Buffer.BlockCopy(b, 0, f, 0, b.Length);
        return f;
    }
    var dx = LoadF32(Path.Combine(dir, "x.f32"));
    var dw = LoadF32(Path.Combine(dir, "w.f32"));
    var dExp = LoadF32(Path.Combine(dir, "expected.f32"));

    using var dctx = MLContext.CreateContext();
    using var dacc = MLContext.CreateCpuAccelerator(dctx);
    using var dxBuf = dacc.Allocate1D<float>(dx.Length); dxBuf.View.CopyFromCPU(dx);
    using var dwBuf = dacc.Allocate1D<float>(dw.Length); dwBuf.View.CopyFromCPU(dw);
    using var dbBuf = dacc.Allocate1D<float>(1);
    using var doBuf = dacc.Allocate1D<float>(dExp.Length);
    using var dk = new SpawnDev.ILGPU.ML.Kernels.ConvTranspose1DKernel(dacc);
    dk.Forward(dxBuf.View, dwBuf.View, dbBuf.View.SubView(0, 0), doBuf.View,
        1, dInC, dInL, dOutC, dKL, dStride, 0, 0, 1, 1);
    dacc.Synchronize();
    var dGot = new float[dExp.Length]; doBuf.View.CopyToCPU(dGot);

    double dMax = 0;
    for (var i = 0; i < Math.Min(dGot.Length, dExp.Length); i++)
        dMax = Math.Max(dMax, Math.Abs(dGot[i] - dExp[i]));
    Console.WriteLine($"CT1DDIFF ours {dGot.Length} vs ORT {dExp.Length}, max|diff| {dMax:E3}");
    Console.WriteLine($"CT1DDIFF ours first 8: {string.Join(" ", dGot.Take(8).Select(v => v.ToString("0.#####")))}");
    Console.WriteLine($"CT1DDIFF ORT  first 8: {string.Join(" ", dExp.Take(8).Select(v => v.ToString("0.#####")))}");
    Console.WriteLine(dMax < 1e-4 ? "CT1DDIFF MATCH" : "CT1DDIFF MISMATCH");
    return dMax < 1e-4 ? 0 : 1;
}

// Investigation diagnostic (NOT a PMT test): does SpawnDev.Phonemizer's IPA actually land on Kokoro's
// vocabulary?
//
// 🔴 THE QUESTION THAT DECIDES THE PORT. Operator coverage says the graph can run and the hub says the
// weights arrive; neither says the FRONT END fits. Kokoro has 115 phoneme tokens and our phonemizer emits
// IPA of its own devising - if the two alphabets disagree, every disagreement is a sound the model cannot
// say, and the result is audio that is subtly wrong rather than audio that fails. A drop rate is the
// cheapest possible answer and it needs no GPU, no model and no network.
//
//   dotnet run --project SpawnDev.ILGPU.ML.DemoConsole -- KOKOROFIT ["some sentence"]
if (args.Length > 0 && args[0] == "KOKOROFIT")
{
    var phonemizer = SpawnDev.Phonemizer.EmbeddedData.CreatePhonemizer();
    var vocab = SpawnDev.ILGPU.ML.Pipelines.KokoroTokenizer.Vocabulary;
    Console.WriteLine($"KOKOROFIT: vocabulary has {vocab.Count} symbols");

    string[] samples = args.Length > 1
        ? new[] { args[1] }
        : new[]
        {
            "The capital of France is Paris.",
            "She waited for 2 more minutes, then left without saying anything.",
            "Hello! How are you today? I hope it's going well.",
            "Roughly seventy-three percent of the measurements agreed.",
            "A quick brown fox jumps over the lazy dog.",
        };

    var missing = new SortedDictionary<string, int>(StringComparer.Ordinal);
    int totalSymbols = 0, totalDropped = 0;
    foreach (var text in samples)
    {
        var symbols = phonemizer.ToSymbols(text);
        var (tokens, dropped) = SpawnDev.ILGPU.ML.Pipelines.KokoroTokenizer.Encode(symbols);
        totalSymbols += symbols.Count;
        totalDropped += dropped;
        foreach (var s in symbols)
            if (!vocab.TryGetId(s, out _))
                missing[s] = missing.TryGetValue(s, out var n) ? n + 1 : 1;
        Console.WriteLine($"  \"{text}\"");
        Console.WriteLine($"    {symbols.Count} symbols -> {tokens.Length} tokens (incl. 2 pad), "
                        + $"{dropped} dropped");
        // PRINT WHAT IT WILL ACTUALLY SAY. Counting symbols proves they are all encodable and says
        // nothing about whether they are the RIGHT ones - a name the letter-to-sound model guesses wrong
        // ("Reachy" as ree-kee) fits the vocabulary perfectly and is still wrong out loud. This is the
        // only cheap way to check a pronunciation without rendering audio and listening to it.
        Console.WriteLine($"    {string.Join("", symbols)}");
    }
    var fit = totalSymbols == 0 ? 100 : (totalSymbols - totalDropped) * 100.0 / totalSymbols;
    Console.WriteLine($"KOKOROFIT: {totalSymbols - totalDropped}/{totalSymbols} symbols encodable ({fit:F1}%)");
    Console.WriteLine(missing.Count == 0
        ? "KOKOROFIT: every phoneme our frontend emits has a Kokoro token."
        : "KOKOROFIT: UNMAPPED -> " + string.Join(", ", missing.Select(kv => $"'{kv.Key}' x{kv.Value}")));
    return 0;
}

// Investigation diagnostic (NOT a PMT test): actually SPEAK with Kokoro, and time it.
//
// 🔴 EVERYTHING ELSE ABOUT THIS PORT IS STATIC ANALYSIS. Operator coverage, node count, phoneme fit and
// the style-table layout are all facts read off files. None of them proves the thing produces speech, and
// none of them produces a realtime factor - the number that actually decides whether a voice can stream.
// This runs the graph end to end and writes a WAV, so the claim is audible rather than argued.
//
// ⚠️ DESKTOP, on CUDA or CPU. The browser pays ~1 ms per node of HOST orchestration that a desktop run
// does not, so the RTF here is a floor, not the number a user gets. It is still the right first
// measurement: if it were slow HERE the port would be dead.
//
//   dotnet run --project SpawnDev.ILGPU.ML.DemoConsole -- KOKOROSPEAK ["text"] [voice] [CUDA|CPU]
if (args.Length > 0 && args[0] == "KOKOROSPEAK")
{
    var text = args.Length > 1 ? args[1] : "The capital of France is Paris.";
    var voiceName = args.Length > 2 ? args[2] : "af_heart";
    var backend = args.Length > 3 ? args[3].ToUpperInvariant() : "CUDA";
    const string KokoroRepo = "onnx-community/Kokoro-82M-v1.0-ONNX";

    using var http = new HttpClient { Timeout = TimeSpan.FromMinutes(10) };
    Console.WriteLine($"KOKOROSPEAK: fetching the model from the models host ({backend})");
    var models = new SpawnDev.ILGPU.ML.Hub.HuggingFaceClient(http);   // the models host, Hugging Face as the fallback
    var modelBytes = await models.DownloadFileAsync(KokoroRepo, "onnx/model.onnx");
    var voiceBytes = await models.DownloadFileAsync(KokoroRepo, $"voices/{voiceName}.bin");
    Console.WriteLine($"  model {modelBytes.Length / 1048576.0:F1} MB, voice {voiceBytes.Length} bytes");

    var pack = SpawnDev.ILGPU.ML.Pipelines.KokoroVoicePack.FromBytes(voiceName, voiceBytes);
    var phonemes = SpawnDev.Phonemizer.EmbeddedData.CreatePhonemizer().ToSymbols(text);
    Console.WriteLine($"  \"{text}\" -> {phonemes.Count} phonemes");
    // The exact token ids, so an external reference can be fed the IDENTICAL input. Comparing against a
    // reference that tokenized the text itself would compare two frontends as well as two engines.
    var (traceTokens, _) = SpawnDev.ILGPU.ML.Pipelines.KokoroTokenizer.Encode(phonemes);
    Console.WriteLine($"  TOKENS {string.Join(",", traceTokens)}");

    // KOKORO_TRACE=1 prints every node with its compile-time output shapes, which is how a shape bug deep
    // in a 2,323-node graph is localised: the failing node names its operands, and the trace says where
    // those operands' shapes were decided.
    if (Environment.GetEnvironmentVariable("KOKORO_TRACE") == "1")
        SpawnDev.ILGPU.ML.Graph.GraphExecutor.VerboseLogging = true;

    // KOKORO_DUMP=<substring> prints the VALUES of every tensor whose name matches. Shapes localised the
    // structural bugs; the remaining ones are arithmetic, and no amount of shape tracing finds a duration
    // that came out as 1 when it should be 5.
    // KOKORO_STATS=1 prints max|value| for every node, in graph order. Finding the first node whose
    // magnitude leaves the plausible range localises an arithmetic bug the way the shape trace localised
    // the structural ones - a waveform with peak 2226 was produced by something, and it started somewhere.
    var stats = Environment.GetEnvironmentVariable("KOKORO_STATS") == "1";
    if (stats)
    {
        SpawnDev.ILGPU.ML.Graph.GraphExecutor.CapturedOutputs = new Dictionary<string, float[]>();
        SpawnDev.ILGPU.ML.Graph.GraphExecutor.CaptureMaxElements = 256;
    }

    // KOKORO_CMP=<dir> diffs our value for every tensor tools/onnx-intermediates.mjs dumped there. Shapes
    // agreeing everywhere while the audio is wrong means the fault is arithmetic, and arithmetic is only
    // findable by comparing NUMBERS at the same point in the graph.
    var cmpDir = Environment.GetEnvironmentVariable("KOKORO_CMP");
    if (!string.IsNullOrEmpty(cmpDir))
    {
        SpawnDev.ILGPU.ML.Graph.GraphExecutor.CapturedOutputs = new Dictionary<string, float[]>();
        SpawnDev.ILGPU.ML.Graph.GraphExecutor.CaptureMaxElements = 1 << 20;
    }

    // KOKORO_SAVE=<dir> writes every captured tensor to <dir>/<sanitised name>.f32. Comparing statistics
    // against a reference answers "how far apart are we"; only having OUR ACTUAL BYTES on disk answers
    // "is the rest of the graph right GIVEN our input" - the reference engine can be re-run with our
    // tensor spliced in, and whatever still differs after that is a defect and not accumulated rounding.
    var saveDir = Environment.GetEnvironmentVariable("KOKORO_SAVE");
    if (!string.IsNullOrEmpty(saveDir))
    {
        SpawnDev.ILGPU.ML.Graph.GraphExecutor.CapturedOutputs ??= new Dictionary<string, float[]>();
        SpawnDev.ILGPU.ML.Graph.GraphExecutor.CaptureMaxElements = 1 << 22;
    }

    var dumpFilter = Environment.GetEnvironmentVariable("KOKORO_DUMP");
    if (!string.IsNullOrEmpty(dumpFilter))
    {
        SpawnDev.ILGPU.ML.Graph.GraphExecutor.CapturedOutputs = new Dictionary<string, float[]>();
        SpawnDev.ILGPU.ML.Graph.GraphExecutor.CaptureMaxElements = 4096;
    }

    // KOKORO_STAGES=1 buckets every compiled node by the stage its NAME puts it in, with node counts,
    // output ELEMENT counts and per-node time.
    //
    // 🔴 WHY. The browser cost of this engine is per-node host orchestration - MEASURED at ~1.5 ms per
    // node in a worker - so a node that computes 182 floats costs the same to dispatch as one that
    // computes 54,600. That is the whole case for running part of a graph somewhere without dispatch
    // overhead (Wasm/SIMD) and part of it on the GPU: it only pays if the cheap-to-compute nodes are also
    // the MANY nodes. This says whether that is true for a given model, which is not something to assume.
    var stageBuckets = Environment.GetEnvironmentVariable("KOKORO_STAGES") == "1";
    if (stageBuckets)
        SpawnDev.ILGPU.ML.Graph.GraphExecutor.CapturedNodeTimingsMs = new Dictionary<string, double>();

    // KOKORO_SYNC_INTERVAL=<n> overrides GraphExecutor.SyncIntervalNodes for this run. Each periodic
    // drain is an async GPU round trip - MEASURED at ~78 ms in a browser worker against ~1 ms on CUDA -
    // and at the default 64 a 1,885-node graph pays ~29 of them. The byte cap
    // (MaxPendingReleaseBytes) bounds peak memory independently, so this trades only latency.
    if (int.TryParse(Environment.GetEnvironmentVariable("KOKORO_SYNC_INTERVAL"), out var ksi) && ksi > 0)
    {
        SpawnDev.ILGPU.ML.Graph.GraphExecutor.SyncIntervalNodes = ksi;
        Console.WriteLine($"  SyncIntervalNodes = {ksi}");
    }

    ILGPU.Context? kctx = null;
    ILGPU.Runtime.Accelerator? kacc = null;
    try
    {
        if (backend == "CUDA")
        {
            kctx = MLContext.Create().ToContext();
            var devs = kctx.GetCudaDevices();
            if (devs.Count == 0) { Console.WriteLine("  no CUDA device; falling back to CPU"); kctx.Dispose(); kctx = null; }
            else kacc = devs[0].CreateCudaAccelerator(kctx);
        }
        if (kacc == null)
        {
            kctx ??= MLContext.CreateContext();
            kacc = MLContext.CreateCpuAccelerator(kctx);
        }
        Console.WriteLine($"  accelerator: {kacc.AcceleratorType} {kacc.Name}");

        // ⚠️ The STREAM loader, which is the path a browser takes - not Create(byte[]). A console that
        // exercises the desktop-only overload leaves the browser's loader covered by nothing, and the two
        // reach different code in the session reader. Same bytes either way, so the numbers below are a
        // check on both.
        using var modelStream = new MemoryStream(modelBytes, writable: false);
        using var pipeline = await SpawnDev.ILGPU.ML.Pipelines.KokoroPipeline
            .CreateFromStreamAsync(kacc, modelStream);
        // KOKORO_CAPTURE=1 records the dispatch plan and replays it. ⚠️ Read the STATUS afterwards:
        // "requested" is not "live" - SessionGraphCapture falls through to a direct forward silently
        // whenever it cannot record, which is a speed difference that looks like nothing at all.
        pipeline.EnableGraphCapture = Environment.GetEnvironmentVariable("KOKORO_CAPTURE") == "1";
        // ⚠️ The COMPILED node count, printed every run. This engine costs ~1 ms per real node in a
        // browser, so the count IS the speed estimate - and a fusion pass that silently stops matching
        // (an exporter changes one attribute and the pattern is gone) shows up here and nowhere else.
        // ⚠️ "declined" is a legitimate outcome and is NOT a failure - it costs the dispatches and host
        // readbacks the tail would have saved, and the waveform is identical either way. But it has to be
        // VISIBLE, because a silent decline looks exactly like a working optimisation that stopped paying.
        Console.WriteLine($"  istft tail: {pipeline.TailStatus}");
        Console.WriteLine($"  compiled nodes: {pipeline.Session.NodeCount} "
                        + $"(fused-instancenorm {SpawnDev.ILGPU.ML.Graph.GraphOptimizer.LastInstanceNormFused}, "
                        + $"fused-atan2 {SpawnDev.ILGPU.ML.Graph.GraphOptimizer.LastAtan2Fused})");
        // ⚠️ TWICE. The first call compiles kernels, which is a one-off this engine pays per process and
        // which would otherwise be reported as the model's speed. The second is the steady state.
        //
        // 🔴 AND THEN A DIFFERENT LENGTH, which is the case the two passes above CANNOT see. Repeating one
        // utterance measures a warm compiled shape and a warm pool; a product speaks a different-length
        // line every time, and this engine recompiles per input shape into a 3-entry LRU. MEASURED in the
        // demo's browser worker before the shared pool: a new shape cost 1,491 device allocations and RTF
        // 1.81x where the repeat cost 5 and 0.75x. A gate that only ever repeats itself reports the good
        // number and never the one a user gets.
        for (var pass = 1; pass <= 3; pass++)
        {
            if (pass == 3)
            {
                var other = "The quick brown fox jumps over the lazy dog, and then it does so again.";
                phonemes = SpawnDev.Phonemizer.EmbeddedData.CreatePhonemizer().ToSymbols(other);
                Console.WriteLine($"  pass 3 uses a DIFFERENT length ({phonemes.Count} phonemes) - the "
                                + "shape-recompile path");
            }
            // ⭐ WHAT ONE FORWARD ALLOCATES ON THE MANAGED HEAP. Free to collect, and it is one half of the
            // open worker-gap question: .NET WASM's GC is non-concurrent, so if a forward churns tens of MB
            // then a browser worker with other models resident pays collection pauses this desktop run
            // never sees. A number here makes that testable instead of arguable.
            var gcAlloc0 = GC.GetTotalAllocatedBytes(false);
            var gcG0 = GC.CollectionCount(0);
            var gcPause0 = GC.GetTotalPauseDuration();
            // ⭐ DEVICE allocations, not managed ones. A warm pool rents; a pool that was just created
            // allocates. This is the number that separates "this engine costs N ms per node" from "this
            // forward refilled a buffer pool", and the two are indistinguishable in the executor's
            // residual column without it.
            var devAlloc0 = SpawnDev.ILGPU.ML.Tensors.BufferPool.TotalDeviceAllocations;
            var audio = await pipeline.SpeakAsync(phonemes, pack);
            Console.WriteLine($"  pass {pass}: {audio.Samples.Length} samples = {audio.Seconds:F2}s of audio "
                            + $"in {audio.InferenceMs:F0} ms  ->  RTF {audio.RealtimeFactor:F2}x "
                            + $"({audio.Tokens} tokens, {audio.DroppedPhonemes} dropped) | device allocations "
                            + $"{SpawnDev.ILGPU.ML.Tensors.BufferPool.TotalDeviceAllocations - devAlloc0} | gc "
                            + $"{(GC.GetTotalAllocatedBytes(false) - gcAlloc0) / 1048576.0:F1} MB, "
                            + $"gen0 {GC.CollectionCount(0) - gcG0}, "
                            + $"pause {(GC.GetTotalPauseDuration() - gcPause0).TotalMilliseconds:F0} ms");
            if (pass == 2)
            {
                // ⚠️ The executor's own split, and the NAMES of every mid-graph readback. MEASURED in
                // the browser worker: drains + readbacks are 59% of a warm synthesis, while the residual
                // alone already matches a whole page-context run - so the round trips ARE the gap. The
                // names are a property of the GRAPH, not the backend, so CUDA names the same culprits in
                // seconds instead of minutes.
                var ex = SpawnDev.ILGPU.ML.Graph.GraphExecutor.CumulativeTotalMs;
                var rbN = SpawnDev.ILGPU.ML.Graph.GraphExecutor.CumulativeReadbackCount;
                var rbMs = SpawnDev.ILGPU.ML.Graph.GraphExecutor.CumulativeReadbackMs;
                var drN = SpawnDev.ILGPU.ML.Graph.GraphExecutor.CumulativeSyncDrainCount;
                var drMs = SpawnDev.ILGPU.ML.Graph.GraphExecutor.CumulativeSyncDrainMs;
                Console.WriteLine($"  executor {ex:F0}ms | readbacks {rbN} ({rbMs:F0}ms) | "
                                + $"drains {drN} ({drMs:F0}ms) | residual {ex - rbMs - drMs:F0}ms");
                var rbNames = SpawnDev.ILGPU.ML.Graph.GraphExecutor.LastRunReadbackNames;
                if (rbNames is { Count: > 0 })
                    Console.WriteLine($"  READBACK NODES ({rbNames.Count}): {string.Join(", ", rbNames)}");

                if (stageBuckets
                    && SpawnDev.ILGPU.ML.Graph.GraphExecutor.CapturedNodeTimingsMs is { } timings)
                {
                    // The stage a node belongs to, from its ONNX name. Coarse on purpose: the question is
                    // "encoder half or generator half", because that is where a placement split would cut.
                    static string Stage(string key)
                    {
                        var name = key[(key.IndexOf('_') + 1)..];
                        name = name[(name.IndexOf('_') + 1)..];
                        if (name.Contains("/generator/")) return "decoder/generator";
                        if (name.StartsWith("/decoder")) return "decoder (pre-generator)";
                        if (name.Contains("/bert")) return "encoder/bert";
                        if (name.Contains("/predictor")) return "encoder/predictor";
                        if (name.StartsWith("/encoder")) return "encoder (other)";
                        return "other";
                    }
                    var byStage = timings.GroupBy(kv => Stage(kv.Key))
                        .Select(g => (Stage: g.Key, Nodes: g.Count(), Ms: g.Sum(x => x.Value)))
                        .OrderByDescending(g => g.Nodes).ToList();
                    var totalNodes = byStage.Sum(g => g.Nodes);
                    var totalMs = byStage.Sum(g => g.Ms);
                    Console.WriteLine($"  STAGES ({totalNodes} timed nodes, {totalMs:F0} ms on this backend):");
                    foreach (var g in byStage)
                        Console.WriteLine($"    {g.Stage,-26} {g.Nodes,5} nodes ({g.Nodes * 100.0 / totalNodes,4:F1}%)"
                                        + $"  {g.Ms,8:F1} ms ({g.Ms * 100.0 / Math.Max(totalMs, 1e-9),4:F1}%)"
                                        + $"  {g.Ms / g.Nodes,6:F3} ms/node");
                    // ⚠️ The browser's cost is ~1.5 ms PER NODE regardless of size, so the node-count
                    // column - not this backend's millisecond column - is what predicts it.
                    Console.WriteLine($"    -> at the browser's ~1.5 ms/node, the node split alone implies "
                                    + string.Join(", ", byStage.Select(g => $"{g.Stage}={g.Nodes * 1.5:F0}ms")));

                    // ⭐ WHICH OPS SURVIVE TO DISPATCH - the list fusion and dispatch-elide have to shorten.
                    // The RAW graph's op census (tools/onnx-opcensus.mjs) counts what the exporter wrote;
                    // this counts what actually costs a crossing, which is a different and much shorter
                    // list. Dispatching 100 Unsqueezes to reshape a 2-element shape vector is 100 browser
                    // crossings for arithmetic the shape interpreter already did on the host.
                    var byOp = timings.GroupBy(kv =>
                        {
                            var k = kv.Key[(kv.Key.IndexOf('_') + 1)..];
                            return k[..k.IndexOf('_')];
                        })
                        .Select(g => (Op: g.Key, Nodes: g.Count(), Ms: g.Sum(x => x.Value)))
                        .OrderByDescending(g => g.Nodes).ToList();
                    Console.WriteLine($"  DISPATCHED OPS ({byOp.Count} distinct):");
                    foreach (var g in byOp.Take(20))
                        Console.WriteLine($"    {g.Op,-22} {g.Nodes,5} nodes  {g.Ms,8:F1} ms  "
                                        + $"{g.Ms / g.Nodes,6:F3} ms/node");
                    var tail20 = byOp.Skip(20).Sum(g => g.Nodes);
                    if (tail20 > 0) Console.WriteLine($"    {"(" + (byOp.Count - 20) + " more)",-22} {tail20,5} nodes");
                }

                Console.WriteLine($"  capture: requested={pipeline.EnableGraphCapture} "
                                + $"status={pipeline.CaptureStatus}");

                var peak = 0f;
                foreach (var s in audio.Samples) { var a = Math.Abs(s); if (a > peak) peak = a; }
                Console.WriteLine($"  peak amplitude {peak:F3}"
                                + (peak < 0.01f ? "  <- SILENCE: the graph ran and produced nothing audible" : ""));
                var wav = Path.GetFullPath($"kokoro-{voiceName}.wav");
                await File.WriteAllBytesAsync(wav, WavBytes(audio.Samples, audio.SampleRate));
                Console.WriteLine($"  wrote {wav}");

                // KOKORO_REF=<file.f32> compares against the onnxruntime reference sample by sample.
                // ⚠️ CORRELATION AS WELL AS ERROR. "max abs diff 2226" says the numbers differ and nothing
                // about HOW - a waveform that is the reference times a constant is a scale bug in one
                // place, while an uncorrelated one is a different computation entirely, and the two need
                // completely different searches.
                var refPath = Environment.GetEnvironmentVariable("KOKORO_REF");
                if (!string.IsNullOrEmpty(refPath) && File.Exists(refPath))
                {
                    var refBytes = await File.ReadAllBytesAsync(refPath);
                    var reference = new float[refBytes.Length / 4];
                    Buffer.BlockCopy(refBytes, 0, reference, 0, refBytes.Length);
                    Console.WriteLine($"  REF {reference.Length} samples vs ours {audio.Samples.Length}");
                    int n = Math.Min(reference.Length, audio.Samples.Length);
                    double maxAbs = 0, sumRR = 0, sumOO = 0, sumRO = 0;
                    int firstBad = -1;
                    for (int i = 0; i < n; i++)
                    {
                        double r = reference[i], o = audio.Samples[i];
                        var d = Math.Abs(r - o);
                        if (d > maxAbs) maxAbs = d;
                        if (firstBad < 0 && d > 1e-3) firstBad = i;
                        sumRR += r * r; sumOO += o * o; sumRO += r * o;
                    }
                    // The middle of the signal separately: an iSTFT's first and last frames divide by a
                    // window envelope that is near zero there, so an edge artefact is a different (and far
                    // smaller) bug than a wrong waveform. Correlation over the interior says which.
                    int lo = n / 10, hi = n - n / 10;
                    double mRR = 0, mOO = 0, mRO = 0, mMax = 0;
                    for (int i = lo; i < hi; i++)
                    {
                        double r = reference[i], o = audio.Samples[i];
                        mRR += r * r; mOO += o * o; mRO += r * o;
                        var d = Math.Abs(r - o); if (d > mMax) mMax = d;
                    }
                    Console.WriteLine($"  REF interior[{lo}..{hi}) max|diff| {mMax:F4}, correlation "
                                    + $"{(mRR > 0 && mOO > 0 ? mRO / Math.Sqrt(mRR * mOO) : 0):F4}");
                    // Correlation per tenth of the signal. A single wrong operator gives a flat profile;
                    // accumulating PHASE drift (the sine source integrates F0 with a CumSum, so any tiny
                    // difference grows without bound) decays monotonically. The two need different fixes,
                    // and one line of output tells them apart.
                    var profile = new List<string>();
                    for (int seg = 0; seg < 10; seg++)
                    {
                        int a = n * seg / 10, b = n * (seg + 1) / 10;
                        double rr = 0, oo = 0, ro = 0;
                        for (int i = a; i < b; i++)
                        {
                            double r = reference[i], o = audio.Samples[i];
                            rr += r * r; oo += o * o; ro += r * o;
                        }
                        profile.Add((rr > 0 && oo > 0 ? ro / Math.Sqrt(rr * oo) : 0).ToString("0.00"));
                    }
                    Console.WriteLine($"  REF correlation by tenth: {string.Join(" ", profile)}");
                    Console.WriteLine($"  REF first 8 ours: {string.Join(" ", audio.Samples.Take(8).Select(v => v.ToString("0.####")))}");
                    Console.WriteLine($"  REF first 8 ref : {string.Join(" ", reference.Take(8).Select(v => v.ToString("0.####")))}");
                    Console.WriteLine($"  REF mid 8 ours  : {string.Join(" ", audio.Samples.Skip(n / 2).Take(8).Select(v => v.ToString("0.####")))}");
                    Console.WriteLine($"  REF mid 8 ref   : {string.Join(" ", reference.Skip(n / 2).Take(8).Select(v => v.ToString("0.####")))}");
                    var corr = sumRR > 0 && sumOO > 0 ? sumRO / Math.Sqrt(sumRR * sumOO) : 0;
                    var scale = sumRR > 0 ? sumRO / sumRR : 0;
                    Console.WriteLine($"  REF max|diff| {maxAbs:F4}, correlation {corr:F4}, "
                                    + $"best-fit ours≈{(scale != 0 ? 1 / scale : 0):F1}x reference, "
                                    + $"first diff>1e-3 at sample {firstBad}");
                }
            }
        }
    }
    finally
    {
        if (!string.IsNullOrEmpty(cmpDir)
            && SpawnDev.ILGPU.ML.Graph.GraphExecutor.CapturedOutputs is { } mine)
        {
            // Our capture keys are "<idx>_<Op>_<tensor name>"; the reference files are the tensor name with
            // the path characters replaced. Match on the sanitised tail so the two line up.
            static string Safe(string s) => new string(s.Select(c =>
                char.IsLetterOrDigit(c) || c is '.' or '_' or '-' ? c : '_').ToArray());
            var byName = new Dictionary<string, float[]>(StringComparer.Ordinal);
            foreach (var kv in mine)
            {
                var tail = kv.Key[(kv.Key.IndexOf('_') + 1)..];
                tail = tail[(tail.IndexOf('_') + 1)..];
                byName[Safe(tail)] = kv.Value;
            }
            foreach (var file in Directory.GetFiles(cmpDir, "*.f32").OrderBy(f => f))
            {
                var key = Path.GetFileNameWithoutExtension(file);
                if (!byName.TryGetValue(key, out var ours)) { Console.WriteLine($"  CMP {key}: not captured"); continue; }
                var rb = await File.ReadAllBytesAsync(file);
                var theirs = new float[rb.Length / 4];
                Buffer.BlockCopy(rb, 0, theirs, 0, rb.Length);
                var cn = Math.Min(ours.Length, theirs.Length);
                double cmax = 0, crr = 0, coo = 0, cro = 0, cdd = 0;
                for (var i = 0; i < cn; i++)
                {
                    double a = ours[i], b2 = theirs[i];
                    var dd = a - b2;
                    cmax = Math.Max(cmax, Math.Abs(dd));
                    crr += b2 * b2; coo += a * a; cro += a * b2; cdd += dd * dd;
                }
                var ccorr = crr > 0 && coo > 0 ? cro / Math.Sqrt(crr * coo) : 1;
                // ⚠️ RELATIVE RMS, not max|diff|. A max is a TAIL statistic over tens of thousands of
                // elements - it cannot separate "float32 noise amplified by an ill-conditioned normalise"
                // from "this operator is wrong". ||ours-ref|| / ||ref|| can: ~1e-6 is float32 working
                // correctly, ~1e-3 is a defect, and the FIRST node where it leaves 1e-6 is the defect.
                var rel = crr > 0 ? Math.Sqrt(cdd / crr) : 0;
                Console.WriteLine($"  CMP {key}: n={cn} (ours {ours.Length}, ref {theirs.Length}) "
                                + $"relRMS={rel:E2} max|diff|={cmax:E2} corr={ccorr:F5}");
                // The three worst elements, by INDEX and by VALUE. A summary statistic says a tensor is
                // wrong; only the values say HOW - "ours 1.5708 vs ref -1.5708" is a sign, "ours NaN" is a
                // domain, "ours 0" is a missing write, and each needs a different search.
                if (rel > 1e-4 && cn > 0)
                {
                    var worst = Enumerable.Range(0, cn)
                        .OrderByDescending(i => Math.Abs(ours[i] - theirs[i])).Take(3);
                    foreach (var i in worst)
                        Console.WriteLine($"      [{i}] ours={ours[i]:G7} ref={theirs[i]:G7}");
                }
            }
        }
        if (!string.IsNullOrEmpty(saveDir)
            && SpawnDev.ILGPU.ML.Graph.GraphExecutor.CapturedOutputs is { } toSave)
        {
            Directory.CreateDirectory(saveDir);
            static string SafeName(string s2) => new string(s2.Select(c =>
                char.IsLetterOrDigit(c) || c is '.' or '_' or '-' ? c : '_').ToArray());
            var written = 0;
            foreach (var kv in toSave)
            {
                // Our capture keys are "<idx>_<Op>_<tensor name>"; strip both prefixes so the file is named
                // by the ONNX tensor, which is what the reference tooling addresses tensors by.
                var tail = kv.Key[(kv.Key.IndexOf('_') + 1)..];
                tail = tail[(tail.IndexOf('_') + 1)..];
                var bytes = new byte[kv.Value.Length * 4];
                Buffer.BlockCopy(kv.Value, 0, bytes, 0, bytes.Length);
                await File.WriteAllBytesAsync(Path.Combine(saveDir, SafeName(tail) + ".f32"), bytes);
                written++;
            }
            Console.WriteLine($"  KOKORO_SAVE wrote {written} tensors to {Path.GetFullPath(saveDir)}");
        }
        if (stats && SpawnDev.ILGPU.ML.Graph.GraphExecutor.CapturedOutputs is { } captured)
        {
            foreach (var kv in captured.OrderBy(k => k.Key, StringComparer.Ordinal))
            {
                float peak = 0; var nan = false;
                foreach (var v in kv.Value)
                {
                    if (float.IsNaN(v) || float.IsInfinity(v)) { nan = true; break; }
                    var a = Math.Abs(v); if (a > peak) peak = a;
                }
                Console.WriteLine($"  STAT {kv.Key} max|v|={(nan ? "NaN/Inf" : peak.ToString("0.####"))}");
            }
        }
        if (!string.IsNullOrEmpty(dumpFilter)
            && SpawnDev.ILGPU.ML.Graph.GraphExecutor.CapturedOutputs is { } dumped)
        {
            foreach (var kv in dumped.Where(k => k.Key.Contains(dumpFilter, StringComparison.OrdinalIgnoreCase))
                                     .OrderBy(k => k.Key))
            {
                var vals = kv.Value.Take(48).Select(v => v.ToString("0.###"));
                Console.WriteLine($"  DUMP {kv.Key} [{kv.Value.Length}] = {string.Join(" ", vals)}"
                                + (kv.Value.Length > 48 ? " ..." : ""));
            }
        }
        kacc?.Dispose(); kctx?.Dispose();
    }
    return 0;

    // Minimal 16-bit PCM WAV, so the result can be LISTENED TO. An amplitude check proves the graph
    // produced signal; only a human ear proves it produced the right words.
    static byte[] WavBytes(float[] samples, int rate)
    {
        var data = new byte[samples.Length * 2];
        for (var i = 0; i < samples.Length; i++)
        {
            var v = (short)Math.Clamp(samples[i] * short.MaxValue, short.MinValue, short.MaxValue);
            data[i * 2] = (byte)(v & 0xFF);
            data[i * 2 + 1] = (byte)((v >> 8) & 0xFF);
        }
        using var ms = new MemoryStream();
        using var w = new BinaryWriter(ms);
        w.Write("RIFF"u8.ToArray()); w.Write(36 + data.Length); w.Write("WAVE"u8.ToArray());
        w.Write("fmt "u8.ToArray()); w.Write(16); w.Write((short)1); w.Write((short)1);
        w.Write(rate); w.Write(rate * 2); w.Write((short)2); w.Write((short)16);
        w.Write("data"u8.ToArray()); w.Write(data.Length); w.Write(data);
        w.Flush();
        return ms.ToArray();
    }
}

// Investigation diagnostic (NOT a PMT-substitute test runner): CPU-vs-CUDA per-node
// bisection for the CPU-backend style-transfer correctness bug.
// Investigation diagnostic (NOT a PMT test): splits a model's cost on the Velocity CPU accelerator into session
// creation, the first run (kernel compile + run) and warm runs, to price an ILGPU optimization level.
//   dotnet <DemoConsole.dll> OPTCOST <model.onnx> <C,H,W input dims> [runs]
//   env ML_ILGPU_OPT=O0|O1|O2 picks the level (unset = the library default), OPTCOST_PEROP=1 times every node of the last run
// 2026-10-30, ILGPU 5.4.12, style-mosaic 3,224,224: warm 2.5 s at O1, 4.4 s at O2 - all of it in the naive Conv2DImpl.
if (args.Length > 2 && args[0] == "OPTCOST")
{
    var cdims = args[2].Split(',').Select(int.Parse).ToArray();
    var cruns = args.Length > 3 ? int.Parse(args[3]) : 4;
    var csw = System.Diagnostics.Stopwatch.StartNew();
    var copt = Environment.GetEnvironmentVariable("ML_ILGPU_OPT");
    var cbuilder = MLContext.Create();
    if (!string.IsNullOrEmpty(copt)) cbuilder = cbuilder.Optimize(Enum.Parse<OptimizationLevel>(copt));
    using var cctx = cbuilder.ToContext();
    using var cacc = MLContext.CreateCpuAccelerator(cctx);
    var tCtx = csw.Elapsed.TotalMilliseconds; csw.Restart();
    using var csession = InferenceSession.CreateFromOnnx(cacc, await File.ReadAllBytesAsync(args[1]));
    var tSession = csw.Elapsed.TotalMilliseconds;
    var cin = new float[cdims.Aggregate(1, (a, b) => a * b)];
    for (var i = 0; i < cin.Length; i++) cin[i] = (i % 255) / 255f;
    using var cbuf = cacc.Allocate1D<float>(cin.Length);
    cbuf.View.CopyFromCPU(cin);
    var cinputs = new Dictionary<string, Tensor> { [csession.InputNames[0]] = new Tensor(cbuf.View, new[] { 1 }.Concat(cdims).ToArray()) };
    Console.WriteLine($"OPTCOST {Path.GetFileName(Path.GetDirectoryName(args[1]))} on {cacc.AcceleratorType} opt={Environment.GetEnvironmentVariable("ML_ILGPU_OPT") ?? "(default)"} "
                    + $"context {tCtx:F0} ms, session {tSession:F0} ms");
    var cperOp = Environment.GetEnvironmentVariable("OPTCOST_PEROP") == "1";
    for (var r = 0; r < cruns; r++)
    {
        // the last run (warm) attributes GPU time per node: PerOpSync makes each node's time its own drain
        var attribute = cperOp && r == cruns - 1;
        if (attribute) { SpawnDev.ILGPU.ML.Graph.GraphExecutor.PerOpSync = true; SpawnDev.ILGPU.ML.Graph.GraphExecutor.CapturedNodeTimingsMs = new(); }
        csw.Restart();
        var cout = await csession.RunAsync(cinputs);
        await cacc.SynchronizeAsync();
        Console.WriteLine($"OPTCOST run {r}{(attribute ? " (per-op sync)" : "")}: {csw.Elapsed.TotalMilliseconds:F0} ms (output {cout[csession.OutputNames[0]].ElementCount} elements)");
        if (attribute)
        {
            var t = SpawnDev.ILGPU.ML.Graph.GraphExecutor.CapturedNodeTimingsMs!;
            foreach (var g in t.GroupBy(kv => kv.Key.Split('_')[1]).OrderByDescending(g => g.Sum(kv => kv.Value)))
                Console.WriteLine($"OPTCOST op {g.Key,-22} {g.Sum(kv => kv.Value),8:F0} ms x{g.Count()}");
            foreach (var kv in t.OrderByDescending(kv => kv.Value).Take(8))
                Console.WriteLine($"OPTCOST node {kv.Key,-50} {kv.Value,8:F1} ms");
            SpawnDev.ILGPU.ML.Graph.GraphExecutor.PerOpSync = false; SpawnDev.ILGPU.ML.Graph.GraphExecutor.CapturedNodeTimingsMs = null;
        }
    }
    return 0;
}

if (args.Length > 0 && args[0] == "STYLEBISECT")
{
    await StyleBisect.Run(args);
    return 0;
}

// Investigation diagnostic (NOT a PMT test): tight-loop repro for the intermittent CPU-backend
// non-determinism in GGUFDecodeKVCache. Discriminates which path (full-recompute shared kernels
// vs decode-specific) is non-deterministic. Usage: KVRACE [iters] [CPU|Cuda|OpenCL]
// Investigation diagnostic (NOT a PMT test): prices SystemOne behavioral-clone training per backend - the
// CPU/Wasm lanes timed out SystemOne_Snake_BehavioralClone_AgreesWithTeacher at 300 s while CUDA ran it in 3 s.
// Splits a TrainStep's cost into (kernel-launch overhead x launches) vs everything else.
// Usage: SNAKEPROF [CPU|Cuda|OpenCL] [steps]
if (args.Length > 0 && args[0] == "SNAKEPROF")
{
    string backend = args.Length > 1 ? args[1] : "CPU";
    int steps = args.Length > 2 && int.TryParse(args[2], out var sn) ? sn : 64;
    ILGPU.Runtime.CPU.CPUAccelerator.DisableLaneLoop = Environment.GetEnvironmentVariable("SNAKEPROF_LANELOOP") == "0";
    using var ctx = MLContext.CreateContext();
    using Accelerator acc = backend switch
    {
        "Cuda" => ctx.CreateCudaAccelerator(0),
        "OpenCL" => ILGPU.Runtime.OpenCL.CLContextExtensions.CreateCLAccelerator(ctx, 0),
        _ => MLContext.CreateCpuAccelerator(ctx),
    };
    using var head = SpawnDev.ILGPU.ML.Demo.Shared.Games.Snake.SnakeSystemOneSpec.CreateHead(acc);
    var (inputs, labels, count) = SpawnDev.ILGPU.ML.Demo.Shared.Games.Snake.SnakeSystemOneTrainer.CollectDataset(1024, seed: 7);
    int bs = 32, dim = head.StateDim;
    var bIn = new float[bs * dim]; var bLab = new int[bs];
    Array.Copy(inputs, bIn, bIn.Length); Array.Copy(labels, bLab, bs);
    head.TrainStep(bIn, bLab, bs, 0.05f); await head.FlushAsync();   // warm: kernel compile
    var sw = System.Diagnostics.Stopwatch.StartNew();
    for (int i = 0; i < steps; i++) { head.TrainStep(bIn, bLab, bs, 0.05f); if ((i + 1) % 8 == 0) await head.FlushAsync(); }
    await head.FlushAsync();
    double stepMs = sw.Elapsed.TotalMilliseconds / steps;
    // Bit-level fingerprint of the trained head (last loss + probabilities on a fixed probe) so two runs -
    // e.g. CPU lane loop on vs off (SNAKEPROF_LANELOOP=0) - can be compared exactly, not by eye.
    float lastLoss = await head.ReadLastLossAsync(bs);
    var probs = await head.PredictProbsAsync(bIn.AsSpan(0, dim).ToArray());
    Console.WriteLine($"[SNAKEPROF] fingerprint loss=0x{BitConverter.SingleToInt32Bits(lastLoss):X8} ({lastLoss:G9}) probs=" +
                      string.Join(",", probs.Select(p => $"0x{BitConverter.SingleToInt32Bits(p):X8}")));
    var ew = new SpawnDev.ILGPU.ML.ElementWiseKernels(acc);
    using var a = acc.Allocate1D<float>(32); using var b = acc.Allocate1D<float>(32);
    ew.Scale(a.View, b.View, 32, 1f); await acc.SynchronizeAsync();
    int launches = 2000;
    sw.Restart();
    for (int i = 0; i < launches; i++) ew.Scale(a.View, b.View, 32, 1f);
    await acc.SynchronizeAsync();
    double launchMs = sw.Elapsed.TotalMilliseconds / launches;
    Console.WriteLine($"[SNAKEPROF] {acc.AcceleratorType} {acc.Name}: TrainStep {stepMs:F3} ms/step ({steps} steps) | " +
                      $"trivial 32-elem launch {launchMs:F4} ms | step = {stepMs / launchMs:F1} launch-equivalents | " +
                      $"projected full BC (10,240 steps) {stepMs * 10240 / 1000:F0} s");
    return 0;
}

if (args.Length > 0 && args[0] == "KVRACE")
{
    int iters = args.Length > 1 && int.TryParse(args[1], out var n) ? n : 200;
    string backend = args.Length > 2 ? args[2] : "CPU";
    SpawnDev.ILGPU.ML.Demo.Shared.UnitTests.MLTestBase harness = backend switch
    {
        "Cuda" => new SpawnDev.ILGPU.ML.DemoConsole.UnitTests.CudaTests(),
        "OpenCL" => new SpawnDev.ILGPU.ML.DemoConsole.UnitTests.OpenCLTests(),
        _ => new SpawnDev.ILGPU.ML.DemoConsole.UnitTests.CPUTests(),
    };
    await harness.DiagnoseKVDecodeRace(iters);
    return 0;
}

// Investigation diagnostic (NOT a PMT test): isolates the CPU shared-memory tree reduction (the GEMV
// mechanism) and stresses it for determinism — the CPU analog of the Wasm stale-read visibility bug.
// Usage: SHMEMRACE [reps] [CPU|Cuda|OpenCL]
if (args.Length > 0 && args[0] == "SHMEMRACE")
{
    int reps = args.Length > 1 && int.TryParse(args[1], out var n) ? n : 2000;
    string backend = args.Length > 2 ? args[2] : "CPU";
    SpawnDev.ILGPU.ML.Demo.Shared.UnitTests.MLTestBase harness = backend switch
    {
        "Cuda" => new SpawnDev.ILGPU.ML.DemoConsole.UnitTests.CudaTests(),
        "OpenCL" => new SpawnDev.ILGPU.ML.DemoConsole.UnitTests.OpenCLTests(),
        _ => new SpawnDev.ILGPU.ML.DemoConsole.UnitTests.CPUTests(),
    };
    await harness.DiagnoseSharedMemReduction(reps);
    return 0;
}

// Investigation diagnostic (NOT a PMT test): prices the InstanceNorm PASS 1 LAUNCH SHAPE - one thread
// per (N,C) slice, each looping `spatial` twice serially. On 2026-09-15 that dispatch tripped the
// Windows TDR on WebGPU (DXGI_ERROR_DEVICE_HUNG) and the device loss took the whole WebGPU lane with
// it (345 downstream DEVICE_REMOVED). A scoped re-run PASSED, so pass/fail cannot settle it - only the
// dispatch duration can. See MLTestBase.InstanceNormPass1Diagnostic.
// Usage: INORMBENCH [Cuda|OpenCL|CPU] [reps]
if (args.Length > 0 && args[0] == "INORMBENCH")
{
    string backend = args.Length > 1 ? args[1] : "Cuda";
    int reps = args.Length > 2 && int.TryParse(args[2], out var ib) ? ib : 20;
    SpawnDev.ILGPU.ML.Demo.Shared.UnitTests.MLTestBase harness = backend switch
    {
        "Cuda" => new SpawnDev.ILGPU.ML.DemoConsole.UnitTests.CudaTests(),
        "OpenCL" => new SpawnDev.ILGPU.ML.DemoConsole.UnitTests.OpenCLTests(),
        _ => new SpawnDev.ILGPU.ML.DemoConsole.UnitTests.CPUTests(),
    };
    await harness.DiagnoseInstanceNormPass1(reps);
    return 0;
}

// Investigation diagnostic (NOT a PMT test): runs the REAL committed
// GGUFDecodeKVCache_IncrementalMatchesFullRecompute test method directly on the chosen backend in a
// plain console (null SynchronizationContext) with wall-clock timing + PID print. If it blocks here
// too, the CPU hang is a genuine deadlock/block, NOT an NUnit-sync-context artifact. Capture the hung
// managed stacks externally: dotnet-stack report -p <PID>. Usage: KVTEST [CPU|Cuda|OpenCL]
if (args.Length > 0 && args[0] == "KVTEST")
{
    string backend = args.Length > 1 ? args[1] : "CPU";
    SpawnDev.ILGPU.ML.Demo.Shared.UnitTests.MLTestBase harness = backend switch
    {
        "Cuda" => new SpawnDev.ILGPU.ML.DemoConsole.UnitTests.CudaTests(),
        "OpenCL" => new SpawnDev.ILGPU.ML.DemoConsole.UnitTests.OpenCLTests(),
        _ => new SpawnDev.ILGPU.ML.DemoConsole.UnitTests.CPUTests(),
    };
    Console.WriteLine($"[KVTEST:{backend}] PID={Environment.ProcessId} running GGUFDecodeKVCache_IncrementalMatchesFullRecompute (real committed test)...");
    var sw = System.Diagnostics.Stopwatch.StartNew();
    await harness.GGUFDecodeKVCache_IncrementalMatchesFullRecompute();
    Console.WriteLine($"[KVTEST:{backend}] COMPLETED OK in {sw.ElapsedMilliseconds} ms");
    return 0;
}

// Catch ILGPU assertion failures (CPU backend bounds checks) that would
// otherwise show "unknown hard error" dialogs and kill the process.
// Write a proper TEST: JSON line so PlaywrightMultiTest captures the error.
AppDomain.CurrentDomain.UnhandledException += (_, e) =>
{
    var errMsg = e.ExceptionObject?.ToString() ?? "Unknown fatal error";
    if (errMsg.Length > 500) errMsg = errMsg[..500];
    var testName = args.Length > 0 ? args[0] : "Unknown";
    var parts = testName.Split('.');
    var json = JsonSerializer.Serialize(new
    {
        TestName = testName,
        TestTypeName = parts.Length > 0 ? parts[0] : testName,
        TestMethodName = parts.Length > 1 ? parts[1] : testName,
        ResultText = "Error",
        Result = 1,
        State = 2,
        Duration = 0,
        Error = errMsg,
        StackTrace = ""
    });
    Console.WriteLine($"TEST: {json}");
    Console.Out.Flush();
    Environment.Exit(2);
};

try
{
    // a process that runs one test finds it by its name; listing every test first took about a second of each process in SpawnDev.ILGPU
    await ConsoleRunner.Run(args, new UnitTestRunner(args.Length == 0));
}
catch (Exception ex)
{
    Console.Error.WriteLine(ex);
    return 1;
}
return 0;
