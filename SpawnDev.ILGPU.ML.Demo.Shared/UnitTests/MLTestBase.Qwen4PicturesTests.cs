using System.Text.Json;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    // Pictures among the tokens of Qwen4, on the tiny model with an MTP block and a sparse attention that selects from 12 tokens on. Two pictures of 2 x 3 and 3 x 2 tokens stand in 30 tokens; their rows are random
    // numbers. The expected values come from numpy (tools/qwen4exp-ref/make_synthetic_gguf.py --mtp), whose positions follow transformers' get_rope_index and llama.cpp's M-RoPE.

    /// <summary>The logits of every position and those of the MTP block, for the whole context in one run and for runs that begin and end before, in and behind the pictures.</summary>
    [TestMethod(Timeout = 600000)]
    public async Task Qwen4Pictures_InTheContext_MatchReference() => await RunTest(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator);
        using var _simt = PinSimtGemm();
        var (session, kv, expected, tokens) = await LoadQwen4Mtp(accelerator, lastPositionLogits: false, pictures: true);
        using var _s = session; using var _k = kv; var values = new List<MemoryBuffer1D<float, Stride1D.Dense>>(); double worst = 0, worstMtp = 0;
        try
        {
            var pictures = new List<ContextPictures.Picture>();
            foreach (var p in expected.GetProperty("pictures").EnumerateArray())
            {
                values.Add(accelerator.Allocate1D(p.GetProperty("values").EnumerateArray().Select(v => v.GetSingle()).ToArray()));
                pictures.Add(new(p.GetProperty("start").GetInt32(), p.GetProperty("rows").GetInt32(), p.GetProperty("columns").GetInt32(), values[^1].View));
            }
            var want = expected.GetProperty("logits").EnumerateArray().Select(r => r.EnumerateArray().Select(v => v.GetSingle()).ToArray()).ToArray();
            var wantMtp = expected.GetProperty("mtp").EnumerateArray().Select(r => r.EnumerateArray().Select(v => v.GetSingle()).ToArray()).ToArray();
            // where the runs end: all at once; at the pictures' edges; inside them; and the text behind the last one token by token
            var orders = new List<int[]> { new[] { 30 }, new[] { 5, 11, 15, 21, 30 }, new[] { 7, 9, 18, 24, 30 }, new[] { 22, 23, 24, 25, 26, 27, 28, 29, 30 } };
            // the last order a second time with steps as a recording has them: from the first block of the sparse attention that begins behind the pictures
            foreach (var (ends, alike) in (accelerator.AcceleratorType == AcceleratorType.CPU ? orders.Skip(2) : orders.AsEnumerable()).Select(o => (o, false)).Append((orders[3], true)))
            {
                string how = $"runs to {string.Join(", ", ends)}{(alike ? ", as recorded" : "")}"; int at = 0, alikeBefore = session.AlikeBlockSteps; MemoryBuffer1D<float, Stride1D.Dense>? last = null;
                session.ResetGGUFDecode(); session.SetPictures(pictures);
                foreach (int end in ends)
                {
                    int n = end - at; using var ids = accelerator.Allocate1D(tokens[at..end].Select(i => (float)i).ToArray()); var x = new Tensor(ids.View, new[] { 1, n }, "input_ids");
                    SpawnDev.ILGPU.ML.Operators.BlockSelectOperator.EveryStepAlike = alike; Dictionary<string, Tensor> o;
                    try { o = await session.RunDecodeStepAsync(new() { ["input_ids"] = x }); } finally { SpawnDev.ILGPU.ML.Operators.BlockSelectOperator.EveryStepAlike = false; }
                    var got = await ReadTensor(accelerator, o["logits"]); int vocab = got.Length / n;
                    for (int r = 0; r < n; r++) for (int v = 0; v < vocab; v++)
                    {
                        double d = Math.Abs(got[r * vocab + v] - want[at + r][v]); worst = Math.Max(worst, d);
                        if (!(d < 1e-4)) throw new Exception($"{how}: logit {v} of token {at + r} is {got[r * vocab + v]}, expected {want[at + r][v]}");
                    }
                    // the MTP block over the same tokens: each takes the trunk's residual of the one before
                    var h = o[session.TrunkResidualName!]; int wide = h.Shape[^1];
                    using (var shifted = accelerator.Allocate1D<float>((long)n * wide))
                    {
                        if (last == null) shifted.View.SubView(0, wide).MemSetToZero(); else shifted.View.SubView(0, wide).CopyFrom(last.View);
                        if (n > 1) shifted.View.SubView(wide, (n - 1L) * wide).CopyFrom(h.Data.SubView(0, (n - 1L) * wide));
                        last ??= accelerator.Allocate1D<float>(wide); last.View.CopyFrom(h.Data.SubView((n - 1L) * wide, wide));
                        var draft = await ReadTensor(accelerator, (await session.RunMtpAsync(x, new Tensor(shifted.View, new[] { 1, n, wide }, "h"), at)).Logits);
                        for (int v = 0; v < draft.Length; v++)
                        {
                            double d = Math.Abs(draft[v] - wantMtp[end - 1][v]); worstMtp = Math.Max(worstMtp, d);
                            if (!(d < 1e-4)) throw new Exception($"{how}: the MTP block's logit {v} at token {end - 1} is {draft[v]}, expected {wantMtp[end - 1][v]}");
                        }
                    }
                    at = end;
                }
                last?.Dispose(); int ran = session.AlikeBlockSteps - alikeBefore;
                if (alike != ran > 0) throw new Exception($"{how}: {ran} steps of a sparse-attention block as a recording has them");
            }
            Console.WriteLine($"[qwen4 pictures] {accelerator.AcceleratorType}: 30 tokens with two pictures match the reference, largest error {worst:E2}, the MTP block's {worstMtp:E2}");
        }
        finally { session.DisableGGUFDecode(); foreach (var v in values) v.Dispose(); }
    });

    /// <summary>
    /// The angle tables of one context after another: right values, also in a buffer that is longer than needed, no buffer disposed (work of a cancelled answer may still be queued on it) and no more of them than the
    /// largest context needed. Within a context a block table that was outgrown is not written again.
    /// </summary>
    [TestMethod]
    public async Task ContextPictures_Tables_AreKeptAndFilledAgain() => await RunTest(async accelerator =>
    {
        using var pictures = new ContextPictures(accelerator) { Sections = (5, 5) }; using var values = accelerator.Allocate1D<float>(64); const int rotary = 32; const float theta = 1e6f; int most = 0;
        async Task Check(ArrayView1D<float, Stride1D.Dense> table, int first, int count, int stride)
        {
            var got = await table.SubView(0, count * rotary).CopyToHostAsync(); var want = pictures.Angles(first, count, stride, rotary, theta);
            for (int i = 0; i < want.Length; i++) if (got[i] != want[i]) throw new Exception($"angle {i % rotary} of token {first + i / rotary * stride}: {got[i]}, expected {want[i]}");
        }
        for (int context = 0; context < 6; context++)
        {
            pictures.Set(new[] { new ContextPictures.Picture(3 + context, 2, 3 + context % 2, values.View), new ContextPictures.Picture(40, 3, 2, values.View) });
            int length = context % 2 == 0 ? 50 : 20; var small = pictures.BlockTable(0, 9, 4, rotary, theta);
            await Check(pictures.Table(0, length, rotary, theta), 0, length, 1);
            var large = pictures.BlockTable(500, 40, 4, rotary, theta);        // more than the first table has
            await Check(pictures.Table(2, 7, rotary, theta), 2, 7, 1); await Check(small, 0, 9, 4); await Check(large, 500 * 4, 40, 4);
            if (context == 1) most = pictures.Buffers; else if (context > 1 && pictures.Buffers > most) throw new Exception($"context {context}: {pictures.Buffers} buffers, {most} were enough before");
        }
    });

    /// <summary>A session loaded for pictures gives text the bits it has in one that is not, before a picture was set and after one was forgotten.</summary>
    [TestMethod(Timeout = 600000)]
    public async Task Qwen4Pictures_TextAlone_KeepsItsBits() => await RunTest(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator);
        using var _simt = PinSimtGemm();
        var (plain, kv1, _, tokens) = await LoadQwen4Mtp(accelerator); var (able, kv2, _, _) = await LoadQwen4Mtp(accelerator, pictures: true);
        using var _1 = plain; using var _2 = able; using var _3 = kv1; using var _4 = kv2; tokens = tokens.Select(t => t == 7 ? 8 : t).ToArray();
        try
        {
            if (plain.TakesPictures || !able.TakesPictures) throw new Exception("pictures are for the session that asks for them");
            async Task<List<float[]>> Run(InferenceSession s)
            {
                var all = new List<float[]>(); s.ResetGGUFDecode();
                foreach (var part in new[] { tokens[..14], tokens[14..15], tokens[15..16], tokens[16..19] })
                {
                    using var ids = accelerator.Allocate1D(part.Select(i => (float)i).ToArray());
                    all.Add(await ReadTensor(accelerator, (await s.RunDecodeStepAsync(new() { ["input_ids"] = new Tensor(ids.View, new[] { 1, part.Length }, "input_ids") }))["logits"]));
                }
                return all;
            }
            void Same(List<float[]> a, List<float[]> b, string when) { for (int i = 0; i < a.Count; i++) for (int v = 0; v < a[i].Length; v++) if (BitConverter.SingleToInt32Bits(a[i][v]) != BitConverter.SingleToInt32Bits(b[i][v])) throw new Exception($"{when}: run {i}, logit {v} is {b[i][v]}, without the option {a[i][v]}"); }
            var want = await Run(plain); Same(want, await Run(able), "no picture yet");
            using var rows = accelerator.Allocate1D(Enumerable.Range(0, 1 << 14).Select(i => i % 7 - 3f).ToArray());
            able.ResetGGUFDecode(); able.SetPictures(new[] { new ContextPictures.Picture(2, 2, 2, rows.View) });
            using (var ids = accelerator.Allocate1D(tokens[..14].Select(i => (float)i).ToArray()))
            {
                var other = await ReadTensor(accelerator, (await able.RunDecodeStepAsync(new() { ["input_ids"] = new Tensor(ids.View, new[] { 1, 14 }, "input_ids") }))["logits"]);
                if (other.Zip(want[0]).Max(p => Math.Abs(p.First - p.Second)) < 1e-2) throw new Exception("a picture changed nothing");
            }
            Same(want, await Run(able), "after a picture");
        }
        finally { plain.DisableGGUFDecode(); able.DisableGGUFDecode(); }
    });

    /// <summary>
    /// GgufGenerator with pictures in the prompt: an answer is the one of a generator that starts afresh, for a second picture of the same size (whose tokens have the same ids as the first one's), for a follow-up that
    /// goes on behind the picture, for prompts in parts that end inside it, and with drafts. A prompt and its pictures that do not fit together are refused.
    /// </summary>
    [TestMethod(Timeout = 600000)]
    public async Task Qwen4Pictures_Generator_TellsPicturesApart() => await RunTest(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator);
        using var _simt = PinSimtGemm();
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var bytes = await http.GetByteArrayAsync("test-models/qwen4exp-tiny-mtp.gguf"); bool few = accelerator.AcceleratorType == AcceleratorType.CPU;
        var model = GGUF.GGUFParser.ParseHeader(new MemoryStream(bytes)); int width = (int)model.EmbeddingLength, pad = (int)model.GetMetadataInt("qwen4exp.ple.image_token_id");
        async Task<Pipelines.GgufGenerator> Make(bool drafts)
        {
            // the session is made for pictures, their rows are made up (with a tower: Qwen4Pictures_TowerAndModel_InOneGenerator)
            var session = await InferenceSession.CreateFromGGUFStreamAsync(accelerator, new MemoryStream(bytes), parsedHeader: null, lastPositionLogits: true, withMtp: drafts, withPictures: true);
            return new Pipelines.GgufGenerator(session, accelerator, model, 128);
        }
        Pipelines.EncodedPicture Picture(int seed, int rows, int columns)
        {
            var r = new Random(seed); return new Pipelines.EncodedPicture(accelerator.Allocate1D(Enumerable.Range(0, rows * columns * width).Select(_ => (float)(r.NextDouble() * 3 - 1.5)).ToArray()), rows, columns, $"picture {seed}");
        }
        var rnd = new Random(21); int[] Ids(int n) => Enumerable.Range(0, n).Select(_ => { int t; do t = rnd.Next(8, 512); while (t == pad); return t; }).ToArray();
        using var one = Picture(1, 4, 5); using var two = Picture(2, 4, 5); using var small = Picture(3, 2, 2);
        int[] start = Ids(18), question = Ids(4), next = Ids(3); int[] prompt = start.Concat(new[] { pad }).Concat(question).ToArray(); bool saved = Pipelines.GgufGenerator.EnablePrefixCache;
        var config = new Preprocessing.GenerationConfig { MaxNewTokens = few ? 4 : 8 };
        var sessions = new List<InferenceSession>();
        try
        {
            Pipelines.GgufGenerator.EnablePrefixCache = true;
            using var fresh = await Make(false); sessions.Add(fresh.Session);
            async Task<int[]> Want(int[] p, params Pipelines.EncodedPicture[] pictures) { Pipelines.GgufGenerator.EnablePrefixCache = false; try { return (await fresh.GenerateAsync(p, config, pictures: pictures)).GeneratedTokenIds; } finally { Pipelines.GgufGenerator.EnablePrefixCache = true; } }
            void Same(int[] got, int[] want, string what) { if (!got.SequenceEqual(want)) throw new Exception($"{what}: {string.Join(" ", got)}, afresh {string.Join(" ", want)}"); }
            int[] text = Ids(45); var wantText = (await fresh.GenerateFirstTokenIdsAsync(text, config)).ids;       // before it has seen a picture
            int[] fork = start.Concat(Ids(27)).ToArray(); var wantFork = few ? null : (await fresh.GenerateFirstTokenIdsAsync(fork, config)).ids;
            var wantOne = await Want(prompt, one); var wantTwo = await Want(prompt, two);
            if (wantOne.SequenceEqual(wantTwo)) throw new Exception("the two pictures give one answer: this tests nothing");
            foreach (var (drafts, chunk) in few ? new[] { (true, 7) } : new[] { (false, int.MaxValue), (false, 7), (true, int.MaxValue), (true, 7) })
            {
                using var gen = await Make(drafts); sessions.Add(gen.Session); gen.Session.PromptChunk = chunk; string how = $"drafts {drafts}, parts of {chunk}";
                if (drafts) gen.ConfigureRounds = r => { r.Sure = 0; r.Most = 3; };
                Same((await gen.GenerateAsync(prompt, config, pictures: new[] { one })).GeneratedTokenIds, wantOne, $"{how}, the first picture");
                Same((await gen.GenerateAsync(prompt, config, pictures: new[] { two })).GeneratedTokenIds, wantTwo, $"{how}, another picture of its size");
                if (gen.LastReusedPrefix > start.Length) throw new Exception($"{how}: {gen.LastReusedPrefix} tokens of the first picture's prompt were used for the second");
                // the next turn, with a second picture: on from where the answer ended
                var follow = prompt.Concat(wantTwo).Concat(next).Concat(new[] { pad }).Concat(question).ToArray();
                Same((await gen.GenerateAsync(follow, config, pictures: new[] { two, small })).GeneratedTokenIds, await Want(follow, two, small), $"{how}, a follow-up with a second picture");
                if (gen.LastReusedPrefix < prompt.Length + 19) throw new Exception($"{how}: the follow-up went on from token {gen.LastReusedPrefix}, not from behind the answer");
                if (drafts && gen.LastDrafts == null) throw new Exception($"{how}: no drafts");
            }
            async Task Refused(Func<Task> run, string what) { try { await run(); } catch (Exception e) when (e is ArgumentException or InvalidOperationException) { return; } throw new Exception($"{what} was not refused"); }
            await Refused(() => fresh.GenerateAsync(prompt, config, pictures: new[] { one, two }), "a picture without a place");
            await Refused(() => fresh.GenerateAsync(question, config, pictures: new[] { one }), "a prompt without a place");
            using var large = Picture(4, 12, 12);
            await Refused(() => fresh.GenerateAsync(prompt, config, pictures: new[] { large }), "a picture larger than the context");
            await Want(prompt, one); Same((await fresh.GenerateFirstTokenIdsAsync(text, config)).ids, wantText, "text alone after a prompt with a picture");
            // text that shares its beginning with the prompt and goes on where the picture was: an empty context forgets the pictures by itself, one that is gone on with does not
            if (wantFork != null)
            {
                fresh.PlacesToGoOn = _ => (0, start.Length); await fresh.GenerateAsync(prompt, config, pictures: new[] { one });
                Same((await fresh.GenerateFirstTokenIdsAsync(fork, config)).ids, wantFork, "text in the place of the picture");
                if (fresh.LastReusedPrefix != start.Length) throw new Exception($"the text went on from token {fresh.LastReusedPrefix}, not from {start.Length}: this tests nothing");
            }
            Console.WriteLine($"[qwen4 pictures] {accelerator.AcceleratorType}: pictures of one size get their own answers, follow-ups go on behind them");
        }
        finally { Pipelines.GgufGenerator.EnablePrefixCache = saved; foreach (var s in sessions) s.Dispose(); }
    });

    /// <summary>
    /// In a browser the steps behind a picture are recorded and replayed (until 2026-12-29 they were not, and recording stayed off for the whole session, for later chats without a picture too: 1.7 tokens a second instead of 3.8, measured
    /// by Lore). The answers are those of a generator that never records: about a picture, about another of its size, for a follow-up, and for text alone.
    /// </summary>
    [TestMethod(Timeout = 600000)]
    public async Task Qwen4Pictures_StepsBehindAPicture_AreRecorded() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.WebGPU) throw new UnsupportedTestException("recorded steps: WebGPU");
        RequireAtomicsAndScatter(accelerator); using var _simt = PinSimtGemm(); var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        // the wide model: the tiny one's experts do not run in one launch, so no step of it can be recorded, with a picture or without. Its header does not name the pictures' token, which only the generator asks for
        var bytes = await http.GetByteArrayAsync("test-models/qwen4exp-wide.gguf"); const int pad = 7; var model = GGUF.GGUFParser.ParseHeader(new MemoryStream(bytes)); model.Metadata["qwen4exp.ple.image_token_id"] = (uint)pad; int width = (int)model.EmbeddingLength;
        async Task<Pipelines.GgufGenerator> Make(bool record) => new(await InferenceSession.CreateFromGGUFStreamAsync(accelerator, new MemoryStream(bytes), parsedHeader: null, lastPositionLogits: true, withPictures: true), accelerator, model, 128) { EnableWebGPUDecodeCapture = record };
        Pipelines.EncodedPicture Picture(int seed) { var r = new Random(seed); return new(accelerator.Allocate1D(Enumerable.Range(0, 20 * width).Select(_ => (float)(r.NextDouble() * 3 - 1.5)).ToArray()), 4, 5, $"picture {seed}"); }
        var rnd = new Random(22); int[] Ids(int n) => Enumerable.Range(0, n).Select(_ => { int t; do t = rnd.Next(8, 512); while (t == pad); return t; }).ToArray();
        using var one = Picture(1); using var two = Picture(2); int[] prompt = Ids(17).Append(pad).Concat(Ids(3)).ToArray(), text = Ids(21); var config = new Preprocessing.GenerationConfig { MaxNewTokens = 24 };
        var plain = await Make(false); var recorded = await Make(true); var s1 = plain.Session; var s2 = recorded.Session;
        try
        {
            async Task<int[]> Same(string what, int[] p, params Pipelines.EncodedPicture[] pictures)
            {
                var want = (await plain.GenerateAsync(p, config, pictures: pictures)).GeneratedTokenIds; var got = (await recorded.GenerateAsync(p, config, pictures: pictures)).GeneratedTokenIds;
                if (!got.SequenceEqual(want)) throw new Exception($"{what}: {string.Join(" ", got)}, without a recording {string.Join(" ", want)}");
                if (!recorded.EnableWebGPUDecodeCapture) throw new Exception($"{what}: recording was given up for good"); if (recorded.RecordingMs == null) throw new Exception($"{what}: no step was recorded"); return want;
            }
            var answer = await Same("a picture", prompt, one); var other = await Same("another picture of its size", prompt, two); if (answer.SequenceEqual(other)) throw new Exception("the two pictures give one answer: this tests nothing");
            await Same("a follow-up", prompt.Concat(other).Concat(Ids(5)).ToArray(), two); await Same("text alone", text); await Same("the first picture again", prompt, one);
            Console.WriteLine("[qwen4 pictures] recorded steps behind pictures: the same answers");
        }
        finally { plain.Dispose(); recorded.Dispose(); s1.Dispose(); s2.Dispose(); }
    });

    /// <summary>
    /// Tower and language model in one generator, as an application has them: loaded together, two pictures encoded, an answer about each. The answers are those of a tower and a model that were loaded on their own, the
    /// generator counts the device memory of both, and gives it back when it is disposed.
    /// </summary>
    [TestMethod(Timeout = 600000)]
    public async Task Qwen4Pictures_TowerAndModel_InOneGenerator() => await RunTest(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator);
        using var _simt = PinSimtGemm();
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var bytes = await http.GetByteArrayAsync("test-models/qwen4exp-tiny-mtp.gguf"); var towerBytes = await http.GetByteArrayAsync("test-models/qwen3vision-tiny.gguf"); var model = GGUF.GGUFParser.ParseHeader(new MemoryStream(bytes));
        var pictures = JsonDocument.Parse(await http.GetStringAsync("test-models/qwen3vision-tiny.expected.json")).RootElement.GetProperty("pictures").EnumerateArray()
            .Select(p => (Rgb: Convert.FromBase64String(p.GetProperty("rgb").GetString()!), Width: p.GetProperty("width").GetInt32(), Height: p.GetProperty("height").GetInt32())).ToArray();
        int pad = (int)model.GetMetadataInt("qwen4exp.ple.image_token_id"); var rnd = new Random(5); int Id() { int t; do t = rnd.Next(8, 512); while (t == pad); return t; }
        var prompt = Enumerable.Range(0, 24).Select(i => i == 9 ? pad : Id()).ToArray(); var config = new Preprocessing.GenerationConfig { MaxNewTokens = accelerator.AcceleratorType == AcceleratorType.CPU ? 4 : 8 };

        var want = new List<int[]>();
        using (var tower = await Pipelines.Qwen3VisionEncoder.CreateAsync(accelerator, new MemoryStream(towerBytes)))
        using (var session = await InferenceSession.CreateFromGGUFStreamAsync(accelerator, new MemoryStream(bytes), parsedHeader: null, lastPositionLogits: true, withPictures: true))
        using (var alone = new Pipelines.GgufGenerator(session, accelerator, model, 128))
            foreach (var p in pictures) { using var rows = await tower.EncodeExactAsync(p.Rgb, p.Width, p.Height); want.Add((await alone.GenerateAsync(prompt, config, pictures: new[] { rows })).GeneratedTokenIds); }
        if (want[0].SequenceEqual(want[1])) throw new Exception($"both pictures give {string.Join(" ", want[0])}: this tests nothing");

        await accelerator.SynchronizeAsync(); long before = accelerator.AllocatedDeviceBytes, grew, said;
        using (var gen = await Pipelines.GgufGenerator.CreateAsync(accelerator, new MemoryStream(bytes), 128, drafts: false, mmproj: new MemoryStream(towerBytes)))
        {
            await accelerator.SynchronizeAsync(); grew = accelerator.AllocatedDeviceBytes - before; said = gen.DeviceBytes; long tower = gen.Vision!.DeviceBytes, parts = gen.Session.DeviceBytes + tower;
            if (tower < towerBytes.Length / 2) throw new Exception($"the tower counts {tower} bytes, its file has {towerBytes.Length}");
            if (said <= parts || said > grew) throw new Exception($"the generator counts {said} bytes; session and tower have {parts} without the K/V store, the load allocated {grew}");
            // a picture leaves its rows behind and nothing else: what the run used goes back to the device
            long loaded = accelerator.AllocatedDeviceBytes; var had = HeldBuffers(gen.Vision).Select(b => b.Buffer).ToHashSet(); using (var large = await gen.Vision.EncodeAsync(pictures[0].Rgb, pictures[0].Width, pictures[0].Height)) if (large.Tokens < 64) throw new Exception($"{large.Tokens} tokens for the least size");
            await accelerator.SynchronizeAsync(); long kept = accelerator.AllocatedDeviceBytes - loaded; if (kept > 64 << 10) throw new Exception($"the tower keeps {kept} bytes after a picture: {NewBuffers(gen.Vision, had)}");
            ((Pipelines.Qwen3VisionEncoder)gen.Vision).MinPixels = 1024;       // these are smaller than what a picture is resized to otherwise
            for (int i = 0; i < pictures.Length; i++)
            {
                var p = pictures[i]; using var rows = await gen.Vision.EncodeAsync(p.Rgb, p.Width, p.Height); if (rows.Tokens != p.Width * p.Height / 1024) throw new Exception($"{p.Width} x {p.Height}: {rows.Tokens} tokens");
                var got = (await gen.GenerateAsync(prompt, config, pictures: new[] { rows })).GeneratedTokenIds;
                if (!got.SequenceEqual(want[i])) throw new Exception($"picture {i}: {string.Join(" ", got)}, loaded on their own {string.Join(" ", want[i])}");
            }
        }
        await accelerator.SynchronizeAsync(); long left = accelerator.AllocatedDeviceBytes - before; if (left > grew / 100) throw new Exception($"{left} of {grew} bytes are still allocated after Dispose");
        Console.WriteLine($"[qwen4 pictures] {accelerator.AcceleratorType}: tower and model in one generator, {said >> 10} KB counted of {grew >> 10} KB allocated, {left} bytes left after Dispose");
    });

    /// <summary>
    /// The tower comes when the chat already runs: into a model whose experts lie in a pool, which gives up a third for it. The conversation goes on from where it was, text and pictures get the answers of a model that had its tower from the
    /// start, and a tower that breaks off while it is read leaves everything as it was.
    /// </summary>
    [TestMethod(Timeout = 600000)]
    public async Task Qwen4Pictures_TheTower_ComesLater() => await RunTest(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator);
        using var _simt = PinSimtGemm();
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var bytes = await http.GetByteArrayAsync("test-models/qwen4exp-tiny-mtp.gguf"); var towerBytes = await http.GetByteArrayAsync("test-models/qwen3vision-tiny.gguf"); var model = GGUF.GGUFParser.ParseHeader(new MemoryStream(bytes));
        var p = JsonDocument.Parse(await http.GetStringAsync("test-models/qwen3vision-tiny.expected.json")).RootElement.GetProperty("pictures").EnumerateArray()
            .Select(p => (Rgb: Convert.FromBase64String(p.GetProperty("rgb").GetString()!), Width: p.GetProperty("width").GetInt32(), Height: p.GetProperty("height").GetInt32())).First();
        int pad = (int)model.GetMetadataInt("qwen4exp.ple.image_token_id"); var rnd = new Random(6); int Id() { int t; do t = rnd.Next(8, 512); while (t == pad); return t; }
        var text = Enumerable.Range(0, 24).Select(_ => Id()).ToArray(); var config = new Preprocessing.GenerationConfig { MaxNewTokens = accelerator.AcceleratorType == AcceleratorType.CPU ? 4 : 12 };
        async Task<int[]> Ask(Pipelines.GgufGenerator gen, int[] prompt, bool picture)
        {
            if (!picture) return (await gen.GenerateAsync(prompt, config)).GeneratedTokenIds;
            ((Pipelines.Qwen3VisionEncoder)gen.Vision!).MinPixels = 1024; using var rows = await gen.Vision.EncodeAsync(p.Rgb, p.Width, p.Height); return (await gen.GenerateAsync(prompt, config, pictures: new[] { rows })).GeneratedTokenIds;
        }
        int[] first, second, seen, more = Enumerable.Range(0, 5).Select(_ => Id()).ToArray(), withPicture;
        using (var whole = await Pipelines.GgufGenerator.CreateAsync(accelerator, new MemoryStream(bytes), 128, drafts: false, mmproj: new MemoryStream(towerBytes), expertCacheBytes: 0))
        {
            first = await Ask(whole, text, false); second = text.Concat(first).Concat(more).ToArray(); withPicture = second.Append(pad).Concat(more).ToArray(); seen = await Ask(whole, withPicture, true); more = await Ask(whole, second, false);
        }
        long pool = ModelNeeds.Of(model, bytes.Length).ExpertBytes * 3 / 4;
        using var gen = await Pipelines.GgufGenerator.CreateAsync(accelerator, new MemoryStream(bytes), 128, drafts: false, expertCacheBytes: pool, pictures: true); var store = gen.Session.Experts ?? throw new Exception("no pool: this tests nothing");
        gen.PlacesToGoOn = _ => (0, text.Length - 4);       // the model has states of one cursor and no chat template: a question asked again goes on from here
        void Same(string what, int[] got, int[] want) { if (!got.SequenceEqual(want)) throw new Exception($"{what}: {string.Join(" ", got)}, with a tower from the start {string.Join(" ", want)}"); }
        Same("before the tower", await Ask(gen, text, false), first); long had = store.DeviceBytes; long weights = await Pipelines.GgufVisionEncoder.WeightBytesAsync(new MemoryStream(towerBytes), default); store.FreeToUse = weights - had / 3;

        // a tower that cannot be read to its end
        string? why = null; try { await gen.AddVisionAsync(new FailAtStream(new MemoryStream(towerBytes), towerBytes.Length - 1000, () => { })); } catch (Exception e) when (e.ToString().Contains(FailAtStream.Message, StringComparison.Ordinal)) { why = e.Message; }
        if (why == null || gen.Vision != null || store.DeviceBytes != had) throw new Exception($"a tower that broke off: {why ?? "no error"}, tower {gen.Vision}, pool {store.DeviceBytes} of {had} bytes");
        Same("behind the tower that broke off", await Ask(gen, second, false), more);

        await gen.AddVisionAsync(new MemoryStream(towerBytes)); long has = store.DeviceBytes; if (has > had * 2 / 3 || has < had / 2) throw new Exception($"the pool has {has} of {had} bytes, a third should have gone");
        int came = Enumerable.Range(0, store.Blocks).Sum(b => Enumerable.Range(0, store.Experts).Count(e => store.IsOnDevice(b, e))); if (came < store.Slots / 2) throw new Exception($"{came} experts in {store.Slots} slots behind the change: the ones in use did not come back");
        Same("text behind the tower", await Ask(gen, second, false), more); int reused = gen.LastReusedPrefix; if (reused == 0) throw new Exception("the conversation was read again");
        Same("a picture", await Ask(gen, withPicture, true), seen);
        // the tower goes: the experts get their memory back, and the picture of the conversation still counts. Then a tower comes again
        store.FreeToUse = had; await gen.RemoveVisionAsync(); if (gen.Vision != null || store.DeviceBytes != had) throw new Exception($"without the tower the pool has {store.DeviceBytes} of {had} bytes");
        using (var again = await Pipelines.GgufVisionEncoder.CreateAsync(accelerator, new MemoryStream(towerBytes)))
        {
            ((Pipelines.Qwen3VisionEncoder)again).MinPixels = 1024; using var rows = await again.EncodeAsync(p.Rgb, p.Width, p.Height);
            Same("a picture of an earlier turn, without a tower", (await gen.GenerateAsync(withPicture, config, pictures: new[] { rows })).GeneratedTokenIds, seen);
        }
        Same("text without the tower", await Ask(gen, second, false), more); await gen.RemoveVisionAsync();       // nothing to do
        // The context is given up: read again from its beginning, with the same answer. This model's rows do not grow, so a tower has nothing to gain by it, and nobody is told that the chat goes
        await gen.ForgetContextAsync(); if (gen.ContextTokenIds.Length != 0 || gen.GoesOnFrom(second) != 0) throw new Exception($"{gen.ContextTokenIds.Length} tokens are left of a context that was given up");
        Same("behind a context that was given up", await Ask(gen, second, false), more); if (gen.LastReusedPrefix != 0) throw new Exception($"{gen.LastReusedPrefix} tokens of a context that was given up were used"); bool told = false;
        store.FreeToUse = weights - had / 3; await gen.AddVisionAsync(new MemoryStream(towerBytes), contextGoes: _ => { told = true; return Task.CompletedTask; }); if (told || !gen.VisionFitsBeside(64)) throw new Exception("a chat had to go where all fits"); if (store.DeviceBytes != has) throw new Exception($"the tower came again: the pool has {store.DeviceBytes} bytes, {has} the first time"); Same("a picture, the tower back", await Ask(gen, withPicture, true), seen);
        foreach (var (what, act) in new (string, Func<Task>)[] { ("a second tower", () => gen.AddVisionAsync(new MemoryStream(towerBytes))), ("a model loaded without a place for pictures", async () => { using var plain = await Pipelines.GgufGenerator.CreateAsync(accelerator, new MemoryStream(bytes), 64, drafts: false); await plain.AddVisionAsync(new MemoryStream(towerBytes)); }) })
        { bool refused = false; try { await act(); } catch (InvalidOperationException) { refused = true; } if (!refused) throw new Exception($"{what} was taken"); }
        Console.WriteLine($"[qwen4 pictures] {accelerator.AcceleratorType}: a tower of {weights >> 10} KB came later, the pool went from {had >> 10} to {has >> 10} KB, {came} experts came back, {reused} tokens reused");
    });

    /// <summary>
    /// A load that fails gives the memory of the weights back that it had put on the device: at its last step (a vocabulary whose scores are no numbers, which the generator finds out last), and when the file breaks off inside a weight, as
    /// at a stop or a lost connection (the session engine left every quantized weight behind). On the batch decoder and on the session engine. A file without a vocabulary is refused before any of its weights is read.
    /// </summary>
    [TestMethod]
    public async Task GgufGenerator_FailedLoad_GivesItsMemoryBack() => await RunTest(async accelerator =>
    {
        var bytes = BuildTinyQuantizedLlamaGGUF(256, 512, 320, 64, new Random(3)); var notes = new List<string>();
        // the header is read before (its first read asks for more than this whole file has), and the break lies in the last quantized weight: the others and the fp32 ones are on the device by then
        var header = await GGUF.GGUFParser.ParseHeaderAsync(new MemoryStream(bytes)); var last = header.Tensors.Single(t => t.Name == "blk.0.ffn_up.weight"); long breakAt = header.DataStartOffset + (long)last.DataOffset + 1000;
        var unread = new FailAtStream(new MemoryStream(bytes), 0, () => { }); string? refused = null;
        try { using var gen = await Pipelines.GgufGenerator.CreateAsync(accelerator, unread, 64, model: header); } catch (InvalidOperationException e) when (e.Message.Contains("tokenizer")) { refused = e.Message; }
        if (refused == null) throw new Exception("a file without a vocabulary was loaded");
        header.Metadata["tokenizer.ggml.tokens"] = Enumerable.Range(0, 320).Select(i => $"t{i}").ToArray();
        foreach (var (engine, breaks) in new[] { (Pipelines.GgufEngine.Auto, false), (Pipelines.GgufEngine.Generator, false), (Pipelines.GgufEngine.Auto, true), (Pipelines.GgufEngine.Generator, true) })
        {
            await accelerator.SynchronizeAsync(); long before = accelerator.AllocatedDeviceBytes; string? why = null; long loaded = 0; var at = breaks ? "inside a weight" : "at the end";
            Stream file = new MemoryStream(bytes); if (breaks) file = new FailAtStream(file, breakAt, () => loaded = accelerator.AllocatedDeviceBytes - before);
            if (breaks) header.Metadata.Remove("tokenizer.ggml.scores"); else header.Metadata["tokenizer.ggml.scores"] = Enumerable.Repeat("no number", 320).ToArray();
            try { using var gen = await Pipelines.GgufGenerator.CreateAsync(accelerator, file, 64, model: header, engine: engine, onProgress: (_, _) => loaded = Math.Max(loaded, breaks ? 0 : accelerator.AllocatedDeviceBytes - before)); }
            catch (Exception e) when (breaks ? e.ToString().Contains(FailAtStream.Message, StringComparison.Ordinal) : e is FormatException) { why = e.Message; }
            if (why == null) throw new Exception($"{engine}, {at}: the model was loaded: this tests nothing");
            if (loaded < bytes.Length / 5) throw new Exception($"{engine}, {at}: {loaded} bytes were on the device when the load failed: this tests nothing");
            await accelerator.SynchronizeAsync(); long left = accelerator.AllocatedDeviceBytes - before; notes.Add($"{engine}, {at}: {left} bytes of {loaded}");
            if (left > bytes.Length / 20) throw new Exception($"{engine}, {at}: {left} bytes are still allocated after the failed load, the file has {bytes.Length}");
        }
        Console.WriteLine($"[GgufGenerator] {accelerator.AcceleratorType}: left after a failed load: {string.Join(", ", notes)}");
    });

    /// <summary>A pipeline of two files whose second one is unusable frees the model of the first: Gemma 4 with pictures kept the whole text model on the device.</summary>
    [TestMethod]
    public async Task Gemma4Multimodal_SecondFileFails_GivesTheMemoryBack() => await RunTest(async accelerator =>
    {
        var bytes = BuildTinyQuantizedLlamaGGUF(256, 512, 320, 64, new Random(3)); int opened = 0; string? why = null;
        await accelerator.SynchronizeAsync(); long before = accelerator.AllocatedDeviceBytes;
        try { using var p = await Pipelines.Gemma4MultimodalPipeline.CreateFromStreamsAsync(accelerator, () => { opened++; return Task.FromResult<Stream>(new MemoryStream(bytes)); }, new MemoryStream(new byte[64])); }
        catch (Exception e) { why = e.Message; }
        if (why == null || opened != 2) throw new Exception($"the load ended with {why ?? "a pipeline"} after {opened} openings of the text model, not at the second file: this tests nothing");
        await accelerator.SynchronizeAsync(); long left = accelerator.AllocatedDeviceBytes - before;
        if (left > bytes.Length / 20) throw new Exception($"{left} bytes are still allocated after the second file failed ({why}), the text model has {bytes.Length}");
        Console.WriteLine($"[Gemma4Multimodal] {accelerator.AcceleratorType}: {left} bytes left after \"{why}\"");
    });

    /// <summary>A vision tower for a model that takes no pictures is refused, whichever engine the model would run on: the batch decoder, which Auto picks for a llama on CUDA, OpenCL and WebGPU, used to leave it out without a word.</summary>
    [TestMethod]
    public async Task GgufGenerator_VisionTowerForAnotherModel_IsRefused() => await RunTest(async accelerator =>
    {
        var bytes = BuildTinyQuantizedLlamaGGUF(256, 32, 320, 64, new Random(3)); var tower = await (GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available")).GetByteArrayAsync("test-models/qwen3vision-tiny.gguf");
        foreach (var engine in new[] { Pipelines.GgufEngine.Auto, Pipelines.GgufEngine.Generator, Pipelines.GgufEngine.BatchDecoder })
        {
            try { using var gen = await Pipelines.GgufGenerator.CreateAsync(accelerator, new MemoryStream(bytes), 64, engine: engine, mmproj: new MemoryStream(tower)); }
            catch (NotSupportedException) { continue; }
            throw new Exception($"{engine}: a llama took a vision tower");
        }
        try { using var gen = await Pipelines.GgufGenerator.CreateAsync(accelerator, new MemoryStream(bytes), 64, engine: Pipelines.GgufEngine.Generator, mmproj: new MemoryStream(new byte[64])); } catch (InvalidOperationException e) when (e.Message.Contains("Not a GGUF file")) { return; }
        throw new Exception("64 zeros passed for a vision tower");
    });

    /// <summary>The precision a caller asks for is the K/V store's, in the loader and in the generator, and an answer comes out of each; the generator holds less with 16 bits a value than with fp32.</summary>
    [TestMethod(Timeout = 300000)]
    public async Task GgufGenerator_KvPrecision_ReachesTheStore() => await RunTest(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator);
        using var _simt = PinSimtGemm();
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var bytes = await http.GetByteArrayAsync("test-models/qwen4exp-tiny-mtp.gguf"); var rnd = new Random(4); var prompt = Enumerable.Range(0, 20).Select(_ => rnd.Next(8, 512)).ToArray(); var bytesOf = new Dictionary<KVCachePrecision, long>();
        foreach (var precision in new[] { KVCachePrecision.BF16, KVCachePrecision.F16, KVCachePrecision.F32 })
        {
            using var gen = await Pipelines.GgufGenerator.CreateAsync(accelerator, new MemoryStream(bytes), 128, engine: Pipelines.GgufEngine.Generator, drafts: false, kvPrecision: precision);
            if (gen.KvPrecision != precision) throw new Exception($"asked for {precision}, the store holds {gen.KvPrecision}");
            var ids = (await gen.GenerateFirstTokenIdsAsync(prompt, new Preprocessing.GenerationConfig { MaxNewTokens = 3 })).ids; if (ids.Length != 3) throw new Exception($"{precision}: {ids.Length} tokens");
            bytesOf[precision] = gen.DeviceBytes;
        }
        if (Math.Max(bytesOf[KVCachePrecision.F16], bytesOf[KVCachePrecision.BF16]) >= bytesOf[KVCachePrecision.F32]) throw new Exception(string.Join(", ", bytesOf.Select(b => $"{b.Key} {b.Value} bytes")));
    });

    /// <summary>The same on the batch decoder, which knows 16 and 32 bits: asked for BF16 it keeps F16, and says so.</summary>
    [TestMethod(Timeout = 300000)]
    public async Task GgufGenerator_KvPrecision_ReachesTheBatchDecoder() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.WebGPU)) throw new UnsupportedTestException("the batch decoder runs on CUDA, OpenCL and WebGPU");
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available"); var bytes = await http.GetByteArrayAsync("test-train/tiny-llama-f16.gguf"); var prompt = Enumerable.Range(0, 20).Select(i => (i * 7 + 5) % 32).ToArray(); var bytesOf = new Dictionary<KVCachePrecision, long>();
        foreach (var (asked, holds) in new[] { (KVCachePrecision.F16, KVCachePrecision.F16), (KVCachePrecision.BF16, KVCachePrecision.F16), (KVCachePrecision.F32, KVCachePrecision.F32) })
        {
            using var gen = await Pipelines.GgufGenerator.CreateAsync(accelerator, new MemoryStream(bytes), 64, engine: Pipelines.GgufEngine.BatchDecoder, kvPrecision: asked);
            if (gen.KvPrecision != holds) throw new Exception($"asked for {asked}, the store holds {gen.KvPrecision}");
            var ids = (await gen.GenerateAsync(prompt, new Preprocessing.GenerationConfig { MaxNewTokens = 3 })).GeneratedTokenIds; if (ids.Length is < 1 or > 3) throw new Exception($"{asked}: {ids.Length} tokens");
            bytesOf[asked] = gen.BatchDecoder!.KvCacheBytes;
        }
        if (bytesOf[KVCachePrecision.F32] != 2 * bytesOf[KVCachePrecision.F16] || bytesOf[KVCachePrecision.BF16] != bytesOf[KVCachePrecision.F16]) throw new Exception(string.Join(", ", bytesOf.Select(b => $"{b.Key} {b.Value} bytes")));
    });
}
