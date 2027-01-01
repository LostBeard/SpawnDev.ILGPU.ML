using System.Text.Json;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Pipelines;
using SpawnDev.ILGPU.ML.Preprocessing;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    // Vision towers of GGUF models beside Qwen's (MLTestBase.Qwen3VisionTests.cs): small towers and small language models with random weights. The expected values are those of the originals in transformers, in double precision:
    // test-models/gguf-vision.json, made by tools/gguf-kinds/make_vision_models.py. Its language models' weights were checked against llama.cpp on the same kind without pictures.

    private async Task<JsonElement> VisionCases()
    {
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available"); return JsonDocument.Parse(await http.GetStringAsync("test-models/gguf-vision.json")).RootElement;
    }

    /// <summary>A picture of the fixture: RGB, made from its number as the generator makes it.</summary>
    private static byte[] PictureOf(int number, int width, int height) => KindModelWeights(3500 + number, 0, 3L * width * height, .5, 1).Select(v => (byte)Math.Min(255, (int)(v * 256))).ToArray();

    /// <summary>
    /// The rows of pictures through each tower: a wide one, a tall one and a single line of blocks as they are, then one that is made larger and one that is made smaller first, in the size and with the filter of the original's own image
    /// processor. The resized pixels are the original's to the level, so all rows have the same tolerance.
    /// </summary>
    [TestMethod(Timeout = 300000)] public Task VisionTowers_MatchTheOriginals_Gemma4() => TowersMatch("gemma4", 3, 15);
    /// <inheritdoc cref="VisionTowers_MatchTheOriginals_Gemma4"/>
    [TestMethod(Timeout = 300000)] public Task VisionTowers_MatchTheOriginals_Inkling2() => TowersMatch("inkling2", 2, 10);
    /// <inheritdoc cref="VisionTowers_MatchTheOriginals_Gemma4"/>
    [TestMethod(Timeout = 300000)] public Task VisionTowers_MatchTheOriginals_MuseGlimmer() => TowersMatch("muse-glimmer", 2, 10);
    /// <inheritdoc cref="VisionTowers_MatchTheOriginals_Gemma4"/>
    [TestMethod(Timeout = 300000)] public Task VisionTowers_MatchTheOriginals_Pixtral() => TowersMatch("pixtral", 2, 10);
    /// <inheritdoc cref="VisionTowers_MatchTheOriginals_Gemma4"/>
    [TestMethod(Timeout = 300000)] public Task VisionTowers_MatchTheOriginals_QwenVL() => TowersMatch("qwen", 2, 6);
    /// <inheritdoc cref="VisionTowers_MatchTheOriginals_Gemma4"/>
    [TestMethod(Timeout = 300000)] public Task VisionTowers_MatchTheOriginals_Gemma3() => TowersMatch("gemma3", 1, 3);

    private async Task TowersMatch(string whose, int towers, int pictures) => await RunTest(async accelerator =>
    {
        var wrong = new List<string>(); var report = new List<string>(); int seen = 0; var mine = (await VisionCases()).GetProperty("towers").EnumerateArray().Where(t => t.GetProperty("name").GetString()!.StartsWith(whose)).ToArray();
        if (mine.Length != towers) throw new Exception($"{mine.Length} towers of {whose}");
        foreach (var t in mine)
        {
            string name = t.GetProperty("name").GetString()!; using var tower = await GgufVisionEncoder.CreateAsync(accelerator, new MemoryStream(KindModel(t))); double exact = 0, resized = 0;
            foreach (var p in t.GetProperty("pictures").EnumerateArray())
            {
                int width = p.GetProperty("width").GetInt32(), height = p.GetProperty("height").GetInt32(); bool given = p.TryGetProperty("fit", out var fit), asItIs = !given || p.TryGetProperty("whole", out _); string what = $"{name}, {width} x {height}"; seen++;
                if (given)
                {
                    if (p.TryGetProperty("most", out var most)) tower.MaxTokens = most.GetInt32(); var size = tower.FitSize(width, height);
                    if (size != (fit[0].GetInt32(), fit[1].GetInt32())) { wrong.Add($"{what}: brought to {size}, the original takes {fit}"); continue; }
                }
                var rgb = PictureOf(p.GetProperty("picture").GetInt32(), width, height); using var encoded = p.TryGetProperty("alpha", out var alpha) ? await tower.EncodeAsync(WithAlpha(rgb, PictureOf(alpha.GetInt32(), width, height)), width, height)
                    : given ? await tower.EncodeAsync(rgb, width, height) : await tower.EncodeExactAsync(rgb, width, height);
                var want = p.GetProperty("rows").EnumerateArray().Select(v => v.GetSingle()).ToArray(); int rows = encoded.Tokens * tower.Levels; var some = asItIs ? Enumerable.Range(0, rows).ToArray() : Ints(p.GetProperty("some")); var got = await encoded.AllRows.CopyToHostAsync();
                if (want.Length != some.Length * tower.Width || some.Max() >= rows) { wrong.Add($"{what}: {encoded.TokenRows} x {encoded.TokenColumns} rows of {tower.Width} for {want.Length} values"); continue; }
                double far = 0; for (int i = 0; i < want.Length; i++) { double d = Math.Abs(got[some[i / tower.Width] * tower.Width + i % tower.Width] - want[i]); far = double.IsNaN(d) ? double.PositiveInfinity : Math.Max(far, d); }
                if (asItIs) exact = Math.Max(exact, far); else resized = Math.Max(resized, far); if (far > 1e-4) wrong.Add($"{what}: {far:G3} apart");
            }
            report.Add($"{name}: {exact:G2}, resized {resized:G2}");
        }
        string all = string.Join("; ", report); Console.WriteLine($"[vision] {accelerator.AcceleratorType}: {all}"); await VisionReport($"{accelerator.AcceleratorType} towers: {all}");
        if (wrong.Count > 0) throw new Exception($"{string.Join("; ", wrong)} ({all})"); if (seen != pictures) throw new Exception($"{seen} pictures");
    });

    /// <summary>A large picture goes through the blocks that see all of it in stretches of patches, so that no launch keeps a graphics driver waiting too long. The rows are the same ones to the last bit.</summary>
    [TestMethod(Timeout = 300000)]
    public async Task VisionTowers_LargePictures_InStretches_SameRows() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is AcceleratorType.CPU or AcceleratorType.Wasm or AcceleratorType.Velocity) throw new UnsupportedTestException("a processor takes a picture in one piece");
        long pairs = Trellis2.DiTKernels.MaxAttentionPairsPerDispatch; bool flash = Operators.FusedAttentionOperator.UseTiledFlash, split = Kernels.FusedAttentionKernel.EnableSplitKeys; var wrong = new List<string>(); int seen = 0;
        try
        {
            Kernels.FusedAttentionKernel.EnableSplitKeys = false;        // a launch of a few queries takes them as a decode step does, and they add in another order
            Operators.FusedAttentionOperator.UseTiledFlash = false;      // the kernels with tensor cores cut their launches themselves (Attention_WidthKernels tests)
            foreach (var t in (await VisionCases()).GetProperty("towers").EnumerateArray().Where(t => t.GetProperty("name").GetString() is "gemma4v, matrices with limits" or "inkling2v" or "muse-glimmer-1.5"))
            {
                using var tower = await GgufVisionEncoder.CreateAsync(accelerator, new MemoryStream(KindModel(t))); int width = 5 * tower.Block, height = 3 * tower.Block; var rgb = PictureOf(90, width, height); float[]? whole = null;
                // all at once, a few patches a launch, as few as the views' alignment allows
                foreach (long most in new[] { long.MaxValue / 4, 5000, 1 })
                {
                    Trellis2.DiTKernels.MaxAttentionPairsPerDispatch = most; using var encoded = await tower.EncodeExactAsync(rgb, width, height); var got = await encoded.Rows.CopyToHostAsync(); seen++;
                    if (whole == null) { whole = got; if (got.Any(v => !float.IsFinite(v)) || got.All(v => v == 0)) throw new Exception($"{t.GetProperty("name")}: no rows"); continue; }
                    int first = Enumerable.Range(0, got.Length).FirstOrDefault(i => BitConverter.SingleToInt32Bits(got[i]) != BitConverter.SingleToInt32Bits(whole[i]), -1); if (first >= 0) wrong.Add($"{t.GetProperty("name")}, {most} pairs a launch: value {first} is {got[first]:R}, in one launch {whole[first]:R}");
                }
            }
        }
        finally { Trellis2.DiTKernels.MaxAttentionPairsPerDispatch = pairs; Operators.FusedAttentionOperator.UseTiledFlash = flash; Kernels.FusedAttentionKernel.EnableSplitKeys = split; }
        if (wrong.Count > 0) throw new Exception(string.Join("; ", wrong)); if (seen != 9) throw new Exception($"{seen} runs");
    });

    /// <summary>A picture that is not wanted any more ends in the middle of the tower, or before it begins; the tower then reads the next one to the same bits as before.</summary>
    [TestMethod(Timeout = 120000)]
    public async Task VisionTowers_Cancelled_ThenTheNextPicture() => await RunTest(async accelerator =>
    {
        var t = (await VisionCases()).GetProperty("towers").EnumerateArray().First(t => t.GetProperty("name").GetString() == "gemma4v, matrices with limits");
        using var tower = await GgufVisionEncoder.CreateAsync(accelerator, new MemoryStream(KindModel(t))); int width = 5 * tower.Block, height = 3 * tower.Block; var rgb = PictureOf(90, width, height);
        float[] want; int nodes = 0; using (var whole = await tower.EncodeExactAsync(rgb, width, height)) want = await whole.Rows.CopyToHostAsync();
        using (var never = new CancellationTokenSource())
        {
            tower.Session.BeforePromptNode = (_, node) => nodes = node + 1; using var whole = await tower.EncodeExactAsync(rgb, width, height, never.Token); Same(await whole.Rows.CopyToHostAsync(), "with a token that nobody cancels");
        }
        if (nodes < 4) throw new Exception($"the run was not looked at ({nodes} nodes)");
        foreach (int at in new[] { -1, 0, nodes / 2, nodes - 1 })
        {
            using var stop = new CancellationTokenSource(); if (at < 0) stop.Cancel(); int last = -1; tower.Session.BeforePromptNode = (_, node) => { last = node; if (node == at) stop.Cancel(); }; bool ended = false;
            try { using var none = await tower.EncodeExactAsync(rgb, width, height, stop.Token); } catch (OperationCanceledException) { ended = true; }
            if (!ended || last != at) throw new Exception($"cancelled before node {at} of {nodes}: {(ended ? "ended" : "went on to the end")}, the last node was {last}");
            tower.Session.BeforePromptNode = null; using var next = await tower.EncodeExactAsync(rgb, width, height); Same(await next.Rows.CopyToHostAsync(), $"after one cancelled before node {at}");
        }

        void Same(float[] got, string when) { if (!got.AsSpan().SequenceEqual(want)) throw new Exception($"{when}: other rows"); }
    });

    // Packed RGBA of a picture, with the red of another one as its alpha.
    private static int[] WithAlpha(byte[] rgb, byte[] other) => Enumerable.Range(0, rgb.Length / 3).Select(i => rgb[3 * i] | rgb[3 * i + 1] << 8 | rgb[3 * i + 2] << 16 | other[3 * i] << 24).ToArray();

    private static async Task VisionReport(string line) { if (!OperatingSystem.IsBrowser() && Environment.GetEnvironmentVariable("ONNX_NODE_REPORT") is { Length: > 0 } where) await File.AppendAllTextAsync(where + "-vision.txt", line + "\n"); }

    /// <summary>The size a picture is brought to: transformers' get_aspect_ratio_preserving_size for ordinary, very wide, very tall and tiny pictures and every number of rows the models know.</summary>
    [TestMethod]
    public async Task VisionTowers_Gemma4Size_IsTheOriginals() => await RunPureTest(async () =>
    {
        int seen = 0;
        foreach (var row in (await VisionCases()).GetProperty("sizes").EnumerateArray())
        {
            var v = Ints(row); var got = Gemma4VisionEncoder.FitSize(v[0], v[1], 48, v[2]); seen++; if (got != (v[3], v[4])) throw new Exception($"{v[0]} x {v[1]} with {v[2]} rows at most: {got.Width} x {got.Height}, the original gives {v[3]} x {v[4]}");
        }
        if (seen != 9) throw new Exception($"{seen} sizes");
        await Refuses<ArgumentException>("no pixels", () => { Gemma4VisionEncoder.FitSize(0, 5, 48, 280); return Task.CompletedTask; });
        // Inkling 2's pictures keep their size; one with too many blocks becomes the largest of its ratio that fits
        foreach (var (w, h, most) in new[] { (1280, 1280, 1024), (1281, 1280, 1024), (4032, 3024, 1024), (100, 30000, 1024), (30000, 7, 300), (39, 41, 1), (5000, 5000, 1), (1920, 1080, 1300) })
        {
            var (gotW, gotH) = Inkling2VisionEncoder.SizeWithin(w, h, 40, most); long Blocks(double a, double b) => (long)(Math.Ceiling(a / 40 - 1e-9) * Math.Ceiling(b / 40 - 1e-9)); bool fits = Blocks(w, h) <= most;
            if (fits ? (gotW, gotH) != (w, h) : Blocks(gotW, gotH) > most || gotW > w || gotH > h) throw new Exception($"{w} x {h} with {most} rows at most: {gotW} x {gotH}");
            if (fits) continue; double by = Math.Max((double)gotW / w, (double)gotH / h);
            if (gotW != Math.Max(1, (int)Math.Floor(w * by + 1e-6)) || gotH != Math.Max(1, (int)Math.Floor(h * by + 1e-6))) throw new Exception($"{w} x {h} with {most} rows at most: {gotW} x {gotH} has another ratio");
            for (int k = 1; k <= 200; k++) { double more = by + (1 - by) * k / 200; if (Blocks(w * more, h * more) <= most && more > by + 1.0 / Math.Max(w, h)) throw new Exception($"{w} x {h} with {most} rows at most: {gotW} x {gotH}, {w * more:F0} x {h * more:F0} fits too"); }
        }
    });

    /// <summary>Mistral's models: the size of a picture (transformers' get_resize_output_image_size), and with fewer rows than the original takes the largest of its kind that fits.</summary>
    [TestMethod]
    public async Task VisionTowers_PixtralSize_IsTheOriginals() => await RunPureTest(async () =>
    {
        int seen = 0;
        foreach (var row in (await VisionCases()).GetProperty("pixtral_sizes").EnumerateArray())
        {
            var v = Ints(row); int side = (v[2] + v[3] - 1) / v[3]; var got = PixtralVisionEncoder.FitSize(v[0], v[1], v[3], v[2], side * side); seen++; if (got != (v[4], v[5])) throw new Exception($"{v[0]} x {v[1]} in {v[2]}: {got.Width} x {got.Height}, the original gives {v[4]} x {v[5]}");
        }
        if (seen != 11) throw new Exception($"{seen} sizes");
        foreach (var (w, h, most, toW, toH) in new[] { (1540, 1540, 1024, 896, 896), (4032, 3024, 768, 896, 672), (100, 100, 16, 112, 112), (100, 100, 15, 84, 84), (5000, 3, 10, 280, 28), (3, 5000, 1, 28, 28) })
            if (PixtralVisionEncoder.FitSize(w, h, 28, 1540, most) is var got && got != (toW, toH)) throw new Exception($"{w} x {h} with {most} rows at most: {got.Width} x {got.Height}, not {toW} x {toH}");
        await Refuses<ArgumentException>("no pixels", () => { PixtralVisionEncoder.FitSize(5, 0, 28, 1540, 9); return Task.CompletedTask; });
    });

    /// <summary>Muse Glimmer: the size of a picture (transformers' smart_resize, and the larger one where two keep the ratio equally well), its filter against torchvision's (which counts in 16-bit weights: a level off here and there), and the
    /// order of the patches: every patch once, and in each group of windows the patches of one window as far apart as there are windows.</summary>
    [TestMethod]
    public async Task VisionTowers_MuseGlimmer_SizeFilterAndWindows() => await RunTest(async accelerator =>
    {
        var all = await VisionCases(); int seen = 0;
        foreach (var row in all.GetProperty("muse_sizes").EnumerateArray())
        {
            var v = Ints(row); var got = MuseGlimmerVisionEncoder.FitSize(v[0], v[1], 28, v[2]); seen++; if (got != (v[3], v[4])) throw new Exception($"{v[0]} x {v[1]} with {v[2]} rows at most: {got.Width} x {got.Height}, the original gives {v[3]} x {v[4]}");
        }
        foreach (var (w, h, most, toW, toH) in new[] { (100, 100, 4096, 112, 112), (5000, 3, 16, 448, 28), (5000, 5000, 4096, 1792, 1792) })
            if (MuseGlimmerVisionEncoder.FitSize(w, h, 28, most) is var got && got != (toW, toH)) throw new Exception($"{w} x {h} with {most} rows at most: {got.Width} x {got.Height}, not {toW} x {toH}");

        using var tower = await GgufVisionEncoder.CreateAsync(accelerator, new MemoryStream(KindModel(all.GetProperty("towers").EnumerateArray().First(t => t.GetProperty("name").GetString() == "muse-glimmer-1.5")))); var report = new List<string>();
        foreach (var c in all.GetProperty("lanczos").EnumerateArray())
        {
            int width = c[1].GetInt32(), height = c[2].GetInt32(), toWidth = c[3].GetInt32(), toHeight = c[4].GetInt32(); var rgb = PictureOf(c[0].GetInt32(), width, height); var want = Convert.FromBase64String(c[5].GetString()!); seen++;
            using var source = accelerator.Allocate1D(WithAlpha(rgb, rgb)); using var sized = await tower.ResizeAsync(source.View, width, height, toWidth, toHeight); var got = await sized.CopyToHostAsync<int>(0, sized.Length);
            if (want.Length != 3 * got.Length) throw new Exception($"{got.Length} pixels for {want.Length} levels");
            for (int i = 0; i < want.Length; i++)
            {
                int d = Math.Abs(((got[i / 3] >> (8 * (i % 3))) & 255) - want[i]); if (d > 0) throw new Exception($"{width} x {height} to {toWidth} x {toHeight}: level {i} is {d} off");
            }
            report.Add($"{want.Length} levels");
        }
        foreach (var (rows, columns, side, groups) in new[] { (6, 10, 4, 4), (32, 32, 32, 1), (3, 5, 8, 1), (8, 12, 4, 1), (8, 13, 4, 2), (9, 12, 4, 2), (40, 3, 8, 1) })
        {
            var places = PictureWindows.Places(rows, columns, side); var parts = PictureWindows.Groups(rows, columns, side).ToArray(); int at = 0; seen++;
            if (parts.Length != groups || !places.Order().SequenceEqual(Enumerable.Range(0, rows * columns))) throw new Exception($"{rows} x {columns} in windows of {side}: {parts.Length} groups, {places.Distinct().Count()} places");
            foreach (var g in parts)
            {
                for (int i = 0; i < g.Count * g.Rows * g.Columns; i++, at++)
                {
                    // the window of a patch, and its place in it, from its place in the picture
                    int r = places[at] / columns, c = places[at] % columns, window = i % g.Count, inside = i / g.Count;
                    if (r / side != g.Row / side + window / g.Across || c / side != g.Column / side + window % g.Across || r % side != inside / g.Columns || c % side != inside % g.Columns) throw new Exception($"{rows} x {columns} in windows of {side}: patch {at} is at {r}, {c}");
                }
            }
        }
        if (seen != 19) throw new Exception($"{seen} checks"); await VisionReport($"{accelerator.AcceleratorType} lanczos, all levels equal: {string.Join(", ", report)}");
    });

    /// <summary>
    /// A picture in a language model's prompt: the log-probabilities behind the prompt and after each of three more tokens. Once a model with embeddings of its own for every block, where a picture is read like words, and once one whose blocks with a window
    /// let a picture's tokens see all of it (20 tokens, the window has 16), then one of Mistral's kind, where a token stands between two lines of the picture, Qwen3-VL and Qwen2.5-VL, whose rope turns by row and column in a picture, and Gemma 3. The prompt in one run, in parts that would end inside the picture, and everything in one run without kept keys and values.
    /// </summary>
    [TestMethod(Timeout = 600000)]
    public async Task VisionTowers_PictureInAPrompt_MatchesTheOriginal() => await RunTest(async accelerator =>
    {
        var all = await VisionCases(); var wrong = new List<string>(); var report = new List<string>(); int seen = 0;
        foreach (var talk in all.GetProperty("talks").EnumerateArray())
        {
            string name = talk.GetProperty("name").GetString()!; byte[] file = KindModel(talk); var header = GGUFParser.Parse(file); int vocab = (int)header.VocabSize; bool both = talk.GetProperty("both").GetBoolean();
            if (GGUFGraphBuilder.PicturesSeeThemselves(header) != both) { wrong.Add($"{name}: a picture's tokens see {(both ? "only what came before" : "each other")}"); continue; }
            using var tower = await GgufVisionEncoder.CreateAsync(accelerator, new MemoryStream(KindModel(all.GetProperty("towers")[talk.GetProperty("tower").GetInt32()])));
            int width = talk.GetProperty("width").GetInt32(), height = talk.GetProperty("height").GetInt32(); using var picture = await tower.EncodeExactAsync(PictureOf(talk.GetProperty("picture").GetInt32(), width, height), width, height);
            int[] head = Ints(talk.GetProperty("head")), steps = Ints(talk.GetProperty("steps")); int? between = talk.TryGetProperty("between", out var line) ? line.GetInt32() : null; if ((tower.BetweenLines != null) != (between != null)) throw new Exception($"{name}: {tower.BetweenLines} between lines");
            var (inside, places) = LinesOf(picture, head.Length, 0, between); int[] prompt = head.Concat(inside).Concat(Ints(talk.GetProperty("tail"))).ToArray(); var want = talk.GetProperty("logprobs").EnumerateArray().ToArray();
            using var session = await InferenceSession.CreateFromGGUFStreamAsync(accelerator, new MemoryStream(file), lastPositionLogits: true, withPictures: true); using var ids = accelerator.Allocate1D<float>(64);
            var begins = new List<int>(); session.PromptPartBegins = begins.Add;
            Dictionary<string, Tensor> Input(int[] tokens) { var view = ids.View.SubView(0, tokens.Length); view.CopyFromCPU(tokens.Select(t => (float)t).ToArray()); return new() { ["input_ids"] = new Tensor(view, new[] { 1, tokens.Length }, "input_ids") }; }
            async Task Compare(string how, IReadOnlyDictionary<string, Tensor> o, int at)
            {
                var l = o["logits"]; double far = KindDistance(await l.Data.SubView(l.ElementCount - vocab, vocab).CopyToHostAsync(), want[at]); report.Add(far.ToString("G2", System.Globalization.CultureInfo.InvariantCulture)); seen++;
                if (far > 1e-3) wrong.Add($"{name}, {how}, step {at}: {far:G3} apart");
            }
            foreach (int part in new[] { int.MaxValue, 7 })
            {
                using var kv = GGUFDecodeKVCache.ForModel(accelerator, header, 64, KVCachePrecision.F32); session.EnableGGUFDecode(kv); session.SetPictures(places); session.PromptChunk = part; begins.Clear();
                try { for (int s = 0; s < want.Length; s++) await Compare(part == 7 ? "in parts" : "in one run", await session.RunDecodeStepAsync(Input(s == 0 ? prompt : new[] { steps[s - 1] })), s); }
                finally { session.DisableGGUFDecode(); }
                // where its tokens see each other a part begins and ends with it
                if (part == 7 && !begins.SequenceEqual(both ? new[] { 0, head.Length, head.Length + picture.Tokens } : Enumerable.Range(0, (prompt.Length + 6) / 7).Select(i => 7 * i))) wrong.Add($"{name}: the parts begin at {string.Join(", ", begins)}");
            }
            session.PromptChunk = int.MaxValue; session.SetPictures(places); var whole = await session.RunAsync(Input(prompt.Concat(steps).ToArray())); await Compare("without kept keys", whole, want.Length - 1); session.ReturnOutputs(whole); report.Add("|");
        }
        string shown = string.Join(" ", report); Console.WriteLine($"[vision] {accelerator.AcceleratorType}: {shown}"); await VisionReport($"{accelerator.AcceleratorType} talks: {shown}");
        if (wrong.Count > 0) throw new Exception($"{string.Join("; ", wrong)} ({shown})"); if (seen != 54) throw new Exception($"{seen} comparisons");
    });

    // the tokens of a picture that begins at token "start", and where its rows lie: with a token between its lines each line for itself
    private static (int[] Ids, ContextPictures.Picture[] Places) LinesOf(EncodedPicture p, int start, int pad, int? between)
    {
        if (between is not { } line) return (Enumerable.Repeat(pad, p.Tokens).ToArray(), new[] { new ContextPictures.Picture(start, p.TokenRows, p.TokenColumns, p.AllRows) }); int columns = p.TokenColumns; long values = p.Rows.Length / p.TokenRows;
        return (Enumerable.Range(0, p.TokenRows * (columns + 1) - 1).Select(i => i % (columns + 1) == columns ? line : pad).ToArray(), Enumerable.Range(0, p.TokenRows).Select(r => new ContextPictures.Picture(start + r * (columns + 1), 1, columns, p.Rows.SubView(r * values, values))).ToArray());
    }

    /// <summary>
    /// Where a picture's rows stand in a language model that reads them like words: when they are the rows its own tokens have there, the numbers are those of the plain text, llama.cpp's in gguf-kinds.json. For Muse Glimmer that place is before the norm of the embeddings. For Inkling 2 it is behind the norm
    /// of the embeddings, and the tokens under the picture are other ones.
    /// </summary>
    [TestMethod(Timeout = 300000)] public Task VisionTowers_RowsOfTokens_AreReadAsTheTokens_1() => RowsReadAsTokens(1);
    /// <inheritdoc cref="VisionTowers_RowsOfTokens_AreReadAsTheTokens_1"/>
    [TestMethod(Timeout = 300000)] public Task VisionTowers_RowsOfTokens_AreReadAsTheTokens_2() => RowsReadAsTokens(2);
    /// <inheritdoc cref="VisionTowers_RowsOfTokens_AreReadAsTheTokens_1"/>
    [TestMethod(Timeout = 300000)] public Task VisionTowers_RowsOfTokens_AreReadAsTheTokens_3() => RowsReadAsTokens(3);
    /// <inheritdoc cref="VisionTowers_RowsOfTokens_AreReadAsTheTokens_1"/>
    [TestMethod(Timeout = 300000)] public Task VisionTowers_RowsOfTokens_AreReadAsTheTokens_4() => RowsReadAsTokens(4);

    // the which-th of the four models of these kinds in gguf-kinds.json
    private async Task RowsReadAsTokens(int which) => await RunTest(async accelerator =>
    {
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available"); var wrong = new List<string>(); var report = new List<string>(); int seen = 0;
        var models = JsonDocument.Parse(await http.GetStringAsync("test-models/gguf-kinds.json")).RootElement.GetProperty("cases").EnumerateArray().Where(m => m.GetProperty("kind").GetString() is "muse-glimmer" || GGUFGraphBuilder.IsInkling(m.GetProperty("kind").GetString()!)).ToArray();
        if (models.Length != 4) throw new Exception($"{models.Length} models: one test for each"); var model = models[which - 1];
        string name = model.GetProperty("name").GetString()!, kind = model.GetProperty("kind").GetString()!; byte[] file = KindModel(model); var header = GGUFParser.Parse(file); int embed = (int)header.EmbeddingLength;
        float[] table = header.GetTensorFloat32(header.Tensors.First(t => t.Name == "token_embd.weight"))!; float[]? scale = GGUFGraphBuilder.IsInkling(kind) ? header.GetTensorFloat32(header.Tensors.First(t => t.Name == "token_embd_norm.weight")) : null; float eps = header.GetMetadataFloat($"{kind}.attention.layer_norm_rms_epsilon", 0f);
        float[] RowOf(int token)
        {
            var row = table.AsSpan(token * embed, embed).ToArray(); if (scale == null) return row;       // Muse Glimmer norms a picture's rows like its tokens'
            double root = Math.Sqrt(row.Sum(v => (double)v * v) / embed + eps); return row.Select((v, i) => (float)(v / root * scale[i])).ToArray();
        }
        var run = model.GetProperty("runs").EnumerateArray().Last(); int[] text = Ints(run.GetProperty("prompt")), covered = text.ToArray(); int vocab = run.GetProperty("steps")[0].GetProperty("logprobs").GetArrayLength(); const int start = 6, rows = 4, columns = 5; for (int i = start; i < start + rows * columns; i++) covered[i] = (text[i] + 7) % vocab;
        using var values = accelerator.Allocate1D(text.Skip(start).Take(rows * columns).SelectMany(RowOf).ToArray()); using var ids = accelerator.Allocate1D(covered.Select(t => (float)t).ToArray());
        using var session = await InferenceSession.CreateFromGGUFStreamAsync(accelerator, new MemoryStream(file), lastPositionLogits: true, withPictures: true);
        foreach (var (part, shown) in new[] { (int.MaxValue, true), (9, true), (int.MaxValue, false) })
        {
            using var kv = GGUFDecodeKVCache.ForModel(accelerator, header, 64, KVCachePrecision.F32); session.EnableGGUFDecode(kv); session.PromptChunk = part; session.SetPictures(shown ? new[] { new ContextPictures.Picture(start, rows, columns, values.View) } : Array.Empty<ContextPictures.Picture>());
            try
            {
                var l = (await session.RunDecodeStepAsync(new() { ["input_ids"] = new Tensor(ids.View, new[] { 1, covered.Length }, "input_ids") }))["logits"]; double far = KindDistance(await l.Data.SubView(l.ElementCount - vocab, vocab).CopyToHostAsync(), run.GetProperty("steps")[0].GetProperty("logprobs"));
                report.Add(far.ToString("G2", System.Globalization.CultureInfo.InvariantCulture)); seen++; string how = part == 9 ? "in parts" : "in one run";
                if (shown && far > 1e-3) wrong.Add($"{name}, {how}: {far:G3} apart"); if (!shown && far < .05) wrong.Add($"{name}: the tokens under the picture give the same numbers ({far:G3}): this tests nothing");
            }
            finally { session.DisableGGUFDecode(); }
        }
        string all = string.Join(" ", report); await VisionReport($"{accelerator.AcceleratorType} rows of tokens: {all}"); if (wrong.Count > 0) throw new Exception($"{string.Join("; ", wrong)} ({all})"); if (seen != 3) throw new Exception($"{seen} runs");
    });

    /// <summary>
    /// What an application calls: the generator loads model and tower, puts the marks around a picture that the chat template leaves out and the pad token's id in its places, and answers with the tokens that the same prompt gives
    /// step by step in a session. Asked about a second picture of the same size and then about the first again, it answers each from its own rows.
    /// </summary>
    [TestMethod(Timeout = 600000)]
    public async Task VisionTowers_TheGenerator_PutsAPictureInItsPlace() => await RunTest(async accelerator =>
    {
        var all = await VisionCases(); var tokens = Enumerable.Range(0, 96).Select(i => i switch { 0 => "<pad>", 1 => "<bos>", 2 => "<eos>", 91 => "<|image>", 92 => "<image|>", 94 => "<|image|>", 90 => "[IMG_BREAK]", 89 => "[IMG_END]", 88 => "[IMG]", 87 => "<start_of_image>", 86 => "<end_of_image>", 85 => "\n\n", 84 => "\n\n\n", 83 => "\n", 82 => "<|image_pad|>", _ => ((char)(0x4E00 + i)).ToString() }).ToArray();
        foreach (var talk in all.GetProperty("talks").EnumerateArray())
        {
            string name = talk.GetProperty("name").GetString()!; byte[] towerFile = KindModel(all.GetProperty("towers")[talk.GetProperty("tower").GetInt32()]), file = KindModel(talk, null, ("tokenizer.ggml.model", "llama"), ("tokenizer.ggml.tokens", tokens),
                ("tokenizer.ggml.scores", tokens.Select((_, i) => -(float)i).ToArray()), ("tokenizer.ggml.token_type", tokens.Select(t => t.Length > 1 ? 3 : 1).ToArray()), ("tokenizer.ggml.bos_token_id", 1u), ("tokenizer.ggml.eos_token_id", 2u));
            using var gen = await GgufGenerator.CreateAsync(accelerator, new MemoryStream(file), 128, mmproj: new MemoryStream(towerFile), kvPrecision: KVCachePrecision.F32); bool lined = talk.TryGetProperty("between", out _);
            // the class of the tower, the token that the template writes, those before and behind the picture, the id in its places
            var (kind, pad, before, behind, fill) = talk.GetProperty("kind").GetString() switch
            {
                "gemma4" => (typeof(Gemma4VisionEncoder), 94, new[] { 91 }, new[] { 92 }, 0), "gemma3" => (typeof(Gemma3VisionEncoder), 87, new[] { 85, 87 }, new[] { 86, 85 }, 0), "qwen3vl" => (typeof(Qwen3VisionEncoder), 82, new int[0], new int[0], 82),
                "qwen2vl" => (typeof(Qwen25VisionEncoder), 82, new int[0], new int[0], 82), "llama" => (typeof(PixtralVisionEncoder), 88, new int[0], new[] { 89 }, 88), var other => throw new Exception($"{name}: {other}"),
            };
            if (gen.Vision is not { } tower || tower.GetType() != kind) throw new Exception($"{name}: the tower is {gen.Vision}");
            int width = talk.GetProperty("width").GetInt32(), height = talk.GetProperty("height").GetInt32(); int[] head = Ints(talk.GetProperty("head")), tail = Ints(talk.GetProperty("tail")).Skip(lined ? 1 : 0).ToArray(), prompt = head.Append(pad).Concat(tail).ToArray(); int size = width / tower.Block * (height / tower.Block); if (tower.MaxTokens != size) tower.MaxTokens = size;      // the token behind the picture is the generator's
            using var first = await tower.EncodeAsync(PictureOf(71, width, height), width, height); using var second = await tower.EncodeAsync(PictureOf(72, width, height), width, height);
            var (ids, _, places) = gen.PlacePictures(prompt, new[] { first }); var (inside, lie) = LinesOf(first, head.Length + before.Length, fill, lined ? 90 : null); var want = head.Concat(before).Concat(inside).Concat(behind).Concat(tail).ToArray();
            if (first.Tokens != size || !ids.SequenceEqual(want) || !places.Select(p => (p.Start, p.Rows, p.Columns)).SequenceEqual(lie.Select(p => (p.Start, p.Rows, p.Columns)))) throw new Exception($"{name}: the prompt became {string.Join(" ", ids)} with {string.Join(", ", places)}");
            // a line end before the picture and the empty line of its mark are one token, and so are the marks between two pictures where the vocabulary has one for four line ends
            if (pad == 87 && gen.PlacePictures(new[] { 5, 83, 87, 9 }, new[] { first }).Ids is var met && !met.SequenceEqual(new[] { 5, 84, 87 }.Concat(inside).Concat(behind).Append(9))) throw new Exception($"{name}: behind a line end the prompt became {string.Join(" ", met)}");

            using var session = await InferenceSession.CreateFromGGUFStreamAsync(accelerator, new MemoryStream(file), lastPositionLogits: true, withPictures: true); int vocab = tokens.Length; using var input = accelerator.Allocate1D<float>(64); var answers = new List<string>();
            async Task<List<int>> Steps(EncodedPicture picture, int[] question)
            {
                using var kv = GGUFDecodeKVCache.ForModel(accelerator, GGUFParser.Parse(file), 64, KVCachePrecision.F32); session.EnableGGUFDecode(kv); session.SetPictures(LinesOf(picture, places[0].Start, 0, lined ? 90 : null).Places); var step = question; var expected = new List<int>();
                try
                {
                    while (expected.Count < 5)
                    {
                        var view = input.View.SubView(0, step.Length); view.CopyFromCPU(step.Select(t => (float)t).ToArray()); var l = (await session.RunDecodeStepAsync(new() { ["input_ids"] = new Tensor(view, new[] { 1, step.Length }, "input_ids") }))["logits"];
                        var row = await l.Data.SubView(l.ElementCount - vocab, vocab).CopyToHostAsync(); int best = Array.IndexOf(row, row.Max()); if (best == 2) break; expected.Add(best); step = new[] { best };
                    }
                }
                finally { session.DisableGGUFDecode(); }
                return expected;
            }
            // a small model may say the same whatever it sees: then another word stands at the end of the question, the first with which the two pictures matter
            int word = 2; while (true) { var asked = word < 3 ? ids : ids.Append(word).ToArray(); if (!(await Steps(first, asked)).SequenceEqual(await Steps(second, asked))) { ids = asked; if (word > 2) prompt = prompt.Append(word).ToArray(); break; } if (++word == 60) throw new Exception($"{name}: both pictures give the same answers to every question: this tests nothing"); }
            foreach (var picture in new[] { first, second, first })
            {
                var expected = await Steps(picture, ids);
                var got = (await gen.GenerateAsync(prompt, new GenerationConfig { MaxNewTokens = 5 }, pictures: new[] { picture })).GeneratedTokenIds.TakeWhile(t => t != 2).ToArray(); answers.Add(string.Join(" ", got));
                if (!got.SequenceEqual(expected)) throw new Exception($"{name}, question {answers.Count}: {answers[^1]}, step by step {string.Join(" ", expected)}");
            }
            if (answers[0] != answers[2]) throw new Exception($"{name}: the first picture gives {answers[0]}, asked again {answers[2]}"); if (answers[0] == answers[1]) throw new Exception($"{name}: both pictures give {answers[0]}: this tests nothing"); await VisionReport($"{accelerator.AcceleratorType} {name}: {string.Join(", ", answers)}");
        }
    });

    /// <summary>
    /// <see cref="GGUFGraphBuilder.WhyTowerDoesNotFit"/>, from headers alone: each model takes its own tower and no tower of another kind, of another width or with inner rows it has no blocks for. The width is that of the tensors: Ministral 3's files have another number under clip.vision.projection_dim.
    /// </summary>
    [TestMethod]
    public async Task VisionTowers_FitTheirOwnModels() => await RunPureTest(async () =>
    {
        var all = await VisionCases(); var towers = all.GetProperty("towers").EnumerateArray().ToArray(); int taken = 0, refused = 0; static string Family(string p) => p.StartsWith("gemma4") ? "gemma4" : p.StartsWith("muse") ? "muse" : p;
        foreach (var talk in all.GetProperty("talks").EnumerateArray())
        {
            string name = talk.GetProperty("name").GetString()!; int own = talk.GetProperty("tower").GetInt32(); var model = GGUFParser.Parse(KindModel(talk)); string projector = towers[own].GetProperty("meta").EnumerateObject().First(m => m.Name.EndsWith("projector_type")).Value.GetString()!;
            void Refused(string what, GGUFModel tower, GGUFModel by, string because) { string? why = GGUFGraphBuilder.WhyTowerDoesNotFit(tower, by); if (why == null || !why.Contains(because)) throw new Exception($"{name}, {what}: {why ?? "taken"}"); refused++; }
            for (int i = 0; i < towers.Length; i++)
            {
                var tower = GGUFParser.Parse(KindModel(towers[i])); string other = GGUFGraphBuilder.VisionProjector(tower)!; if (i == own) { if (GGUFGraphBuilder.WhyTowerDoesNotFit(tower, model) is { } why) throw new Exception($"{name}: {why}"); taken++; }
                else if (Family(other) != Family(projector)) Refused(towers[i].GetProperty("name").GetString()!, tower, model, "do not belong together");
            }
            var mine = GGUFParser.Parse(KindModel(towers[own], null, ("clip.vision.projection_dim", 9216u))); if (GGUFGraphBuilder.WhyTowerDoesNotFit(mine, model) is { } key) throw new Exception($"{name}, another number in the key: {key}"); taken++;
            string kind = talk.GetProperty("kind").GetString()!; Refused("another width", mine, GGUFParser.Parse(KindModel(talk, null, ($"{kind}.embedding_length", 128u))), "the model's width is 128"); if (kind == "qwen3vl") Refused("one inner block", mine, GGUFParser.Parse(KindModel(talk, null, ("qwen3vl.n_deepstack_layers", 1u))), "the model takes 1");
        }
        if (taken != 12 || refused != 68) throw new Exception($"{taken} taken, {refused} refused");
        var text = GGUFParser.Parse(KindModel(all.GetProperty("talks")[0])); if (GGUFGraphBuilder.WhyTowerDoesNotFit(text, text)?.StartsWith("not a vision tower") != true) throw new Exception("a language model was taken for a tower");
    });

    /// <summary>A tower whose numbers do not fit each other or its tensors is refused with a word on what is wrong, before anything is computed.</summary>
    [TestMethod]
    public async Task VisionTowers_NumbersThatDoNotFit_AreRefused() => await RunPureTest(async () =>
    {
        var tower = (await VisionCases()).GetProperty("towers")[1]; int seen = 0;
        Task Build(Func<List<(string Name, long[] Ne, GGMLType Type, byte[] Data)>, List<(string, long[], GGMLType, byte[])>>? written, params (string, object)[] more) { GGUFGraphBuilder.BuildGraph(GGUFParser.Parse(KindModel(tower, written, more))); return Task.CompletedTask; }
        await Build(null);
        async Task No(string says, string key, object value) { await Refuses<InvalidDataException>($"{key} = {value}", () => Build(null, ($"clip.vision.{key}", value)), says); seen++; }
        foreach (int n in new[] { 0, -4, 5 }) await No("heads", "attention.head_count", n);
        foreach (int n in new[] { 0, -1, 17 }) await No("patches", "projector.scale_factor", n);
        foreach (int n in new[] { 0, -4, 1 << 20 }) await No("patches", "patch_size", n);
        await No("is [", "embedding_length", 32u); await No("is [", "feed_forward_length", 32u); await No("is [", "patch_size", 8u);
        foreach (string name in new[] { "v.position_embd.weight", "mm.input_projection.weight", "v.std_scale", "v.blk.1.attn_k_norm.weight" }) { await Refuses<InvalidDataException>($"without {name}", () => Build(t => t.Where(x => x.Name != name).ToList()), name); seen++; }
        tower = (await VisionCases()).GetProperty("towers")[2]; await Build(null);       // the one without blocks
        await No("patches", "patch_size", 0); await No("is [", "patch_size", 5); await No("patches", "projector.scale_factor", 0); await No("is [", "projector.scale_factor", 2); await No("is [", "embedding_length", 48);
        foreach (string name in new[] { "v.position_embd.weight", "mm.input_projection.weight", "v.patch_embd.bias", "v.patch_norm.2.bias" }) { await Refuses<InvalidDataException>($"without {name}", () => Build(t => t.Where(x => x.Name != name).ToList()), name); seen++; }
        tower = (await VisionCases()).GetProperty("towers")[3]; await Build(null);       // Inkling 2's
        await No("patches", "patch_size", 0); await No("is [", "patch_size", 5); await No("patches", "spatial_merge_size", 0); await No("is [", "spatial_merge_size", 3); await No("heads", "attention.head_count", 3); await No("is [", "embedding_length", 48); await No("is [", "feed_forward_length", 32);
        foreach (string name in new[] { "v.position_embd.weight", "v.class_embd", "v.class_position_embd.weight", "mm.1.weight", "mm.2.weight", "v.blk.1.attn_out.weight", "v.blk.0.ln2.weight", "v.blk.2.ls1.weight", "v.pre_ln.weight" }) { await Refuses<InvalidDataException>($"without {name}", () => Build(t => t.Where(x => x.Name != name).ToList()), name); seen++; }
        await Refuses<InvalidDataException>("24 places", () => Build(t => t.Select(x => x.Name == "v.position_embd.weight" ? (x.Name, new[] { x.Ne[0], x.Ne[1] - 1 }, x.Type, x.Data[..(int)(4 * x.Ne[0] * (x.Ne[1] - 1))]) : x).ToList()), "no square"); seen++;
        tower = (await VisionCases()).GetProperty("towers")[5]; await Build(null);       // Muse Glimmer's
        await No("patches", "patch_size", 0); await No("is [", "patch_size", 5); await No("patches", "spatial_merge_size", 0); await No("is [", "spatial_merge_size", 3); await No("heads", "attention.head_count", 3); await No("is [", "embedding_length", 48); await No("is [", "feed_forward_length", 32);
        foreach (string name in new[] { "v.position_embd.weight", "v.pre_ln.weight", "v.post_ln.weight", "mm.0.weight", "mm.1.weight", "mm.2.weight", "v.blk.1.attn_out.weight", "v.blk.0.ln2.weight" }) { await Refuses<InvalidDataException>($"without {name}", () => Build(t => t.Where(x => x.Name != name).ToList()), name); seen++; }
        await Refuses<InvalidDataException>("15 places", () => Build(t => t.Select(x => x.Name == "v.position_embd.weight" ? (x.Name, new[] { x.Ne[0], x.Ne[1] - 1 }, x.Type, x.Data[..(int)(4 * x.Ne[0] * (x.Ne[1] - 1))]) : x).ToList()), "no square"); seen++;
        if (seen != 58) throw new Exception($"{seen} files were tried");
        if (GGUFGraphBuilder.IsVisionTower(GGUFParser.Parse(KindModel(tower, null, ("clip.vision.projector_type", "resampler"))))) throw new Exception("a tower with another projector is taken for one of ours");
    });

    /// <summary>Gemma 4's prompt for a chat with pictures: each stands in front of its message's text, where Google's templates put a picture that a message begins with.</summary>
    [TestMethod]
    public async Task Gemma4Chat_PicturesStandBeforeTheirText() => await RunPureTest(async () =>
    {
        await Task.CompletedTask; string[] marks = { "<bos>", "<|turn>", "<turn|>", "<|image|>", "<|think|>", "<|channel>", "<channel|>" }; const string want = "<bos><|turn>user\n<|image|>Hi<turn|>\n<|turn>model\nHello!<turn|>\n<|turn>user\n<|image|><|image|>And these?<turn|>\n<|turn>model\n";
        var pieces = marks.Concat(want.Distinct().Select(c => c == ' ' ? "\u2581" : c.ToString())).ToArray(); var tok = new SentencePieceTokenizer(pieces, new float[pieces.Length]) { AddSpacePrefix = false };
        string Shown(int[] ids) => string.Concat(ids.Select(i => i < 0 ? "?" : pieces[i])).Replace('\u2581', ' '); var messages = new[] { ("user", "Hi"), ("assistant", "Hello!"), ("user", "And these?") };
        string got = Shown(ChatTemplates.BuildGemma4MultiTurnPromptTokens(tok, messages, thinking: false, pictures: new[] { 1, 0, 2 })); if (got != want) throw new Exception($"got\n{got}\nexpected\n{want}");
        got = Shown(ChatTemplates.BuildGemma4MultiTurnPromptTokens(tok, messages, thinking: false)); if (got != want.Replace("<|image|>", "")) throw new Exception($"without pictures\n{got}");
    });
}
