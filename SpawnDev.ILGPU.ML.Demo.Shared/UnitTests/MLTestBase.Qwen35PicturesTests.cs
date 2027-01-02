using System.IO.Compression;
using System.Text.Json;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Pipelines;
using SpawnDev.ILGPU.ML.Preprocessing;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>Pictures in a ChatML prompt (Qwen3.5): each one's three tokens stand before the text of its own message, text alone keeps its ids, and a picture anywhere but in a user's message is refused.</summary>
    [TestMethod]
    public async Task ChatML_Pictures_StandBeforeTheirText() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.CPU) throw new UnsupportedTestException("host-only check: runs on the CPU lane");
        string[] words = { "<unk>", "<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>", "\u2581user", "\u2581assistant", "\u2581Hi", "\u2581Yes", "\n" };
        var tok = new SentencePieceTokenizer(words, new float[words.Length]); int Id(string s) => System.Array.IndexOf(words, s);
        var messages = new[] { ("user", "Hi"), ("assistant", "Yes"), ("user", "Hi") }; var plain = ChatTemplates.BuildChatMLPromptTokens(tok, messages);
        if (!ChatTemplates.BuildChatMLPromptTokens(tok, messages, pictures: new[] { 0, 0, 0 }).SequenceEqual(plain)) throw new Exception("no pictures: the prompt changed");
        int[] one = { Id("<|vision_start|>"), Id("<|image_pad|>"), Id("<|vision_end|>") };
        var shown = ChatTemplates.BuildChatMLPromptTokens(tok, messages, pictures: new[] { 1, 0, 2 }); var at = Enumerable.Range(0, shown.Length).Where(i => shown[i] == one[1]).ToArray();
        if (at.Length != 3 || at.Any(i => shown[i - 1] != one[0] || shown[i + 1] != one[2])) throw new Exception($"three pictures wanted: {string.Join(",", shown)}");
        // by message: what stands between <|im_start|> and <|im_end|> (the words themselves are no tokens of this small vocabulary)
        int Turn(int i) => shown.Take(i).Count(t => t == Id("<|im_start|>")) - 1; var head = tok.Encode("user\n"); var text = tok.Encode("Hi");
        if (Turn(at[0]) != 0 || Turn(at[1]) != 2 || Turn(at[2]) != 2 || at[2] != at[1] + 3) throw new Exception($"one picture in the first message, two in the third: {string.Join(",", shown)}");
        foreach (var (first, last) in new[] { (at[0], at[0]), (at[1], at[2]) })
        {
            int begin = System.Array.LastIndexOf(shown, Id("<|im_start|>"), first) + 1, end = System.Array.IndexOf(shown, Id("<|im_end|>"), last);
            if (!shown[begin..(first - 1)].SequenceEqual(head) || !shown[(last + 2)..end].SequenceEqual(text)) throw new Exception($"role, pictures, text in this order: {string.Join(",", shown[begin..end])}");
        }
        void Refused(string what, Action act) { try { act(); } catch (ArgumentException) { return; } throw new Exception($"{what}: not refused"); }
        Refused("a picture in an answer", () => ChatTemplates.BuildChatMLPromptTokens(tok, messages, pictures: new[] { 0, 1, 0 })); Refused("counts for two of three messages", () => ChatTemplates.BuildChatMLPromptTokens(tok, messages, pictures: new[] { 1, 0 }));
        await Task.CompletedTask;
    });

    /// <summary>
    /// How a prompt ends follows the template, for each way real models write it (the ends of their chat templates, read from Hugging Face on 2026-12-23): opened by the switch (Qwen3.5), always open and in one string with the
    /// turn (QwQ, Qwen3 Thinking), left to the model (Qwen3), no reasoning at all (Qwen2.5).
    /// </summary>
    [TestMethod]
    public async Task ChatML_OpenThinking_FollowsTheTemplate() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.CPU) throw new UnsupportedTestException("host-only check: runs on the CPU lane");
        const string turn = @"<|im_start|> {%- if add_generation_prompt %}{{- '<|im_start|>assistant\n' }}", qwen35 = turn + @"{%- if enable_thinking is defined and enable_thinking is true %}{{- '<think>\n' }}{%- else %}{{- '<think>\n\n</think>\n\n' }}{%- endif %}{%- endif %}",
            qwq = @"<|im_start|> {%- if add_generation_prompt %}{{- '<|im_start|>assistant\n<think>\n' }}{%- endif %}", qwen3 = turn + @"{%- if enable_thinking is defined and enable_thinking is false %}{{- '<think>\n\n</think>\n\n' }}{%- endif %}{%- endif %}", qwen25 = turn + "{%- endif %}";
        string[] words = { "<unk>", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "\u2581user", "\u2581assistant", "\n" }; var tok = new SentencePieceTokenizer(words, new float[words.Length]); int open = 3, close = 4;
        foreach (var (name, template, on, off) in new[] { ("Qwen3.5", qwen35, "open", "empty"), ("QwQ", qwq, "open", "open"), ("QwQ, double quotes", qwq.Replace('\'', '"'), "open", "open"), ("Qwen3", qwen3, "none", "empty"), ("Qwen2.5", qwen25, "none", "none") })
            foreach (bool thinking in new[] { true, false })
            {
                var model = new GGUF.GGUFModel(); model.Metadata["tokenizer.chat_template"] = template; model.Metadata["general.architecture"] = "qwen2";
                var ids = ChatTemplates.BuildChatPrompt(model, tok, new[] { ("user", "Hi") }, thinking).PromptIds; string got = !ids.Contains(open) ? "none" : ids.Contains(close) ? "empty" : "open", want = thinking ? on : off;
                if (got != want) throw new Exception($"{name}, thinking {thinking}: the reasoning block is '{got}', the template makes it '{want}' ({string.Join(",", ids)})");
            }
        await Task.CompletedTask;
    });

    /// <summary>Qwen3.5's prompts id by id as llama.cpp renders the file's own template: thinking on (an open reasoning block at the end) and off, a system message, several turns, an earlier answer that still carries its
    /// reasoning. Reads the model's header only.</summary>
    [TestMethod(Timeout = 300000, Category = "HeavyModel")]
    public async Task Qwen35Chat_MatchesTheTemplate() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.CPU or AcceleratorType.WebGPU)) throw new UnsupportedTestException("no kernels: one desktop and one browser lane");
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available"); var expected = JsonDocument.Parse(await http.GetStringAsync("test-models/qwen35-pictures.expected.json")).RootElement;
        var file = await new ModelsHostStreamLoader(http).OpenAsync("unsloth/Qwen3.5-0.8B-GGUF", "Qwen3.5-0.8B-Q4_K_M.gguf", deselect: false, default); await using var stream = file.Stream; int n = 0;
        var model = await GGUF.GGUFParser.ParseHeaderAsync(stream, default); var tok = SentencePieceTokenizer.FromGGUF(model)!;
        foreach (var p in expected.GetProperty("prompts").EnumerateArray())
        {
            var messages = p.GetProperty("messages").EnumerateArray().Select(m => (m[0].GetString()!, m[1].GetString()!)).ToArray(); var want = p.GetProperty("ids").EnumerateArray().Select(t => t.GetInt32()).ToArray(); bool thinking = p.GetProperty("thinking").GetBoolean();
            var got = ChatTemplates.BuildChatPrompt(model, tok, messages, thinking).PromptIds; n++;
            if (!got.SequenceEqual(want)) throw new Exception($"{p.GetProperty("name")}, thinking {thinking}: '{tok.Decode(got)}' ({string.Join(",", got)}), the template gives '{tok.Decode(want)}' ({string.Join(",", want)})");
        }
        if (n < 8) throw new Exception($"{n} prompts compared");
        // Qwen3's template: the model writes the tag itself, only the switch is there
        if (ChatTemplates.OpensThinking("{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- if enable_thinking is defined and enable_thinking is false %}{{- '<think>\\n\\n</think>\\n\\n' }}{%- endif %}{%- endif %}")) throw new Exception("Qwen3's template opens no reasoning block");
    });

    /// <summary>
    /// Qwen3.5-0.8B with its vision tower, as the chat page runs it: greedy answers about drawn pictures, one, two and none in the prompt, against llama.cpp's on the same weights in float. A difference is only taken where
    /// llama.cpp's own lead was small, and the first token's log-probabilities have to agree: the answers alone do not show a wrong position (with every picture token numbered on like text the note is still read).
    /// The prompt lengths are llama.cpp's.
    /// </summary>
    [TestMethod(Timeout = 900000, Category = "HeavyModel,WasmHeavy")]
    public async Task<string> Qwen35Pictures_AnswersAsLlamaCpp() => await RunTestWithResult(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.WebGPU or AcceleratorType.Cuda or AcceleratorType.OpenCL)) throw new UnsupportedTestException("a real model: the GPU lanes");
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available"); const string repo = "unsloth/Qwen3.5-0.8B-GGUF"; const float clear = 0.3f; var rounding = Kernels.FusedDequantMatMul.Rounding; bool prefixes = GgufGenerator.EnablePrefixCache;
        // the reference is llama.cpp with the weights in float. MEASURED 2026-12-31 and 2027-01-01: Unsloth's llama.cpp b13729 with this very file on an RTX 4070 is this far from it (tools/llm-bench/first_token_against_float.py); our default may not be further off,
        // taken over all 18 prompts, written down before any result of ours and all kept (four were too few: the same llama.cpp is 0.1435 off over them on an RTX 4070 and 0.208 on an RTX 2060): which way the rounding pushes one prompt is chance, for llama.cpp as for us, so a single one only has to stay below twice llama.cpp's
        var bar = new Dictionary<string, double> { ["shapes"] = 0.1761, ["note"] = 0.1415, ["two"] = 0.1626, ["no picture"] = 0.0698,
            ["clock"] = 0.1076, ["clock use"] = 0.1255, ["sign"] = 0.3079, ["sign look"] = 0.2201, ["table"] = 0.1214, ["table all"] = 0.1962, ["smile"] = 0.1840, ["board"] = 0.1271, ["house"] = 0.1897, ["sun"] = 0.1591, ["sum"] = 0.2064, ["dots"] = 0.2601, ["three"] = 0.1948, ["neighbour"] = 0.1289 };
        var expected = JsonDocument.Parse(await http.GetStringAsync("test-models/qwen35-pictures.expected.json")).RootElement; var hub = new ModelsHostStreamLoader(http);
        using var cts = new System.Threading.CancellationTokenSource(TimeSpan.FromMinutes(12)); var file = await hub.OpenAsync(repo, "Qwen3.5-0.8B-Q4_K_M.gguf", deselect: false, cts.Token); var tower = await hub.OpenAsync(repo, "mmproj-F16.gguf", deselect: false, cts.Token);
        await using var fileStream = file.Stream; await using var towerStream = tower.Stream; List<string> report = new(), wrong = new(); var ours = new List<double>(); var pictures = new Dictionary<string, EncodedPicture>();
        using var pipe = await GgufTextGenerationPipeline.CreateFromStreamAsync(accelerator, fileStream, maxSeqLen: 1024, ct: cts.Token, mmproj: towerStream);
        try
        {
            GgufGenerator.EnablePrefixCache = false;       // the pass for the log-probabilities goes past the generator
            foreach (var p in expected.GetProperty("pictures").EnumerateObject())
            {
                using var z = new ZLibStream(new MemoryStream(Convert.FromBase64String(p.Value.GetProperty("rgb").GetString()!)), CompressionMode.Decompress); using var rgb = new MemoryStream(); z.CopyTo(rgb);
                pictures[p.Name] = await pipe.Vision!.EncodeAsync(rgb.ToArray(), p.Value.GetProperty("width").GetInt32(), p.Value.GetProperty("height").GetInt32());
            }
            foreach (var c in expected.GetProperty("cases").EnumerateArray())
            {
                string name = c.GetProperty("name").GetString()!; var shown = c.GetProperty("pictures").EnumerateArray().Select(p => pictures[p.GetString()!]).ToArray(); var want = c.GetProperty("tokens").EnumerateArray().Select(t => t.GetInt32()).ToArray();
                var lead = c.GetProperty("lead").EnumerateArray().Select(l => l.GetSingle()).ToArray(); var question = new[] { ("user", c.GetProperty("question").GetString()!) };
                var (prompt, stop) = ChatTemplates.BuildChatPrompt(pipe.Generator.Gguf, pipe.Tokenizer, question, thinking: false, pictures: new[] { shown.Length });
                int length = prompt.Length + shown.Sum(p => p.Tokens - 1); if (length != c.GetProperty("prompt_tokens").GetInt32()) throw new Exception($"{name}: a prompt of {length} tokens, llama.cpp has {c.GetProperty("prompt_tokens")}");
                var got = (await pipe.Generator.GenerateAsync(prompt, new GenerationConfig { MaxNewTokens = want.Length }, stopTokenIds: stop, pictures: shown.Length > 0 ? shown : null)).GeneratedTokenIds;
                int n = 0; while (n < got.Length && n < want.Length && got[n] == want[n]) n++;
                bool ended = n == got.Length && n == want.Length - 1;      // llama.cpp's list ends with the token that ends the turn
                if (n < want.Length && !ended && lead[n] >= clear) wrong.Add($"{name}: token {n} of {want.Length} differs where llama.cpp's lead is {lead[n]:F2}: '{pipe.Tokenizer.Decode(got)}', llama.cpp '{c.GetProperty("text").GetString()}'");
                // the first token's log-probabilities against llama.cpp's best hundred: with the exact kernels, then as llama.cpp rounds, which is how the answers above were made
                var off = new List<double>();
                foreach (var way in new[] { Kernels.ProductRounding.Exact, Kernels.ProductRounding.LikeLlamaCpp })
                {
                    Kernels.FusedDequantMatMul.Rounding = way; double most = way == Kernels.ProductRounding.Exact ? 0.06 : 2 * bar[name];
                    var (ids, _, places) = pipe.Generator.PlacePictures(prompt, shown); pipe.Session.ResetGGUFDecode(); pipe.Session.SetPictures(places); using var x = accelerator.Allocate1D(ids.Select(i => (float)i).ToArray());
                    var l = (await pipe.Session.RunDecodeStepAsync(new() { ["input_ids"] = new Tensors.Tensor(x.View, new[] { 1, ids.Length }, "input_ids") }))["logits"]; int vocabulary = l.Shape[^1];
                    using var last = accelerator.Allocate1D<float>(vocabulary); last.View.CopyFrom(l.Data.SubView(l.ElementCount - vocabulary, vocabulary)); var logits = await last.CopyToHostAsync<float>(0, vocabulary);
                    double top = logits.Max(), sum = top + Math.Log(logits.Sum(v => Math.Exp(v - top))), square = 0; int count = 0;
                    foreach (var e in c.GetProperty("first").EnumerateObject()) { double d = logits[int.Parse(e.Name)] - sum - e.Value.GetDouble(); square += d * d; count++; }
                    double rms = Math.Sqrt(square / count); if (!(rms < most)) wrong.Add($"{name}, {way}: the first token's log-probabilities are {rms:F4} rms from llama.cpp's in float, {most} at most is right"); off.Add(rms);
                }
                Kernels.FusedDequantMatMul.Rounding = rounding; ours.Add(off[1]);
                report.Add($"{name}: {off[0]:F4} rms exact, {off[1]:F4} by default, llama.cpp {bar[name]:F4}, {(n == want.Length || ended ? $"all {want.Length} tokens" : $"{n} of {want.Length} tokens, then a lead of {lead[n]:F3}")}");
                // the pipeline's own way in, as the page calls it
                if (name == "note" && !(await pipe.GenerateAsync(question, new GenerationConfig { MaxNewTokens = want.Length }, thinking: false, pictures: new IReadOnlyList<EncodedPicture>?[] { shown })).Contains("2 lemons")) throw new Exception("the pipeline's answer does not have the note's text");
            }
            double all = Math.Sqrt(ours.Average(v => v * v)), theirs = Math.Sqrt(bar.Values.Average(v => v * v)); report.Add($"all {ours.Count}: {all:F4} by default, llama.cpp {theirs:F4}");
            if (!(all <= theirs)) wrong.Insert(0, $"the first tokens' log-probabilities are {all:F4} rms from llama.cpp's in float over all prompts, llama.cpp itself is {theirs:F4}");
            if (wrong.Count > 0) throw new Exception($"{string.Join("; ", wrong)}. All of them: {string.Join("; ", report)}");       // at the end: one prompt says little, the whole list a lot
            if (accelerator.AcceleratorType == AcceleratorType.WebGPU)
            {
                // the answers above were decoded by replaying a recorded step, one plan for each arrangement of pictures; what is that worth, and does it change a longer answer?
                if (pipe.Generator.DecodeCaptureInfo is not { } plan) throw new Exception("no decode plan was recorded for this model");
                var (prompt, stop) = ChatTemplates.BuildChatPrompt(pipe.Generator.Gguf, pipe.Tokenizer, new[] { ("user", "Write a short story about a lighthouse keeper.") }, thinking: false); var times = new List<double>(); int[]? first = null;
                foreach (bool replay in new[] { false, true, false, true })
                {
                    pipe.EnableWebGPUDecodeCapture = replay; var r = await pipe.Generator.GenerateAsync(prompt, new GenerationConfig { MaxNewTokens = 64 }, stopTokenIds: stop); var s = r.Stats!;
                    times.Add((s.TotalMs - s.TimeToFirstTokenMs) / Math.Max(1, s.GeneratedTokens - 1)); first ??= r.GeneratedTokenIds;
                    if (!first.SequenceEqual(r.GeneratedTokenIds)) throw new Exception($"replaying {replay}: another answer: '{pipe.Tokenizer.Decode(r.GeneratedTokenIds)}', at first '{pipe.Tokenizer.Decode(first)}'");
                }
                report.Add($"{first!.Length} tokens of text, ms a token: every step run {times[0]:F1} / {times[2]:F1}, replayed {times[1]:F1} / {times[3]:F1} ({plan.Ops} operations)");
            }
        }
        finally { Kernels.FusedDequantMatMul.Rounding = rounding; GgufGenerator.EnablePrefixCache = prefixes; foreach (var p in pictures.Values) p.Dispose(); }
        string line = $"[qwen3.5 pictures] {accelerator.AcceleratorType}: {string.Join("; ", report)}"; Console.WriteLine(line); return line;
    });
}
