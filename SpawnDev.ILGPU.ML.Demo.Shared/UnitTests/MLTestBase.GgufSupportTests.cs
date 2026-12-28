using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Pipelines;
using SpawnDev.ILGPU.ML.Preprocessing;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// One answer from the header alone: a model of a checked kind runs, on the engine that loading takes; and whatever would make its answers another model's is named: an unknown kind, a key that changes the calculation, a tensor nobody
    /// uses, one in a type that nothing reads, a tokenizer of another sort. Loading ends the same way: what the check refuses for its tokenizer or its blocks throws there too.
    /// </summary>
    [TestMethod]
    public async Task GgufSupport_AnswersFromTheHeader() => await RunPureTest(async () =>
    {
        await Task.CompletedTask; int seen = 0;
        byte[] llama = BuildTinyQuantizedLlamaGGUF(256, 256, 512, 128, new Random(1)), qwen35 = BuildTinyQwen35GGUF(256, 256, 512, 128, new Random(2)), lfm2 = BuildTinyLfm2GGUF(256, 256, 512, 128, 3, new Random(3));
        GGUFModel Model(byte[] file, params (string Key, object? Value)[] changes)
        {
            var model = GGUFParser.Parse(file); model.Metadata["tokenizer.ggml.model"] = "gpt2"; model.Metadata["tokenizer.ggml.pre"] = "qwen2"; model.Metadata["tokenizer.ggml.tokens"] = Enumerable.Range(0, 256).Select(i => $"t{i}").ToArray();
            foreach (var t in model.Tensors) if (t.Type == GGMLType.F32 && t.Dimensions.Length == 2 && t.Name.StartsWith("blk.") && !t.Name.Contains("conv.") && !t.Name.Contains("conv1d")) t.Type = GGMLType.Q8_0;       // the fast engine takes no F32 matrices; nothing here reads weights
            model.Metadata["tokenizer.ggml.merges"] = new[] { "t 1" }; model.Metadata["tokenizer.chat_template"] = "<|im_start|>"; foreach (var (key, value) in changes) if (value == null) model.Metadata.Remove(key); else model.Metadata[key] = value; return model;
        }
        void Runs(string what, GGUFModel model, GgufStanding standing, GgufEngine engine, string? remark = null)
        {
            var s = GgufSupport.Of(model); seen++; if (!s.Runs || s.Standing != standing || s.Engine != engine || (engine == GgufEngine.BatchDecoder) != (s.EngineReason == "")) throw new Exception($"{what}: {s}, {string.Join("; ", s.Missing)}");
            if (remark == null ? s.Missing.Count != 0 : s.Missing.Count != 1 || !s.Missing[0].Contains(remark)) throw new Exception($"{what}: '{string.Join("; ", s.Missing)}' instead of '{remark}'");
        }
        void Not(string what, GGUFModel model, string because)
        {
            var s = GgufSupport.Of(model); seen++; if (s.Runs || s.Missing.Count == 0 || !s.Missing.Any(m => m.Contains(because)) || !s.Text.Contains(s.Missing[0])) throw new Exception($"{what}: {s}, '{string.Join("; ", s.Missing)}' instead of '{because}'");
        }

        Runs("llama", Model(llama), GgufStanding.Checked, GgufEngine.BatchDecoder); Runs("qwen35", Model(qwen35), GgufStanding.Checked, GgufEngine.Generator); Runs("lfm2", Model(lfm2), GgufStanding.Checked, GgufEngine.Generator);
        foreach (var (kind, standing) in new (string?, GgufStanding)[] { ("llama", GgufStanding.Checked), ("lfm2", GgufStanding.Checked), ("mistral3", GgufStanding.Checked), ("lfm2moe", GgufStanding.Checked), ("seed_oss", GgufStanding.Checked), ("mistral", GgufStanding.Expected), ("nemotron_h_moe", GgufStanding.Expected), ("of-tomorrow", GgufStanding.NotSupported), ("", GgufStanding.NotSupported), (null, GgufStanding.NotSupported) })
            if (GgufSupport.OfKind(kind) != standing) throw new Exception($"the kind '{kind}' alone: {GgufSupport.OfKind(kind)} instead of {standing}");
        Runs("a kind that nobody checked with a real file", Model(BuildTinyQuantizedLlamaGGUF(256, 256, 512, 128, new Random(1), "mistral")), GgufStanding.Expected, GgufEngine.Generator);
        Runs("a chat template of its own", Model(llama, ("tokenizer.chat_template", "[INST]{{ messages[0].content }}[/INST]")), GgufStanding.Checked, GgufEngine.BatchDecoder);
        if (GgufSupport.Of(Model(llama, ("tokenizer.chat_template", "[INST]{{ messages[0].content }}[/INST]"))).Chat != ChatTemplates.ChatFormat.Template) throw new Exception("the file's own template is not what its chats are written with");
        Runs("a chat template with a fault", Model(llama, ("tokenizer.chat_template", "{% if %}")), GgufStanding.Checked, GgufEngine.BatchDecoder, "its chat template cannot be read here ("); Runs("no chat template", Model(llama, ("tokenizer.chat_template", null)), GgufStanding.Checked, GgufEngine.BatchDecoder, "no chat template");
        Runs("a block that takes the keys and values of another one, and has its own all the same", Model(BuildTinyQuantizedLlamaGGUF(256, 256, 512, 128, new Random(1), "mistral"), ("mistral.attention.shared_kv_layers", 1u)), GgufStanding.Expected, GgufEngine.Generator);
        Runs("keys with the values they have when they are left out", Model(llama, ("llama.residual_scale", 1f), ("llama.attention.causal", true), ("llama.expert_weights_scale", 0f), ("llama.vision.block_count", 24u)), GgufStanding.Checked, GgufEngine.BatchDecoder);

        Not("an unknown kind", Model(BuildTinyQuantizedLlamaGGUF(256, 256, 512, 128, new Random(1), "of-tomorrow")), "'of-tomorrow' are not known"); Not("no kind", Model(llama, ("general.architecture", null)), "does not name the kind");
        if (GgufSupport.Of(Model(BuildTinyQuantizedLlamaGGUF(256, 256, 512, 128, new Random(1), "of-tomorrow"), ("of-tomorrow.new_idea", 3))) is { Missing: not [_] } of) throw new Exception($"an unknown kind: '{string.Join("; ", of.Missing)}'");
        Not("one file of two", Model(llama, ("split.count", 2), ("split.no", 0)), "file 1 of 2"); Not("the second file of two", Model(llama, ("split.count", 2), ("split.no", 1), ("general.architecture", null)), "file 2 of 2");
        Not("a scale", Model(llama, ("llama.residual_scale", 0.22f)), "llama.residual_scale = 0.22"); Not("a list", Model(llama, ("llama.attention.recurrent", new[] { 1, 0 })), "llama.attention.recurrent, which"); Not("bidirectional", Model(llama, ("llama.attention.causal", false)), "llama.attention.causal");
        Not("heads", Model(llama, ("llama.attention.key_length", 64u), ("llama.attention.value_length", 32u)), "64 values for keys and 32");
        if (!GgufSupport.Of(Model(llama, ("llama.rope.scaling.type", "yarn"), ("llama.rope.scaling.factor", 4f), ("llama.rope.dimension_count", 32u))).Runs) throw new Exception("YaRN over a part of each head is built");
        Not("a scaling of tomorrow", Model(llama, ("llama.rope.scaling.type", "dynamic"), ("llama.rope.scaling.factor", 4f)), "llama.rope.scaling.type = dynamic");
        Not("a tower", Model(llama, ("general.architecture", "clip")), "sees or hears"); Not("an adapter", Model(llama, ("general.type", "adapter")), "LoRA");
        foreach (string sort in new[] { "bert", "t5", "rwkv", "plamo2" })
        {
            var model = Model(llama, ("tokenizer.ggml.model", sort)); Not(sort, model, $"'{sort}'"); await ExpectThrows<NotSupportedException>($"the tokenizer {sort}", () => { SentencePieceTokenizer.FromGGUF(model); return Task.CompletedTask; });
        }
        Not("a word split that is not built", Model(llama, ("tokenizer.ggml.pre", "of-tomorrow")), "'of-tomorrow'"); Not("no vocabulary", Model(llama, ("tokenizer.ggml.tokens", null)), "no vocabulary");

        var more = Model(llama); more.Tensors = more.Tensors.Append(new GGUFTensorInfo { Name = "blk.0.attn_extra.weight", Dimensions = new long[] { 256 }, Type = GGMLType.F32, DataOffset = 0 }).ToArray(); Not("a tensor that nobody uses", more, "blk.0.attn_extra.weight");
        var joined = Model(llama); joined.Tensors = joined.Tensors.Append(new GGUFTensorInfo { Name = "blk.0.ffn_gate_up_exps.weight", Dimensions = new long[] { 256, 1024, 4 }, Type = GGMLType.Q8_0, DataOffset = 0 }).ToArray(); Not("experts in a block that has none", joined, "blk.0.ffn_gate_up_exps.weight");
        var less = Model(llama); less.Tensors = less.Tensors.Where(t => t.Name != "blk.0.ffn_gate.weight").ToArray(); Not("a block without a gate", less, "ffn_gate");
        var type = Model(llama); type.Tensors.First(t => t.Name == "blk.0.attn_q.weight").Type = GGMLType.I8; Not("a type that nothing reads", type, "attn_q.weight");
        // weights of a type of tomorrow: refused by the name of the tensor, their size is not guessed, and the sizes of all others are still told
        var tomorrow = Model(llama); var odd = tomorrow.Tensors.First(t => t.Name == "blk.0.attn_q.weight"); long all = ModelNeeds.OfSizes(tomorrow, 1, 1).WeightBytes, own = GGMLTypes.TypeSize(odd.Type, tomorrow.GetTensorElementCount(odd)); odd.Type = (GGMLType)77;
        Not("a type of tomorrow", tomorrow, "attn_q.weight"); if (own <= 0 || ModelNeeds.OfSizes(tomorrow, 1, 1).WeightBytes != all - own) throw new Exception($"a type of tomorrow: {ModelNeeds.OfSizes(tomorrow, 1, 1).WeightBytes} bytes of {all}, {own} are not known");
        try { long guess = GGMLTypes.TypeSize((GGMLType)77, 256); throw new Exception($"{guess} bytes for weights of an unknown type"); } catch (NotSupportedException e) when (e.Message.Contains("77")) { }
        if (seen != 31) throw new Exception($"{seen} models instead of 31");
    });

    /// <summary>Numbers of a kind that older files do not hold: MiniCPM's from its configuration (llama.cpp has the last one upside down, so the comparison with it cannot see this), and settings no model can have are refused.</summary>
    [TestMethod]
    public async Task GgufKindRules_WithoutKeys() => await RunPureTest(async () =>
    {
        GGUFModel Model(string kind, params (string Key, object Value)[] keys)
        {
            var model = GGUFParser.Parse(BuildTinyQuantizedLlamaGGUF(256, 256, 512, 128, new Random(1), kind)); foreach (var (key, value) in keys) model.Metadata[$"{kind}.{key}"] = value; return model;
        }
        void Is(string what, float got, double want) { if (!(Math.Abs(got - want) <= 1e-6 * Math.Abs(want))) throw new Exception($"{what}: {got} instead of {want}"); }
        var old = GgufKindRules.Of(Model("minicpm")); long blocks = Model("minicpm").BlockCount; Is("MiniCPM's embedding", old.EmbeddingScale, 12); Is("MiniCPM's residual", old.ResidualScale, 1.4 / Math.Sqrt(blocks)); Is("MiniCPM's logits, 256 wide", old.LogitDivisor, 1);
        var wide = Model("minicpm"); wide.Metadata["minicpm.embedding_length"] = 2304u; Is("MiniCPM's logits, 2304 wide", GgufKindRules.Of(wide).LogitDivisor, 9); Is("with its key", GgufKindRules.Of(Model("minicpm", ("logit_scale", 3f))).LogitDivisor, 3);
        Is("no scale means 1", GgufKindRules.Of(Model("granite", ("embedding_scale", 0f))).EmbeddingScale, 1);
        await ExpectThrows<InvalidDataException>("blocks gone through for ever", () => { GgufKindRules.Of(Model("nanbeige", ("num_loops", 100000))); return Task.CompletedTask; }); await ExpectThrows<InvalidDataException>("never", () => { GgufKindRules.Of(Model("nanbeige", ("num_loops", 0))); return Task.CompletedTask; });
    });
}
