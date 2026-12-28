using SpawnDev.ILGPU.ML.GGUF;

namespace SpawnDev.ILGPU.ML.Qwen3Tts;

/// <summary>
/// Views of a Qwen3-TTS GGUF that the existing builders read. The talker is a plain Qwen3 decoder (RMSNorm, GQA with per-head q/k RMSNorm,
/// NeoX RoPE, SwiGLU) that takes summed text + codec embeddings and ends in a codec head, so it runs as <see cref="GGUFGraphBuilder"/>'s
/// qwen3 graph with <c>inputs_embeds</c> once its tensors carry llama.cpp's names.
/// <para>
/// cstr's layout (<c>general.architecture</c> = "qwen3tts"): talker.blk.N.* (llama.cpp suffixes), talker.output_norm, talker.output
/// (the codec head), talker.token_embd (the CODEC embedding), talker.token_embd_text + talker.text_proj.* (the text embedding and its
/// projection), code_pred.*, and the codec decoder. The talker's M-RoPE sections ("mrope_section", "rope_interleaved") collapse to plain
/// NeoX RoPE for speech, where all three position axes carry the same number; the q/k rows are stored in NeoX order.
/// </para>
/// </summary>
public static class Qwen3TtsGguf
{
    /// <summary>
    /// The talker's Qwen3 stack and codec head as a "qwen3" model for <see cref="GGUFGraphBuilder.BuildGraph"/> with
    /// <c>acceptInputsEmbeds</c>: blk.N.*, output_norm and output, renamed copies of the file's tensor entries (same data offsets, so it
    /// reads from the same file or stream). The sizes come from the tensor shapes, which cannot disagree with the weights; the
    /// embeddings are left out (they are summed outside the stack), so <c>logits</c> are the codec head's.
    /// </summary>
    /// <exception cref="NotSupportedException">Not cstr's layout.</exception>
    public static GGUFModel TalkerView(GGUFModel file) => StackView(file, "talker", "talker.output.weight");

    /// <summary>
    /// The code predictor's Qwen3 stack (cstr: code_pred.blk.N.*, code_pred.output_norm) as a "qwen3" model with <c>inputs_embeds</c>, like
    /// <see cref="TalkerView"/>. It has a head per codebook (code_pred.output.0 .. 14); the graph's own head is the first one, and a step reads
    /// <see cref="HiddenOutput"/> (exposed with <see cref="ExposeHidden"/>) to apply the head of its codebook.
    /// </summary>
    public static GGUFModel CodePredictorView(GGUFModel file) => StackView(file, "code_pred", "code_pred.output.0.weight");

    /// <summary>The graph's final-norm output, [1, rows, hidden]: the talker's hidden state the code predictor starts from, and the code predictor's own
    /// before its per-codebook heads.</summary>
    public const string HiddenOutput = "final_norm_out";

    /// <summary>A <c>graphTransform</c> for <see cref="InferenceSession.CreateFromGGUFStreamAsync"/> that also returns <see cref="HiddenOutput"/>
    /// (<paramref name="hidden"/> wide: the view's embedding length).</summary>
    public static Action<Graph.ModelGraph, Dictionary<string, float[]>> ExposeHidden(int hidden)
        => (graph, _) => graph.Outputs.Add(new Graph.GraphValueInfo { Name = HiddenOutput, Shape = new[] { 1, -1, hidden } });

    static GGUFModel StackView(GGUFModel file, string part, string head)
    {
        string pre = part + ".";
        if (file.FindTensor(pre + "blk.0.attn_q.weight") == null || file.FindTensor(head) == null)
            throw new NotSupportedException($"{file.Name}: no {pre}blk.* / {head} tensors; only cstr's Qwen3-TTS layout (general.architecture = \"qwen3tts\") is read so far");
        var tensors = new List<GGUFTensorInfo>();
        foreach (var t in file.Tensors)
        {
            string? name = t.Name.StartsWith(pre + "blk.", StringComparison.Ordinal) || t.Name == pre + "output_norm.weight" ? t.Name[pre.Length..]
                : t.Name == head ? "output.weight" : null;
            if (name != null) tensors.Add(new GGUFTensorInfo { Name = name, Dimensions = t.Dimensions, Type = t.Type, DataOffset = t.DataOffset });
        }
        long Dim(string tensor, int axis) => file.FindTensor(tensor)!.Dimensions[axis];
        int hidden = (int)Dim(pre + "output_norm.weight", 0);
        int headDim = (int)Dim(pre + "blk.0.attn_q_norm.weight", 0);
        int heads = (int)(Dim(pre + "blk.0.attn_q.weight", 1) / headDim);
        int kvHeads = (int)(Dim(pre + "blk.0.attn_k.weight", 1) / headDim);
        int ffn = (int)Dim(pre + "blk.0.ffn_gate.weight", 1);
        int vocab = (int)Dim(head, 1);
        int layers = tensors.Count(t => t.Name.EndsWith(".attn_q.weight", StringComparison.Ordinal));
        // the code predictor has the talker's norm and rotary settings (the official config repeats them)
        float Float(string key, float fallback) => file.Metadata.TryGetValue(key, out var v) && v is not null ? Convert.ToSingle(v) : fallback;

        var view = new GGUFModel { Version = file.Version, Alignment = file.Alignment, DataStartOffset = file.DataStartOffset, Tensors = tensors.ToArray() };
        view.Metadata["general.architecture"] = "qwen3";
        view.Metadata["general.name"] = $"{file.Name} {part}";
        view.Metadata["qwen3.block_count"] = (uint)layers;
        view.Metadata["qwen3.embedding_length"] = (uint)hidden;
        view.Metadata["qwen3.feed_forward_length"] = (uint)ffn;
        view.Metadata["qwen3.attention.head_count"] = (uint)heads;
        view.Metadata["qwen3.attention.head_count_kv"] = (uint)kvHeads;
        view.Metadata["qwen3.attention.key_length"] = (uint)headDim;
        view.Metadata["qwen3.attention.value_length"] = (uint)headDim;
        view.Metadata["qwen3.attention.layer_norm_rms_epsilon"] = Float("qwen3tts.talker.rms_norm_eps", 1e-6f);
        view.Metadata["qwen3.rope.freq_base"] = Float("qwen3tts.talker.rope_theta", 1_000_000f);
        view.Metadata["qwen3.context_length"] = (uint)(file.Metadata.TryGetValue("qwen3tts.talker.max_pos", out var mp) && mp is not null ? Convert.ToUInt32(mp) : 32768u);
        view.Metadata["qwen3.vocab_size"] = (uint)vocab;
        return view;
    }
}
