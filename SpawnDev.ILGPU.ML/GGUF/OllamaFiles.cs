using Array = System.Array;

namespace SpawnDev.ILGPU.ML.GGUF;

/// <summary>
/// Files that Ollama's own converter wrote call some keys and tensors by other names than llama.cpp's converter does, and leave out what Ollama's engine knew by itself. They are renamed where a header is read, so that everything behind it sees one
/// kind of file: the engines, the tokenizers, <see cref="GgufSupport"/>. The rules are those of Ollama, which rewrites its old files since it runs llama.cpp (<c>compatmigrate</c>, MIT). A file with llama.cpp's names is left as it is.
/// <para>What such a file holds beside the language model (<c>v.*</c>, <c>mm.*</c>, <c>a.*</c>: the towers for pictures and sound, which llama.cpp keeps in a file of their own) stays where it is and is not read.</para>
/// </summary>
internal static class OllamaFiles
{
    internal static void Settle(GGUFModel model)
    {
        var keys = model.Metadata; if (!keys.TryGetValue("general.architecture", out var named) || named is not string kind) return;
        bool Has(string key) => keys.ContainsKey($"{kind}.{key}"); bool Holds(string tensor) => Array.Exists(model.Tensors, t => t.Name == tensor);
        void Key(string old, string now) { if (keys.Remove($"{kind}.{old}", out var value)) keys.TryAdd($"{kind}.{now}", value); }
        void Tensors(string old, string now) { foreach (var t in model.Tensors) if (t.Name.Contains(old, StringComparison.Ordinal)) t.Name = t.Name.Replace(old, now, StringComparison.Ordinal); }
        void Kind(string now)
        {
            foreach (string key in keys.Keys.Where(k => k.StartsWith(kind + ".", StringComparison.Ordinal)).ToArray()) { keys.Remove(key, out var value); keys[now + key[kind.Length..]] = value!; }
            keys["general.architecture"] = kind = now;
        }
        // the word split a vocabulary of this kind has, where the file names none ("default" is another one)
        void Words(string split) { if (keys.TryGetValue("tokenizer.ggml.model", out var m) && m is "gpt2" && (!keys.TryGetValue("tokenizer.ggml.pre", out var pre) || pre is "" or "default")) keys["tokenizer.ggml.pre"] = split; }
        bool Token(int id, string text) => keys.TryGetValue("tokenizer.ggml.tokens", out var list) && list is object[] tokens && id < tokens.Length && tokens[id] is string token && token == text;

        switch (kind)
        {
            case "mistral3" when Has("rope.scaling.beta_fast") || Has("rope.scaling.mscale_all_dim") || Has("rope.scaling_beta"):
                Key("rope.scaling.beta_fast", "rope.scaling.yarn_beta_fast"); Key("rope.scaling.beta_slow", "rope.scaling.yarn_beta_slow"); Key("rope.scaling_beta", "attention.temperature_scale");
                Key("rope.scaling.mscale_all_dim", "rope.scaling.yarn_log_multiplier"); Key("rope.scaling.mscale", "rope.scaling.yarn_log_multiplier");       // the second only where there is no first
                Words("tekken"); break;
            case "gemma3" when Holds("dense.0.weight"):       // EmbeddingGemma
                keys.Remove("gemma3.attention.causal"); keys.Remove("gemma3.attention.sliding_window_pattern"); Kind("gemma-embedding");
                foreach (var t in model.Tensors) t.Name = t.Name == "norm.weight" ? "output_norm.weight" : t.Name.StartsWith("dense.0.", StringComparison.Ordinal) ? "dense_2." + t.Name[8..] : t.Name.StartsWith("dense.1.", StringComparison.Ordinal) ? "dense_3." + t.Name[8..] : t.Name;
                keys.TryAdd("gemma-embedding.rope.freq_base_swa", 10000f);
                foreach (string dense in new[] { "dense_2", "dense_3" })
                    if (Array.Find(model.Tensors, t => t.Name == dense + ".weight") is { Dimensions.Length: 2 } matrix) { keys.TryAdd($"gemma-embedding.{dense}_feat_in", (uint)matrix.Dimensions[0]); keys.TryAdd($"gemma-embedding.{dense}_feat_out", (uint)matrix.Dimensions[1]); }
                break;
            case "gemma3" when Has("rope.global.freq_base") || Has("rope.local.freq_base") || !Has("attention.layer_norm_rms_epsilon"):
                Key("rope.global.freq_base", "rope.freq_base"); Key("rope.local.freq_base", "rope.freq_base_swa"); keys.TryAdd("gemma3.rope.freq_base", 1000000f); keys.TryAdd("gemma3.attention.layer_norm_rms_epsilon", 1e-6f);
                // from 4B on the angles of the blocks that see everything are divided by 8
                if (model.GetMetadataInt("gemma3.context_length", 0) >= 131072 && !Has("rope.scaling.type") && !Has("rope.scaling.factor")) { keys["gemma3.rope.scaling.type"] = "linear"; keys["gemma3.rope.scaling.factor"] = 8f; }
                break;
            case "gemma4":
                if (keys.TryGetValue("tokenizer.ggml.model", out var tokenizer) && tokenizer is "llama") keys["tokenizer.ggml.model"] = "gemma4";
                Tensors(".ffn_gate_inp.per_expert_scale", ".ffn_down_exps.scale"); break;
            case "olmo3": Kind("olmo2"); break;
            case "nemotron_h_moe": Tensors(".ffn_latent_in.", ".ffn_latent_down."); Tensors(".ffn_latent_out.", ".ffn_latent_up.");
                if (Array.Find(model.Tensors, t => t.Name.EndsWith(".ffn_latent_down.weight", StringComparison.Ordinal)) is { Dimensions.Length: 2 } narrow) keys.TryAdd("nemotron_h_moe.moe_latent_size", (uint)narrow.Dimensions[1]);
                break;
            case "gptoss": Words("gpt-4o"); break;       // its other names are read as they are
            case "lfm2" or "lfm2moe": Words("lfm2"); break;
            case "llama" when Token(128009, "<|eot_id|>") && Token(128006, "<|start_header_id|>"): Words("llama-bpe"); break;       // Llama 3 files of the first weeks
            // a list with 0 for the blocks that have a delta net instead of heads
            case "qwen3next" or "qwen35" or "qwen35moe" when keys.TryGetValue($"{kind}.attention.head_count_kv", out var heads) && heads is object[] each:
                double most = each.Length == 0 ? 0 : each.Max(h => h is IConvertible and not string ? Convert.ToDouble(h, System.Globalization.CultureInfo.InvariantCulture) : 0); keys[$"{kind}.attention.head_count_kv"] = most > 0 ? (int)Math.Min(most, int.MaxValue) : 2; break;
            // the table of replacements as text in base 64, a character an entry
            case "bert" when keys.TryGetValue("tokenizer.ggml.precompiled_charsmap", out var map) && map is object[] { Length: > 0 } letters && Array.TrueForAll(letters, l => l is string { Length: 1 }):
                try { keys["tokenizer.ggml.precompiled_charsmap"] = Array.ConvertAll(Convert.FromBase64String(string.Concat(letters)), b => (object)b); }
                catch (FormatException e) { throw new InvalidDataException("GGUF: tokenizer.ggml.precompiled_charsmap is neither bytes nor base 64.", e); }
                break;
        }
    }
}
