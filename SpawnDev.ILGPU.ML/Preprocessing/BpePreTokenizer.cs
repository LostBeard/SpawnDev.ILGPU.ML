using System.Globalization;
using System.Text;
using System.Text.RegularExpressions;

namespace SpawnDev.ILGPU.ML.Preprocessing;

/// <summary>
/// The pre-tokenizer of a byte-level BPE vocabulary: splits text into the words whose bytes may merge. Merges are learned
/// inside these words, so encoding without the split joins symbols across word borders. The GGUF key <c>tokenizer.ggml.pre</c>
/// names it; the names, patterns and the whole-word flag follow llama.cpp's table (src/llama-vocab.cpp, MIT), with the original
/// tokenizer.json pattern where llama.cpp had to rewrite it for std::regex. Until 2026-12-21 GGUF text was merged with no split.
/// </summary>
internal sealed class BpePreTokenizer
{
    // without regard to case, and the long s is an s then
    private const string Contraction = "(?:'[sS\u017F]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])";
    private const string LineTail = @"\s*[\r\n]+|\s+(?!\S)|\s+";
    private const string Gpt2 = @"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)";
    private const string Llama3 = Contraction + @"|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|" + LineTail;
    private const string Qwen2 = Contraction + @"|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|" + LineTail;
    // Qwen2's with combining marks kept inside words
    private const string Qwen35 = Contraction + @"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|" + LineTail;
    // Llama 3's with marks and the two joiners inside words, for Arabic and the scripts of India
    private const string K2 = Contraction + @"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}\u200C\u200D]+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|" + LineTail;
    private const string Upper = @"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]", Lower = @"[\p{Ll}\p{Lm}\p{Lo}\p{M}]", Lead = @"[^\r\n\p{L}\p{N}]?";
    private const string Gpt4o = Lead + Upper + "*" + Lower + "+" + Contraction + "?|" + Lead + Upper + "+" + Lower + "*" + Contraction + @"?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|" + LineTail;
    private const string Tekken = Lead + Upper + "*" + Lower + "+|" + Lead + Upper + "+" + Lower + @"*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|" + LineTail;

    private static readonly (string[] Names, bool WholeWords, string[] Patterns)[] Table =
    {
        (new[] { "default" }, false, new[] { @"[\p{P}\$\+<=>\^~\|]+", Gpt2, @"\p{N}+", "[0-9][0-9][0-9]" }),
        (new[] { "gpt-2", "phi-2", "jina-es", "jina-de", "gigachat", "jina-v2-es", "jina-v2-de", "a.x-4.0", "mellum", "modern-bert", "jina-v1-en",
            "jina-v2-code", "roberta-bpe", "exaone4", "mpt", "olmo", "jais", "trillion", "granite-docling" }, false, new[] { Gpt2 }),
        (new[] { "starcoder", "refact", "command-r", "smollm", "codeshell", "exaone", "minerva-7b", "mellum2" }, false, new[] { @"\p{N}", Gpt2 }),
        (new[] { "llama3", "llama-v3", "llama-bpe", "falcon3", "falcon-h1", "midm-2.0", "jina-v5-nano", "lfm2", "glm4", "glm5" }, true, new[] { Llama3 }),
        (new[] { "dbrx", "smaug-bpe", "chatglm-bpe" }, false, new[] { Llama3 }),
        (new[] { "qwen2", "deepseek-r1-qwen", "kormo", "f2llmv2", "domyn-edge", "megrez", "stablelm2", "hunyuan", "solar-open", "grok-2" }, false, new[] { Qwen2 }),
        (new[] { "qwen35" }, false, new[] { Qwen35 }),
        (new[] { "qwen4" }, true, new[] { Qwen35 }),
        (new[] { "k2-horizon" }, false, new[] { K2 }),
        (new[] { "gpt-4o", "llama4", "kanana2", "talkie", "minimax-m2" }, false, new[] { Gpt4o }),
        (new[] { "tekken", "pixtral" }, true, new[] { Tekken }),
        (new[] { "falcon" }, false, new[] { @"[\p{P}\$\+<=>\^~\|`]+", Gpt2, "[0-9][0-9][0-9]" }),
        (new[] { "deepseek-coder" }, false, new[] { @"[\r\n]", @"\s?\p{L}+", @"\s?\p{P}+", "[\u4e00-\u9fa5\u0800-\u4e00\uac00-\ud7ff]+", @"\p{N}" }),
        (new[] { "deepseek-v3", "hunyuan-dense", "joyai-llm", "hy_v4" }, false, new[] { @"\p{N}{1,3}", "[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+",
            "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\\r\\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\\r\\n]*|" + LineTail }),
    };

    private static readonly Dictionary<string, BpePreTokenizer> Loaded = new();
    private readonly Regex[] _patterns;

    /// <summary>A word that is itself a vocabulary entry is that token, whatever its merges would give (llama.cpp's ignore_merges).</summary>
    public bool WholeWords { get; }

    private BpePreTokenizer(bool wholeWords, string[] patterns)
    {
        WholeWords = wholeWords;
        _patterns = Array.ConvertAll(patterns, p => new Regex(p, RegexOptions.CultureInvariant | RegexOptions.Compiled));
    }

    /// <summary>Whether <see cref="For"/> has the pre-tokenizer of this name.</summary>
    internal static bool Knows(string? name) => string.IsNullOrEmpty(name) || Table.Any(t => Array.IndexOf(t.Names, name) >= 0);

    /// <summary>The pre-tokenizer a GGUF names; null or empty (an old file without the key) is llama.cpp's "default".</summary>
    public static BpePreTokenizer For(string? name)
    {
        if (string.IsNullOrEmpty(name)) name = "default";
        lock (Loaded)
        {
            if (Loaded.TryGetValue(name, out var p)) return p;
            foreach (var (names, wholeWords, patterns) in Table)
                if (Array.IndexOf(names, name) >= 0) return Loaded[name] = new BpePreTokenizer(wholeWords, patterns);
        }
        throw new NotSupportedException($"GGUF tokenizer: the pre-tokenizer '{name}' (tokenizer.ggml.pre) is not implemented; without its word split the text would get wrong token ids.");
    }

    /// <summary>The words of <paramref name="text"/> in order, as ranges that cover all of it.</summary>
    public List<(int Start, int Length)> Split(string text)
    {
        // The patterns speak of code points and .NET matches UTF-16 units: a character outside the BMP would be two symbols of class
        // Surrogate, not one letter, digit or emoji. So match over one stand-in character of the same category per code point.
        string s = text; int[]? at = null;
        foreach (char c in text)
            if (char.IsSurrogate(c)) { (s, at) = OnePerCodePoint(text); break; }

        var parts = new List<(int Start, int Length)> { (0, s.Length) };
        foreach (var re in _patterns)
        {
            var next = new List<(int, int)>(parts.Count * 2);
            foreach (var (start, length) in parts)
            {
                int done = 0;
                foreach (var m in re.EnumerateMatches(s.AsSpan(start, length)))
                {
                    if (m.Length == 0) continue;
                    if (m.Index > done) next.Add((start + done, m.Index - done));   // text no alternative matched is a word of its own
                    next.Add((start + m.Index, m.Length));
                    done = m.Index + m.Length;
                }
                if (length > done) next.Add((start + done, length - done));
            }
            parts = next;
        }
        if (at != null)
            for (int i = 0; i < parts.Count; i++)
            {
                int a = at[parts[i].Start], b = at[parts[i].Start + parts[i].Length];
                parts[i] = (a, b - a);
            }
        return parts;
    }

    private static (string Text, int[] At) OnePerCodePoint(string text)
    {
        var sb = new StringBuilder(text.Length); var at = new List<int>(text.Length + 1);
        for (int i = 0; i < text.Length;)
        {
            at.Add(i);
            if (char.IsHighSurrogate(text[i]) && i + 1 < text.Length && char.IsLowSurrogate(text[i + 1]))
            {
                sb.Append(StandIn(CharUnicodeInfo.GetUnicodeCategory(char.ConvertToUtf32(text[i], text[i + 1]))));
                i += 2;
            }
            else sb.Append(text[i++]);
        }
        at.Add(text.Length);
        return (sb.ToString(), at.ToArray());
    }

    // one BMP character per category that no pattern names literally
    private static char StandIn(UnicodeCategory c) => c switch
    {
        UnicodeCategory.UppercaseLetter => '\u0100',
        UnicodeCategory.LowercaseLetter => '\u0101',
        UnicodeCategory.TitlecaseLetter => '\u01C5',
        UnicodeCategory.ModifierLetter => '\u02B0',
        UnicodeCategory.OtherLetter => '\u01BB',
        UnicodeCategory.NonSpacingMark => '\u0300',
        UnicodeCategory.SpacingCombiningMark => '\u0903',
        UnicodeCategory.EnclosingMark => '\u0488',
        UnicodeCategory.DecimalDigitNumber => '\u0660',
        UnicodeCategory.LetterNumber => '\u2160',
        UnicodeCategory.OtherNumber => '\u00BC',
        UnicodeCategory.ConnectorPunctuation => '\u203F',
        UnicodeCategory.DashPunctuation => '\u2010',
        UnicodeCategory.OpenPunctuation => '\u2045',
        UnicodeCategory.ClosePunctuation => '\u2046',
        UnicodeCategory.InitialQuotePunctuation => '\u00AB',
        UnicodeCategory.FinalQuotePunctuation => '\u00BB',
        UnicodeCategory.OtherPunctuation => '\u00A1',
        UnicodeCategory.MathSymbol => '\u00AC',
        UnicodeCategory.CurrencySymbol => '\u00A2',
        UnicodeCategory.ModifierSymbol => '\u00A8',
        UnicodeCategory.OtherSymbol => '\u00A6',
        UnicodeCategory.Format => '\u200E',
        UnicodeCategory.PrivateUse => '\uE000',
        _ => '\u0378',   // unassigned
    };
}
