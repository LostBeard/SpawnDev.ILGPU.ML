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

    private const string Cjk = @"\u4E00-\u9FA5\u3040-\u309F\u30A0-\u30FF", Spaces = @"(?!\S)|\s+";
    // numbers in groups of three from the right: 1|234|567
    private const string Threes = @"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))";
    private const string DeepSeek3 = "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\\r\\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\\r\\n]*|" + LineTail;
    private const string Han = @"\u4E00-\u9FFF\u3400-\u4DBF\uF900-\uFAFF";
    private const string UpperNoHan = @"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}-[" + Han + "]]", LowerNoHan = @"[\p{Ll}\p{Lm}\p{Lo}\p{M}-[" + Han + "]]";
    private const string Kimi = "[" + Han + "]+|" + Lead + UpperNoHan + "*" + LowerNoHan + "+" + Contraction + "?|" + Lead + UpperNoHan + "+" + LowerNoHan + "*" + Contraction + @"?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|" + LineTail;
    private const string NoCjkLetters = @"(?:[\p{L}-[" + Cjk + @"]]\p{M}*)+";
    private const string Sentence = @" ?[^(\s|.,!?\u2026\u3002\uFF0C\u3001\u0964\u06D4\u060C)]+";
    // the letters of DeepSeek's first models: those with upper and lower case, by name
    private const string Cased =
        @"A-Za-z\u00B5\u00C0-\u00D6\u00D8-\u00F6\u00F8-\u01BA\u01BC-\u01BF\u01C4-\u0293\u0295-\u02AF\u0370-\u0373\u0376\u0377\u037B-\u037D\u037F\u0386\u0388-\u038A\u038C\u038E-\u03A1\u03A3-\u03F5" +
        @"\u03F7-\u0481\u048A-\u052F\u0531-\u0556\u10A0-\u10C5\u13A0-\u13F5\u13F8-\u13FD\u1C90-\u1CBA\u1CBD-\u1CBF\u1D00-\u1D2B\u1D6B-\u1D77\u1D79-\u1D9A\u1E00-\u1F15\u1F18-\u1F1D\u1F20-\u1F45" +
        @"\u1F48-\u1F4D\u1F50-\u1F57\u1F59\u1F5B\u1F5D\u1F5F-\u1F7D\u1F80-\u1FB4\u1FB6-\u1FBC\u1FBE\u1FC2-\u1FC4\u1FC6-\u1FCC\u1FD0-\u1FD3\u1FD6-\u1FDB\u1FE0-\u1FEC\u1FF2-\u1FF4\u1FF6-\u1FFC\u2102" +
        @"\u2107\u210A-\u2113\u2115\u2119-\u211D\u2124\u2126\u2128\u212A-\u212D\u212F-\u2134\u2139\u213C-\u213F\u2145-\u2149\u214E\u2183\u2184\u2C00-\u2C7B\u2C7E-\u2CE4\u2CEB-\u2CEE\u2CF2\u2CF3" +
        @"\uA640-\uA66D\uA680-\uA69B\uA722-\uA76F\uA771-\uA787\uA78B-\uA78E\uAB70-\uABBF\uFB00-\uFB06\uFB13-\uFB17\uFF21-\uFF3A\uFF41-\uFF5A";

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
            DeepSeek3 }),
        (new[] { "tekken-num3" }, true, new[] { Lead + Upper + "*" + Lower + "+|" + Lead + Upper + "+" + Lower + "*|" + Threes + @"|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|" + LineTail }),
        (new[] { "inkling2", "granite-embed-multi-97m" }, true, new[] { Gpt4o }),
        (new[] { "seed-coder" }, false, new[] { Contraction + @"|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}\r\n]+|" + LineTail }),
        (new[] { "spark2_5" }, false, new[] { @"\p{N}{1,3}", "[" + Cjk + "]+", "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\\r\\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+|[\\r\\n]|\\s+" + Spaces, @"\p{N}" }),
        (new[] { "flint" }, false, new[] { @"\p{N}{1,3}", "[" + Cjk + "]+", Lead + Upper + "*" + Lower + "+" + Contraction + "?|" + Lead + Upper + "+" + Lower + "*" + Contraction + @"?| ?[\p{P}\p{S}]+[\r\n]*|" + LineTail }),
        (new[] { "minicpm5" }, true, new[] { @"\p{N}{1,3}", Contraction + @"|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}+| ?[^\s\p{L}\p{N}]+[\r\n]*|" + LineTail }),
        (new[] { "youtu" }, true, new[] { @"[\u1100-\u11FF\u302E-\u302F\u3131-\u318E\u3200-\u321E\u3260-\u327E\uA960-\uA97C\uAC00-\uD7A3\uD7B0-\uD7C6\uD7CB-\uD7FB\uFFA0-\uFFBE\uFFC2-\uFFC7\uFFCA-\uFFCF\uFFD2-\uFFD7\uFFDA-\uFFDC]+"
            + @"|[\uFF01\u2026\u201C\u201D\u2018\u2019\u2014\uFF1A\uFF1B\uFF0C\u3001-\u303F\uFE30-\uFE4F]+|[\u3105-\u312F]+|[" + Cjk + "]+", Gpt4o.Replace("{1,3}", "") }),
        (new[] { "kimi-k2" }, false, new[] { Kimi }),
        (new[] { "deepseek-llm" }, false, new[] { @"[\r\n]", @"\s?[" + Cased + "]+", @"\s?[!-/:-~\uFF01-\uFF0F\uFF1A-\uFF5E\u2018-\u201F\u3000-\u3002]+", @"\s+\z", @"[\u4E00-\u9FA5\u0800-\u4E00\uAC00-\uD7FF]+", @"\p{N}" }),
        (new[] { "bailingmoe", "bailingmoe2", "llada-moe" }, false, new[] { Contraction + @"|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]|\s+" + Spaces }),
        (new[] { "exaone-moe" }, false, new[] { Contraction + @"|[^\r\n\p{L}\p{N}]?(?:\p{L}\p{M}*(?: \p{L}\p{M}*)*)+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]?|\s*[\r\n]|\s+" + Spaces }),
        (new[] { "afmoe" }, false, new[] { @"\p{N}+", @"\p{Nd}{1,3}(?=(?:\p{Nd}{3})*(?!\p{Nd}))", @"[\u4E00-\u9FFF\u3400-\u4DBF\uF900-\uFAFF\u3040-\u309F\u30A0-\u30FF\uFF65-\uFF9F\u2F00-\u2FDF]+|[\u0E00-\u0E7F]+|[\u0E80-\u0EFF]+|[\u1780-\u17FF]+"
            + @"|[\u1000-\u109F\uAA60-\uAA7F\uA9E0-\uA9FF]+|[\uAC00-\uD7AF\u1100-\u11FF]+", DeepSeek3 }),
        (new[] { "tiny_aya", "cohere2moe" }, false, new[] { @"\p{Nd}{1,3}(?=(?:\p{Nd}{3})*(?![\p{L}\p{M}\p{N}_]))", Gpt4o }),
        (new[] { "laguna" }, false, new[] { @"(?:\r?\n)+(?:[^\r\n]|\r(?!\n))*", Qwen2 }),
        (new[] { "raon" }, false, new[] { " ?[" + Cjk + "]+| ?" + NoCjkLetters + "(?: " + NoCjkLetters + ")*|" + Threes + @"| ?[^\s\p{L}\p{N}]+[\r\n/]*|" + LineTail }),
        // Llama 3's and Qwen's without the English contractions, for languages with suffixes behind an apostrophe
        (new[] { "bilge" }, false, new[] { @"[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|" + LineTail }),
        (new[] { "ufakzeka" }, false, new[] { @"[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|" + LineTail }),
        (new[] { "poro-chat", "bloom", "gpt3-finnish" }, false, new[] { Sentence }),
        (new[] { "viking" }, false, new[] { Sentence, @"\p{N}" }),
        // white space in steps of 512, 256, .. 4, then two and one
        (new[] { "jais-2" }, false, new[] { Contraction + @"|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s{512}(?!\S)|\s{256}(?!\S)|\s{128}(?!\S)|\s{64}(?!\S)|\s{32}(?!\S)|\s{16}(?!\S)|\s{8}(?!\S)|\s{4}(?!\S)|\s{1,2}(?!\S)|\s" }),
        (new[] { "chameleon" }, false, new[] { "<sentinel:[0-9]+>", "IMGIMG[A-I]{1,4}Z", @"[\t\n]|    |  ", @"\p{N}", @"[\p{P}!-/:-@\[-`{-~]", Gpt2 }),
        // words may span several words of the text: only numbers are cut, from the right
        (new[] { "superbpe" }, false, new[] { @"\p{N}+", @"(?=(?:\p{Nd}{3})+(?!\p{Nd}))" }),
        (new[] { "zonos3" }, false, new[] { @"\p{N}{1,3}| ?[^\s\p{L}\p{N}]{2,}[\r\n/]*| +(?!\S)" }),
    };

    private static readonly Dictionary<string, BpePreTokenizer> Loaded = new();
    private readonly Regex[] _patterns;

    /// <summary>A word that is itself a vocabulary entry is that token, whatever its merges would give (llama.cpp's ignore_merges).</summary>
    public bool WholeWords { get; }

    private readonly bool _han, _cased, _composes;

    private BpePreTokenizer(bool wholeWords, string[] patterns, bool composes)
    {
        WholeWords = wholeWords; _composes = composes; _han = patterns.Any(p => p.Contains("-[" + Han + "]]")); _cased = patterns.Any(p => p.Contains(Cased));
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
                if (Array.IndexOf(names, name) >= 0) return Loaded[name] = new BpePreTokenizer(wholeWords, patterns, composes: name == "raon");
        }
        throw new NotSupportedException($"GGUF tokenizer: the pre-tokenizer '{name}' (tokenizer.ggml.pre) is not implemented; without its word split the text would get wrong token ids.");
    }

    /// <summary>The text that <see cref="Split"/> takes: one of the tokenizers puts letters and their accents together first (Unicode's form C).</summary>
    public string Prepare(string text)
    {
        if (!_composes) return text;
        try { return text.Normalize(NormalizationForm.FormC); } catch (ArgumentException) { return text; }      // half a character
    }

    /// <summary>The words of <paramref name="text"/> in order, as ranges that cover all of it.</summary>
    public List<(int Start, int Length)> Split(string text)
    {
        // The patterns speak of code points and .NET matches UTF-16 units: a character outside the BMP would be two symbols of class
        // Surrogate, not one letter, digit or emoji. So match over one stand-in character of the same category per code point.
        string s = text; int[]? at = null;
        foreach (char c in text)
            if (char.IsSurrogate(c)) { (s, at) = OnePerCodePoint(text, _han, _cased); break; }

        var parts = new List<(int Start, int Length)> { (0, s.Length) };
        foreach (var re in _patterns)
        {
            var next = new List<(int, int)>(parts.Count * 2);
            foreach (var (start, length) in parts)
            {
                int done = 0;
                foreach (var m in re.EnumerateMatches(s.AsSpan(start, length)))
                {
                    if (m.Length == 0) { if (m.Index > done) { next.Add((start + done, m.Index - done)); done = m.Index; } continue; }      // a place to cut, not a word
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

    // the characters above U+FFFF that two of the patterns name: Han ones, and letters with upper and lower case
    private static bool IsHan(int c) => c is >= 0x20000 and <= 0x2A6DF or >= 0x2A700 and <= 0x2EBEF or >= 0x2F800 and <= 0x2FA1F;
    private static bool IsCased(int c) => c is >= 0x10400 and <= 0x1044F or >= 0x104B0 and <= 0x104D3 or >= 0x104D8 and <= 0x104FB or >= 0x10C80 and <= 0x10CB2 or >= 0x10CC0 and <= 0x10CF2 or >= 0x118A0 and <= 0x118DF or >= 0x1E900 and <= 0x1E943;

    private static (string Text, int[] At) OnePerCodePoint(string text, bool han, bool cased)
    {
        var sb = new StringBuilder(text.Length); var at = new List<int>(text.Length + 1);
        for (int i = 0; i < text.Length;)
        {
            at.Add(i);
            if (char.IsHighSurrogate(text[i]) && i + 1 < text.Length && char.IsLowSurrogate(text[i + 1]))
            {
                int point = char.ConvertToUtf32(text[i], text[i + 1]); var category = CharUnicodeInfo.GetUnicodeCategory(point);
                sb.Append(han && IsHan(point) ? '\u9FFE' : cased && category is UnicodeCategory.UppercaseLetter or UnicodeCategory.LowercaseLetter && !IsCased(point) ? '\u01BB' : StandIn(category));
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
