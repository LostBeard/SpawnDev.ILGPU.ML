using System.Text;
using System.Text.Json;

namespace SpawnDev.ILGPU.ML.Preprocessing;

/// <summary>An answer of a model in its parts: what it thought, what it says, and the tools it calls.</summary>
/// <param name="Reasoning">What the model thought before it answered, without the marks around it. Not meant to be shown or spoken as its answer.</param>
/// <param name="Answer">What the model says.</param>
/// <param name="Calls">The tools it calls, in order.</param>
public sealed record ChatReply(string Reasoning, string Answer, IReadOnlyList<ChatTemplates.ParsedToolCall> Calls)
{
    /// <summary>The text of calls that cannot be read: one that is cut short, or one that is not what its marks promise. Nothing of it is in <see cref="Answer"/>. Empty when every call was read.</summary>
    public string UnreadCalls { get; init; } = "";
    /// <summary>
    /// The reply as the model wrote it, marks and all. This is what goes into the conversation as the assistant's message: <see cref="ChatTemplates.BuildChatPrompt"/> takes it apart again and gives reasoning, text and calls to the model's template.
    /// </summary>
    public string Text { get; init; } = "";
    /// <summary>The text ended while the model was still thinking: there is no answer yet.</summary>
    public bool StillReasoning { get; init; }
}

/// <summary>
/// Reads an answer while it is written, and tells reasoning, text and tool calls apart, whatever form the model gives them. Models answer in the form of their own chat template, and there are many: <c>&lt;think&gt;</c>, <c>[THINK]</c> (Mistral),
/// channels (gpt-oss, Gemma 4) and messages to oneself (Muse, Inkling 2) for the reasoning; JSON between tags, XML (Qwen3.5, Seed), names with keys and values (GLM, K2-Horizon), Python (LFM2.5, Llama), <c>[TOOL_CALLS]</c> (Mistral), DSML
/// (DeepSeek) and more for the calls. <see cref="ChatTemplates.ReaderFor"/> makes the reader for a prompt, <see cref="ChatTemplates.ReadReply"/> reads a finished answer.
/// <para>The pieces of <see cref="Push"/> and <see cref="Finish"/> together are the reply, with these exceptions, which only the end can tell: <see cref="Piece.TakeBack"/>; a call as bare JSON behind other text; and a call that ends the reply
/// inside a reasoning that was never closed. In the last two the text of the call has come as a piece, and is not in the finished <see cref="ChatReply"/>.</para>
/// </summary>
public sealed class ChatReplyReader
{
    /// <summary>What new text brought.</summary>
    /// <param name="Reasoning">More reasoning, or empty.</param>
    /// <param name="Answer">More of the answer, or empty. White space at its end waits for more text, and so does a mark that has only begun.</param>
    /// <param name="TakeBack">What came as the answer so far was something else, and this piece brings it again as what it is. Mostly it was reasoning: the reply began inside it, and only the end of the prompt could have told.</param>
    public readonly record struct Piece(string Reasoning, string Answer, bool TakeBack = false);

    private enum What { Think, ThinkEnd, Call, Header, Message, Nothing, End }
    private enum Form { Tags, Keys, Function, Gemma, Python, Mistral, Invokes, DeepSeek, Json, Named, Wrapped, NamedText, Llama }
    private sealed record Mark(string Text, What What, string? Close = null, Form Form = default);

    private static readonly Mark[] Marks =
    {
        new("<think>", What.Think, "</think>"), new("</think>", What.ThinkEnd), new("[THINK]", What.Think, "[/THINK]"), new("[/THINK]", What.ThinkEnd), new("<seed:think>", What.Think, "</seed:think>"), new("</seed:think>", What.ThinkEnd),
        new("<ifm|think>", What.Think, "</ifm|think>"), new("</ifm|think>", What.ThinkEnd), new("<ifm|think_fast>", What.Think, "</ifm|think_fast>"), new("</ifm|think_fast>", What.ThinkEnd),
        new("<ifm|think_faster>", What.Think, "</ifm|think_faster>"), new("</ifm|think_faster>", What.ThinkEnd), new("<|channel>thought", What.Think, "<channel|>"), new("<|channel>", What.Think, "<channel|>"), new("<channel|>", What.ThinkEnd),

        new("<tool_call>", What.Call, "</tool_call>", Form.Tags), new("<seed:tool_call>", What.Call, "</seed:tool_call>", Form.Tags), new("<ifm|tool_call>", What.Call, "</ifm|tool_call>", Form.Keys),
        new("<function=", What.Call, "</function>", Form.Function), new("<|tool_call>", What.Call, "<tool_call|>", Form.Gemma), new("<|tool_call_start|>", What.Call, "<|tool_call_end|>", Form.Python),
        new("[TOOL_CALLS]", What.Call, null, Form.Mistral), new("<｜DSML｜ calls>", What.Call, "</｜DSML｜ calls>", Form.Invokes), new("<｜DSML｜function_calls>", What.Call, "</｜DSML｜function_calls>", Form.Invokes),
        new("<atem:function_calls>", What.Call, "</atem:function_calls>", Form.Invokes), new("<｜tool▁call▁begin｜>", What.Call, "<｜tool▁call▁end｜>", Form.DeepSeek), new("<|tool_call|>", What.Call, "<|/tool_call|>", Form.Json),
        new("<|python_tag|>", What.Call, null, Form.Llama),

        new("<|start|>", What.Header), new("<|channel|>", What.Header), new("<|message_model|>", What.Header), new("<|message|>", What.Message), new("<|content_text|>", What.Message), new("<|content_thinking|>", What.Message),
        new("<|content_invoke_tool_json|>", What.Message), new("<|content_invoke_tool_text|>", What.Message),

        new("</tool_call>", What.Nothing), new("</seed:tool_call>", What.Nothing), new("<ifm|tool_calls>", What.Nothing), new("</ifm|tool_calls>", What.Nothing), new("<｜tool▁calls▁begin｜>", What.Nothing), new("<｜tool▁calls▁end｜>", What.Nothing),
        new("<|end|>", What.End), new("<|call|>", What.End), new("<|return|>", What.End), new("<|eom|>", What.End), new("<|eot|>", What.End), new("<|end_message|>", What.End), new("<|content_model_end_sampling|>", What.End),
    };
    // where the head of a message ends, or another begins; and where the text of a message ends
    private static readonly Mark[] Heads = Marks.Where(m => m.What == What.Message || m.Text is "<|start|>" or "<|message_model|>").ToArray(), Ends = Marks.Where(m => m.What is What.Header or What.End).ToArray();
    private const int LongestMark = 32, LongestHead = 256;

    /// <summary>The tokens a reader of the answer needs, which a tokenizer therefore writes into its text even where the vocabulary has them as control tokens.</summary>
    internal static readonly HashSet<string> Shown = new(StringComparer.Ordinal)
    {
        "<think>", "</think>", "[THINK]", "[/THINK]", "<seed:think>", "</seed:think>", "<ifm|think>", "</ifm|think>", "<ifm|think_fast>", "</ifm|think_fast>", "<ifm|think_faster>", "</ifm|think_faster>", "<|channel>", "<channel|>",
        "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>", "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>", "<seed:tool_call>", "</seed:tool_call>", "<ifm|tool_call>", "</ifm|tool_call>", "<ifm|tool_calls>",
        "</ifm|tool_calls>", "<ifm|arg_key>", "</ifm|arg_key>", "<ifm|arg_type>", "</ifm|arg_type>", "<ifm|arg_value>", "</ifm|arg_value>", "<|tool_call>", "<tool_call|>", "<|\"|>", "<|tool_call_start|>", "<|tool_call_end|>",
        "[TOOL_CALLS]", "[ARGS]", "[CALL_ID]", "｜DSML｜", "<｜tool▁calls▁begin｜>", "<｜tool▁calls▁end｜>", "<｜tool▁call▁begin｜>", "<｜tool▁call▁end｜>", "<｜tool▁sep｜>", "<|tool_call|>", "<|/tool_call|>", "<|python_tag|>",
        "<|start|>", "<|channel|>", "<|message|>", "<|constrain|>", "<|message_model|>", "<|content_text|>", "<|content_thinking|>", "<|content_invoke_tool_json|>", "<|content_invoke_tool_text|>",
    };

    private readonly IReadOnlyList<string>? _tools; private readonly HashSet<string>? _names; private readonly bool _bare; private readonly Mark[] _marks;
    private readonly StringBuilder _all = new(), _reasoning = new(), _answer = new(), _unread = new(), _newReasoning = new(), _newAnswer = new(); private readonly List<ChatTemplates.ParsedToolCall> _calls = new();
    private string _text = ""; private int _at, _seen;      // the text from _at on is not decided yet; before _seen there is no end of the call that _at is in
    private enum Part { Answer, Reasoning, Call, Head }
    private Part _part; private string? _close; private Mark? _call; private string _name = "", _head = "";
    private bool _marked, _messages, _began;                // a mark was read; one of a form made of messages; and the text of a message began
    private bool _thought, _gave, _takeBack;                // the reasoning is over; a piece brought some of the answer; the next one takes it back
    private string _space = "", _thinkSpace = "";           // white space that waits for more text
    private StringBuilder? _held; private bool _begun;      // the beginning of an answer that may turn out to be a call without marks; it is one so far, and only the end can tell

    /// <summary>A reader for one reply.</summary>
    /// <param name="toolsJson">The tools the model was offered, as JSON; null when there were none. Their declarations say whether <c>12</c> is a number or a text, and with tools an answer that is nothing but bare JSON or a call in Python counts as a call.</param>
    /// <param name="promptEnd">What of the prompt the reply goes on with (<see cref="ChatTemplates.EndOfPrompt"/>): many templates open the reasoning themselves, and then only the prompt tells that the reply begins inside it.</param>
    public ChatReplyReader(IReadOnlyList<string>? toolsJson = null, string promptEnd = "") : this(toolsJson, promptEnd, toolsJson != null, null) { }

    /// <param name="bare">Look for calls without marks.</param>
    /// <param name="has">Whether the model has a mark (its tag, or the token in it); null: all of them count.</param>
    internal ChatReplyReader(IReadOnlyList<string>? toolsJson, string promptEnd, bool bare, Func<string, bool>? has)
    {
        _tools = toolsJson; _bare = bare; _held = bare ? new() : null; _marks = has == null ? Marks : Marks.Where(m => IsCommon(m.Text) || has(Token(m.Text))).ToArray();
        if (toolsJson is { Count: > 0 }) { _names = toolsJson.Select(ChatTemplates.NameOfTool).OfType<string>().ToHashSet(StringComparer.Ordinal); if (_names.Count == 0) _names = null; }
        int open = -1; foreach (var m in _marks) if (m.What is What.Think or What.Header) open = Math.Max(open, promptEnd.LastIndexOf(m.Text, StringComparison.Ordinal)); if (open < 0) return;
        if (_marks.Any(m => m.What == What.Header && string.CompareOrdinal(promptEnd, open, m.Text, 0, m.Text.Length) == 0)) { int start = promptEnd.LastIndexOf("<|start|>", open, StringComparison.Ordinal); if (start >= 0) open = start; }
        Push(promptEnd[open..]); if (_part == Part.Head) { _head += _text[_at..]; _began = true; }
        _text = ""; _at = _seen = 0; _all.Clear(); _reasoning.Clear(); _answer.Clear(); _space = _thinkSpace = ""; _gave = false; _held = bare ? new() : null; _begun = false;
    }
    // what any model may write, whether its template has it or not: tools may have been offered in this form, and many models were trained on another one's answers
    private static bool IsCommon(string mark) => mark is "<think>" or "</think>" or "<tool_call>" or "</tool_call>" or "<function=";
    private static string Token(string mark) => mark.Contains("｜DSML｜", StringComparison.Ordinal) ? "｜DSML｜" : mark == "<|channel>thought" ? "<|channel>" : mark;

    /// <summary>
    /// An earlier reply for a chat template, which wants its parts: the reasoning when it reads one (<paramref name="thoughts"/>), the calls when it takes them. What the template has no place for, and what cannot be read, stays in the text as it came.
    /// </summary>
    internal static (string? Reasoning, string Said, List<ChatTemplates.ParsedToolCall>? Calls) TakeApart(string reply, bool thoughts, bool calls, IReadOnlyList<string>? toolsJson)
    {
        ChatReply Whole(string text) { var reader = new ChatReplyReader(toolsJson, "", bare: false, null); reader.Push(text); return reader.Finish().Reply; }
        if (reply.Contains("<|message|>", StringComparison.Ordinal) || reply.Contains("<|content_", StringComparison.Ordinal))
        {
            var all = Whole(reply); if (all.UnreadCalls.Length > 0 || all.Reasoning.Length > 0 && !thoughts || all.Calls.Count > 0 && !calls) return (null, reply, null); return (all.Reasoning.Length > 0 ? all.Reasoning : null, all.Answer, all.Calls.Count > 0 ? new(all.Calls) : null);
        }
        int first = -1, end = 0; foreach (var m in Marks) if (m.What == What.ThinkEnd && reply.IndexOf(m.Text, StringComparison.Ordinal) is >= 0 and int at && (first < 0 || at < first)) { first = at; end = at + m.Text.Length; }
        string? thought = null; string front = reply[..end], said = reply[end..]; if (thoughts && end > 0) { var opening = Whole(front); if (opening.Calls.Count == 0 && opening.UnreadCalls.Length == 0) { thought = opening.Reasoning; front = opening.Answer.Length > 0 ? opening.Answer + "\n\n" : ""; said = said.TrimStart('\n', '\r'); } }
        if (calls && Whole(said) is { Calls.Count: > 0, UnreadCalls: "", Reasoning: "" } parts) return (thought, (front + parts.Answer).Trim(), new(parts.Calls)); return (thought, front + said, null);
    }

    /// <summary>Whether what comes next belongs to the answer so far: not inside reasoning, a call, or the head of a message. Also true before the first token of a reply whose reasoning the model opens itself: only its first tokens tell.</summary>
    public bool InAnswer => _part == Part.Answer;

    /// <summary>Takes the next text of the reply.</summary>
    public Piece Push(string text)
    {
        _all.Append(text); _text = _at < _text.Length ? _text[_at..] + text : text; _seen = Math.Max(0, _seen - _at); _at = 0; Read(false); return Take();
    }

    /// <summary>The reply is complete: its parts, and what of them no piece has brought yet.</summary>
    public (ChatReply Reply, Piece Last) Finish()
    {
        Read(true); bool thinking = _part == Part.Reasoning; string left = _text[_at..]; _text = ""; _at = _seen = 0;
        if (_part == Part.Call) EndCall(left, false); else if (_part == Part.Head) { if (!_began) { _marked = false; Say(_head + left); } else if ((_head + left).Contains("to=", StringComparison.Ordinal)) Unread(_head + left); }
        _part = Part.Answer; if (thinking && _bare) CallsInReasoning();
        if (_bare && _calls.Count == 0)
        {
            string all = _held?.ToString() ?? _answer.ToString(), rest = Bare(all);
            if (_calls.Count > 0) { _marked = true; if (_held != null) { _held = null; _space = ""; Say(rest); } else { _answer.Clear(); _answer.Append(rest.Trim()); } }
        }
        Release(); if (!_marked) { _answer.Append(_space); _newAnswer.Append(_space); }
        return (new ChatReply(_reasoning.ToString(), _answer.ToString(), _calls) { Text = _all.ToString(), UnreadCalls = _unread.ToString(), StillReasoning = thinking && _calls.Count == 0 }, Take());
    }

    private Piece Take()
    {
        var piece = new Piece(_newReasoning.ToString(), _newAnswer.ToString(), _takeBack); _newReasoning.Clear(); _newAnswer.Clear(); _takeBack = false; _gave |= piece.Answer.Length > 0; return piece;
    }

    // ---- where the text belongs ----

    private void Read(bool all) { while (_at < _text.Length && _part switch { Part.Answer => ReadAnswer(all), Part.Reasoning => ReadReasoning(all), Part.Call => ReadCall(), _ => ReadHead() }) ; }

    private bool ReadAnswer(bool all)
    {
        var (place, mark) = First(_marks, _at);
        if (mark == null) { int end = all ? _text.Length : _text.Length - Begun(_marks); string text = _text[_at..end]; _at = end; Say(text); return false; }
        string before = _text[_at..place];
        if (!all && mark.Text == "<|channel>" && "<|channel>thought".AsSpan().StartsWith(_text.AsSpan(place))) { _at = place; Say(before); return false; }           // the longer mark may follow
        _at = place + mark.Text.Length; if (mark.What == What.End && !_messages) { Say(before + mark.Text); return true; }                                         // in another model's reply these are only words
        switch (mark.What)
        {
            case What.ThinkEnd: if (_thought) Say(before); else Think(Unsaid() + before); _thought = _marked = true; return true;
            case What.Header or What.Message:
                // before the first message there is no answer yet: it is the head of it, whose first mark was in the prompt. Unless it is none: then somebody writes about these marks
                if (!_marked && (_answer.Length + (_held?.Length ?? 0) > LongestHead || !IsHead(_answer + _space + _held + before))) { Say(before + mark.Text); return true; }
                if (_marked) { Say(before); _head = ""; } else _head = Unsaid() + before; _marked = _messages = true; _part = Part.Head; if (mark.What == What.Header) _head += mark.Text; else _at = place; return true;
        }
        Say(before); _marked = true;
        if (mark.What == What.Think) { _part = Part.Reasoning; _close = mark.Close; if (_reasoning.Length > 0) _thinkSpace = "\n\n"; }
        else if (mark.What == What.Call) { _part = Part.Call; _call = mark; _close = mark.Close; if (mark.Form == Form.Function) _at = place; _seen = _at; }
        return true;
    }

    private bool ReadReasoning(bool all)
    {
        int place; Mark? mark = null; if (_close != null) place = _text.IndexOf(_close, _at, StringComparison.Ordinal); else (place, mark) = First(Ends, _at);
        if (place < 0) { int end = all ? _text.Length : _text.Length - (_close != null ? Begun(_close) : Begun(Ends)); Think(_text[_at..end]); _at = end; return false; }
        Think(_text[_at..place]); _at = place + (_close?.Length ?? (mark!.What == What.End ? mark.Text.Length : 0)); _part = Part.Answer; _thought = true; return true;
    }

    private bool ReadCall()
    {
        int place, behind; string? next = _close ?? (_call!.Text.Length > 0 ? _call.Text : null);       // a call without an end of its own goes on to the next one
        if (next != null) { place = _text.IndexOf(next, _seen, StringComparison.Ordinal); behind = place + (_close?.Length ?? 0); } else { (place, _) = First(Ends, _seen); behind = place; }
        if (place < 0) { _seen = Math.Max(_seen, _text.Length - LongestMark); return false; }
        string text = _text[_at..(_call!.Form == Form.Function ? behind : place)]; _at = behind; _part = Part.Answer; EndCall(text, true); return true;
    }

    private bool ReadHead()
    {
        var (place, mark) = First(Heads, _at, _at + LongestHead + 1); string head = _head + _text[_at..(place < 0 ? Math.Min(_text.Length, _at + LongestHead + 1) : place)];
        if (!IsHead(head)) { Say(_head); _head = ""; _part = Part.Answer; _marked = _messages = _began; return true; }         // somebody writes about these marks
        if (place < 0) return false; _at = place + mark!.Text.Length; if (mark.What == What.Header) { _head = mark.Text; return true; }              // a head without a text
        _head = ""; Begin(head, mark.Text); return true;
    }
    private static bool IsHead(string text) => text.Length <= LongestHead && !text.Contains('\n') && text.Count(c => c == ' ') <= 4;

    // the text of a message begins: its head says for whom it is
    private void Begin(string head, string mark)
    {
        _began = true; _close = null; string? to = null; int at = head.IndexOf("to=", StringComparison.Ordinal); if (at >= 0) { int end = at += 3; while (end < head.Length && !char.IsWhiteSpace(head[end]) && head[end] != '<') end++; to = head[at..end]; }
        bool function = to?.StartsWith("functions.", StringComparison.Ordinal) == true, thinks = mark == "<|content_thinking|>" || to == "self" || !function && head.Contains("<|channel|>analysis", StringComparison.Ordinal);
        if (mark.StartsWith("<|content_invoke", StringComparison.Ordinal)) Call(head[(head.IndexOf("<|message_model|>", StringComparison.Ordinal) is >= 0 and int m ? m + "<|message_model|>".Length : 0)..].Trim(), mark == "<|content_invoke_tool_json|>" ? Form.Wrapped : Form.NamedText);
        else if (thinks) { _part = Part.Reasoning; if (_reasoning.Length > 0) _thinkSpace = "\n\n"; }
        else if (to is { Length: > 0 } and not ("user" or "commentary" or "final" or "all" or "assistant")) Call(function ? to["functions.".Length..] : to, Form.Named);
        else { _part = Part.Answer; if (_answer.Length > 0) _space = "\n\n"; }
        void Call(string name, Form form) { _name = name; _part = Part.Call; _call = new Mark("", What.Call, null, form); _seen = _at; }
    }

    // the first of the marks that begins before "to"
    private (int, Mark?) First(Mark[] marks, int from, int to = int.MaxValue)
    {
        to = Math.Min(to, _text.Length);
        for (int i = from; i < to; i++)
        {
            int step = _text.AsSpan(i, to - i).IndexOfAny('<', '['); if (step < 0) break; i += step;
            foreach (var m in marks) if (_text[i] == m.Text[0] && string.CompareOrdinal(_text, i, m.Text, 0, m.Text.Length) == 0) return (i, m);
        }
        return (-1, null);
    }

    // how much of the end of the text may be the beginning of a mark
    private int Begun(string mark) { for (int n = Math.Min(mark.Length - 1, _text.Length - _at); n > 0; n--) if (string.CompareOrdinal(_text, _text.Length - n, mark, 0, n) == 0) return n; return 0; }
    private int Begun(Mark[] marks) { int most = 0; if (_text.AsSpan(Math.Max(_at, _text.Length - LongestMark)).IndexOfAny('<', '[') >= 0) foreach (var m in marks) most = Math.Max(most, Begun(m.Text)); return most; }

    // ---- reasoning and answer ----

    private static int WithoutSpace(string text) { int end = text.Length; while (end > 0 && char.IsWhiteSpace(text[end - 1])) end--; return end; }

    private void Think(string text)
    {
        int end = WithoutSpace(text); if (end == 0) { if (_reasoning.Length > 0) _thinkSpace += text; return; }
        string more = _reasoning.Length > 0 ? _thinkSpace + text[..end] : text[..end].TrimStart(); _reasoning.Append(more); _newReasoning.Append(more); _thinkSpace = text[end..];
    }

    private void Say(string text)
    {
        if (text.Length == 0) return; if (_held != null) { _held.Append(text); if (_calls.Count == 0 && MayBeCall()) return; text = _held.ToString(); _held = null; }
        int end = WithoutSpace(text); if (end == 0) { _space += text; return; }
        string more = _space + text[..end]; if (_answer.Length == 0 && _marked) more = more.TrimStart(); _answer.Append(more); _newAnswer.Append(more); _space = text[end..];
    }

    private void Release() { if (_held is { Length: > 0 } held) { _held = null; Say(held.ToString()); } }

    // what was taken for the answer is something else
    private string Unsaid()
    {
        string all = _answer + _space + _held; _takeBack |= _gave; _gave = false; _answer.Clear(); _newAnswer.Clear(); _space = ""; _held = _bare ? new() : null; _begun = false; return all;
    }

    // ---- calls ----

    private void Unread(string text) { text = text.Trim(); if (text.Length > 0) _unread.Append(_unread.Length > 0 ? "\n" : "").Append(text); }

    private void EndCall(string text, bool closed)
    {
        Release(); string rest = Calls(text, closed, _calls); if (rest.Trim().Length > 0) Unread(_call!.Form == Form.Function ? rest : _call.Text + rest + (closed ? _close : ""));
    }

    // reads the calls of one block; what it returns could not be read
    private string Calls(string text, bool closed, List<ChatTemplates.ParsedToolCall> found)
    {
        string t = text.Trim(); bool json = t.StartsWith('{') || t.StartsWith('[') && t[1..].TrimStart() is var inside && (inside.StartsWith('{') || inside.StartsWith(']'));
        switch (_call!.Form)
        {
            case Form.Tags: return t.StartsWith("<function=", StringComparison.Ordinal) ? Functions(t, found) : json || t.Length == 0 ? Json(t, closed, found) : t.StartsWith("call:", StringComparison.Ordinal) ? Gemma(t, closed, found) : Keys(t, "", closed, found);
            case Form.Keys: return Keys(t, "ifm|", closed, found);
            case Form.Function: return Functions(t, found);
            case Form.Gemma: return Gemma(t, closed, found);
            case Form.Python or Form.Llama: return json ? Json(t, closed, found) : ChatTemplates.TryParsePythonicCalls(t, found) ? "" : text;
            case Form.Mistral: return json ? Json(t, closed, found) : Mistral(t, found);
            case Form.Invokes: return Invokes(t, found);
            case Form.DeepSeek: return DeepSeek(t, closed, found);
            case Form.Json: return Json(t, closed, found);
            case Form.NamedText: return _name + text;
        }
        // the head of the message had the name
        if (_call.Form == Form.Wrapped && t.Length > 0) { int before = found.Count; string left = Json(t, closed, found); if (left.Length == 0 || found.Count > before) return left; }
        if (t.Contains("invoke name=\"", StringComparison.Ordinal)) return Invokes(Between(t, "<atem:function_calls>", "</atem:function_calls>"), found);
        if (_name.Length == 0 || ChatTemplates.ObjectOf(t.Length == 0 ? "{}" : t) is not { } args) return _name + text; found.Add(Typed(_name, args)); return "";
    }

    private static string Between(string text, string open, string close) { int a = text.IndexOf(open, StringComparison.Ordinal), b = a < 0 ? -1 : text.IndexOf(close, a, StringComparison.Ordinal); return a < 0 ? text : b < 0 ? text[(a + open.Length)..] : text[(a + open.Length)..b]; }
    // a call that came as JSON; the forms that write a value as plain text say themselves whether it is one (ValueOf)
    private ChatTemplates.ParsedToolCall Typed(string name, string json) => ChatTemplates.WithDeclaredTypes(_tools, new(name, json));

    // the object that begins there, and how long it is in the text
    private static (string Json, int Length)? FirstObject(string text, int from) { text = text[from..]; foreach (var (at, length) in ChatTemplates.JsonObjects(text)) return at == 0 && ChatTemplates.ObjectOf(text[..length]) is { } json ? (json, length) : null; return null; }

    // one object, a list of them, or several one after the other. In a block that has its end a brace the model forgot is closed; without it only what is whole counts, or lacks nothing but its last braces
    private string Json(string text, bool closed, List<ChatTemplates.ParsedToolCall> found)
    {
        int first = found.Count; string left = JsonAsWritten(text, closed, found);
        // brackets in the wrong order: taken when the model had ended the call and what comes out calls a tool that was offered
        if (left.Length > 0 && closed && found.Count == first && text.TrimStart().StartsWith('{') && ChatTemplates.MendBrackets(text) is { } mended && ChatTemplates.TryAddToolCall(mended, found))
            if (_names?.Contains(found[first].Name) == true) left = ""; else found.RemoveRange(first, found.Count - first);
        for (int i = first; i < found.Count; i++) found[i] = Typed(found[i].Name, found[i].ArgumentsJson); return left;
    }
    private static string JsonAsWritten(string text, bool closed, List<ChatTemplates.ParsedToolCall> found)
    {
        text = ChatTemplates.SingleBraces(text); if (closed && text.StartsWith('{') && ChatTemplates.TryAddToolCall(text, found)) return ""; var rest = new StringBuilder(); int at = 0, before = found.Count;
        foreach (var (start, length) in ChatTemplates.JsonObjects(text)) { rest.Append(text, at, start - at); at = start + length; string one = text.Substring(start, length); if (!ChatTemplates.TryAddToolCall(one, found)) rest.Append(one); }
        if (ChatTemplates.TryAddOpenCall(text[at..], found) is { At: >= 0 } open) { rest.Append(text, at, open.At); at += open.At + open.Length; }
        string left = rest.Append(text, at, text.Length - at).ToString(); return left.All(c => char.IsWhiteSpace(c) || c is '[' or ']' or ',' or ';') ? "" : left;
    }

    private string Functions(string text, List<ChatTemplates.ParsedToolCall> found)
    {
        const string open = "<function=", close = "</function>"; var rest = new StringBuilder(); int at = 0;
        while (text.IndexOf(open, at, StringComparison.Ordinal) is >= 0 and int start)
        {
            rest.Append(text[at..start].Trim()); int next = text.IndexOf(open, start + open.Length, StringComparison.Ordinal); if (next < 0) next = text.Length;
            int end = text.IndexOf(close, start, next - start, StringComparison.Ordinal); at = end < 0 ? next : end + close.Length; string one = text[start..(end < 0 ? next : end)]; int name = one.IndexOf('>'); string inside = name < 0 ? "" : one[(name + 1)..].Trim(), called = name < 0 ? "" : one[open.Length..name].Trim();
            if (end >= 0 && called.Length > 0 && inside.StartsWith('{') && ChatTemplates.ObjectOf(inside) is { } args) found.Add(Typed(called, args)); else if (end < 0 || !ChatTemplates.TryAddXmlToolCall(one, _tools, found)) rest.Append(text, start, at - start);
        }
        return rest.Append(text[at..].Trim()).ToString();
    }

    // name <arg_key>key</arg_key> [<arg_type>type</arg_type>] <arg_value>value</arg_value> ...
    private string Keys(string text, string prefix, bool closed, List<ChatTemplates.ParsedToolCall> found)
    {
        if (!closed) return text; string key = $"<{prefix}arg_key>", keyEnd = $"</{prefix}arg_key>", value = $"<{prefix}arg_value>", valueEnd = $"</{prefix}arg_value>", isText = $"<{prefix}arg_type>string<"; int at = text.IndexOf(key, StringComparison.Ordinal);
        string name = (at < 0 ? text : text[..at]).Trim(); if (name.Length == 0 || name.Any(c => !(char.IsLetterOrDigit(c) || c is '_' or '-' or '.' or ':' or '/'))) return text; var args = new StringBuilder("{");
        while (at >= 0)
        {
            int k = text.IndexOf(keyEnd, at, StringComparison.Ordinal), v = k < 0 ? -1 : text.IndexOf(value, k, StringComparison.Ordinal), e = v < 0 ? -1 : text.IndexOf(valueEnd, v, StringComparison.Ordinal); if (e < 0) return text;
            string of = text[(at + key.Length)..k].Trim(), between = text[(k + keyEnd.Length)..v]; if (between.Contains(key, StringComparison.Ordinal)) return text; if (args.Length > 1) args.Append(", ");
            ChatTemplates.AppendPythonString(args, of); args.Append(": ").Append(ChatTemplates.ValueOf(_tools, name, of, text[(v + value.Length)..e], between.Contains(isText, StringComparison.Ordinal))); at = text.IndexOf(key, e, StringComparison.Ordinal);
        }
        found.Add(new(name, args.Append('}').ToString())); return "";
    }

    private static string Gemma(string text, bool closed, List<ChatTemplates.ParsedToolCall> found) { int before = found.Count; ChatTemplates.ParseGemma4ToolCalls("<|tool_call>" + text, found, wholeOnly: !closed); return found.Count > before ? "" : text; }

    // name[CALL_ID]id[ARGS]{...}; the list of objects of earlier models is read as JSON
    private string Mistral(string text, List<ChatTemplates.ParsedToolCall> found)
    {
        int brace = text.IndexOf('{'); if (brace < 0) return text; string name = text[..brace]; foreach (var mark in new[] { "[CALL_ID]", "[ARGS]" }) if (name.IndexOf(mark, StringComparison.Ordinal) is >= 0 and int at) name = name[..at];
        if (name.Trim().Length == 0 || FirstObject(text, brace) is not { } json) return text; found.Add(Typed(name.Trim(), json.Json)); return text[(brace + json.Length)..];
    }

    // <invoke name="..."><parameter name="..." string="true">value</parameter></invoke>, the tags with a prefix
    private string Invokes(string text, List<ChatTemplates.ParsedToolCall> found)
    {
        const string begin = "invoke name=\""; var rest = new StringBuilder(); int at = 0;
        while (text.IndexOf(begin, at, StringComparison.Ordinal) is >= 0 and int word)
        {
            int open = word - 1; while (open >= at && text[open] != '<' && word - open < LongestMark) open--; if (open < at || text[open] != '<') break; string prefix = text[(open + 1)..word], close = $"</{prefix}invoke>"; int end = text.IndexOf(close, word, StringComparison.Ordinal); if (end < 0) break;
            rest.Append(text[at..open].Trim()); at = end + close.Length; if (Invoke(text[(word + begin.Length)..end], prefix) is { } call) found.Add(call); else rest.Append(text, open, at - open);
        }
        return rest.Append(text[at..].Trim()).ToString();
    }

    private ChatTemplates.ParsedToolCall? Invoke(string text, string prefix)
    {
        int at = text.IndexOf('"'); if (at <= 0) return null; string name = text[..at], open = $"<{prefix}parameter name=\"", close = $"</{prefix}parameter>"; var args = new StringBuilder("{");
        while (text.IndexOf(open, at, StringComparison.Ordinal) is >= 0 and int p)
        {
            int k = text.IndexOf('"', p + open.Length), v = k < 0 ? -1 : text.IndexOf('>', k), e = v < 0 ? -1 : text.IndexOf(close, v, StringComparison.Ordinal); if (e < 0) return null; string key = text[(p + open.Length)..k]; if (args.Length > 1) args.Append(", ");
            ChatTemplates.AppendPythonString(args, key); args.Append(": ").Append(ChatTemplates.ValueOf(_tools, name, key, text[(v + 1)..e], text[(k + 1)..v].Contains("string=\"true\"", StringComparison.Ordinal))); at = e + close.Length;
        }
        return new(name, args.Append('}').ToString());
    }

    // function<sep>name ```json {...} ``` (DeepSeek V3), name<sep>{...} (V3.1)
    private string DeepSeek(string text, bool closed, List<ChatTemplates.ParsedToolCall> found)
    {
        const string sep = "<｜tool▁sep｜>"; int at = text.IndexOf(sep, StringComparison.Ordinal), brace = at < 0 ? -1 : text.IndexOf('{', at); if (brace < 0 || !closed) return text; string name = text[..at].Trim(), between = text[(at + sep.Length)..brace];
        if (name == "function") name = between.Replace("```json", "").Replace("```", "").Trim(); if (name.Length == 0 || FirstObject(text, brace) is not { } json) return text; found.Add(Typed(name, json.Json)); return "";
    }

    // ---- calls without any mark ----

    // whether what the answer begins with can still become a call and nothing else
    private bool MayBeCall()
    {
        if (_begun) return true; string t = _held!.ToString().TrimStart(); if (t.Length < 7 && "```json".StartsWith(t, StringComparison.Ordinal)) return true; if (t.StartsWith("```json", StringComparison.Ordinal)) t = t[7..].TrimStart(); else if (t.StartsWith("```\n", StringComparison.Ordinal)) t = t[4..].TrimStart();
        if (t.StartsWith('[')) t = t[1..].TrimStart(); if (t.Length == 0) return true; if (t[0] == '{') return _begun = true;
        int n = 0; while (n < t.Length && (char.IsLetterOrDigit(t[n]) || t[n] is '_' or '.' or '-')) n++; if (n == 0 || n > 128 || n < t.Length && t[n] != '(') return false;
        string name = t[..n]; if (n < t.Length) return _begun = _names == null || _names.Contains(name); return _names == null ? char.IsLetter(t[0]) || t[0] == '_' : _names.Any(one => one.StartsWith(name, StringComparison.Ordinal));
    }

    // the calls of a text without marks go to _calls, with the fence around them; the rest comes back
    private string Bare(string said)
    {
        string text = ChatTemplates.SingleBraces(said); var rest = new StringBuilder(); int at = 0; var one = new List<ChatTemplates.ParsedToolCall>();
        foreach (var (start, length) in ChatTemplates.JsonObjects(text))
        {
            one.Clear(); if (ChatTemplates.TryAddToolCall(text.Substring(start, length), one)) Out(start, length);
        }
        one.Clear(); if (ChatTemplates.TryAddOpenCall(text[at..], one) is { At: >= 0 } open) Out(at + open.At, open.Length);
        void Out(int start, int length)
        {
            if (_names != null && !_names.Contains(one[0].Name)) return; _calls.AddRange(one.Select(c => Typed(c.Name, c.ArgumentsJson))); int from = start, to = start + length;
            int fence = from; while (fence > at && char.IsWhiteSpace(text[fence - 1])) fence--; while (fence > at && char.IsAsciiLetter(text[fence - 1])) fence--; int end = to; while (end < text.Length && char.IsWhiteSpace(text[end])) end++;
            if (fence - at >= 3 && string.CompareOrdinal(text, fence - 3, "```", 0, 3) == 0 && string.CompareOrdinal(text, end, "```", 0, 3) == 0) { from = fence - 3; to = end + 3; }
            rest.Append(text, at, from - at); at = to;
        }
        if (_calls.Count > 0) { string left = rest.Append(text, at, text.Length - at).ToString(); return left.All(c => char.IsWhiteSpace(c) || c is '[' or ']' or ',') ? "" : left; }
        one.Clear(); if (ChatTemplates.TryParsePythonicCalls(ChatTemplates.StripCodeFences(text), one) && (_names == null || one.All(c => _names.Contains(c.Name)))) { _calls.AddRange(one); return ""; } return said;
    }

    // the reply ended in the reasoning, right behind a call: the model forgot to close the reasoning
    private void CallsInReasoning()
    {
        string all = _reasoning.ToString(); int from = -1; ChatReply? reply = null; int least = all.Length; var opens = _marks.Where(m => m.What is What.Call or What.Nothing).ToArray();
        for (int tries = 0; tries < 16; tries++)
        {
            int place = least == 0 ? -1 : opens.Max(m => all.LastIndexOf(m.Text, least - 1, StringComparison.Ordinal)); if (place < 0) break; least = place;
            var inner = new ChatReplyReader(_tools, "", false, null); inner.Push(all[place..]); var found = inner.Finish().Reply; if (found.Answer.Length > 0 || found.UnreadCalls.Length > 0 || found.Reasoning.Length > 0) break; if (found.Calls.Count > 0) { reply = found; from = place; }
        }
        if (reply == null) return; _calls.AddRange(reply.Calls); _reasoning.Length = WithoutSpace(all[..from]);
    }
}
