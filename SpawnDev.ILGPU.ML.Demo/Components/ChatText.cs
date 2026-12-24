using System.Text;
using Microsoft.AspNetCore.Components;
using Microsoft.AspNetCore.Components.Rendering;

namespace SpawnDev.ILGPU.ML.Demo.Components;

/// <summary>
/// A model's answer with the few marks models write: **bold**, `code`, code blocks, lists and headings. Everything else stays as it was written, line by line (the element around it keeps white space).
/// Every piece goes in as text, so nothing in an answer can become HTML. Works on an answer that is still being written: what is not closed yet is shown as it is, an open code block as code.
/// </summary>
public sealed class ChatText : ComponentBase
{
    /// <summary>The answer as the model wrote it.</summary>
    [Parameter, EditorRequired] public string Text { get; set; } = "";

    /// <inheritdoc/>
    protected override void BuildRenderTree(RenderTreeBuilder b)
    {
        var lines = (Text ?? "").Split('\n'); StringBuilder? code = null;
        for (int i = 0; i < lines.Length; i++)
        {
            string line = lines[i], start = line.TrimStart(), end = i < lines.Length - 1 ? "\n" : "";
            b.OpenRegion(0);
            if (start.StartsWith("```", StringComparison.Ordinal)) { if (code == null) code = new(); else { Block(b, code); code = null; } }
            else if (code != null) code.Append(line).Append('\n');
            else if (Heading(start) is { } title) { b.OpenElement(0, "strong"); Inline(b, title); b.CloseElement(); b.AddContent(1, end); }
            else if (start.Length > 1 && start[0] is '*' or '-' or '+' && start[1] is ' ' or '\t') { b.AddContent(2, line[..^start.Length] + "• "); Inline(b, start[1..].TrimStart()); b.AddContent(3, end); }
            else { Inline(b, line); b.AddContent(4, end); }
            b.CloseRegion();
        }
        if (code != null) { b.OpenRegion(1); Block(b, code); b.CloseRegion(); }
    }

    private static void Block(RenderTreeBuilder b, StringBuilder code) { b.OpenElement(5, "pre"); b.AddContent(6, code.ToString().TrimEnd('\n')); b.CloseElement(); }

    private static string? Heading(string line)
    {
        int n = 0; while (n < line.Length && line[n] == '#') n++;
        return n is > 0 and < 7 && n < line.Length && line[n] == ' ' ? line[n..].Trim().TrimEnd('#').TrimEnd().Replace("**", "") : null;
    }

    private static void Inline(RenderTreeBuilder b, string s)
    {
        int from = 0;
        for (int i = 0; i < s.Length; i++)
        {
            string? mark = s[i] == '`' ? "`" : s[i] == '*' && i + 1 < s.Length && s[i + 1] == '*' ? "**" : null; if (mark == null) continue;
            int inside = i + mark.Length, close = s.IndexOf(mark, inside, StringComparison.Ordinal);
            if (close <= inside || mark == "**" && (s[inside] == ' ' || s[close - 1] == ' ')) { i = inside - 1; continue; }      // not a pair: 2 ** 3, or not closed yet
            if (i > from) b.AddContent(7, s[from..i]);
            b.OpenElement(8, mark == "`" ? "code" : "strong"); b.AddContent(9, s[inside..close]); b.CloseElement();
            from = close + mark.Length; i = from - 1;
        }
        if (from < s.Length) b.AddContent(10, s[from..]);
    }
}
