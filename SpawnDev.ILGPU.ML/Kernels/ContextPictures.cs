using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// The pictures in a context: what stands in the place of their tokens, and which rotary position each token then has (Qwen's interleaved M-RoPE; transformers modeling_qwen4_moe.py get_rope_index, llama.cpp LLAMA_ROPE_TYPE_IMROPE). A token has three
/// positions: time, row, column. In text all three are one running number. The tokens of a picture that begins at position p have time p, row p + y, column p + x, and the text behind it goes on at
/// p + max(rows, columns), so from there on a token's position is its index minus a constant. The K/V store and the recurrent state go by the index as before.
/// <para>The operators that rotate ask <see cref="Shift"/> first: a run of text needs its running number moved and nothing else, which without pictures is the rope as it was, bit for bit. Only a run that touches a
/// picture takes a <see cref="Table"/>.</para>
/// </summary>
public sealed class ContextPictures(Accelerator accelerator) : IDisposable
{
    /// <summary>A picture in the context: the index of its first token, its rows and columns of tokens, and what stands in their place, [Rows * Columns, the model's width] (<see cref="Pipelines.GgufVisionEncoder"/>;
    /// the caller's buffer, alive while the picture is set). Behind them as many again for each block of the model that gets rows of its own (<see cref="GGUF.GGUFGraphBuilder.InnerPictureLevels"/>).</summary>
    public sealed record Picture(int Start, int Rows, int Columns, ArrayView1D<float, Stride1D.Dense> Values) { public int End => Start + Rows * Columns; }

    private Picture[] _pictures = Array.Empty<Picture>();
    private readonly Dictionary<(int First, int Count, int Rotary, float Base), MemoryBuffer1D<float, Stride1D.Dense>> _tables = new();
    private readonly Dictionary<(int Ratio, int Rotary, float Base), (MemoryBuffer1D<float, Stride1D.Dense> Angles, int Blocks)> _blocks = new();
    // Buffers no table uses any more. They are filled again for the next context and never disposed before the session is: work of a cancelled answer may still be queued on them, and a launch with a disposed buffer
    // fails on WebGPU and Wasm. (A queued launch that reads the next context's angles belongs to an answer nobody waits for.)
    // _outgrown: tables of THIS context that a larger one has replaced; its runs may still read them, so they are free with the next context only.
    private readonly List<MemoryBuffer1D<float, Stride1D.Dense>> _free = new(), _outgrown = new();
    private MemoryBuffer1D<float, Stride1D.Dense> Fill(float[] angles)
    {
        int best = -1;
        for (int i = 0; i < _free.Count; i++) if (_free[i].Length >= angles.Length && (best < 0 || _free[i].Length < _free[best].Length)) best = i;
        MemoryBuffer1D<float, Stride1D.Dense> b;
        if (best >= 0) { b = _free[best]; _free.RemoveAt(best); } else b = accelerator.Allocate1D<float>(angles.Length);
        b.View.SubView(0, angles.Length).CopyFromCPU(angles);
        return b;
    }
    /// <summary>The device buffers this holds, used and free (tests).</summary>
    internal int Buffers => _tables.Count + _blocks.Count + _free.Count + _outgrown.Count;

    /// <summary>How many of the rotated pairs turn by the row and by the column (the file's rope.dimension_sections, its second and third number); the rest turns by the time.</summary>
    public (int Rows, int Columns) Sections { get; init; } = (11, 10);
    /// <summary>The pairs that turn by time, row and column take turns (Qwen3 and later), else they lie behind each other: first the time's, then the row's, then the column's (Qwen2.5-VL).</summary>
    public bool Interleaved { get; init; } = true;
    /// <summary>The tokens of a picture are counted like words (Gemma): every position is the token's index, and nothing behind a picture is moved.</summary>
    public bool CountedAsText { get; init; }
    /// <summary>In blocks with a window the tokens of a picture see all of it (<see cref="GGUF.GGUFGraphBuilder.PicturesSeeThemselves"/>): no part of a prompt may end inside one.</summary>
    public bool SeeThemselves { get; init; }
    /// <summary>Where a part of a prompt ends that begins with token <paramref name="first"/> of the context and would end before token <paramref name="end"/>: with <see cref="SeeThemselves"/> not inside a picture, but before it, or behind it when the part
    /// begins with it.</summary>
    internal int PartEnd(int first, int end)
    {
        if (SeeThemselves) foreach (var p in _pictures) if (p.Start < end && end < p.End) return p.Start > first ? p.Start : p.End;
        return end;
    }
    /// <summary>The context's pictures, in order.</summary>
    public IReadOnlyList<Picture> Pictures => _pictures;

    /// <summary>The pictures of the context from now on, for the runs that follow.</summary>
    public void Set(IReadOnlyList<Picture> pictures)
    {
        int end = 0;
        foreach (var p in pictures)
        {
            if (p.Rows < 1 || p.Columns < 1 || p.Start < end) throw new ArgumentException($"pictures lie one behind the other in the context: {string.Join(", ", pictures)}", nameof(pictures));
            end = p.End;
        }
        bool same = pictures.Count == _pictures.Length && pictures.Zip(_pictures).All(p => (p.First.Start, p.First.Rows, p.First.Columns) == (p.Second.Start, p.Second.Rows, p.Second.Columns));
        _pictures = pictures.ToArray();
        if (!same) Drop();
    }

    /// <summary>The time, row and column of the token at an index.</summary>
    public (int Time, int Row, int Column) At(int index)
    {
        int moved = 0;
        if (!CountedAsText) foreach (var p in _pictures)
        {
            if (index < p.Start) break;
            if (index < p.End) { int at = p.Start + moved, i = index - p.Start; return (at, at + i / p.Columns, at + i % p.Columns); }
            moved += Math.Max(p.Rows, p.Columns) - p.Rows * p.Columns;
        }
        return (index + moved, index + moved, index + moved);
    }

    /// <summary>What to add to the index of every token of [first, first + count) to get its position, or null when a picture's tokens are among them or text from both sides of one.</summary>
    public int? Shift(int first, int count)
    {
        int moved = 0;
        if (!CountedAsText) foreach (var p in _pictures)
        {
            if (first + count <= p.Start) break;
            if (first < p.End) return null;
            moved += Math.Max(p.Rows, p.Columns) - p.Rows * p.Columns;
        }
        return moved;
    }

    /// <summary>What to add to the index of a block's first token to get its position, for the block of <paramref name="ratio"/> tokens that <paramref name="at"/> is in; null when a picture's tokens are in it up to there.</summary>
    internal int? BlockShift(int at, int ratio) => Shift(at / ratio * ratio, at % ratio + 1);

    /// <summary>
    /// The angles of the tokens [first, first + count) for <see cref="RoPEKernel.ApplyTable"/>: [count, rotaryDim], cosines and then sines. Pair i turns by the row where i % 3 is 1 (the first
    /// <see cref="Sections"/>.Rows of them), by the column where it is 2, else by the time. Kept until the pictures change: the layers of a run ask for the same ones, and only runs with picture tokens ask.
    /// </summary>
    internal ArrayView1D<float, Stride1D.Dense> Table(int first, int count, int rotaryDim, float ropeBase)
    {
        if (_tables.TryGetValue((first, count, rotaryDim, ropeBase), out var known)) return known.View;
        return (_tables[(first, count, rotaryDim, ropeBase)] = Fill(Angles(first, count, 1, rotaryDim, ropeBase))).View;
    }

    /// <summary>The same for the first tokens of the blocks [first, first + count) of <paramref name="ratio"/> tokens. A chat asks for one block every few tokens, so they are made ahead, twice as many each time.</summary>
    internal ArrayView1D<float, Stride1D.Dense> BlockTable(int first, int count, int ratio, int rotaryDim, float ropeBase)
    {
        var key = (ratio, rotaryDim, ropeBase);
        if (!_blocks.TryGetValue(key, out var t) || t.Blocks < first + count)
        {
            if (t.Angles != null) _outgrown.Add(t.Angles);
            int blocks = Math.Max(first + count, Math.Max(512, 2 * t.Blocks));
            _blocks[key] = t = (Fill(Angles(0, blocks, ratio, rotaryDim, ropeBase)), blocks);
        }
        return t.Angles.View.SubView((long)first * rotaryDim, (long)count * rotaryDim);
    }

    internal float[] Angles(int first, int count, int stride, int rotaryDim, float ropeBase)
    {
        int half = rotaryDim / 2; var angles = new float[(long)count * rotaryDim]; var inverse = new double[half];
        for (int i = 0; i < half; i++) inverse[i] = Math.Pow(ropeBase, -2.0 * i / rotaryDim);
        for (int k = 0; k < count; k++)
        {
            var (time, row, column) = At(first + k * stride);
            for (int i = 0; i < half; i++)
            {
                int position = !Interleaved ? i < half - Sections.Rows - Sections.Columns ? time : i < half - Sections.Columns ? row : column : i % 3 == 1 && i < 3 * Sections.Rows ? row : i % 3 == 2 && i < 3 * Sections.Columns ? column : time;
                double a = position * inverse[i]; angles[k * rotaryDim + i] = (float)Math.Cos(a); angles[k * rotaryDim + half + i] = (float)Math.Sin(a);
            }
        }
        return angles;
    }

    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>? _copy;
    private static void CopyImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> from, ArrayView1D<float, Stride1D.Dense> to, int fromAt, int toAt) => to[toAt + i] = from[fromAt + i];

    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>? _add;
    private static void AddImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> from, ArrayView1D<float, Stride1D.Dense> to, int fromAt, int toAt) => to[toAt + i] += from[fromAt + i];

    /// <summary>The rows of the tokens [first, first + count), <paramref name="width"/> values each, with those of pictures in their places; <paramref name="level"/> n > 0: with the n-th inner rows of the pictures added.</summary>
    internal void Place(ArrayView1D<float, Stride1D.Dense> rows, ArrayView1D<float, Stride1D.Dense> to, int first, int count, int width, int level = 0)
    {
        _copy ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>(CopyImpl);
        _copy(count * width, rows, to, 0, 0);
        foreach (var p in _pictures)
        {
            int from = Math.Max(first, p.Start), end = Math.Min(first + count, p.End);
            if (from >= end) continue;
            long tokens = p.End - p.Start; if (p.Values.Length < (level + 1) * tokens * width) throw new InvalidOperationException($"the picture at token {p.Start} has {p.Values.Length} values, {p.Rows} x {p.Columns} tokens of {width} need {(level + 1) * tokens * width}");
            var put = level == 0 ? _copy : _add ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>(AddImpl);
            put((end - from) * width, p.Values, to, checked((int)((level * tokens + from - p.Start) * width)), (from - first) * width);
        }
    }

    private void Drop()
    {
        _free.AddRange(_tables.Values); _free.AddRange(_blocks.Values.Select(b => b.Angles)); _free.AddRange(_outgrown); _tables.Clear(); _blocks.Clear(); _outgrown.Clear();
    }
    public void Dispose() { Drop(); foreach (var b in _free) b.Dispose(); _free.Clear(); }
}
