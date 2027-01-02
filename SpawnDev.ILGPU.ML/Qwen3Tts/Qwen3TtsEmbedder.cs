using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;

namespace SpawnDev.ILGPU.ML.Qwen3Tts;

/// <summary>
/// The rows the Qwen3-TTS talker reads (its <c>inputs_embeds</c>), on the device: every row is a projected text embedding, a codec embedding, or
/// their sum. Text: <c>fc2(SiLU(fc1 · E_text[id] + b1)) + b2</c> (cstr: talker.token_embd_text, talker.text_proj.fc1 / fc2); codec: a row of the
/// talker's codec table (cstr: talker.token_embd, the CODEC embedding despite the name). The tables and the projection stay quantized on the
/// device (<see cref="FusedDequantGather"/>, <see cref="FusedDequantMatMul"/>); the text table alone is 151,936 x 2048.
/// <para>
/// The text rows are as wide as the text model (2048 in both sizes), not as the talker (1024 on the 0.6B): sizes come from the tensor shapes.
/// Scratch buffers grow and are kept, never freed while work may be queued (command-batched browser backends).
/// </para>
/// </summary>
public sealed class Qwen3TtsEmbedder : IDisposable
{
    readonly Accelerator _acc;
    readonly FusedDequantGather _gather;
    readonly FusedDequantMatMul _matmul;
    readonly ElementWiseKernels _ew;
    readonly ActivationKernels _act;
    readonly (MemoryBuffer1D<byte, Stride1D.Dense> Buf, GGMLType Type) _text, _fc1, _fc2, _codec;
    readonly MemoryBuffer1D<float, Stride1D.Dense> _b1, _b2;
    MemoryBuffer1D<float, Stride1D.Dense>? _rows, _mid;

    /// <summary>The talker's width: the rows this gives.</summary>
    public int Hidden { get; }
    /// <summary>The text embedding's width (the projection's input).</summary>
    public int TextHidden { get; }
    /// <summary>The projection's inner width.</summary>
    public int ProjectionWidth { get; }
    /// <summary>Rows of the text table.</summary>
    public int TextVocab { get; }
    /// <summary>Rows of the codec table.</summary>
    public int CodecVocab { get; }

    Qwen3TtsEmbedder(Accelerator acc, (MemoryBuffer1D<byte, Stride1D.Dense>, GGMLType) text, (MemoryBuffer1D<byte, Stride1D.Dense>, GGMLType) fc1,
        MemoryBuffer1D<float, Stride1D.Dense> b1, (MemoryBuffer1D<byte, Stride1D.Dense>, GGMLType) fc2, MemoryBuffer1D<float, Stride1D.Dense> b2,
        (MemoryBuffer1D<byte, Stride1D.Dense>, GGMLType) codec, int hidden, int textHidden, int mid, int textVocab, int codecVocab)
    {
        _acc = acc; _text = text; _fc1 = fc1; _b1 = b1; _fc2 = fc2; _b2 = b2; _codec = codec;
        Hidden = hidden; TextHidden = textHidden; ProjectionWidth = mid; TextVocab = textVocab; CodecVocab = codecVocab;
        _gather = new FusedDequantGather(acc); _matmul = new FusedDequantMatMul(acc); _ew = new ElementWiseKernels(acc); _act = new ActivationKernels(acc);
    }

    /// <summary>Load the tables and the text projection from a Qwen3-TTS GGUF (cstr's layout), reading only those tensors from the seekable stream.</summary>
    public static async Task<Qwen3TtsEmbedder> LoadAsync(Accelerator acc, Stream gguf, GGUFModel? header = null, CancellationToken ct = default)
    {
        if (!gguf.CanSeek) throw new ArgumentException("the GGUF stream must be seekable: each tensor is read at its offset", nameof(gguf));
        header ??= await GGUFParser.ParseHeaderAsync(gguf, ct).ConfigureAwait(false);
        var owned = new List<IDisposable>();
        GGUFTensorInfo Find(string name) => header.FindTensor(name)
            ?? throw new NotSupportedException($"{header.Name}: no {name}; only cstr's Qwen3-TTS layout (general.architecture = \"qwen3tts\") is read so far");
        async Task<(MemoryBuffer1D<byte, Stride1D.Dense>, GGMLType)> Raw(string name, bool matmul)
        {
            var t = Find(name);
            if (matmul ? !FusedDequantMatMul.Accepts(t.Type) : !FusedDequantGather.Accepts(t.Type))
                throw new NotSupportedException($"{name} is {t.Type}, which the {(matmul ? "quantized matmul" : "quantized gather")} does not read");
            long n = GGMLTypes.TypeSize(t.Type, t.Dimensions.Aggregate(1L, (a, b) => a * b));
            var buf = acc.Allocate1D<byte>((n + 3) / 4 * 4);     // padded: the kernels read the blocks as int words
            owned.Add(buf);
            gguf.Seek(header.GetTensorDataOffset(t), SeekOrigin.Begin);
            await buf.View.SubView(0, n).CopyFromStreamAsync(gguf, 16 << 20, ct).ConfigureAwait(false);
            return (buf, t.Type);
        }
        async Task<MemoryBuffer1D<float, Stride1D.Dense>> F32(string name)
        {
            var t = Find(name);
            if (t.Type != GGMLType.F32) throw new NotSupportedException($"{name} is {t.Type}; a bias is read as F32");
            var buf = acc.Allocate1D<float>(t.Dimensions[0]);
            owned.Add(buf);
            gguf.Seek(header.GetTensorDataOffset(t), SeekOrigin.Begin);
            await buf.View.CopyFromStreamAsync(gguf, 16 << 20, ct).ConfigureAwait(false);
            return buf;
        }
        try
        {
            var textT = Find("talker.token_embd_text.weight"); var fc1T = Find("talker.text_proj.fc1.weight");
            var fc2T = Find("talker.text_proj.fc2.weight"); var codecT = Find("talker.token_embd.weight");
            int textHidden = (int)textT.Dimensions[0], textVocab = (int)textT.Dimensions[1], mid = (int)fc1T.Dimensions[1];
            int hidden = (int)fc2T.Dimensions[1], codecVocab = (int)codecT.Dimensions[1];
            if (fc1T.Dimensions[0] != textHidden || fc2T.Dimensions[0] != mid || codecT.Dimensions[0] != hidden)
                throw new InvalidDataException($"{header.Name}: text projection {textHidden} -> {fc1T.Dimensions[0]}:{mid} -> {fc2T.Dimensions[0]}:{hidden} and codec rows of {codecT.Dimensions[0]} do not chain");
            var text = await Raw("talker.token_embd_text.weight", matmul: false);
            var fc1 = await Raw("talker.text_proj.fc1.weight", matmul: true);
            var b1 = await F32("talker.text_proj.fc1.bias");
            var fc2 = await Raw("talker.text_proj.fc2.weight", matmul: true);
            var b2 = await F32("talker.text_proj.fc2.bias");
            var codec = await Raw("talker.token_embd.weight", matmul: false);
            return new Qwen3TtsEmbedder(acc, text, fc1, b1, fc2, b2, codec, hidden, textHidden, mid, textVocab, codecVocab);
        }
        catch
        {
            foreach (var b in owned) b.Dispose();
            throw;
        }
    }

    MemoryBuffer1D<float, Stride1D.Dense> Scratch(ref MemoryBuffer1D<float, Stride1D.Dense>? buf, long length)
    {
        if (buf == null || buf.Length < length) { buf?.Dispose(); buf = _acc.Allocate1D<float>(length); }
        return buf;
    }

    /// <summary>
    /// <paramref name="count"/> projected text rows [count, <see cref="Hidden"/>] into <paramref name="output"/>, for the token ids in
    /// <paramref name="ids"/> (as floats, like every id the kernels read). Queued; nothing is read back.
    /// </summary>
    public void TextRows(ArrayView1D<float, Stride1D.Dense> ids, int count, ArrayView1D<float, Stride1D.Dense> output)
    {
        var rows = Scratch(ref _rows, (long)count * TextHidden).View;
        var mid = Scratch(ref _mid, (long)count * ProjectionWidth).View;
        _gather.GatherAxis0(_text.Buf.View, ids, rows, count, TextHidden, TextVocab, _text.Type);
        _matmul.Forward(rows, _fc1.Buf.View, mid, count, TextHidden, ProjectionWidth, _fc1.Type);
        _ew.AddBias(mid, _b1.View, count * ProjectionWidth, ProjectionWidth);
        _act.SiLUInPlace(mid, count * ProjectionWidth);
        _matmul.Forward(mid, _fc2.Buf.View, output, count, ProjectionWidth, Hidden, _fc2.Type);
        _ew.AddBias(output, _b2.View, count * Hidden, Hidden);
    }

    /// <summary><paramref name="count"/> codec rows [count, <see cref="Hidden"/>] into <paramref name="output"/> for the codec ids in <paramref name="ids"/>. Queued.</summary>
    public void CodecRows(ArrayView1D<float, Stride1D.Dense> ids, int count, ArrayView1D<float, Stride1D.Dense> output)
        => _gather.GatherAxis0(_codec.Buf.View, ids, output, count, Hidden, CodecVocab, _codec.Type);

    public void Dispose()
    {
        _gather.Dispose(); _matmul.Dispose(); _ew.Dispose();
        _text.Buf.Dispose(); _fc1.Buf.Dispose(); _fc2.Buf.Dispose(); _codec.Buf.Dispose(); _b1.Dispose(); _b2.Dispose();
        _rows?.Dispose(); _mid?.Dispose();
    }
}
