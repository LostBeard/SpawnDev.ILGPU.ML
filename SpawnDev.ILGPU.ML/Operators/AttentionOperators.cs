using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML.Operators;

// gemma4 fused-attention operator layer (contract agreed with the graph wiring:
// seven-to-tuvok-CONTRACT-AGREED 2026-06-11). The GGUF graph emits per-layer nodes;
// every attribute (rope_base, window, n_kv_heads, ...) is selected per layer by the
// graph builder from GGUF metadata - these operators just honor the node.

/// <summary>
/// RoPE node - rotary position embedding via <see cref="Kernels.RoPEKernel"/>.
/// in: [x] (last dim = head_dim; rows = everything before it)
///     [freq_factors] OPTIONAL second input, [rotary_dim/2] floats (gemma4 global
///     layers pass rope_freqs.weight; absent = scalar-base behavior). ggml semantics:
///     the per-pair theta is DIVIDED by its factor.
/// attrs: rope_base:f (default 10000), rotary_dim:i (default = head_dim),
///        interleaved:i 0/1 (default 0 = NeoX split-half),
///        apart:i (with a table of angles: how far apart the two values of a pair are, in place of interleaved),
///        kv_offset:i (default 0; sequence position of row 0; with in[4], of the first row of THAT tensor [1, rows, ..], whose last rows these are: a block that runs for a prompt's last position only),
///        rows_per_position:i (default 1; pass heads for the pre-transpose
///        [seq, heads, head_dim] layout so all of a position's heads share its angle),
///        stretch:f, stretch_every:i (Mistral 3's queries: each row times 1 + stretch * ln(1 + position / stretch_every), in whole steps),
///        magnitude:f (a factor on the turned part of each row; where all of it turns, the builder gives the square to the scores instead), long_after:i (in[3] in place of in[1] for longer contexts)
/// out: [x_roped] (same shape)
/// </summary>
public class RoPEOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "RoPE";

    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
        => new[] { inputs[0] };

    public void Execute(OnnxOpContext ctx)
    {
        var x = ctx.Inputs[0];
        int headDim = x.Shape[^1];
        int rows = x.ElementCount / headDim;

        float ropeBase = ctx.GetFloat("rope_base", 10000f);
        int rotaryDim = ctx.GetInt("rotary_dim", 0);
        if (rotaryDim <= 0) rotaryDim = headDim;
        bool interleaved = ctx.GetInt("interleaved", 0) == 1;
        int kvOffset = ctx.GetInt("kv_offset", 0);
        int rowsPerPosition = ctx.GetInt("rows_per_position", 1);
        if (ctx.Inputs.Length > 4 && ctx.Inputs[4] is { } rowsOf) kvOffset += rowsOf.Shape[1] - rows / rowsPerPosition;

        var freqFactors = Factors(ctx, "RoPE", rotaryDim, rows / rowsPerPosition);

        // in[2]: the angles as a table [positions, rotary_dim] (RoPEKernel.ApplyTable) in place of the running number kv_offset + row
        if (ctx.Inputs.Length > 2 && ctx.Inputs[2] != null && ctx.Inputs[2].ElementCount > 0)
        {
            reg.RoPE.ApplyTable(x.Data, ctx.Outputs[0].Data, ctx.Inputs[2].Data, rows, headDim, rotaryDim, ctx.GetInt("apart", interleaved ? 1 : rotaryDim / 2), rowsPerPosition);
            return;
        }
        if (reg.Pictures is { Pictures.Count: > 0 } pictures)
        {
            // text behind a picture: its running number is moved; a run with picture tokens in it: each token's own angles
            int count = rows / rowsPerPosition;
            if (pictures.Shift(kvOffset, count) is int moved) kvOffset += moved;
            else
            {
                if (freqFactors != null || ctx.GetFloat("magnitude", 1f) != 1f || ctx.GetFloat("stretch", 0f) > 0f) throw new NotSupportedException("RoPE: pictures together with frequency factors");
                reg.RoPE.ApplyTable(x.Data, ctx.Outputs[0].Data, pictures.Table(kvOffset, count, rotaryDim, ropeBase), rows, headDim, rotaryDim, interleaved, rowsPerPosition);
                return;
            }
        }
        bool stretched = reg.RoPE.Turn(x.Data, ctx.Outputs[0].Data, rows, headDim, kvOffset,
            ropeBase, rotaryDim, interleaved, rowsPerPosition, freqFactors, ctx.GetFloat("stretch", 0f), Math.Max(1, ctx.GetInt("stretch_every", 1)), FactorsStay(ctx, 1) && FactorsStay(ctx, 3));
        Lengthen(reg, ctx, rows, headDim, rotaryDim, kvOffset, rowsPerPosition, stretched);
    }

    /// <summary>The factors of the frequencies, in[1], or in[3] once the context is longer than long_after (Phi-3): the length of the K/V store decides, and without a store that of the run.</summary>
    internal static global::ILGPU.Runtime.ArrayView1D<float, global::ILGPU.Stride1D.Dense>? Factors(OnnxOpContext ctx, string op, int rotaryDim, int positions)
    {
        int at = ctx.Inputs.Length > 3 && ctx.Inputs[3] != null && ctx.GetInt("context", ctx.GetInt("kv_offset", 0) + positions) > ctx.GetInt("long_after", int.MaxValue) ? 3 : 1;
        if (ctx.Inputs.Length <= at || ctx.Inputs[at] is not { ElementCount: > 0 } given) return null;
        return given.ElementCount >= rotaryDim / 2 ? given.Data : throw new InvalidOperationException($"{op} freq_factors input must have rotary_dim/2 = {rotaryDim / 2} entries; got {given.ElementCount}.");
    }

    /// <summary>Whether input <paramref name="at"/>, if there is one, is a constant of the model.</summary>
    internal static bool FactorsStay(OnnxOpContext ctx, int at) => ctx.Inputs.Length <= at || ctx.Inputs[at] == null || ctx.InputNames.Length > at && ctx.ConstantValues != null && ctx.ConstantValues.ContainsKey(ctx.InputNames[at]);

    /// <summary>What some kinds multiply the rows with: "magnitude" the turned part of each, "stretch" a row by its position. Both are the same for all of a pair, so the gradient takes them in the same way.</summary>
    internal static void Lengthen(OperatorRegistry reg, OnnxOpContext ctx, int rows, int headDim, int rotaryDim, int kvOffset, int rowsPerPosition, bool stretched = false)
    {
        float magnitude = ctx.GetFloat("magnitude", 1f), stretch = ctx.GetFloat("stretch", 0f);
        if (magnitude != 1f) reg.RoPE.ScaleTurned(ctx.Outputs[0].Data, rows, headDim, rotaryDim, magnitude);
        if (stretch > 0f && !stretched) reg.RoPE.Stretch(ctx.Outputs[0].Data, rows, headDim, kvOffset, rowsPerPosition, stretch, Math.Max(1, ctx.GetInt("stretch_every", 1)));
    }
}

/// <summary>
/// FusedAttention node - the whole masked, online-softmax softmax(QK^T·scale)V in one
/// dispatch via <see cref="Kernels.FusedAttentionKernel"/>, with grouped-query heads.
/// in: [q, k, v] - q [n_heads, seqQ, head_dim] flat (the post-transpose [1,H,S,D]
///     collapses to exactly this); k, v [n_kv_heads, seqKV, head_dim] flat.
///     q and k are already RoPE'd (separate RoPE nodes); v is raw.
/// attrs: n_heads:i (required), n_kv_heads:i (default = n_heads), head_dim:i (required),
///        causal:i (default 1), window:i (0 or >= seqKV = global/no window),
///        scale:f (default/&lt;= 0 = 1/sqrt(head_dim); gemma passes its
///        query_pre_attn_scalar-derived value), kv_offset:i (default 0)
/// Optional: in[3] sinks [n_heads]; in[4] key_blocks [seqQ, budget] with key_block_size:i (sparse attention, Qwen4): row q names the blocks of
///     key_block_size positions that query q attends to, for all heads, ascending, as whole numbers in fp32. It attends to them and to the incomplete
///     block it stands in. Its first min(budget, complete blocks up to q) entries are read, the rest may hold anything. Causal only.
///     The graph always has the input; while the step's last query still has all its blocks (FusedAttentionKernel.NeedsKeyList) it is not read and may
///     hold anything: attention is dense then, which gives the same bits.
///     With relative_extent:i (Inkling 2) in[5] = each query's relative values [seqQ, n_heads, count], in[6] = the table [count, extent] (GGUF's order), in[7] = each query's own sink
///     [seqQ, n_heads]: <see cref="Kernels.FusedAttentionKernel.RelativeScores"/>.
/// out: [attn] [n_heads, seqQ, head_dim] (same layout as q).
/// </summary>
public class FusedAttentionOperator(OperatorRegistry reg) : IOnnxOperator, IDisposable
{
    public string OpType => "FusedAttention";

    /// <summary>
    /// A/B and tests: true lets Wasm take the GPU routes (tiled flash attention), which need 256-thread groups, shared memory and barriers.
    /// Wasm emulates those on its CPU workers; its own routes are attention as GEMMs without groups (Kernels.GemmAttention) and the barrier-free per-query kernel. The GPU routes came 12-07 / 12-12 and took Wasm along, since it
    /// reports groups that large: the demo's Depth Anything then ran one attention past the 120 s watchdog on a 4-thread machine (12-16).
    /// </summary>
    public static bool GroupedOnWasm { get; set; }

    /// <summary>Plain attention at a portable-flash head width runs on DiTKernels' tiled kernels (default true). Settable for A/B runs and tests.</summary>
    public static bool UseTiledFlash { get; set; } = Environment.GetEnvironmentVariable("ML_FA_TILED") != "0";
    private Trellis2.DiTKernels? _dit;
    private Kernels.GemmAttention? _gemmAttn;

    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        // token-major packed layouts (GraphOptimizer.FuseAttentionPackedProjections): qkv [.., S, 3C] -> [.., S, C]; q [.., Sq, C] (+ kv [.., Sk, 2C]) -> q's shape
        if (attrs.TryGetValue("layout", out var lo))
        {
            string layoutName = AttrString(lo);
            if (layoutName == "tm_qkv")
            {
                var outShape = (int[])inputs[0].Clone();
                outShape[^1] /= 3;
                return new[] { outShape };
            }
            if (layoutName is "tm_qkv_proj" or "tm_q_kv_proj")
            {
                var outShape = (int[])inputs[0].Clone();
                outShape[^1] = inputs[1][^1];   // C = Wq's output width
                return new[] { outShape };
            }
        }
        return new[] { inputs[0] };
    }

    private static string AttrString(object o) => o switch
    {
        string str => str,
        System.Text.Json.JsonElement je when je.ValueKind == System.Text.Json.JsonValueKind.String => je.GetString() ?? "",
        _ => o?.ToString() ?? "",
    };

    public void Execute(OnnxOpContext ctx)
    {
        string layout = ctx.GetString("layout", "");
        if (layout.Length > 0) { ExecuteTokenMajor(ctx, layout); return; }
        var q = ctx.Inputs[0];
        var k = ctx.Inputs[1];
        var v = ctx.Inputs[2];

        int nHeads = ctx.GetInt("n_heads", 0);
        int headDim = ctx.GetInt("head_dim", 0);
        // When the attrs are absent (the graph-fusion path — see GraphOptimizer.FuseAttention), derive the
        // layout from q's runtime shape: rank-3 [batch·heads, seq, head_dim] or rank-4 [batch, heads, seq,
        // head_dim]. This makes one FusedAttention node work for any heads/head_dim/resolution without the
        // fusion pass having to know shapes at compile time (it doesn't). The gemma4 path keeps passing attrs.
        if (nHeads <= 0 || headDim <= 0)
        {
            var qs = q.Shape;
            if (qs.Length == 3) { nHeads = qs[0]; headDim = qs[2]; }
            else if (qs.Length == 4) { nHeads = qs[0] * qs[1]; headDim = qs[3]; }
            else
                // Include tensor-identity evidence: a wrong-rank q here has meant the executor handed us a
                // stale/aliased tensor object, not a mis-computed shape. elemCount matching the WRONG
                // shape's volume = the Tensor object was re-rented to another node's output while our dict
                // entry still pointed at it (pool aliasing); elemCount matching the real producer's volume
                // = shape metadata mutated on a live tensor. objHash correlates identity across the
                // executor's Rent/Return logs.
                throw new InvalidOperationException(
                    $"FusedAttention needs n_heads+head_dim attrs, or a rank-3/4 q to derive them; got q rank {qs.Length} "
                    + $"(q shape=[{string.Join(",", qs)}] elemCount={q.ElementCount} dataLen={q.Data.Length} objHash={System.Runtime.CompilerServices.RuntimeHelpers.GetHashCode(q):x8}; "
                    + $"k shape=[{string.Join(",", k.Shape)}] elemCount={k.ElementCount} objHash={System.Runtime.CompilerServices.RuntimeHelpers.GetHashCode(k):x8}; "
                    + $"v shape=[{string.Join(",", v.Shape)}] elemCount={v.ElementCount} objHash={System.Runtime.CompilerServices.RuntimeHelpers.GetHashCode(v):x8}).");
        }
        int kvHeads = ctx.GetInt("n_kv_heads", nHeads);
        bool causal = ctx.GetInt("causal", 1) == 1;
        int window = ctx.GetInt("window", 0);
        float scale = ctx.GetFloat("scale", 0f);
        int kvOffset = ctx.GetInt("kv_offset", 0);
        float scoreCap = ctx.GetFloat("score_cap", 0f);        // Gemma 2: scores s become cap * tanh(s / cap)

        int seqQ = q.ElementCount / (nHeads * headDim);
        int seqKV = k.ElementCount / (kvHeads * headDim);
        if (seqQ * nHeads * headDim != q.ElementCount || seqKV * kvHeads * headDim != k.ElementCount)
            throw new InvalidOperationException(
                $"FusedAttention shape mismatch: q={q.ElementCount} elems vs n_heads={nHeads}*head_dim={headDim}; " +
                $"k={k.ElementCount} elems vs n_kv_heads={kvHeads}*head_dim={headDim}.");

        // 0 = no window. A window longer than the keys goes on as it is: it hides nothing yet, but a captured decode step is replayed over a longer context.
        int effWindow = window <= 0 ? int.MaxValue : window;

        // Optional 4th input = per-head attention sinks (gpt-oss attn_sinks, [n_head]): a learned logit
        // folded into the softmax denominator (0 value contribution). Absent => sinkCount 0 = plain attention.
        var sinksT = ctx.Inputs.Length > 3 && ctx.Inputs[3] != null && ctx.Inputs[3].ElementCount > 0 ? ctx.Inputs[3] : null;
        ArrayView1D<float, Stride1D.Dense>? sinksView = sinksT != null ? sinksT.Data : (ArrayView1D<float, Stride1D.Dense>?)null;
        int sinkCount = sinksT?.ElementCount ?? 0;

        // Optional 5th input = the key blocks each query attends to (sparse attention); see the class summary. Without it every key is attended.
        var keysT = ctx.Inputs.Length > 4 && ctx.Inputs[4] != null && ctx.Inputs[4].ElementCount > 0 ? ctx.Inputs[4] : null;
        ArrayView1D<float, Stride1D.Dense>? keyBlocks = keysT != null ? keysT.Data : (ArrayView1D<float, Stride1D.Dense>?)null;
        int keyBudget = keysT != null ? keysT.Shape[^1] : 0, keyBlockSize = ctx.GetInt("key_block_size", 0);
        if (keysT != null)
        {
            if (keysT.ElementCount != (long)seqQ * keyBudget || keyBlockSize <= 0)
                throw new InvalidOperationException($"FusedAttention key_blocks must be [{seqQ}, budget], one row per query position, with key_block_size > 0; got [{string.Join(",", keysT.Shape)}] and {keyBlockSize}.");
            if (!Kernels.FusedAttentionKernel.NeedsKeyList((long)kvOffset + seqQ, keyBlockSize, keyBudget)) keyBlocks = null;
        }

        Kernels.FusedAttentionKernel.RelativeScores? relative = null;
        if (ctx.GetInt("relative_extent", 0) is var extent && extent > 0)
        {
            var table = ctx.Inputs[6]; relative = new(ctx.Inputs[5].Data, table.Data, ctx.Inputs[7].Data, table.ElementCount / extent, extent);
        }

        // jina-bert-v2 (ALiBi): a score is less by its head's slope times the distance between query and key
        float steepest = ctx.GetFloat("max_alibi_bias", 0f); ArrayView1D<float, Stride1D.Dense>? slopes = steepest > 0f ? reg.ParamsView(Kernels.FusedAttentionKernel.DistanceSlopes(nHeads, steepest)) : null;

        // seq_major_out: the graph builder sets this when it has DROPPED the post-attention Transpose[0,2,1,3],
        // so FusedAttention must write its output directly in seq-major [1,seq,heads,hd] layout (p[11]).
        bool seqMajor = ctx.GetInt("seq_major_out", 0) == 1;
        // seq_major_q: the graph dropped the Q PRE-attention transpose, so Q is fed seq-major [1,seq,heads,hd]
        // and FusedAttention reads it seq-major (p[12]). Independent of seq_major_out (the output side, step 1).
        bool seqMajorQ = ctx.GetInt("seq_major_q", 0) == 1;
        // seq_major_kv: the graph dropped the K/V PRE-attention transposes — K/V are seq-major [.,seq,kvHeads,hd]
        // (and for decode the KV-cache store is seq-major), so FusedAttention reads K/V seq-major (p[13]).
        bool seqMajorKV = ctx.GetInt("seq_major_kv", 0) == 1;

        // DECODE KV-cache path: K/V are the cache's [kvHeads, maxSeq, hd] store, read DIRECTLY in their native
        // type (bf16 / fp16 / f32) with the store's per-head row pitch as the stride — NO per-token repack + bf16→f32
        // widen. Signalled by kv_seq_len (the LIVE history length, since the store buffer is maxSeq-padded so
        // seqKV-from-ElementCount would over-read into padding). Dispatch on the store's DType.
        int kvSeqLen = ctx.GetInt("kv_seq_len", 0), wanted = ctx.GetInt("wanted", 0);
        // a block that reads another block's K/V may run for the last positions only: the queries are the last of the keys' positions
        if (ctx.GetInt("kv_shared", 0) == 1 && ctx.GetInt("kv_foreign", 0) == 0) kvOffset = (kvSeqLen > 0 ? kvSeqLen : seqKV) - seqQ;
        // A vision tower's block with windows of windows_of x windows_of patches. The last input has the shape [rows, columns] of the picture in patches, its values are not read.
        if (ctx.GetInt("windows_of", 0) is var side && side > 0)
        {
            if (!seqMajor || !seqMajorQ || !seqMajorKV || causal || window > 0 || kvOffset != 0 || kvSeqLen > 0 || sinkCount > 0 || keyBlocks != null || scoreCap > 0f || relative != null || slopes != null || nHeads != kvHeads || seqQ != seqKV) throw new NotSupportedException("FusedAttention: windows of a picture, with anything else than plain attention in seq-major layout.");
            Windows(ctx, side, nHeads, headDim, seqQ, scale); return;
        }
        if (ctx.GetInt("whole_pictures", 0) == 1 && reg.Pictures is { } seen && seen.Pictures.Any(p => p.Start < kvOffset + seqQ && kvOffset < p.End))
        {
            if (!seqMajor || !seqMajorQ || !seqMajorKV || !causal || sinkCount > 0 || keyBlocks != null || scoreCap > 0f || relative != null || slopes != null) throw new NotSupportedException("FusedAttention: pictures that see themselves, with another layout or other scores than Gemma 4's");
            WholePictures(ctx, seen, nHeads, kvHeads, headDim, seqQ, kvSeqLen > 0 ? kvSeqLen : seqKV, effWindow, kvOffset, scale, kvSeqLen > 0 ? k.Shape[^2] * k.Shape[^1] : seqKV * headDim);
            return;
        }
        if (kvSeqLen > 0)
        {
            int kvRowStride = k.Shape[^2] * k.Shape[^1]; // maxSeq * hd — the store's per-head element pitch
            if (k.DType == TensorDataType.Int8)
                reg.FusedAttention.ForwardStrided(q.Data, k.AsView<sbyte>(), v.AsView<sbyte>(), ctx.Outputs[0].Data,
                    nHeads, kvHeads, seqQ, kvSeqLen, headDim, causal, effWindow, kvOffset, scale, kvRowStride, sinksView, sinkCount, seqMajor, seqMajorQ, seqMajorKV, keyBlocks, keyBudget, keyBlockSize, scoreCap, relative, wanted, slopes);
            else if (k.DType == TensorDataType.Float16)
                reg.FusedAttention.ForwardStrided(q.Data, k.HalfData, v.HalfData, ctx.Outputs[0].Data,
                    nHeads, kvHeads, seqQ, kvSeqLen, headDim, causal, effWindow, kvOffset, scale, kvRowStride, sinksView, sinkCount, seqMajor, seqMajorQ, seqMajorKV, keyBlocks, keyBudget, keyBlockSize, scoreCap, relative, wanted, slopes);
            else if (LowPWeightDispatch.IsLowP(k))
                reg.FusedAttention.ForwardStrided(q.Data, k.AsView<BFloat16>(), v.AsView<BFloat16>(), ctx.Outputs[0].Data,
                    nHeads, kvHeads, seqQ, kvSeqLen, headDim, causal, effWindow, kvOffset, scale, kvRowStride, sinksView, sinkCount, seqMajor, seqMajorQ, seqMajorKV, keyBlocks, keyBudget, keyBlockSize, scoreCap, relative, wanted, slopes);
            else
                reg.FusedAttention.ForwardStrided(q.Data, k.Data, v.Data, ctx.Outputs[0].Data,
                    nHeads, kvHeads, seqQ, kvSeqLen, headDim, causal, effWindow, kvOffset, scale, kvRowStride, sinksView, sinkCount, seqMajor, seqMajorQ, seqMajorKV, keyBlocks, keyBudget, keyBlockSize, scoreCap, relative, wanted, slopes);
            return;
        }
        if (keyBlocks != null || scoreCap > 0f || relative != null || slopes != null)   // one pass without a cache: K / V are contiguous
        {
            reg.FusedAttention.ForwardStrided(q.Data, k.Data, v.Data, ctx.Outputs[0].Data,
                nHeads, kvHeads, seqQ, seqKV, headDim, causal, effWindow, kvOffset, scale, seqKV * headDim, sinksView, sinkCount, seqMajor, seqMajorQ, seqMajorKV, keyBlocks, keyBudget, keyBlockSize, scoreCap, relative, wanted, slopes);
            return;
        }

        // a training graph's attention (GraphAutograd marks it train_tc) on the tensor-core flash kernel the batch decoder's prefill uses:
        // K / V rounded to f16 into scratch, Q and P to f16 inside the kernel, fp32 accumulate. MEASURED 2026-11-05 (llama3.1:8b, 1,600 tokens):
        // the generic kernel took 1.5 s of a 5.9 s training step (forward + checkpoint recompute).
        float defScale = 1f / MathF.Sqrt(headDim);
        if (ctx.GetInt("train_tc", 0) == 1 && seqMajor && seqMajorQ && seqMajorKV && headDim == Kernels.MmaFlashPrefill.HeadDim && causal
            && effWindow == int.MaxValue && sinkCount == 0 && nHeads % kvHeads == 0 && kvOffset == seqKV - seqQ && seqQ >= 16
            && (scale == 0f || MathF.Abs(scale - defScale) <= 1e-6f * defScale) && Kernels.CudaCaps.TuringTensorCores(reg.Accelerator))
        {
            var acc = reg.Accelerator;
            int kvWords = seqKV * kvHeads * headDim / 2;
            var kc = ctx.Pool.Rent(new[] { kvWords }, "_fa_tc_k");
            var vc = ctx.Pool.Rent(new[] { kvWords }, "_fa_tc_v");
            _toF16 ??= acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<uint, Stride1D.Dense>>(ToF16WordsImpl);
            _toF16(kvWords, k.Data, kc.Data.Cast<float, uint>());
            _toF16(kvWords, v.Data, vc.Data.Cast<float, uint>());
            // sm_75 (Turing, the RTX 2060) on the m16n8k8 variant; FusedDequantMatMul.ForceSm75Mma runs it on a newer card (the tests)
            bool turing = !Kernels.CudaCaps.TensorCores(acc) || Kernels.FusedDequantMatMul.ForceSm75Mma;
            var flash = turing
                ? _flashTcSm75 ??= acc.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>, ArrayView<uint>, ArrayView<uint>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>(
                    Kernels.MmaFlashPrefill.KernelLdmSm75)
                : _flashTc ??= acc.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>, ArrayView<uint>, ArrayView<uint>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>(
                    Kernels.MmaFlashPrefill.KernelLdm);
            flash(new KernelConfig(((seqQ + Kernels.MmaFlashPrefill.QTile - 1) / Kernels.MmaFlashPrefill.QTile) * nHeads, Kernels.MmaFlashPrefill.Threads),
                q.Data, kc.Data.Cast<float, uint>().BaseView, vc.Data.Cast<float, uint>().BaseView, ctx.Outputs[0].Data, seqQ, nHeads, kvHeads, kvOffset);
            ctx.Pool.Return(kc);
            ctx.Pool.Return(vc);
            return;
        }

        // Plain attention (no mask, window, offset, sinks or grouped heads) at a head width with a portable flash kernel (DiTKernels.TryAttentionHeadMajor:
        // 128, 64, 160, 80, 40) runs there: the per-query kernel below took 92.5% of an SD 1.5 768 x 768 UNet call at head widths 40 / 80 (12-07).
        bool groupedOk = GroupedOnWasm || reg.Accelerator.AcceleratorType != AcceleratorType.Wasm;
        if (UseTiledFlash && groupedOk && !causal && effWindow == int.MaxValue && kvOffset == 0 && sinkCount == 0 && nHeads == kvHeads && !seqMajor && !seqMajorQ && !seqMajorKV
            && (_dit ??= new Trellis2.DiTKernels(reg.Accelerator)).TryAttentionHeadMajor(q.Data, k.Data, v.Data, ctx.Outputs[0].Data, nHeads, seqQ, seqKV, headDim, scale))
            return;

        // The same in seq-major layout (the vision tower of Qwen3-VL and Qwen4, 12-22): on CUDA's tensor cores where they have a kernel for the head width; elsewhere FusedAttentionKernel has it.
        if (!causal && effWindow == int.MaxValue && kvOffset == 0 && sinkCount == 0 && nHeads == kvHeads && seqMajor && seqMajorQ && seqMajorKV)
        {
            SeesAll(q.Data, k.Data, v.Data, ctx.Outputs[0].Data, nHeads, seqQ, seqKV, headDim, scale); return;
        }

        // Plain attention at another head width, with enough pairs, as GEMMs (Kernels.GemmAttention, 12-12): an SD 1.5 VAE decoder's 9,216-token, 512-wide
        // mid-block attention was 1,358 ms in one per-query dispatch on an RTX 2060 in Chrome (54% of the decode's GPU time).
        // Wasm too, below its tiled flash route: WasmGemm has no groups to emulate (Depth Anything, 2026-12-17: the per-query kernel took 580 ms a block of 1,370 tokens)
        if (!causal && effWindow == int.MaxValue && kvOffset == 0 && sinkCount == 0 && nHeads == kvHeads && !seqMajor && !seqMajorQ && !seqMajorKV)
        {
            float effScale = scale > 0f ? scale : 1f / MathF.Sqrt(headDim);
            _gemmAttn ??= new Kernels.GemmAttention(reg.Accelerator, reg.MatMul, reg.ElementWise);
            if (_gemmAttn.Applies(headDim, seqQ, seqKV, effScale))
            {
                int rows = Kernels.GemmAttention.RowsPerChunk(seqQ, seqKV);
                var kT = ctx.Pool.Rent(new[] { nHeads * seqKV * headDim }, "_fa_gemm_kT");
                var sc = ctx.Pool.Rent(new[] { rows * seqKV }, "_fa_gemm_scores");
                var acc = reg.Accelerator;
                Action? submit = acc.AcceleratorType is AcceleratorType.WebGPU ? () => Trellis2.DeviceSync.Submit(acc) : null;   // the browser's GPU watchdog: a chunk a submission
                _gemmAttn.Run(q.Data, k.Data, v.Data, ctx.Outputs[0].Data, kT.Data, sc.Data, nHeads, seqQ, seqKV, headDim, effScale, submit);
                ctx.Pool.Return(kT);
                ctx.Pool.Return(sc);
                return;
            }
        }

        // Browser: one dispatch of nHeads x seqQ x seqKV query-key pairs can pass the ~2 s GPU watchdog (Lore 12-07, RTX 2060 in Chrome: SD 1.5 at
        // 768 x 768, batch 4 with guidance = 32 x 9216 x 9216 pairs a self-attention, DXGI_ERROR_DEVICE_HUNG on the first step). Above
        // DiTKernels.MaxAttentionPairsPerDispatch it runs as chunks of whole heads (whole grouped-query groups), and a head larger than the cap as
        // chunks of its queries (kv_offset moved with them: causal / windowed masks stay right), each chunk its own submission. Every query is the
        // same computation as in one dispatch (the kernel variant can differ with the chunk's size: float order only).
        var browserAcc = reg.Accelerator;
        long cap = Trellis2.DiTKernels.MaxAttentionPairsPerDispatch, perHead = (long)seqQ * seqKV;
        // WebGPU / WebGL only: their GPU work runs in queue order (a pooled temp returned after a chunk is reused only by later work) and a GPU
        // watchdog applies; the Wasm backend runs on the CPU's worker pool (no watchdog, no queue order)
        if (browserAcc.AcceleratorType is AcceleratorType.WebGPU or AcceleratorType.WebGL && (long)nHeads * perHead > cap && !seqMajor && !seqMajorQ && !seqMajorKV && nHeads % kvHeads == 0)
        {
            int group = nHeads / kvHeads;
            var qd = q.Data; var kd = k.Data; var vd = v.Data; var od = ctx.Outputs[0].Data;
            // WebGPU binds a storage view only at a 256-byte-aligned offset (12-07: a kv-group slice at 640 bytes read the wrong rows); a slice that is
            // not aligned goes through a pooled copy (copies need 4-byte alignment only), an unaligned output is copied back after its chunk
            var temps = new List<Tensor>();
            ArrayView1D<float, Stride1D.Dense> In(ArrayView1D<float, Stride1D.Dense> src, long off, long len)
            {
                if (off * 4 % 256 == 0) return src.SubView(off, len);
                var t = ctx.Pool.Rent(new[] { (int)len }, "_fa_chunk_in"); temps.Add(t);
                var tv = t.Data.SubView(0, len); tv.CopyFrom(src.SubView(off, len));
                return tv;
            }
            void Chunk(long qOff, long qLen, long kvOff, long kvLen, int nh, int nkv, int rows, int kvOff0, int h0)
            {
                bool outAligned = qOff * 4 % 256 == 0;
                Tensor? ot = outAligned ? null : ctx.Pool.Rent(new[] { (int)qLen }, "_fa_chunk_out");
                var outV = outAligned ? od.SubView(qOff, qLen) : ot!.Data.SubView(0, qLen);
                reg.FusedAttention.Forward(In(qd, qOff, qLen), In(kd, kvOff, kvLen), In(vd, kvOff, kvLen), outV,
                    nh, nkv, rows, seqKV, headDim, causal, effWindow, kvOff0, scale,
                    sinks: sinksView?.SubView(h0, nh), sinkCount: sinkCount > 0 ? nh : 0);
                if (ot != null) { od.SubView(qOff, qLen).CopyFrom(outV); temps.Add(ot); }
                Trellis2.DeviceSync.Submit(browserAcc);
                foreach (var t in temps) ctx.Pool.Return(t);                          // reused only by work queued after this chunk's
                temps.Clear();
            }
            if (perHead * group <= cap)
            {
                int hc = (int)Math.Max(group, cap / perHead / group * group);         // whole kv groups a chunk
                for (int h0 = 0; h0 < nHeads; h0 += hc)
                {
                    int nh = Math.Min(hc, nHeads - h0), kv0 = h0 / group, nkv = nh / group;
                    Chunk((long)h0 * seqQ * headDim, (long)nh * seqQ * headDim, (long)kv0 * seqKV * headDim, (long)nkv * seqKV * headDim, nh, nkv, seqQ, kvOffset, h0);
                }
            }
            else
            {
                int rowsPer = (int)Math.Max(1, cap / seqKV);                          // queries a chunk, one head at a time
                for (int h = 0; h < nHeads; h++)
                    for (int r0 = 0; r0 < seqQ; r0 += rowsPer)
                    {
                        int rows = Math.Min(rowsPer, seqQ - r0);
                        Chunk(((long)h * seqQ + r0) * headDim, (long)rows * headDim, (long)(h / group) * seqKV * headDim, (long)seqKV * headDim, 1, 1, rows, kvOffset + r0, h);
                    }
            }
            return;
        }

        reg.FusedAttention.Forward(q.Data, k.Data, v.Data, ctx.Outputs[0].Data,
            nHeads, kvHeads, seqQ, seqKV, headDim, causal, effWindow, kvOffset, scale,
            sinks: sinksView, sinkCount: sinkCount, seqMajorOut: seqMajor, seqMajorQ: seqMajorQ, seqMajorKV: seqMajorKV);
    }

    // Every query sees every key, all of it in seq-major layout. A launch takes as many queries as DiTKernels.MaxAttentionPairsPerDispatch allows: a picture of 4,096 tokens has 16,384 patches, 4 * 10^9 pairs with 16 heads, more than a graphics
    // driver waits for. Each query's result is the one it has in a single launch.
    private void SeesAll(ArrayView1D<float, Stride1D.Dense> q, ArrayView1D<float, Stride1D.Dense> k, ArrayView1D<float, Stride1D.Dense> v, ArrayView1D<float, Stride1D.Dense> output, int heads, int queries, int keys, int headDim, float scale)
    {
        if (UseTiledFlash && (_dit ??= new Trellis2.DiTKernels(reg.Accelerator)).TryAttentionSeqMajor(q, k, v, output, heads, queries, keys, headDim, scale)) return;
        long wide = (long)heads * headDim, most = queries, pairs = (long)heads * keys;
        if (reg.Accelerator.AcceleratorType is not (AcceleratorType.CPU or AcceleratorType.Wasm or AcceleratorType.Velocity) && pairs * queries > Trellis2.DiTKernels.MaxAttentionPairsPerDispatch)
        {
            int step = 1; while (wide * step % 64 != 0) step *= 2;      // WebGPU binds a view only where it begins on 256 bytes
            most = Math.Max(step, Trellis2.DiTKernels.MaxAttentionPairsPerDispatch / pairs / step * step);
        }
        for (long at = 0; at < queries; at += most)
        {
            int n = (int)Math.Min(most, queries - at);
            reg.FusedAttention.Forward(q.SubView(at * wide, n * wide), k, v, output.SubView(at * wide, n * wide), heads, heads, n, keys, headDim, causal: false, window: int.MaxValue, kvOffset: 0, scale, seqMajorOut: true, seqMajorQ: true, seqMajorKV: true);
            if (most < queries) Trellis2.DeviceSync.Submit(reg.Accelerator);
        }
    }

    // Kernels.PictureWindows: the windows of a group are heads side by side.
    private void Windows(OnnxOpContext ctx, int side, int heads, int headDim, int patches, float scale)
    {
        var grid = ctx.Inputs[^1].Shape; int wide = heads * headDim; long at = 0;
        if (grid.Length != 2 || grid[0] * grid[1] != patches) throw new InvalidOperationException($"FusedAttention: {patches} patches of a picture of [{string.Join(", ", grid)}]");
        foreach (var g in Kernels.PictureWindows.Groups(grid[0], grid[1], side))
        {
            int rows = g.Rows * g.Columns; long from = at * wide, count = (long)g.Count * rows * wide; at += (long)g.Count * rows; bool aligned = from % 64 == 0;      // WebGPU binds a view only where it begins on 256 bytes
            ArrayView1D<float, Stride1D.Dense> Lent() => ctx.Pool.Rent(new[] { (int)count }).Data.SubView(0, count);
            ArrayView1D<float, Stride1D.Dense> Of(Tensor t) { var part = t.Data.SubView(from, count); if (aligned) return part; var copy = Lent(); copy.CopyFrom(part); return copy; }
            var output = ctx.Outputs[0].Data.SubView(from, count); var given = aligned ? output : Lent();
            SeesAll(Of(ctx.Inputs[0]), Of(ctx.Inputs[1]), Of(ctx.Inputs[2]), given, g.Count * heads, rows, rows, headDim, scale);
            if (!aligned) output.CopyFrom(given);
        }
    }

    /// <summary>
    /// Gemma 3's blocks and Gemma 4's with a window (transformers, create_masks_for_vision_model): a picture's tokens see the picture to its end, words see what came before them, and nobody sees further back than the window. The queries go in stretches, words as
    /// ever, those of a picture with its last token as the last key.
    /// </summary>
    private void WholePictures(OnnxOpContext ctx, Kernels.ContextPictures pictures, int nHeads, int kvHeads, int headDim, int seqQ, int keys, int window, int first, float scale, int stride)
    {
        Tensor q = ctx.Inputs[0], k = ctx.Inputs[1], v = ctx.Inputs[2]; int wide = nHeads * headDim; var output = ctx.Outputs[0].Data;
        for (int at = 0, end; at < seqQ; at = end)
        {
            int here = first + at; var p = pictures.Pictures.FirstOrDefault(x => here < x.End); bool inside = p != null && p.Start <= here;
            end = p == null ? seqQ : Math.Min(seqQ, (inside ? p.End : p.Start) - first);
            if (inside && (p!.End > first + seqQ || p.End > keys)) throw new InvalidOperationException($"the tokens {first} to {first + seqQ - 1} end inside the picture of the tokens {p.Start} to {p.End - 1}, whose tokens see each other: they belong into one run");
            // The kernel's window reaches as far ahead as back, and a picture can be longer than it. With both its middle and its width moved by `ahead`, it ends as far back as it should.
            int n = end - at, last = inside ? p!.End : first + end, ahead = inside ? (int)Math.Max(0, ((long)p!.End - here - window + 1) / 2) : 0; long from = (long)at * wide, count = (long)n * wide;
            // WebGPU binds a view only where it begins on 256 bytes
            bool aligned = from % 64 == 0; var asked = q.Data.SubView(from, count); var given = output.SubView(from, count);
            if (!aligned) { asked = ctx.Pool.Rent(new[] { (int)count }).Data.SubView(0, count); asked.CopyFrom(q.Data.SubView(from, count)); given = ctx.Pool.Rent(new[] { (int)count }).Data.SubView(0, count); }
            void Run<T>(ArrayView1D<T, Stride1D.Dense> kd, ArrayView1D<T, Stride1D.Dense> vd) where T : unmanaged, System.Numerics.INumber<T> =>
                reg.FusedAttention.ForwardStrided(asked, kd, vd, given, nHeads, kvHeads, n, last, headDim, !inside, window + ahead, here + ahead, scale, stride, seqMajorOut: true, seqMajorQ: true, seqMajorKV: true);
            if (k.DType == TensorDataType.Int8) Run(k.AsView<sbyte>(), v.AsView<sbyte>()); else if (k.DType == TensorDataType.Float16) Run(k.HalfData, v.HalfData); else if (LowPWeightDispatch.IsLowP(k)) Run(k.AsView<BFloat16>(), v.AsView<BFloat16>()); else Run(k.Data, v.Data);
            if (!aligned) output.SubView(from, count).CopyFrom(given);
        }
    }

    /// <summary>
    /// Plain attention over TOKEN-MAJOR packed projections (12-12, the SD UNet): layout "tm_qkv" = inputs[0] qkv [B, S, 3C] (q | k | v per token, one fused
    /// projection), layout "tm_q_kv" = inputs[0] q [B, Sq, C] + inputs[1] kv [B, Sk, 2C] (k | v per token); output [B, Sq, C] token-major; attrs n_heads, head_dim
    /// (C = n_heads * head_dim), scale (&lt;= 0 = 1/sqrt(head_dim)). The tiled / width flash kernels read these in place (DiTKernels.TryAttentionTokenMajor): no
    /// head transposes, no repacks. Elsewhere the tensors are unpacked to head-major and the operator's own route runs.
    /// </summary>
    private void ExecuteTokenMajor(OnnxOpContext ctx, string layout)
    {
        int H = ctx.GetInt("n_heads", 0), D = ctx.GetInt("head_dim", 0);
        float scale = ctx.GetFloat("scale", 0f);
        if (H <= 0 || D <= 0) throw new InvalidOperationException($"FusedAttention layout '{layout}' needs n_heads and head_dim (got {H}, {D})");
        int C = H * D;
        if (layout is "tm_qkv_proj" or "tm_q_kv_proj")
        {
            // the node owns its projections: inputs [X, Wq, Wk, Wv] (self) or [Xq, Wq, Xkv, Wk, Wv] (cross); W* [Cin, C], packed once into [Cin, 3C] / [Cin, 2C]
            bool selfProj = layout == "tm_qkv_proj";
            var xq = ctx.Inputs[0];
            var xkv = selfProj ? xq : ctx.Inputs[2];
            var wq = ctx.Inputs[1];
            var wk = ctx.Inputs[selfProj ? 2 : 3];
            var wv = ctx.Inputs[selfProj ? 3 : 4];
            int cinQ = wq.ElementCount / C, cinKv = wk.ElementCount / C;
            if (cinQ * C != wq.ElementCount || cinKv * C != wk.ElementCount || wv.ElementCount != wk.ElementCount)
                throw new InvalidOperationException($"FusedAttention {layout}: weights {wq.ElementCount} / {wk.ElementCount} / {wv.ElementCount} do not fit C={C}");
            int rowsQ = xq.ElementCount / cinQ, rowsKv = xkv.ElementCount / cinKv;
            int Bp = xq.Shape.Length >= 3 ? xq.Shape[0] : 1;
            if (selfProj)
            {
                var wqkv = PackedWeight(wq, wk, wv, cinQ, C, 3);
                var qkv = ctx.Pool.Rent(Concat(xq.Shape[..^1], 3 * C), "_fa_tm_qkv");
                reg.MatMul.MatMul(xq.Data, wqkv, qkv.Data, rowsQ, cinQ, 3 * C);
                AttendTokenMajor(ctx, qkv, qkv, true, Bp, H, D, scale);
                ctx.Pool.Return(qkv);
            }
            else
            {
                var wkv = PackedWeight(wk, wv, null, cinKv, C, 2);
                var qT = ctx.Pool.Rent(Concat(xq.Shape[..^1], C), "_fa_tm_qp");
                var kvT2 = ctx.Pool.Rent(Concat(xkv.Shape[..^1], 2 * C), "_fa_tm_kvp");
                reg.MatMul.MatMul(xq.Data, wq.Data, qT.Data, rowsQ, cinQ, C);
                reg.MatMul.MatMul(xkv.Data, wkv, kvT2.Data, rowsKv, cinKv, 2 * C);
                AttendTokenMajor(ctx, qT, kvT2, false, Bp, H, D, scale);
                ctx.Pool.Return(qT); ctx.Pool.Return(kvT2);
            }
            return;
        }
        bool packedIn = layout == "tm_qkv";
        if (!(packedIn || layout == "tm_q_kv")) throw new InvalidOperationException($"FusedAttention: unknown layout '{layout}'");
        AttendTokenMajor(ctx, ctx.Inputs[0], packedIn ? ctx.Inputs[0] : ctx.Inputs[1], packedIn, ctx.Inputs[0].Shape.Length >= 3 ? ctx.Inputs[0].Shape[0] : 1, H, D, scale);
    }

    private static int[] Concat(int[] lead, int last) { var r = new int[lead.Length + 1]; lead.CopyTo(r, 0); r[^1] = last; return r; }

    // packed projection weights, built once per weight buffer (session lifetime; disposed with the registry)
    private readonly Dictionary<(MemoryBuffer, long), MemoryBuffer1D<float, Stride1D.Dense>> _packedWeights = new();
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>? _packCols;
    private ArrayView1D<float, Stride1D.Dense> PackedWeight(Tensor w0, Tensor w1, Tensor? w2, int cin, int C, int parts)
    {
        var bv = (IContiguousArrayView)w0.Data.BaseView;
        var key = (bv.Buffer, bv.Index);
        if (!_packedWeights.TryGetValue(key, out var buf))
        {
            buf = reg.Accelerator.Allocate1D<float>((long)cin * parts * C);
            if (w2 != null)
            {
                _packCols ??= reg.Accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>(PackColsImpl);
                _packCols(cin * parts * C, w0.Data, w1.Data, w2.Data, buf.View, C, parts);
            }
            else
            {
                // two parts: its own kernel (binding one buffer to two storage slots is an aliasing error on WebGPU)
                _packCols2 ??= reg.Accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int>(PackCols2Impl);
                _packCols2(cin * 2 * C, w0.Data, w1.Data, buf.View, C);
            }
            _packedWeights[key] = buf;
        }
        return buf.View;
    }
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int>? _packCols2;
    // dst [cin, 2C]: row r = w0[r, :] | w1[r, :]
    private static void PackCols2Impl(Index1D idx, ArrayView1D<float, Stride1D.Dense> w0, ArrayView1D<float, Stride1D.Dense> w1, ArrayView1D<float, Stride1D.Dense> dst, int C)
    {
        int r = idx / (2 * C), j = idx - r * 2 * C;
        dst[idx] = j < C ? w0[(long)r * C + j] : w1[(long)r * C + j - C];
    }
    // dst [cin, parts*C]: row r = w0[r, :] | w1[r, :] | w2[r, :]
    private static void PackColsImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> w0, ArrayView1D<float, Stride1D.Dense> w1, ArrayView1D<float, Stride1D.Dense> w2,
        ArrayView1D<float, Stride1D.Dense> dst, int C, int parts)
    {
        int width = parts * C, r = idx / width, j = idx - r * width, part = j / C, c = j - part * C;
        long src = (long)r * C + c;
        dst[idx] = part == 0 ? w0[src] : part == 1 ? w1[src] : w2[src];
    }

    /// <summary>Frees what the tiled and tensor-core kernels keep between runs (<see cref="Trellis2.DiTKernels.ReleaseScratch"/>).</summary>
    internal long ReleaseScratch() => _dit?.ReleaseScratch() ?? 0;

    /// <summary>Frees the packed projection weights and the kernels' buffers.</summary>
    public void Dispose()
    {
        _dit?.Dispose(); _dit = null;
        foreach (var b in _packedWeights.Values) { try { b.Dispose(); } catch { } }
        _packedWeights.Clear();
    }

    // the in-place token-major attention: x0 = q (or packed qkv), kvT = kv (or the same packed qkv); output [B, Sq, C]
    private void AttendTokenMajor(OnnxOpContext ctx, Tensor x0, Tensor kvT, bool packed, int B, int H, int D, float scale)
    {
        int C = H * D;
        var o = ctx.Outputs[0];
        int qWidth = packed ? 3 * C : C, kvWidth = packed ? 3 * C : 2 * C;
        int Sq = x0.ElementCount / (B * qWidth), Sk = kvT.ElementCount / (B * kvWidth);
        string layout = packed ? "packed qkv" : "q + kv";
        if ((long)B * Sq * qWidth != x0.ElementCount || (long)B * Sk * kvWidth != kvT.ElementCount)
            throw new InvalidOperationException($"FusedAttention {layout}: input sizes {x0.ElementCount} / {kvT.ElementCount} do not fit B={B}, n_heads={H}, head_dim={D}");
        int kOff = packed ? C : 0, vOff = packed ? 2 * C : C;
        var acc = reg.Accelerator;
        // every per-batch view must start on WebGPU's 256-byte binding alignment (C % 64 == 0 guarantees it; the fusion pass requires it)
        bool aligned = B == 1 || ((long)Sq * qWidth * 4 % 256 == 0 && (long)Sk * kvWidth * 4 % 256 == 0 && (long)Sq * C * 4 % 256 == 0);
        _dit ??= new Trellis2.DiTKernels(acc);
        if (aligned && (GroupedOnWasm || acc.AcceleratorType != AcceleratorType.Wasm))
        {
            bool all = true;
            for (int b = 0; b < B && all; b++)
            {
                var qb = x0.Data.SubView((long)b * Sq * qWidth, (long)Sq * qWidth);
                var kvb = packed ? qb : kvT.Data.SubView((long)b * Sk * kvWidth, (long)Sk * kvWidth);
                var ob = o.Data.SubView((long)b * Sq * C, (long)Sq * C);
                all = _dit.TryAttentionTokenMajor(qb, qWidth, 0, kvb, kvWidth, kOff, vOff, ob, H, Sq, Sk, D, scale);
                if (!all && b > 0) throw new InvalidOperationException("FusedAttention token-major route declined after its first batch");
            }
            if (all) return;
        }
        // elsewhere: head-major copies, the operator's own route, back to token-major
        _tmToHm ??= acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int>(TmToHmImpl);
        _hmToTm ??= acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int>(HmToTmImpl);
        var qh = ctx.Pool.Rent(new[] { B * H, Sq, D }, "_fa_tm_q");
        var kh = ctx.Pool.Rent(new[] { B * H, Sk, D }, "_fa_tm_k");
        var vh = ctx.Pool.Rent(new[] { B * H, Sk, D }, "_fa_tm_v");
        var oh = ctx.Pool.Rent(new[] { B * H, Sq, D }, "_fa_tm_o");
        _tmToHm(B * Sq * C, x0.Data, qh.Data, Sq, H, D, qWidth, 0);
        _tmToHm(B * Sk * C, kvT.Data, kh.Data, Sk, H, D, kvWidth, kOff);
        _tmToHm(B * Sk * C, kvT.Data, vh.Data, Sk, H, D, kvWidth, vOff);
        reg.FusedAttention.Forward(qh.Data, kh.Data, vh.Data, oh.Data, B * H, B * H, Sq, Sk, D, false, int.MaxValue, 0, scale);
        _hmToTm(B * Sq * C, oh.Data, o.Data, Sq, H, D);
        ctx.Pool.Return(qh); ctx.Pool.Return(kh); ctx.Pool.Return(vh); ctx.Pool.Return(oh);
    }

    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int>? _tmToHm;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int>? _hmToTm;
    // dst [B*H, S, D] head-major <- src [B, S, width] at column off + h * D + d
    private static void TmToHmImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> src, ArrayView1D<float, Stride1D.Dense> dst, int S, int H, int D, int width, int off)
    {
        int C = H * D, b = idx / (S * C), r = idx - b * S * C, i = r / C, c = r - i * C, h = c / D, d = c - h * D;
        dst[(((long)b * H + h) * S + i) * D + d] = src[((long)b * S + i) * width + off + c];
    }
    // dst [B, S, H*D] token-major <- src [B*H, S, D]
    private static void HmToTmImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> src, ArrayView1D<float, Stride1D.Dense> dst, int S, int H, int D)
    {
        int C = H * D, b = idx / (S * C), r = idx - b * S * C, i = r / C, c = r - i * C, h = c / D, d = c - h * D;
        dst[idx] = src[(((long)b * H + h) * S + i) * D + d];
    }

    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<uint, Stride1D.Dense>>? _toF16;
    private Action<KernelConfig, ArrayView1D<float, Stride1D.Dense>, ArrayView<uint>, ArrayView<uint>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>? _flashTc, _flashTcSm75;

    // word i = f16(x[2i]) | f16(x[2i + 1]) << 16, round to nearest even. Two cvt.rn.f16.f32 + mov.b32: valid on sm_75 (Turing) and later
    // (cvt.rn.f16x2.f32 is sm_80+). CUDA only: the caller checks.
    private static void ToF16WordsImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<uint, Stride1D.Dense> o)
    {
        global::ILGPU.Runtime.Cuda.CudaAsm.Emit("{ .reg .b16 plo, phi; cvt.rn.f16.f32 plo, %1; cvt.rn.f16.f32 phi, %2; mov.b32 %0, {plo, phi}; }",
            out uint packed, x[2 * i], x[2 * i + 1]);
        o[i] = packed;
    }
}
