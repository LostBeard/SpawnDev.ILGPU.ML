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
///        kv_offset:i (default 0; sequence position of row 0),
///        rows_per_position:i (default 1; pass heads for the pre-transpose
///        [seq, heads, head_dim] layout so all of a position's heads share its angle)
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

        global::ILGPU.Runtime.ArrayView1D<float, global::ILGPU.Stride1D.Dense>? freqFactors = null;
        if (ctx.Inputs.Length > 1 && ctx.Inputs[1].ElementCount > 0)
        {
            var ff = ctx.Inputs[1];
            if (ff.ElementCount < rotaryDim / 2)
                throw new InvalidOperationException(
                    $"RoPE freq_factors input must have rotary_dim/2 = {rotaryDim / 2} entries; got {ff.ElementCount}.");
            freqFactors = ff.Data;
        }

        reg.RoPE.Apply(x.Data, ctx.Outputs[0].Data, rows, headDim, kvOffset,
            ropeBase, rotaryDim, interleaved, rowsPerPosition, freqFactors);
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
/// out: [attn] [n_heads, seqQ, head_dim] (same layout as q).
/// </summary>
public class FusedAttentionOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "FusedAttention";

    /// <summary>Plain attention at a portable-flash head width runs on DiTKernels' tiled kernels (default true). Settable for A/B runs and tests.</summary>
    public static bool UseTiledFlash { get; set; } = Environment.GetEnvironmentVariable("ML_FA_TILED") != "0";
    private Trellis2.DiTKernels? _dit;
    private Kernels.GemmAttention? _gemmAttn;

    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
        => new[] { inputs[0] };

    public void Execute(OnnxOpContext ctx)
    {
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

        int seqQ = q.ElementCount / (nHeads * headDim);
        int seqKV = k.ElementCount / (kvHeads * headDim);
        if (seqQ * nHeads * headDim != q.ElementCount || seqKV * kvHeads * headDim != k.ElementCount)
            throw new InvalidOperationException(
                $"FusedAttention shape mismatch: q={q.ElementCount} elems vs n_heads={nHeads}*head_dim={headDim}; " +
                $"k={k.ElementCount} elems vs n_kv_heads={kvHeads}*head_dim={headDim}.");

        // Contract: window 0 OR >= seqKV both mean global (no window constraint).
        int effWindow = window <= 0 ? int.MaxValue : window;

        // Optional 4th input = per-head attention sinks (gpt-oss attn_sinks, [n_head]): a learned logit
        // folded into the softmax denominator (0 value contribution). Absent => sinkCount 0 = plain attention.
        var sinksT = ctx.Inputs.Length > 3 && ctx.Inputs[3] != null && ctx.Inputs[3].ElementCount > 0 ? ctx.Inputs[3] : null;
        ArrayView1D<float, Stride1D.Dense>? sinksView = sinksT != null ? sinksT.Data : (ArrayView1D<float, Stride1D.Dense>?)null;
        int sinkCount = sinksT?.ElementCount ?? 0;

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
        // type (bf16 / f32) with the store's per-head row pitch as the stride — NO per-token repack + bf16→f32
        // widen. Signalled by kv_seq_len (the LIVE history length, since the store buffer is maxSeq-padded so
        // seqKV-from-ElementCount would over-read into padding). Dispatch on the store's DType.
        int kvSeqLen = ctx.GetInt("kv_seq_len", 0);
        if (kvSeqLen > 0)
        {
            int kvRowStride = k.Shape[^2] * k.Shape[^1]; // maxSeq * hd — the store's per-head element pitch
            if (LowPWeightDispatch.IsLowP(k))
                reg.FusedAttention.ForwardStrided(q.Data, k.AsView<BFloat16>(), v.AsView<BFloat16>(), ctx.Outputs[0].Data,
                    nHeads, kvHeads, seqQ, kvSeqLen, headDim, causal, effWindow, kvOffset, scale, kvRowStride, sinksView, sinkCount, seqMajor, seqMajorQ, seqMajorKV);
            else
                reg.FusedAttention.ForwardStrided(q.Data, k.Data, v.Data, ctx.Outputs[0].Data,
                    nHeads, kvHeads, seqQ, kvSeqLen, headDim, causal, effWindow, kvOffset, scale, kvRowStride, sinksView, sinkCount, seqMajor, seqMajorQ, seqMajorKV);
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
        if (UseTiledFlash && !causal && effWindow == int.MaxValue && kvOffset == 0 && sinkCount == 0 && nHeads == kvHeads && !seqMajor && !seqMajorQ && !seqMajorKV
            && (_dit ??= new Trellis2.DiTKernels(reg.Accelerator)).TryAttentionHeadMajor(q.Data, k.Data, v.Data, ctx.Outputs[0].Data, nHeads, seqQ, seqKV, headDim, scale))
            return;

        // Plain attention at another head width, with enough pairs, as GEMMs (Kernels.GemmAttention, 12-12): an SD 1.5 VAE decoder's 9,216-token, 512-wide
        // mid-block attention was 1,358 ms in one per-query dispatch on an RTX 2060 in Chrome (54% of the decode's GPU time).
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
