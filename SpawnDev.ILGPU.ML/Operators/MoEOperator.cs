using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML.Operators;

/// <summary>
/// Mixture-of-Experts feed-forward (gpt-oss / OpenAI-MoE shape). One fused node instead of decomposing the
/// data-dependent top-k routing into static graph nodes. EXACT port of llama.cpp build_moe_ffn for the
/// gpt-oss config: SOFTMAX_WEIGHT gating (select top-k by raw router logits, softmax over the selected k),
/// norm_w = false, per-expert gate/up/down with biases, SwiGLU-OAI activation (alpha 1.702, limit 7.0),
/// weighted combine.
///
/// Inputs (ggml gpt-oss order):
///   0 x            [T, n_embd]                      fp32 activation
///   1 ffn_gate_inp [n_embd, n_expert]   (router)    fp32 or quantized
///   2 ffn_gate_inp.bias [n_expert]                  fp32
///   3 ffn_gate_exps [n_embd, n_ff, n_expert]        fp32 or quantized (MXFP4)
///   4 ffn_gate_exps.bias [n_ff, n_expert]           fp32
///   5 ffn_up_exps   [n_embd, n_ff, n_expert]        fp32 or quantized
///   6 ffn_up_exps.bias [n_ff, n_expert]             fp32
///   7 ffn_down_exps [n_ff, n_embd, n_expert]        fp32 or quantized
///   8 ffn_down_exps.bias [n_embd, n_expert]         fp32
/// Attributes: n_expert, n_expert_used (top-k), n_ff (expert hidden), alpha=1.702, limit=7.0, w_scale=1,
/// act ("swiglu_oai" default; "silu" = plain silu(gate)*up, the Qwen MoE). Every bias input is optional ("" = none).
/// Qwen's gating (softmax over ALL experts, top-k, weights renormalised over the k: llama.cpp SOFTMAX + norm_w) is the
/// same number as the softmax over the k selected logits computed here, so it needs no second gating mode.
/// Output 0: [T, n_embd].
///
/// WEIGHT ORIENTATION: each expert weight is stored ggml-contiguous [.., n_expert] with the per-expert slice
/// laid out [N rows][K] (ne1 rows of ne0) - the SAME transposed-read contract FusedDequantMatMul uses, so a
/// quantized expert slice feeds straight in (reads [N][K], out[m,n]=Σ_k x[m,k]·W[n,k]). The router uses the
/// identical [N=n_expert][K=n_embd] layout.
/// </summary>
public class MoEOperator(OperatorRegistry reg) : IOnnxOperator, IDisposable
{
    public string OpType => "MoE";

    /// <summary>The router's top-k is read back and picks the expert slices every following dispatch binds: a recorded plan would replay the
    /// recorded token's experts for every later token. Measured without the refusal (12-21, this readback allocated per call): a CUDA capture crashes the
    /// process (0xC0000005), a WebGPU replay fails with a GPU validation error.</summary>
    public bool DispatchDependsOnData => true;

    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        // out has x's shape (last dim n_embd preserved).
        return new[] { (int[])inputs[0].Clone() };
    }

    private readonly record struct Dims(int T, int NEmbd, int NExpert, int TopK, int NFf, float Alpha, float Limit, float WScale, bool PlainSilu);

    private Dims ReadDims(OnnxOpContext ctx)
    {
        var x = ctx.Inputs[0];
        int nEmbd = x.Shape[^1];
        int T = x.ElementCount / nEmbd;
        int nExpert = ctx.GetInt("n_expert");
        int topK = ctx.GetInt("n_expert_used");
        int nFf = ctx.GetInt("n_ff");
        if (nExpert <= 0 || topK <= 0 || nFf <= 0)
            throw new InvalidOperationException($"MoE: bad attrs n_expert={nExpert} n_expert_used={topK} n_ff={nFf}.");
        if (topK > nExpert) topK = nExpert;
        return new Dims(T, nEmbd, nExpert, topK, nFf,
            ctx.GetFloat("alpha", 1.702f), ctx.GetFloat("limit", 7.0f), ctx.GetFloat("w_scale", 1.0f),
            ctx.GetString("act", "swiglu_oai") == "silu");
    }

    /// <summary>A/B: how many experts a decode step uploads ahead for the block after it (env GGUF_MOE_AHEAD, 0 = none), looked for among the
    /// <see cref="AheadDepth"/> best of that block's router on THIS block's input (GGUF_MOE_AHEAD_DEPTH).</summary>
    internal static int AheadMost = int.TryParse(Environment.GetEnvironmentVariable("GGUF_MOE_AHEAD"), out int most) ? most : 2;
    internal static int AheadDepth = int.TryParse(Environment.GetEnvironmentVariable("GGUF_MOE_AHEAD_DEPTH"), out int depth) ? depth : 12;

    // Block b's router and bias as its last run bound them (weights stay where they are for the life of the session). The block before it reads them to guess what
    // block b will pick: a residual stream changes little from one block to the next.
    private readonly Dictionary<int, (ArrayView1D<float, Stride1D.Dense> Weight, ArrayView1D<float, Stride1D.Dense>? Bias)> _routers = new();

    /// <summary>Router matmul + bias into a pool tensor [T, n_expert] (caller returns it). <paramref name="ahead"/>: a second row holds the next block's logits for
    /// this block's input (a decode step whose experts are uploaded beside its kernels).</summary>
    private Tensor BuildLogits(OnnxOpContext ctx, in Dims d, out bool ahead)
    {
        ahead = false;
        (ArrayView1D<float, Stride1D.Dense> Weight, ArrayView1D<float, Stride1D.Dense>? Bias) next = default;
        if (d.T == 1 && AheadMost > 0 && StoreOf(ctx, out int block) is { CanSendAhead: true } && ctx.QuantizedWeights?.ContainsKey(ctx.InputNames[1]) != true)
        {
            _routers[block] = (ctx.Inputs[1].Data, ctx.Inputs.Length > 2 && ctx.Inputs[2] != null ? ctx.Inputs[2].Data : null);
            ahead = _routers.TryGetValue(block + 1, out next) && next.Weight.Length == ctx.Inputs[1].Data.Length;
        }
        var logits = ctx.Pool.Rent(new[] { ahead ? 2 : d.T, d.NExpert }, "_moe_logits");
        if (ahead)
        {
            var row = logits.Data.SubView(d.NExpert, d.NExpert);
            if (!reg.FusedDequant.TryF32Row(ctx.Inputs[0].Data, next.Weight, row, d.NEmbd, d.NExpert)) ahead = false;
            else if (next.Bias is { } bias) reg.ElementWise.AddBias(row, bias, d.NExpert, d.NExpert);
        }
        // router weight is [n_expert][n_embd] (same transposed-read layout as an expert), so it's one linear.
        ExpertLinear(ctx, ctx.Inputs[0].Data, 1, d.NEmbd, d.NExpert, d.T, d.NEmbd, d.NExpert, logits.Data);
        if (ctx.Inputs.Length > 2 && ctx.Inputs[2] != null)
            reg.ElementWise.AddBias(logits.Data, ctx.Inputs[2].Data, d.T * d.NExpert, d.NExpert);
        return logits;
    }

    /// <summary>The most expert rows (one row = one token in one expert) computed before they are combined into the output; more rows run in several
    /// batches, so a long prompt does not need tokens x top-k rows of scratch at once.</summary>
    internal int BatchRows { get; init; } = 2048;

    // The router logits' readback buffer, kept between calls: a model runs this once a block, and a decode step would otherwise allocate and free one
    // for each. Replacing it is safe: its last copy was waited for.
    private MemoryBuffer1D<float, Stride1D.Dense>? _readback;

    private MemoryBuffer1D<float, Stride1D.Dense> CopyLogitsToReadback(Tensor logits, int count)
    {
        if (_readback == null || _readback.Length < count) { _readback?.Dispose(); _readback = null; _readback = reg.Accelerator.Allocate1D<float>(count); }
        _readback.View.SubView(0, count).CopyFrom(logits.Data.SubView(0, count));
        return _readback;
    }

    /// <summary>Diagnostics (GGUFFORCED trace=): called for every run with the name of the block's router, its input [rows, n_embd], still on the device and only valid during the call, and the chosen
    /// experts [rows, top k]. Null: nothing is read or copied.</summary>
    internal static Action<string, ArrayView1D<float, Stride1D.Dense>, int, int, int[]>? Trace;

    /// <summary>Called by the registry that owns this operator.</summary>
    public void Dispose() { _readback?.Dispose(); _readback = null; _plan?.Dispose(); _plan = null; }

    // Synchronous path (CPU/CUDA/OpenCL): sync GPU->CPU readback of the tiny router logits.
    public void Execute(OnnxOpContext ctx)
    {
        var d = ReadDims(ctx);
        var logits = BuildLogits(ctx, d, out bool ahead);
        var host = new float[(ahead ? 2 : d.T) * d.NExpert];
        CopyLogitsToReadback(logits, host.Length).View.SubView(0, host.Length).CopyToCPU(host);
        ctx.Pool.Return(logits);
        RunExperts(ctx, d, host);
    }

    // Async path (GraphExecutor.RunAsync, browser-safe): the router-logits readback uses CopyToHostAsync,
    // which works on WebGPU/WebGL/Wasm (sync CopyToCPU throws there). Everything else is identical.
    public async Task ExecuteAsync(OnnxOpContext ctx)
    {
        var d = ReadDims(ctx);
        var logits = BuildLogits(ctx, d, out bool ahead);
        int count = (ahead ? 2 : d.T) * d.NExpert;
        var host = await CopyLogitsToReadback(logits, count).CopyToHostAsync<float>(0, count).ConfigureAwait(false);
        ctx.Pool.Return(logits);
        RunExperts(ctx, d, host);
    }

    /// <summary>
    /// Host: top-k + softmax-over-selected for every token, then the (token, expert) pairs sorted by expert. Device: each expert runs ONCE, on all rows
    /// that picked it (a prompt's 2,048 tokens x 8 picks are ~230 expert runs a block instead of 16,384), and one kernel adds a batch's rows into the
    /// output with their weights. No readback here: the routing is on the host already.
    /// </summary>
    private void RunExperts(OnnxOpContext ctx, in Dims d, float[] logitsHost)
    {
        int T = d.T, k = d.TopK, nEmbd = d.NEmbd, nFf = d.NFf, pairs = T * k;
        var sel = new int[pairs]; var w = new float[pairs];
        for (int t = 0; t < T; t++)
        {
            TopKSoftmax(logitsHost.AsSpan(t * d.NExpert, d.NExpert), sel.AsSpan(t * k, k), w.AsSpan(t * k, k));
            // by expert, the order of the rows: a token's experts then add up in the same order however the rows are cut into batches, so neither the
            // batch size nor the expert store's slot count changes a bit of the output
            sel.AsSpan(t * k, k).Sort(w.AsSpan(t * k, k));
        }

        Trace?.Invoke(ctx.InputNames[1], ctx.Inputs[0].Data, T, nEmbd, sel);
        if (T == 1 && RunOneToken(ctx, d, sel, w, logitsHost.AsSpan(d.NExpert))) return;
        reg.ElementWise.Fill(ctx.Outputs[0].Data, T * nEmbd, 0f);

        // expert e's rows are first[e] .. first[e + 1], in token order
        var first = new int[d.NExpert + 1];
        foreach (int e in sel) first[e + 1]++;
        for (int e = 0; e < d.NExpert; e++) first[e + 1] += first[e];

        // Experts that are not all on the device: a batch may need at most as many of them as the store has slots.
        var store = StoreOf(ctx, out int block);
        if (block == 0) store!.NextToken(T);
        int maxExperts = store?.Slots ?? d.NExpert;

        // batches of whole experts (an expert has at most T rows, so it always fits)
        int maxRows = Math.Max(T, Math.Min(pairs, BatchRows)), batchRows = 0;
        var batches = new List<(int From, int To)>();       // expert ranges
        for (int from = 0; from < d.NExpert;)
        {
            int to = from + 1, picked = first[to] > first[from] ? 1 : 0;
            while (to < d.NExpert && first[to + 1] - first[from] <= maxRows)
            {
                if (first[to + 1] > first[to] && ++picked > maxExperts) break;
                to++;
            }
            int rows = first[to] - first[from];
            if (rows > 0) { batches.Add((from, to)); batchRows = Math.Max(batchRows, rows); }
            from = to;
        }

        // the device's copy of the plan: the token of every row (the gather), then for each batch its lists by token (MoEKernels.CombineRows)
        var plan = new float[pairs + batches.Count * (T + 1) + 2 * pairs];
        var rowOf = new int[pairs];
        var next = (int[])first.Clone();
        for (int i = 0; i < pairs; i++) { int r = next[sel[i]]++; rowOf[i] = r; plan[r] = i / k; }
        var lists = new (int Starts, int Rows, int Weights)[batches.Count];
        int at = pairs;
        for (int b = 0; b < batches.Count; b++)
        {
            int row0 = first[batches[b].From], rows = first[batches[b].To] - row0, count = 0;
            lists[b] = (at, at + T + 1, at + T + 1 + rows);
            for (int t = 0; t < T; t++)
            {
                plan[lists[b].Starts + t] = count;
                for (int i = t * k; i < (t + 1) * k; i++)
                {
                    int r = rowOf[i] - row0;
                    if (r < 0 || r >= rows) continue;       // this pick runs in another batch
                    plan[lists[b].Rows + count] = r; plan[lists[b].Weights + count] = w[i] * d.WScale; count++;
                }
            }
            plan[lists[b].Starts + T] = count;
            at = lists[b].Weights + rows;
        }

        var pool = ctx.Pool;
        var x = ctx.Inputs[0].Data; var output = ctx.Outputs[0].Data;
        var resident = store != null ? new int[Math.Min(maxExperts, d.NExpert)] : Array.Empty<int>();
        // a prompt: the store learns at once what the block needs, and the batches take it in order
        bool walk = false; int taken = 0;
        if (store != null && T > 1)
        {
            var needed = new int[d.NExpert]; var uses = new int[d.NExpert]; int n = 0;
            for (int e = 0; e < d.NExpert; e++) if (first[e + 1] > first[e]) { needed[n] = e; uses[n++] = first[e + 1] - first[e]; }
            walk = store.BeginPrompt(block, needed.AsSpan(0, n), uses.AsSpan(0, n), T);
        }
        var planBuf = pool.Rent(new[] { plan.Length }, "_moe_plan");
        var xRows = T == 1 ? null : pool.Rent(new[] { batchRows, nEmbd }, "_moe_x");      // one token: every expert reads the same row, x itself
        var gate = pool.Rent(new[] { batchRows, nFf }, "_moe_gate");
        var up = pool.Rent(new[] { batchRows, nFf }, "_moe_up");
        var act = pool.Rent(new[] { batchRows, nFf }, "_moe_act");
        var down = pool.Rent(new[] { batchRows, nEmbd }, "_moe_down");
        // the grouped products: every batch's tiles (an expert's rows, at most tileRows of them), all batches after one another in one buffer
        int tileRows = ExpertRowTiles(ctx, d, store, out var gateType, out var upType, out var downType);
        int tilesAt = 0;
        if (tileRows > 0)
        {
            LastRoute = "expert-rows";
            int all = 0;
            for (int e = 0; e < d.NExpert; e++) all += (first[e + 1] - first[e] + tileRows - 1) / tileRows;
            GrowPlan(all * FusedDequantMatMul.ExpertTileInts);
        }
        else LastRoute = "per-expert";
        try
        {
            var planView = planBuf.Data.SubView(0, plan.Length);
            planView.CopyFromCPU(plan);
            for (int b = 0; b < batches.Count; b++)
            {
                var (from, to) = batches[b];
                int row0 = first[from], rows = first[to] - row0;
                if (store != null)
                {
                    int n = 0;
                    for (int e = from; e < to; e++) if (first[e + 1] > first[e]) resident[n++] = e;
                    if (walk) store.PromptBatch(taken += n); else store.EnsureResident(block, resident.AsSpan(0, n));
                }
                if (xRows != null) reg.Gather.GatherAxis0Float(x, planView.SubView(row0, rows), xRows.Data, rows, nEmbd, T);
                ArrayView1D<int, Stride1D.Dense> tilePlan = default;
                int tiles = 0;
                if (tileRows > 0)
                {
                    tiles = WriteTiles(ctx, d, store, first, from, to, tileRows, tilesAt);
                    int at0 = tilesAt * FusedDequantMatMul.ExpertTileInts, ints = tiles * FusedDequantMatMul.ExpertTileInts;
                    tilePlan = _plan!.View.SubView(at0, ints);
                    tilePlan.BaseView.CopyFromCPUUnsafeAsync(ref _planHost[at0], ints);       // see _plan: this part is not written again before it ran
                    tilesAt += tiles;
                    reg.FusedDequant.ForwardExpertRows(xRows!.Data, ExpertBytes(ctx, store, 3), gate.Data, tilePlan, 0, tiles, nEmbd, nFf, gateType);
                    reg.FusedDequant.ForwardExpertRows(xRows.Data, ExpertBytes(ctx, store, 5), up.Data, tilePlan, 1, tiles, nEmbd, nFf, upType);
                }
                for (int e = from; e < to; e++)
                {
                    int r = first[e] - row0, m = first[e + 1] - first[e];
                    if (m == 0) continue;
                    var xe = xRows == null ? x.SubView(0, nEmbd) : xRows.Data.SubView((long)r * nEmbd, (long)m * nEmbd);
                    var g = gate.Data.SubView((long)r * nFf, (long)m * nFf); var u = up.Data.SubView((long)r * nFf, (long)m * nFf);
                    if (tiles == 0) ExpertLinear(ctx, xe, 3, nEmbd, nFf, m, nEmbd, nFf, g, e);
                    AddExpertBias(ctx, 4, e, nFf, g, m);
                    if (tiles == 0) ExpertLinear(ctx, xe, 5, nEmbd, nFf, m, nEmbd, nFf, u, e);
                    AddExpertBias(ctx, 6, e, nFf, u, m);
                }
                // act "silu" (Qwen MoE: llama.cpp LLM_FFN_SILU): silu(gate) * up. Default: gpt-oss SwiGLU-OAI.
                if (d.PlainSilu) reg.Activations.SwiGLU(gate.Data, up.Data, act.Data, rows * nFf);
                else reg.MoE.SwiGluOai(gate.Data, up.Data, act.Data, rows * nFf, d.Alpha, d.Limit);
                if (tiles > 0) reg.FusedDequant.ForwardExpertRows(act.Data, ExpertBytes(ctx, store, 7), down.Data, tilePlan, 2, tiles, nFf, nEmbd, downType);
                for (int e = from; e < to; e++)
                {
                    int r = first[e] - row0, m = first[e + 1] - first[e];
                    if (m == 0) continue;
                    var y = down.Data.SubView((long)r * nEmbd, (long)m * nEmbd);
                    if (tiles == 0) ExpertLinear(ctx, act.Data.SubView((long)r * nFf, (long)m * nFf), 7, nFf, nEmbd, m, nFf, nEmbd, y, e);
                    AddExpertBias(ctx, 8, e, nEmbd, y, m);
                }
                reg.MoE.CombineRows(planView, down.Data, output, T, nEmbd, lists[b].Starts, lists[b].Rows, lists[b].Weights);
            }
            if (walk) store!.EndPrompt();
        }
        finally
        {
            pool.Return(planBuf); if (xRows != null) pool.Return(xRows);
            pool.Return(gate); pool.Return(up); pool.Return(act); pool.Return(down);
        }
    }

    /// <summary>The bytes of expert input <paramref name="input"/>: the store's pool, or the whole resident tensor.</summary>
    private static ArrayView1D<byte, Stride1D.Dense> ExpertBytes(OnnxOpContext ctx, ExpertStore? store, int input) => store != null ? store.Pool : ctx.QuantizedWeights![ctx.InputNames[input]];

    /// <summary>
    /// The rows a tile of FusedDequantMatMul.ForwardExpertRows holds when all three expert tensors can go through it (all quantized, all in the store or all
    /// resident, experts starting at whole plan units); 0: every expert is multiplied on its own (one token too: its experts share the row x).
    /// </summary>
    private int ExpertRowTiles(OnnxOpContext ctx, in Dims d, ExpertStore? store, out GGMLType gate, out GGMLType up, out GGMLType down)
    {
        up = down = default;
        if (!ExpertType(ctx, 3, out gate) || !ExpertType(ctx, 5, out up) || !ExpertType(ctx, 7, out down) || d.T == 1) return 0;
        foreach (int input in ExpertStore.ExpertInputs)
        {
            string name = ctx.InputNames[input];
            if (store != null ? !store.Contains(name) : reg.Experts?.Contains(name) == true || !Aligned16(ctx.QuantizedWeights![name])) return 0;
        }
        long elements = (long)d.NEmbd * d.NFf;
        if (GGMLTypes.TypeSize(gate, elements) % FusedDequantMatMul.ExpertUnit != 0 || GGMLTypes.TypeSize(up, elements) % FusedDequantMatMul.ExpertUnit != 0
            || GGMLTypes.TypeSize(down, elements) % FusedDequantMatMul.ExpertUnit != 0) return 0;
        var mm = reg.FusedDequant;
        return Math.Min(mm.ExpertTileRows(gate, d.NEmbd), Math.Min(mm.ExpertTileRows(up, d.NEmbd), mm.ExpertTileRows(down, d.NFf)));
    }

    /// <summary>Writes the tiles of experts [<paramref name="from"/>, <paramref name="to"/>) into the host plan from tile <paramref name="at"/> on; their number.</summary>
    private int WriteTiles(OnnxOpContext ctx, in Dims d, ExpertStore? store, int[] first, int from, int to, int tileRows, int at)
    {
        Span<long> step = stackalloc long[3]; Span<int> pos = stackalloc int[3];
        for (int i = 0; i < 3; i++) { ExpertType(ctx, ExpertStore.ExpertInputs[i], out var type); step[i] = GGMLTypes.TypeSize(type, (long)d.NEmbd * d.NFf); }
        int tiles = 0, row0 = first[from];
        for (int e = from; e < to; e++)
        {
            if (first[e + 1] == first[e]) continue;
            for (int i = 0; i < 3; i++)
                pos[i] = checked((int)((store != null ? store.OffsetOf(ctx.InputNames[ExpertStore.ExpertInputs[i]], e) : e * step[i]) / FusedDequantMatMul.ExpertUnit));
            for (int row = first[e]; row < first[e + 1]; row += tileRows, tiles++)
            {
                var tile = _planHost.AsSpan((at + tiles) * FusedDequantMatMul.ExpertTileInts, FusedDequantMatMul.ExpertTileInts);
                pos.CopyTo(tile);
                tile[3] = row - row0; tile[4] = Math.Min(tileRows, first[e + 1] - row);
            }
        }
        return tiles;
    }

    /// <summary>The store that holds this node's experts and the node's block in it; null (block -1) when they are all on the device.</summary>
    private ExpertStore? StoreOf(OnnxOpContext ctx, out int block)
    {
        block = -1;
        if (reg.Experts is { } store)
            foreach (int input in ExpertStore.ExpertInputs)
                if (store.TryGetBlock(ctx.InputNames[input], out block)) return store;
        return null;
    }

    // One token's plan (FusedDequantMatMul.ExpertsGateUp), or a prompt's tiles (ForwardExpertRows), kept between calls. The upload is queued, not waited for, so the host array must not change
    // until it ran: it is written only after the router readback, which waits for everything queued before it - the previous block's upload too.
    private MemoryBuffer1D<int, Stride1D.Dense>? _plan;
    private int[] _planHost = Array.Empty<int>();
    private void GrowPlan(int ints)
    {
        if (_planHost.Length >= ints) return;
        _plan?.Dispose(); _plan = null;
        _plan = reg.Accelerator.Allocate1D<int>(ints); _planHost = GC.AllocateArray<int>(ints, pinned: true);
    }

    private static readonly int[] ExpertBiases = { 4, 6, 8 };

    /// <summary>How the last token's experts ran: "one-launch" (<see cref="FusedDequantMatMul.ExpertsGateUp"/>) or "per-expert". Tests check their route was taken.</summary>
    internal string LastRoute { get; private set; } = "";

    /// <summary>
    /// A decode step: all picked experts in two launches, when the three expert tensors are of types <see cref="FusedDequantMatMul.SupportsExperts"/> takes
    /// and have no biases. False: nothing was run, the caller takes the general path.
    /// </summary>
    /// <param name="nextLogits">The next block's router on this block's input (<see cref="BuildLogits"/>), or empty.</param>
    private bool RunOneToken(OnnxOpContext ctx, in Dims d, int[] sel, float[] w, ReadOnlySpan<float> nextLogits)
    {
        LastRoute = "per-expert";
        int E = d.TopK, nEmbd = d.NEmbd, nFf = d.NFf;
        foreach (int bias in ExpertBiases) if (bias < ctx.Inputs.Length && ctx.Inputs[bias] != null) return false;
        if (!ExpertType(ctx, 3, out var type) || !ExpertType(ctx, 5, out var upType) || !ExpertType(ctx, 7, out var downType) || upType != type
            || !reg.FusedDequant.SupportsExperts(type, downType, nEmbd, nFf)) return false;
        var x = ctx.Inputs[0].Data;
        if (!Aligned16(x)) return false;

        var store = StoreOf(ctx, out int block);
        // gate, up and down: the view a kernel binds and the bytes from one expert to the next (in the store every expert has its own place)
        ArrayView1D<byte, Stride1D.Dense> gate, up, down;
        long gateStep = GGMLTypes.TypeSize(type, (long)nEmbd * nFf), downStep = GGMLTypes.TypeSize(downType, (long)nEmbd * nFf);
        if (store != null)
        {
            foreach (int input in ExpertStore.ExpertInputs) if (!store.Contains(ctx.InputNames[input])) return false;      // one of the three resident: general path
            gate = up = down = store.Pool;
        }
        else
        {
            gate = ctx.QuantizedWeights![ctx.InputNames[3]]; up = ctx.QuantizedWeights[ctx.InputNames[5]]; down = ctx.QuantizedWeights[ctx.InputNames[7]];
            if (gateStep % FusedDequantMatMul.ExpertUnit != 0 || downStep % FusedDequantMatMul.ExpertUnit != 0 || !Aligned16(up) || !Aligned16(down)) return false;
        }
        if (!Aligned16(gate)) return false;

        bool beside = false; ReadOnlySpan<bool> missed = default;
        if (store != null)
        {
            if (block == 0) store.NextToken();
            beside = store.TryAdmitBeside(block, sel, ctx.InputNames[7], out missed);
        }
        // Experts still on their way: gate and up run first for the ones that are there, then for the others, which have the rows of act behind them. Each of the two
        // launches has a plan of its own (gate, up) behind the full one. Down is one launch in the order of sel, so the sum has the same bits either way.
        int here = E, full = E * FusedDequantMatMul.ExpertPlanInts, n = full;
        if (beside) { n += 2 * E; foreach (bool m in missed) if (m) here--; }
        int late = E - here, nextHere = 0, nextLate = here;
        GrowPlan(full + 2 * E);
        for (int i = 0; i < E; i++)
        {
            long At(int input, long step) => (store != null ? store.OffsetOf(ctx.InputNames[input], sel[i]) : sel[i] * step) / FusedDequantMatMul.ExpertUnit;
            _planHost[i] = checked((int)At(3, gateStep)); _planHost[E + i] = checked((int)At(5, gateStep)); _planHost[2 * E + i] = checked((int)At(7, downStep));
            _planHost[3 * E + i] = BitConverter.SingleToInt32Bits(w[i] * d.WScale);
            int row = !beside ? i : missed[i] ? nextLate++ : nextHere++;
            _planHost[4 * E + i] = row;
            if (!beside) continue;
            int own = row < here ? full + row : full + 2 * here + (row - here), count = row < here ? here : late;
            _planHost[own] = _planHost[i]; _planHost[own + count] = _planHost[E + i];
        }
        var plan = _plan!.View.SubView(0, full);
        _plan.View.SubView(0, n).BaseView.CopyFromCPUUnsafeAsync(ref _planHost[0], n);

        var act = ctx.Pool.Rent(new[] { E, nFf }, "_moe_act");
        try
        {
            if (beside)
            {
                if (here > 0) reg.FusedDequant.ExpertsGateUp(x, gate, null, _plan.View.SubView(full, 2 * here), act.Data, here, nEmbd, nFf, type, d.PlainSilu, d.Alpha, d.Limit);
                store!.JoinFirstPart();
                reg.FusedDequant.ExpertsGateUp(x, gate, null, _plan.View.SubView(full + 2 * here, 2 * late), act.Data.SubView((long)here * nFf, (long)late * nFf), late, nEmbd, nFf, type, d.PlainSilu, d.Alpha, d.Limit);
                store.JoinLastPart();
            }
            else reg.FusedDequant.ExpertsGateUp(x, gate, store != null ? null : up, plan, act.Data, E, nEmbd, nFf, type, d.PlainSilu, d.Alpha, d.Limit);
            reg.FusedDequant.ExpertsDown(act.Data, down, plan, ctx.Outputs[0].Data, E, nFf, nEmbd, downType);
        }
        finally { ctx.Pool.Return(act); }
        if (store != null && nextLogits.Length == d.NExpert)
        {
            Span<int> best = stackalloc int[Math.Clamp(AheadDepth, 1, d.NExpert)]; Span<float> weight = stackalloc float[best.Length];
            TopKSoftmax(nextLogits, best, weight);
            store.SendAhead(block + 1, best, AheadMost);
        }
        LastRoute = "one-launch";
        return true;
    }

    private static bool Aligned16<T>(ArrayView1D<T, Stride1D.Dense> view) where T : unmanaged => (((IContiguousArrayView)view.BaseView).IndexInBytes & 15) == 0;

    /// <summary>The GGML type of expert input <paramref name="input"/>; false when it is not quantized.</summary>
    private bool ExpertType(OnnxOpContext ctx, int input, out GGMLType type)
    {
        type = default;
        if (input >= ctx.InputNames.Length) return false;
        string name = ctx.InputNames[input];
        if (reg.Experts?.Contains(name) != true && ctx.QuantizedWeights?.ContainsKey(name) != true) return false;
        var types = reg.QuantizedWeightTypes ?? ctx.Registry?.QuantizedWeightTypes;
        return types != null && types.TryGetValue(name, out type);
    }

    /// <summary>The sel.Length largest logits, largest first (equal ones: the lower index first), then the softmax over them. One pass over the logits: this
    /// runs for every token of a prompt in every block.</summary>
    private static void TopKSoftmax(ReadOnlySpan<float> logits, Span<int> sel, Span<float> w)
    {
        int k = sel.Length, n = 0;
        for (int j = 0; j < logits.Length; j++)
        {
            float v = logits[j];
            if (float.IsNaN(v)) throw new InvalidOperationException($"MoE: the router's logit for expert {j} is NaN.");
            if (n == k && !(v > w[k - 1])) continue;
            int at = n < k ? n++ : k - 1;
            for (; at > 0 && v > w[at - 1]; at--) { w[at] = w[at - 1]; sel[at] = sel[at - 1]; }
            w[at] = v; sel[at] = j;
        }
        float m = w[0], sum = 0f;
        for (int i = 0; i < k; i++) { w[i] = MathF.Exp(w[i] - m); sum += w[i]; }
        float inv = 1f / sum;
        for (int i = 0; i < k; i++) w[i] *= inv;
    }

    /// <summary>
    /// out[M,N] = A[M,K] · W^T where W is the expert <paramref name="inputIdx"/>'s slice stored [N rows][K]
    /// (ggml ne1 rows of ne0). expertIdx selects the slice within a 3D expert tensor (-1 = whole tensor, for
    /// the 2D router). Quantized experts go through FusedDequantMatMul (reads [N][K] natively), and so does one row
    /// times an fp32 slice; several rows transpose the fp32 slice to [K,N] and use the plain matmul.
    /// </summary>
    private void ExpertLinear(OnnxOpContext ctx, ArrayView1D<float, Stride1D.Dense> a,
        int inputIdx, int K, int N, int M, int kCheck, int nCheck,
        ArrayView1D<float, Stride1D.Dense> outView, int expertIdx = -1)
    {
        string? name = inputIdx < ctx.InputNames.Length ? ctx.InputNames[inputIdx] : null;
        long perExpertElems = (long)K * N;

        ArrayView1D<byte, Stride1D.Dense> qAll = default;
        bool stored = expertIdx >= 0 && name != null && reg.Experts?.Contains(name) == true;
        if (stored || (name != null && ctx.QuantizedWeights != null && ctx.QuantizedWeights.TryGetValue(name, out qAll)))
        {
            // The operator's OWN registry holds the types (as MatMul / Gather read them). ctx.Registry is only set on
            // some executors: a decode-step executor (RunDecodeStepAsync, a shape recompile) left it null, so every MoE
            // model threw here on its first decode step while its prefill ran (found with qwen4exp-tiny, 2026-12-21).
            var types = reg.QuantizedWeightTypes ?? ctx.Registry?.QuantizedWeightTypes;
            var qType = types != null && types.TryGetValue(name!, out var qt) ? qt
                : throw new InvalidOperationException($"MoE: quantized expert '{name}' has no GGMLType registered.");
            long bytesPerExpert = GGMLTypes.TypeSize(qType, perExpertElems);
            var qView = stored ? reg.Experts!.View(name!, expertIdx) : expertIdx < 0 ? qAll : qAll.SubView(expertIdx * bytesPerExpert, bytesPerExpert);
            reg.FusedDequant.Forward(a, qView, outView, M, K, N, qType);
            return;
        }

        // fp32 weight slice: [N rows][K] row-major. One row of input reads it as it is; several transpose it to [K, N] for the plain matmul.
        var wT = ctx.Inputs[inputIdx];
        var slice = expertIdx < 0 ? wT.Data : wT.Data.SubView(expertIdx * perExpertElems, perExpertElems);
        if (M == 1 && reg.FusedDequant.TryF32Row(a, slice, outView, K, N)) return;
        var bT = ctx.Pool.Rent(new[] { K, N }, "_moe_wT");
        reg.Transpose.Transpose(slice, bT.Data, new[] { N, K }, new[] { 1, 0 });
        reg.MatMul.MatMul(a, bT.Data, outView, M, K, N);
        ctx.Pool.Return(bT);
    }

    /// <summary>data[rows,len] += expert <paramref name="expertIdx"/>'s bias slice (input <paramref name="inputIdx"/>,
    /// stored [len, n_expert] -> slice of length len at expertIdx*len) on every row. Skips when the bias input is absent.</summary>
    private void AddExpertBias(OnnxOpContext ctx, int inputIdx, int expertIdx, int len,
        ArrayView1D<float, Stride1D.Dense> data, int rows)
    {
        if (inputIdx >= ctx.Inputs.Length || ctx.Inputs[inputIdx] == null) return;
        var bias = ctx.Inputs[inputIdx].Data.SubView((long)expertIdx * len, len);
        reg.ElementWise.AddBias(data, bias, rows * len, len);
    }
}
