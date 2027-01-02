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
///     (3 and 5 may name one tensor [n_embd, 2 * n_ff, n_expert] that holds an expert's gate and up matrix behind one another: ffn_gate_up_exps)
///   7 ffn_down_exps [n_ff, n_embd, n_expert]        fp32 or quantized
///   8 ffn_down_exps.bias [n_embd, n_expert]         fp32
///   9 what the router reads [T, n_embd]              fp32 (Gemma 4; none: x)
///  10 exp_probs_b.bias [n_expert]                    fp32: added to an expert's probability for the choice, not for its weight (LFM2-MoE)
///  11 ffn_down_exps.scale [n_expert]                 fp32: times an expert's output (Gemma 4)
///  12 ffn_gate_up_exps.scale [n_expert]              fp32: times an expert's gate and up products, before the activation (Inkling 2)
/// Attributes: n_expert, n_expert_used (top-k), n_ff (expert hidden), alpha=1.702, limit=7.0, w_scale=1, groups and groups_used (the experts come from the best groups of them: <see cref="ExpertRouter.Route"/>),
/// act ("swiglu_oai" default; "silu" = plain silu(gate)*up, the Qwen MoE; "gelu" = gelu(gate)*up in the tanh form, Gemma; "situ" = <see cref="ExpertActivation.Situ"/> with alpha and limit; "relu" = relu(gate)*up; with gateless = 1 the experts have no gate, down(relu(up(x))^2), and inputs 3 and 5 both name the up matrices; "gelu_up", also with gateless = 1: down(gelu(up(x))), the exact form), share_of_all, sigmoid, any_sum (<see cref="ExpertScoring"/>). Every bias input is optional ("" = none).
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
    /// process (0xC0000005), a WebGPU replay fails with a GPU validation error. Not when the device chooses and the step runs ahead (<see cref="ExpertRouting.Ahead"/>): then every token has the same
    /// launches with the same bindings, or the step throws.</summary>
    public bool DispatchDependsOnData => reg.Routing is not { Ahead: true };

    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        // out has x's shape (last dim n_embd preserved).
        return new[] { (int[])inputs[0].Clone() };
    }

    private readonly record struct Dims(int T, int NEmbd, int NExpert, int TopK, int NFf, float Alpha, float Limit, float WScale, ExpertActivation Act, ExpertScoring Scoring, int Groups, int GroupsUsed);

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
        int groups = ctx.GetInt("groups", 0), groupsUsed = ctx.GetInt("groups_used", 0);
        if (!ExpertRouter.GroupsFit(nExpert, topK, groups, groupsUsed)) throw new InvalidOperationException($"MoE: {topK} of {nExpert} experts from the {groupsUsed} best of {groups} groups.");
        string act = ctx.GetString("act", "swiglu_oai");
        var activation = act switch { "swiglu_oai" => ExpertActivation.SwiGluOai, "silu" => ExpertActivation.Silu, "gelu" => ExpertActivation.Gelu, "situ" => ExpertActivation.Situ, "relu" => ExpertActivation.Relu, "gelu_up" => ExpertActivation.GeluUp, _ => throw new NotSupportedException($"MoE: act \"{act}\"") };
        if (activation == ExpertActivation.GeluUp && !Gateless(ctx)) throw new InvalidOperationException("MoE: act gelu_up is for experts without a gate");
        if (Gateless(ctx) && (activation is not (ExpertActivation.Relu or ExpertActivation.GeluUp) || ctx.InputNames[3] != ctx.InputNames[5])) throw new InvalidOperationException("MoE: experts without a gate have relu(up)^2 or gelu(up) and their up matrices at inputs 3 and 5");
        return new Dims(T, nEmbd, nExpert, topK, nFf,
            ctx.GetFloat("alpha", 1.702f), ctx.GetFloat("limit", 7.0f), ctx.GetFloat("w_scale", 1.0f),
            activation, (ctx.GetInt("share_of_all", 0) != 0 ? ExpertScoring.ShareOfAll : 0) | (ctx.GetInt("sigmoid", 0) != 0 ? ExpertScoring.Sigmoid : 0) | (ctx.GetInt("any_sum", 0) != 0 ? ExpertScoring.AnySum : 0)
            | (Given(ctx, 10) != null ? ExpertScoring.Biased : 0), groups, groupsUsed);
    }

    private static Tensor? Given(OnnxOpContext ctx, int input) => input < ctx.Inputs.Length ? ctx.Inputs[input] : null;

    // Of every router whose experts have numbers of their own: <see cref="ExpertRouter.NumbersOfExpert"/> for each expert. They are weights: read once.
    private readonly Dictionary<string, float[]> _ofExpert = new();

    /// <summary>For each expert its bias for the choice, the factor of its output and the factor of its gate and up products, one after the other; null when the node has none of them.</summary>
    private async Task<float[]?> OfExpertAsync(OnnxOpContext ctx, int experts, bool canWait)
    {
        const int Numbers = ExpertRouter.NumbersOfExpert; if (Given(ctx, 10) == null && Given(ctx, 11) == null && Given(ctx, 12) == null) return null;
        if (_ofExpert.TryGetValue(ctx.InputNames[1], out var known)) return known;
        var all = new float[Numbers * experts]; for (int e = 0; e < experts; e++) all[Numbers * e + 1] = all[Numbers * e + 2] = 1f;
        for (int part = 0; part < Numbers; part++)
        {
            if (Given(ctx, 10 + part) is not { } own) continue;
            if (own.ElementCount != experts) throw new InvalidOperationException($"MoE: {own.ElementCount} numbers for {experts} experts ({ctx.InputNames[10 + part]})");
            var values = new float[experts];
            if (canWait) values = await own.Data.SubView(0, experts).CopyToHostAsync().ConfigureAwait(false); else own.Data.SubView(0, experts).CopyToCPU(values);
            for (int e = 0; e < experts; e++) all[Numbers * e + part] = values[e];
        }
        return _ofExpert[ctx.InputNames[1]] = all;
    }

    /// <summary>Router matmul + bias into a pool tensor [T, n_expert] (caller returns it).</summary>
    private Tensor BuildLogits(OnnxOpContext ctx, in Dims d)
    {
        var logits = ctx.Pool.Rent(new[] { d.T, d.NExpert }, "_moe_logits");
        // router weight is [n_expert][n_embd] (same transposed-read layout as an expert), so it's one linear. What it reads may be wider than what the experts do.
        var read = Given(ctx, 9) ?? ctx.Inputs[0]; int width = read.Shape[^1];
        ExpertLinear(ctx, read.Data, 1, width, d.NExpert, d.T, width, d.NExpert, logits.Data);
        if (ctx.Inputs.Length > 2 && ctx.Inputs[2] != null)
            reg.ElementWise.AddBias(logits.Data, ctx.Inputs[2].Data, d.T * d.NExpert, d.NExpert);
        return logits;
    }

    /// <summary>The most expert rows (one row = one token in one expert) computed before they are combined into the output; more rows run in several
    /// batches, so a long prompt does not need tokens x top-k rows of scratch at once.</summary>
    internal int BatchRows { get; init; } = 2048;
    // the batches of a short prompt's experts that are on their way (ExpertStore.HereFirst): each is computed while the next one arrives
    private const int LateBatches = 3;

    // The router logits' readback buffer, kept between calls: a model runs this once a block, and a decode step would otherwise allocate and free one
    // for each. Replacing it is safe: its last copy was waited for.
    private MemoryBuffer1D<float, Stride1D.Dense>? _readback;
    // CUDA, a written token: the scores straight into page-locked memory
    private QueuedRead<float>? _queuedRead; private int _queuedFor;
    /// <summary>A/B: <see cref="_queuedRead"/>.</summary>
    internal static bool ReadQueued = Environment.GetEnvironmentVariable("GGUF_MOE_READ_QUEUED") != "0";

    private MemoryBuffer1D<float, Stride1D.Dense> CopyLogitsToReadback(Tensor logits, int count)
    {
        if (_readback == null || _readback.Length < count) { _readback?.Dispose(); _readback = null; _readback = reg.Accelerator.Allocate1D<float>(count); }
        _readback.View.SubView(0, count).CopyFrom(logits.Data.SubView(0, count));
        return _readback;
    }

    /// <summary>Diagnostics (GGUFFORCED trace=): called for every run with the name of the block's router, its input [rows, n_embd], still on the device and only valid during the call, and the chosen
    /// experts [rows, top k]. Null: nothing is read or copied.</summary>
    internal static Action<string, ArrayView1D<float, Stride1D.Dense>, int, int, int[]>? Trace;
    /// <summary>Diagnostics (GGUFFORCED trace= scores=): with every call of <see cref="Trace"/>, the router's name and its scores [rows, experts].</summary>
    internal static Action<string, float[]>? TraceScores;

    /// <summary>Called by the registry that owns this operator.</summary>
    public void Dispose() { _readback?.Dispose(); _readback = null; _queuedRead?.Dispose(); _queuedRead = null; _plan?.Dispose(); _plan = null; }

    // Synchronous path (CPU/CUDA/OpenCL): sync GPU->CPU readback of the tiny router logits.
    public void Execute(OnnxOpContext ctx)
    {
        if (reg.Experts?.FromFile == true) throw new NotSupportedException("MoE: the experts are read from the model's file when they are needed, which only an asynchronous run can wait for (RunAsync)");
        var d = ReadDims(ctx);
        var logits = BuildLogits(ctx, d);
        var host = new float[d.T * d.NExpert];
        CopyLogitsToReadback(logits, host.Length).View.SubView(0, host.Length).CopyToCPU(host);
        ctx.Pool.Return(logits);
        RunExpertsAsync(ctx, d, host, OfExpertAsync(ctx, d.NExpert, false).GetAwaiter().GetResult()).GetAwaiter().GetResult();                     // waits for nothing but experts in the file, so it is done when it returns
    }

    // Async path (GraphExecutor.RunAsync, browser-safe): the router-logits readback uses CopyToHostAsync,
    // which works on WebGPU/WebGL/Wasm (sync CopyToCPU throws there). Everything else is identical.
    public async Task ExecuteAsync(OnnxOpContext ctx)
    {
        var d = ReadDims(ctx);
        var ofExpert = await OfExpertAsync(ctx, d.NExpert, true).ConfigureAwait(false);
        var logits = BuildLogits(ctx, d);
        if (await RunRoutedAsync(ctx, d, logits, ofExpert).ConfigureAwait(false)) return;
        if (await ChosenOnDeviceAsync(ctx, d, logits, ofExpert).ConfigureAwait(false) is { } chosen)
        {
            ctx.Pool.Return(logits);
            await RunExpertsAsync(ctx, d, Array.Empty<float>(), ofExpert, chosen).ConfigureAwait(false);
            return;
        }
        int count = d.T * d.NExpert; float[] host;
        if (ReadQueued && d.T <= FewTokens && reg.Accelerator is global::ILGPU.Runtime.Cuda.CudaAccelerator cuda)
        {
            if (_queuedRead == null || _queuedFor < count) { _queuedRead?.Dispose(); _queuedRead = null; _queuedRead = new QueuedRead<float>(cuda, _queuedFor = Math.Max(count, FewTokens * d.NExpert)); }
            ExpertStore.Mark?.Invoke("read", -1); host = _queuedRead.All(logits.Data.SubView(0, count));
        }
        else
        {
            var read = CopyLogitsToReadback(logits, count); ExpertStore.Mark?.Invoke("read", -1);
            host = await read.CopyToHostAsync<float>(0, count).ConfigureAwait(false);
        }
        Graph.CardMarks.Here(reg.Accelerator, "MoE: the router's result is on the host");
        ExpertStore.Mark?.Invoke("routed", -1);
        ctx.Pool.Return(logits);
        await RunExpertsAsync(ctx, d, host, ofExpert).ConfigureAwait(false);
    }

    /// <summary>
    /// Host: top-k + softmax-over-selected for every token, then the (token, expert) pairs sorted by expert. Device: each expert runs ONCE, on all rows
    /// that picked it (a prompt's 2,048 tokens x 8 picks are ~230 expert runs a block instead of 16,384), and one kernel adds a batch's rows into the
    /// output with their weights. No readback here: the routing is on the host already. It waits only for experts that are read from the model's file.
    /// </summary>
    private async Task RunExpertsAsync(OnnxOpContext ctx, Dims d, float[] logitsHost, float[]? ofExpert, (int[] Experts, float[] Weights)? chosen = null)
    {
        int T = d.T, k = d.TopK, nEmbd = d.NEmbd, nFf = d.NFf, pairs = T * k;
        var (sel, w) = chosen ?? (new int[pairs], new float[pairs]);
        for (int t = 0; t < T && chosen == null; t++)
        {
            Choose(logitsHost.AsSpan(t * d.NExpert, d.NExpert), sel.AsSpan(t * k, k), w.AsSpan(t * k, k), d.Scoring, ofExpert, d.Groups, d.GroupsUsed);
            // by expert, the order of the rows: a token's experts then add up in the same order however the rows are cut into batches, so neither the
            // batch size nor the expert store's slot count changes a bit of the output
            sel.AsSpan(t * k, k).Sort(w.AsSpan(t * k, k));
        }

        Trace?.Invoke(ctx.InputNames[1], ctx.Inputs[0].Data, T, nEmbd, sel); TraceScores?.Invoke(ctx.InputNames[1], logitsHost);
        if (T <= FewTokens && await RunFewTokensAsync(ctx, d, sel, w, ofExpert).ConfigureAwait(false)) return;
        reg.ElementWise.Fill(ctx.Outputs[0].Data, T * nEmbd, 0f);

        // Experts that are not all on the device: a batch may need at most as many of them as the store has slots.
        var store = StoreOf(ctx, out int block);
        if (block == 0) store!.NextToken(T);
        int maxExperts = store?.SlotsFor(block) ?? d.NExpert;

        // The experts in the order they run, ids[p], and place[] the other way round: by number, or first those the device has while the others are on their way (ExpertStore.HereFirst). Everything below counts in places.
        int[] ids = Enumerable.Range(0, d.NExpert).ToArray(), place = ids; int here = 0;
        if (T > 1 && pairs <= BatchRows && store?.HereFirst(block, sel, ids) is > 0 and int found) { here = found; place = new int[d.NExpert]; for (int p = 0; p < ids.Length; p++) place[ids[p]] = p; }
        bool together = here > 0;       // the rows of all batches stay until the end and are added up by expert number then: the same bits in whatever order they ran

        // the rows of the expert at place e are first[e] .. first[e + 1], in token order
        var first = new int[d.NExpert + 1];
        foreach (int e in sel) first[place[e] + 1]++;
        for (int e = 0; e < d.NExpert; e++) first[e + 1] += first[e];

        // batches of whole experts (an expert has at most T rows, so it always fits)
        int maxRows = Math.Max(T, Math.Min(pairs, BatchRows)), batchRows = 0, late = together ? (pairs - first[here] + LateBatches - 1) / LateBatches : 0;
        var batches = new List<(int From, int To)>();       // expert ranges
        for (int from = 0; from < d.NExpert;)
        {
            int to = from + 1, picked = first[to] > first[from] ? 1 : 0;
            while (to < d.NExpert && first[to + 1] - first[from] <= maxRows)
            {
                if (together && (to == here || from >= here && first[to] - first[from] >= late)) break;
                if (first[to + 1] > first[to] && ++picked > maxExperts) break;
                to++;
            }
            int rows = first[to] - first[from];
            if (rows > 0) { batches.Add((from, to)); batchRows = Math.Max(batchRows, rows); }
            from = to;
        }

        // the device's copy of the plan: the token of every row (the gather), then for each batch its lists by token (MoEKernels.CombineRows), then the factor of every row's gate and up products
        int factors = pairs + (together ? 1 : batches.Count) * (T + 1) + 2 * pairs;
        var plan = new float[factors + pairs];
        var rowOf = new int[pairs];
        var next = (int[])first.Clone();
        for (int i = 0; i < pairs; i++) { int r = next[place[sel[i]]]++; rowOf[i] = r; plan[r] = i / k; plan[factors + r] = GateUpFactor(ofExpert, sel[i]); }
        var lists = new (int Starts, int Rows, int Weights)[together ? 1 : batches.Count];
        int at = pairs;
        for (int b = 0; b < lists.Length; b++)
        {
            int row0 = together ? 0 : first[batches[b].From], rows = together ? pairs : first[batches[b].To] - row0, count = 0;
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
            for (int e = 0; e < d.NExpert; e++) if (first[e + 1] > first[e]) { needed[n] = ids[e]; uses[n++] = first[e + 1] - first[e]; }
            walk = store.BeginPrompt(block, needed.AsSpan(0, n), uses.AsSpan(0, n), T);
        }
        var planBuf = pool.Rent(new[] { plan.Length }, "_moe_plan");
        var xRows = T == 1 ? null : pool.Rent(new[] { batchRows, nEmbd }, "_moe_x");      // one token: every expert reads the same row, x itself
        var gate = pool.Rent(new[] { batchRows, nFf }, "_moe_gate");
        bool gateless = Gateless(ctx); var up = gateless ? gate : pool.Rent(new[] { batchRows, nFf }, "_moe_up");
        var act = pool.Rent(new[] { batchRows, nFf }, "_moe_act");
        var down = pool.Rent(new[] { together ? pairs : batchRows, nEmbd }, "_moe_down");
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
            ExpertStore.Mark?.Invoke("launch", block);
            planView.CopyFromCPU(plan);
            for (int b = 0; b < batches.Count; b++)
            {
                var (from, to) = batches[b];
                int row0 = first[from], rows = first[to] - row0; var downRows = together ? down.Data.SubView((long)row0 * nEmbd, (long)rows * nEmbd) : down.Data;
                if (store != null)
                {
                    int n = 0;
                    for (int e = from; e < to; e++) if (first[e + 1] > first[e]) resident[n++] = ids[e];
                    if (walk) await store.PromptBatchAsync(taken += n).ConfigureAwait(false); else await store.EnsureResidentAsync(block, resident.AsMemory(0, n)).ConfigureAwait(false);
                }
                if (xRows != null) reg.Gather.GatherAxis0Float(x, planView.SubView(row0, rows), xRows.Data, rows, nEmbd, T);
                ArrayView1D<int, Stride1D.Dense> tilePlan = default;
                int tiles = 0;
                if (tileRows > 0)
                {
                    tiles = WriteTiles(ctx, d, store, first, ids, from, to, tileRows, tilesAt);
                    int at0 = tilesAt * FusedDequantMatMul.ExpertTileInts, ints = tiles * FusedDequantMatMul.ExpertTileInts;
                    tilePlan = _plan!.View.SubView(at0, ints);
                    tilePlan.BaseView.CopyFromCPUUnsafeAsync(ref _planHost[at0], ints);       // see _plan: this part is not written again before it ran
                    tilesAt += tiles;
                    reg.FusedDequant.ForwardExpertRows(xRows!.Data, ExpertBytes(ctx, store, 3), gate.Data, tilePlan, 0, tiles, nEmbd, nFf, gateType);
                    if (!gateless) reg.FusedDequant.ForwardExpertRows(xRows.Data, ExpertBytes(ctx, store, 5), up.Data, tilePlan, 1, tiles, nEmbd, nFf, upType);
                }
                for (int e = from; e < to; e++)
                {
                    int r = first[e] - row0, m = first[e + 1] - first[e];
                    if (m == 0) continue;
                    var xe = xRows == null ? x.SubView(0, nEmbd) : xRows.Data.SubView((long)r * nEmbd, (long)m * nEmbd);
                    var g = gate.Data.SubView((long)r * nFf, (long)m * nFf); var u = up.Data.SubView((long)r * nFf, (long)m * nFf);
                    if (tiles == 0) ExpertLinear(ctx, xe, 3, nEmbd, nFf, m, nEmbd, nFf, g, ids[e]);
                    AddExpertBias(ctx, 4, ids[e], nFf, g, m);
                    if (tiles == 0 && !gateless) ExpertLinear(ctx, xe, 5, nEmbd, nFf, m, nEmbd, nFf, u, ids[e]);
                    AddExpertBias(ctx, 6, ids[e], nFf, u, m);
                }
                if (d.Act is ExpertActivation.Situ or ExpertActivation.GeluUp || Given(ctx, 12) != null || d.Act == ExpertActivation.Relu && !gateless) reg.MoE.ActivateRows(gate.Data, up.Data, act.Data, planView, factors + row0, rows, nFf, d.Act, d.Alpha, d.Limit);
                else if (gateless) reg.MoE.ReluSquared(gate.Data, act.Data, rows * nFf);
                else if (d.Act == ExpertActivation.Silu) reg.Activations.SwiGLU(gate.Data, up.Data, act.Data, rows * nFf);      // Qwen MoE: llama.cpp LLM_FFN_SILU
                else if (d.Act == ExpertActivation.Gelu) reg.ElementWise.Binary(gate.Data, up.Data, act.Data, rows * nFf, ElementWiseKernels.Functions.GatedGeluTanh);
                else reg.MoE.SwiGluOai(gate.Data, up.Data, act.Data, rows * nFf, d.Alpha, d.Limit);
                if (tiles > 0) reg.FusedDequant.ForwardExpertRows(act.Data, ExpertBytes(ctx, store, 7), downRows, tilePlan, 2, tiles, nFf, nEmbd, downType);
                for (int e = from; e < to; e++)
                {
                    int r = first[e] - row0, m = first[e + 1] - first[e];
                    if (m == 0) continue;
                    var y = downRows.SubView((long)r * nEmbd, (long)m * nEmbd);
                    if (tiles == 0) ExpertLinear(ctx, act.Data.SubView((long)r * nFf, (long)m * nFf), 7, nFf, nEmbd, m, nFf, nEmbd, y, ids[e]);
                    AddExpertBias(ctx, 8, ids[e], nEmbd, y, m);
                }
                if (!together || b == batches.Count - 1) { var list = lists[together ? 0 : b]; reg.MoE.CombineRows(planView, down.Data, output, T, nEmbd, list.Starts, list.Rows, list.Weights); }
            }
            if (walk) store!.EndPrompt();
            ExpertStore.Mark?.Invoke("done", block);
        }
        finally
        {
            pool.Return(planBuf); if (xRows != null) pool.Return(xRows);
            pool.Return(gate); if (!gateless) pool.Return(up); pool.Return(act); pool.Return(down);
        }
    }

    /// <summary>The bytes of expert input <paramref name="input"/>: the store's pool, or the whole resident tensor.</summary>
    private static ArrayView1D<byte, Stride1D.Dense> ExpertBytes(OnnxOpContext ctx, ExpertStore? store, int input) => store != null ? store.PoolOf(ctx.InputNames[input]) : ctx.QuantizedWeights![ctx.InputNames[input]];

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
    private int WriteTiles(OnnxOpContext ctx, in Dims d, ExpertStore? store, int[] first, int[] ids, int from, int to, int tileRows, int at)
    {
        Span<long> step = stackalloc long[3]; Span<int> pos = stackalloc int[3];
        for (int i = 0; i < 3; i++) { ExpertType(ctx, ExpertStore.ExpertInputs[i], out var type); step[i] = GGMLTypes.TypeSize(type, (long)d.NEmbd * d.NFf); }
        int tiles = 0, row0 = first[from];
        for (int e = from; e < to; e++)
        {
            if (first[e + 1] == first[e]) continue;
            for (int i = 0; i < 3; i++)
                pos[i] = checked((int)(PlaceOf(ctx, store, i, ids[e], step[i]) / FusedDequantMatMul.ExpertUnit));
            for (int row = first[e]; row < first[e + 1]; row += tileRows, tiles++)
            {
                var tile = _planHost.AsSpan((at + tiles) * FusedDequantMatMul.ExpertTileInts, FusedDequantMatMul.ExpertTileInts);
                pos.CopyTo(tile);
                tile[3] = row - row0; tile[4] = Math.Min(tileRows, first[e + 1] - row);
            }
        }
        return tiles;
    }

    /// <summary>One tensor holds the gate and the up matrix of every expert, behind one another.</summary>
    private static bool Joined(OnnxOpContext ctx) => ctx.InputNames[3] == ctx.InputNames[5] && !Gateless(ctx);

    /// <summary>The experts have no gate: the up matrices stand at its place, and are there once.</summary>
    private static bool Gateless(OnnxOpContext ctx) => ctx.GetInt("gateless", 0) != 0;

    /// <summary>Where matrix <paramref name="i"/> (0 gate, 1 up, 2 down; <paramref name="size"/> bytes) of an expert begins in <see cref="ExpertBytes"/>.</summary>
    private static long PlaceOf(OnnxOpContext ctx, ExpertStore? store, int i, int expert, long size)
    {
        bool joined = i < 2 && Joined(ctx);
        return (store != null ? store.OffsetOf(ctx.InputNames[ExpertStore.ExpertInputs[i]], expert) : expert * (joined ? 2 * size : size)) + (joined && i == 1 ? size : 0);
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

    // A few tokens' plans (FusedDequantMatMul.ExpertsGateUp and ExpertsDown), or a prompt's tiles (ForwardExpertRows), kept between calls. The upload is queued, not waited for, so the host array must not change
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
    private static float GateUpFactor(float[]? ofExpert, int expert) => ofExpert?[ExpertRouter.NumbersOfExpert * expert + 2] ?? 1f;

    /// <summary>How the last step's experts ran: "one-launch" (<see cref="FusedDequantMatMul.ExpertsGateUp"/>), "expert-rows" (<see cref="FusedDequantMatMul.ForwardExpertRows"/>), "routed" (<see cref="RunRoutedAsync"/>) or "per-expert".
    /// Tests check their route was taken.</summary>
    internal string LastRoute { get; private set; } = "";

    /// <summary>The most tokens whose experts run as pairs of a token and an expert (<see cref="RunFewTokensAsync"/>); more are a prompt, multiplied expert by expert. Env GGUF_MOE_FEW_TOKENS.</summary>
    public static int FewTokens = int.TryParse(Environment.GetEnvironmentVariable("GGUF_MOE_FEW_TOKENS"), out int few) ? few : 8;

    /// <summary>
    /// CUDA: whether the card gets a written token's launches right behind the first product that follows the router's readback. Windows' driver holds launches back while the host goes on with more, and the card stood idle for 140 to 250 us a
    /// block; with this 17 to 26 (round_trip_bench.cs). Qwen3.6 35B A3B Q4 on an RTX 2060: 45.2 -> 47.0 tokens a second. Env GGUF_MOE_FLUSH=0 switches it off.
    /// </summary>
    internal static bool FlushBehindReadback = Environment.GetEnvironmentVariable("GGUF_MOE_FLUSH") != "0";

    /// <summary>
    /// A decode step, of one token or of a few (a draft that is checked, a short message): all their experts in two launches, when the three expert tensors are of types
    /// <see cref="FusedDequantMatMul.SupportsExperts"/> takes and have no biases. Every token's output has the bits it has when the token runs alone. False: nothing was run, the caller takes
    /// the general path.
    /// </summary>
    private async Task<bool> RunFewTokensAsync(OnnxOpContext ctx, Dims d, int[] sel, float[] w, float[]? ofExpert)
    {
        LastRoute = "per-expert";
        int T = d.T, E = d.TopK, pairs = T * E, nEmbd = d.NEmbd, nFf = d.NFf;
        if (!TensorsForPairs(ctx, d, out var tensors)) return false;
        var (store, block, type, downType, gate, up, down) = tensors;
        long gateStep = GGMLTypes.TypeSize(type, (long)nEmbd * nFf), downStep = GGMLTypes.TypeSize(downType, (long)nEmbd * nFf);
        var x = ctx.Inputs[0].Data.SubView(0, (long)T * nEmbd);

        // The pairs sorted by expert: pairs of one expert run next to each other. And every expert once, with the number of tokens that picked it.
        if (store != null && ExpertRouting.Distinct(sel, new int[pairs], new int[pairs]) > store.SlotsFor(block)) { await RunFewTokensInGroupsAsync(ctx, d, sel, w, ofExpert, tensors).ConfigureAwait(false); return true; }
        int[] byExpert = new int[pairs], expertOf = new int[pairs], experts = new int[pairs], uses = new int[pairs];
        for (int i = 0; i < pairs; i++) byExpert[i] = sel[i] * pairs + i;
        Array.Sort(byExpert);
        int distinct = 0;
        for (int j = 0; j < pairs; j++)
        {
            int e = byExpert[j] / pairs, i = byExpert[j] % pairs;
            if (distinct == 0 || experts[distinct - 1] != e) experts[distinct++] = e;
            uses[distinct - 1]++; expertOf[i] = distinct - 1; byExpert[j] = i;
        }

        bool beside = false, walk = false; bool[] missed = Array.Empty<bool>();
        if (store != null)
        {
            if (block == 0) store.NextToken(T);
            // the short last part of a prompt whose parts take turns: its uploads belong to the walk through the blocks
            walk = store.PartsTakeTurns && store.BeginPrompt(block, experts.AsSpan(0, distinct), uses.AsSpan(0, distinct), T);
            if (walk) await store.PromptBatchAsync(distinct).ConfigureAwait(false);
            else if (store.FromFile) await store.EnsureResidentAsync(block, experts.AsMemory(0, distinct), uses.AsMemory(0, distinct), T).ConfigureAwait(false);
            else if (beside = store.TryAdmitBeside(block, experts.AsSpan(0, distinct), ctx.InputNames[7], out var late0, uses.AsSpan(0, distinct), T)) missed = late0.ToArray();
        }
        // Experts still on their way: gate and up run first for the pairs whose expert is there, then for the others, which have the rows of act behind them. Each of the two launches has
        // a plan of its own. Down is one launch, and its plan has a token's experts in the order of sel, so the sum has the same bits either way.
        int here = pairs;
        if (beside) foreach (int e in expertOf) if (missed[e]) here--;
        int late = pairs - here, nextHere = 0, nextLate = here;
        const int GateUpInts = FusedDequantMatMul.ExpertGateUpPlanInts, DownInts = FusedDequantMatMul.ExpertDownPlanInts;
        int hereAt = DownInts * pairs, lateAt = hereAt + GateUpInts * here, ints = lateAt + GateUpInts * late;
        GrowPlan(ints);
        foreach (int i in byExpert)
        {
            long At(int matrix, long size) => PlaceOf(ctx, store, matrix, sel[i], size) / FusedDequantMatMul.ExpertUnit;
            bool waits = beside && missed[expertOf[i]];
            int row = waits ? nextLate++ : nextHere++, own = waits ? lateAt + row - here : hereAt + row, count = waits ? late : here;
            _planHost[own] = checked((int)At(0, gateStep)); _planHost[own + count] = checked((int)At(1, gateStep)); _planHost[own + 2 * count] = i / E; _planHost[own + 3 * count] = BitConverter.SingleToInt32Bits(GateUpFactor(ofExpert, sel[i]));
            _planHost[i] = checked((int)At(2, downStep)); _planHost[pairs + i] = BitConverter.SingleToInt32Bits(w[i] * d.WScale); _planHost[2 * pairs + i] = row;
        }
        _plan!.View.SubView(0, ints).BaseView.CopyFromCPUUnsafeAsync(ref _planHost[0], ints);

        var act = ctx.Pool.Rent(new[] { pairs, nFf }, "_moe_act");
        try
        {
            Graph.CardMarks.Here(reg.Accelerator, "MoE: uploads and the plan");
            if (here > 0) reg.FusedDequant.ExpertsGateUp(x, gate, up, _plan.View.SubView(hereAt, GateUpInts * here), act.Data, here, nEmbd, nFf, type, d.Act, d.Alpha, d.Limit);
            if (here > 0 && FlushBehindReadback && reg.Accelerator.AcceleratorType == AcceleratorType.Cuda) reg.Accelerator.Flush();
            Graph.CardMarks.Here(reg.Accelerator, "MoE: gate and up of the experts that are there");
            if (beside)
            {
                store!.JoinFirstPart();
                reg.FusedDequant.ExpertsGateUp(x, gate, null, _plan.View.SubView(lateAt, GateUpInts * late), act.Data.SubView((long)here * nFf, (long)late * nFf), late, nEmbd, nFf, type, d.Act, d.Alpha, d.Limit);
                store.JoinLastPart();
            }
            if (beside) Graph.CardMarks.Here(reg.Accelerator, "MoE: missing experts, their upload, gate and up");
            reg.FusedDequant.ExpertsDown(act.Data, down, _plan.View.SubView(0, DownInts * pairs), ctx.Outputs[0].Data, T, E, nFf, nEmbd, downType);
            if (walk) store!.EndPrompt();
        }
        finally { ctx.Pool.Return(act); }
        LastRoute = "one-launch";
        return true;
    }

    /// <summary>
    /// <see cref="RunFewTokensAsync"/> when the block's part of the pool cannot hold all experts of the step at once: as many tokens at a time as it has slots for (one token's experts always fit: a smaller pool is
    /// refused at load). The launches are the same, so every token's output has the same bits as with a larger pool.
    /// </summary>
    private async Task RunFewTokensInGroupsAsync(OnnxOpContext ctx, Dims d, int[] sel, float[] w, float[]? ofExpert, PairTensors tensors)
    {
        const int GateUpInts = FusedDequantMatMul.ExpertGateUpPlanInts, DownInts = FusedDequantMatMul.ExpertDownPlanInts, Ints = GateUpInts + DownInts;
        var (store, block, type, downType, gate, up, down) = tensors; int E = d.TopK, slots = store!.SlotsFor(block);
        long gateStep = GGMLTypes.TypeSize(type, (long)d.NEmbd * d.NFf), downStep = GGMLTypes.TypeSize(downType, (long)d.NEmbd * d.NFf);
        if (block == 0) store.NextToken(d.T);
        GrowPlan(Ints * d.T * E);                                                                  // every group has its own part: an upload is queued, and the host's ints must stay until it ran
        int[] experts = new int[d.T * E], uses = new int[d.T * E];
        var act = ctx.Pool.Rent(new[] { d.T * E, d.NFf }, "_moe_act");
        try
        {
            for (int from = 0, to; from < d.T; from = to)
            {
                to = from + 1;
                while (to < d.T && ExpertRouting.Distinct(sel.AsSpan(from * E, (to + 1 - from) * E), experts, uses) <= slots) to++;
                int tokens = to - from, pairs = tokens * E, at = Ints * from * E, gateUpAt = at + DownInts * pairs;
                int distinct = ExpertRouting.Distinct(sel.AsSpan(from * E, pairs), experts, uses);
                await store.EnsureResidentAsync(block, experts.AsMemory(0, distinct), uses.AsMemory(0, distinct), tokens).ConfigureAwait(false);
                for (int i = 0; i < pairs; i++)
                {
                    int pick = from * E + i, e = sel[pick];
                    int At(int matrix, long size) => checked((int)(PlaceOf(ctx, store, matrix, e, size) / FusedDequantMatMul.ExpertUnit));
                    _planHost[at + i] = At(2, downStep); _planHost[at + pairs + i] = BitConverter.SingleToInt32Bits(w[pick] * d.WScale); _planHost[at + 2 * pairs + i] = i;
                    _planHost[gateUpAt + i] = At(0, gateStep); _planHost[gateUpAt + pairs + i] = At(1, gateStep); _planHost[gateUpAt + 2 * pairs + i] = i / E; _planHost[gateUpAt + 3 * pairs + i] = BitConverter.SingleToInt32Bits(GateUpFactor(ofExpert, e));
                }
                _plan!.View.SubView(at, Ints * pairs).BaseView.CopyFromCPUUnsafeAsync(ref _planHost[at], Ints * pairs);
                reg.FusedDequant.ExpertsGateUp(ctx.Inputs[0].Data.SubView((long)from * d.NEmbd, (long)tokens * d.NEmbd), gate, up, _plan.View.SubView(gateUpAt, GateUpInts * pairs), act.Data, pairs, d.NEmbd, d.NFf, type, d.Act, d.Alpha, d.Limit);
                reg.FusedDequant.ExpertsDown(act.Data, down, _plan.View.SubView(at, DownInts * pairs), ctx.Outputs[0].Data.SubView((long)from * d.NEmbd, (long)tokens * d.NEmbd), tokens, E, d.NFf, d.NEmbd, downType);
            }
        }
        finally { ctx.Pool.Return(act); }
        LastRoute = "one-launch";
    }

    /// <summary>The experts of a step that runs as pairs of a token and an expert: the views the kernels bind (the store's pool, or resident tensors) and their types. Without <paramref name="Up"/> the up matrices lie in <paramref name="Gate"/> too.</summary>
    private readonly record struct PairTensors(ExpertStore? Store, int Block, GGMLType GateUp, GGMLType DownType, ArrayView1D<byte, Stride1D.Dense> Gate, ArrayView1D<byte, Stride1D.Dense>? Up,
        ArrayView1D<byte, Stride1D.Dense> Down);

    /// <summary>False when this node's experts cannot run as pairs: biases, a type <see cref="FusedDequantMatMul.SupportsExperts"/> does not take, only some of the three in the store, or a view that
    /// does not begin at a multiple of 16 bytes.</summary>
    private bool TensorsForPairs(OnnxOpContext ctx, in Dims d, out PairTensors tensors)
    {
        tensors = default;
        foreach (int bias in ExpertBiases) if (bias < ctx.Inputs.Length && ctx.Inputs[bias] != null) return false;
        if (!ExpertType(ctx, 3, out var type) || !ExpertType(ctx, 5, out var upType) || !ExpertType(ctx, 7, out var downType) || upType != type
            || !reg.FusedDequant.SupportsExperts(type, downType, d.NEmbd, d.NFf) || !Aligned16(ctx.Inputs[0].Data)) return false;
        var store = StoreOf(ctx, out int block);
        ArrayView1D<byte, Stride1D.Dense> gate, down; ArrayView1D<byte, Stride1D.Dense>? up = null;
        if (store != null)
        {
            foreach (int input in ExpertStore.ExpertInputs) if (!store.Contains(ctx.InputNames[input])) return false;      // one of the three resident: general path
            gate = down = store.PoolOf(ctx.InputNames[3]);
        }
        else
        {
            gate = ctx.QuantizedWeights![ctx.InputNames[3]]; if (ctx.InputNames[3] != ctx.InputNames[5]) up = ctx.QuantizedWeights[ctx.InputNames[5]]; down = ctx.QuantizedWeights[ctx.InputNames[7]];
            long elements = (long)d.NEmbd * d.NFf;
            if (GGMLTypes.TypeSize(type, elements) % FusedDequantMatMul.ExpertUnit != 0 || GGMLTypes.TypeSize(downType, elements) % FusedDequantMatMul.ExpertUnit != 0 || (up is { } apart && !Aligned16(apart)) || !Aligned16(down)) return false;
        }
        if (!Aligned16(gate)) return false;
        tensors = new(store, block, type, downType, gate, up, down);
        return true;
    }

    /// <summary>
    /// A decode step whose experts are chosen on the device (<see cref="ExpertRouting"/>), with the launches of <see cref="RunFewTokensAsync"/>. With <see cref="ExpertRouting.Ahead"/> nothing is read:
    /// the caller settles the step. Otherwise this block asks what it chose, and an expert that was missing is brought before the products run. False: nothing but the logits was computed.
    /// </summary>
    private async Task<bool> RunRoutedAsync(OnnxOpContext ctx, Dims d, Tensor logits, float[]? ofExpert)
    {
        if (reg.Routing is not { } routing) return false;
        int T = d.T, E = d.TopK, pairs = T * E, block = -1; PairTensors e = default;
        bool can = T <= Math.Min(FewTokens, routing.Tokens) && d.NExpert == routing.Experts && E == routing.TopK && Trace == null && routing.TryGetBlock(ctx.InputNames[3], out block)
            && TensorsForPairs(ctx, d, out e) && (e.Store == null || (!e.Store.PartsTakeTurns && Math.Min(pairs, d.NExpert) <= e.Store.SlotsFor(e.Block)));
        if (ctx.GetInt("visit", -1) is var visit && visit >= 0) block = visit;      // a block the model goes through several times
        if (!can) return routing.Ahead ? throw new NotSupportedException($"MoE: a step of {T} tokens cannot run ahead here ({ctx.InputNames[3]}); the routing takes {routing.Tokens}") : false;

        if (e.Store == null)
        {
            long size = GGMLTypes.TypeSize(e.GateUp, (long)d.NEmbd * d.NFf), step = Joined(ctx) ? 2 * size : size;
            routing.SetResident(block, step, step, GGMLTypes.TypeSize(e.DownType, (long)d.NEmbd * d.NFf), step - size);
        }
        routing.Update(e.Store);
        void Route()
        {
            routing.BeforeRouter?.Invoke(block);
            routing.Router.Route(logits.Data, routing.Places, routing.Step, routing.Plan, block, T, d.NExpert, E, d.WScale, d.Scoring, ofExpert == null ? null : reg.ParamsView(ofExpert), d.Groups, d.GroupsUsed);
        }
        Route();
        if (!routing.Ahead && await routing.SettleAsync(e.Store, block, block + 1, T).ConfigureAwait(false) >= 0) Route();
        ctx.Pool.Return(logits);

        const int GateUpInts = FusedDequantMatMul.ExpertGateUpPlanInts, DownInts = FusedDequantMatMul.ExpertDownPlanInts;
        var act = ctx.Pool.Rent(new[] { pairs, d.NFf }, "_moe_act");
        try
        {
            reg.FusedDequant.ExpertsGateUp(ctx.Inputs[0].Data.SubView(0, (long)T * d.NEmbd), e.Gate, e.Up, routing.Plan.SubView(DownInts * pairs, GateUpInts * pairs), act.Data,
                pairs, d.NEmbd, d.NFf, e.GateUp, d.Act, d.Alpha, d.Limit);
            reg.FusedDequant.ExpertsDown(act.Data, e.Down, routing.Plan.SubView(0, DownInts * pairs), ctx.Outputs[0].Data, T, E, d.NFf, d.NEmbd, e.DownType);
        }
        finally { ctx.Pool.Return(act); }
        LastRoute = "routed";
        return true;
    }

    /// <summary>
    /// Where <see cref="RunRoutedAsync"/> could not take a step of a few tokens (a pool too small for all its experts at once, a prompt's parts that take turns), its router still chooses and weighs: the device's exp and the
    /// host's differ in the last digit, and the size of the pool must not change a bit of the output. For every token its experts, rising, and their weights before <c>w_scale</c>. Null: this model has no router on the device,
    /// or the block does not run as pairs in either case.
    /// </summary>
    private async Task<(int[] Experts, float[] Weights)?> ChosenOnDeviceAsync(OnnxOpContext ctx, Dims d, Tensor logits, float[]? ofExpert)
    {
        if (reg.Routing is not { } routing || Trace != null || d.T > Math.Min(FewTokens, routing.Tokens) || d.NExpert != routing.Experts || d.TopK != routing.TopK || !TensorsForPairs(ctx, d, out _)) return null;
        // as block 0 whatever the block is: the step's words are read here and now
        routing.Router.Route(logits.Data, routing.Places, routing.Step, routing.Plan, 0, d.T, d.NExpert, d.TopK, 1f, d.Scoring, ofExpert == null ? null : reg.ParamsView(ofExpert), d.Groups, d.GroupsUsed);
        ExpertStore.Mark?.Invoke("read", -1);
        var (experts, weights) = await routing.ReadChoiceAsync(d.T).ConfigureAwait(false);
        ExpertStore.Mark?.Invoke("routed", -1);
        return (experts, weights);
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

    /// <summary>The sel.Length largest logits (with a bias or groups: the largest probabilities plus bias, of the best groups), largest first (equal ones: the lower index first), then their weights (<see cref="ExpertRouter"/>'s, to the bit).
    /// One pass over the logits: this runs for every token of a prompt in every block.</summary>
    internal static void Choose(ReadOnlySpan<float> router, Span<int> sel, Span<float> w, ExpertScoring scoring, float[]? ofExpert, int groups = 0, int groupsUsed = 0)
    {
        int k = sel.Length, n = 0; bool sigmoid = scoring.HasFlag(ExpertScoring.Sigmoid), biased = scoring.HasFlag(ExpertScoring.Biased), ofAll = scoring.HasFlag(ExpertScoring.ShareOfAll);
        var logits = router; bool byProbability = biased || groups > 1;
        if (byProbability)
        {
            var by = new float[router.Length]; float top = float.NegativeInfinity, all = 0f; foreach (float v in router) top = MathF.Max(top, v);
            if (!sigmoid) foreach (float v in router) all += MathF.Exp(v - top);
            for (int e = 0; e < by.Length; e++) by[e] = (sigmoid ? ExpertRouter.SigmoidOf(router[e]) : MathF.Exp(router[e] - top) / all) + (biased ? ofExpert![ExpertRouter.NumbersOfExpert * e] : 0f);
            if (groups > 1) ExpertRouter.KeepBestGroups(by, groups, groupsUsed);
            logits = by;
        }
        for (int j = 0; j < logits.Length; j++)
        {
            float v = logits[j];
            if (float.IsNaN(v)) throw new InvalidOperationException($"MoE: the router's logit for expert {j} is NaN.");
            if (n == k && !(v > w[k - 1])) continue;
            int at = n < k ? n++ : k - 1;
            for (; at > 0 && v > w[at - 1]; at--) { w[at] = w[at - 1]; sel[at] = sel[at - 1]; }
            w[at] = v; sel[at] = j;
        }
        float m = router[sel[0]], sum = 0f;
        if (byProbability) { foreach (int e in sel) m = MathF.Max(m, router[e]); if (ofAll) foreach (float v in router) m = MathF.Max(m, v); }
        for (int i = 0; i < k; i++) { w[i] = sigmoid ? ExpertRouter.SigmoidOf(router[sel[i]]) : MathF.Exp(router[sel[i]] - m); sum += w[i]; }
        if (ofAll) { sum = 0f; if (sigmoid) sum = 1f; else foreach (float v in router) sum += MathF.Exp(v - m); }
        if (sigmoid) sum = scoring.HasFlag(ExpertScoring.AnySum) ? sum + ExpertRouter.NoSum : MathF.Max(sum, ExpertRouter.LeastSum);
        float inv = 1f / sum;
        for (int i = 0; i < k; i++) { w[i] *= inv; if (ofExpert != null) w[i] *= ofExpert[ExpertRouter.NumbersOfExpert * sel[i] + 1]; }
    }

    /// <summary>
    /// out[M,N] = A[M,K] · W^T where W is the expert <paramref name="inputIdx"/>'s slice stored [N rows][K]
    /// (ggml ne1 rows of ne0). expertIdx selects the slice within a 3D expert tensor (-1 = whole tensor, for
    /// the 2D router). Quantized experts go through FusedDequantMatMul (reads [N][K] natively), and so do a few
    /// rows times an fp32 slice; more rows transpose the fp32 slice to [K,N] and use the plain matmul.
    /// </summary>
    private void ExpertLinear(OnnxOpContext ctx, ArrayView1D<float, Stride1D.Dense> a,
        int inputIdx, int K, int N, int M, int kCheck, int nCheck,
        ArrayView1D<float, Stride1D.Dense> outView, int expertIdx = -1)
    {
        string? name = inputIdx < ctx.InputNames.Length ? ctx.InputNames[inputIdx] : null;
        long perExpertElems = (long)K * N;

        bool joined = expertIdx >= 0 && inputIdx is 3 or 5 && Joined(ctx); int matrix = joined ? 2 * expertIdx + (inputIdx == 5 ? 1 : 0) : expertIdx;      // which one of the tensor's matrices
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
            var qView = stored ? reg.Experts!.View(name!, expertIdx) : expertIdx < 0 ? qAll : qAll.SubView(matrix * bytesPerExpert, bytesPerExpert);
            if (stored && joined) qView = qView.SubView((matrix & 1) * bytesPerExpert, bytesPerExpert);
            reg.FusedDequant.Forward(a, qView, outView, M, K, N, qType);
            return;
        }

        // fp32 weight slice: [N rows][K] row-major. A few rows of input read it as it is; more transpose it to [K, N] for the plain matmul.
        var wT = ctx.Inputs[inputIdx];
        var slice = expertIdx < 0 ? wT.Data : wT.Data.SubView(matrix * perExpertElems, perExpertElems);
        if (reg.FusedDequant.TryF32Rows(a, slice, outView, M, K, N)) return;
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
