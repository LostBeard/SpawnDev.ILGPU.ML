using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Kernels;

namespace SpawnDev.ILGPU.ML.Operators;

/// <summary>
/// The sparse attention's selection (custom op "BlockSelect", Qwen4): which blocks of the context each position of this step attends to.
/// in: [x, qProj, kProj, qNorm, kNorm] - x [1, seq, n] the attention block's input; qProj [n, heads * width] and kProj [n, width] the indexer's projections (any type a MatMul takes,
/// or with q_as_stored / k_as_stored = 1 fp32 the other way round, [out][in], as GGUF stores it: one row is then a product of its own); norms [width].
/// attrs: layer, heads, width, ratio (positions a block), budget (blocks kept), epsilon, rope_base, rotary_dim, past_len (the executor sets it in decode mode).
/// out: [seq, budget], ascending block numbers as whole fp32 numbers; only the first min(budget, (p + 1) / ratio) of a row are defined, and nothing is written at all
/// while every block still fits (<see cref="NeedsSelection"/>): the attention then attends everything.
/// A short context pays for the keys only, and a key needs one product a block, not one a token: the mean is taken before the projection. The queries are projected when there is something to choose.
/// Between steps the <see cref="RecurrentStateCache"/> keeps the finished block keys (by block number) and the summed inputs of the unfinished block.
/// </summary>
public sealed class BlockSelectOperator(OperatorRegistry reg) : IOnnxOperator, IDisposable
{
    public string OpType => "BlockSelect";
    // RoPE's frequency factors by (ratio, rotated pairs): 1 / ratio turns a block number into the block's first position. All are kept: layers may differ in their ratio, and
    // work of the layer before may still be queued on its buffer.
    private readonly Dictionary<(int Ratio, int Pairs), MemoryBuffer1D<float, Stride1D.Dense>> _perBlock = new();

    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { new[] { inputs[0][^2], HC.Int(attrs, "budget") } };

    /// <summary>True when the last of <paramref name="positions"/> positions sees more complete blocks than it may keep: the attention's own condition for reading the list.</summary>
    public static bool NeedsSelection(int positions, int ratio, int budget) => FusedAttentionKernel.NeedsKeyList(positions, ratio, budget);

    /// <summary>Makes a step of one token do the same work at every position, as a recorded step needs it (<see cref="SparseAttentionKernels.MeanOfOne"/>). The keys, the kept blocks and the state are the same bits.</summary>
    internal static bool EveryStepAlike { get => _everyStepAlike.Value; set => _everyStepAlike.Value = value; }
    private static readonly AsyncLocal<bool> _everyStepAlike = new();
    /// <summary>Steps this operator ran that way (tests).</summary>
    internal int AlikeSteps { get; private set; }

    public void Execute(OnnxOpContext ctx)
    {
        var x = ctx.Inputs[0];
        int n = x.Shape[^1], seq = x.Shape[^2], heads = ctx.GetInt("heads"), width = ctx.GetInt("width"), ratio = ctx.GetInt("ratio"), budget = ctx.GetInt("budget");
        int past = ctx.GetInt("past_len", 0), layer = ctx.GetInt("layer", -1), rotary = ctx.GetInt("rotary_dim", width), done = past / ratio, blocks = (past + seq) / ratio;
        float eps = ctx.GetFloat("epsilon", 1e-6f), ropeBase = ctx.GetFloat("rope_base", 10000f);
        if (ratio < 2 || budget < 1 || ctx.Inputs[3].ElementCount != width || ctx.Inputs[4].ElementCount != width) throw new InvalidOperationException($"BlockSelect: x [{string.Join(",", x.Shape)}], norms of {ctx.Inputs[3].ElementCount} and {ctx.Inputs[4].ElementCount}, width {width}, ratio {ratio}, budget {budget}.");
        var cache = layer >= 0 ? reg.RecurrentState : null;
        if (cache == null && past > 0) throw new InvalidOperationException("BlockSelect: a step at a later position needs the state of the steps before it.");
        var rents = new List<Tensors.Tensor>();
        Tensors.Tensor Rent(string name, params int[] shape) { var t = ctx.Pool.Rent(shape, name); rents.Add(t); return t; }
        // [rows, n] times projection `weight`, whatever type it has: the MatMul operator's own routes
        Tensors.Tensor Project(Tensors.Tensor rows, int count, int weight, int to, string name)
        {
            var o = Rent(name, 1, count, to);
            if (ctx.GetInt(weight == 1 ? "q_as_stored" : "k_as_stored", 0) == 1)             // fp32 [to][n], as the file has it
            {
                var w = ctx.Inputs[weight].Data;
                if (reg.FusedDequant.TryF32Rows(rows.Data, w, o.Data, count, n, to)) return o;
                var turned = Rent(name + "_w", n, to);
                reg.Transpose.Transpose(w.SubView(0, (long)n * to), turned.Data, new[] { to, n }, new[] { 1, 0 });
                reg.MatMul.MatMul(rows.Data, turned.Data, o.Data, count, n, to);
                return o;
            }
            reg.Resolve("MatMul")!.Execute(new OnnxOpContext
            {
                Inputs = new[] { rows, ctx.Inputs[weight] }, InputNames = new[] { rows.Name ?? name, ctx.InputNames[weight] }, Outputs = new[] { o }, OutputNames = new[] { name }, Attributes = new Dictionary<string, object>(),
                Pool = ctx.Pool, QuantizedWeights = ctx.QuantizedWeights, Registry = ctx.Registry, IsInitializer = ctx.IsInitializer, ConstantValues = ctx.ConstantValues, Format = ctx.Format,
            });
            return o;
        }
        try
        {
            var keys = cache != null ? cache.BlockKeys(layer, ratio, width) : Rent("qsa_keys", (int)SparseAttentionKernels.StoreLength(Math.Max(1, blocks), width)).Data;
            // pictures before the block move its position by a number that stays; a block with picture tokens in it has its position from a table, and such a step is not alike (the capture asks before it starts)
            int? blockShift = EveryStepAlike && seq == 1 && cache != null ? reg.Pictures is { Pictures.Count: > 0 } before ? before.BlockShift(past, ratio) : 0 : null;
            bool alike = blockShift != null;
            // alike: the unfinished block's key is written too. Past the end of the store nobody would notice (CUDA, OpenCL), or it lands on the last key (WebGPU)
            if (SparseAttentionKernels.StoreLength(alike ? past / ratio + 1 : blocks, width) > keys.Length) throw new InvalidOperationException($"BlockSelect: {past + seq} positions, the block keys have room for {keys.Length / width * ratio}.");
            var sum = cache != null ? cache.History(layer, RecurrentStateCache.SlotBlockInput, 1, n) : Rent("qsa_sum", n).Data;
            cache?.ChoosesFrom((budget + 1) * ratio);
            if (alike)
            {
                var mean = Rent("qsa_means", 1, 1, n); var normed = Rent("qsa_normed", 1, width);
                reg.SparseAttention.MeanOfOne(x.Data, sum, mean.Data, past, ratio, n);
                reg.HyperConnection.NormScale(Project(mean, 1, 2, width, "qsa_raw").Data, ctx.Inputs[4].Data, normed.Data, 1, width, 1, eps);
                reg.SparseAttention.StoreOne(normed.Data, keys, past, ratio, width, rotary, ropeBase, blockShift!.Value);
                reg.SparseAttention.CarryOne(x.Data, sum, past, ratio, n); cache!.Advance(past, 1); AlikeSteps++;
            }
            else if (blocks > done)
            {
                int fresh = blocks - done;
                var means = Rent("qsa_means", 1, fresh, n); var normed = Rent("qsa_normed", fresh, width); var rotated = Rent("qsa_rotated", fresh, width);
                reg.SparseAttention.Means(x.Data, sum, means.Data, done, fresh, past, ratio, n);
                reg.HyperConnection.NormScale(Project(means, fresh, 2, width, "qsa_raw").Data, ctx.Inputs[4].Data, normed.Data, fresh, width, 1, eps);
                if (!_perBlock.TryGetValue((ratio, rotary / 2), out var perBlock))
                {
                    _perBlock[(ratio, rotary / 2)] = perBlock = reg.Accelerator.Allocate1D(Enumerable.Repeat(1f / ratio, rotary / 2).ToArray());
                }
                // a block has the position of its first token; with pictures in the context that is no longer the block's number times the ratio
                if (reg.Pictures is { Pictures.Count: > 0 } placed) reg.RoPE.ApplyTable(normed.Data, rotated.Data, placed.BlockTable(done, fresh, ratio, rotary, ropeBase), fresh, width, rotary, interleaved: false, rowsPerPosition: 1);
                else reg.RoPE.Apply(normed.Data, rotated.Data, fresh, width, done, ropeBase, rotary, interleaved: false, rowsPerPosition: 1, perBlock.View);
                reg.SparseAttention.Store(rotated.Data, keys, done, fresh, width);
            }
            if (cache != null && !alike)
            {
                cache.Keep(layer, RecurrentStateCache.SlotBlockInput, sum.SubView(0, n), seq, (rows, kept) => reg.SparseAttention.Carry(kept[0], sum, rows, past, ratio, n), (x.Data, n));
                reg.SparseAttention.Carry(x.Data, sum, seq, past, ratio, n); cache.Advance(past, seq);
            }
            if (NeedsSelection(past + seq, ratio, budget))
            {
                var q = Rent("qsa_q", seq * heads, width); var qRotated = Rent("qsa_q_rotated", seq * heads, width);
                reg.HyperConnection.NormScale(Project(x, seq, 1, heads * width, "qsa_q_raw").Data, ctx.Inputs[3].Data, q.Data, seq * heads, width, 1, eps);
                int room = (int)Math.Min(keys.Length / width, int.MaxValue);
                int? moved = reg.Pictures == null ? 0 : reg.Pictures.Shift(past, seq);
                if (moved is int by) reg.RoPE.Apply(q.Data, qRotated.Data, seq * heads, width, past + by, ropeBase, rotary, interleaved: false, rowsPerPosition: heads, null);
                else reg.RoPE.ApplyTable(q.Data, qRotated.Data, reg.Pictures!.Table(past, seq, rotary, ropeBase), seq * heads, width, rotary, interleaved: false, rowsPerPosition: heads);
                reg.SparseAttention.Select(qRotated.Data, keys, ctx.Outputs[0].Data, Rent("qsa_scores", SparseAttentionKernels.ScoreRoom(seq, alike ? room : blocks)).Data, seq, past, heads, width, ratio, budget, alike ? room : 0);
            }
        }
        finally { foreach (var t in rents) ctx.Pool.Return(t); }
    }

    public void Dispose() { foreach (var b in _perBlock.Values) b.Dispose(); _perBlock.Clear(); }
}
