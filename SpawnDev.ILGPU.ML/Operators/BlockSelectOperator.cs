using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Kernels;

namespace SpawnDev.ILGPU.ML.Operators;

/// <summary>
/// The sparse attention's selection (custom op "BlockSelect", Qwen4): which blocks of the context each position of this step attends to.
/// in: [q, kRaw, kNorm] - q [1, seq, heads, width] indexer queries, normed and rotated; kRaw [1, seq, width] raw indexer keys; kNorm [width].
/// attrs: layer, ratio (positions a block), budget (blocks kept), epsilon, rope_base, rotary_dim, past_len (the executor sets it in decode mode).
/// out: [seq, budget], ascending block numbers as whole fp32 numbers; only the first min(budget, (p + 1) / ratio) of a row are defined, and nothing is written at all
/// while every block still fits (<see cref="NeedsSelection"/>): the attention then attends everything.
/// Between steps the <see cref="RecurrentStateCache"/> keeps the finished block keys (by block number) and the last ratio - 1 raw keys (a block can end in a later step).
/// </summary>
public sealed class BlockSelectOperator(OperatorRegistry reg) : IOnnxOperator, IDisposable
{
    public string OpType => "BlockSelect";
    private MemoryBuffer1D<float, Stride1D.Dense>? _perBlock;   // RoPE's frequency factors: 1 / ratio turns a block number into the block's first position
    private int _perBlockRatio;

    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { new[] { inputs[0][^3], HC.Int(attrs, "budget") } };

    /// <summary>True when the last of <paramref name="positions"/> positions sees more complete blocks than it may keep.</summary>
    public static bool NeedsSelection(int positions, int ratio, int budget) => positions / ratio > budget;

    public void Execute(OnnxOpContext ctx)
    {
        Tensors.Tensor q = ctx.Inputs[0], raw = ctx.Inputs[1], norm = ctx.Inputs[2];
        int seq = q.Shape[^3], heads = q.Shape[^2], width = q.Shape[^1], ratio = ctx.GetInt("ratio"), budget = ctx.GetInt("budget"), past = ctx.GetInt("past_len", 0), layer = ctx.GetInt("layer", -1);
        int rotary = ctx.GetInt("rotary_dim", width), done = past / ratio, blocks = (past + seq) / ratio;
        if (ratio < 2 || budget < 1 || raw.ElementCount != seq * width || norm.ElementCount != width) throw new InvalidOperationException($"BlockSelect: q [{string.Join(",", q.Shape)}], raw keys [{string.Join(",", raw.Shape)}], ratio {ratio}, budget {budget}.");
        var cache = layer >= 0 ? reg.RecurrentState : null;
        if (cache == null && past > 0) throw new InvalidOperationException("BlockSelect: a step at a later position needs the state of the steps before it.");
        var rents = new List<Tensors.Tensor>();
        ArrayView1D<float, Stride1D.Dense> Rent(int n, string name) { var t = ctx.Pool.Rent(new[] { n }, name); rents.Add(t); return t.Data; }
        try
        {
            var keys = cache != null ? cache.BlockKeys(layer, ratio, width) : Rent((int)SparseAttentionKernels.StoreLength(Math.Max(1, blocks), width), "qsa_keys");
            if (SparseAttentionKernels.StoreLength(blocks, width) > keys.Length) throw new InvalidOperationException($"BlockSelect: {past + seq} positions, the block keys have room for {keys.Length / width * ratio}.");
            var before = cache != null ? cache.History(layer, RecurrentStateCache.SlotBlockKeys, ratio - 1, width) : Rent((ratio - 1) * width, "qsa_before");
            if (blocks > done)
            {
                int n = blocks - done;
                var fresh = Rent(n * width, "qsa_fresh"); var rotated = Rent(n * width, "qsa_rotated");
                reg.SparseAttention.BlockKeys(raw.Data, before, norm.Data, fresh, done, n, past, ratio, width, ctx.GetFloat("epsilon", 1e-6f));
                if (_perBlock == null || _perBlockRatio != ratio || _perBlock.Length < rotary / 2)
                {
                    _perBlock?.Dispose();
                    _perBlock = reg.Accelerator.Allocate1D(Enumerable.Repeat(1f / ratio, rotary / 2).ToArray()); _perBlockRatio = ratio;
                }
                reg.RoPE.Apply(fresh, rotated, n, width, done, ctx.GetFloat("rope_base", 10000f), rotary, interleaved: false, rowsPerPosition: 1, _perBlock.View);
                reg.SparseAttention.Store(rotated, keys, done, n, width);
            }
            cache?.Push(layer, RecurrentStateCache.SlotBlockKeys, raw.Data, seq, past);      // after the keys that read the rows before this step
            if (NeedsSelection(past + seq, ratio, budget))
                reg.SparseAttention.Select(q.Data, keys, ctx.Outputs[0].Data, Rent(SparseAttentionKernels.ScoreRoom(seq, blocks), "qsa_scores"), seq, past, heads, width, ratio, budget);
        }
        finally { foreach (var t in rents) ctx.Pool.Return(t); }
    }

    public void Dispose() { _perBlock?.Dispose(); _perBlock = null; }
}
