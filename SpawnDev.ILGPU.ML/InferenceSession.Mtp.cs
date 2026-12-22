using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Graph;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML;

// The MTP block of a model that has one (Qwen4): one more block behind the trunk that guesses the token after next from the trunk's residual, for speculative decoding.
// Plans/qwen4-mtp-2026-12-22.md. A graph of its own over the session's weights, buffer pool and expert store, with its own K/V store and block sums.
public partial class InferenceSession
{
    private MtpBlock? _mtp;

    /// <summary>True when the session was loaded with its model's MTP block (<c>withMtp</c>) and the model has one. The trunk's runs then return its residual beside the logits.</summary>
    public bool HasMtp => _mtp != null;

    /// <summary>The trunk's output that <see cref="RunMtpAsync"/> takes, for every position of a run: [1, seq, streams * n_embd]. Null without the block.</summary>
    internal string? TrunkResidualName => _mtp?.TrunkResidual;

    /// <summary>
    /// The MTP block over <paramref name="ids"/> [1, seq] at positions <paramref name="position"/>..; row i of <paramref name="h"/> [1, seq, streams * n_embd] is the residual at the position BEFORE token i
    /// (zero before position 0): the trunk's, or the block's own from the draft before. Returns the logits for the token after the last of <paramref name="ids"/>, and the block's residual of every row. Both stay
    /// valid until the next call, unless one is passed back in. Needs <see cref="EnableGGUFDecode"/>.
    /// </summary>
    internal async Task<(Tensor Logits, Tensor Residual)> RunMtpAsync(Tensor ids, Tensor h, int position)
    {
        var m = _mtp ?? throw new InvalidOperationException("The session was loaded without an MTP block (withMtp).");
        if (m.Kv == null) throw new InvalidOperationException("Call EnableGGUFDecode(cache) before RunMtpAsync.");
        var inputs = new Dictionary<string, Tensor> { ["input_ids"] = ids, [GGUFGraphBuilder.MtpResidualInput] = h };
        int seq = ids.Shape[^1];
        if (!m.BySeq.TryGetValue(seq, out var exec)) m.BySeq[seq] = exec = CompileForShapes(m.Graph, m.ConstSeed, m.FloatSeed, null, inputs);
        exec.ForgetPriorRunOutputs();
        m.ReturnHeld(h);
        var before = _registry.RecurrentState;
        exec.DecodeKVCache = m.Kv; exec.DecodePastLen = position; _registry.RecurrentState = m.State;
        try
        {
            var o = await exec.RunAsync(inputs).ConfigureAwait(false);
            foreach (var t in o.Values) m.Held.Add((exec, t));
            return (o[GGUFGraphBuilder.MtpLogits], o[m.OwnResidual]);
        }
        finally { exec.DecodeKVCache = null; _registry.RecurrentState = before; }
    }

    /// <summary>Notes the MTP block's state after the tokens it has seen with the trunk's residual; <see cref="TakeBackMtp"/> returns to it after the drafts, which it has seen with its own.</summary>
    internal void KeepMtp() => _mtp!.State!.Save(ref _mtp.Kept);
    internal void TakeBackMtp() => _mtp!.State!.RestoreSnapshot(_mtp.Kept!);

    private sealed class MtpBlock : IDisposable
    {
        public readonly ModelGraph Graph;
        public readonly Dictionary<string, int[]> ConstSeed = new();
        public readonly Dictionary<string, float[]> FloatSeed = new();
        public readonly string TrunkResidual, OwnResidual;
        public readonly Dictionary<int, GraphExecutor> BySeq = new();
        public readonly List<(GraphExecutor Executor, Tensor Tensor)> Held = new();
        public GGUFDecodeKVCache? Kv;
        public RecurrentStateCache? State;
        public RecurrentStateCache.Snapshot? Kept;
        private readonly GGUFModel _model;

        public MtpBlock(ModelGraph graph, Dictionary<string, float[]> weights, GGUFModel model)
        {
            Graph = graph; _model = model; TrunkResidual = GGUFGraphBuilder.ResidualName(model); OwnResidual = GGUFGraphBuilder.MtpResidualName(model);
            foreach (var (name, shape) in graph.Initializers)       // small constants, as the loader keeps them for the trunk
            {
                int elems = shape.Aggregate(1, (a, b) => a * b);
                if (elems is <= 0 or > 64 || !weights.TryGetValue(name, out var data) || data.Length == 0) continue;
                FloatSeed[name] = data.ToArray();
                ConstSeed[name] = data.Select(v => v < int.MinValue ? int.MinValue : v > int.MaxValue ? int.MaxValue : (int)v).ToArray();
            }
            foreach (var (name, v) in graph.ConstantData ?? new()) ConstSeed.TryAdd(name, v);
            foreach (var (name, v) in graph.FloatConstantData ?? new()) FloatSeed.TryAdd(name, v);
        }

        /// <summary>A K/V store as long and as precise as the trunk's, and the state of the block's sparse attention.</summary>
        public void Open(Accelerator accelerator, GGUFDecodeKVCache trunk)
        {
            Close();
            var (heads, dims) = GGUFGraphBuilder.GetMtpKvGeometry(_model);
            Kv = new GGUFDecodeKVCache(accelerator, heads, dims, trunk.MaxSeqLen, trunk.Precision);
            State = new RecurrentStateCache(accelerator) { MaxPositions = trunk.MaxSeqLen };
        }

        public void Close() { Kv?.Dispose(); Kv = null; State?.Dispose(); State = null; Kept?.Dispose(); Kept = null; }

        /// <summary>The last call's outputs go back to the pool, except one that is <paramref name="input"/> of the next.</summary>
        public void ReturnHeld(Tensor? input)
        {
            for (int i = Held.Count - 1; i >= 0; i--)
            {
                var (owner, t) = Held[i];
                if (input != null && ReferenceEquals(BufferOf(t), BufferOf(input))) continue;
                owner.ReturnOutputs(new[] { t }); Held.RemoveAt(i);
            }
        }

        public void Dispose()
        {
            Close();
            foreach (var e in BySeq.Values) try { e.Dispose(); } catch { }
            BySeq.Clear();
        }
    }
}
