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

    /// <summary>What the MTP block takes on the device beside its weights (<see cref="ModelNeeds"/>).</summary>
    internal static long DraftBytes(GGUFModel model, int contextTokens, KVCachePrecision precision) => MtpBlock.DeviceBytes(model, contextTokens, precision);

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
        if (!m.BySeq.TryGetValue(seq, out var exec))
        {
            // a round has at most a few tokens; prompts come in any length, and only the last one's executor is kept
            foreach (int old in m.BySeq.Keys.Where(k => k > FusedDequantMatMul.RowsMax).ToArray())
                if (seq > FusedDequantMatMul.RowsMax && m.BySeq.Remove(old, out var e)) { m.ReturnHeld(null, e); e.Dispose(); }
            m.BySeq[seq] = exec = CompileForShapes(m.Graph, m.ConstSeed, m.FloatSeed, null, inputs);
        }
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

    // ---- the block keeps up with the trunk ----

    /// <summary>While true, the trunk's decode steps and prompts also run through the MTP block, so that drafts can follow (<see cref="MtpReady"/>). A caller sets it for the prompt; rounds do it themselves.</summary>
    internal bool MtpFollows { get; set; }

    /// <summary>True when the MTP block has seen every token the trunk has: drafts can start. False after steps without <see cref="MtpFollows"/>, until <see cref="ResetGGUFDecode"/>.</summary>
    internal bool MtpReady => _mtp is { Kv: not null } m && m.Upto == DecodePastLen;

    /// <summary>The MTP block over tokens the trunk has just run at <paramref name="position"/>.., from the trunk's residual <paramref name="h"/> of the same rows: each token takes the row before it, the first the
    /// last row of the step before (<see cref="MtpBlock.LastRow"/>).</summary>
    private async Task FollowMtpAsync(Tensor ids, Tensor h, int position)
    {
        var m = _mtp!; int seq = ids.Shape[^1], wide = h.Shape[^1];
        if (m.Upto != position) return;                 // tokens are missing: the block's store would have holes
        if (m.LastRow == null || m.LastRow.Length != wide) { m.LastRow?.Dispose(); m.LastRow = _accelerator.Allocate1D<float>(wide); }
        using (var before = _accelerator.Allocate1D<float>((long)seq * wide))
        {
            if (position == 0) before.View.SubView(0, wide).MemSetToZero(); else before.View.SubView(0, wide).CopyFrom(m.LastRow.View);
            if (seq > 1) before.View.SubView(wide, (seq - 1L) * wide).CopyFrom(h.Data.SubView(0, (seq - 1L) * wide));
            await RunMtpAsync(ids, new Tensor(before.View, new[] { 1, seq, wide }, "h"), position).ConfigureAwait(false);
            await _accelerator.SynchronizeAsync().ConfigureAwait(false);        // before its input is freed
        }
        m.LastRow.View.CopyFrom(h.Data.SubView((seq - 1L) * wide, wide));
        m.Upto = position + seq;
    }

    // ---- a round: draft, check, keep what is right ----

    /// <summary>
    /// A decode step of a few tokens of which only the first ones may turn out right: like <see cref="RunDecodeStepAsync(Dictionary{string, Tensor})"/>, but the logits have a row for EVERY token, and <see cref="TakeBackDecode"/> can undo the
    /// last tokens of it. At most <see cref="FusedDequantMatMul.RowsMax"/> tokens.
    /// </summary>
    internal async Task<Dictionary<string, Tensor>> RunCheckStepAsync(Tensor ids)
    {
        var m = _mtp ?? throw new InvalidOperationException("The session was loaded without an MTP block (withMtp).");
        int seq = ids.Shape[^1];
        if (_decodeCache == null) throw new InvalidOperationException("Call EnableGGUFDecode(cache) before RunCheckStepAsync.");
        if (seq < 1 || seq > FusedDequantMatMul.RowsMax) throw new ArgumentOutOfRangeException(nameof(ids), $"{seq} tokens, a check step takes 1 to {FusedDequantMatMul.RowsMax}");
        CheckContextLength((long)DecodePastLen + seq);
        var inputs = new Dictionary<string, Tensor> { ["input_ids"] = ids };
        if (!m.Checks.TryGetValue(seq, out var exec)) m.Checks[seq] = exec = CompileForShapes(m.CheckGraph, _recompileConstSeed, _recompileFloatSeed, null, inputs);
        exec.DecodeKVCache = _decodeCache; exec.DecodePastLen = DecodePastLen; _registry.RecurrentState = _recurrentState;
        _recurrentState?.KeepNextStep(seq);
        try
        {
            BeforeRun(exec, inputs);
            var o = await exec.RunAsync(inputs).ConfigureAwait(false);
            _lastRunExecutor = exec; AfterRun(exec, o);
            DecodePastLen += seq;
            return o;
        }
        catch { _recurrentState?.Invalidate(); throw; }
        finally { exec.DecodeKVCache = null; _registry.RecurrentState = null; }
    }

    /// <summary>Undoes a check step of <paramref name="seq"/> tokens but for its first <paramref name="keep"/>. K/V rows and block keys go by position: what a later step writes replaces them.</summary>
    internal void TakeBackDecode(int seq, int keep)
    {
        int start = DecodePastLen - seq;
        _registry.RecurrentState = null;
        _recurrentState?.TakeBack(keep, start);
        DecodePastLen = start + keep;
    }

    /// <summary>
    /// Generation with the MTP block's drafts: the tokens are the trunk's own choices, only sooner: its greedy ones, or whatever <see cref="Choose"/> draws from each row of its logits, in order, as without
    /// drafts. A draft counts when it is the token that was chosen; so a sampled answer has the same tokens for the same random numbers. The block drafts on while it gives all its drafts so far a chance of <see cref="Sure"/> to be right
    /// (Plans/qwen4-mtp-2026-12-22.md: no text gets slower that way), at most <see cref="Most"/> tokens; then one step of the trunk checks them. Unsure from the start = a plain decode step.
    /// </summary>
    internal sealed class MtpRounds(InferenceSession session)
    {
        public double Sure { get; set; } = 0.9;
        public int Most { get; set; } = 4;
        /// <summary>Chooses the token of one row of the trunk's logits (row, vocabulary); called for one token after another until one is not the draft. Null: the best one.</summary>
        internal Func<ArrayView1D<float, Stride1D.Dense>, int, Task<int>>? Choose;
        /// <summary>Whether a token ends the answer. Such a draft is not checked, and nothing is drafted behind it: the trunk's own next token is the end if the draft was right.</summary>
        internal Func<int, bool>? Ends;
        /// <summary>Tests: the draft for a position instead of the block's own (which still runs), and every draft of the block in order.</summary>
        internal Func<int, int>? Oracle;
        internal List<int>? Log;
        /// <summary>Steps of the trunk after the prompt, tokens drafted for them, and how many of those were right.</summary>
        public int Steps { get; private set; }
        public int Drafted { get; private set; }
        public int Right { get; private set; }
        /// <summary>Diagnostics: where the rounds' time went, in ms. Launching and waiting are not told apart: a part that only launches shows up in the next one that reads.</summary>
        public double FirstDraftMs, MoreDraftsMs, CheckMs, ReadCheckMs, TakeBackMs;
        private long _mark;
        private void Lap(ref double part) { long now = System.Diagnostics.Stopwatch.GetTimestamp(); part += (now - _mark) * 1000.0 / System.Diagnostics.Stopwatch.Frequency; _mark = now; }

        private int[] _new = Array.Empty<int>();      // emitted by the last round: the MTP block has not seen them, and the trunk all but the last
        private Tensor? _h;                           // the trunk's residual at the positions before them
        private int _step;                            // tokens of the last check step, while some may still be taken back

        /// <summary>Runs the prompt from an empty state (<see cref="ResetGGUFDecode"/>), or on from where the trunk and the block stand together, and returns the first token.</summary>
        public async Task<int> StartAsync(int[] prompt)
        {
            if (!session.HasMtp) throw new InvalidOperationException("The session was loaded without an MTP block (withMtp).");
            if (prompt.Length == 0) throw new ArgumentException("an empty prompt", nameof(prompt));
            using var ids = Upload(prompt);
            Tensor logits;
            session.MtpFollows = true;
            try { logits = (await session.RunDecodeStepAsync(new() { ["input_ids"] = ids.Tensor }).ConfigureAwait(false))["logits"]; }
            finally { session.MtpFollows = false; }
            int vocab = logits.Shape[^1];
            int first = Choose == null ? (await TopAsync(logits, 1).ConfigureAwait(false))[0].Token
                : await Choose(logits.Data.SubView(logits.ElementCount - vocab, vocab), vocab).ConfigureAwait(false);
            Begin(first);
            return first;
        }

        /// <summary>Drafts follow <paramref name="first"/>, a token the trunk has given but not run. Needs <see cref="MtpReady"/>.</summary>
        public void Begin(int first)
        {
            if (!session.MtpReady) throw new InvalidOperationException("The MTP block has not seen every token the trunk has: run the prompt with MtpFollows.");
            if (!session.OutputsLiveUntilNextRun) throw new InvalidOperationException("Drafts need OutputsLiveUntilNextRun: the residual of a step is read after it.");
            var row = session._mtp!.LastRow!;
            Steps = Drafted = Right = 0; _step = 0;
            _new = new[] { first }; _h = new Tensor(row.View, new[] { 1, 1, (int)row.Length }, "h");
        }

        /// <summary>
        /// The end, after the caller has used only the first <paramref name="used"/> tokens of the last round (a stop token, the length): trunk and block hold what they would after plain decoding, every token
        /// but the last used one, so the next prompt can go on from there.
        /// </summary>
        public async Task FinishAsync(int used)
        {
            if (_h == null) return;
            if (used < 1 || used > _new.Length) throw new ArgumentOutOfRangeException(nameof(used), $"{used} of {_new.Length} tokens");
            Settle(used);
            var m = session._mtp!; int wide = _h.Shape[^1];
            if (_ran)
            {
                if (used > 1)
                {
                    using var ids = Upload(_new[..(used - 1)]);
                    await session.RunMtpAsync(ids.Tensor, new Tensor(_h.Data.SubView(0, (used - 1L) * wide), new[] { 1, used - 1, wide }, "h"), session.DecodePastLen - (used - 1)).ConfigureAwait(false);
                    await session._accelerator.SynchronizeAsync().ConfigureAwait(false);
                }
                m.LastRow!.View.CopyFrom(_h.Data.SubView((used - 1L) * wide, wide));
            }
            m.Upto = session.DecodePastLen; _h = null; _new = Array.Empty<int>(); _ran = false;
        }
        private bool _ran;      // a round has run since Begin

        // the check step of the last round, cut to the rows that gave its first `used` tokens
        private void Settle(int used) { if (_step > 1) session.TakeBackDecode(_step, used); _step = 0; }

        /// <summary>The next one to <see cref="Most"/> + 1 tokens, never more than <paramref name="wanted"/>, what the answer can still take. All tokens of the round before count as used.</summary>
        public async Task<int[]> NextAsync(int wanted = int.MaxValue)
        {
            if (_h == null) throw new InvalidOperationException("StartAsync or Begin first.");
            _mark = System.Diagnostics.Stopwatch.GetTimestamp();
            Settle(_new.Length);
            Lap(ref TakeBackMs);
            int fed = session.DecodePastLen, last = _new[^1], wide = _h.Shape[^1], n = _new.Length;       // positions 0 .. fed - 1 have run; last is for position fed
            // the tokens of the last round with the trunk's residual: what the block keeps
            int most = Math.Min(Math.Min(Most, wanted - 1), session._decodeCache!.MaxSeqLen - fed - 1);       // the check step's last row needs room
            using var ids = Upload(_new);
            var (logits, own) = await session.RunMtpAsync(ids.Tensor, new Tensor(_h.Data.SubView(0, (long)n * wide), new[] { 1, n, wide }, "h"), fed + 1 - n).ConfigureAwait(false);
            session.KeepMtp();
            var drafts = new List<int> { last }; double chance = 1; bool alone = false;
            for (int k = 0; ; k++)
            {
                var (token, sure) = (await TopAsync(logits, 1).ConfigureAwait(false))[0];
                if (k == 0) Lap(ref FirstDraftMs); else Lap(ref MoreDraftsMs);
                Log?.Add(token);
                if (Oracle != null) (token, sure) = (Oracle(fed + 1 + k), 1);
                chance *= sure;
                if (chance < Sure || most < 1 || Ends?.Invoke(token) == true) break;
                drafts.Add(token);
                if (drafts.Count > most) break;
                using var one = Upload(new[] { token });
                int row = own.Shape[^2] - 1;
                (logits, own) = await session.RunMtpAsync(one.Tensor, new Tensor(own.Data.SubView((long)row * wide, wide), new[] { 1, 1, wide }, "h"), fed + 1 + k).ConfigureAwait(false);
                alone = true;
            }
            if (alone) session.TakeBackMtp();

            int m = drafts.Count; Steps++; Drafted += m - 1;
            using var step = Upload(drafts.ToArray());
            var o = m == 1 ? await session.RunDecodeStepAsync(new() { ["input_ids"] = step.Tensor }).ConfigureAwait(false) : await session.RunCheckStepAsync(step.Tensor).ConfigureAwait(false);
            await session._accelerator.SynchronizeAsync().ConfigureAwait(false); Lap(ref CheckMs);
            int right = 0, next;
            if (Choose == null)
            {
                var best = await TopAsync(o["logits"], m).ConfigureAwait(false);
                while (right < m - 1 && best[right].Token == drafts[right + 1]) right++;
                next = best[right].Token;
            }
            else
            {
                var l = o["logits"]; int vocab = l.Shape[^1]; long at = l.ElementCount - (long)m * vocab;
                while (true)
                {
                    next = await Choose(l.Data.SubView(at + (long)right * vocab, vocab), vocab).ConfigureAwait(false);
                    if (right == m - 1 || next != drafts[right + 1]) break;
                    right++;
                }
            }
            Lap(ref ReadCheckMs);
            Right += right;
            _step = m; _ran = true;         // the wrong ones are taken back when it is known how many of the right ones are used
            _new = drafts.Skip(1).Take(right).Append(next).ToArray(); _h = o[session.TrunkResidualName!];
            return _new;
        }

        private sealed class Ids(MemoryBuffer1D<float, Stride1D.Dense> buffer, int n) : IDisposable
        {
            public Tensor Tensor { get; } = new(buffer.View, new[] { 1, n }, "input_ids");
            public void Dispose() => buffer.Dispose();
        }
        private Ids Upload(int[] ids) => new(session._accelerator.Allocate1D(Array.ConvertAll(ids, i => (float)i)), ids.Length);

        // the best token of each of the last rows, and its chance
        private Task<(int Token, double Chance)[]> TopAsync(Tensor logits, int rows)
        {
            int vocab = logits.Shape[^1]; long all = (long)rows * vocab;
            return session._mtp!.Top(session._accelerator).TopAsync(logits.Data.SubView(logits.ElementCount - all, all), rows, vocab)!;
        }
    }

    private sealed class MtpBlock : IDisposable
    {
        public readonly ModelGraph Graph, CheckGraph;
        public readonly Dictionary<int, GraphExecutor> Checks = new();
        public readonly Dictionary<string, int[]> ConstSeed = new();
        public readonly Dictionary<string, float[]> FloatSeed = new();
        public readonly string TrunkResidual, OwnResidual;
        public readonly Dictionary<int, GraphExecutor> BySeq = new();
        public readonly List<(GraphExecutor Executor, Tensor Tensor)> Held = new();
        public GGUFDecodeKVCache? Kv;
        public RecurrentStateCache? State;
        public RecurrentStateCache.Snapshot? Kept;
        private TopChance? _top;
        /// <summary>Tokens the block has seen (with the trunk's residual), and the trunk's residual at the last of them.</summary>
        public int Upto;
        public MemoryBuffer1D<float, Stride1D.Dense>? LastRow;
        public TopChance Top(Accelerator accelerator) => _top ??= new TopChance(accelerator);
        private readonly GGUFModel _model;

        public MtpBlock(ModelGraph graph, ModelGraph trunk, Dictionary<string, float[]> weights, GGUFModel model)
        {
            CheckGraph = WithEveryRow(trunk);
            Graph = graph; _model = model; TrunkResidual = GGUFGraphBuilder.ResidualName(model); OwnResidual = GGUFGraphBuilder.MtpResidualName(model);
            foreach (var (name, shape) in graph.Initializers)       // small constants, as the loader keeps them for the trunk
            {
                int elems = TensorHelpers.ElementCount(shape);
                if (elems is <= 0 or > 64 || !weights.TryGetValue(name, out var data) || data.Length == 0) continue;
                FloatSeed[name] = data.ToArray();
                ConstSeed[name] = data.Select(v => v < int.MinValue ? int.MinValue : v > int.MaxValue ? int.MaxValue : (int)v).ToArray();
            }
            foreach (var (name, v) in graph.ConstantData ?? new()) ConstSeed.TryAdd(name, v);
            foreach (var (name, v) in graph.FloatConstantData ?? new()) FloatSeed.TryAdd(name, v);
        }

        /// <summary>The trunk without the slice that leaves the last position to the head: logits for every row.</summary>
        private static ModelGraph WithEveryRow(ModelGraph trunk)
        {
            var g = new ModelGraph { Name = trunk.Name + " (check step)", Initializers = trunk.Initializers };
            var slice = trunk.Nodes.FirstOrDefault(n => n.OpType == "Slice" && n.Outputs[0] == "last_token_hidden");
            foreach (var n in trunk.Nodes)
                if (n != slice) g.Nodes.Add(new GraphNode { OpType = n.OpType, Inputs = n.Inputs.Select(i => slice != null && i == slice.Outputs[0] ? slice.Inputs[0] : i).ToList(), Outputs = n.Outputs.ToList(), Attributes = n.Attributes });
            foreach (var i in trunk.Inputs) g.Inputs.Add(new GraphValueInfo { Name = i.Name, Shape = i.Shape.ToArray() });
            foreach (var o in trunk.Outputs) g.Outputs.Add(new GraphValueInfo { Name = o.Name, Shape = o.Shape.ToArray() });
            return g;
        }

        /// <summary>What the block takes on the device beside its weights: its K/V store, and the trunk's residual [seq, streams * n_embd] of all parts of a prompt that run together, with one shifted copy.</summary>
        public static long DeviceBytes(GGUFModel model, int contextTokens, KVCachePrecision precision)
        {
            var (heads, dims) = GGUFGraphBuilder.GetMtpKvGeometry(model);
            long kv = 2L * heads[^1] * dims[^1] * contextTokens * (precision == KVCachePrecision.F32 ? 4 : 2);
            long wide = 4L * model.EmbeddingLength * model.GetMetadataInt($"{model.Architecture}.hyper_connection.count", 4);
            return kv + wide * (Math.Min(contextTokens, (long)ExpertStore.PartsTogether * ExpertStore.PromptChunk) + Math.Min(contextTokens, ExpertStore.PromptChunk));
        }

        /// <summary>A K/V store as long and as precise as the trunk's, and the state of the block's sparse attention.</summary>
        public void Open(Accelerator accelerator, GGUFDecodeKVCache trunk)
        {
            Close();
            var (heads, dims) = GGUFGraphBuilder.GetMtpKvGeometry(_model);
            Kv = new GGUFDecodeKVCache(accelerator, heads, dims, trunk.MaxSeqLen, trunk.Precision);
            State = new RecurrentStateCache(accelerator) { MaxPositions = trunk.MaxSeqLen };
            Upto = 0;
        }

        public void Close() { Kv?.Dispose(); Kv = null; State?.Dispose(); State = null; Kept?.Dispose(); Kept = null; }

        /// <summary>The last call's outputs go back to the pool, except one that is <paramref name="input"/> of the next. <paramref name="only"/>: those of one executor.</summary>
        public void ReturnHeld(Tensor? input, GraphExecutor? only = null)
        {
            for (int i = Held.Count - 1; i >= 0; i--)
            {
                var (owner, t) = Held[i];
                if (only != null && owner != only) continue;
                if (input != null && ReferenceEquals(BufferOf(t), BufferOf(input))) continue;
                owner.ReturnOutputs(new[] { t }); Held.RemoveAt(i);
            }
        }

        public void Dispose()
        {
            Close(); LastRow?.Dispose(); LastRow = null;
            foreach (var e in BySeq.Values.Concat(Checks.Values)) try { e.Dispose(); } catch { }
            BySeq.Clear(); Checks.Clear(); _top?.Dispose(); _top = null;
        }
    }
}
