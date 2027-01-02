using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Graph;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML;

// Speculative decoding: what gives the drafts (a block of the model's own, InferenceSession.Mtp.cs, or a small model beside it, below), and the step of the trunk that checks them. The rounds are InferenceSession.MtpRounds.
public partial class InferenceSession
{
    /// <summary>What guesses the tokens for <see cref="MtpRounds"/>. "Hidden" are the rows of one output of the trunk, which the first draft of a round starts from; later drafts start from the drafter's own.</summary>
    internal interface IDrafter
    {
        /// <summary>The trunk's output with a hidden row for every position a check step ran.</summary>
        string TrunkResidual { get; }
        /// <summary>Drafts can follow the trunk's last token: the drafter knows all it needs of those before.</summary>
        bool Ready { get; }
        /// <summary>The trunk's hidden row at the last position it has run.</summary>
        MemoryBuffer1D<float, Stride1D.Dense>? LastRow { get; }
        /// <summary>The first draft of a round: behind <paramref name="tokens"/>, the last of which is for position <paramref name="fed"/>, the first the trunk has not run. Row i of <paramref name="h"/> is the trunk's hidden row before token i.</summary>
        Task<(Tensor Logits, Tensor Own)> FirstAsync(int[] tokens, Tensor h, int fed);
        /// <summary>The next draft, behind draft <paramref name="token"/> for <paramref name="position"/>, from the last row of what the draft before returned.</summary>
        Task<(Tensor Logits, Tensor Own)> MoreAsync(int token, Tensor own, int fed, int position);
        /// <summary>The drafts of a round are made: the drafter forgets what it has seen since <see cref="FirstAsync"/>.</summary>
        void TakeBack();
        /// <summary>The answer ends behind the first <paramref name="used"/> of <paramref name="tokens"/>, the last round's.</summary>
        Task FinishAsync(int[] tokens, Tensor h, int used, bool ran);
        /// <summary>The drafter gives all drafts of a round in one go (<see cref="DraftAsync"/>), and the step that checks them can be recorded.</summary>
        bool Chains => false;
        /// <summary><paramref name="count"/> drafts and what it gives each, all queued at once: the device takes the best token of one for the next. In place of <see cref="FirstAsync"/> and <see cref="MoreAsync"/>. <paramref name="record"/>: worth a
        /// recording, if there is none yet.</summary>
        Task<(int Token, double Chance)[]> DraftAsync(int token, Tensor h, int fed, int count, bool record) => throw new NotSupportedException("one draft at a time");
        /// <summary><see cref="DraftAsync"/> from its recording, its tokens copied to <paramref name="to"/>: the token itself, then the drafts. Nothing is read. False, and nothing queued: there is no such recording here.</summary>
        Task<bool> QueueDraftsAsync(int token, Tensor h, int fed, int count, ArrayView1D<float, Stride1D.Dense> to) => Task.FromResult(false);
        /// <summary><see cref="QueueDraftsAsync"/> behind a <paramref name="token"/> that is on the device only; the drafts are kept as number <paramref name="slot"/> for <see cref="ReadProbesAsync"/>.</summary>
        Task<bool> QueueProbeAsync(ArrayView1D<float, Stride1D.Dense> token, Tensor h, int fed, int count, int slot) => Task.FromResult(false);
        /// <summary>The <paramref name="count"/> drafts of probe <paramref name="slot"/>.</summary>
        Task<int[]> ReadProbesAsync(int slot, int count) => throw new NotSupportedException("one draft at a time");
        /// <summary>The drafts of the last <see cref="QueueDraftsAsync"/>, and what the drafter gives each.</summary>
        Task<(int Token, double Chance)[]> ReadDraftsAsync(int count) => throw new NotSupportedException("one draft at a time");
    }

    internal IDrafter? Drafter => _assistant != null ? _assistant : _mtp;

    /// <summary>The session can draft: with its model's own block (<see cref="HasMtp"/>) or with a draft model beside it (<see cref="AttachDraftModel"/>).</summary>
    public bool HasDrafts => Drafter != null;
    /// <summary>Drafts can follow the last token that ran (it ran with <see cref="MtpFollows"/>).</summary>
    internal bool DraftsReady => Drafter is { Ready: true };

    // ---- the check step ----

    /// <summary>The K/V store is another one from now on, or none: recorded rounds end.</summary>
    internal void ForgetRecordedRounds() { _checks?.Forget(); _assistant?.Forget(); }
    /// <summary>An answer begins: what could not be recorded in the last one may be tried again (<see cref="RecordingTries"/>).</summary>
    internal void TryRecordingAgain() { _checks?.Tries.NewAnswer(); _assistant?.NewAnswer(); }
    /// <summary><see cref="FusedDequantMatMul.TokensAlike"/> of this session.</summary>
    internal bool TokensAlike { get => _registry.FusedDequant.TokensAlike; set => _registry.FusedDequant.TokensAlike = value; }
    /// <summary>Diagnostics (WebGPU): the recorded drafts and the recorded check once more, timed on the device by kernel (<see cref="global::SpawnDev.ILGPU.WebGPU.WebGPUDispatchPlan.ReplayTimedAsync"/>). Not while an answer is written.</summary>
    internal async Task<(string? Drafts, string? Check)> TimeRoundAsync()
        => (_assistant?.Recording is WebGPUDecodeCapture d ? await d.TimedAsync() : null, _checks?.Recorded.OrderByDescending(r => r.Key).Select(r => r.Value).FirstOrDefault() is WebGPUDecodeCapture c ? await c.TimedAsync() : null);
    /// <summary>Tests: how many recordings the rounds have.</summary>
    internal bool RoundsKnown => _checks?.Costs is { } c && c.Known(1) && c.Known(new MtpRounds(this).Most + 1);
    internal int RecordedRounds => (_checks?.Recorded.Count ?? 0) + (_assistant?.Recorded == true ? 1 : 0);

    private CheckSteps? _checks;
    /// <summary>The executors of this session that only rounds of drafts use.</summary>
    private IEnumerable<GraphExecutor> DraftingExecutors => (_checks?.ByRows.Values ?? Enumerable.Empty<GraphExecutor>()).Concat(_assistant?.Gather is { } g ? new[] { g } : Array.Empty<GraphExecutor>());

    /// <summary>The trunk with logits for every row, compiled for each number of rows, and what reads the best token of each.</summary>
    /// <summary>What drafting holds on the device: the draft model with its weights, and the executors of drafts and checks (<see cref="DeviceBytes"/>).</summary>
    private void CollectDraftingBuffers(HashSet<MemoryBuffer> buffers)
    {
        foreach (var e in DraftingExecutors) e.CollectDeviceBuffers(buffers);
        if (_mtp != null) foreach (var e in _mtp.BySeq.Values) e.CollectDeviceBuffers(buffers);
        _assistant?.Model.CollectDeviceBuffers(buffers);
    }

    private sealed class CheckSteps(ModelGraph trunk) : IDisposable
    {
        public readonly ModelGraph Graph = WithEveryRow(trunk);
        public readonly Dictionary<int, GraphExecutor> ByRows = new();
        private TopChance? _top;
        public TopChance Top(Accelerator accelerator) => _top ??= new TopChance(accelerator);
        /// <summary>The recorded step for each number of rows (CUDA, WebGPU); false: it could not be recorded, or cannot any more.</summary>
        public readonly Dictionary<int, IRecordedRound> Recorded = new(); public bool Records => Tries.May; public readonly RecordingTries Tries = new();
        /// <summary>What rounds cost here (<see cref="MtpRounds.Weighs"/>).</summary>
        public readonly RoundCosts Costs = new();
        /// <summary>The recordings go: they write into the K/V store they were made with.</summary>
        public void Forget() { foreach (var r in Recorded.Values) r.Dispose(); Recorded.Clear(); Tries.Reset(); }
        /// <summary>The best token of each row of the last check (<see cref="TopChance.Queue"/>).</summary>
        public MemoryBuffer1D<float, Stride1D.Dense>? Best;

        /// <summary>The trunk without the slices that leave the last position to the head and to the blocks before it (<see cref="GGUFGraphBuilder.LastRowSlices"/>): logits for every row.</summary>
        private static ModelGraph WithEveryRow(ModelGraph trunk)
        {
            var g = new ModelGraph { Name = trunk.Name + " (check step)", Initializers = trunk.Initializers };
            var whole = trunk.Nodes.Where(n => n.OpType == "Slice" && GGUFGraphBuilder.LastRowSlices.Contains(n.Outputs[0])).ToDictionary(n => n.Outputs[0], n => n.Inputs[0]);
            string Whole(string name) { while (whole.TryGetValue(name, out var from)) name = from; return name; }
            foreach (var n in trunk.Nodes)
                if (!whole.ContainsKey(n.Outputs[0])) g.Nodes.Add(new GraphNode { OpType = n.OpType, Inputs = n.Inputs.Select(Whole).ToList(), Outputs = n.Outputs.ToList(), Attributes = n.Attributes });
            foreach (var i in trunk.Inputs) g.Inputs.Add(new GraphValueInfo { Name = i.Name, Shape = i.Shape.ToArray() });
            foreach (var o in trunk.Outputs) g.Outputs.Add(new GraphValueInfo { Name = o.Name, Shape = o.Shape.ToArray() });
            return g;
        }

        public void Dispose() { foreach (var e in ByRows.Values) try { e.Dispose(); } catch { } ByRows.Clear(); Forget(); Best?.Dispose(); Best = null; _top?.Dispose(); _top = null; }
    }

    /// <summary>
    /// A decode step of a few tokens of which only the first ones may turn out right: like <see cref="RunDecodeStepAsync(Dictionary{string, Tensor})"/>, but the logits have a row for EVERY token, and <see cref="TakeBackDecode"/> can undo the
    /// last tokens of it. At most <see cref="FusedDequantMatMul.RowsMax"/> tokens.
    /// </summary>
    internal async Task<Dictionary<string, Tensor>> RunCheckStepAsync(Tensor ids)
    {
        var checks = _checks ?? throw new InvalidOperationException("The session was loaded without anything that drafts.");
        int seq = ids.Shape[^1];
        if (_decodeCache == null) throw new InvalidOperationException("Call EnableGGUFDecode(cache) before RunCheckStepAsync.");
        if (seq < 1 || seq > FusedDequantMatMul.RowsMax) throw new ArgumentOutOfRangeException(nameof(ids), $"{seq} tokens, a check step takes 1 to {FusedDequantMatMul.RowsMax}");
        CheckContextLength((long)DecodePastLen + seq); await RoomForAsync((long)DecodePastLen + seq).ConfigureAwait(false);
        var inputs = new Dictionary<string, Tensor> { ["input_ids"] = ids };
        if (!checks.ByRows.TryGetValue(seq, out var exec)) checks.ByRows[seq] = exec = CompileForShapes(checks.Graph, _recompileConstSeed, _recompileFloatSeed, null, inputs);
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

    /// <summary>
    /// A check step (<see cref="RunCheckStepAsync"/>) and the best token of each of its rows, with one wait for the device. On CUDA and WebGPU it is recorded once for its number of rows and replayed from then on, when <paramref name="record"/> says that it
    /// comes often enough: a step takes about half the time then.
    /// </summary>
    internal async Task<(IReadOnlyDictionary<string, Tensor> Outputs, (int Token, double Chance)[] Best)> CheckAsync(int[] tokens, bool record)
    {
        var checks = _checks ?? throw new InvalidOperationException("The session was loaded without anything that drafts."); int rows = tokens.Length, at = DecodePastLen; var top = checks.Top(_accelerator);
        var best = checks.Best ??= _accelerator.Allocate1D<float>(3 * FusedDequantMatMul.RowsMax); var values = Array.ConvertAll(tokens, t => (float)t); IReadOnlyDictionary<string, Tensor> outputs;
        void Rank(Dictionary<string, Tensor> o) { var l = o["logits"]; int vocab = l.Shape[^1]; long all = (long)rows * vocab; top.Queue(l.Data.SubView(l.ElementCount - all, all), rows, vocab, best.View); }
        if (checks.Recorded.TryGetValue(rows, out var made) && !made.Fits(this) && at + rows <= DecodeCapacity) { await _accelerator.SynchronizeAsync().ConfigureAwait(false); checks.Recorded.Remove(rows); made.Dispose(); made = null; }
        if (made != null && made.Fits(this)) { await made.ReplayAsync(values, at); outputs = made.RecordedOutputs; }
        else if (record && checks.Records && IRecordedRound.CanStart(this, rows))
        {
            made = await CudaDecodeCapture.OrNoneAsync(() => IRecordedRound.TryCaptureAsync(this, values, i => RunCheckStepAsync(i["input_ids"]), Rank, rows), checks.Tries);
            if (made != null) { checks.Recorded[rows] = made; outputs = made.StepOutputs; } else outputs = await DirectAsync();
        }
        else outputs = await DirectAsync();
        var host = await best.CopyToHostAsync<float>(0, 3 * rows).ConfigureAwait(false);
        return (outputs, Enumerable.Range(0, rows).Select(r => TopChance.Of(host.AsSpan(3 * r, 3))).ToArray());

        async Task<IReadOnlyDictionary<string, Tensor>> DirectAsync()
        {
            using var ids = _accelerator.Allocate1D(values); var o = await RunCheckStepAsync(new Tensor(ids.View, new[] { 1, rows }, "input_ids")); Rank(o); return o;
        }
    }

    /// <summary>
    /// A round's drafts and the check of all of them, queued together from their recordings: the check takes the drafts from the device, so it does not wait until the host has read them. Null, and nothing queued, where one of the two is not
    /// recorded for this cursor or needs its tokens on the host.
    /// </summary>
    internal async Task<((int Token, double Chance)[] Drafts, IReadOnlyDictionary<string, Tensor> Outputs, (int Token, double Chance)[] Best)?> DraftAndCheckAsync(int last, Tensor h, int count)
    {
        var checks = _checks!; int rows = count + 1, at = DecodePastLen; if (!checks.Recorded.TryGetValue(rows, out var made) || !made.TakesTokens || !made.Fits(this)) return null;
        if (!await Drafter!.QueueDraftsAsync(last, h, at, count, made.Input).ConfigureAwait(false)) return null;
        await made.ReplayAsync(null, at).ConfigureAwait(false);
        var reading = Drafter.ReadDraftsAsync(count); var host = await checks.Best!.CopyToHostAsync<float>(0, 3 * rows).ConfigureAwait(false);
        return (await reading.ConfigureAwait(false), made.RecordedOutputs, Enumerable.Range(0, rows).Select(r => TopChance.Of(host.AsSpan(3 * r, 3))).ToArray());
    }

    /// <summary>Undoes a check step of <paramref name="seq"/> tokens but for its first <paramref name="keep"/>. K/V rows and block keys go by position: what a later step writes replaces them.</summary>
    internal void TakeBackDecode(int seq, int keep)
    {
        int start = DecodePastLen - seq;
        _registry.RecurrentState = null;
        _recurrentState?.TakeBack(keep, start);
        DecodePastLen = start + keep;
    }

    // ---- a draft model beside the trunk (Gemma 4) ----

    private Assistant? _assistant;

    /// <summary>
    /// Drafts come from <paramref name="drafts"/> from now on, a session of a draft model that was loaded for this session's model (<see cref="GGUFModel.DraftsFor"/>). This session has to give its hidden rows
    /// (<see cref="GGUFModel.GivesHidden"/>, set before it was loaded). It owns the other one from here on.
    /// </summary>
    internal void AttachDraftModel(InferenceSession drafts)
    {
        if (_recompileGraph?.Outputs.Any(o => o.Name == GGUFGraphBuilder.FinalHidden) != true) throw new InvalidOperationException("The session was loaded without the output its draft model starts from (GGUFModel.GivesHidden).");
        if (_mtp != null || _assistant != null) throw new InvalidOperationException("The session drafts already.");
        if (drafts.GgufModel?.DraftsFor != GgufModel) throw new ArgumentException("a draft model that was loaded for another model", nameof(drafts));
        _checks = new CheckSteps(_recompileGraph); _assistant = new Assistant(this, drafts); TokensAlike = _accelerator.AcceleratorType == AcceleratorType.WebGPU;
    }

    /// <summary>A run of this session's model over the K/V store of another one, whose tokens before <paramref name="position"/> it sees.</summary>
    private async Task<Dictionary<string, Tensor>> RunOverStoreAsync(Dictionary<string, Tensor> inputs, GGUFDecodeKVCache store, int position)
    {
        var exec = ResolveExecutor(inputs); BeforeRun(exec, inputs);
        exec.DecodeKVCache = store; exec.DecodePastLen = position;
        try { var o = await exec.RunAsync(inputs).ConfigureAwait(false); _lastRunExecutor = exec; AfterRun(exec, o); return o; }
        finally { exec.DecodeKVCache = null; }
    }

    /// <summary>
    /// Google's draft models for Gemma 4 (<c>gemma4-assistant</c>). The model keeps nothing between tokens: a draft needs the token before it, one hidden row, and the trunk's stored keys and values, so there is nothing to follow and nothing to
    /// take back. All drafts of a round have the same position, that of the token the trunk has chosen and not run yet; the drafts before are only in the hidden row.
    /// </summary>
    private sealed class Assistant : IDrafter, IDisposable
    {
        private readonly InferenceSession _trunk, _model; private readonly ModelGraph _rows; private GraphExecutor? _gather; private int _upto = -1; private MemoryBuffer1D<float, Stride1D.Dense>? _id;
        public string TrunkResidual => GGUFGraphBuilder.FinalHidden;
        public InferenceSession Model => _model;
        public GraphExecutor? Gather => _gather;
        public bool Ready => LastRow != null && _upto == _trunk.DecodePastLen && _upto > 0;
        public MemoryBuffer1D<float, Stride1D.Dense>? LastRow { get; private set; }

        public Assistant(InferenceSession trunk, InferenceSession model)
        {
            _trunk = trunk; _model = model; model.OutputsLiveUntilNextRun = true; model.CacheShapeReadbacks = trunk.CacheShapeReadbacks;
            // the trunk's own way from a token to its row of the table, factor and all
            var graph = trunk._recompileGraph!; _rows = new ModelGraph { Name = graph.Name + " (token row)" }; string? at = null;
            foreach (var n in graph.Nodes)
                if (at == null ? n.OpType == "Gather" && n.Inputs.Contains("input_ids") : n.OpType == "Mul" && n.Inputs.Contains(at) && n.Inputs.All(i => i == at || graph.Initializers.ContainsKey(i)))
                { _rows.Nodes.Add(n); at = n.Outputs[0]; } else if (at != null) break;
            if (at == null) throw new NotSupportedException($"{graph.Name}: no table of token rows at the start of the graph");
            foreach (string name in _rows.Nodes.SelectMany(n => n.Inputs)) if (graph.Initializers.TryGetValue(name, out var shape)) _rows.Initializers[name] = shape;
            _rows.Inputs.Add(new GraphValueInfo { Name = "input_ids", Shape = new[] { 1, 1 } }); _rows.Outputs.Add(new GraphValueInfo { Name = at, Shape = new[] { 1, 1, (int)trunk.GgufModel!.EmbeddingLength } });
        }

        /// <summary>The trunk has just run a step or a prompt: its hidden row at the last position.</summary>
        public void Note(Tensor h)
        {
            int wide = h.Shape[^1]; LastRow ??= _trunk._accelerator.Allocate1D<float>(wide);
            LastRow.View.CopyFrom(h.Data.SubView(h.ElementCount - wide, wide)); _upto = _trunk.DecodePastLen;
        }

        private Task<(Tensor, Tensor)> RunAsync(int token, Tensor h, int fed) { _id ??= _trunk._accelerator.Allocate1D<float>(1); _id.View.CopyFromCPU(new[] { (float)token }); return RunAsync(h, fed); }

        // the draft behind the token in _id
        private async Task<(Tensor, Tensor)> RunAsync(Tensor h, int fed)
        {
            int wide = h.Shape[^1];
            var ids = new Dictionary<string, Tensor> { ["input_ids"] = new(_id!.View, new[] { 1, 1 }, "input_ids") };
            _gather ??= _trunk.CompileForShapes(_rows, _trunk._recompileConstSeed, _trunk._recompileFloatSeed, null, ids);
            _gather.ForgetPriorRunOutputs(); var row = await _gather.RunAsync(ids).ConfigureAwait(false);
            try
            {
                var o = await _model.RunOverStoreAsync(new()
                {
                    [GGUFGraphBuilder.AssistantToken] = new(row.Values.First().Data, new[] { 1, 1, wide }, GGUFGraphBuilder.AssistantToken),
                    [GGUFGraphBuilder.AssistantState] = new(h.Data.SubView(h.ElementCount - wide, wide), new[] { 1, 1, wide }, GGUFGraphBuilder.AssistantState),
                }, _trunk._decodeCache!, fed).ConfigureAwait(false);
                return (o["logits"], o[GGUFGraphBuilder.AssistantHidden]);
            }
            finally { _gather.ReturnOutputs(row.Values); }
        }

        public Task<(Tensor Logits, Tensor Own)> FirstAsync(int[] tokens, Tensor h, int fed) => RunAsync(tokens[^1], h, fed)!;
        public Task<(Tensor Logits, Tensor Own)> MoreAsync(int token, Tensor own, int fed, int position) => RunAsync(token, own, fed)!;
        public void TakeBack() { }

        // ---- a round's drafts in one go
        private const int Apart = 64;        // values from one draft's result to the next: a binding of its own on WebGPU
        private MemoryBuffer1D<float, Stride1D.Dense>? _start, _state, _drafts; private IRecordedRound? _recorded; private int _count; private readonly RecordingTries _tries = new();
        public bool Chains => true;
        public bool Recorded => _recorded != null;
        public IRecordedRound? Recording => _recorded;
        public void Forget() { _recorded?.Dispose(); _recorded = null; _tries.Reset(); }
        public void NewAnswer() => _tries.NewAnswer();

        // `count` drafts behind the token in `first` and the hidden row in _start: queued and not waited for
        private async Task<Dictionary<string, Tensor>> ChainAsync(Tensor first, int fed, int count)
        {
            var top = _trunk._checks!.Top(_trunk._accelerator); var h = new Tensor(_state!.View, new[] { 1, 1, (int)_state.Length }, "h"); Dictionary<string, Tensor> last = new();
            _id!.View.CopyFrom(first.Data.SubView(0, 1)); _state.View.CopyFrom(_start!.View);
            for (int k = 0; k < count; k++)
            {
                var (logits, own) = await RunAsync(h, fed); int vocab = logits.Shape[^1]; var result = _drafts!.View.SubView(k * Apart, 3);
                top.Queue(logits.Data.SubView(logits.ElementCount - vocab, vocab), 1, vocab, result); last["logits"] = logits;
                if (k < count - 1) { _id.View.CopyFrom(_drafts.View.SubView(k * Apart + 1, 1)); _state.View.CopyFrom(own.Data.SubView(own.ElementCount - _state.Length, _state.Length)); }
            }
            return last;
        }

        public async Task<(int Token, double Chance)[]> DraftAsync(int token, Tensor h, int fed, int count, bool record)
        {
            var a = _trunk._accelerator; int wide = h.Shape[^1]; _id ??= a.Allocate1D<float>(1); _start ??= a.Allocate1D<float>(wide); _state ??= a.Allocate1D<float>(wide); _drafts ??= a.Allocate1D<float>(FusedDequantMatMul.RowsMax * Apart);
            _start.View.CopyFrom(h.Data.SubView(h.ElementCount - wide, wide)); var first = new[] { (float)token };
            if (_recorded != null && (_count == count ? !_recorded.Fits(_trunk) : record)) { await a.SynchronizeAsync().ConfigureAwait(false); _recorded.Dispose(); _recorded = null; }
            if (_recorded != null && _count == count) await _recorded.ReplayAsync(first, fed);
            else if (record && _recorded == null && _tries.May && IRecordedRound.CanStart(_trunk))
            {
                _recorded = await CudaDecodeCapture.OrNoneAsync(() => IRecordedRound.TryCaptureAsync(_trunk, first, i => ChainAsync(i["input_ids"], _trunk.DecodePastLen, count), null, 0, _model), _tries); _count = count;
                if (_recorded == null) await DirectAsync();
            }
            else await DirectAsync();
            return await ReadDraftsAsync(count).ConfigureAwait(false);

            async Task DirectAsync() { using var id = a.Allocate1D(first); await ChainAsync(new Tensor(id.View, new[] { 1, 1 }, "input_ids"), fed, count); }
        }

        public async Task<bool> QueueDraftsAsync(int token, Tensor h, int fed, int count, ArrayView1D<float, Stride1D.Dense> to)
        {
            if (_recorded == null || _count != count || !_recorded.Fits(_trunk)) return false;
            int wide = h.Shape[^1]; _start!.View.CopyFrom(h.Data.SubView(h.ElementCount - wide, wide)); await _recorded.ReplayAsync(new[] { (float)token }, fed).ConfigureAwait(false);
            to.SubView(0, 1).CopyFrom(_recorded.Input.SubView(0, 1)); for (int k = 0; k < count; k++) to.SubView(k + 1, 1).CopyFrom(_drafts!.View.SubView(k * Apart + 1, 1));
            return true;
        }

        private MemoryBuffer1D<float, Stride1D.Dense>? _probed;
        public async Task<bool> QueueProbeAsync(ArrayView1D<float, Stride1D.Dense> token, Tensor h, int fed, int count, int slot)
        {
            if (_recorded == null || _count != count || !_recorded.TakesTokens || !_recorded.Fits(_trunk)) return false;
            int wide = h.Shape[^1]; _probed ??= _trunk._accelerator.Allocate1D<float>(4 * FusedDequantMatMul.RowsMax);
            _start!.View.CopyFrom(h.Data.SubView(h.ElementCount - wide, wide)); _recorded.Input.SubView(0, 1).CopyFrom(token.SubView(0, 1)); await _recorded.ReplayAsync(null, fed).ConfigureAwait(false);
            for (int k = 0; k < count; k++) _probed.View.SubView(slot * count + k, 1).CopyFrom(_drafts!.View.SubView(k * Apart + 1, 1));
            return true;
        }
        public async Task<int[]> ReadProbesAsync(int slot, int count) => Array.ConvertAll(await _probed!.CopyToHostAsync<float>(slot * count, count).ConfigureAwait(false), v => (int)v);

        public async Task<(int Token, double Chance)[]> ReadDraftsAsync(int count)
        {
            var host = await _drafts!.CopyToHostAsync<float>(0, count * Apart).ConfigureAwait(false);
            return Enumerable.Range(0, count).Select(k => TopChance.Of(host.AsSpan(k * Apart, 3))).ToArray();
        }

        public Task FinishAsync(int[] tokens, Tensor h, int used, bool ran) { _upto = -1; return Task.CompletedTask; }       // the next answer begins with a prompt, which gives a row of its own

        public void Dispose() { _recorded?.Dispose(); _recorded = null; _start?.Dispose(); _state?.Dispose(); _drafts?.Dispose(); _probed?.Dispose(); _start = _state = _drafts = _probed = null; _gather?.Dispose(); _gather = null; LastRow?.Dispose(); LastRow = null; _id?.Dispose(); _id = null; _model.Dispose(); }
    }
}
