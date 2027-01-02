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

    /// <summary>The trunk's output that drafts start from, for every position of a run: [1, seq, streams * n_embd]. Null when nothing drafts.</summary>
    internal string? TrunkResidualName => Drafter?.TrunkResidual;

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
    /// How long a step of so many tokens takes on this device, in ms: the middle one of eight that ran as they will from then on. Eight are timed three times, in turns with the steps of the other length, and the newest full turn of both counts: right
    /// after loading the per-layer table still comes from the disk and the host's code is not compiled for speed yet, and costs kept from then made later answers slower for good (Gemma 4 E4B: 96 tok/s instead of 107, 109 instead of 131).
    /// After the third turn they stay, so that the choices of later answers depend on the drafts alone.
    /// </summary>
    internal sealed class RoundCosts
    {
        private const int Wanted = 8, Turns = 3; private readonly Dictionary<int, List<double>> _times = new();
        private int Full(int tokens) => _times.TryGetValue(tokens, out var t) ? t.Count / Wanted : 0;
        public bool Known(int tokens) => Full(tokens) > 0;
        /// <summary>What a step of <paramref name="tokens"/> costs, from the last turn that steps of <paramref name="other"/> tokens have been through as well.</summary>
        public double Of(int tokens, int other) { int turn = Math.Max(1, Math.Min(Full(tokens), Full(other))) - 1; return _times[tokens].Skip(turn * Wanted).Take(Wanted).Order().ElementAt(Wanted / 2); }
        /// <summary>It is the turn of steps of <paramref name="tokens"/> to be timed: those of <paramref name="other"/> tokens are a full turn ahead.</summary>
        public bool Behind(int tokens, int other) => Full(tokens) < Full(other);
        /// <summary>Another turn of both is wanted, and steps of <paramref name="tokens"/> begin it.</summary>
        public bool Ready(int tokens, int other) => Full(tokens) < Turns && Full(other) >= Full(tokens);
        /// <summary>How many more steps of <paramref name="tokens"/> its turn wants.</summary>
        public int Missing(int tokens) => Wanted - (_times.TryGetValue(tokens, out var t) ? t.Count % Wanted : 0);
        public void Add(int tokens, double ms) { if (!_times.TryGetValue(tokens, out var t)) _times[tokens] = t = new(); if (t.Count < Turns * Wanted) t.Add(ms); }
        /// <summary>What a round with drafts took lately, in ms (0: none yet), and whether drafts paid when the session last had them: if not, an answer begins without and probes.</summary>
        public double Round; public bool Paid = true;
        public void AddRound(double ms) => Round = Round == 0 ? ms : .8 * Round + .2 * ms;
    }

    /// <summary>
    /// Generation with the MTP block's drafts: the tokens are the trunk's own choices, only sooner: its greedy ones, or whatever <see cref="Choose"/> draws from each row of its logits, in order, as without
    /// drafts. A draft counts when it is the token that was chosen; so a sampled answer has the same tokens for the same random numbers. The block drafts on while it gives all its drafts so far a chance of <see cref="Sure"/> to be right
    /// (Plans/qwen4-mtp-2026-12-22.md: no text gets slower that way), at most <see cref="Most"/> tokens; then one step of the trunk checks them. Unsure from the start = a plain decode step.
    /// </summary>
    internal sealed class MtpRounds(InferenceSession session)
    {
        public double Sure { get; set; } = 0.9;
        /// <summary>
        /// Whether a round of drafts that come all together (<see cref="IDrafter.Chains"/>) weighs what they bring against what they cost, both as measured on this device: unsure drafts are not checked, and when drafts have not paid for a while
        /// there are none for some rounds. False: every round drafts and checks <see cref="Most"/> tokens, or the sure ones of them (<see cref="Sure"/>) where the step is not recorded.
        /// </summary>
        public bool Weighs { get; set; } = true;
        /// <summary>A round whose drafts will most likely be checked queues the check with them, without reading them first (<see cref="DraftAndCheckAsync"/>). False: for measurements.</summary>
        internal static bool ChecksAhead = true;
        /// <summary>Rounds that did.</summary>
        internal int Together;
        private bool _likely; private double _draftMs;      // the last round's drafts were worth their check; what drafts took that were waited for
        private double _gain = 0.5, _expected = 2, _came = 2; private int _pause, _nextPause = 16;
        /// <summary>Rounds without drafts, and rounds whose drafts were not checked.</summary>
        internal int Paused, Unchecked;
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

        // ---- steps without drafts, run by the caller ----

        /// <summary>
        /// The caller runs the steps of rounds without drafts (<see cref="StepsWithout"/>, <see cref="Leave"/>, <see cref="Resume"/>): its steps of one token run ahead of the host, which a round that waits for each token does not. A text whose drafts
        /// do not pay is then as fast as without them. Only for drafts that come all together (<see cref="IDrafter.Chains"/>); a round whose drafts are not worth their check returns no token, and one step of the caller follows.
        /// </summary>
        public bool LeavesSteps { get; set; }
        private bool _one, _unmeasured;
        private bool Leaves => LeavesSteps && Weighs && session.Drafter!.Chains;

        /// <summary>How many steps of one token come before the next round; 0: <see cref="NextAsync"/>. <paramref name="recorded"/>: the caller has a recorded step.</summary>
        public int StepsWithout(int wanted, bool recorded)
        {
            if (_h == null || !Leaves) return 0;
            _probing = false; if (_one) { _one = false; return 1; }
            var checks = session._checks!; var costs = checks.Costs; if (!_begun) { _begun = true; if (ProbesAhead && !costs.Paid && costs.Known(1) && costs.Known(Most + 1)) _pause = FirstPause; }
            int fed = session.DecodePastLen - (_step > 1 ? _step - _new.Length : 0);
            if (Math.Min(wanted - 1, session._decodeCache!.MaxSeqLen - fed - 1) < Most && recorded) return wanted;      // too few for the recorded check
            int measure = !_unmeasured && checks.Records && (recorded || wanted >= FewestTokensToRecordFor) && IRecordedRound.CanStart(session, 1) && (!costs.Known(1) || costs.Ready(1, Most + 1)) ? costs.Missing(1) + (recorded ? 0 : 1) : 0;
            int steps = Math.Min(wanted, Math.Max(_pause, measure)); Probing(steps == _pause ? steps : 0); return steps;
        }

        // ---- probes: whether drafts would pay again, without stopping for them ----
        // A round of drafts that turns out useless costs about 10 ms (Chrome, RTX 4070): the steps that run ahead stop for it. A probe is the drafts alone, queued between two such steps, 4 ms, and the steps behind it show which of them were right.
        /// <summary>False: for measurements.</summary>
        internal static bool ProbesAhead = true;
        /// <summary>Probes, and how many of their drafts were right.</summary>
        internal int Probes, ProbesRight;
        /// <summary>Tests: each probe's position, that of the token its drafts follow, and its drafts.</summary>
        internal List<(int Fed, int[] Drafts)>? ProbeLog;
        private const int FirstPause = 12; private bool _begun, _probing; private readonly List<int> _took = new(); private readonly List<(int From, int Fed, Task<int[]>? Drafts)> _sent = new();
        private void Probing(int steps) { _probing = ProbesAhead && steps >= Most + 2; _took.Clear(); _sent.Clear(); }

        /// <summary>Whether a probe belongs behind the caller's step that is running, with <paramref name="left"/> steps to come, itself included. The last one ends a step before they do, so that they can go on without a gap (<see cref="GoOnAsync"/>), and it is
        /// left out when the first one had no draft right: the most probable case in a text that drafts do not pay for.</summary>
        public bool ProbeDue(int left) => _probing && (left == Most + 2 || left == 2 * Most + 3);
        /// <summary>Queues the drafts behind the caller's last step: its token is in <paramref name="token"/> on the device, or will be, and <paramref name="h"/> is its hidden row. The cursor is behind the step.</summary>
        public async Task ProbeAsync(ArrayView1D<float, Stride1D.Dense> token, Tensor h)
        {
            if (_sent.Count > 0 && await RightAsync(_sent[0]).ConfigureAwait(false) == 0) return;
            if (await session.Drafter!.QueueProbeAsync(token, h, session.DecodePastLen, Most, _sent.Count).ConfigureAwait(false)) _sent.Add((_took.Count, session.DecodePastLen, null));
        }
        /// <summary>The caller's step gave <paramref name="token"/>; <paramref name="onDevice"/>: the one a probe behind it began with. <paramref name="left"/> steps to come, itself included.</summary>
        public void Took(int token, bool onDevice, int left)
        {
            if (!_probing) return;
            if (_sent.Count > 0 && _sent[^1] is { Drafts: null } p && p.From == _took.Count) { if (onDevice) _sent[^1] = p with { Drafts = session.Drafter!.ReadProbesAsync(_sent.Count - 1, Most) }; else _sent.RemoveAt(_sent.Count - 1); }
            _took.Add(token);
        }
        private async Task<int> RightAsync((int From, int Fed, Task<int[]>? Drafts) probe)
        {
            var drafts = await probe.Drafts!.ConfigureAwait(false); int n = 0; while (n < Most && (Oracle?.Invoke(probe.Fed + 1 + n) ?? drafts[n]) == _took[probe.From + 1 + n]) n++;
            return n;
        }
        /// <summary>One step of the caller is left: how many more follow it, because the probes say that drafts do not pay yet. 0: a round comes next.</summary>
        public async Task<int> GoOnAsync(int wanted)
        {
            if (wanted <= 0 || !_probing || _sent.Count == 0) return 0;
            int probes = 0, right = 0; var costs = session._checks!.Costs;
            foreach (var probe in _sent) { probes++; right += await RightAsync(probe).ConfigureAwait(false); ProbeLog?.Add((probe.Fed, await probe.Drafts!.ConfigureAwait(false))); }
            Probes += probes; ProbesRight += right; double round = costs.Round > 0 ? costs.Round : _draftMs + costs.Of(Most + 1, 1);
            if ((double)right / probes + 1 >= round / costs.Of(1, Most + 1)) { _gain = .15; _nextPause = 16; _likely = costs.Paid = true; _probing = false; return 0; }
            costs.Paid = false; int more = Math.Min(_nextPause, wanted); _nextPause = Math.Min(64, 2 * _nextPause); _pause += more; Probing(1 + more); return more;
        }

        /// <summary>The caller goes on with steps of its own: the cursor is where the first of them runs, for the token returned.</summary>
        public int Leave() { Settle(_new.Length); return _new[^1]; }

        /// <summary><paramref name="steps"/> steps of the caller have run, the last one with the hidden row <paramref name="h"/>; it gave <paramref name="next"/>. <paramref name="ms"/>: what each took that ran recorded.</summary>
        public void Resume(int next, Tensor h, int steps, IReadOnlyList<double> ms)
        {
            Steps += steps; Paused += steps; _pause = Math.Max(0, _pause - steps); _step = 0; _ran = true; _new = new[] { next }; _h = h; var costs = session._checks!.Costs;
            bool measuring = !costs.Known(1) || costs.Ready(1, Most + 1); if (measuring && steps > 1 && ms.Count == 0) _unmeasured = true;       // this answer's steps are not recorded: nothing to weigh with
            foreach (double t in ms) if (!costs.Known(1) || costs.Ready(1, Most + 1)) costs.Add(1, t);
        }

        private int[] _new = Array.Empty<int>();      // emitted by the last round: the MTP block has not seen them, and the trunk all but the last
        private Tensor? _h;                           // the trunk's residual at the positions before them
        private int _step;                            // tokens of the last check step, while some may still be taken back

        /// <summary>Runs the prompt from an empty state (<see cref="ResetGGUFDecode"/>), or on from where the trunk and the block stand together, and returns the first token.</summary>
        public async Task<int> StartAsync(int[] prompt)
        {
            if (!session.HasDrafts) throw new InvalidOperationException("The session was loaded without anything that drafts.");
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

        /// <summary>Drafts follow <paramref name="first"/>, a token the trunk has given but not run. Needs <see cref="DraftsReady"/>.</summary>
        public void Begin(int first)
        {
            if (!session.DraftsReady) throw new InvalidOperationException("What drafts has not seen every token the trunk has: run the prompt with MtpFollows.");
            if (!session.OutputsLiveUntilNextRun) throw new InvalidOperationException("Drafts need OutputsLiveUntilNextRun: the residual of a step is read after it.");
            var row = session.Drafter!.LastRow!;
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
            await session.Drafter!.FinishAsync(_new, _h, used, _ran).ConfigureAwait(false);
            _h = null; _new = Array.Empty<int>(); _ran = false;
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
            await session.RoomForAsync(Math.Min(fed + Most + 2L, session._decodeCache.MaxSeqLen)).ConfigureAwait(false);        // the block writes its rows before the trunk does
            var drafter = session.Drafter!;
            if (drafter.Chains) return await NextInOneGoAsync(drafter, last, new Tensor(_h.Data.SubView((n - 1L) * wide, wide), new[] { 1, 1, wide }, "h"), fed, most, wanted).ConfigureAwait(false);
            var (logits, own) = await drafter.FirstAsync(_new, new Tensor(_h.Data.SubView(0, (long)n * wide), new[] { 1, n, wide }, "h"), fed).ConfigureAwait(false);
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
                (logits, own) = await drafter.MoreAsync(token, own, fed, fed + 1 + k).ConfigureAwait(false);
                alone = true;
            }
            if (alone) drafter.TakeBack();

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
            else (right, next) = await ChooseRowsAsync(o["logits"], drafts).ConfigureAwait(false);
            Lap(ref ReadCheckMs);
            Right += right;
            _step = m; _ran = true;         // the wrong ones are taken back when it is known how many of the right ones are used
            _new = drafts.Skip(1).Take(right).Append(next).ToArray(); _h = o[session.TrunkResidualName!];
            return _new;
        }

        /// <summary>Rounds are recorded when the answer may still take so many tokens (<see cref="IRecordedRound"/>). Tests lower it.</summary>
        internal static int FewestTokensToRecordFor = 32;

        // A round whose drafts all come together, and whose check is as good as free for the unsure ones among them: with a recording of the full length they are checked too.
        private async Task<int[]> NextInOneGoAsync(IDrafter drafter, int last, Tensor h, int fed, int most, int wanted)
        {
            var drafts = new List<int> { last }; bool record = wanted >= FewestTokensToRecordFor && (most == Most || Weighs); var checks = session._checks!; var costs = checks.Costs; double hoped = 0, draftMs = 0;
            // the costs of a step of one token are not known yet; or drafts have not paid lately; or the last tokens of an answer, too few for the recorded step
            bool measured = checks.Records && (record || checks.Recorded.ContainsKey(1)) && IRecordedRound.CanStart(session, 1), plain = Weighs && (measured && (!costs.Known(1) || costs.Ready(1, Most + 1)) || _pause > 0 || most < Most && checks.Recorded.ContainsKey(1));
            if (Leaves) plain = false; else if (_pause > 0) _pause--;       // (the caller has run those)
            ((int Token, double Chance)[] Drafts, IReadOnlyDictionary<string, Tensor> Outputs, (int Token, double Chance)[] Best)? both = null; double bothMs = 0;
            if (plain) Paused++;
            else if (most > 0)
            {
                long began = System.Diagnostics.Stopwatch.GetTimestamp();
                if (ChecksAhead && Weighs && _likely && most == Most && Oracle == null && checks.Records && costs.Known(most + 1) && !costs.Behind(most + 1, 1)) both = await session.DraftAndCheckAsync(last, h, most).ConfigureAwait(false);
                if (both != null) { bothMs = System.Diagnostics.Stopwatch.GetElapsedTime(began).TotalMilliseconds; Together++; }
                var made = both?.Drafts ?? await drafter.DraftAsync(last, h, fed, most, record && most == Most).ConfigureAwait(false); if (both == null) _draftMs = draftMs = System.Diagnostics.Stopwatch.GetElapsedTime(began).TotalMilliseconds; double chance = 1; int sure = 0; bool ended = false;
                for (int k = 0; k < most; k++)
                {
                    var (token, own) = made[k]; Log?.Add(token); if (Oracle != null) (token, own) = (Oracle(fed + 1 + k), 1);
                    chance *= own; if (!ended) hoped += chance; ended |= Ends?.Invoke(token) == true; if (chance >= Sure && !ended && sure == k) sure++; drafts.Add(token);
                }
                bool all = most == Most && (record || session._checks!.Recorded.ContainsKey(most + 1)) && session._checks!.Records && IRecordedRound.CanStart(session, most + 1);
                if (!Weighs) { if (!all) drafts.RemoveRange(1 + sure, most - sure); }
                // the tokens hoped for, by how often such hopes came true, against what the longer step costs more than the step of one token
                else if (costs.Known(1) && costs.Known(most + 1) && !costs.Behind(most + 1, 1) && !(_likely = hoped * (_came / _expected) >= costs.Of(most + 1, 1) / costs.Of(1, most + 1) - 1) && both == null) { drafts.RemoveRange(1, most); Unchecked++; }
            }
            Lap(ref FirstDraftMs);
            if (Leaves && most == Most && drafts.Count == 1 && costs.Known(1) && costs.Known(Most + 1)) { Weigh(1, 0); _one = true; _step = 0; _new = new[] { last }; _h = h; return Array.Empty<int>(); }
            int m = drafts.Count; Steps++; Drafted += m - 1; int right = 0, next;
            bool ready = checks.Recorded.ContainsKey(m) || !checks.Records; long asked = System.Diagnostics.Stopwatch.GetTimestamp();
            var (o, best) = both is { } done ? (done.Outputs, done.Best) : await session.CheckAsync(drafts.ToArray(), record && (m == Most + 1 || m == 1 && Weighs)).ConfigureAwait(false); if (ready && both == null) costs.Add(m, System.Diagnostics.Stopwatch.GetElapsedTime(asked).TotalMilliseconds); Lap(ref CheckMs);
            if (Choose == null) { while (right < m - 1 && best[right].Token == drafts[right + 1]) right++; next = best[right].Token; }
            else (right, next) = await ChooseRowsAsync(o["logits"], drafts).ConfigureAwait(false);
            Lap(ref ReadCheckMs); Right += right; _step = m; _ran = true;
            if (Weighs && !plain && most == Most) Weigh(m, right);
            _new = drafts.Skip(1).Take(right).Append(next).ToArray(); _h = o[session.TrunkResidualName!];
            return _new;

            void Weigh(int m, int right)
            {
                if (m > 1) { _expected = .95 * _expected + hoped; _came = .95 * _came + right; }
                if (!costs.Known(1) || !costs.Known(Most + 1)) return;
                // in tokens: what the round gave above what steps of one token would have given in its time
                double took = _draftMs + costs.Of(m, m == 1 ? Most + 1 : 1), net = right + 1 - (both != null ? Math.Min(took, bothMs) : took) / costs.Of(1, Most + 1); _gain += (net - _gain) / 8; if (m > 1) costs.AddRound(both != null ? Math.Min(took, bothMs) : took);
                if (_gain < -.05) { _pause = _nextPause; _nextPause = Math.Min(64, 2 * _nextPause); _gain = .1; costs.Paid = false; } else if (_gain > .2) { _nextPause = 16; costs.Paid = true; }
            }
        }

        // the token of one row after another, as long as it is the draft: how many drafts were, and the first token that was not
        private async Task<(int Right, int Next)> ChooseRowsAsync(Tensor l, List<int> drafts)
        {
            int m = drafts.Count, vocab = l.Shape[^1], right = 0; long at = l.ElementCount - (long)m * vocab;
            while (true)
            {
                int next = await Choose!(l.Data.SubView(at + (long)right * vocab, vocab), vocab).ConfigureAwait(false);
                if (right == m - 1 || next != drafts[right + 1]) return (right, next);
                right++;
            }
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
            return session._checks!.Top(session._accelerator).TopAsync(logits.Data.SubView(logits.ElementCount - all, all), rows, vocab)!;
        }
    }

    private sealed class MtpBlock : IDrafter, IDisposable
    {
        public readonly ModelGraph Graph;
        public readonly Dictionary<string, int[]> ConstSeed = new();
        public readonly Dictionary<string, float[]> FloatSeed = new();
        public string TrunkResidual { get; }
        public readonly string OwnResidual;
        public readonly Dictionary<int, GraphExecutor> BySeq = new();
        public readonly List<(GraphExecutor Executor, Tensor Tensor)> Held = new();
        public GGUFDecodeKVCache? Kv;
        public RecurrentStateCache? State;
        public RecurrentStateCache.Snapshot? Kept;
        /// <summary>Tokens the block has seen (with the trunk's residual), and the trunk's residual at the last of them.</summary>
        public int Upto;
        public MemoryBuffer1D<float, Stride1D.Dense>? LastRow;
        MemoryBuffer1D<float, Stride1D.Dense>? IDrafter.LastRow => LastRow;
        public bool Ready => _session.MtpReady;
        private readonly GGUFModel _model; private readonly InferenceSession _session;

        private static MemoryBuffer1D<float, Stride1D.Dense> Upload(Accelerator accelerator, int[] ids) => accelerator.Allocate1D(Array.ConvertAll(ids, i => (float)i));

        // the tokens of the last round with the trunk's residual: what the block keeps
        public async Task<(Tensor Logits, Tensor Own)> FirstAsync(int[] tokens, Tensor h, int fed)
        {
            using var ids = Upload(_session._accelerator, tokens); var o = await _session.RunMtpAsync(new Tensor(ids.View, new[] { 1, tokens.Length }, "input_ids"), h, fed + 1 - tokens.Length).ConfigureAwait(false);
            _session.KeepMtp(); return o;
        }

        public async Task<(Tensor Logits, Tensor Own)> MoreAsync(int token, Tensor own, int fed, int position)
        {
            using var id = Upload(_session._accelerator, new[] { token }); int wide = own.Shape[^1];
            return await _session.RunMtpAsync(new Tensor(id.View, new[] { 1, 1 }, "input_ids"), new Tensor(own.Data.SubView((own.Shape[^2] - 1L) * wide, wide), new[] { 1, 1, wide }, "h"), position).ConfigureAwait(false);
        }

        public void TakeBack() => _session.TakeBackMtp();

        public async Task FinishAsync(int[] tokens, Tensor h, int used, bool ran)
        {
            if (ran)
            {
                int wide = h.Shape[^1];
                if (used > 1)
                {
                    using var ids = Upload(_session._accelerator, tokens[..(used - 1)]);
                    await _session.RunMtpAsync(new Tensor(ids.View, new[] { 1, used - 1 }, "input_ids"), new Tensor(h.Data.SubView(0, (used - 1L) * wide), new[] { 1, used - 1, wide }, "h"), _session.DecodePastLen - (used - 1)).ConfigureAwait(false);
                    await _session._accelerator.SynchronizeAsync().ConfigureAwait(false);
                }
                LastRow!.View.CopyFrom(h.Data.SubView((used - 1L) * wide, wide));
            }
            Upto = _session.DecodePastLen;
        }

        public MtpBlock(InferenceSession session, ModelGraph graph, Dictionary<string, float[]> weights, GGUFModel model)
        {
            _session = session; Graph = graph; _model = model; TrunkResidual = GGUFGraphBuilder.ResidualName(model); OwnResidual = GGUFGraphBuilder.MtpResidualName(model);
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

        /// <summary>The block's K/V store.</summary>
        public static long KvBytes(GGUFModel model, int contextTokens, KVCachePrecision precision) { var (heads, dims) = GGUFGraphBuilder.GetMtpKvGeometry(model); if (precision == KVCachePrecision.Q8 && !GGUFDecodeKVCache.EightBitsFit(heads, dims)) precision = KVCachePrecision.F16; return 2 * contextTokens * GGUFDecodeKVCache.BytesOf(precision, (long)heads[^1] * dims[^1]); }

        /// <summary>What the block takes on the device beside its weights: its K/V store, and the trunk's residual [seq, streams * n_embd] of all parts of a prompt that run together, with one shifted copy.</summary>
        public static long DeviceBytes(GGUFModel model, int contextTokens, KVCachePrecision precision)
        {
            long kv = KvBytes(model, contextTokens, precision);
            long wide = 4L * model.EmbeddingLength * model.GetMetadataInt($"{model.Architecture}.hyper_connection.count", 4);
            return kv + wide * (Math.Min(contextTokens, (long)ExpertStore.PartsTogether * ExpertStore.PromptChunk) + Math.Min(contextTokens, ExpertStore.PromptChunk));
        }

        /// <summary>A K/V store as long and as precise as the trunk's, and the state of the block's sparse attention.</summary>
        public void Open(Accelerator accelerator, GGUFDecodeKVCache trunk)
        {
            Close();
            var (heads, dims) = GGUFGraphBuilder.GetMtpKvGeometry(_model);
            Kv = new GGUFDecodeKVCache(accelerator, heads, dims, trunk.MaxSeqLen, trunk.Precision, firstTokens: trunk.Grows ? trunk.MappedTokens + GGUFDecodeKVCache.RowsBehind : 0);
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
            foreach (var e in BySeq.Values) try { e.Dispose(); } catch { }
            BySeq.Clear();
        }
    }
}
