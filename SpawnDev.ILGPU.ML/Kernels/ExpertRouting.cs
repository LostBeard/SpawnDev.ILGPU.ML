using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Graph;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// A mixture-of-experts model whose experts are chosen on the device (<see cref="ExpertRouter"/>): the table of places, the step's result, and the host's part between two runs. With
/// <see cref="Ahead"/> all blocks of a step are launched without a question to the device; <see cref="SettleAsync"/> then reads once what they chose and where one was missing, brings those experts
/// and says from which block's router on the step has to run again.
/// </summary>
public sealed class ExpertRouting : IDisposable
{
    private readonly Accelerator _acc;
    private readonly Dictionary<string, int> _blockOf = new(StringComparer.Ordinal);     // by the name of the gate tensor
    private readonly string[][] _names;                                                   // block -> gate, up, down
    private readonly int[] _storeBlock;                                                   // block -> the store's: a model that goes through its blocks several times counts them here every time, there once
    private readonly int[] _places;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _placeBuffer;
    private readonly MemoryBuffer1D<uint, Stride1D.Dense> _step;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _plan;
    private readonly bool[] _resident;                                                    // blocks whose places were written once and never change
    private readonly uint[] _nothingMissing = { ExpertRouter.NothingMissing };
    private int _changedFrom, _changedTo;                                                 // the ints of _places the device does not have yet
    private bool _disposed;

    /// <summary>Whether a model that is loaded from now on gets one; null: where it has been measured to pay (<see cref="EnabledOn"/>). Env GGUF_MOE_DEVICE_CHOICE=1 or 0. On its own it saves nothing, every block still asks what it chose: that
    /// takes <see cref="Ahead"/>.</summary>
    public static bool? Enabled = Environment.GetEnvironmentVariable("GGUF_MOE_DEVICE_CHOICE") switch { "1" => true, "0" => false, _ => null };

    /// <summary>Whether a model that is loaded on this device from now on gets one: on WebGPU, whose recorded steps need it.</summary>
    public static bool EnabledOn(Accelerator accelerator) => Enabled ?? accelerator is SpawnDev.ILGPU.WebGPU.WebGPUAccelerator;

    public ExpertRouter Router { get; }
    public int Blocks => _names.Length;
    private readonly bool _gateless;
    public int Experts { get; }
    public int TopK { get; }
    /// <summary>The most tokens of a step.</summary>
    public int Tokens { get; }
    /// <summary>True: the blocks are launched one after the other without asking which experts they chose. The caller owns the step then: <see cref="SettleAsync"/> after it. False: every block
    /// asks, and brings what is missing before its products.</summary>
    public bool Ahead { get; set; }
    /// <summary>Called with the block's number right before its router is launched, nothing is launched in between: a recording notes there which of its entries the step goes on from after a miss.</summary>
    internal Action<int>? BeforeRouter { get; set; }
    /// <summary>The step's result as <see cref="ExpertRouter"/> writes it: word 0 is the first block with a missing expert, or -1.</summary>
    public ArrayView1D<uint, Stride1D.Dense> Step => _step.View;
    /// <summary>The plan the router writes and the expert products read, one for all blocks. It never moves, so a recorded step can keep it.</summary>
    internal ArrayView1D<int, Stride1D.Dense> Plan => _plan.View;
    /// <summary>The table of places.</summary>
    internal ArrayView1D<int, Stride1D.Dense> Places => _placeBuffer.View;

    /// <param name="tensors">For every block the names of its gate, up and down tensors; the first two are the same where one tensor holds an expert's gate and up matrix behind one another.</param>
    /// <param name="gateless">The first two are the same because the experts have no gate: one matrix stands at both places.</param>
    public ExpertRouting(Accelerator accelerator, IReadOnlyList<string[]> tensors, int experts, int topK, int tokens, bool gateless = false)
    {
        _gateless = gateless;
        Router = new ExpertRouter(accelerator);
        if (!Router.Supports(experts, topK)) throw new NotSupportedException($"ExpertRouting: {topK} of {experts} experts on {accelerator.AcceleratorType}");
        if (tensors.Count == 0 || tokens <= 0 || tensors.Any(t => t.Length != ExpertRouter.PlacesOfExpert)) throw new ArgumentException($"{tensors.Count} blocks, {tokens} tokens; every block needs the names of three tensors");
        _acc = accelerator; _names = tensors.ToArray(); Experts = experts; TopK = topK; Tokens = tokens;
        _storeBlock = new int[_names.Length]; int stored = 0;
        for (int b = 0; b < _names.Length; b++) _storeBlock[b] = _blockOf.TryAdd(_names[b][0], b) ? stored++ : _storeBlock[_blockOf[_names[b][0]]];
        _resident = new bool[_names.Length];
        _places = new int[ExpertRouter.PlaceInts(Blocks, experts)];
        Array.Fill(_places, -1); _changedTo = _places.Length;
        var made = new List<IDisposable>();
        MemoryBuffer1D<T, Stride1D.Dense> New<T>(int length) where T : unmanaged { var b = accelerator.Allocate1D<T>(length); made.Add(b); return b; }
        try
        {
            _placeBuffer = New<int>(_places.Length); _step = New<uint>(ExpertRouter.StepInts(Blocks, tokens, topK));
            _plan = New<int>((FusedDequantMatMul.ExpertDownPlanInts + FusedDequantMatMul.ExpertGateUpPlanInts) * tokens * topK);
        }
        catch { foreach (var b in made) b.Dispose(); throw; }
        Restart();
    }

    /// <summary>For the MoE nodes of <paramref name="graph"/>, numbered as <see cref="ExpertStore.ForModel"/> numbers them (a draft head's block, whose graph is loaded with the model's, comes last and is settled on its own); null when the model has none, or their choice cannot be made on this device.</summary>
    public static ExpertRouting? ForModel(Accelerator accelerator, ModelGraph graph, int tokens)
    {
        var nodes = graph.Nodes.Where(n => n.OpType == "MoE").ToArray();
        if (nodes.Length == 0) return null;
        int Attr(GraphNode n, string key) => n.Attributes![key].GetInt32();
        int experts = Attr(nodes[0], "n_expert"), topK = Attr(nodes[0], "n_expert_used");
        if (nodes.Any(n => Attr(n, "n_expert") != experts || Attr(n, "n_expert_used") != topK) || !new ExpertRouter(accelerator).Supports(experts, topK)) return null;
        return new ExpertRouting(accelerator, nodes.Select(n => ExpertStore.ExpertInputs.Select(i => n.Inputs[i]).ToArray()).ToArray(), experts, topK, tokens, nodes[0].Attributes!.TryGetValue("gateless", out var bare) && bare.GetInt32() != 0);
    }

    /// <summary>The number of the block whose gate tensor has this name, of the first when a model goes through it several times (its nodes say "visit").</summary>
    public bool TryGetBlock(string gate, out int block) => _blockOf.TryGetValue(gate, out block);

    /// <summary>All experts of this block are on the device, gate, up and down in buffers of their own with an expert every so many bytes (multiples of <see cref="FusedDequantMatMul.ExpertUnit"/>).
    /// <paramref name="upStart"/>: where the first up matrix begins, when gate and up lie in one buffer.</summary>
    public void SetResident(int block, long gateStep, long upStep, long downStep, long upStart = 0)
    {
        if (_resident[block]) return;
        int row = block * Experts * ExpertRouter.PlacesOfExpert;
        for (int e = 0; e < Experts; e++) { _places[row++] = Unit(e * gateStep); _places[row++] = Unit(e * upStep + upStart); _places[row++] = Unit(e * downStep); }
        Changed(row - Experts * ExpertRouter.PlacesOfExpert, row);
        _resident[block] = true;
    }

    /// <summary>Brings the device's table up to date: the experts that came to or left the <paramref name="store"/> since the last call, in one write. Before a block's router runs.
    /// A recorded step does not call the operator: call this before it is replayed, because prompts that ran since then moved experts too. Costs nothing when none has moved.</summary>
    internal void Update(ExpertStore? store)
    {
        if (store != null)
            foreach (int key in store.TakeMoved())
            {
                int stored = key / Experts, expert = key - stored * Experts; bool here = store.IsOnDevice(stored, expert);
                for (int block = stored; block < Blocks; block++)
                {
                    if (_storeBlock[block] != stored) continue;
                    var names = _names[block]; long upStart = names[0] == names[1] && !_gateless ? store.BytesOf(names[1]) / 2 : 0; int at = (block * Experts + expert) * ExpertRouter.PlacesOfExpert;
                    for (int i = 0; i < ExpertRouter.PlacesOfExpert; i++) _places[at + i] = here ? Unit(store.OffsetOf(names[i], expert) + (i == 1 ? upStart : 0)) : -1;
                    Changed(at, at + ExpertRouter.PlacesOfExpert);
                }
            }
        if (_changedTo <= _changedFrom) return;
        _placeBuffer.View.SubView(_changedFrom, _changedTo - _changedFrom).CopyFromCPU(_places[_changedFrom.._changedTo]);
        _changedFrom = _places.Length; _changedTo = 0;
    }

    /// <summary>Sets the step's first word to "nothing is missing". Before the first block of a step, and before going on after a miss (<see cref="SettleAsync"/> does that).</summary>
    public void Restart() => _step.View.SubView(0, 1).CopyFromCPU(_nothingMissing);

    /// <summary>
    /// After the blocks [<paramref name="first"/>, <paramref name="end"/>) of a step of <paramref name="tokens"/> tokens were launched: waits for them, tells the <paramref name="store"/> which experts
    /// they used, and brings the ones that were missing. Returns -1 when the step is complete, else the block whose router has to run again, with everything behind it; call this again after that,
    /// with <paramref name="first"/> = the returned block + 1. What the step computed behind the returned block's router is wrong until then.
    /// </summary>
    internal async Task<int> SettleAsync(ExpertStore? store, int first, int end, int tokens)
    {
        if (tokens <= 0 || tokens > Tokens || first < 0 || end > Blocks) throw new ArgumentOutOfRangeException(nameof(tokens), $"blocks {first} to {end} of {Blocks}, {tokens} tokens of {Tokens}");
        var step = await _step.CopyToHostAsync<uint>(0, ExpertRouter.StepInts(end, tokens, TopK)).ConfigureAwait(false);
        int stopped = (int)step[0];
        if (stopped != -1) Restart();                 // before anything below can fail (an expert that cannot be read): the next step must not find this one's word
        if (store is { HasMoved: true }) throw new InvalidOperationException("experts moved after the device's table of places was written: Update belongs before every step. This one may have read another expert's values where an expert was before");
        if (stopped != -1 && (stopped < first || stopped >= end)) throw new InvalidOperationException($"the step stopped at block {stopped}; blocks {first} to {end - 1} ran");
        int last = stopped < 0 ? end - 1 : stopped, picks = tokens * TopK;
        int[] sel = new int[picks], experts = new int[picks], uses = new int[picks];
        for (int b = first; b <= last; b++)
        {
            for (int t = 0; t < tokens; t++)
                for (int i = 0, at = ExpertRouter.StepAt(b, t, tokens, TopK); i < TopK; i++)
                    if ((sel[t * TopK + i] = (int)step[at + i]) < 0) throw new InvalidOperationException($"MoE: a router's logit of block {b} is NaN.");
            if (store == null) continue;
            if (b == 0) store.NextToken(tokens);
            int distinct = Distinct(sel, experts, uses); long misses = store.Misses;
            if (store.FromFile) await store.EnsureResidentAsync(_storeBlock[b], experts.AsMemory(0, distinct), uses.AsMemory(0, distinct), tokens).ConfigureAwait(false);
            else store.EnsureResident(_storeBlock[b], experts.AsSpan(0, distinct), uses.AsSpan(0, distinct), tokens);
            if (store.Misses != misses != (b == stopped)) throw new InvalidOperationException($"block {b}: {store.Misses - misses} experts were missing, the device found {(b == stopped ? "some" : "none")}: its table of places is not the store's");
        }
        Update(store);
        return stopped;
    }

    /// <summary>What <see cref="ExpertRouter.Route"/> just chose as block 0 for <paramref name="tokens"/> tokens, for a caller that brings the experts itself: each token's experts, rising, and their weights.
    /// Which of them were missing does not count.</summary>
    internal async Task<(int[] Experts, float[] Weights)> ReadChoiceAsync(int tokens)
    {
        var step = await _step.CopyToHostAsync<uint>(0, ExpertRouter.StepInts(1, tokens, TopK)).ConfigureAwait(false);
        if (step[0] != ExpertRouter.NothingMissing) Restart();
        var experts = new int[tokens * TopK]; var weights = new float[tokens * TopK];
        for (int t = 0; t < tokens; t++)
            for (int i = 0, at = ExpertRouter.StepAt(0, t, tokens, TopK); i < TopK; i++)
            {
                if ((experts[t * TopK + i] = (int)step[at + i]) < 0) throw new InvalidOperationException("MoE: a router's logit is NaN.");
                weights[t * TopK + i] = BitConverter.UInt32BitsToSingle(step[at + TopK + i]);
            }
        return (experts, weights);
    }

    /// <summary>The different experts in <paramref name="sel"/>, rising, and how often each occurs; their number.</summary>
    internal static int Distinct(ReadOnlySpan<int> sel, Span<int> experts, Span<int> uses)
    {
        var sorted = sel.ToArray(); Array.Sort(sorted); int n = 0;
        foreach (int e in sorted)
        {
            if (n == 0 || experts[n - 1] != e) { experts[n] = e; uses[n++] = 0; }
            uses[n - 1]++;
        }
        return n;
    }

    private static int Unit(long bytes) => bytes % FusedDequantMatMul.ExpertUnit == 0 ? checked((int)(bytes / FusedDequantMatMul.ExpertUnit))
        : throw new ArgumentException($"an expert begins at byte {bytes}, not at a multiple of {FusedDequantMatMul.ExpertUnit}");

    private void Changed(int from, int to) { _changedFrom = Math.Min(_changedFrom, from); _changedTo = Math.Max(_changedTo, to); }

    /// <summary>As for every device buffer: await the accelerator's queued work first.</summary>
    public void Dispose() { if (_disposed) return; _disposed = true; _placeBuffer.Dispose(); _step.Dispose(); _plan.Dispose(); Router.Dispose(); }
}
