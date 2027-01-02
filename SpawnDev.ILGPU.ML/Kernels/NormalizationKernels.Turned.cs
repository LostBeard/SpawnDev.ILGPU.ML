using System.Runtime.CompilerServices;
using ILGPU;
using ILGPU.Algorithms;
using ILGPU.Runtime;
using V = ILGPU.Runtime.ArrayView1D<float, ILGPU.Stride1D.Dense>;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>1 / sqrt(mean of the squares + epsilon) of a row of which each thread of the group has four values.</summary>
internal interface IInverseNorm
{
    /// <summary>Called once by every thread of the group.</summary>
    static abstract float Of(F4 own, int C, float epsilon);
}

// A token's queries and keys normed and turned in one launch: a group a head. The two norms and the turn were three launches, each of about 1 us of work and as much between it and the next (RTX 4070), and wrote the normed rows to memory only for the turn.
public partial class NormalizationKernels
{
    /// <summary>A/B: env GGUF_NORM_TURNS=0. Read when a session is made.</summary>
    internal static bool NormTurns = Environment.GetEnvironmentVariable("GGUF_NORM_TURNS") != "0";
    private struct ByPairs : IInverseNorm { [MethodImpl(MethodImplOptions.AggressiveInlining)] public static float Of(F4 own, int C, float epsilon) => InverseOfPairs(Squares(own), SharedMemory.Allocate<float>(64), C, epsilon); }
    private struct ByEights : IInverseNorm { [MethodImpl(MethodImplOptions.AggressiveInlining)] public static float Of(F4 own, int C, float epsilon) => InverseByEights(own, SharedMemory.Allocate<float>(MaxWideTree + 128 + 16), C, epsilon); }

    /// <summary>The shape of it: QRows + KRows heads of C values, of which the first Turned are turned; a row of each begins every QEvery / KEvery values; HeadsQ / HeadsK rows a position. The position is a number of its own: a recorded step moves it. Public because ILGPU's launcher needs it.</summary>
    public struct NormTurnShape { public int C, Turned, QRows, QEvery, KEvery, HeadsQ, HeadsK; public float EpsilonQ, EpsilonK; }
    private Action<KernelConfig, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, NormTurnShape, int>? _normTurnPairs, _normTurnEights;
    // the frequencies of a turn: what a position is multiplied with for each pair, and behind them what the angle is divided by. Worked out once: a power for each of a thread's four values was a good part of the launch
    private readonly List<(float Base, int Turned, V? Factors, string? Name, MemoryBuffer1D<float, Stride1D.Dense> Table)> _frequencies = new();
    private Action<Index1D, V, V, int, int, float>? _frequenciesKernel;
    /// <summary>Launches of it (tests).</summary>
    internal long NormTurnRuns { get; private set; }

    /// <summary>qOut, kOut = the rows of q and k, normed with their weights, then their first s.Turned values (a multiple of 8) turned with halves apart by their position, with the bits of the norms and of <see cref="RoPEKernel.ApplyPair"/>; false where it does not apply: for <see cref="RoPEKernel.AnglesFirstPositions"/> positions and more, whose heads share a table of angles; the frequencies are made ready then for the tokens behind them.
    /// <paramref name="factors"/> have to stay as they are; their name belongs to them because a model's weights may take turns in a buffer.</summary>
    internal bool TryNormTurn(V q, V qWeight, V k, V kWeight, V qOut, V kOut, int kRows, NormTurnShape s, int start, float ropeBase, V? factors, string? factorsName)
    {
        int C = s.C; if (s.Turned <= 0 || s.Turned > C || s.Turned % 8 != 0) return false; bool wide = WideFits(1, C, q, qWeight, k, kWeight, qOut, kOut); if (!wide && !TreeFits(C, q, qWeight, k, kWeight, qOut, kOut)) return false; if (factors.HasValue && factors.Value.Length < s.Turned / 2) return false;
        var table = Frequencies(ropeBase, s.Turned, factors, factorsName); if (s.QRows / s.HeadsQ >= RoPEKernel.AnglesFirstPositions) return false;
        var kernel = wide ? _normTurnPairs ??= Load<ByPairs>() : _normTurnEights ??= Load<ByEights>();
        kernel(new KernelConfig(s.QRows + kRows, C / 4), Fours(q), Fours(qWeight), Fours(k), Fours(kWeight), Fours(qOut), Fours(kOut), Fours(table), s, start); NormTurnRuns++; return true;
        Action<KernelConfig, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, NormTurnShape, int> Load<TNorm>() where TNorm : struct, IInverseNorm
            => _accelerator.LoadStreamKernel<ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, NormTurnShape, int>(NormTurnImpl<TNorm>);
    }

    private V Frequencies(float ropeBase, int turned, V? factors, string? name)
    {
        foreach (var f in _frequencies) if (f.Base == ropeBase && f.Turned == turned && f.Name == name && f.Factors.HasValue == factors.HasValue && (!factors.HasValue || Same(f.Factors!.Value.BaseView, factors.Value.BaseView))) return f.Table.View;
        var table = _accelerator.Allocate1D<float>(turned); _allTempBufs.Add(table); _frequencies.Add((ropeBase, turned, factors, name, table)); V none = default; if (!factors.HasValue) { var one = _accelerator.Allocate1D(new[] { 1f }); _allTempBufs.Add(one); none = one.View; }      // not the table twice: WebGPU takes no buffer that is written and read under two names
        (_frequenciesKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, int, int, float>(FrequenciesImpl))(turned, table.View, factors ?? none, turned, factors.HasValue ? 1 : 0, ropeBase); return table.View;
    }
    private static bool Same(IContiguousArrayView a, IContiguousArrayView b) => ReferenceEquals(a.Buffer, b.Buffer) && a.IndexInBytes == b.IndexInBytes;
    // the frequency as RoPEKernel.PairImpl works it out
    private static void FrequenciesImpl(Index1D i, V table, V factors, int turned, int hasFactors, float ropeBase)
    {
        int pairs = turned / 2; if (i < pairs) table[i] = 1f / MathF.Pow(ropeBase, 2f * i / (float)turned); else if (hasFactors == 1) table[i] = factors[i - pairs]; else table[i] = 1f;
    }
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float Turned(float own, float other, float theta, bool second) { float cos = MathF.Cos(theta), sin = MathF.Sin(theta); return second ? other * sin + own * cos : own * cos - other * sin; }

    private static void NormTurnImpl<TNorm>(ArrayView<F4> q, ArrayView<F4> qWeight, ArrayView<F4> k, ArrayView<F4> kWeight, ArrayView<F4> qOut, ArrayView<F4> kOut, ArrayView<F4> frequencies, NormTurnShape s, int start) where TNorm : struct, IInverseNorm
    {
        int tid = Group.IdxX, half = s.Turned >> 3; bool key = Grid.IdxX >= s.QRows, second = tid >= half, turned = tid < 2 * half; int row = key ? Grid.IdxX - s.QRows : Grid.IdxX, partner = !turned ? tid : second ? tid - half : tid + half, lane = second ? partner : tid, position = row / (key ? s.HeadsK : s.HeadsQ) + start;
        // the thread's four values and those they are turned with
        F4 own, other, w, wo; int from = row * ((key ? s.KEvery : s.QEvery) >> 2);
        if (key) { own = k.AsAligned16()[from + tid]; other = k.AsAligned16()[from + partner]; w = kWeight.AsAligned16()[tid]; wo = kWeight.AsAligned16()[partner]; }
        else { own = q.AsAligned16()[from + tid]; other = q.AsAligned16()[from + partner]; w = qWeight.AsAligned16()[tid]; wo = qWeight.AsAligned16()[partner]; }
        float by = TNorm.Of(own, s.C, key ? s.EpsilonK : s.EpsilonQ); own = Normed(own, w, by); var to = own;
        if (turned)
        {
            other = Normed(other, wo, by); var f = frequencies.AsAligned16()[lane]; var d = frequencies.AsAligned16()[half + lane];
            to.A = Turned(own.A, other.A, position * f.A / d.A, second); to.B = Turned(own.B, other.B, position * f.B / d.B, second);
            to.C = Turned(own.C, other.C, position * f.C / d.C, second); to.D = Turned(own.D, other.D, position * f.D / d.D, second);
        }
        int at = row * (s.C >> 2) + tid; if (key) kOut.AsAligned16()[at] = to; else qOut.AsAligned16()[at] = to;
    }
}
