using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>Decision trees: every row of a table through every tree, one thread per row and target.</summary>
public class TreeKernels(Accelerator accelerator) : IDisposable
{
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, Forest>? _walk;

    /// <summary>Numbers a node takes in the table of whole numbers: feature, mode, next node if true and if false (a leaf: -1 - leaf), first set member, set members, 1 if a missing value goes the true way.</summary>
    public const int NodeInts = 7;

    /// <summary>The trees. Public because ILGPU's launchers, in an assembly of their own, take it.</summary>
    public struct Forest
    {
        /// <summary>Values of a row; targets; trees; where the targets of the leaves begin in the table of whole numbers (the roots lie before the nodes).</summary>
        public int Features, Targets, Trees, LeafTargets;
        /// <summary>Where the weights of the leaves and the members of the sets begin in the table of numbers (it begins with the nodes' splits).</summary>
        public int LeafWeights, Members;
        /// <summary>The longest way from a root to a leaf.</summary>
        public int Depth;
        /// <summary>0: average, 1: sum, 2: smallest, 3: largest.</summary>
        public int Combine;
        /// <summary>What a target begins with.</summary>
        public float Start;
    }

    /// <summary>x [rows, features] -&gt; output [rows, targets].</summary>
    internal void Walk(ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<int, Stride1D.Dense> nodes, ArrayView1D<float, Stride1D.Dense> values, ArrayView1D<float, Stride1D.Dense> output, int rows, Forest s)
    {
        if (rows > 0) (_walk ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, Forest>(WalkImpl))
            (rows * s.Targets, x, nodes, values, output, s);
    }

    private static void WalkImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<int, Stride1D.Dense> nodes, ArrayView1D<float, Stride1D.Dense> values, ArrayView1D<float, Stride1D.Dense> output, Forest s)
    {
        int row = i / s.Targets * s.Features, target = i % s.Targets;
        float result = s.Start;
        for (int t = 0; t < s.Trees; t++)
        {
            int at = nodes[t];
            for (int step = 0; step < s.Depth && at >= 0; step++)
            {
                int node = s.Trees + at * NodeInts, mode = nodes[node + 1];
                float v = x[row + nodes[node]], split = values[at]; bool way;
                if ((Interop.FloatAsInt(v) & 0x7FFFFFFF) > 0x7F800000) way = nodes[node + 6] != 0 || mode == 5;       // not a number: no comparison holds but "is not"
                else if (mode == 0) way = v <= split;
                else if (mode == 1) way = v < split;
                else if (mode == 2) way = v >= split;
                else if (mode == 3) way = v > split;
                else if (mode == 4) way = v == split;
                else if (mode == 5) way = v != split;
                else
                {
                    way = false; int first = s.Members + nodes[node + 4], count = nodes[node + 5];
                    for (int m = 0; m < count; m++) if (values[first + m] == v) way = true;
                }
                at = way ? nodes[node + 2] : nodes[node + 3];
            }
            int leaf = -1 - at;
            if (nodes[s.LeafTargets + leaf] != target) continue;
            float weight = values[s.LeafWeights + leaf];
            if (s.Combine == 2) result = Math.Min(result, weight);
            else if (s.Combine == 3) result = Math.Max(result, weight);
            else result += s.Combine == 0 ? weight / s.Trees : weight;
        }
        output[i] = result;
    }

    /// <summary>Nothing to free: the kernels belong to the accelerator.</summary>
    public void Dispose() { }
}
