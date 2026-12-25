using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Graph;
using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML;

// Values a model file keeps from one run to the next (TensorFlow Lite's variables: the state of a recurrent layer, the window of a keyword spotter). In the graph each is an input and an output; the session feeds the one
// with what the other gave, so nobody who runs the model sees them.
public partial class InferenceSession
{
    private sealed class Variable(GraphVariable about)
    {
        public readonly GraphVariable About = about; public readonly int Count = TensorHelpers.ElementCount(about.Shape);
        public MemoryBuffer1D<float, Stride1D.Dense>? Held; public bool Fresh = true;
    }
    private Variable[]? _variables; private string[]? _shownInputs, _shownOutputs; private Dictionary<string, int[]>? _shownInputShapes, _shownOutputShapes;

    /// <summary>
    /// Whether the model keeps values from one run to the next, as TensorFlow Lite's interpreter does: what a run gives depends on the runs before it. Call <see cref="ResetVariables"/> before every new sequence. A file does not
    /// say whether that was wanted: a Keras LSTM written for whole sequences keeps its last state too.
    /// </summary>
    public bool HasVariables => _variables != null;

    /// <summary>The next run begins with the values the file gives (zero where it gives none), as the first one did.</summary>
    public void ResetVariables() { if (_variables != null) foreach (var v in _variables) v.Fresh = true; }

    private void UseVariables(ModelGraph graph)
    {
        if (graph.Variables is not { Count: > 0 } all) return;
        _variables = all.Select(v => new Variable(v)).ToArray(); var names = all.Select(v => v.Name).ToHashSet(); var next = all.Where(v => v.Next != null).Select(v => v.Next!).ToHashSet();
        _shownInputs = _compiled.InputNames.Where(n => !names.Contains(n)).ToArray(); _shownOutputs = _compiled.OutputNames.Where(n => !next.Contains(n)).ToArray();
        _shownInputShapes = _compiled.InputShapes.Where(p => !names.Contains(p.Key)).ToDictionary(p => p.Key, p => p.Value); _shownOutputShapes = _compiled.OutputShapes.Where(p => !next.Contains(p.Key)).ToDictionary(p => p.Key, p => p.Value);
    }

    /// <summary>The inputs of a run and the values the model kept.</summary>
    private Dictionary<string, Tensor> WithVariables(Dictionary<string, Tensor> inputs)
    {
        if (_variables == null) return inputs;
        var all = new Dictionary<string, Tensor>(inputs, inputs.Comparer);
        foreach (var v in _variables)
        {
            v.Held ??= _accelerator.Allocate1D<float>(Math.Max(v.Count, 1));
            if (v.Fresh) { if (v.About.Initial is { } first) v.Held.View.SubView(0, first.Length).CopyFromCPU(first); else _registry.ElementWise.Fill(v.Held.View, (int)v.Held.Length, 0f); v.Fresh = false; }
            all[v.About.Name] = new Tensor(v.Held.View, v.About.Shape);
        }
        return all;
    }

    /// <summary>Takes the new values out of what a run gave.</summary>
    private void TakeVariables(GraphExecutor exec, Dictionary<string, Tensor> result)
    {
        if (_variables == null) return;
        var got = new Tensor?[_variables.Length]; var moved = new List<MemoryBuffer1D<float, Stride1D.Dense>>(); var held = _variables.Select(v => (MemoryBuffer?)v.Held).ToArray();
        for (int i = 0; i < got.Length; i++)
            if (_variables[i].About.Next is { } name) got[i] = result.Remove(name, out var t) ? t : throw new InvalidOperationException($"The run gave no '{name}'");
        // a variable that takes over another one's value as it was: that one is written below, perhaps first
        var from = got.Select<Tensor?, ArrayView1D<float, Stride1D.Dense>?>((t, i) =>
        {
            if (t == null || BufferOf(t) is not { } b || ReferenceEquals(b, held[i]) || System.Array.IndexOf(held, b) < 0) return t?.Data;
            var copy = _accelerator.Allocate1D<float>(Math.Max(_variables[i].Count, 1)); copy.View.CopyFrom(t.Data.SubView(0, copy.Length)); moved.Add(copy); return copy.View;
        }).ToArray();
        for (int i = 0; i < got.Length; i++)
            if (got[i] is { } t && !(BufferOf(t) is { } b && ReferenceEquals(b, held[i])) && _variables[i].Count > 0) _variables[i].Held!.View.SubView(0, _variables[i].Count).CopyFrom(from[i]!.Value.SubView(0, _variables[i].Count));
        foreach (var copy in moved) copy.Dispose();
        // what no visible output shares goes back to the pool
        var shown = result.Values.Select(BufferOf).Where(b => b != null).ToHashSet(ReferenceEqualityComparer.Instance);
        exec.ReturnOutputs(got.Where(t => t != null && BufferOf(t) is { } b && !shown.Contains(b) && System.Array.IndexOf(held, b) < 0).Select(t => t!).ToList());
    }

    private void FreeVariables() { if (_variables != null) foreach (var v in _variables) { v.Held?.Dispose(); v.Held = null; v.Fresh = true; } }
}
