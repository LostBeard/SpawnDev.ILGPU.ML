using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML.Operators;

/// <summary>
/// Interface for ONNX operator implementations.
/// Each operator handles one ONNX op type (e.g., "MatMul", "Relu", "Conv").
/// </summary>
public interface IOnnxOperator
{
    /// <summary>ONNX op type string (e.g., "MatMul", "Relu", "Conv").</summary>
    string OpType { get; }

    /// <summary>
    /// Infer output shapes from input shapes and attributes.
    /// Called during graph compilation (before execution).
    /// </summary>
    int[][] InferOutputShapes(int[][] inputShapes, Dictionary<string, object> attributes);

    /// <summary>
    /// Execute the operator on GPU tensors.
    /// Inputs and outputs are pre-allocated by the graph executor.
    /// </summary>
    void Execute(OnnxOpContext ctx);

    /// <summary>
    /// Async execution path used by <c>GraphExecutor.RunAsync</c>. The default simply runs the
    /// synchronous <see cref="Execute"/> — correct for the vast majority of operators, which
    /// only dispatch GPU kernels (queuing work, never reading it back). Operators that need a
    /// runtime GPU-&gt;CPU readback mid-execution (control flow such as Loop/If/Scan reading a
    /// condition, or Einsum reading dynamic inputs) MUST override this to <c>await</c> the
    /// browser-safe async readback (<c>CopyToHostAsync</c> / <c>SynchronizeAsync</c>) instead
    /// of the synchronous <c>CopyToCPU</c>, which throws on WebGPU/WebGL/Wasm. This is what
    /// gives those operators feature parity on the browser backends.
    /// </summary>
    /// <param name="ctx">The execution context.</param>
    Task ExecuteAsync(OnnxOpContext ctx)
    {
        Execute(ctx);
        return Task.CompletedTask;
    }

    /// <summary>
    /// True when the operator reads values back to the host during the run and those values decide WHICH commands it dispatches (a MoE router
    /// picking experts per token) or WHAT the host uploads (Qwen4's PLE rows, hashed from the token ids). A recorded plan replays one run's commands, so it cannot stand in for such a graph: every capture
    /// (<see cref="CudaGraphCapture"/>, <see cref="WebGPUGraphCapture"/>, <see cref="WebGPUDecodeCapture"/>, <see cref="Graph.SessionGraphCapture"/>)
    /// refuses a session that has one of these nodes. Not for operators that only read back SHAPE values: those are fixed for a fixed input shape.
    /// </summary>
    bool DispatchDependsOnData => false;

    /// <summary>
    /// True when the operator asks <see cref="OnnxOpContext.Wants"/> before it writes an output after the first. The graph then reserves no memory for the last ones if a node does not name them
    /// (a MaxPool without Indices, a LayerNormalization without Mean and InvStdDev).
    /// </summary>
    bool LeavesOutUnnamedOutputs => false;
}

/// <summary>
/// An operator whose optional outputs cost memory: the compiler tells its shape inference which outputs a node names, in the attribute <see cref="Attribute"/> (a bit each), and no buffer is made for
/// the others.
/// </summary>
public interface IOptionalOutputs
{
    internal const string Attribute = "_named_outputs";

    /// <summary>The shapes up to the last output that is named; one element for those before it that are not.</summary>
    internal static int[][] Named(Dictionary<string, object> attrs, params int[][] shapes)
    {
        if (!attrs.TryGetValue(Attribute, out var value)) return shapes;
        int named = Convert.ToInt32(value), count = shapes.Length;
        while (count > 1 && (named >> (count - 1) & 1) == 0) count--;
        return Enumerable.Range(0, count).Select(i => i == 0 || (named >> i & 1) != 0 ? shapes[i] : new[] { 1 }).ToArray();
    }
}

/// <summary>
/// Execution context passed to each operator. Contains inputs, outputs,
/// attributes, and the buffer pool for temporary allocations.
/// </summary>
public class OnnxOpContext
{
    public required Tensor[] Inputs { get; init; }
    public required Tensor[] Outputs { get; init; }
    public required Dictionary<string, object> Attributes { get; init; }
    public required BufferPool Pool { get; init; }
    /// <summary>Data layout format (NCHW for ONNX, NHWC for TFLite).</summary>
    public DataFormat Format { get; init; } = DataFormat.NCHW;
    /// <summary>Input tensor names (for looking up pre-read constant data).</summary>
    public string[] InputNames { get; init; } = Array.Empty<string>();
    /// <summary>Pre-read constant data from small tensors (avoids GPU→CPU readback at runtime).
    /// Maps tensor name → float[] values. Populated during session creation.</summary>
    public Dictionary<string, float[]>? ConstantValues { get; init; }

    /// <summary>
    /// Is this value derived from the graph's input DATA (not only its shapes)? Set by the executor. A CUDA graph capture bakes host values into
    /// the replayed plan, so only an untainted value may be published for the capture pass (see IfOperator's condition).
    /// </summary>
    public Func<string, bool>? IsInputTainted { get; init; }

    /// <summary>Is this tensor an initializer of the model (the same on every run, so a decision on its value holds for a recorded plan too)? Set by the executor.</summary>
    public Func<string, bool>? IsInitializer { get; init; }

    /// <summary>Input <paramref name="inputIndex"/> is missing, or an initializer whose known values are all 0.</summary>
    public bool IsConstantZero(int inputIndex)
    {
        if (inputIndex >= Inputs.Length || Inputs[inputIndex] == null) return true;
        return inputIndex < InputNames.Length && IsInitializer?.Invoke(InputNames[inputIndex]) == true
            && TryGetInputValues(inputIndex) is { Length: > 0 } values && Array.TrueForAll(values, v => v == 0f);
    }

    /// <summary>
    /// Host-side ONNX values (Sequence / Optional / String / Bytes) keyed by tensor name.
    /// Shared with the executor for the life of a Run — float GPU tensors stay in <see cref="Inputs"/>/
    /// <see cref="Outputs"/>; non-float types never go through <c>ArrayView1D&lt;float&gt;</c>.
    /// Always non-null so sequence/string ops can SetHostOutput without a special executor path.
    /// </summary>
    public Dictionary<string, OnnxValue> HostValues { get; set; } = new(StringComparer.Ordinal);

    /// <summary>Output names parallel to <see cref="Outputs"/> — used to write <see cref="HostValues"/>.</summary>
    public string[] OutputNames { get; init; } = Array.Empty<string>();

    /// <summary>Does the node name output <paramref name="output"/>, so that somebody can read it?</summary>
    public bool Wants(int output) => output < Outputs.Length && Outputs[output] != null && (OutputNames.Length == 0 || (output < OutputNames.Length && !string.IsNullOrEmpty(OutputNames[output])));

    /// <summary>Quantized weight buffers (Q4_0, Q8_0, etc.) stored as raw bytes on GPU.
    /// When a weight tensor name appears here, operators should use fused dequantization
    /// kernels instead of regular float operations. Maps tensor name → byte ArrayView.</summary>
    public Dictionary<string, ArrayView1D<byte, Stride1D.Dense>>? QuantizedWeights { get; init; }

    /// <summary>The name the node calls its operator by; empty where an operator hands a part of its work to another.</summary>
    public string OpType { get; init; } = "";

    /// <summary>Operator registry for subgraph execution (If/Loop/Scan).
    /// Allows control flow operators to compile and execute embedded ONNX subgraphs.</summary>
    public OperatorRegistry? Registry { get; init; }

    /// <summary>
    /// Every tensor live in the ENCLOSING graph, for control-flow operators only.
    /// </summary>
    /// <remarks>
    /// ⚠️ ONNX subgraphs may read values from the enclosing scope WITHOUT declaring them as inputs, and an
    /// <c>If</c> node has exactly one input of its own - the condition. So a branch body that references a
    /// parent tensor could neither be compiled (no shape) nor executed (no tensor): it simply was not
    /// passed anything.
    ///
    /// That is invisible while every branch a model actually takes is self-contained. ZipVoice's decoder
    /// made it visible: an utterance longer than its precomputed [1999, 48] positional table takes a
    /// DIFFERENT branch - 156 nodes that read the parent's Gather output - and compiling it crashed with
    /// "shapes=(?; [1])". Short utterances take the other branch, a single Constant, which is why every
    /// test passed until the first realistic chat reply.
    ///
    /// ⚠️ Read ONLY for outer-scope capture. It is the executor's live tensor map, not a general-purpose
    /// back door: an operator reaching into it for anything else is reading state it has no contract with.
    /// </remarks>
    public IReadOnlyDictionary<string, Tensor>? ScopeTensors { get; init; }

    /// <summary>Names of tensors whose ONNX-declared dtype is integer (INT8/16/32/64, UINT8/16,
    /// BOOL). Populated at session-init by walking initializers (with their TensorProto.DataType),
    /// Cast nodes (with their `to` attribute), and known integer-producing ops (ArgMax, Shape,
    /// Size, NonZero, TopK indices). Lets operators honour int-vs-float semantic differences
    /// even though all storage in this pipeline is float32 -- the canonical case is ONNX Div,
    /// which is FLOOR division on integer dtypes but float division on FP dtypes. TF's
    /// `tf.floordiv` exports as Cast(int)+Div(int,int); without this set our Div produced
    /// 18.479 instead of 18 for the (argmax mod 48) keypoint X-coord decode in MoveNet.</summary>
    public HashSet<string>? IntegerTensorNames { get; init; }

    /// <summary>The ONNX element types of the graph's tensors as far as it tells them. Every value is stored as a float; what an operator gives can depend on the type all the same.</summary>
    public IReadOnlyDictionary<string, int>? TensorTypes { get; init; }

    /// <summary>The ONNX element type (<see cref="Onnx.OnnxDataType"/>) of an input; 0 when it is not known.</summary>
    public int TypeOf(int input) => TensorTypes != null && input < InputNames.Length && !string.IsNullOrEmpty(InputNames[input]) && TensorTypes.TryGetValue(InputNames[input], out int type) ? type : 0;

    /// <summary>True if all of this op's inputs are declared integer-typed in the ONNX graph.
    /// Returns false when IntegerTensorNames is null or any input is missing / non-integer.</summary>
    public bool AllInputsAreInteger()
    {
        if (IntegerTensorNames == null || InputNames.Length == 0) return false;
        foreach (var name in InputNames)
        {
            if (string.IsNullOrEmpty(name)) return false;
            if (!IntegerTensorNames.Contains(name)) return false;
        }
        return true;
    }

    /// <summary>Try to get pre-read float values for an input tensor (by index).
    /// Returns null if not available (tensor is dynamic, not pre-read).</summary>
    public float[]? TryGetInputValues(int inputIndex)
    {
        if (ConstantValues == null || inputIndex >= InputNames.Length) return null;
        var name = InputNames[inputIndex];
        if (string.IsNullOrEmpty(name)) return null;
        return ConstantValues.TryGetValue(name, out var vals) ? vals : null;
    }

    /// <summary>Host <see cref="OnnxValue"/> for input <paramref name="inputIndex"/>, or null.</summary>
    public OnnxValue? TryGetHostInput(int inputIndex)
    {
        if (inputIndex >= InputNames.Length) return null;
        var name = InputNames[inputIndex];
        if (string.IsNullOrEmpty(name)) return null;
        return HostValues.TryGetValue(name, out var v) ? v : null;
    }

    /// <summary>Resolve input as host value: HostValues entry, else wrap the GPU <see cref="Tensor"/>.</summary>
    public OnnxValue GetInputValue(int inputIndex)
    {
        var host = TryGetHostInput(inputIndex);
        if (host != null) return host;
        if (inputIndex >= Inputs.Length || Inputs[inputIndex] == null)
            throw new InvalidOperationException($"GetInputValue({inputIndex}): no input tensor.");
        return OnnxValue.FromTensor(Inputs[inputIndex]);
    }

    /// <summary>Write a host value for output <paramref name="outputIndex"/> into <see cref="HostValues"/>.</summary>
    public void SetHostOutput(int outputIndex, OnnxValue value)
    {
        ArgumentNullException.ThrowIfNull(value);
        string name;
        if (outputIndex < OutputNames.Length && !string.IsNullOrEmpty(OutputNames[outputIndex]))
            name = OutputNames[outputIndex];
        else
            name = $"__host_out_{outputIndex}";
        HostValues[name] = value;
        // If the value is a Tensor AND the output slot is a placeholder / different buffer,
        // leave Outputs[i] as the executor-owned buffer — callers that need the tensor on the
        // output slot should CopyFrom into Outputs[i] then wrap that. Retargeting Outputs[i]
        // here made SequenceAt/OptionalGetElement CopyFrom alias no-ops.
        if (value.Kind == OnnxValueKind.Tensor && value.Tensor != null && outputIndex < Outputs.Length
            && Outputs[outputIndex].ElementCount == 0)
            Outputs[outputIndex] = value.Tensor;
    }

    // ── Typed attribute accessors ──

    public int GetInt(string name, int defaultValue = 0)
        => Attributes.TryGetValue(name, out var v) ? Convert.ToInt32(v) : defaultValue;

    public float GetFloat(string name, float defaultValue = 0f)
        => Attributes.TryGetValue(name, out var v) ? Convert.ToSingle(v) : defaultValue;

    public long[] GetLongs(string name, long[]? defaultValue = null)
        => Attributes.TryGetValue(name, out var v) ? (long[])v : defaultValue ?? Array.Empty<long>();

    public int[] GetInts(string name, int[]? defaultValue = null)
    {
        // Called per node per forward by many operators: one lookup and a plain loop (LINQ over value types partly
        // runs in the interpreter under Blazor WASM AOT - 2026-10-02 DAv3 CPU profile).
        if (Attributes.TryGetValue(name, out var v))
        {
            if (v is int[] ia) return ia;
            if (v is long[] la)
            {
                var r = new int[la.Length];
                for (int i = 0; i < la.Length; i++) r[i] = (int)la[i];
                return r;
            }
        }
        return defaultValue ?? Array.Empty<int>();
    }

    public string GetString(string name, string defaultValue = "")
        => Attributes.TryGetValue(name, out var v) ? v.ToString()! : defaultValue;
}
