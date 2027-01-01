namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>What a feed-forward makes of its gate and up products, as a type a product kernel is compiled for (<see cref="FusedDequantMatMul.ForwardGated"/>).</summary>
internal interface IGate
{
    /// <summary>False: a plain product, <see cref="Of"/> is never asked.</summary>
    bool Gated { get; }
    float Of(float gate, float up);
}

/// <summary>Which <see cref="IGate"/>.</summary>
internal enum GateKind { None, Silu, GeluTanh, Gelu }

/// <summary>The same expressions as the kernels of the operators SwiGLU and GeGLU.</summary>
internal static class Gates
{
    internal struct None : IGate { public readonly bool Gated => false; public readonly float Of(float gate, float up) => 0f; }
    internal struct Silu : IGate { public readonly bool Gated => true; public readonly float Of(float gate, float up) => ActivationKernels.SwiGluOf(gate, up); }
    internal struct GeluTanh : IGate { public readonly bool Gated => true; public readonly float Of(float gate, float up) => ElementWiseKernels.GatedGeluTanhOf(gate, up, 0f); }
    internal struct Gelu : IGate { public readonly bool Gated => true; public readonly float Of(float gate, float up) => ElementWiseKernels.GatedGeluOf(gate, up, 0f); }
}
