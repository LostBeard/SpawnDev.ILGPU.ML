using ILGPU;
using ILGPU.Runtime.Cuda;
using System.Runtime.InteropServices;

namespace SpawnDev.ILGPU.ML.Kernels;

// What the generated kernels of this assembly and the kernels of SpawnDev.ILGPU.ML share. It sits here because this assembly is below ML.

// 16-byte struct-of-4-ints: bind a weight chunk as ArrayView<W16> + AsAligned16() so ILGPU's PTX backend
// emits a single 128-bit ld.v4.b32 (= SASS LDG.E.128) instead of 4 scalar ld.b32 — the decode-GEMV
// weight-bandwidth lever (PROVEN by Geordi, VectorizedLoadPtxDump). Sequential layout: a,b,c,d = the 4
// consecutive int words. See GemvDp4aQ4_KImpl.
/// <summary>16 bytes as four ints: the 128-bit weight load unit (public: ILGPU maps it as a kernel parameter).</summary>
[StructLayout(LayoutKind.Sequential)]
public struct W16 { public int a, b, c, d; }

/// <summary>4xf32, 16 bytes - the 128-bit load vehicle (PTX ld.v4.b32 / WGSL vec4&lt;f32&gt;).</summary>
[StructLayout(LayoutKind.Sequential)]
public struct F4 { public float A, B, C, D; }

/// <summary>What a feed-forward makes of its gate and up products, as a type a product kernel is compiled for (<c>FusedDequantMatMul.ForwardGated</c>).</summary>
internal interface IGate
{
    /// <summary>False: a plain product, <see cref="Of"/> is never asked.</summary>
    bool Gated { get; }
    float Of(float gate, float up);
}

/// <summary>Conversions and packed fields in device code.</summary>
internal static class KernelBits
{
    // from here on a float rounds to infinity as a 16-bit float; RangeTop: the exponent a scaled row ends at
    internal const float Fp16Ends = 65520f; internal const int RangeTop = 14;

    // fp16 bits -> float, exact: subnormals scaled, the exponent built in the float's bits (inf / nan do not occur in a block scale)
    internal static float HalfBits(int h)
    {
        int exp = (h >> 10) & 0x1F, man = h & 0x3FF;
        float r = exp == 0 ? man * (1f / 16777216f) : Interop.IntAsFloat((uint)(((exp + 112) << 23) | (man << 13)));
        return (h & 0x8000) != 0 ? -r : r;
    }

    /// <summary>Branchless FP16-bits → float for PER-ELEMENT loop bodies. Handles
    /// normals, subnormals, and signed zero exactly; Inf/NaN map to a large finite
    /// value (a valid GGUF weight scale is never Inf/NaN - the full-semantics
    /// <see cref="HalfToFloat"/> stays for per-block use). Zero branches/selects:
    /// the branchy version inlined twice per loop iteration multiplied the WebGL
    /// GLSL emitter's block duplication (1.2MB -> ~70KB; measured 2026-06-11).</summary>
    internal static float HalfToFloatFinite(int h)
    {
        // Built from BITS, exact on every backend: a normal half's float is sign | (exp + 112) << 23 | mant << 13, and a
        // subnormal's is mant * 2^-24 (exact: a 10-bit integer times a power of two). This used to be
        // (1 + mant / 1024) * MathF.Pow(2f, exp - 15): inlined into the dequant GEMM / GEMV inner loops, that was a separate
        // __nv_powf call per conversion on CUDA with LibDevice (SpawnDev.ILGPU 5.4.19+, 9 per TiledGemmImpl / GemvRowsImpl
        // iteration), and without LibDevice Exp(y * Log(2)), which is not exactly a power of two (scales off in their low bits).
        int sign = (h >> 15) & 1;
        int exp = (h >> 10) & 0x1F;
        int mant = h & 0x3FF;
        int normMask = (-exp) >> 31;                                     // all ones when exp > 0
        int normBits = ((exp + 112) << 23) | (mant << 13);
        int subBits = (int)Interop.FloatAsInt(mant * (1f / 16777216f));  // mant * 2^-24; mant 0 gives +0
        int bits = (normBits & normMask) | (subBits & ~normMask) | (sign << 31);
        return Interop.IntAsFloat((uint)bits);
    }

    /// <summary>Convert FP16 bits to float.</summary>
    internal static float HalfToFloat(int h)
    {
        // Finite halves (zeros, subnormals, normals) through the one bit-built conversion; only Inf / NaN differ.
        // (The zero used to be the constant `sign == 1 ? -0f : 0f`, which SpawnDev.ILGPU 5.4.20 emitted as +0 on WebGPU and
        // WebGL - reported to SpawnDev.ILGPU 2026-11-09; F16_DequantHalfToFloat_AllBitPatterns_Exact caught it.)
        if (((h >> 10) & 0x1F) == 31)
        {
            // Inf keeps its sign; NaN keeps sign and payload (half mantissa in the top of the float mantissa)
            return Interop.IntAsFloat((uint)((((h >> 15) & 1) << 31) | 0x7F800000 | ((h & 0x3FF) << 13)));
        }
        return HalfToFloatFinite(h);
    }

    // byte i (0..11) of a Q4_K super-block's scale bytes, held in the header's last three words
    internal static int ScaleByte(int b0, int b1, int b2, int i)
    {
        int word = (i >> 2) == 0 ? b0 : (i >> 2) == 1 ? b1 : b2;
        return (word >> ((i & 3) << 3)) & 0xFF;
    }

    // sub-block j's 6-bit scale (low byte) and min (high byte), from the scale bytes in registers (GetScaleMinK4's packing)
    internal static int ScaleMinRegs(int b0, int b1, int b2, int j)
    {
        bool low = j < 4;
        int bj = ScaleByte(b0, b1, b2, j), bj4 = ScaleByte(b0, b1, b2, j + 4), bjm4 = ScaleByte(b0, b1, b2, low ? j : j - 4);
        int sc = low ? (bj & 63) : ((bj4 & 0xF) | ((bjm4 >> 6) << 4));
        int mn = low ? (bj4 & 63) : ((bj4 >> 4) | ((bj >> 6) << 4));
        return sc | (mn << 8);
    }

    // two int8 (the bytes of u, a ushort of a Q8_0 block) times d, rounded to f16 (nearest even), packed low / high
    internal static uint Q8PairF16(int u, float d)
    {
        float lo = d * ((u << 24) >> 24), hi = d * ((u << 16) >> 24);
        CudaAsm.Emit("{ .reg .b16 plo, phi; cvt.rn.f16.f32 plo, %1; cvt.rn.f16.f32 phi, %2; mov.b32 %0, {plo, phi}; }", out uint packed, lo, hi);
        return packed;
    }

    // the factor that brings a row whose largest value is `most` into range, and the one that undoes it
    internal static void RangeOf(float most, out float up, out float down)
    {
        int e = (int)((Interop.FloatAsInt(most) >> 23) & 255); bool over = most >= Fp16Ends && e < 255;          // infinity stays infinity
        up = over ? Interop.IntAsFloat((uint)((254 + RangeTop - e) << 23)) : 1f; down = over ? Interop.IntAsFloat((uint)((e - RangeTop) << 23)) : 1f;
    }

    internal static uint Halves(float first, float second)
    {
        CudaAsm.Emit("{ .reg .b16 plo, phi; cvt.rn.f16.f32 plo, %1; cvt.rn.f16.f32 phi, %2; mov.b32 %0, {plo, phi}; }", out uint packed, first, second); return packed;
    }
}
