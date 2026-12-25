using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// Small whole numbers packed into the bits of 8 bit words, along an axis (ONNX Pack and Unpack): groups of digits as one number of so many bits, one number behind the other from the lowest bit of the
/// first word on.
/// </summary>
public class PackedCodeKernels(Accelerator accelerator) : IDisposable
{
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, Codes>? _pack, _unpack;

    /// <summary>How the codes lie. Public because ILGPU's launchers, in an assembly of their own, take it.</summary>
    public struct Codes
    {
        /// <summary>Codes and words along the axis; elements behind the axis; values a digit can have; digits of a group; bits of a group; bits of a word.</summary>
        public int Count, Words, Inner, Radix, Digits, Bits, WordBits;
    }

    /// <summary>codes [before, count, inner] -&gt; words [before, words, inner].</summary>
    internal void Pack(ArrayView1D<float, Stride1D.Dense> codes, ArrayView1D<float, Stride1D.Dense> words, int count, Codes s)
    {
        if (count > 0) (_pack ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, Codes>(PackImpl))(count, codes, words, s);
    }

    /// <summary>words [before, words, inner] -&gt; codes [before, count, inner].</summary>
    internal void Unpack(ArrayView1D<float, Stride1D.Dense> words, ArrayView1D<float, Stride1D.Dense> codes, int count, Codes s)
    {
        if (count > 0) (_unpack ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, Codes>(UnpackImpl))(count, words, codes, s);
    }

    private static void PackImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> codes, ArrayView1D<float, Stride1D.Dense> words, Codes s)
    {
        int inner = i % s.Inner, rest = i / s.Inner, word = rest % s.Words, row = rest / s.Words * s.Count, firstBit = word * s.WordBits;
        ulong bits = 0;
        int last = (firstBit + s.WordBits - 1) / s.Bits, groups = (s.Count + s.Digits - 1) / s.Digits;
        for (int g = firstBit / s.Bits; g <= last && g < groups; g++)
        {
            ulong value = 0;
            for (int d = s.Digits - 1; d >= 0; d--)
            {
                int at = g * s.Digits + d; ulong digit = 0;
                if (at < s.Count) digit = (uint)codes[(row + at) * s.Inner + inner];
                value = value * (uint)s.Radix + digit;
            }
            int shift = g * s.Bits - firstBit;
            bits |= shift >= 0 ? value << shift : value >> -shift;
        }
        words[i] = (uint)bits & (0xFFFFFFFFu >> (32 - s.WordBits));
    }

    private static void UnpackImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> words, ArrayView1D<float, Stride1D.Dense> codes, Codes s)
    {
        int inner = i % s.Inner, rest = i / s.Inner, code = rest % s.Count, row = rest / s.Count * s.Words, group = code / s.Digits, digit = code % s.Digits, firstBit = group * s.Bits;
        ulong value = 0;
        int last = (firstBit + s.Bits - 1) / s.WordBits;
        for (int w = firstBit / s.WordBits; w <= last && w < s.Words; w++)
        {
            ulong word = (uint)words[(row + w) * s.Inner + inner];
            int shift = w * s.WordBits - firstBit;
            value |= shift >= 0 ? word << shift : word >> -shift;
        }
        value &= 0xFFFFFFFFFFFFFFFFul >> (64 - s.Bits);
        for (int d = 0; d < digit; d++) value /= (uint)s.Radix;
        codes[i] = (uint)(value % (uint)s.Radix);
    }

    /// <summary>Nothing to free: the kernels belong to the accelerator.</summary>
    public void Dispose() { }
}
