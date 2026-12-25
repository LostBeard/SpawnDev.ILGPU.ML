using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// The quantized multiply for Wasm, where a "thread" is a call on a CPU worker. The GPU kernels decode every weight again for each tile or row and share work among groups
/// Wasm has to emulate. Here a thread takes a few weight rows: it decodes one row into its own K floats (4 KB at K = 1,024: the L1 cache), then takes that row's dot product
/// with every input row, 16 sums side by side, which ILGPU joins into vector instructions.
/// </summary>
public partial class FusedDequantMatMul
{
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, WasmQuantShape>? _wasmQuant;
    private MemoryBuffer1D<float, Stride1D.Dense>? _wasmRow;
    private readonly List<MemoryBuffer1D<float, Stride1D.Dense>> _retiredWasmRows = new();

    /// <summary>Weights a thread decodes (A/B); 0: N / 128 rows a thread, as first written.</summary>
    internal static int WasmWeightsPerThread { get; set; } = 32768;

    private struct WasmQuantShape { public int M, K, N, Code, RowsPerThread, RowBytes; public BlockLayout Blocks; }

    /// <summary>input [M, K] x weight (raw GGUF blocks, N rows of K) -> output [M, N].</summary>
    private bool TryWasm(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<int, Stride1D.Dense> weight, ArrayView1D<float, Stride1D.Dense> output, int M, int K, int N, int code, BlockLayout blocks = default)
    {
        if (!WasmGemm.Applies(_accelerator)) return false;
        // About 32K weights a thread, whatever the shape. ILGPU sizes a launch's workers by the time it measured for the same kernel and item count, else by the
        // kernel's last time per item: rows by N alone gave every shape of a model ~128 threads, so the 4,864-wide feed-forward layers and the 128-wide key and value
        // layers shared one measurement (qwen2.5 0.5B on Wasm, 2026-12-17: an 896 x 4864 Q8_0 layer 7.7-11 ms in the model against 2 ms alone).
        int rows = WasmWeightsPerThread > 0 ? Math.Clamp(WasmWeightsPerThread / K, 1, 64) : Math.Clamp(N / 128, 1, 64), threads = (N + rows - 1) / rows;
        long need = (long)threads * K;
        if (need > int.MaxValue / 4) return false;
        if (_wasmRow == null || _wasmRow.Length < need)
        {
            if (_wasmRow != null) _retiredWasmRows.Add(_wasmRow);   // queued work may still use it: freed on Dispose
            _wasmRow = _accelerator.Allocate1D<float>(need);
        }
        _wasmQuant ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, WasmQuantShape>(WasmQuantImpl);
        _wasmQuant(threads, input, weight, _wasmRow.View, output, new WasmQuantShape { M = M, K = K, N = N, Code = code, RowsPerThread = rows, RowBytes = code == BlockCode ? 0 : RowBytesOf(code, K), Blocks = blocks });
        LastGemmKernel = "wasm";
        return true;
    }

    private long ReleaseWasmScratch()
    {
        long freed = 0; if (_wasmRow != null) _retiredWasmRows.Add(_wasmRow);
        _wasmRow = null;
        foreach (var b in _retiredWasmRows) { freed += b.LengthInBytes; b.Dispose(); }
        _retiredWasmRows.Clear();
        return freed;
    }

    private static void WasmQuantImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<int, Stride1D.Dense> weight, ArrayView1D<float, Stride1D.Dense> row, ArrayView1D<float, Stride1D.Dense> output, WasmQuantShape p)
    {
        int s = i * p.K, first = i * p.RowsPerThread, end = IntrinsicMath.Min(first + p.RowsPerThread, p.N);
        for (int n = first; n < end; n++)
        {
            int w = n * p.RowBytes;
            if (p.Code == 4) WasmRowQ4K(weight, w, row, s, p.K);
            else if (p.Code == 5) WasmRowQ6K(weight, w, row, s, p.K);
            else if (p.Code == 0) WasmRowQ8(weight, w, row, s, p.K);
            else if (p.Code == 11) WasmRowQ5K(weight, w, row, s, p.K);
            else if (p.Code == BlockCode) WasmRowBlocks(weight, n, row, s, p.K, p.Blocks);
            else for (int k = 0; k < p.K; k++) row[s + k] = DecodeOf(p.Code, weight, w, k);

            for (int m = 0; m < p.M; m++)
            {
                int x = m * p.K, y = s, k = 0;
                float c0 = 0f; float c1 = 0f; float c2 = 0f; float c3 = 0f; float c4 = 0f; float c5 = 0f; float c6 = 0f; float c7 = 0f;
                float c8 = 0f; float c9 = 0f; float c10 = 0f; float c11 = 0f; float c12 = 0f; float c13 = 0f; float c14 = 0f; float c15 = 0f;
                for (; k + 16 <= p.K; k += 16)
                {
                    c0 = float.MultiplyAddEstimate(input[x], row[y], c0);
                    c1 = float.MultiplyAddEstimate(input[x + 1], row[y + 1], c1);
                    c2 = float.MultiplyAddEstimate(input[x + 2], row[y + 2], c2);
                    c3 = float.MultiplyAddEstimate(input[x + 3], row[y + 3], c3);
                    c4 = float.MultiplyAddEstimate(input[x + 4], row[y + 4], c4);
                    c5 = float.MultiplyAddEstimate(input[x + 5], row[y + 5], c5);
                    c6 = float.MultiplyAddEstimate(input[x + 6], row[y + 6], c6);
                    c7 = float.MultiplyAddEstimate(input[x + 7], row[y + 7], c7);
                    c8 = float.MultiplyAddEstimate(input[x + 8], row[y + 8], c8);
                    c9 = float.MultiplyAddEstimate(input[x + 9], row[y + 9], c9);
                    c10 = float.MultiplyAddEstimate(input[x + 10], row[y + 10], c10);
                    c11 = float.MultiplyAddEstimate(input[x + 11], row[y + 11], c11);
                    c12 = float.MultiplyAddEstimate(input[x + 12], row[y + 12], c12);
                    c13 = float.MultiplyAddEstimate(input[x + 13], row[y + 13], c13);
                    c14 = float.MultiplyAddEstimate(input[x + 14], row[y + 14], c14);
                    c15 = float.MultiplyAddEstimate(input[x + 15], row[y + 15], c15);
                    x += 16; y += 16;
                }
                float sum = ((c0 + c1) + (c2 + c3)) + ((c4 + c5) + (c6 + c7)) + (((c8 + c9) + (c10 + c11)) + ((c12 + c13) + (c14 + c15)));
                for (; k < p.K; k++) { sum = float.MultiplyAddEstimate(input[x], row[y], sum); x++; y++; }
                output[m * p.N + n] = sum;
            }
        }
    }

    // The formats models mostly use, a block at a time: its scales are read once, not once a value as in DecodeOf. The same values.
    private static void WasmRowQ8(ArrayView1D<int, Stride1D.Dense> w, int at, ArrayView1D<float, Stride1D.Dense> row, int s, int K)
    {
        for (int b = 0; b < K; b += 32)
        {
            float d = HalfToFloatFinite(ReadByte(w, at) | (ReadByte(w, at + 1) << 8));
            for (int l = 0; l < 32; l++) row[s + b + l] = SignExtend8(ReadByte(w, at + 2 + l)) * d;
            at += 34;
        }
    }

    private static void WasmRowQ4K(ArrayView1D<int, Stride1D.Dense> w, int at, ArrayView1D<float, Stride1D.Dense> row, int s, int K)
    {
        for (int b = 0; b < K; b += 256)
        {
            float d = HalfToFloatFinite(ReadByte(w, at) | (ReadByte(w, at + 1) << 8)), dmin = HalfToFloatFinite(ReadByte(w, at + 2) | (ReadByte(w, at + 3) << 8));
            for (int j = 0; j < 8; j++)   // 32 values share a scale and a minimum (ggml get_scale_min_k4)
            {
                int sj = ReadByte(w, at + 4 + j), sj4 = ReadByte(w, at + 8 + j), sc = sj & 63, mn = sj4 & 63;
                if (j >= 4)
                {
                    sc = (sj4 & 0xF) | ((ReadByte(w, at + j) >> 6) << 4);
                    mn = (sj4 >> 4) | ((sj >> 6) << 4);
                }
                float ds = d * sc, dm = dmin * mn;
                int q = at + 16 + 32 * (j >> 1), shift = 4 * (j & 1), o = s + b + 32 * j;
                for (int l = 0; l < 32; l++) row[o + l] = ds * ((ReadByte(w, q + l) >> shift) & 0xF) - dm;
            }
            at += 144;
        }
    }

    private static void WasmRowQ5K(ArrayView1D<int, Stride1D.Dense> w, int at, ArrayView1D<float, Stride1D.Dense> row, int s, int K)
    {
        for (int b = 0; b < K; b += 256)
        {
            float d = HalfToFloatFinite(ReadByte(w, at) | (ReadByte(w, at + 1) << 8)), dmin = HalfToFloatFinite(ReadByte(w, at + 2) | (ReadByte(w, at + 3) << 8));
            for (int j = 0; j < 8; j++)   // 32 values share a scale and a minimum (ggml get_scale_min_k4)
            {
                int sj = ReadByte(w, at + 4 + j), sj4 = ReadByte(w, at + 8 + j), sc = sj & 63, mn = sj4 & 63;
                if (j >= 4)
                {
                    sc = (sj4 & 0xF) | ((ReadByte(w, at + j) >> 6) << 4);
                    mn = (sj4 >> 4) | ((sj >> 6) << 4);
                }
                float ds = d * sc, dm = dmin * mn;
                int q = at + 48 + 32 * (j >> 1), shift = 4 * (j & 1), o = s + b + 32 * j;
                for (int l = 0; l < 32; l++) row[o + l] = ds * (((ReadByte(w, q + l) >> shift) & 0xF) | (((ReadByte(w, at + 16 + l) >> j) & 1) << 4)) - dm;
            }
            at += 176;
        }
    }

    private static void WasmRowQ6K(ArrayView1D<int, Stride1D.Dense> w, int at, ArrayView1D<float, Stride1D.Dense> row, int s, int K)
    {
        for (int b = 0; b < K; b += 256)
        {
            float d = HalfToFloatFinite(ReadByte(w, at + 208) | (ReadByte(w, at + 209) << 8));
            for (int g = 0; g < 16; g++)   // 16 values share a scale
            {
                int half = g >> 3, variant = (g >> 1) & 3, l0 = 16 * (g & 1);
                float ds = d * SignExtend8(ReadByte(w, at + 192 + 8 * half + (g & 1) + 2 * variant));
                int low = at + 64 * half + 32 * (variant & 1) + l0, high = at + 128 + 32 * half + l0, shift = 4 * (variant >> 1), o = s + b + 16 * g;
                for (int l = 0; l < 16; l++)
                    row[o + l] = ds * ((((ReadByte(w, low + l) >> shift) & 0xF) | (((ReadByte(w, high + l) >> (2 * variant)) & 3) << 4)) - 32);
            }
            at += 210;
        }
    }
}
