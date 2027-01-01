using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using F4 = SpawnDev.ILGPU.ML.Kernels.Vec4LoadMatMul.F4;

namespace SpawnDev.ILGPU.ML.Kernels;

using FV = ArrayView1D<float, Stride1D.Dense>;

// Short prompts: whole numbers on the tensor cores (MmaWhole) from RTX 20 on, inputs in 16 bits as in Act16, whose tiles hold 64 and 128 rows and whose instruction begins with the RTX 30.
public partial class FusedDequantMatMul
{
    /// <summary>
    /// A few rows, 9 and more, times Q4_K and Q6_K with 16-bit inputs on Turing's integer tensor instructions (<see cref="MmaWhole"/>). Null, the default: up to <see cref="WholeRowsMost"/>; true: on every card with tensor cores, any number of rows from 9 on (tests); false: never. Env GGUF_WHOLE_ROWS=1 / 0.
    /// MEASURED (RTX 2060, 12-30, a product by itself, us, the way before -> this, 16 / 32 rows): Q4_K 2560 -> 9728 195 -> 86, 201 -> 134; 4096 -> 2560 102 -> 44, 105 -> 67; Q6_K 9728 -> 2560 396 -> 123, 436 -> 188; 2560 -> 1024 48 -> 14, 51 -> 21.
    /// MEASURED (Qwen3 4B, prompts in tokens a second, before -> this): RTX 2060, 12 / 16 / 24 / 40 / 64 tokens 307 -> 691, 406 -> 923, 592 -> 925, 777 -> 1,050, 1,178 -> 1,283; RTX 4070, 12 / 16 / 24 / 32 / 40 669 -> 1,186, 923 -> 1,561, 1,418 -> 2,017, 1,857 -> 2,271, 1,974 -> 2,160, but 64 3,022 -> 2,804.
    /// </summary>
    public static bool? WholeRows = Environment.GetEnvironmentVariable("GGUF_WHOLE_ROWS") switch { "1" => true, "0" => false, _ => null };
    /// <summary>The most rows the default sends here; null: 64 on RTX 20, 40 on newer cards (past 32 the matrix is read again for the next 32). Env GGUF_WHOLE_ROWS_MOST.</summary>
    internal static int? WholeRowsMost = int.TryParse(Environment.GetEnvironmentVariable("GGUF_WHOLE_ROWS_MOST"), out int wholeMost) ? wholeMost : null;

    private Action<Index1D, FV, ArrayView1D<byte, Stride1D.Dense>, ArrayView<F4>, int, int>? _wholeInputs;
    private readonly Dictionary<(int Rows, GateKind Gate), Action<KernelConfig, ArrayView<W16>, ArrayView<F4>, ArrayView<long>, ArrayView<long>, FV, int, int, int, int>> _whole4 = new();
    private readonly Dictionary<(int Rows, GateKind Gate), Action<KernelConfig, ArrayView<W16>, ArrayView<F4>, ArrayView<int>, ArrayView<int>, FV, int, int, int, int>> _whole6 = new();

    // a switch that names another way is followed
    private bool WholeRowsServe(GGMLType type, int M, int K) => WholeRows != false && type is GGMLType.Q4_K or GGMLType.Q6_K && K % (type == GGMLType.Q6_K ? 512 : 256) == 0 && _accelerator.AcceleratorType == AcceleratorType.Cuda && CudaCaps.TuringTensorCores(_accelerator) && CanShuffle32
        && M > RowsMax && (WholeRows == true || M <= (WholeRowsMost ?? (CudaCaps.TensorCores(_accelerator) ? 40 : 64)) && Packed16 == null && Act16 == null && !ForceSm75Mma && EnableMmaGemm && MmaScratchMinRows == null && HalfSums == 0 && Packed16SmallTiles == null && !(Int8ActGemv && Int8ActGemm));

    private bool TryWholeRows(FV input, ArrayView1D<byte, Stride1D.Dense> weight, FV output, int M, int K, int N, GGMLType type, ArrayView1D<byte, Stride1D.Dense> up, GateKind gate)
    {
        if (!WholeRowsServe(type, M, K) || (M + 7L) * K > int.MaxValue / 2) return false;
        if (WholeRows != true && type == GGMLType.Q4_K && CudaCaps.TensorCores(_accelerator) && Rows8Wanted(M, K, N)) return false;      // 8-bit inputs where they are faster (ProductRounding)
        bool six = type == GGMLType.Q6_K, gated = gate != GateKind.None; int apart = six ? 3 : 15; if ((((IContiguousArrayView)weight.BaseView).IndexInBytes & apart) != 0 || gated && (((IContiguousArrayView)up.BaseView).IndexInBytes & apart) != 0) return false;
        int eights = (M + 7) / 8, values = eights * 8 * K, blocks = K >> 8; var qs = GrowScratch(ref _s8A, values / 2).View.SubView(0, values / 2); var ds = GrowScratch(ref _s8As, values / 16).View.SubView(0, values / 16);
        (_wholeInputs ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, FV, ArrayView1D<byte, Stride1D.Dense>, ArrayView<F4>, int, int>(WholeInputsImpl))(M * K, input.SubView(0, (long)M * K), qs.Cast<uint, byte>(), ds.BaseView.Cast<F4>(), K, six ? 1 : 0);
        var a = qs.BaseView.Cast<W16>(); var s = ds.BaseView.Cast<F4>(); if (!gated) up = weight; int cols = gated ? 8 : 16;
        for (int first = 0; first < M;)
        {
            // 32 rows a warp as often as they are full, then the rest
            int left = M - first, high = left >= 32 ? 4 : (left + 7) / 8, rows = left >= 32 ? left / 32 * 32 : left, down = (rows + 8 * high - 1) / (8 * high);
            // MEASURED (RTX 2060): four warps share the inputs, five where that divides them evenly and few rows leave room for them
            int parts = Math.Min(blocks, !six && high < 4 && (blocks % 5 == 0 || blocks > 20) ? 5 : 4); var config = new KernelConfig(down * ((N + cols - 1) / cols), 32 * parts); long eight = first / 8;
            var ax = a.SubView(eight * K, (long)high * down * K); var sx = s.SubView(eight * (K >> 3), (long)high * down * (K >> 3)); var to = output.SubView((long)first * N, (long)rows * N);
            if (six) Whole6(high, gate)(config, ax, sx, weight.BaseView.Cast<int>(), up.BaseView.Cast<int>(), to, rows, K, N, parts); else Whole4(high, gate)(config, ax, sx, weight.BaseView.Cast<long>(), up.BaseView.Cast<long>(), to, rows, K, N, parts);
            first += rows;
        }
        LastGemmKernel = $"mma-whole-{type}" + (gated ? "-gated" : ""); return true;
    }

    private Action<KernelConfig, ArrayView<W16>, ArrayView<F4>, ArrayView<long>, ArrayView<long>, FV, int, int, int, int> Whole4(int high, GateKind gate)
        => _whole4.TryGetValue((high, gate), out var kernel) ? kernel : _whole4[(high, gate)] = gate switch { GateKind.Silu => Whole4<Gates.Silu>(high), GateKind.GeluTanh => Whole4<Gates.GeluTanh>(high), GateKind.Gelu => Whole4<Gates.Gelu>(high), _ => Whole4<Gates.None>(high) };
    private Action<KernelConfig, ArrayView<W16>, ArrayView<F4>, ArrayView<int>, ArrayView<int>, FV, int, int, int, int> Whole6(int high, GateKind gate)
        => _whole6.TryGetValue((high, gate), out var kernel) ? kernel : _whole6[(high, gate)] = gate switch { GateKind.Silu => Whole6<Gates.Silu>(high), GateKind.GeluTanh => Whole6<Gates.GeluTanh>(high), GateKind.Gelu => Whole6<Gates.Gelu>(high), _ => Whole6<Gates.None>(high) };
    private Action<KernelConfig, ArrayView<W16>, ArrayView<F4>, ArrayView<long>, ArrayView<long>, FV, int, int, int, int> Whole4<TG>(int high) where TG : unmanaged, IGate
        => _accelerator.LoadStreamKernel<ArrayView<W16>, ArrayView<F4>, ArrayView<long>, ArrayView<long>, FV, int, int, int, int>(high switch { 1 => MmaWhole.Q4KRows8<TG>, 2 => MmaWhole.Q4KRows16<TG>, 3 => MmaWhole.Q4KRows24<TG>, _ => MmaWhole.Q4KRows32<TG> });
    private Action<KernelConfig, ArrayView<W16>, ArrayView<F4>, ArrayView<int>, ArrayView<int>, FV, int, int, int, int> Whole6<TG>(int high) where TG : unmanaged, IGate
        => _accelerator.LoadStreamKernel<ArrayView<W16>, ArrayView<F4>, ArrayView<int>, ArrayView<int>, FV, int, int, int, int>(high switch { 1 => MmaWhole.Q6KRows8<TG>, 2 => MmaWhole.Q6KRows16<TG>, 3 => MmaWhole.Q6KRows24<TG>, _ => MmaWhole.Q6KRows32<TG> });

    // QuantizeA16Impl (a lane a value, a warp 32 of a row) with the places the instruction takes them from: 8 rows x 32 values are 32 lanes x 16 bytes, l of two steps, then h. Q4_K: a lane has eight values side by side, four a step. Q6_K: a step is
    // the 16 values of one scale; a block with an odd number starts in the middle of a word there, so its values lie two places on (the first and last two share a lane)
    private static void WholeInputsImpl(Index1D i, FV x, ArrayView1D<byte, Stride1D.Dense> qa, ArrayView<F4> ds, int K, int six)
    {
        int at = i, lane = at & 31, r = at / K, k = at - r * K; float v = x[at], amax = MathF.Abs(v);
        for (int off = 16; off > 0; off >>= 1) amax = MathF.Max(amax, Warp.ShuffleXor(amax, off));
        float d = amax / 32512f; int q = 0;
        if (d > 0f) { float t = v / d; q = (int)(t + (t >= 0f ? .5f : -.5f)); q = Math.Max(-32512, Math.Min(32512, q)); }
        int l = (q << 24) >> 24, sum = q; for (int off = 16; off > 0; off >>= 1) sum += Warp.ShuffleXor(sum, off);
        int row = (r >> 3) * (K >> 6) + (k >> 6), sub = (k >> 5) & 1, holder = lane >> 3, step = (lane >> 2) & 1, place = lane & 3;
        if (six != 0) { int p = lane & 15; if (((k >> 8) & 1) != 0) p = p < 2 ? p : p >= 14 ? p - 12 : p + 2; holder = p >> 2; step = lane >> 4; place = p & 3; }
        int to = ((row * 2 + sub) * 32 + (r & 7) * 4 + holder) * 16 + step * 4 + place; qa[to] = (byte)(l & 0xFF); qa[to + 8] = (byte)(((q - l) >> 8) & 0xFF);
        if (lane == 0) { var f = ds.Cast<float>(); int o = (row * 8 + (r & 7)) * 4 + 2 * sub; f[o] = d; f[o + 1] = d * sum; }
    }
}
