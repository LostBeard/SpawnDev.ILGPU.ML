using System.Numerics;
using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Kernels;

using FV = ArrayView1D<float, Stride1D.Dense>;

public partial class FusedAttentionKernel
{
    /// <summary>
    /// A prompt's attention over an fp16 K/V store on CUDA's tensor cores (<see cref="PromptCores"/>): heads of 64, 128, 256 and 512, with or without a sliding window. null = from <see cref="FlashMinQueries"/> queries on; true: for
    /// any number; false: never, and not in blocks either (<see cref="PromptAttention"/>, what other cards run). Env GGUF_ATTN_FLASH. The keys and values are read as they are stored, the queries and the weights are rounded to fp16, as in the batch decoder's prompts since 2026-11-02.
    /// Until then the Generator read long prompts without them: Ministral 3 3B took 23 times as long in here for 7.8 times the tokens (Lore, 2026-12-29, RTX 2060: 1,697 of 2,063 ms at 4,000).
    /// MEASURED (RTX 4070, 2026-12-29): 16 to 1,024 queries 3.5 to 22 times as fast as the kernels before. A prompt of 4,000 tokens: Ministral 3 3B 1,946 -> 4,995 tokens a second, Gemma 3 4B 3,031 -> 5,126, Gemma 4 E4B 2,542 -> 3,644, E2B 3,738 -> 6,303, the same first tokens.
    /// Against an fp32 store over 1,024 + 512 tokens as near as before (KL 2.5E-7, 1.3E-6, 5.6E-6; before 2.6E-7, 1.1E-6, 4.2E-6), no other token first where the lead is 0.1 or more.
    /// </summary>
    public static bool? FlashPrompts = Environment.GetEnvironmentVariable("GGUF_ATTN_FLASH") switch { "1" => true, "0" => false, _ => null };
    /// <summary>A group takes 128 rows (64 of 256 values, 32 of 512), and rows that are not there cost as much as others: up to 8 queries the kernels before are as fast behind 256 keys and up to 6 times as fast behind 4,000 (RTX 4070), 16 are 4 to 7 times as fast here.</summary>
    public static int FlashMinQueries = 9;
    /// <summary>Attentions that ran on these kernels.</summary>
    public long FlashCalls { get; private set; }
    /// <summary>Attentions that ran on <see cref="PromptAttention"/>'s kernels.</summary>
    public long PromptBlockCalls { get; private set; }
    private readonly Dictionary<(int HeadDim, Type Word), IDisposable> _promptBlocks = new();
    private PromptCores? _cores;

    // a prompt behind what the store holds: on the tensor cores where the card has them, in blocks on the others
    private bool TryFlash<T>(FV Q, ArrayView1D<T, Stride1D.Dense> K, ArrayView1D<T, Stride1D.Dense> V, FV output, int nHeads, int kvHeads, int seqQ, int seqKV, int headDim, bool causal, int window, int kvOffset, float scale,
        bool seqMajor, long storeKeys) where T : unmanaged, INumber<T>
    {
        // the queries are the last rows of what the store holds
        if (FlashPrompts == false && PromptAttention.Enabled != true || !causal || !seqMajor || seqQ < 2 || kvOffset < 0 || kvOffset + seqQ != seqKV || seqKV > storeKeys) return false;
        if (((((IContiguousArrayView)K.BaseView).IndexInBytes | ((IContiguousArrayView)V.BaseView).IndexInBytes) & 3) != 0) return false;
        if (PromptAttention.Enabled != true && TryCores(Q, K, V, output, nHeads, kvHeads, seqQ, headDim, window, kvOffset, scale)) return true; if (typeof(T) == typeof(sbyte)) return false;
        return TryBlocks(Q, K, V, output, nHeads, kvHeads, seqQ, headDim, window, kvOffset, scale);
    }

    private bool TryCores<T>(FV Q, ArrayView1D<T, Stride1D.Dense> K, ArrayView1D<T, Stride1D.Dense> V, FV output, int nHeads, int kvHeads, int seqQ, int headDim, int window, int kvOffset, float scale) where T : unmanaged
    {
        bool eight = typeof(T) == typeof(sbyte); if (!eight && typeof(T) != typeof(global::ILGPU.Half) || FlashPrompts == null && seqQ < FlashMinQueries || !PromptCores.Takes(_accelerator, headDim)) return false;
        _cores ??= new(_accelerator); if (eight) _cores.RunEight(Q, K.BaseView.Cast<uint>(), V.BaseView.Cast<uint>(), output, seqQ, nHeads, kvHeads, headDim, kvOffset, window, scale); else _cores.Run(Q, K.BaseView.Cast<uint>(), V.BaseView.Cast<uint>(), output, seqQ, nHeads, kvHeads, headDim, kvOffset, window, scale);
        FlashCalls++; return true;
    }

    private bool TryBlocks<T>(FV Q, ArrayView1D<T, Stride1D.Dense> K, ArrayView1D<T, Stride1D.Dense> V, FV output, int nHeads, int kvHeads, int seqQ, int headDim, int window, int kvOffset, float scale) where T : unmanaged
    {
        if (seqQ < PromptAttention.LeastFor(_accelerator, headDim) || !PromptAttention.Takes<T>(_accelerator, headDim, nHeads, kvHeads)) return false;
        if (!_promptBlocks.TryGetValue((headDim, typeof(T)), out var blocks)) _promptBlocks[(headDim, typeof(T))] = blocks = new PromptAttention.Blocks<T>(_accelerator, headDim);
        ((PromptAttention.Blocks<T>)blocks).Run(Q, K.BaseView.Cast<uint>(), V.BaseView.Cast<uint>(), output, seqQ, nHeads, kvHeads, kvOffset, window, scale);
        PromptBlockCalls++; return true;
    }
}
