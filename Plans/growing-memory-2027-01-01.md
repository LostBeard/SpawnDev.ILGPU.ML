# Memory that grows in place (CUDA), 2027-01-01, Data

For after the joint release. Agreed with Tuvok on 01-01: Data builds the buffer type (ILGPU) and the pool that gives (ExpertStore), Tuvok the K/V side (`GGUFDecodeKVCache`), together with K/V of 8 bits. Replaces the
chunks and the "close and open again" of Tuvok's plan-growing-kv.md on CUDA. OpenCL and WebGPU keep what they have.

## Why
Worf's numbers, Qwen 3.6 35B A3B UD-Q4_K_XL on an RTX 2060 12 GB: 28 to 30 tokens a second with 32,768 tokens of context set, 16 to 17 with 262,144, for the same short chat. The K/V store for 262,144 tokens takes 5.5 GB that the
experts could have. Lore, 12-28, without drafts: 40.3 ms a token at 32k, 44.8 at 128k, 74.5 at 256k.

## Measured (tools/llm-bench/growing_memory_probe.cs, RTX 2060, driver of 12-2026)
- Granularity 2 MB. 64 MB more 0.4 to 1.5 ms, 512 MB 3 to 5; 512 MB away 5 to 7. An ordinary buffer of 512 MB made and disposed of: 16.6.
- Kernels, copies, fills over the border of two pieces: right. Growing and shrinking beside a kernel on the beginning: right. A recorded graph stays valid.
- As fast: Q8_0 2048 -> 12288 121.5 us ordinary, 121.6 mapped.
- A full card: 300 MB more than there is are given without an error, as with ordinary buffers; then error 2, and it comes from cuMemSetAccess, not from cuMemCreate. So what is kept free (`ExpertStore.Spare`) stays necessary.
- A kernel one element behind the end: illegal address, and every later call on the accelerator fails. Growing comes BEFORE the launch, also for prompts in parts and for drafts.

## Parts
1. ILGPU 5.4.105 / forks 2.4.60, branch data/growing-memory (worktree ilgpu-grow): `CudaGrowingBuffer1D<T>`, `MemoryBuffer.HeldBytes`. Tests `GrowingBuffer_*`.
2. ML, branch data/giving-pool: `ExpertSlotPolicy.Resize`, `ExpertStore.ResizeAsync` in place. Tests `ExpertSlotPolicy_Resize_*`, `ExpertStore_AnotherSizeBetweenSteps_*`. A vision tower that comes later gets its room this way, too.
3. K/V store (Tuvok): `MaxSeqLen` splits into what was asked for (RoPE, lengths) and what is mapped. Before every run: `Grow` to cursor + tokens + drafts, in steps of some thousand tokens; when memory lacks, the pool gives (a new call
   of ExpertStore that takes bytes, between two tokens), then again.
4. `ExpertStore.ReserveBytes` counts the K/V of the first step only, not of the asked length. The floor stays: at the asked length the pool must still hold one step's experts, or the load fails as today.
5. A prompt's working memory (about 530 MB for 1,024 tokens of Qwen 4) goes the same way: lent for a long prompt, taken back for writing. Estimated from uploads, not measured: 5 % for code, 2 % for text.

## The session's side (read, not written yet)
CORRECTED 01-02: not one place, because a recorded step never comes through `RunDecodeStepAsync`, and a launch behind the mapped end breaks the accelerator. `InferenceSession.RoomForAsync(int end)` asks the pool and grows the store;
it is called where the cursor can pass the mapped end:
- `RunDecodeStepAsync`, before it cuts a prompt into parts, for all its rows; `RunCheckStepAsync`, for its rows. For a token that fits it is a comparison of two numbers.
- `CudaDecodeCapture.CaptureAsync`, before it records, for all the keys the recording is made for (`_keys`: twice the cursor, at least FirstKeys). A replay never goes behind `_keys` (`Fits`, `LaunchAsync` throws), so replays need no check.
- Drafts of an assistant read the trunk's store and have its room. The MTP block has a store of its own (`MtpBlock.Kv`, one layer): it grows with the trunk's, in the same call.
Whoever shrinks the store forgets the recordings first (`ForgetRecordedRounds`, and the recorded step of GgufGenerator): theirs reach behind the new end.
- `GgufGenerator.LoadPrefixAsync` writes saved rows without a step: it asks for them before the first. The MTP block writes its rows before the trunk does: a round asks for both.

WRITTEN 01-02 (Data), with placeholders in `GGUFDecodeKVCache` (`CanGrow` false, so nothing changes until Tuvok's store is in):
1. The load. `GgufGenerator` says that its store grows (`GGUFModel.StoreGrows`); whoever makes a whole store of their own gets the room for it, as before. `OpenFor` checks the longest chat against the smallest pool, as today, and then gives the pool
   the memory of all rows behind the first 4,096 (`ExpertStore.FirstTokens`), those of the MTP block too.
2. Lending (`LendAsync`, `ReturnAsync`): the pool gives exactly what the store takes, so both together stay what they were behind the load. No question to the driver about free memory (it moves by hundreds of MB by itself), and a prompt's working
   memory needs no account of its own: the load has left it free.
3. A step grows by multiples of 4,096 tokens; a recording by what it serves, at most 8,192 tokens ahead.
4. Back again: when a context begins at 0 that is at least 16,384 tokens shorter than the room there is. Recordings that reach behind the new end do not fit any more (`Fits`) and are made again.
5. A vision tower that came later may have taken the room of a very long chat: then the chat is refused at that length with an error that says so, and goes on at its length.
6. Whether drafts pay (`PoolWithDrafts`) is asked for the first 4,096 rows when the store grows. In a long chat with few experts left the rounds have to pause by themselves: to be seen in Lore's table, with drafts on and off.
OPEN: the working memory of a prompt (part 5 above).
OpenCL and WebGPU: `CanGive` is false, everything stays as it is.

## To measure at the end
Lore's table again (32k, 128k, 256k; short chat, 100k filled, drafts on and off), the pause when a chat grows, and the same on the RTX 4070.

## Measured 01-02 (Qwen4-35B-A3B UD-Q4_K_XL, RTX 2060 12 GB, a short chat, one run each; `GGUFCONTEXT ... short`)
Tokens a second, text / code. Before = f1a3bdff (the store is whole), after = 50c8c6ee (it grows). Pool in MB, experts uploaded for text / code.

| Context, drafts | Before | pool | uploaded | After | pool | uploaded |
|---|---|---|---|---|---|---|
| 32,768 on | 30.8 / 28.7 | 6,041 | 8,380 / 20,209 | 30.9 / 30.0 | 6,661 | 7,020 / 17,979 |
| 32,768 off | 32.1 / 26.1 | 6,309 | 6,360 / 17,696 | 32.4 / 27.1 | 6,867 | 5,211 / 15,749 |
| 131,072 on | 26.6 / 22.9 | 3,810 | 16,520 / 30,805 | 30.7 / 29.7 | 6,540 | 7,295 / 18,381 |
| 131,072 off | 29.2 / 21.6 | 4,267 | 11,926 / 27,510 | 32.6 / 26.6 | 6,747 | 5,454 / 16,160 |
| 262,144 on | 19.9 / 14.8 (left out at the load) | 1,547 | 37,247 / 52,701 | 30.8 / 29.4 | 6,380 | 7,639 / 18,946 |
| 262,144 off | 20.1 / 14.9 | 1,547 | 37,247 / 52,701 | 32.1 / 26.3 | 6,588 | 5,780 / 16,671 |

The same answers as with a whole store, in one chat from 300 to 41,300 tokens, saved, read back and continued (`GGUFGROWS`): least free memory 525 MB (whole: 513), 6 changes of the pool, none unasked.

## Part 5, looked at again (01-02, Data)
A prompt's working memory is worth more than the 2 to 5 % above, in the other direction: LENT for a long prompt, it lets a part have 4,096 tokens instead of 1,024. Lore measured +12 to +20 % for reading that way (12-29, RTX 2060, Q2 and Q4),
and it was left because the pool could not lend for as long as a prompt lasts. Now it can. We read 32,600 tokens at about 545 a second (`GGUFGROWS`, Q4); Unsloth 719 to 933 for shorter texts (12-29).

1. First measure what the switches give today: `GGUF_MOE_PROMPT_PART` x `GGUF_MOE_PARTS_TOGETHER` = 1024 x 4 (as it is), 2048 x 2, 4096 x 1, 4096 x 2, with a growing store (`F:/_data_vision/q4/parts.sh` on Yoda). The pool is smaller for the whole chat then, so only the reading counts.
2. If it pays: before a prompt with more than 4,096 unread tokens the pool gives what the larger part needs beyond 1,024 rows (`GiveAsync`), the prompt runs, the session's free working buffers go back to the driver (`BufferPool.ReleaseFreeBuffers`) and the pool takes
   the memory again (`TakeAsync`). Cancelled or failed prompts do the same.
3. Then the original part 5: while writing, the pool also has the memory of 1,024 rows; a short message needs that of its own rows only.

Also seen: with drafts a long text is read 8 % slower (253 against 233 s for 100,349 tokens), because the draft block reads along and brings experts of its own.

**Measured (01-02, RTX 2060, Qwen4 Q4, PC otherwise idle, `GGUFGROWS`), 32,637 unread tokens of a text of 41,000:**

| Parts | Without drafts | With drafts |
|---|---|---|
| 1,024 x 4 together | 56.0 / 56.1 s | 60.8 s |
| 2,048, lent | 57.1 s | |
| 4,096, lent | 51.6 s | |
| 8,192, lent | 49.7 s | **52.6 s** |

The answers of all seven chats are those of small parts with 4,096 and 8,192; with 2,048 three of them round differently. Right after a loan writing is slower until the experts are back (with drafts 32.0 against 27.4 ms over the first 64 tokens: 0.3 s).
**On by default from 8,192 unread tokens** (`GGUF_MOE_LONG_PART`, 0 = off). Shorter prompts gain nothing (4,141 tokens in parts of 4,096: 6.65 against 6.88 s).

The place kept before the end of a long text (d012353b) cost a pass of its own: 6.5 against 5.7 s for 3,561 tokens, 6.9 against 6.6 s for 4,141. Since "Places of a prompt are kept without a pass of their own" the piece behind it passes the blocks with the others.
**Measured (01-02, RTX 2060 alone, `GGUFGROWS`, parts of 8,192 lent, two runs each in turns), s to the first word, before -> now:** 4,060 tokens (3,561 unread) 6.45 -> 5.95; 8,300 (4,141 unread) 6.87 -> 6.94; 41,000 (32,637 unread) 49.8 -> 48.8, with drafts
52.6 -> 51.6 (now one run). Short chats and the time a token the same. The same answers in all runs. So 669 tokens a second are read of a long text. How far a cut moves the scores: `GGUFCUTS`; the same cut twice gives the same bits, any other cut moves them by up to 1.2 (KL up to 1E-4), the long-used part sizes as much as the kept place.

## Where the reading of a long text goes now (01-02, RTX 2060, Qwen4 Q4)
`GGUFFORCED ... profile [moe] prefill text=video.md:8192 chunk=8192 cache=4400`: one part of 8,192 tokens in 10.4 s (787 tokens a second). The card computes all the time; 18 GB of experts come meanwhile and cost next to nothing.

| | ms |
|---|---|
| Experts | 3,840 |
| FusedAttention, 10 blocks | 2,235 |
| MatMul, 375 | 1,750 |
| GatedDeltaNet, 30 | 749 |
| HC*, 326 | 541 |
| The card waits for the router's result | 500 |
| BlockSelect 149, PLEEmbed 129, GatedMatMul 101, Split 92 | 471 |

**Idea, proposed to Tuvok:** the sparse attention still runs one query head at a time on the register kernel (223 ms a block). Eight heads of a token share keys, values and the list: as the rows of one product on the tensor cores each key is read once for all eight,
at least 100 ms of memory traffic (calculated). At most about 1 s of the 10.4.
