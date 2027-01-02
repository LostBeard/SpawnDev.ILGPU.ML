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
1. `need` = what the K/V store grows by (all rows of this call, and the drafts of a round) + for a prompt its working memory, `promptBytes` of `ExpertStore.WorkBytes` for min(rows, PromptChunk) rows, less what earlier prompts left allocated.
2. `lacking = store.LacksFor(need)`; above 0: `GiveAsync(lacking)`, then `Grow`. It happens before the FIRST part: within a round of parts together (`RunPartsTogetherAsync`) a prompt is in the pool, and GiveAsync throws.
3. Still lacking, because every block keeps one step's experts: the load has promised the asked length, so this may not happen. That is why the load checks the smallest pool against the asked length and refuses there.
4. Back again: a chat that is thrown away (`ResetGGUFDecode`) shrinks the store and `TakeAsync`. NOT after every answer: the next turn needs it again, and every expert that went has to be uploaded.
5. The working memory of a prompt goes back to the pool only when the recorded step stays valid. Today `FreeWorkingMemoryAsync` drops the recorded step (it holds that memory), and recording again costs more than a short answer gains. First
   find out whether a prompt's scratch can be told from the step's own; without that, leave it.
OpenCL and WebGPU: `CanGive` is false, everything stays as it is.

## To measure at the end
Lore's table again (32k, 128k, 256k; short chat, 100k filled, drafts on and off), the pause when a chat grows, and the same on the RTX 4070.
