# Chat models on the processor (Velocity): the plan

TJ approved it on 12-27. Occasion: pull request 6 by Joshua and Kira (0.1 to 17 tokens a second with AVX2 code inside ML). The speed shall come from Velocity, so that every kernel gets it.

## Who does what

- **ILGPU (Data):** 1. launches that wake only the workers they need; 2. loads that the compiler knows to be contiguous or equal in all lanes; 3. `IntrinsicMath.Dot4I8Packed` as AVX2.
- **ML (Tuvok):** a matrix kernel without barriers, chosen by backend; the profile before and after.
- **Yardstick:** the matrix kernel of pull request 6 and ours, same matrix, same machine. If Velocity stays well behind, theirs goes into ML behind a switch, with credit.

## Why the kernels of today are slow there

`GemvQ8_0VecImpl` and its sisters give one row to 32 lanes and add the lanes up with six group barriers. On Velocity a warp is 8 lanes and the warps of a group are threads: a barrier costs 0.7 us with up to 12 warps on 12
processors and 15 to 60 us with 16 to 64. A lane also loads words that are not beside its neighbours'.

## Baseline (Joshua and Kira, 12-27, pull request 6, comment 8126652227)

Gemma 4 E2B QAT Q4_0, two Xeons with 56 logical processors, a decode step, `GraphExecutor.OpProfile`; the original kernels are their branch with every host path off.

| | original Velocity kernels | their branch |
|---|---|---|
| a step | 6,544 ms | 94 ms (its GPU was training a model meanwhile; 17 to 18 tokens a second otherwise) |
| MatMul, 277 nodes | 6,526 ms, 23.6 ms each | 47 ms, 0.17 ms each |
| FusedAttention, 35 nodes | 44 ms | 11 ms |
| the rest of 1,032 nodes | about 60 ms | about 36 ms |

Operations under 1% are within the noise of the original column (its parts add up to more than the step). They have no count of launches.

What follows: the matrix kernel comes first, nothing else matters before it. After it the launches do: about 1,000 nodes at their 60 to 300 us each are as much as their whole step. Their file is Q4_0, so Q4_0 comes right after
Q8_0, before Q4_K. Barriers must cost more on their 56 processors than on Yoda's 12, so our own baseline is needed too.

## The kernel

Eight rows interleaved word by word; lane i & 7 has row i. Then a warp's load of weights is one 256-bit load, the input is the same in all lanes, nothing is added up between lanes, and no barrier is needed.
Four sums a lane (one a byte of the word), so that the additions do not wait for each other. Inputs stay fp32: no loss against today's kernel. Pull request 6 and llama.cpp round them to int8.

Open: whether fp32 inputs are fast enough. By instruction counts the arithmetic for Q8_0 should be above what the memory delivers, so int8 would gain nothing there; for Q4_K it is closer. That is a calculation, not a measurement.

## First measurement (12-27, Yoda, 12 logical processors)

`DemoConsole VELGEMV [outputs] [inputs] [runs]`: one row times a matrix of 16384 x 4096, median of 15, ms.

| | today's kernel | a lane a row, no barrier | its layout by hand (AVX2) |
|---|---|---|---|
| Q8_0 | 86.7 | 36.2 | 2.14 (33 GB/s) |
| Q4_0 | 284.8 | 29.5 | 1.79 (21 GB/s) |

All are within 4E-7 of the largest output of sums in double precision. A launch of 8 outputs costs 1.3 to 4.2 us here, so the launches are no matter on this machine; on 56 processors they may be.

- The kernel gains 2.4 times (Q8_0) and 9.6 times (Q4_0). The other 17 times are in the generated code: Data's part, with this kernel as the test case.
- By hand, fp32 inputs give 33 and 21 GB/s of weights; what the memory itself can deliver was not measured. Whether int8 inputs would gain anything for Q4_0 is open.

## Decide after that

- Where the interleaved weights live. In place of the file's layout they cost no memory (Q8_0: the same bytes with fp16 scales), but everything that reads the matrix must know; beside it they double the weights in memory.
- The other operations of a decode step, by the profile per operation.

## State

12-27: kernel and measurement done. The kernel is a prototype in DemoConsole, ML does not use it yet: that needs the store of interleaved weights. Data looks at the code Velocity generates for it.

## Where the interleaved weights live (12-27, designed, not built)

**In the buffer they are in now, in place.** Eight rows' blocks take the same bytes in either order, so there is no second copy and no more memory:

| type | eight blocks | interleaved |
|---|---|---|
| Q8_0 | 8 x 34 = 272 bytes | 8 scales (fp16, 16 bytes), then 8 x 32 bytes: 4 of a row, 4 of the next, ... |
| Q4_0 | 8 x 18 = 144 bytes | 8 scales (16 bytes), then 8 x 16 bytes the same way |
| Q4_K | 8 x 144 = 1,152 bytes | open: scales and minimums of 6 bits, to be looked at when the first two run |

- A group is 272 or 144 bytes, both whole words, so the kernel reads words and never crosses one. The bench has its scales in fp32 in a buffer of their own: with fp16 a group reads four words of scales a block and widens
  them. To be measured, it is one more step a block (of 8 or 32 quads).
- Which tensors: those that nothing but a MatMul reads as its weight. A tied embedding table (Gather), experts, tensors of a training run and everything handed out as raw bytes stay as they are. The loader has the graph and can
  tell. The registry keeps the names, and `FusedMatMul` asks it; a reader that does not know the layout must fail and not compute with it.
- Rows behind the last whole group (N % 8) stay as they are, behind the groups, and run on the kernel of today.
- When: right after a tensor is uploaded, by a kernel into a scratch of one part and back, on Velocity only at first (the CPU backend is for debugging). It costs one pass over the file's bytes.
- Prompts: once a tensor is interleaved, M > 1 needs this layout too. The same kernel with a loop over the rows of x inside a group reads the weights once for several rows. Today's kernels for M > 1 cannot be used on it, so both
  come together.
- Order: (1) the bench reads fp16 scales from the same buffer, (2) after Data's changes to Velocity's code (locals over 512, shifts lane by lane: ILGPU 5.4.101) measure again, (3) build it for Q8_0 and Q4_0, (4) Gemma 4 E2B Q4_0
  against PR 6 on Yoda, (5) Q4_K.

### With ILGPU 5.4.101-local.1 (12-27, measured by Data on Yoda, median of 15, ms)

| | today's kernel | a lane a row | by hand (AVX2) |
|---|---|---|---|
| Q8_0 | 85 -> 59 | 36 -> 4.6 | 2.0 |
| Q4_0 | 260 -> 140 | 30 -> 4.4 | 1.7 |

.NET's JIT stops inlining in a method of more than 512 locals, so most operations of a kernel were calls. The new layout is 13 and 32 times as fast as the kernel of today, and 2.3 and 2.6 times slower than by hand.

### Pairs of blocks (a correction of the table above)

Eight fp16 scales are four words, but a warp of eight lanes loads eight. So the unit is TWO blocks of eight rows: 8 words of scales (a row's word: low half = first block, high half = second), then the words of the first block and
those of the second. Q8_0: 544 bytes, Q4_0: 288, as in the file. It needs an even number of blocks (inputs in 64s); other matrices keep the kernel of today. In VELGEMV as "in the file's own bytes": 4.76 ms (Q8_0) and 4.84 ms (Q4_0) with ILGPU 5.4.101-local.1, against 4.64 and 4.51 with fp32 scales in a buffer of their own, so the fp16 scales cost next to nothing and nothing speaks against it.

With values equal in all lanes computed once (the final 5.4.101, if its gate is green; Data, six runs each, median ms): in the file's own bytes Q8_0 4.88 -> 2.67, Q4_0 4.75 -> 2.33; by hand 1.98 and 1.71. Today's kernels with
barriers became about 7% slower by it (56 -> 62, 138 -> 146), within their scatter; Data looks at that after 5.4.101.

### How the readers know (12-27, from the code)

By the TYPE: a matrix in the new order gets a weight type of its own in `OperatorRegistry.QuantizedWeightTypes` (internal values, "Q8_0 in eights" and "Q4_0 in eights"), not a list of names beside it. Every reader already takes the
type from there, and one that does not know it must throw. Readers of `ctx.QuantizedWeights`: MatMul (StructuredOperators.cs:69) and FusedLinear (FusedOperators.cs:123), which both only call `FusedDequant.Forward(..., type)`: the new
kernels go in there and the operators stay as they are. HeadLinear (:35), MoE (:343, :562, :689), the table for Gather (StructuredOperators.cs:971) and training (TrainingOperators.cs:48, :194, :241) do not learn it: the loader leaves a
matrix as it is when any node but a MatMul or FusedLinear reads its name, or when the same bytes are uploaded under a second name (`uploadedQuant`, a tied table). To check: that each of those readers throws for an unknown type, and that
nothing computes sizes from the type without a case for the new ones. Two places load: InferenceSession.cs:2528 and :2861 (stream).

## 2026-12-28: whole models (Yoda, Vector256, ILGPU 5.4.101, Qwen2.5 0.5B, 128 tokens read, 24 written; GGUFSPEED in the DemoConsole)

| | reads, tokens/s | writes, tokens/s |
|---|---|---|
| Q8_0, the file's layout | 1.2 | 1.0 |
| Q8_0, rows of eight, the word table left out | 30 | 2.7 |
| + the word table that is the output matrix too | 32 | 16 |
| + a group for eight outputs, input row from the group's number (Data) | 46 | 21 |
| + four input rows at once | 94 | 23 |
| Q4_K_M (this file: mostly Q5_0, ffn_down Q6_K, table Q8_0), the file's layout, 64 and 12 tokens | 1.2 | 0.54 |
| Q4_K_M, rows of eight | 94 | 22 |

Q5_0, Q4_K, Q5_K and Q6_K have the layout now (InterleavedRows.KTypes.cs). The first twelve words of the Q4_K_M model are the same as in the file's layout and on CUDA. No speed of a Q4_K or Q5_K model yet: 896 inputs are not a multiple of 256.
Later the same day: a kernel of its own for the attention (FusedAttentionKernel.Processor.cs: eight queries of one head a group, eight keys a step; 450 -> 53 ms for a prompt of 128, 15 -> 8.6 ms for a token) and F16 / BF16 matrices in rows of eight.

| model, 128 tokens read | reads, tokens/s | writes, tokens/s |
|---|---|---|
| Qwen2.5 0.5B Q8_0 | 116 | 26 |
| Gemma 3 270M (before F16 and heads of 512) | 369 | 33 |
| SmolLM2 360M F16 | 8.2 -> 92 | 3.3 -> 20 |
| Gemma 4 E2B Q4_0 (rows of eight for Q4_0 and Q6_K; before F16 and heads of 512 -> after) | 20.6 -> 24.9 (rounds of 24.9, 30.0 and 14.2) | 5.7 -> 7.3 |
| Dory 2.0 4B Q4_K_M, 64 tokens read, with its loops | 3.8 | 1.6 (few tokens) |

A token of Gemma 4 E2B with a wait after every node: 127 ms, matrices 90, attention 28. The first words are the same before and after each step where both were run (Qwen Q8_0, Qwen Q4_K_M, SmolLM2, E2B).
Open: a single query uses one lane of eight in the attention (Warp.ShuffleXor in one instruction comes with Data's next ILGPU). Dory's GatedDeltaNet takes 44% of its prompt.

Also open for 5.8.88, from Lore (12-28): Mono's AOT compiler seems to compile FusedAttentionKernel.ForwardScored<T, TKeys> once more with T = object and leaves an entry for Action<..., ArrayView1D<object>, ...> that cannot be loaded; a page that never calls it can stop
with "Assertion at loader.c:1826" when another lookup lands on that entry. Read from a crashed page's memory; that it comes from this method is Lore's conclusion. Idea: LoadBoxedLaunchAutoGroupedKernel + LaunchBoxed in generic methods, so that no Action type holds T.

## 12-28, 09:30: large kernels lose inlining, and what ILGPU 5.4.102-local.2 brings

Measured on Yoda, prompt of 128 tokens (Dory 64), tokens a second read / written:

| | 5.4.101 | 5.4.102-local.2 |
|---|---|---|
| Qwen2.5 0.5B Q8_0 (3 turns) | 141.6 / 28.6 | 232.3 / 30.4 |
| Gemma 4 E2B Q4_0 (2 turns) | 29 / 7.6 | 46 / 10.3 |
| Dory 4B Q4_K_M, old scan (1 turn) | 4.0 / 2.0 | 5.4 / 2.4 |
| Dory 4B Q4_K_M, new scan (1 turn) | 6.3 / 2.8 | not measured |

- **A kernel must stay small.** The first Gated DeltaNet kernel (10,359 bytes of IL) was optimised, but from a third of its code on every Vector256.Add was a call: no faster than the general one. Split by way of fading, unrolled 2 instead of 4: 98.6 -> 7.2 ms. Check a new kernel with `DOTNET_JitStdOutFile=<file> DOTNET_JitDisasm=*Launcher*` and look for calls of Vector256.Add, OrU32, Select32.
- **To check next:** the row kernels of the K types (four input rows at once) may have the same fault: Dory's MatMul does about 20 billion products a second, Qwen's Q8_0 about 70.
- llama.cpp (CPU only, 8 threads, same PC, 12-23) on the E2B file: reads 118 to 151, writes 17 to 19.

## 12-28, 10:05: ILGPU 5.4.102-local.3, pull request 6 and llama.cpp on the same PC

Gemma 4 E2B Q4_0, prompt of 128, 24 written, tokens a second, medians of 3 turns by turns (Ryzen 5 7500F):

| | reads | writes |
|---|---|---|
| ours, ILGPU local.3 | 55.6 | 13.9 |
| ours, local.3, `AdaptiveHostLaunches = false` (2 turns, 5 rounds) | 83.0 and 86.5 | 14.6 and 14.9 |
| pull request 6 (4be8c234, its own ILGPU 5.4.99, 6 workers) | 75.6 | 18.1 |
| llama.cpp (Ollama's llama-server), 6 threads | 188.2 | 21.2 |
| llama.cpp, 8 threads | 214.6 | 20.8 |

local.2 -> local.3 (3 turns): Qwen 0.5B Q8_0 224.5 -> 356.1 / 29.2 -> 33.5, Q4_K_M 232.4 -> 344.2 / 32.8 -> 44.1, E2B 48.0 -> 72.0 / 10.2 -> 13.6, Dory 4B 9.5 -> 12.4 / 3.35 -> 4.02.

- **The slow rounds are Velocity's trials on the host** (`VelocityKernel.ChooseWidePath`): launches 2, 4, 6, 8 of every kernel and three after each 1,024 run as plain .NET code, 40 to 100 times slower for the matrix kernels. First prompt E2B 25 -> 63, Qwen 48 -> 174 without them. Asked Data for the mirrored early decision in ILGPU. `GGUFSPEED ... trials=0` switches them off.
- A kernel loses its inlining at about 921 locals (.NET's limit, found by Data: "too many locals"), not by its IL size.
- PR 6's checkout with GGUFSPEED: F:/_tuvok_pr6 (a git worktree: `git worktree remove` when done). Script: scratchpad three.py.
- Next for writing: see 10:20.

## 12-28, 10:20: what limits writing and reading on Yoda

- **Writing is limited by memory.** Yoda has ONE memory stick (DDR5-5200, 16 GB): 34 GB/s with 1 thread as with 12 (scratchpad memspeed.cs). A token of E2B reads 1,406 MB of matrices = 41 ms at least; ours take about 48. A faster one-row kernel gains nothing here.
- **The rest of a token is small launches:** 13 to 16 us more after a pause of 50 us (`VELLAUNCH`), because the workers sleep. Data has the numbers and three ideas.
- **Reading is limited by computing.** 64-bit positions and the weight as first factor: main loop of Q4_0 with four rows 179 -> 122 instructions, reads +9 to +16% on four models (E2B 84 -> 93, Dory 17.9 -> 20.0, Qwen Q8_0 391 -> 454, Q4_K_M 356 -> 387), same tokens. About 20 copies of registers are left in that loop.
- The order of the work (a group of outputs with all input rows) brought no speed here, only less traffic to memory.

## 12-28, 10:35: a kernel for one query

`OneQueryImpl` (`FusedAttentionKernel.Processor.cs`): the lanes share the width, the sums of eight keys are brought together with `Warp.ShuffleXor`. Needs ILGPU 5.4.102 to be fast (shuffles). `VELATT 14 64`, us, before -> after: 128 keys fp32 50 -> 15, bf16 60 -> 19; 1,024 keys 304 -> 94, 340 -> 118.
Writing, 2 turns, trials off: E2B with 128 tokens of context 14.6 -> 15.9 tokens a second, Qwen2.5 0.5B Q8_0 with 1,024 tokens 23.8 -> 34.2, Dory no change. Same tokens.
GGUFSPEED's "writes" is wrong when an answer ends after a few tokens (E2B at 1,024): the first step after a prompt costs once about 90 ms more. A token of E2B takes 68 ms there (`parts`), as with a short context.

**Correction (Data, 12-28 10:40):** the slow Gated DeltaNet kernel was slow because Velocity runs through every block, also one no lane has come to: the exp and log of the other way to fade were computed for every key. The lost inlining was real but small. Data's fix (branch data/velocity-inline-budget): such a block is jumped over, and exp, log, sin, cos, tanh and pow for whole vectors. Then: the host trials, waking the workers, 32-bit positions.
ML 5.8.88-local.0 (e44e3454, ILGPU 5.4.102-local.3) is in the local feed since 10:40; Lore tests AOT, Data the resting penalties.

## 12-28, 12:45: ILGPU 5.4.102-local.4 (not taken: other bits in every run)

local.3 -> local.4, by turns, trials on (as an app has them), tokens a second. First prompt: E2B 30.6 -> 64.8, Qwen2.5 0.5B Q8_0 50.2 -> 165.2, Dory 4B 6.8 -> 17.5. Later prompts: 71.5 -> 98.4, 407 -> 432, 16.1 -> 20.2. Writing: 15.5 -> 16.5, 38.2 -> 42.0, 4.20 -> 4.68. Same tokens.
A small launch after a pause of 50 us: 18 to 23 -> 2 us. Attention 128 x 128: 342 -> 196 us. General Gated DeltaNet scan: 110 -> 36 ms.
**Fault:** a trial computes its slice with MathF.Exp, the rest with the new vector exp: two identical runs of LFM2 differ (`Lfm2Decode*_TwoIdenticalRuns_AreReproducible`, 4 of 4; trials off: they pass). Data fixes it: kernels with these functions never on the host.
A failed test runs twice (RetryCount): its time says nothing about speed.

## 12-28, 13:45: ILGPU 5.4.102-local.5 (taken; the fault of local.4 is gone)

LFM2's two tests of identical runs: 5 of 5 each, trials on. 145 kernel tests on Velocity: 130 passed, 15 for other backends. Kernels with float Exp, Exp2, Log, Log2, Log10, Sin, Cos, Tanh or Pow never run on the host.
Kernels, local.3 -> local.5 (same ML code, by turns): attention 128 x 128 341 -> 197 us; one query on 1,024 keys 94 -> 66 us (fp32), 120 -> 94 (BF16); general Gated DeltaNet scan 110 -> 33 ms, the processor's 4.0 -> 2.9.
Small launches with Exp (VELLAUNCH exp), 1 to 64 threads: 0.5 to 1.9 -> 0.6 to 0.9 us close together; after a pause of 400 us 0.5 to 1.9 -> 6 to 11 us (the workers wake up).
Models, local.3 -> local.5, trials on, tokens a second (first prompt; later prompts; writing), same tokens: E2B 31.0 -> 65.7; 72.3 -> 100.8; 15.5 -> 17.4. Qwen2.5 0.5B Q8_0 57.1 -> 170.9; 421 -> 464; 38.9 -> 44.3. Q4_K_M 23.7 -> 96.7; 378 -> 409; 48.1 -> 53.2. Dory 4B 6.9 -> 18.0; 15.6 -> 20.9; 4.24 -> 4.71.
Trials off: E2B 65.7 -> 72.1; 93.2 -> 100.3; 15.5 -> 16.8. Q8_0 193 -> 192; 455 -> 464; 41.2 -> 43.5. Q4_K_M 164 -> 167; 412 -> 415; 51.4 -> 55.5. Dory 18.3 -> 19.0; 19.9 -> 20.8; 4.41 -> 4.64.

Seen on the way: `ModelNeeds.ExpertBytes` counts experts in fp32 / 16-bit float too, but only quantized ones can go into the pool: a mixture of experts in BF16 is said to run in part (`CanRunInPart`) and does not. To do.

## 12-28, 16:00: ILGPU 5.4.102-local.6 (taken)

145 kernel tests on Velocity: 130 passed, 15 for other backends; LFM2's two tests three times each. local.5 -> local.6, same ML code (builds fix, l6), by turns:
Launches after a pause of 400 us: 1 to 256 threads 6 to 11 -> 0.2 to 0.8 us, 6,144 threads 15 -> 3.4. A launch of 1,048,576 threads 76 -> 38 us. Slower: 1,536 threads with Exp and Tanh, close together, 4.0 -> 6.5 us.
Attention 128 x 128 199 -> 176 us; one query on 1,024 keys the same (65 -> 69, 94 -> 95; "own" bf16 247 -> 266). General attention 128 x 128 8.3 -> 3.5 ms; general Gated DeltaNet scan 32 -> 15 ms; convolution 1.0 -> 0.6.
Models, trials on, tokens a second (first prompt; later prompts; writing): E2B 66.1 -> 69.0; 99.0 -> 101.6; 17.2 -> 17.6. Qwen Q8_0 172.9 -> 188.4; 464.9 -> 465.1; 43.5 -> 44.7. Q4_K_M 102.9 -> 134.6; 423 -> 410; 54.7 -> 52.9. Dory 17.5 -> 18.1; 20.8 -> 21.2; 4.67 -> 4.89.
Trials off: E2B 71.5 -> 73.5; 101.8 -> 100.3; 17.6 -> 17.8. Q8_0 202.6 -> 198.5; 487 -> 484; 44.1 -> 45.8. Q4_K_M 165.8 -> 167.5; 411 -> 419; 53.4 -> 56.8. Dory 18.8 -> 19.5; 20.6 -> 21.4; 4.73 -> 4.64. Same tokens in all.

## 12-28, 16:45: ILGPU 5.4.102-local.7 (taken)

145 kernel tests on Velocity: 130 passed, 15 for other backends; LFM2's two tests three times each. local.6 -> local.7 by turns (builds l6, l7; l7 also has ModelNeeds' change, which no measured path uses). Same tokens in all models.
Models: no difference outside the scatter of two turns (0.96 to 1.04), trials on and off. Q4_K_M, first prompt, trials on 129 -> 125.
Launches: 1,536 threads with Exp and Tanh, close together: 6.4 us before, after it 3.9 in one start of the program and 6.4 in the other two. The same size of the simple kernel 2.5 -> 3.7 us in all three. 72 threads of the simple kernel 2.2 -> 1.6. 1,048,576 threads 37.8 -> 41.3 in two of three starts.
General attention BF16, one query on 1,024 keys 2.13 -> 2.32 ms (all three); our own kernels the same.
