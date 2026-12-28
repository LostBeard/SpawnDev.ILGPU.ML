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
