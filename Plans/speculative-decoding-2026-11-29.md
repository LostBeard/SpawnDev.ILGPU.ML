# Same-device speculative decoding (GGUF batch decoder)

Asked for SpawnDev.Hive (Seven's plan, "changes asked of your libraries"; my review: do same-device first, cross-device only for slow verifiers).
A small draft model proposes k tokens; the target model checks them all in ONE forward and keeps the longest prefix that matches its own choices,
plus its own next token. Each round costs k cheap draft steps and one target forward over k+1 rows instead of k+1 target steps.

## v1: greedy, exact

Greedy only, so the output is DEFINED: the speculative generation must produce exactly the target's own greedy tokens. The test is bit-exact
token ids against a plain greedy run, which makes every bug visible (no tolerance to hide in).

Round (target T and draft D at the same position p, last emitted token x):
1. D: k greedy steps from x -> d1..dk (D at p + k).
2. T: one forward over [x, d1, ..., dk] at positions p..p+k with logits for ALL k+1 rows; argmax per row on the device -> t0..tk
   (t_i = T's choice after seeing x, d1..d_i).
3. Accept j = the longest prefix with d_{i+1} == t_i for i < j; emit d1..dj, then t_j (T's own token, always correct).
4. Rewind both to p + j + 1 (the cache rows past it hold rejected tokens; attention reads only rows below Position, a later forward overwrites them).
   D has not seen t_j yet; its next round starts from it.

## What the engine needs (GgufBatchDecoder)

- **A verify forward**: k+1 tokens of sequence 0 at Position..Position+k, logits for every row (a prefill computes only the last row's today),
  reduced to an argmax per row on the device (one small readback: k+1 ints, never k+1 x vocab floats).
- **Rewind(position)**: Position back to an earlier row of a single live sequence (the cache is position-addressed; `_cacheIds` bookkeeping updated).
- **Captured decode plans**: a rewind moves the cursor, which a recorded decode step (CUDA graph / WebGPU plan) must follow; check the plans key on
  Position and re-validate after a rewind (the LoRA in-place swap bug class: Training_DecoderLora_SwapInPlace_DecodeMatchesFresh).

## API

`SpeculativeGenerator(GgufBatchDecoder target, GgufBatchDecoder draft, int k)` with `GenerateAsync(promptIds, maxNew, stopIds, ct)`; the two must
share a tokenizer (checked: same vocabulary size and the same token ids for a probe string). Stats: rounds, proposed, accepted (acceptance rate),
plus GenerationStats. Later: `GgufGenerator.CreateAsync(..., draft:)` so the pipeline and SpawnDev.AI get it without new plumbing.

## Tests

1. Exactness: tiny llama as target and as its own draft (acceptance 100%: every round accepts k) and with a DIFFERENT draft (a perturbed copy, low
   acceptance): token ids identical to plain greedy in both, CUDA / OpenCL / WebGPU.
2. Rewind alone: prefill, step 3 tokens, rewind 2, step 2 others: logits equal a fresh run of the same tokens.
3. Speed (benchmark, not a gate): qwen2.5 0.5B draft for qwen2.5 7B target; tokens/s against plain decode, acceptance rate.

## Status (2026-11-29)

v1 DONE: `GgufBatchDecoder.VerifyAsync` + `Rewind`, `SpeculativeGenerator`; tests 1 and 2 green on CUDA / OpenCL / WebGPU (the "different draft" is the same
model plus a random LoRA: its own greedy output differs, 18/128 accepted at k = 7, output still identical). The check has at most MaxBatch rows (k <= 7 at the
default 8). Next: the speed benchmark (test 3), then `GgufGenerator.CreateAsync(..., draft:)`.

## Speed (2026-11-29, RTX 4070 CUDA, qwen3:8b target, qwen3:1.7b draft, 128 tokens): SLOWER than plain, cause found

Plain decode 68-70 tok/s. Speculative k = 2 / 4 / 6: 0.62x / 0.53x / 0.49x, acceptance 67% / 47% / 41%, tokens identical to plain. Split per round:
the draft is cheap (4.5 ms a step), the CHECK is not: 1 / 3 / 5 / 7 rows = 15.1 / 41.9 / 58.8 / 75.3 ms, ~13 ms (a whole decode step) per extra row.
Per-kernel profile, 1 row vs 4: gate-up 5.36 -> 21.79 ms, down 3.73 -> 11.18, qkv 1.67 -> 5.04; attention flat. ForwardRows' word-wise multi-row
kernels are issue-bound (per row they redo the decode and the input loads), so M rows cost ~M x one row.

Tried: the one-row vector kernels with the rows in an inner loop (GemvRowsQ4_KVecImpl, GemvRowsQ6_KVec[Split]Impl; each row bit-identical to the
one-row kernel, Gemv_Q4KVecRows_EachRowEqualsTheOneRowKernel): 4-row check 51.6 -> 44.0 ms, k = 2 0.62x -> 0.77x. Still issue-bound (the old notes
in FusedDequantMatMul measured exactly this: the one-row kernels move more input bytes through L1 than weight bytes). The plain Q6_K rows kernel
(the LM head) is SLOWER than the word-wise one at 4 rows (3.31 -> 3.87 ms).

Bitwise equality with the decode steps is not reachable end to end anyway: the check's attention is the prefill kernel (FlashMma on CUDA), not the
decode split-K one. So the goal is a FAST check at prefill quality (the default prefill GEMM for > 8 rows already rounds weights and activations to f16
on the tensor cores), with the token-equality test kept as the gate.

Break-even arithmetic (k = 2, 2.33 tokens a round measured): a round must cost under 2.33 x 14.7 = 34 ms; 1.5x needs ~23 ms = draft 2 x 4.5 + a
check of ~14 ms, i.e. a 3-row check at about one decode step. Only the tensor cores do that (a row of an m16n8k16 tile is free).

Next: (1) A/B the existing tensor-core GEMM for 2..8 rows (GgufBatchDecoder.RowsGemvMax, env GGUF_ROWS_MAX=1). (2) If it is not near one row, a
small-M tensor-core GEMV: Q4_K nibbles are exact in f16, activations split hi + lo (EnableMmaF16's 22-bit trick), the sub-block scales applied in fp32
after the MMA; it also serves batched decode (Hive: Batch > 1 is the same few-row GEMV). (3) The draft on captured, device-drawn steps.

## v2 (later)

Sampling with the standard rejection rule (accept d with min(1, p_T(d) / p_D(d)), else resample from max(0, p_T - p_D)), which keeps the target's
distribution exactly; needs both models' probabilities for the proposed tokens.
