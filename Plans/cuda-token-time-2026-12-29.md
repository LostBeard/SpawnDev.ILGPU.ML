# Where a token's time goes on CUDA (12-29)

Goal: writing on CUDA at least as fast as llama.cpp and Unsloth on the same card. Starting point: Qwen4 is slower than Unsloth on NV1080 (Plans/qwen4-public-2026-12-23.md), and Gemma 4 E2B's 37 tokens/s on the 4070 look low.

## Measured: Gemma 4 E2B, RTX 4070, `GGUFSPEED ... card`

One token = 930 nodes, 28.7 ms on the card with the markers (26.8 ms a token without). The card is without work for 0.3 ms, so the host is not the limit here.

| Operator | ms | Nodes | us each |
|---|---|---|---|
| MatMul | 15.4 | 277 | 56 |
| FusedAttention | 3.6 | 35 | 101 |
| RoPE | 3.5 | 50 | 69 |
| RMSNormalization | 3.0 | 242 | 12.5 |
| Gelu, Add, Mul, others | 3.1 | 326 | |

## Small launches and RoPE: nothing to repair (measured 12-29 03:16, `GROUPSIZES CUDA` and `GROUPSIZES CUDA own`)

RoPE's 69 us did not come back (11.6 in the next run). By itself a launch takes about 6 us, for 256 to 16,384 values, in groups of 32 to 1,024, with NVIDIA's math library and with ILGPU's own functions; an addition 5.8.
So about 6 us is what any small launch costs on this card, and 930 nodes a token cost at least 5 ms: fewer launches is what helps, not smaller groups.

## Then: the MatMuls

15.4 of 28.7 ms. To compare: bytes of the weights read for a token against the card's 504 GB/s, by type and shape (`parts` lists shapes).

## Measured: models that fit completely, against Unsloth's llama-server (Lore, NV1080 = RTX 2060, 12-29 03:05)

Q4_K_M, 256 tokens read, 64 written, greedy, no drafts, 16-bit K/V store, each from a fresh start, same card.

| Model | Ours, writing | Unsloth, writing | Ours, reading | Unsloth, reading |
|---|---|---|---|---|
| Gemma 4 E4B (Generator) | 25.0 tok/s, 40.0 ms | 68.5, 14.6 ms | 830 | 2,300 |
| Qwen3 4B (BatchDecoder) | 58.5, 17.1 ms | 89.2, 11.2 ms | 1,343 | 2,390 |
| Dory 2.0 4B (Generator) | 22.2, 45.1 ms | cannot load it | 280 | - |

**This is the most important gap: it holds for every model, not for Qwen4 alone.** The card's time with Gemma 4 E4B, 44.6 ms: MatMul 29.2 (344), FusedAttention 8.3 (42 times 199 us), RMSNormalization 3.2, Add and Mul 2.4, RoPE 0.4. Dory 2.0: MatMul 33.8 (779), Add and Mul 6.3, GatedDeltaNet and Relu 4.3, FusedAttention 2.9.

**To measure (Worf asked, 12-29, open row in BrainSpawn's PLANS.md): what the ENGINE costs.** Qwen3 4B runs on both (`engine:` chooses): the same file, card and prompt on the BatchDecoder and on the Generator. It decides whether the Generator gets recorded graphs and fused steps, or the popular kinds move over. BrainSpawn cares most for Qwen4 and
Gemma 4; Gemma 3 and 4, Qwen3.5, Ministral 3, Phi-4-mini, SmolLM3, LFM2, gpt-oss are on the Generator (Worf, from real headers).

**Answer, RTX 4070, 12-29 10:01, Mistral 7B on both engines: 12.7 ms a token (BatchDecoder) and 15.2 (Generator), so 2.5 ms.** Reading 1,815 and 1,625 tokens a second.

**After the Q4_0 kernel the HOST is the limit with Gemma 4 E2B on the 4070** (card marks, 930 nodes, 20.0 ms with the marks, 13.6 without): MatMul 6.9 ms on the card (was 15.5), but in 146 of 277 products the card had already caught up with the host; the same with 172 of 242 RMSNormalizations and most Adds and Muls. The host spends about 19 ms
of such a marked token on launching (MatMul 5.8, RMSNormalization 4.1, Add 2.5, FusedAttention 2.2, Mul 1.8; marks included). So what counts next is FEWER LAUNCHES and a recorded graph for the Generator on CUDA; then FusedAttention (3.65 ms, 35 times 104 us). Gemma 3 4B (72 tokens a second, a file half of Mistral 7B's, which writes 79) has the same look:
to be marked. Raw: _tuvok-handoff/tq3-speed-1229.txt.

## MatMul: what is known

- Gemma 4 E2B on Yoda reads about 1,400 MB of weights a token (from the file's list): 2.8 ms at 504 GB/s. Its MatMuls take 15.4.
- The fast kernels for one row (ForwardRows' vector and shaped kernels) take Q4_K, Q5_K, Q6_K and Q8_0. **Q4_0 has none**, and Yoda's Gemma 4 E2B is a Q4_0 file: it runs on GemvDequantQ4_0Impl. Q4_0 is what Google's own quantization-aware files use, so it matters. Q4_1, Q5_0 and F16 (per_layer_model_proj, 27.5 MB) are not in that list either.
- Lore's files are Q4_K_M and have the fast kernels, and are still far off. Not explained. The next build of `card` lists every product by type, size and kernel.
- The host records nothing on CUDA for the Generator; the BatchDecoder has recorded graphs and fused steps.

## How much of it is the 8-bit rounding of the input (Lore, NV1080, 12-29, `GGUF_INT8_ACT=1`)

llama.cpp rounds each product's input to 8 bits. We compute in fp32; our version of its way is a switch, off by default.

| Writing | fp32 (default) | 8-bit input | Unsloth |
|---|---|---|---|
| Qwen3 4B, BatchDecoder | 17.4 ms | 12.3 | 11.2 |
| Gemma 4 E4B, Generator | 41.1 ms | 35.4 | 14.6 |

- Qwen3: 5.1 of the 6.2 ms are the rounding. Gemma 4: only 5.7 of 26.5, and its MatMuls still take 23 ms with it. So Gemma's gap is the kernels chosen or the Generator.
- Reading a prompt does not change at all: another cause (1.8 to 2.8 times).
- The rounding does not become a default before its effect on real answers is measured (Lore can do it: Qwen3 and Gemma, real questions, against the full-precision model). Quality is not to be traded for speed without TJ.
- To look into: is the fp32 way slower because of its arithmetic or its reads? On this card one could keep the accuracy and still win, for example with a 16-bit input.

### What the rounding does to answers: Qwen3 4B (Lore, 12-29)

Reference: the BF16 model, greedy, 24 real questions (12 prose, 12 code and calculation), 4,721 tokens, each judged at its own place. The Q4_K_M file picks the same token in 91.6 % without the rounding and 91.8 % with it; where the reference
leads by 0.5 or more 94.2 and 94.3 %; no answer has fewer agreements with it. So no loss that this test can show; four bits themselves cost about one token in twelve. Missing: the mean difference and the KL divergence
(`GGUFKVDIST ... stores=act8`, written, not built; it needs no unrounded reference), Gemma 4, Qwen4. Then TJ decides.

## Gemma 4 E2B's products by kernel (RTX 4070, 12-29 03:16; the full list: _tuvok-handoff/card-e2b-1229.txt)

25.9 ms a token on the card. MatMul 15.5 (277), FusedAttention 3.4 (35 times 97 us), RMSNormalization 2.8 (242), Gelu 1.3, Add 1.2, RoPE 0.6, Mul 0.5.

| Product | Kernel | us each | Count | GB/s |
|---|---|---|---|---|
| Q4_0 1536 -> 12288 | GemvDequantQ4_0Impl | 127 | 40 | 83 |
| Q4_0 12288 -> 1536 | same | 150 | 20 | 71 |
| Q4_0 1536 -> 6144 | same | 68 | 30 | 78 |
| Q6_K 1536 -> 262144 | q6k-vec | 719 | 1 | 459 |

All Q4_0 products together 14.6 ms. At the Q6_K kernel's rate they would take about 2.4 and the launches' 6 us each: about 4 ms (calculated). **First step after 5.8.88: a fast one-row kernel for Q4_0** (and Q4_1, Q5_0), then what Lore's list shows for Q4_K on the RTX 2060.

## Gemma 4 E4B's products on NV1080 (Lore, 12-29): where 26 ms too many go

- **84 products with F32 weights take 11.4 ms** (`inp_gate` 2560 -> 256, `proj` 256 -> 2560, 2.6 MB each, 113 to 172 us: 15 to 23 GB/s). At 250 GB/s: 0.9 ms. Cause, from the code: one thread an output, K values one after another.
- **Q4_K 16.5 ms:** 2560 -> 10240 at 137 GB/s, 10240 -> 2560 at 142, the head at 162, small ones at 27 to 106. Q6_K beside it: 264 GB/s with 1.5 times the bytes. Suspicion: Turing converts int to float 16 times a clock and processor where it multiplies
  64 (NVIDIA's CUDA C++ Best Practices Guide, table 5 in 12.1.1; newer cards seem to have 64, the table's columns were not clear in the text read).
- FusedAttention 9.5 ms (42 times 226 us), RMSNormalization 3.6 (302).

**Written in wt-tq, NOT built, NOT measured (12-29):**
1. `DenseRows`: one row times a dense fp32 matrix, the sum shared among up to 32 threads (env GGUF_DENSE_ROWS=0 for the A/B). Expected to save about 10 ms of 41 with E4B.
2. Q4_K's half bytes become floats by an "or" and a subtraction, the same bits (no gain on the RTX 4070 nor the RTX 2060; taken out again).
3. A one-row kernel for Q4_0 (`tools/llm-bench/q4_0_rows_bench.cs`). Expected to save about 10 ms of 26 with E2B on the 4070.
Not by these: the browser. WebGPU runs one row of Q4_0 and of fp32 on the general kernels too; measure there next, it is BrainSpawn's way.

## Qwen4 and Dory 2.0 by product, and the 8-bit input's KL (Lore, NV1080, 12-29 04:05)

- **Qwen4 Q4, 52.4 ms a step with markers:** `ffn_gate_inp_shexp`, 2,048 values -> ONE output, fp32, 40 times 87 us = 3.5 ms: one thread adds them all up. DenseRows has a kernel for few outputs now. Its Q8_0 products are fine (2048 -> 12288 at 247 GB/s), its head too (290).
  It has no Q4_K product outside of the experts. The rest: missing experts 12.1, uploads and the plan 7.4, attention 3.1, the router's read-back 2.6.
- **Dory 2.0 4B:** the large Q4_K products at 119 to 161 GB/s, 19.6 ms a token; 414 small ones 6.6 ms; Q6_K at 247 to 288.
- **The 8-bit input against fp32, 2,873 tokens (`GGUFKVDIST stores=act8`):**

| | Qwen3 4B | Gemma 4 E4B |
|---|---|---|
| KL, mean / largest | 0.00033 / 0.014 | 0.0033 / 0.62 |
| Another token first (with a lead of 0.1 or more) | 0.7 % (4) | 2.1 % (28) |

Gemma reacts about ten times as strongly (its text was foreign, which may be a part). **So no rounding by default for all models; at most model by model, with a measurement against the unrounded model and TJ's word.** Lore tries that for Gemma.

### Gemma 4 E4B against its BF16 model (Lore, 12-29): no loss that this test can show

24 questions, 5,506 tokens, method as for Qwen3: the same likeliest token in 95.0 % without the rounding (5,230) and 94.9 % with it (5,226); where the reference leads by 0.5 or more 98.0 and 97.9 %; prose +3, code -7 tokens. The rounding moves
Gemma's answers more than Qwen3's (KL), but not noticeably away from the unrounded model. Not covered: a loss below about 0.3 points, chats longer than 250 tokens, Qwen4 (no unrounded reference fits). The references are kept on NV1080
(rounding-ref.json, rounding-gemma-ref.json): a repeat takes nine minutes and also checks new kernels.

## Attention (written from the code before it was measured; the measurements are in fast-enough-2026-12-29.md, "Attention: four loads at once")

A step of one token splits the keys into chunks of 64, a group of 64 threads each (FusedAttentionKernel.SplitKeys), so it does not grow serially with the context. 97 us (4070) and 226 us (RTX 2060) a call are unexplained: at 300 keys only five
groups run, and there is a merge launch. Next: FusedAttention_DecodeStep_Benchmark with Gemma's shapes (8 heads of 256 on one K/V head) at 300, 4,096 and 32,768 keys, beside the bytes that have to be read.
