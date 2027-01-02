# TurboQuant for the chat models' K/V store (after 5.8.88)

TJ, 12-28: "I think we are ready for it. [...] We just have to make sure the performance and quality are both kept high." Asked again through Worf for BrainSpawn. A choice, never the default.
State: a design from reading the code. Nothing here is built or measured, except where it says so.

## What is there

- `TurboQuantKernels` (March): norm, sign flip, FWHT, 8 or 16 Lloyd-Max centroids, packing, and two attention kernels that read packed keys and values. `QuantizedKVCache` around them, for ONNX decoders with 2,048 tokens at most. No pipeline reads it (off by default from 5.8.88).
- The chat models use `GGUFDecodeKVCache` (F16, BF16, F32), rows [token, head, dim], and `FusedAttentionKernel`, whose fast kernel (`SplitKeysBody`) reads words of four 16-bit values through a type parameter (`TWord.First / Second`).
- March's attention kernels compute one output element a thread and read every key again for each: too slow for a chat.

## What it could give (calculated)

Qwen4-35B-A3B, 262,144 tokens, with drafts: 5,632 MB at 16 bits, 2,816 at 8, 1,408 at 4, plus a norm a head and token (4 bytes a key or value row of 256: 44 MB). The experts get the difference. Lore's row at 262,144 tokens: 68 MB of pool, 98 to 113 ms a token; at 32,768: 5,501 MB, 42 ms.

## The design

1. **Rotate each head by itself.** The rotation (sign flip and FWHT) keeps products: q . k = Hq . Hk. So the query is rotated once, scores are taken from the packed keys as they are, the values are summed in the rotated space, and the sum is rotated back once for each output row. No old token is ever unpacked into a buffer. (`QuantizedKVCache` rotates all heads together: that must not be kept.)
2. **FWHT needs a power of two.** Head sizes of 64, 128, 256 are; 80 and 96 are not: the rotation then goes over blocks (80 = 64 + 16), each with its own norm. Which of our models have such heads: list them first.
3. **Attention:** a `TWord` that gives 16 values from one word of 64 bits, with the codebook as constants in the kernel (a table of 8, the sign from the top bit), and the row's norm as a factor on the score and on the weight. One more binding for the norms: count them on WebGPU (8 at most).
4. **Writing:** a decode step packs one row a layer. A row must fill whole words: 16 values of 4 bits = one word, so every head size of 16 and more does.
5. **The newest tokens at 16 bits (to be measured, not decided):** the last few hundred tokens stay exact, older ones are packed in blocks. Costs a second read path in the kernel.
6. **What else touches the store:** saved prefixes (`IPrefixRows`: a new value type), recorded steps on WebGPU and CUDA, windowed and sparse attention (`IKeyOrder`), models whose keys are their values, the draft block's store, the growing store (copies rows: works with packed ones).

## The order

1. **Quality before speed.** Pack and unpack each new row on its way into today's F16 store. No attention kernel changes, and the answers are those the packed store would give (up to F16's rounding). Runs with `GGUFKVDIST`, which gave the F16 / BF16 figures: ten models, how far the chances of the next token are from fp32's, how often another token comes first. Rows: F16, 8 bits (blocks of 32 with a scale), 4 bits, 3 bits + sign (QJL), 4 bits with the last 256 tokens exact.
2. **Facts far back:** a text of 30,000 tokens and more with facts at 10, 50 and 90 % of it, asked for at the end, against F16.
3. If 4 bits fail there, say so to TJ with the figures, and ship 8 bits alone.
4. Then the kernels: CUDA and WebGPU first, then OpenCL and Velocity, the others last. Speed against F16 at 1,000, 30,000 and 100,000 tokens in the store.
5. `KVCachePrecision` gets the new values, `ModelNeeds` counts them, docs say what was measured. Tell Worf (the setting "Chat memory").

## 8 bits: measured 2027-01-02 (step 1 of the order, for 8 bits)

`GGUFKVDIST`, RTX 4070, 8 texts of 1,024 + 64 tokens a model, KL of the next token against an fp32 store with the same product kernels, geometric mean. In brackets: times another token came first, of 520.

| Store | Bits a value | Qwen3 4B | Llama 3.2 3B | Qwen3.5 0.8B | Gemma 4 E4B |
|---|---|---|---|---|---|
| fp16 (today) | 16 | 2.7E-7 (0) | 4.1E-7 (1) | 7.9E-9 (0) | 2.2E-6 (0) |
| q8_0, llama.cpp's: a scale for 32 values | 8.5 | 2.9E-4, 3.1E-4 (7, 6) | 1.9E-4 (4) | 5.3E-5 (3, 2) | 4.6E-4 (6) |
| a scale for 64 values | 8.25 | 5.3E-4 (11) | 2.5E-4 (3) | 7.4E-5 (3) | 6.8E-4 (6) |
| a scale for a row of a head | about 8.1 | 1.2E-3 (5) | 2.7E-4 (4) | 1.4E-4 (1) | 1.3E-3 (8) |
| rotated, 256 levels best for a normal distribution (`tq8`) | 8.25 for 128 | 1.0E-4 (4) | 1.1E-4 (3) | 4.2E-5 (0) | 4.9E-4 (7) |
| **rotated, even steps, a scale for 32 values (`t8b32`)** | 8.5 | **4.2E-5 (2)** | **6.5E-5 (2)** | **3.2E-5 (1)** | 5.0E-4 (6) |
| rotated, even steps, a scale for 64 values (`t8b64`) | 8.25 | 5.6E-5 (4) | 7.0E-5 (4) | 3.4E-5 (1) | 5.0E-4 (6) |
| rotated, even steps, a scale for a row | about 8.1 | 8.4E-5 (2) | 9.0E-5 (1) | 4.4E-5 (1) | 6.4E-4 (6) |

`t8b32` against q8_0 text by text (95 %): 0.13 (0.10 to 0.18), 0.34 (0.25 to 0.48), 0.61 (0.50 to 0.73), 1.08 (0.66 to 1.78: not told apart). Fewer scales without the rotation are worse than llama.cpp on every model.
The two runs of q8_0 differ a little for the Qwen models (2.86E-4 and 3.09E-4). FOUND the same night with `GGUFREPEAT` (DemoConsole): it had nothing to do with the store or the model. (1) A long prompt is cut by the time the parts before took (`PromptParts`), so the first pass of a process is cut otherwise than later ones, and every cut rounds in its own way, KL about 1E-7: meant to be so; both commands now switch it off (`session.Parts = null`), and four models give the same bits in every pass. (2) One row times Q6_K took a step for 16 inputs when the kernel rounded the row itself and one for 32 when the launch before had: an answer depended on what ran before. Mended (`Row16Of6`, test `RowPairs_SameBits`). The comparisons above were made before both; their differences are far larger.

### Facts far back in a long text (step 2 of the order), 2027-01-02

`tools/llm-bench/kv_far_facts.py`, RTX 4070: twelve facts ("the code of the north gate is 7391, and its door is amber") at 2 to 97 % of a text of 14,000 to 38,000 tokens, then the twelve questions with their answers, read one token at a time. Three texts a model. KL against fp32, geometric mean; in brackets: times another token came first, and how many of those fp32 had decided with a lead.

| Store | Qwen3.5 0.8B | Gemma 4 E4B | Llama 3.2 3B | Qwen3 4B |
|---|---|---|---|---|
| Tokens read before the questions | 26,000 to 38,000 | 27,000 to 39,000 | 17,000 to 22,000 | 14,000 to 21,000 |
| fp16 (today) | 1.2E-7 (0) | 1.2E-6 (0) | 4.4E-7 (2, 0) | 8.7E-7 (0) |
| q8_0, llama.cpp's | 2.9E-5 (1, 0) | 1.3E-4 (1, 0) | 1.6E-4 (3, 1) | 3.2E-4 (2, 1) |
| **`t8b32`** | **1.6E-5** (1, 0) | **6.6E-5** (1, 0) | **5.1E-5** (2, 0) | 1.3E-4 (2, 1) |
| `t8b64` | 2.2E-5 (0) | 1.4E-4 (2, 0) | 7.3E-5 (1, 0) | **1.2E-4** (0) |

- `t8b32` is closer to fp32 than q8_0 on all 12 texts (0.14 to 0.97 of its KL), `t8b64` on 11 (one of Gemma's: 3.1 times).
- The facts are found: of the 4,242 tokens of questions and answers the text's own one came first 3,843 times with fp32, with q8_0, with `t8b32` and with `t8b64`, 3,842 times with fp16. That counts the words of the questions, too, not the facts alone.
- The fp16 store is 100 times closer than any of the 8-bit ones. 8 bits are for chats that are really long: with a store that grows (Plans/growing-memory-2027-01-01.md) a short one pays nothing for the length it might have.

NOT MEASURED: Qwen4 itself, which decides before this becomes a default there; the time of any of it.

**Two ways to read it, from the kernels (nothing built).** (a) The attention reads it directly: a third `IStoreWord`. The products do not change when keys and query are rotated alike, so the query is rotated before and the output turned back behind the merge. Each thread of the values' part adds up ONE word of 16 bytes of every key, so it needs each key's scale besides: a second load a key. Works for prompts. (b) The launch below that writes the listed rows back to fp16: simple for one token, open for prompts.

**How Qwen4 would read it.** Its sparse attention gives a query at most 2,051 keys, whatever the length of the chat. For a single token a launch can write those rows back to fp16 into a scratch (2 heads x 256 x 2 x 2,051 x 2 bytes = 4.2 MB, calculated) and today's attention kernels run on that, on every backend. The rotation is undone there too, or the query is rotated and the output turned back. A prompt's queries have a list each: open.

## Known risks

- 4 bits are coarse: by the codebook's own figure (MSE 0.0095) a stored vector is about 10 % off, F16 about 0.05 % at most. The errors are spread evenly by the rotation and partly cancel in a product; how much of that reaches an answer is what step 1 measures.
- Keys of some models have a few very large values. The rotation is meant for that. A block scale (8 bits) is not.
- Reading fewer bytes may be faster on long contexts, where memory is the limit, and slower on short ones.
