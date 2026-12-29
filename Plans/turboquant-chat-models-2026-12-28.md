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

## Known risks

- 4 bits are coarse: by the codebook's own figure (MSE 0.0095) a stored vector is about 10 % off, F16 about 0.05 % at most. The errors are spread evenly by the rotation and partly cancel in a product; how much of that reaches an answer is what step 1 measures.
- Keys of some models have a few very large values. The rotation is meant for that. A block scale (8 bits) is not.
- Reading fewer bytes may be faster on long contexts, where memory is the limit, and slower on short ones.
