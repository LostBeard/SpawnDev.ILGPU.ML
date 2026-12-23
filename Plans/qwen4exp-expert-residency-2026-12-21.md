# Qwen4 (qwen4exp) expert residency: a 36 GB MoE on a 12 GB card

Tuvok 2026-12-21. Companion to `qwen4exp-arch-spec-2026-12-21.md` (Lore: the graph and ops). This file is the weight side.

## The numbers (UD-Q4_K_XL header, read 2026-12-21)

| Part | Types | Size |
|---|---|---|
| Routed experts (`ffn_{gate,up,down}_exps`, 41 blocks x 256) | gate/up Q4_K (24 blocks) or Q5_K (17), down Q6_K (24) or Q5_K (17) | ~20.5 GB |
| One expert (gate + up + down, 2048 x 512 each) | | ~2.0 MB (Q4_K/Q6_K blocks), ~2.2 MB (Q5_K blocks) |
| Everything else (attention, GDN, shared experts, routers, hc, output, token_embd) | Q8_0, F32, BF16, Q6_K, IQ4_NL | ~2.5 GB |
| PLE table (`per_layer_token_embd`, file 2) | IQ4_NL | 11.5 GB, 16 rows (1.2 KB) a token: host row reads |

A decoded token uses 8 experts in each of 40 trunk blocks: 320 experts, ~670 MB of expert weights.

Yardstick (TJ's Unsloth runs, same machine, NV1080 = RTX 2060 12 GB, 32 GB RAM): experts in system RAM, computed by
llama.cpp on the CPU, everything else on the GPU: **20.2 tok/s decode, 439 tok/s prompt** at 256K context; 35.7 tok/s
with the MTP draft head at 32K.

## Where the bytes live

- **Device, permanent:** everything that is not a routed expert (~2.5 GB) + KV / GDN state + scratch.
- **Host, permanent:** every routed expert, as its raw GGUF bytes, in page-locked memory on CUDA (the
  `StreamedModelWeights` pattern: `AllocatePageLocked1D`, measured faster uploads since SpawnDev.ILGPU 5.4.37). 20.5 GB
  of 32 GB RAM; read once from the file at load.
- **Device, cache:** a pool of fixed-size expert SLOTS (one slot = one expert's three matrices; slot size = the
  largest expert, 2.2 MB). Budget = free VRAM after the permanent part (12 GB card: ~6-8 GB = ~3,000-3,600 slots,
  30-35% of all experts). A per-block map expert -> slot, and a device table `slotOf[block][expert]` the MoE kernel reads.

## Per decoded token, per MoE block

1. Router on the device (`ffn_gate_inp`, softmax, top 8, renormalise) -> 8 expert ids.
2. **Read back the 8 ids** (32 bytes; one small sync a block, 40 a token).
3. Host: hits are already in slots; misses take the least-recently-used slots and are uploaded from the host store
   (async copy). Update `slotOf`.
4. MoE kernel: for each selected expert, gate/up/down GEMVs on the weights at `slotOf[id]` (the fused dequant GEMV
   per weight type), weighted sum + the shared expert.

Cost model, decode: a miss costs one ~2.1 MB upload (PCIe 3.0 x16 ~12 GB/s: ~175 us). At a 50% hit rate, 160 misses x
175 us = 28 ms a token from transfer alone: ~25-30 tok/s at best before compute. So the HIT RATE decides whether
this beats the yardstick, and it has to be measured, not assumed (step 1 below).

Prefill (many tokens): nearly every expert of a block is used by some token, so a prefill chunk streams the block's
experts it needs once per chunk (all of them, ~0.5 GB a block, 20.5 GB a chunk: ~1.7 s on PCIe 3.0) and runs each
expert over the tokens that chose it (grouped GEMM). A 512-token chunk then costs ~1.7 s of transfer: ~300 tok/s
before overlap. Overlap upload of block k+1 with compute of block k.

## Measured upload speed (step 2, `tools/qwen4exp-ref/probe_expert_upload.cs`, 2026-12-21)

| | Yoda RTX 4070, PCIe 4.0 | NV1080 RTX 2060, PCIe 3.0, i7-4770, DDR3 (*) |
|---|---|---|
| 2.2 MB upload, pageable | 9.8 GB/s (225 us) | 4.5 GB/s (494 us) |
| 2.2 MB upload, page-locked | 23.1 GB/s (95 us) | 8.3 GB/s (266 us) |
| batch of 8 page-locked, then sync | 755 us | 2,139 us |
| one 512 MB page-locked copy | 26.6 GB/s | 9.5 GB/s |
| uploads beside a memory-bound kernel | hides 93% of the shorter | hides 98% of the shorter |

(*) numpy was using one core and host memory bandwidth during the NV1080 run.

On NV1080 a token whose 320 experts all miss costs ~85 ms of upload (12 tok/s at best), so uploading alone cannot reach
the 20 tok/s yardstick unless the cache hits well over half the time. Uploads overlap kernels almost fully, so a miss
costs only its transfer, not GPU time. Both the DMA engine and a CPU expert GEMV read the same DDR3 (~20 GB/s): the
yardstick's 20 tok/s x ~670 MB = ~13 GB/s says llama.cpp's CPU MoE runs near that limit. Host traffic per token is
(1 - hit rate) x 670 MB on either path, so the HIT RATE is the whole game on this machine.

## Measured hit rates (step 1, `sim_expert_cache.py` on Lore's trace, 2026-12-21)

Trace: 2,000 tokens (7 KB of MoEOperator.cs + a question), all 40 blocks, top 8. Scored on the second 1,000 tokens, so every
policy starts warm. One trace of one prompt, and prompt text, not generated text: repeat on a decode trace once the engine runs.

| Cache | LRU (all blocks) | static, chosen on the first half | decayed frequency, 32-token half-life | farthest next use (bound) |
|---|---|---|---|---|
| 2 GB (975 slots) | 54.4% | 50.4% | 58.9% | 75.6% |
| 4 GB (1,950) | 72.7% | 68.7% | 76.3% | 87.5% |
| 6 GB (2,925) | 83.7% | 80.2% | 85.6% | 93.0% |
| 8 GB (3,900) | 90.0% | 87.1% | 91.1% | 95.9% |

- **Policy: decayed frequency (half-life 32 tokens), one pool over all blocks.** It beats LRU by 1-5 points and a static choice by
  4-9. A static top-N only looks as good as LRU when it is chosen with the whole trace in hand.
- At 6 GB on NV1080: 46 misses a token (p95 88) = 12.3 ms of upload (p95 23.4), an 81 tok/s ceiling from transfer alone against the
  20.2 tok/s yardstick. Transfer no longer decides; the 40 routing readbacks and the kernels do. The CPU-miss path (below) is
  not needed for decode on these numbers.
- 25.6 of 40 blocks have at least one miss, so a miss-free fast path covers only a third of the blocks: batch each block's
  misses into one upload, and overlap it with that block's hits and shared expert.
- **Prefill needs big chunks.** Distinct experts a block: 194 per 512 tokens, 213 per 1,000, 230 per 2,000. With nothing cached
  the upload ceiling is 248 / 441 / 818 tok/s, against the yardstick's 439: a 512-token chunk cannot reach it, 2,048 can.
  Walking 40 blocks in order through an LRU smaller than one pass evicts exactly what the next chunk needs first, so prefill
  keeps the resident set and streams the rest through a small ring of slots.

## Hiding the uploads (2026-12-22, `sim_expert_prefetch.py`, same trace)

What the device waits for uploads in a token, 2,925 slots (6 GB), 267 us an upload, 280 us for a block's MoE, 850 us between two routings:

| | misses that wait | idle a token |
|---|---|---|
| today: a miss stops the stream | 46.1 | 12.3 ms |
| the experts that are there run first, the missing ones are uploaded meanwhile (second stream) | 46.1 | 6.8 ms |
| + load ahead what usually follows block l's picks in block l + 1 (2 a block) | 40.4, 19 uploads unused | 5.5 ms |
| + load ahead with perfect knowledge (3 a block) | 4.2 | 0.6 ms |

- **Block l's routing hardly predicts block l + 1's**: of what it loads ahead 22 % is used, of what the token before suggests 12 %. The experts that follow often are on the device already; the misses are
  the rare ones. Not worth the second policy for 1.2 ms.
- **First: overlap within the block**, 5.5 ms a token. An upload on a second stream is safe right after the routing readback: every kernel queued before it has finished, and the slots
  given away are not this block's.
- **Then, if the full run confirms it: the next block's router on this block's MoE input**, read back with this block's logits. The gap to perfect knowledge is up to 6 ms. Needs the MoE inputs of
  all blocks from a decode run (Lore adds a hook before the full run).

### The full model, and what is built (2026-12-22)

Lore, RTX 2060, UD-Q4_K_XL, 6,144 MB of slots, master 37d0617f (uploads still stop the stream): plain text 55 ms a token, code 54, chat 44, chat with thinking 49; the yardstick is 49.5. 40 to 66 misses a
token, so 11 to 20 ms of each token are uploads. Peak card memory 9,986 MB. With 7,900 MB of slots there are fewer misses, and a token takes 119-135 ms: the card was full and (assumed) Windows paged.

**Overlap (branch `tuvok/expert-overlap`).** `ExpertStore.TryAdmitBeside` / `JoinFirstPart` / `JoinLastPart`: a missing expert arrives in two parts, gate + up and then down. The device runs gate + up of the
experts that are there, waits (an event, not the host) for the first parts, runs gate + up of the others, waits for the last parts, and runs down once for all of them in the order of the picks. Splitting
down as well would sum in another order, so the bits would depend on what was on the card. Simulated: "parts" 7.5 ms on the trace above against 6.8 for the full split. RTX 4070, `expert_miss_bench.cs`:
12-21 us a block saved with 1-4 misses from page-locked memory (a block's experts are ~40 us of work there), nothing from pageable memory.

RTX 2060 (Lore), us a block and token, uploads stop the stream / beside the kernels: 0 missing 173 / 179, 1: 403 / 356, 2: 604 / 581, 3: 824 / 820, 4: 1,045 / 1,062. So a miss costs ~220 us and the
overlap hides 47 us of one, 23 of two, nothing of more: **about 1 ms a token, not the 5 the tables here promise.** They assume 280 us of work for a block's experts; with the router and its readback the
whole block takes 173. The simulator's defaults are the measured values now. The second stream is still needed for what follows.

**The full model gains more than the bench said: the overlap stays.** RTX 2060, 7,200 MB pool, alternated twice (Lore, 5c965abb), decode medians for plain / code / chat / chat with thinking:
off 55 / 50 / 43 / 47 and 53 / 49 / 42 / 46 ms, on 52 / 47 / 40 / 44 and 51 / 49 / 41 / 44 ms. 0 to 3 ms a token less, 2 on average (medians in whole milliseconds); the same 180 of 183 tokens.

**The prefetch by the next router, replayed on the full model's trace** (2026-12-22, `--slots 3279 --only ..`, the last 179 tokens; misses the device waits for / uploads nobody used / idle ms a token):
none 62.7 / 0 / 12.3; 1 of the best 8 47.4 / 20 / 10.1; 2 of 8 40.2 / 36 / 9.2; **2 of 12 38.0 / 50 / 8.9**; 3 of 8 36.9 / 46 / 9.5; 3 of 12 33.1 / 72 / 9.4; 4 of 12 30.1 / 88 / 11.0; perfect knowledge, 3 at most: 7.8 / 0 / 2.1.
More than two do not fit in the time between two routings, and only 30 % of them are right. Built that way, measured, and taken out again (below).
Tried on the same trace and worse: how often an expert was picked lately as a prior (11.5-12.3 ms: what is not on the device is by its nature rarely picked), a per-expert correction learned from
the picks (9.6, 10.6), a threshold on the chance by rank (9.5-11.5).

**Pool size on the 12 GB card** (Lore, one run each, plain / code / chat / chat with thinking, ms a token): 6,144 MB 55 / 54 / 44 / 49, 6,700 MB 55 / 51 / 46 / 47, 7,200 MB 54 / 49 / 43 / 47,
7,900 MB 134 / 119 / 120 / 135. Peak card memory 9,986, 10,540, 11,042, 11,726 of 12,288 MB, with a K/V store for 1,024 tokens. The automatic size (free memory less 1,536 MB after the weights) must keep the
PEAK below ~11 GB, so it has to count what is allocated after it.

**Page-locked memory is not enough for all experts**: 15.3 of 20.4 GB on NV1080, and an upload from the rest takes 494 instead of 267 us. `sim_expert_pagelock.py`, 75 % locked, cost of all uploads a token:

| what is page-locked | one long text (46 misses) | four new chats after it (72 misses) |
|---|---|---|
| everything (impossible there) | 12.3 ms | 19.3 ms |
| the first blocks of the file (today) | 15.4 | 23.5 |
| the same part of every block | 15.0 | 23.7 |
| experts that miss change places with ones that miss less (at most 4 a token) | 12.7 (1.6 changes) | 22.0 (3.8 changes) |

**The next block's router: built, measured, removed (2026-12-22).** The device read block l + 1's router on block l's input along with its own, and sent the two best candidates that were not there on the
second stream. Decode, full model, RTX 2060, automatic pool, median ms a token for plain / code / chat / chat with thinking, alternated twice (Lore, cea86904):

| | round 1 | round 2 | average |
|---|---|---|---|
| without | 52.5 / 46.8 / 41.9 / 44.7 | 53.9 / 47.7 / 42.5 / 45.8 | 47.0 |
| two a block | 51.8 / 49.0 / 43.3 / 45.4 | 52.1 / 48.4 / 43.0 / 45.0 | 47.3 |

Means per chat: 49.8 without, 50.4 with. The rounds without it differ by 1.0 ms, so: no gain. Sent / used / misses (misses without): plain 2,220 / 638 / 1,600 (2,556), code 169 / 56 / 2,458 (2,539),
chat 105 / 11 / 1,093 (1,109), chat with thinking 1 / 0 / 2,237 (2,237). Where it sends, 960 misses fewer bring 1.3 ms in the median and nothing in the mean, for 7.9 instead of 5.3 GB of uploads. In the other
chats it hardly sends (assumed: the rule finds no slot it may take; not looked into), so this says nothing about a prefetch that would send there. The replay had promised 3 ms. A prefetch that is right more often than 30 % would be another matter; the code is in cea86904
(`ExpertStore.SendAhead`, `ExpertSlotPolicy.Reserve`, `MoEOperator.AheadMost`). What a PROMPT sends ahead stays (next section): there most of a block's experts are needed, so nearly every one is right.

## A long prompt: all parts through one block, then the next (2026-12-22, branch `tuvok/expert-overlap`)

A prompt runs in parts of 1,024 tokens (`InferenceSession.PromptChunk`), and a part needs about 8,500 of the 10,240 experts. One part after the other therefore walks the whole store past a pool that holds a
third of it, once a part. Measured, RTX 2060, 6,000 tokens (Lore, 6faff8cc and before the walk):

| part | pool | prompt | uploads |
|---|---|---|---|
| 1,024 | 6,937 MB | 34.6 s | 51,002 |
| 2,048 | 6,500 MB | 25.9 s | 27,593 |
| 4,096 | 5,700 MB | 23.9 s | 18,946 |

Larger parts cost the pool what they save. With every expert resident a part takes about 1.9 s, so 6,000 tokens about 11 s: the rest is uploads.

**The order.** Up to four parts (`ExpertStore.PartsTogether`, env GGUF_MOE_PARTS_TOGETHER, 1 = one after the other) take turns: all of them pass a block, then all pass the next. An expert is uploaded at most once
a round, 10,240 for 4,096 tokens. Between two blocks a part keeps its residual only (32 KB a token; `GraphExecutor.CutsBetween` finds the node with the fewest live tensors), against ~370 KB a token inside a block.

- `GraphExecutor.RunWithPausesAsync` waits before the cut nodes; `InferenceSession.RunPartsTogetherAsync` lets one run at a time go on. K/V store, recurrent state and n-gram history are addressed by position or
  by block, so each block still sees the parts in order. A run that is under way holds its buffers, so planned buffers are off, and a buffer is handed on by itself, not by its name.
- `ExpertStore.BeginPrompt` / `PromptBatch` / `EndPrompt`: uploads run on the second stream beside the kernels (CUDA). When the parts need three quarters of a block's experts, the block's others are sent after the
  first part, then the next block's, before its routing is known.
- `ExpertSlotPolicy.AdmitPrompt`: a block's experts keep their slots until all parts are through. Another round follows: the blocks just behind go first (least recently used would evict what the next round needs
  first). The last round: what was used rarely goes first, and what decoding will ask for stays.
- A part that fails: the others give their buffers back and the recurrent state is void; only a new sequence can follow.

Tiny model, 17 of 32 slots, 22 tokens in four parts: 11 uploads against 42 one after the other, the same bits, also with every rented buffer filled with NaN.

**The full model** (RTX 2060, automatic pool, 6,000 tokens; Lore, 2026-12-22; each pair of columns alternated twice):

| order | prompt | misses | sent ahead (used) | uploaded |
|---|---|---|---|---|
| one after the other, no walk (a98d2d68) | 33.7 s | 51,002 | - | 106.5 GB |
| one after the other, walk (a98d2d68) | 25.4 s | 12,258 | 29,293 (26,005) | 84.8 GB |
| one after the other, walk (bf28f9fe) | 26.0 / 26.3 s | 19,670 | 22,622 (17,846) | 87.7 GB |
| four parts in turn (bf28f9fe) | **21.8 / 21.0 s** | 6,329 | 12,194 (10,107) | 38.4 GB |

The logits of one and of four parts together are the same bits (248,320 values after the prompt and after the last token, long and short chat). Decode after it: 52 / 51 against 52 / 53 ms. Peak card memory
11,065 MB in all.

**The same prompt again in the session** (Lore, cea86904, a short chat in between): four in turn 20.7 s, then **16.7 s** (33.8 GB uploaded); one after the other 26.1 s, then 21.6 s (81.0 GB). About 11 s of that is
compute (estimate: 1.9 s a part with every expert resident), so about 5.5 s are left; the uploads alone take 4 to 5 s at the measured rate, so little of them seems hidden yet. OPEN.

**What the first prompt of a session pays** (3-block cut, every expert resident, four in turn / one after the other, a new session each time): 6,000 tokens first 5.9 / 4.9 s, again 2.5 / 2.1. After a first prompt of
1,100 tokens (3.2 / 3.0 s) the 6,000 take 2.8 / 2.6 s, again 2.0 / 2.0; after 1,904 (3.2 / 3.2 s) 2.8 / 2.4, again 2.1 / 2.1. So any first prompt pays most of it, and the full model hardly more than the cut (4.0-4.6 against
2.8-3.4 s): that fits kernel compilation, which was not measured by itself. 0.3 to 0.8 s stay with the first LONG prompt. OPEN.

## A step of two to eight tokens (2026-12-22, branch `tuvok/moe-few-tokens`)

For speculative decoding (a draft that is checked), a short message, the short last part of a prompt.

**Before** (Lore, RTX 2060, full model; whether Lore's few-rows products, 487b23b8, were in is not recorded): such a step took the prompt's route, the rows of each expert in turn.

| Tokens a step | 1 | 2 | 3 | 4 | 5 | 8 |
|---|---|---|---|---|---|---|
| ms a step | 47 | 110 | 133 | 152 | 173 | 245 |
| Experts uploaded | 29 | 57 | 95 | 122 | 144 | 248 |

With waits after every node, four tokens against one: MoE 84.4 / 15.8 ms, matrix products 59.4 / 28.6, all nodes 167 / 68. With every expert resident the cut needs about 1.1 ms of MoE a block for four tokens, 44 of the 84 ms;
so about 40 are uploads (arithmetic from two models, not one measurement).

**Now** (`MoEOperator.RunFewTokens`, up to `FewTokens` = 8; `GGUF_MOE_FEW_TOKENS=1` = before): the pairs of a token and one of its experts run through the same two launches as one token, so every token has the bits it has
alone. Pairs of one expert run next to each other and read its weights at about the same time. Experts on their way: gate and up run for the pairs whose expert is there, then for the others, down once, as in a decode step.
In a round of prompt parts the last part still ends the walk through the block (`BlocksWalked`). The slot policy counts how many tokens of the step picked an expert, as a prompt does.

**Results** (Lore, RTX 2060, full model, GGUFFORCED `group=`, median ms a step, no token twice, one run each; both rows with Lore's few-rows products and `GGUF_SHAPED_ROWS=1`, which is off by default):

| Tokens a step | 1 | 2 | 3 | 4 | 5 | 8 |
|---|---|---|---|---|---|---|
| `GGUF_MOE_FEW_TOKENS=1` | 43.2 | 89.2 | 111.5 | 135.0 | 148.9 | 229.7 |
| 8 (the default) | 43.0 | 69.6 | 90.4 | 109.2 | 122.9 | 190.7 |

An earlier pair with a larger pool gave the same picture (four tokens 132.7 -> 109.0). About 158 experts a step are still uploaded (five tokens): the biggest item left.

**The limit of 8** (MEASURED, RTX 2060, `tools/llm-bench/moe_token_bench.cs`, pairs against rows by expert): Q4_K and Q6_K gain 2.2x at 4 tokens, 1.6x at 8, 1.1x at 16 and lose at 32; Q5_K gains 1.5x at 4,
is even at 8 and loses from 12. One limit for all types: 8.

## Experts in pageable memory: a page-locked ring

About half of the RAM can be page-locked; the blocks filled after that upload from pageable memory. MEASURED (RTX 2060, i7-4770, `tools/llm-bench/staged_upload_bench.cs`, 2.2 MB a piece, us a piece):

| pieces at once | 1 | 4 | 16 | 64 |
|---|---|---|---|---|
| page-locked | 294 | 258 | 256 | 248 |
| pageable, the driver copies (caller busy) | 470 (370) | 475 (446) | 441 (434) | 444 (442) |
| ring of 8 slots, the caller copies (caller busy) | 467 (229) | 373 (288) | 346 (300) | 343 (315) |

So the ring takes 21 to 23 % off from four pieces on and nothing off a single one, where it only frees the caller earlier. One or more copy threads and slots of 256 KB were no better.
WRITTEN, NOT MEASURED in a model: `UploadRing`, used by `ExpertStore` for blocks that are not page-locked (`GGUF_MOE_RING=0`: the driver's copy). It is taken before the first block is filled: after Windows'
first refusal it would be refused too.

Decoding one token at a time has one or two misses a block, and there the ring only frees the caller earlier. It is for steps of several tokens (about four misses a block) and for prompts.

OPEN, for decoding: often-missed experts change places with page-locked ones (470 -> 294 us for a single one). SIMULATED on the traces, with the driver's copy: uploads 15.4 -> 12.7 ms a token in one long
text, 23.5 -> 22.0 ms in new chats. Where four or more are uploaded at once the ring has already taken part of that gain. The simulation does not count what a change costs on the host. Cheapest form (DESIGN): the
missed expert is copied into a page-locked slot for its upload anyway, so it stays there; the page-locked expert it replaces is copied to the place that became free, after the upload was queued, and
its slot is the next free one once the device has read it. One extra host copy a change, not on the upload's path. Only between experts of the same size.

## The alternative to measure against: compute misses on the CPU

llama.cpp (and the yardstick) never uploads experts: it runs them on the CPU where they sit. For one token, an
expert's GEMV reads 2.1 MB of RAM (~100 us at ~20 GB/s), about the same as uploading it. A hybrid (GPU computes the
hits, the CPU computes the misses in parallel, results summed on the device) avoids the transfer entirely. This needs
a real SIMD CPU quantized GEMV (the ILGPU CPU accelerator is the debug backend, not a candidate). Build it only if the
measured hit rate leaves transfer as the bottleneck.

## Steps (each measured before the next)

1. **DONE (above). Routing trace (decides the cache).** Selected expert ids per block per token over a real coding prompt +
   generation (~2K tokens), from Lore's numpy reference or our engine once the graph runs. Simulate LRU / LFU /
   per-block-static caches at 2, 4, 6, 8 GB: hit rate per policy and size. Also: does block k's routing predict
   block k+1's (a prefetch signal)?
2. **DONE (above). Transfer measurement on NV1080 (CUDA):** page-locked host -> device at 2 MB granularity, single and batched
   (8 at once), with and without overlap of a concurrent GEMV. OPEN: how much host memory Windows lets CUDA page-lock
   (the store needs 20.5 GB of NV1080's 32).
3. **ExpertStore + slot cache.** Built and red-checked on all lanes (12-21): `Kernels/ExpertSlotPolicy.cs` (decayed frequency, the
   simulator's miss counts on the real trace) and `Kernels/ExpertStore.cs` (host blocks, slot pool, one upload a miss, no wait).
   A slot is as large as the largest block's expert. **CONNECTED (12-21, run 277, all lanes)**: the MoE operator makes a batch's experts resident
   and binds `ExpertStore.View` (no device `slotOf` table: the routing is on the host anyway); a batch holds at most `Slots` experts; both GGUF
   loaders fill the store (`expertCacheBytes`). `Qwen4Exp_ExpertCache_GivesTheBitsOfTheResidentModel`: 3 and 2 of 32 slots, prefill and decode,
   exact bits (not on WebGL: the Gated DeltaNet scan). A token's experts add up in expert order; in order of their weights the sum depended on how
   the rows were cut into batches (red check D1). OPEN: `ExpertStore.WorkingBytes`, what the automatic pool leaves free, is not measured.
4. **Prefill streaming.** BUILT (above, "A long prompt"); OPEN: the 6,000-token prompt on NV1080, and the peak of its card memory.
5. Decide on the CPU-miss path from 1 + 2.
6. End check: full model on NV1080, 50 greedy tokens vs llama.cpp top-1, tok/s vs the yardstick.

## Contracts this must keep

- No buffer an in-flight dispatch reads may be overwritten: a slot evicted while the previous token's MoE kernel
  still reads it is a silent wrong answer. Uploads into a slot are ordered after the last kernel that read it
  (same stream, or an event).
- Graph capture (CUDA graphs / WebGPU decode capture) replays a FIXED plan, and per-token routing changes which slots are read.
  Every capture refuses a graph with a MoE node (`IOnnxOperator.DispatchDependsOnData`, 12-21); without the refusal a CUDA
  capture crashed the process and a WebGPU replay failed with a GPU error. Capturing the parts between the MoE nodes is open.
- Desktop CUDA first (the only place 36 GB fits). OpenCL follows on the same design (it runs since 12-23), and the browser is planned in
  Plans/qwen4-browser-2026-12-23.md.
