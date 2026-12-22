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
12-21 us a block saved with 1-4 misses from page-locked memory (a block's experts are ~40 us of work there), nothing from pageable memory. The RTX 2060 decides.

**Page-locked memory is not enough for all experts**: 15.3 of 20.4 GB on NV1080, and an upload from the rest takes 494 instead of 267 us. `sim_expert_pagelock.py`, 75 % locked, cost of all uploads a token:

| what is page-locked | one long text (46 misses) | four new chats after it (72 misses) |
|---|---|---|
| everything (impossible there) | 12.3 ms | 19.3 ms |
| the first blocks of the file (today) | 15.4 | 23.5 |
| the same part of every block | 15.0 | 23.7 |
| experts that miss change places with ones that miss less (at most 4 a token) | 12.7 (1.6 changes) | 22.0 (3.8 changes) |

**Next: the next block's router.** On the full trace router l + 1, applied to block l's MoE input, names 4.51 of the 8 experts of block l + 1 (5.89 in its best 16). What counts are the ones that miss:
`sim_expert_prefetch.py .. --next` replays it once the logits are there. Design:
- The graph gives MoE node l the router (and bias) of block l + 1 as optional inputs; one more row product, and both rows of logits come back in the one readback.
- After its own uploads, block l's step sends the best candidates that are not on the device on the second stream. They take slots by the same policy, never one of block l's experts, at a priority below a
  real use, so a wrong guess is the first to go.
- In block l + 1 a preloaded expert counts as "on its way": it runs in the second launch, behind the event. Anything else that uploads or reads a slot on the default stream first waits for the second one.
- Only from page-locked memory: a copy from pageable memory can hold the host, which has kernels to launch.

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
4. **Prefill streaming** (grouped experts per chunk, upload/compute overlap).
5. Decide on the CPU-miss path from 1 + 2.
6. End check: full model on NV1080, 50 greedy tokens vs llama.cpp top-1, tok/s vs the yardstick.

## Contracts this must keep

- No buffer an in-flight dispatch reads may be overwritten: a slot evicted while the previous token's MoE kernel
  still reads it is a silent wrong answer. Uploads into a slot are ordered after the last kernel that read it
  (same stream, or an event).
- Graph capture (CUDA graphs / WebGPU decode capture) replays a FIXED plan, and per-token routing changes which slots are read.
  Every capture refuses a graph with a MoE node (`IOnnxOperator.DispatchDependsOnData`, 12-21); without the refusal a CUDA
  capture crashed the process and a WebGPU replay failed with a GPU error. Capturing the parts between the MoE nodes is open.
- Desktop CUDA first (the only place 36 GB fits). OpenCL can follow on the same design; browsers are out of scope
  for this model.
