# SD 1.5 ONNX UNet speed - 2026-12-07

Lore (RTX 2060): SD 1.5 (a420/stable-diffusion-v1-5_onnx through GraphExecutor) at 768 x 768, batch 2, 20 steps dpmpp_2m karras, cfg 7:
~22 min on CUDA, 1193 s in Chrome (WebGPU). Not the browser: the model path. TJ's yardstick (same GPU vs PyTorch / ComfyUI) says unsolved.

## Measured (RTX 4070, CUDA, one UNet call, latent 96 x 96, batch 4, per-op synced; scratchpad sdprof/sdprof.cs; model F:/_tuvok_sd15onnx)

| | before | after the tiled route |
|---|---|---|
| one call | 50.2 s | 7.4 s |
| self-attention (16 FusedAttention, head widths 40 / 80 / 160) | 47.2 s (92.5%) | 2.6 s (39%) |
| Conv (97) | 2.0 s | 2.0 s (heaviest 60 ms: 272 GFLOP, ~4.5 TFLOP/s fp32) |
| "Add" (281: mostly FusedLinear outputs that keep the Add's name, the GEGLU ff proj 11 ms each, ~5.5 TFLOP/s) | 0.8 s | 1.1 s |

Cause of the 47 s: FusedAttentionKernel's fast kernels need head_dim % 16 == 0 with a power-of-two quotient (register) or head_dim / 16 >= 8
(lane split); 40 and 80 took the per-query kernel (~52 GFLOP/s). Fix (12-07): plain FusedAttention (no mask / window / offset / sinks / GQA,
head-major) runs on DiTKernels' portable flash kernels (TiledAttention: 128, 64, 160, 80, 40) via DiTKernels.TryAttentionHeadMajor
(K | V packed per head, scale via a copy of q at the ratio, 256-byte-aligned per-head pitches for WebGPU). Gates: run 17 (CPU + CUDA) 50/0;
run 18 (WebGPU + WebGL) pending.

## Lore's RTX 2060 with local.11 (12-07 22:15): SD 1.5 768 x 768 batch 2, 20 steps dpmpp_2m karras cfg 7, whole run incl. load

| | before (local.9) | local.11 |
|---|---|---|
| CUDA | ~1314 s | 177 s (picture checked: clean) |
| Chrome WebGPU | 1193 s | 176 s (no TDR): load 32.5 s, KSampler 122.4 s = 6.1 s a step, VAE decode 0.45 s, Save Image 16.3 s (2 PNGs, first use) |

## Yardstick: onnxruntime-gpu 1.32 (CUDA EP, cudnn EXHAUSTIVE) on the SAME model.onnx, same RTX 4070 (Bones's quality chain sharing the GPU)

| one UNet call, latent 96 x 96 | ours (GraphExecutor, tiled route) | ONNX Runtime CUDA |
|---|---|---|
| batch 1 | 0.83 s (attention 45%) | best 11.8 s of 31.4 / 16.7 / 11.8 (first call 224 s: cudnn search) |
| batch 4 (Lore's 768 x 768 batch 2 with cfg) | 7.4 s | FAILS: its unfused Softmax holds 4 x 8 x 9216^2 = 2.7e9 scores |

So on the export's own runtime we are ~14x faster at batch 1 and ORT cannot run Lore's case. The open yardstick is PyTorch (fp16, fused SDPA) /
ComfyUI on the same card: not measured yet (torch here is CPU-only; a CUDA torch venv on F: would do it).

## Yardstick: PyTorch on the SAME RTX 4070 (12-08 01:40, GPU exclusive)

torch 2.11.0+cu128, diffusers 0.43.0 UNet2DConditionModel from D:/Projects/sd/v1-5-pruned-emaonly.safetensors (the same SD 1.5 weights),
latent 96 x 96 (768 x 768), 77 text tokens, 2 warm calls then best / median of 5, synced (scratchpad torch_unet_bench.py). Ours re-timed in the same
slot (sdprof, second call, no per-op sync).

| one UNet call | PyTorch fp32 (convs TF32: cudnn.allow_tf32 defaults True) | PyTorch fp16 (ComfyUI's default) | ours (fp32) | ours vs fp32 / fp16 |
|---|---|---|---|---|
| batch 1 | 0.223 s | 0.065 s | 0.69 s | 3.1x / 10.6x slower |
| batch 4 | 0.863 s | 0.259 s | 2.69 s | 3.1x / 10.4x slower |

Lore's RTX 2060 (sm_75, no TF32 so its fp32 is plain FP32), the same script: fp32 b1 0.465 s, b4 1.788 s; fp16 b1 0.162 s, b4 0.566 s. Ours there
(local.11, 768 b2 with cfg = b4 a call): ~6.1 s a step in Chrome, ~7 s on CUDA: ~3.4x off fp32 and ~11x off fp16, the 4070's ratios.

Ours at batch 1: self-attention 322 ms (46%, more than PyTorch fp32's whole call), Conv 234 ms (33%), Add/FusedLinear 85 ms (12%).
Note: PyTorch's "fp32" runs its convs in TF32 (10-bit mantissa), so it is not an fp32-precision yardstick; fp16 is what ComfyUI runs by default and
is the speed target TJ's rule points at. Our route to it without a quality loss is the tensor cores with exact hi / lo fp16 splits (items 1 and 2):
attention first (the bigger share), then Conv / Linear.

## VAE decoders (12-07 22:45, RTX 4070 CUDA, one 768 x 768 picture = latent 96 x 96 batch 1, per-op synced; scratchpad vaeprof/vaeprof.cs)

Lore (RTX 2060, Chrome, GPU-honest node times): SD-Turbo's ONNX VAE decode ~3.5 s a 768 picture warm, more than the whole UNet step.

| decoder | call | Conv (36) | GroupNorm (30) | attention (1, mid block) |
|---|---|---|---|---|
| schmuell/sd-turbo-ort-web vae_decoder (fp16 weights, 99 MB) | 0.59 s | 380 ms (65%) | 87 ms | 40 ms (ChunkedAttention) |
| a420 SD 1.5 vae_decoder (fp32 weights, 198 MB) | 1.46 s | 1182 ms (81%) | 89 ms | 108 ms (FusedAttention, width 512) |

The same architecture's convs are 3.1x slower with fp32 weights than with fp16 ones: the ONNX Conv takes a different path by weight type (the
heaviest, up_blocks.2 upsampler conv: 148 vs 64 ms). Convs are the lever for the VAEs as for the UNet (item 2 below). MEASURED next (run 20, Conv_DirectVsTiled_Crossover with the VAE's
shapes, RTX 4070 CUDA): for fp32 weights the tiled GEMM (Conv2DGemm.RunF32) is NOT the answer at these sizes: 1.33x at 512->512 192^2, 1.05x
at 256->256 384^2, 0.81-0.85x at 768^2 (256->256 768^2: direct 147 ms, tiled 174 ms). The fp16-weight export's 64 ms for that conv comes from the
half-weight kernel (Conv2DGemm.Run with HV weights); matching it for fp32 weights without losing precision = a tensor-core conv with exact hi / lo
weight halves (as SdKernels.ConvTapsExactSplit does for the native SD VAE), not a routing change.

## 12-08 tensor cores at fp32 accuracy (RTX 4070 CUDA, same slot, sdprof second call, latent 96)

| one UNet call | before | + width TC attention | + fp32-weight TC conv |
|---|---|---|---|
| batch 1 | 0.69 s (attn 320 ms, Conv 234, Add 84) | 0.45 s (attn 76 ms) | 0.36 s (Conv 152 ms, Add 84, attn 75) |
| batch 4 | 2.69 s | | 1.25 s (Conv 421, Add 322, attn 307) |

Now 5.5x off PyTorch fp16 at b1 (0.065 s), 4.8x at b4 (0.259 s); 1.45-1.6x off its TF32 fp32. Accuracy gates (run 22 / 22b, CUDA): attention max error
vs float64 5.4e-8 to 9.2e-7 (portable fp32 1.5e-7 to 1.4e-6), the sm_75 kernels forced on the 4070; conv relRMS 1.6e-7 to 2.6e-7 (portable split 1.2e-7 to 5.7e-7).
Open: Conv is still 41% (152 ms for ~0.9 TFLOP at b1: the per-call MaxAbs over the activation, the weight split, NCHW <-> NHWC, and no sm_75 variant yet);
"Add" (the FusedLinear) 23% on the portable kernel: the dense form of KernelF16x3Gather is next; Turing needs the conv's m16n8k8 variant.

+ fp32-weight TC FusedLinear (run 24 13/0, same day): b1 0.34 s (Conv 151, attn 75, Add 67, MatMul 24), b4 1.13 s (Conv 417, attn 307, Add 209,
MatMul 82). 5.2x off PyTorch fp16 at b1, 4.4x at b4. Next levers: Conv's per-call overhead (MaxAbs over the activation, the weight split, NCHW <-> NHWC
copies around every conv), the attention at b4 (307 ms: per-head setup passes), the GEMM's sm_75 (m16n8k8) variant for Turing.

Conv phase breakdown (run 25, Conv_F32TensorCores_PhaseBreakdown, RTX 4070, synced per phase, SD 768 b1 shapes): the GEMM is 80-90% of every conv;
layout copies, table, scales and the weight split are 0.2-0.6 ms together. GEMM rate (useful flops): 320->320 96^2 10.0 TFLOP/s, 640->640 48^2 12.4,
1280->1280 24^2 6.7, 1280->1280 12^2 3.1, 640->320 1x1 96^2 9.2. The three MMAs make ~3x that on the tensor cores, so the big shapes run near half of
the 4070's fp16 rate; the 24^2 / 12^2 shapes have 576 / 144 rows = 5 / 2 row tiles x 10 column tiles: too few groups for the 46 SMs. So the conv levers
are (1) split-K (or smaller tiles) for the low-resolution blocks, (2) the weight split cached per weight instead of per call (0.33 ms at 1280^2 k3, but
it doubles the conv weights' memory: costed first: Lore's 2060 is the 12 GB model, a 6 GB RTX 20 card is the modest case), not the layout copies.

Split-K (run 26 7/0, same day): 24^2 / 12^2 conv GEMMs 2.53 -> 1.98 / 1.37 -> 0.74 ms (8.6 / 5.8 TFLOP/s); UNet b1 0.32 s (Conv 133 ms), b4 1.12 s.
At 12^2 the per-call weight split + scales (0.59 ms) now rival the GEMM: caching the split per weight is the next conv lever there (memory costed first).
Turing GEMM variants (m16n8k8) added and gated forced. VERIFIED on Lore's real RTX 2060 (local.15, SD 1.5 768 b2 cfg 20 steps, CUDA): 79 s whole run
incl. load (local.14 123 s, local.11 177 s, local.9 ~1314 s), ~2.5 s a step; both pictures the same compositions as local.14's, clean.

Lore's RTX 2060 (REAL sm_75), local.14, SD 1.5 768 b2 cfg 20 steps on CUDA: 123 s whole run incl. ~30 s load (ML_MMA_WIDTHS=0: 174 s; local.11:
177 s), ~4.6 s a step vs ~7.2; both pictures clean, the first the same composition as local.11's. (local.13 failed there: the sm_80 SplitPairs was
loaded on the Turing path; fixed 996ddf42, and the test now asserts no sm_80 kernel loads on a forced Turing run.)

## Attention phase breakdown (run 27, Attn_WidthTensorCores_PhaseBreakdown, RTX 4070, synced per phase)

| heads x tokens, width | call | pack | prepare (all heads) | kernel (all heads) | kernel useful TFLOP/s |
|---|---|---|---|---|---|
| 8 x 9216, 40 | 11.1 ms | 0.16 | 0.85 | 10.45 | 10.4 |
| 8 x 2304, 80 | 2.7 ms | 0.08 | 0.53 | 2.42 | 5.6 |
| 8 x 576, 160 | 1.8 ms | 0.03 | 0.46 | 1.69 | 1.0 |
| 32 x 9216, 40 (b4) | 44.7 ms | 0.62 | 2.63 | 40.68 | 10.7 |

The kernel is 88-94%; the setup passes are not the lever. The per-HEAD launch is: at 576 tokens a head is 5 query tiles = 5 groups for 46 SMs, at
2304 tokens 18. All heads in ONE dispatch (head-major strides in the kernel instead of h * D) fills the card at the low-resolution blocks.
Red check (pmt-27r): the forced-sm75 GEMM test fails with the sm_80 kernel loaded, as it must.

All heads in one dispatch with per-head scales (run 28 5/0): 8x9216 D40 11.1 -> 9.15 ms (12.9 TFLOP/s), 8x2304 D80 2.72 -> 1.59 (11.2), 8x576 D160
1.82 -> 0.49 (7.7), 32x9216 D40 44.7 -> 35.4 (13.2). UNet b1 0.30 s (Conv 133, Add 65, attn 53, MatMul 24); b4 1.02 s (Conv 409, Add 211, attn 208).

Lore's RTX 2060 (sm_75), local.16: 75 s whole run (local.15 79 s), pictures the same compositions, clean (30 SMs: per-head launches starved it less).

## Shipped (12-08): ML 5.8.60 on nuget.org (SpawnDev.ILGPU 5.4.67)

Lore's SpawnGen big-clips on the nuget.org packages: Engine 91/91, Nodes 3091/3091 (3 skipped); SD 1.5 768 b2 cfg 20 steps on the RTX 2060: 70 s on CUDA
(5.8.58: out of memory; first build that ran it ~1314 s), 132 s in Chrome (local.11: 176 s).

5.8.61 on nuget.org (12-09), Lore: all SpawnGen projects green; SD 1.5 768 b2 on the 2060: CUDA 70 s, Chrome 124 s whole run (KSampler 86.4 s; 5.8.60 ~91-98).
The first run after a package change compiles the kernels again (81 s / 161 s): expected once a version.

## Browser track summary (12-08, Lore's RTX 2060, Chrome, one warm 768 b1 UNet call, GPU ms from ?unetprofile=1)

| local | change | call | conv | D40 attn | fused linear | MatMul | whole 768 b2 run |
|---|---|---|---|---|---|---|---|
| 16 | (start) | 1453 | 654 | 310 | 254 | 83 | 167 s |
| 17 | conv hoist + prefetch | 1435 | 647 | 305 | 250 | 81 | 171 s |
| 18 | 128x128 / 8x8 conv (min 64 tiles) | 1278 | 483 | 310 | 250 | 83 | 156 s |
| 18 + 16 | large conv for every conv | 1238 | 445 | | | | 147 s |
| 19 | D40 4 lanes x 2 queries | 1201 | 443 | 276 | 249 | 80 | 147 s |
| 20 | 128x128 fused linear | 1072 | 447 | 267 | 122 | 81 | 143 s |
| 21 | 128x128 MatMul | 1036 | 446 | 267 | 122 | 52 | 138 s |
| 22 | 3x3 patch conv (input staged once) | 1050 | 465 (3x3s 394 -> 413) | 267 | 122 | 52 | 139 s |

local.22's patch kernel is WORSE on the 2060 (the 4070's WebGPU said 5.6x at 96^2): default off, opt-in kept. Per-grid on the 2060: 216 wg ~8.7 ms (11x), 60 wg ~9.0
(11x), 90 wg ~8.3 (10x), 20 wg ~6.2 (14x: starving 30 SMs). The 4070 is not a proxy for the 2060's WebGPU: every browser kernel change goes to Lore first.
Per-shape A/B (Lore, local.22, Use3x3PatchKernel off -> on, the same 49 3x3 convs): wg 216 (96^2) 8.57 -> 8.72 (noise), wg 90 8.01 -> 7.93 (noise), wg 60 8.70
-> 9.06 (+4%), wg 20 5.60 -> 6.37 (+14%), single 180 / 360 / 72 +5% / +6% / same. It wins nowhere on Turing. CONCLUSION: the 2060's WebGPU conv is NOT gather-bound
(the 128x128 implicit GEMM already runs the 3x3s about as fast as a staged patch there); run 37's 1.6-2.2x conv/linear gap was the 4070's WebGPU (its 320 96^2
large conv at 0.66-0.87 TFLOP/s looks pathological on that card alone; open, low priority: Chrome users on Ada would see it). The 2060's next browser levers are
elsewhere: the conv's per-FMA rate itself (~2.2 TFLOP/s of ~6.5) and D40 attention (267 ms).
D40 shape sweep on the 2060 (Lore): 8 lanes x 4 queries 310 ms, 4 x 2 267 ms (committed), 2 x 1 451 ms (local.23, discarded: +69%; call 1223 ms). Fewer queries
a thread loses more K/V-load reuse than the shuffles save, so the shape is at its optimum among the 128-query-a-group shapes; further D40 gains need a different
structure (more queries a thread with fewer lanes would raise QueriesPerGroup: a host change).
12-08: the host change is in (no behaviour change): TiledAttention.QueriesPerGroupFor(D) sizes the shuffle kernels' grid per width, so ATT_D40 may now pick
a shape with another group size. Next experiment for Lore: ATT_D40=4,4 (4 lanes x 4 queries = 256 queries a group; 10 dims a lane, 4 queries reusing every K/V
load) as a test-only local after the oracles pass (Trellis2_FlashAttention_MatchesHostReference, AttnOp_FusedAttention_TiledFlashRoute_MatchesCPU incl. Wasm).
RESULT (Lore, 12-09, same-session control): 4 x 4 CrossD40 296.9 ms vs 4 x 2 268.9 (+10%), call 1065 vs 1038 ms. The 2060's D40 sweep: 8x4 310 / 4x2 267-269 /
2x1 451 / 4x4 297. 4 x 2 is the best shape; D40 shape tuning is done. Further D40 gains need a different algorithm, not a lane / query split.
NEXT browser conv candidate (2060 at ~2.2 of ~6.5 fp32 TFLOP/s): 16-byte (vec4) shared-memory reads in the 128x128 / 8x8 kernels. Prior art in this repo:
Bench_TiledGemm_VecSharedReads / SgemmVecExperiment (TiledGemm with vec4 shared reads: CUDA 1.40-1.50x, NVIDIA OpenCL 0.90-0.99x, WebGPU runs since ILGPU 5.4.59 via
ViewCast of a workgroup array, unmeasured there). Needs a per-thread-contiguous tile layout (the 8x8 kernels read with a stride of 16 for bank-conflict-free
scalar loads), so it is a generator rewrite; judge it on the 2060 in Chrome only.

## Browser track: Chrome WebGPU on Lore's RTX 2060 (12-08, local.16; no subgroup-matrix there, so no tensor cores)

SD 1.5 768 b2 cfg: whole run 167 s (local.11 176 s), KSampler 6.4 s a step = 4 UNet calls at batch 1 (SpawnGen's ONNX path), ~1.6 s each.
One warm call, GPU timestamps (SessionGraphCapture.ProfileReplayAsync, KeepDrains = true), 1453 ms over 2418 dispatches:

| op | GPU ms | share | calls (max) |
|---|---|---|---|
| Conv2DImplicitGemm (the portable fp32 direct conv) | 654 | 45% | 98 (40.8) |
| attention CrossD40 / D80 / D160 (portable tiled flash) | 310 / 37 / 21 = 368 | 25% | 80 (8.3) |
| FusedRegBlockedLinearActivation | 254 | 17% | 61 (10.2) |
| RegBlocked (MatMul) | 83 | 6% | 96 |
| everything else | ~95 | | |

~1.4 TFLOP/s on the convs against the 2060's ~6.5 fp32 TFLOP/s: the portable conv kernel's efficiency is the browser's first lever, then D40 attention,
then the linear. (fp16 arithmetic does not help at fp32 accuracy: three fp16 products per product cost 1.5x fp32 at Turing's 2x fp16 rate.)
OPEN (capture), Lore 12-08: a plain SessionGraphCapture replay of the 768 UNet at b1 in Chrome (no KeepDrains, no profiling) does NOT lose the device
(no event 4101) but is SLOW: capture 10.8 s, replays 5.46 / 5.16 s (LastReplaySplit (0.1, 5.6, 0) / (0, 3.1, 0) / (0.1, 6.6, 0)) against ~1.6 s for plain
session.RunAsync and 1.45 s of GPU span in the KeepDrains profile replay. So a big graph captured without KeepDrains is ~3x slower than not capturing.
Lore's guess (unverified): without drains every intermediate stays pinned for the plan's life (GBs at 768) and D3D12 residency / paging eats the time;
that would also explain the profile replay's device loss without KeepDrains. To measure: the plan's pinned bytes vs the eager pool's peak at this
size, and the replay with KeepDrains but no timestamps. Repro: SpawnGen ?unetprofile=1&unetreplay=1 (Lore runs it on any local).
MEASURED (Lore, same setup, KeepDrains ON, no timestamps): capture 6.74 s, replays 1.467 / 1.459 s: the drains cost nothing; the 3x was the pinned
intermediates. (Lore's correction: the eager call is also ~1.46 s warm; the earlier 1.6 s included a first call's shader compile. Whole-run KSampler eager vs
captured: 512 b1 30.2 vs 29.4 s, 768 b2 116.9 vs 122.4 s: replay saves ~nothing on this GPU-bound UNet and the capture costs ~5 s once.)
Replay contract VERIFIED (Lore, local.16, KeepDrains): 0 of 36864 values differ bitwise (capture run vs eager A, replay A, replay B vs eager B, A again;
eager A vs B differ in all). SpawnGen stays eager (no gain); capture is opt-in there (?unetcapture=1, ?unetreplaycheck=1 for future locals).
OPEN: whether a capture WITHOUT KeepDrains should be refused / warned above some pinned-bytes size in the browser (it costs ~3x there at this size).

local.17 on the 2060 (Lore): Chrome warm call 1435 ms (local.16 1453); Conv2DImplicitGemm 647 ms (654: the hoist + prefetch gave ~1% there, 10-13% on CUDA's
portable path), the rest within noise. CUDA whole run 72 s (local.16 75 s), clean. The pinned-capture warning fires: 9959 MiB pinned without KeepDrains.
So the browser conv's limit is not index math or load latency: next candidates are the 4x4 micro-tile's shared-memory traffic per FMA (8 shared loads for
16 FMAs) -> an 8x4 / 8x8 micro-tile, and vectorised shared loads; measure each on the 2060 (Lore's ?unetprofile=1) before keeping it.

local.18 on the 2060 (Lore, Chrome, ?unetprofile=1, 768 b1): GPU 1278 ms (local.17 1435). Conv 483 ms (647): Conv2DImplicitGemmLargeImpl 243 ms over 51
convs, the 64x64 kernel 240 ms over the 47 low-res convs below the 64-tile cutoff. CrossD40 310, FusedRegBlockedLinearActivation 250, RegBlocked 83 unchanged.
Whole run 156 s (171). Next: the low-res convs (Lore A/B of LargeTileMinGroups 0 / 16 first, then split-K for the portable kernel), then D40 attention.
D40 attention idea (portable TiledAttention, gen_tiled_attention.py): its shuffle shape is global (ATT_CFG "8,4,...": 8 lanes share a query, 4 queries a
thread), so at D = 40 a lane owns 5 dims: 5 FMAs a key per query against 3 shuffle steps. A per-width shape (D40: 4 lanes x 4 queries = 10 dims a lane, 2
shuffles) halves the shuffle cost per FMA. Only the 2060's Chrome profile can judge it (the 4070 under-reports browser kernel gains).

local.19 on the 2060 (Lore, Chrome): GPU 1201 ms a 768 b1 call (local.18 + 16: 1238). CrossD40 276 ms (310) with 4 lanes x 2 queries; conv 443 (all large);
FusedRegBlockedLinearActivation 249 (next: the same 128x128 / 8x8 change, tools/gen_linear_large.py), RegBlocked 80. Whole 768 b2 run 147 s; pictures clean.

local.20 on the 2060 (Lore, Chrome): GPU 1072 ms a 768 b1 call. Fused linear 249 -> 122 ms (128x128 / 8x8); conv 447, CrossD40 267, RegBlocked (MatMul) 81
(next: the same change), CrossD80 38, CrossD160 19. Whole 768 b2 run 143 s (local.11 176 s). The linear halved where the conv gained ~25%: conv headroom likely.
Conv headroom hypothesis (unmeasured): the implicit-GEMM conv's B tile is an im2col gather, so a 3x3 conv reads every input value from global memory 9 times
(once a tap); the linear's B reads each weight once. A direct-conv tile (each group stages an input patch, its pixel block plus a 1-pixel halo, for a few input
channels in shared memory and forms the 9 taps from it) cuts the global reads ~6x for 3x3. Check first: the large conv kernel's rate against the large linear's on
the same card (CUDA bench: conv 256->256 768^2 88 ms = 7.9 TFLOP/s on the 4070); if the linear runs much faster per flop, the gather is the limit.
CHECKED (run 37, Bench_LargeConv_VsLargeLinear_SameGemm, RTX 4070, the same GEMM on both 128x128 kernels): WebGPU conv/linear 2.22x at 320 96^2 (0.66 vs 1.47
TFLOP/s), 1.58x at 640 48^2, 1.79x at 1280 24^2; CUDA 1.28-1.30x. So in the browser the gather costs up to half the conv's time: the shared-memory input patch
is the lever (target: the linear's rate, i.e. the 2060's conv 446 ms toward ~250).
local.21 on the 2060 (Lore): call 1036 ms; MatMul 81 -> 52 ms (41 large + 11 small); conv 446 = 43% of the call; whole 768 b2 run 138 s.

## Where the remaining gap to PyTorch fp16 comes from (12-08, measured basis)

PyTorch fp16 runs ONE fp16 MMA per product at fp16 accuracy (~11 bits). Our tensor-core paths run THREE (hi hi + lo hi + hi lo) to keep fp32 accuracy
(~22 bits; TJ's rule: speed never by reducing quality), and stream fp32 activations (twice fp16's bytes). So on the same tensor cores the arithmetic
floor of the fp32-accurate path is ~3x PyTorch fp16's, before any kernel inefficiency: 0.065 s x 3 ~ 0.2 s a b1 call against our 0.32 s. The measured
remainder (0.32 vs ~0.2) is kernel efficiency: the conv GEMM at 6-12 useful TFLOP/s (run 25 / 26), the attention's per-head setup (run 27). Against
PyTorch's fp32 (TF32 convs, 10-bit mantissa: below our accuracy) 0.223 s we are 1.4x.

## 12-09: why the conv trails the linear on the same tile (FLOPs, registers, SASS)

FLOPs a 768 b1 UNet call (tools: scratchpad sd15_flops.py, diffusers SD 1.5 architecture at 96^2 latent): 3x3 conv 901 GFLOP, 1x1 shortcut 41, linear
(attention projections + GEGLU FF) 579, attention 628 (self D40 544, D80 68, D160 9). On the 2060's Chrome (5.8.61 profile): conv ~440 ms = ~2.1 TFLOP/s,
linear + MatMul ~174 ms = ~3.3, CrossD40 ~266 ms = ~2.0. So the conv runs ~1.6x under the linear on the same 128x128 / 8x8 structure; ConvVsLinear
(run 53) shows the same gap everywhere (CUDA 1.35x, 4070 WebGPU 1.3-1.48x), so it is the kernel, not WebGPU.
Not occupancy: ptxas -v (harness `ptx SpawnDev.ILGPU.ML.Conv2DKernel <method> <out>`; sm_75 target): conv 122 registers, 3x3 form 119, linear 117 (all
<= 128: 2 groups of 256 an SM). Both inner loops are 64 FFMA + 4 LDS.128 a k. The difference is the B gather: SASS IMAD 530 / other int 605 (conv) vs
168 / 526 (linear); per k-tile each of the 8 B loads decodes (ic, ky, kx), bounds-checks 4 ways and builds a 3-term address.
3x3 form (70322238, UseLarge3x3Kernel default on; constant divisors, same bits): -11% int instructions; run 53 (4070): CUDA ~5%, OpenCL 18-20%, WebGPU
neutral. Lore's 2060 A/B of it (5.8.63-local.1) requested 12-09: if 11% less decode moves the 2060, the decode is its limit and the NEXT step is a
k order of (tap, ic) instead of (ic, tap): a 16-k tile then shares one (ky, kx) when inC % 16 == 0 (every SD conv), so the bounds check + spatial
offset become once a tile and each load is base + ic * inH * inW. Costs: a different sum order (the 64x64 kernel must take the same order to stay
bit-identical; fp32 accuracy unchanged) and A reads at stride 9 (or a one-time [oc][tap][ic] weight copy: memory). If the 2060 is neutral, the decode
is not its limit either (as local.17's hoist found at 4x4) and the conv lever is elsewhere (gather coalescing: each input value is read 9 times at +-1
offsets).

Tap-major experiment built (7459a93e, Conv2DKernel.UseLarge3x3TapMajor, default off; inC % 16 == 0): run 56 (4070) WebGPU 320 96^2 4.44 -> 3.47 ms,
1280 24^2 6.44 -> 4.59, 640 48^2 same; CUDA ~same; OpenCL 4-14% slower than the 3x3 form; rel diff ~3e-6 (another sum order). Lore A/B asked on
5.8.63-local.3. If the 2060 likes it: the 64x64 kernel takes the same order (bit-identity between the tiles), then default on for WebGPU.

## 12-09: register-blocked D40 attention (TiledAttention.CrossD40Rb / SelfD40Rb, e3003310)

Why: the D40 shuffle kernel (4 lanes x 2 queries) issues ~40 FMAs a key a thread against ~20 scalar shared loads + 4 shuffles + 2 exps (each of a query's
4 lanes recomputes the exp): ~1.7 FMAs a shared / shuffle op, under the ~2 Turing needs to be FMA-bound (an SM issues 2 warp FMAs a clock, 1 shared /
shuffle). The new form: 128 queries a group (the same grid), 32-key tiles; a thread owns 4 queries x 4 keys of the scores (one 16-byte Q read + one
16-byte K read a d for 16 FMAs; Q scaled and transposed in shared memory once a group, K transposed a tile) and 4 queries x 5 dims of the output (dims
ct + 8 t: conflict-free V reads); the 8 lanes of a row group share the max (3 xor-shuffles a query) and pass probabilities by broadcast shuffles (4 a key)
for P V; one exp a score. ~3.5 FMAs a shared / shuffle op. 30 KB of shared memory (Q 20 + K 5 + V 5): taken where MaxSharedMemoryPerGroup >= 30720 and
the backend shuffles (ILGPU requests the adapter's limit: 32 KB on desktop Chrome); else the D40 shuffle / Smem kernels. DiTKernels.UseRegisterBlockedD40
(default on; TRELLIS2_RB40=0) with its own kernel slots so a same-session flip takes effect.
Gate: Trellis2_FlashAttentionD40_RegisterBlocked_MatchesReference (float64 oracle, Nq 300 / Nk 333 / 3 heads, self + cross, must have run where
expected; tensor cores off so CUDA gates it) + the existing flash / fused-route oracles: runs 54-55 green. 9216 tokens x 8 heads self (109 GFLOP):
4070 WebGPU 21.0 -> 17.1 ms (1.23x: 5.2 -> 6.4 TFLOP/s), CUDA portable 33.7 -> 18.1 ms (1.86x). The 2060 Chrome verdict: Lore, 5.8.63-local.2 (asked
12-09, with the 3x3 conv A/B).

RESULT (Lore, 12-10, Chrome on the RTX 2060, ?unetprofile=1, SD 1.5 768 b1, one warm call a page, 5.8.63-local.3):
| page | switches | call ms | CrossD40 | conv | KSampler (20 steps) |
|---|---|---|---|---|---|
| A | Rb40 off, 3x3 off, tap off | 998.7 | 262.9 | 428.1 | 95.2 s |
| B | Rb40 on | 938.4 (-6%) | 203.1 (-23%) | 430.6 | 87.8 s |
| C | Rb40 + 3x3 (the defaults) | 919.7 | 203.9 | 408.7 (-5%) | 88.2 s |
| D | + tap-major | 928.3 | | 415.6 (+1.7% vs C) | 88.8 s |
Tap-major per grid (B -> C / B -> D): wins at wg 20 (81.4 / 77.4) and 216 (98.1 / 96.9), loses at 50, 90 and the singles: net +1.7%, stays OFF
(experiment kept, opt-in). Defaults as shipped: register-blocked D40 on, 3x3 form on. The 2060's call: 998.7 -> 919.7 ms (-8%), whole run 95.2 -> 88.2 s.

SHIPPED 5.8.63 (12-10, 622cfc77). Lore, SpawnGen on 5.8.63, RTX 2060, SD 1.5 768 b2: Chrome KSampler 83.0 s (5.8.62 ~86-88), CUDA 69 s; both
Chrome pictures clean (same compositions as every earlier run); all SpawnGen test projects green; SpawnGen main 8eb8e40 deploying with it.

## 12-11: 5.8.64 on the 2060 (Lore, Chrome, ?unetprofile=1, SD 1.5 768 b1, one call 922.0 ms GPU)

| kernel | ms | count | rate (GFLOP from the 12-09 FLOP count) |
|---|---|---|---|
| Conv2DImplicitGemmLarge3x3 | 367.3 | 52 | ~2.45 TFLOP/s (900 GFLOP incl. the large 3x3s) |
| CrossD40Rb | 206.2 | 80 | ~2.6 TFLOP/s (544 GFLOP) |
| FusedRegBlockedLargeLinearActivation + RegBlockedLarge | 152.5 | 125 | ~3.8 TFLOP/s (579 GFLOP) |
| Conv2DImplicitGemmLarge (1x1 + small) | 42.0 | 46 | |
| CrossD80 / CrossD160 | 36.9 / 17.9 | 80 / 96 | |
| the rest (Transpose 16.4, LayerNorm 11.4, Slice 9.5, Mul 9.1, norms, ...) | ~100 | | |

Real run (no profiler): 20 steps dpmpp_2m cfg 7 at 768: KSampler 44.1 s (~1.1 s a UNet call incl. CFG batch), whole run 69.8 s, worst page block 1.7 s.
Every heavy kernel sits at 40-60% of the 2060's ~6.5 TFLOP/s fp32. The conv is still ~1.55x under the linear on the same tile family (staged patch and
tap-major were neutral / worse on Turing, constant divisors -5%). Candidates next: (1) the conv's B gather: the one structural difference left vs the
linear (misaligned +-1 / +-row loads, 9 reads of each input value from L2); (2) D40 at ~2.6 TFLOP/s: 4 queries x 4 keys a thread with the 30 KB of
Q/K/V; a 32 KB budget does not allow larger Q tiles, so more reuse needs Q in registers across a key loop (8 queries x 40 dims = 320 regs: no) or fp16
storage (a precision cut: no). (3) the ~100 ms of small ops (Transpose 184x, Scale 369x, Mul 111x): fusion into neighbours.

## 12-11: attention all heads in one dispatch (fcafc7f5, DiTKernels.TiledAllHeads)

Lore's eager timestamps showed the ONNX attention route running the portable kernels a dispatch a head: a 96^2 D40 head 72 groups (2.4 waves on 30 SMs), 48^2 18,
24^2 5. All heads (the token-major pack the tensor-core width kernels use): 576 / 144 / 40 groups, bitwise the same. A/B on the 2060 (Chrome, ?unetprofile=1,
alternating page loads): D40 204.5 -> 170.2 ms (-17%), D80 36.9 -> 24.3 (-34%), D160 18.2 -> 4.5 (-75%); the call 922.7 -> 869.6 ms (-5.8%, ~2.1 s a 20-step run).
Next: split-K for the large conv where its grid cannot fill the GPU (the 12^2 convs: 20 groups, ~1 TFLOP/s, ~75 ms a call).

## 12-11: split-K for the 12^2 convs (c2a97ffe) and the wall-clock wall

A/B on the 2060 (Lore, Chrome, ?unetprofile=1, separate loads): call 869.7 -> 838.5 ms GPU (-31 ms, -3.6%); the 16 split 3x3 dispatches 49.5 ms vs ~81 unsplit.
Pictures off vs on: max diff 1 (8-bit), 583 of 589,824 pixels (0.1%). BUT the unprofiled 20-step KSampler is 41.18 s off vs 41.14 s on: no wall gain. A call is ~1.03 s
wall vs ~0.85 s GPU: ~170 ms a call is NOT GPU and now decides. Suspect: per-dispatch host cost (1,400-2,400 WebGPU dispatches a call, each a .NET -> JS
interop with its bind group / uniform write) not overlapping the GPU. Asked Lore for a CDP CPU profile of a warm KSampler + per-call wall vs GPU (?unetts).
CORRECTION (Lore, ?unetwall=1, 40 calls, eager): steady calls ARE GPU-bound (host queuing 170-205 ms overlaps the GPU; split-K off 885.9 / 882.9 ms a call, on
853.8 / 852.5: the -31 ms is fully in the wall clock). The ~170 ms "gap" was the FIRST call averaged in: 6.6 s (off) / 7.6 s (on) even with a warm shader store
(host 1.7-1.9 s, GPU wait 5.8-6.0 s): pipeline creation on first use. Split-K's two new kernels add ~1 s there, eating most of its 39 x 31 ms. Capture/replay: same
steady calls, a slower first (11.5 s). LEVER: precreate pipelines async (createComputePipelineAsync) before the first call: asked Data whether PersistentShaderCache
can do it for every imported entry; else ML's session warm-up drives it.

## 12-11: cold start in the browser (page yields 86afa685, pipeline warm-up 53be7dc9)

Page yields (GraphExecutor.BrowserYieldMs 200), Lore, cold visit (store cleared): CLIP's first run one 4.8-5.1 s page block -> 2.15 s; the UNet's first call one
8.2-8.5 s block -> 2.26 / 1.04 / 1.58 / 1.51 s. Worst 2.26 s (under the 5 s line and the hive's 6 s heartbeat). The pieces left are single kernels' synchronous
IL -> WGSL generation (ILGPU: compile off the page thread or yield inside codegen; asked Data). Warm (next page load): UNet first call 7.8 s (run 1.8 + read 6.0),
KSampler 41.4 s: the ~6 s read is pipeline creation, which the warm-up (PrecompileStoredShadersAsync) targets: Lore's A/B pending.

## 12-11: the first UNet call's ~5.5 s GPU wait: pipelines built inside the queue (3b654760, dde56692)

Lore's Chrome trace of call 1 (warm store, pipelines prebuilt): ~5.5 s in nine GPU-process HandleDawnCommands batches (130-1,026 ms; call 2: max 22 ms), one per heavy
kernel. Cause (Data): explicitly grouped kernels loaded without a KernelSpecialization compile @workgroup_size(64); every 256-thread dispatch patched the WGSL into
text nobody prebuilt, so its pipeline (Tint -> HLSL -> DXC) was built inside the queue, and stored / prebuilt / precompiled shaders were never used. Fix: every
heavy explicitly grouped load specialized at 256; build-time precompile with GroupSize = 256 (SpawnDev.ILGPU 5.4.72-local.4, Embedded in ML's DLLs).
MEASURED (Lore, 2060 Chrome, warm store, new pages, 5.8.65-local.5): UNet call 1 7.2-7.5 s -> 2.2 s (read 5.2-5.6 -> 0.5 s); CLIP first run ~4.5 -> 0.9 s; KSampler
40.0-40.8 -> 35.9 s (-11%); worst page block 1.75 s. Left in call 1: the host's first-time run (~1.7 s vs ~0.25 steady: bind groups / first lookups).
Cold visit (cache key changed once): CLIP 8.8 s, UNet#1 10.8 s; the build-time precompiled shaders (dde56692) remove most of that generation.
Call 1's remaining host time (Lore, CPU profile + WebGPU counters, interpreted Release publish): run 1,776 ms vs call 2's 266. 45% of samples in the Mono
interpreter loop, plus jiterpreter trace compiles; first-time work: 501 createBuffer (call 2: 11), 696 copies, 1,295 bind groups, the weight-prep dispatches.
No single WebGPU API dominates. The live site is AOT: Lore re-measures call 1 on an AOT publish before any change here. Side finding (Data, low priority):
steady-state createBindGroup varies 715 / 119 / 912 for identical calls 2-4 (a bind-group cache that misses).
AOT (the Pages build, Lore, 3 new pages, warm store): call 1 run 606-631 + read ~710 = 1.33 s; call 2 run ~122 + read ~712 = 0.84 s; KSampler 34.1-34.3 s
(interpreted 35.9); CLIP first run ~0.7 s; no long tasks during KSampler. Call 1 = call 2 + ~0.5 s of first-time GPU setup: the host side is DONE. From here the
total is the steady GPU time (~0.84 s a call): kernel work.

## 12-11: Winograd F(2x2, 3x3) for the 3x3 convs (the conv is 40% of the steady call, ~367 ms on the 2060)

ACCURACY FIRST (scratchpad winograd_acc.py / winograd_acc2.py, numpy, fp64 reference, our direct conv emulated exactly: sequential fma over k = (ic, tap)):
Winograd fp32 (U = G g G^T, V = B^T d B, M = sum_c U V sequential fma, Y = A^T M A) has 0.30-0.55x the direct conv's MAX error and 0.37-0.64x its RMS
error on every data tried (normal, offset 3 + 0.1n, SiLU, Student-t df 2, smooth image; C 64-1280). The sum per output runs over C terms, not 9C. So it is
an accuracy GAIN, not a cut (F(2x2,3x3) only: F(4x4,3x3)'s larger coefficients are not this).
MEMORY: SD 1.5's 3x3 conv weights ~541M params (2.16 GB fp32); a stored U (16/9) would add ~1.7 GB: not on a 6 GB 2060. So U is transformed per call into a
scratch (largest 1280 x 2560 x 16 = 210 MB; ~18 ms traffic a call over the UNet), then fusing the weight transform into the GEMM's A load is the follow-up.
SHAPE: (1) weight transform -> U[16][O][C]; (2) input transform -> V[16][C][T] (T = batch x tiles); (3) 16 batched GEMMs M[16][O][T] = U V on the 128x128
large matmul (~3.8 TFLOP/s on the 2060 vs the conv's 2.45); (4) output transform + bias + activation. Estimate: 900 GFLOP -> 400 GFLOP a call, conv
367 -> ~135 ms (-230 ms of ~840, ~27%). The 12^2 convs gain occupancy too (16 component GEMMs: 160 groups, not 20).
Gate: an fp64 CPU reference test where Winograd's error must be <= the direct conv's (SD shapes, odd sizes, batch 2, bias + ReLU), then Lore's 2060 A/B.
RUN 88 (RTX 4070, 16/0): Conv_Winograd3x3_AtLeastAsAccurateAsDirect green on WebGPU / CUDA / OpenCL (max and RMS error vs fp64 <= direct's). Bench (direct large
conv vs Winograd, SD shapes, one dispatch chain each): WebGPU 320^2@96 4.42 -> 2.60 ms (1.70x), 640@48 9.59 -> 3.22 (2.98x), 1280@24 6.71 -> 2.69 (2.49x);
CUDA portable 2.35 / 2.11 / 2.48x; OpenCL 1.88 / 1.72 / 2.05x. Winograd vs direct 2.4-4.2e-6 relative. Default ON in the browser; desktop off for now.
MEASURED on the 2060 (Lore, 5.8.65-local.6 + ILGPU 5.4.72, AOT, Chrome, SD 1.5 768 b1): unetprofile 839.6 -> 684.2 ms GPU (-18.5%; the 3x3 convs ~342 -> ~187 ms,
1.8x: batched GEMM 147.3, weight transform 21.8, input 7.1, output 5.2); steady calls 841-845 -> 684-695 ms; KSampler 39.2-39.4 -> 33.4-33.6 s (-5.8 s, both arms
carrying the first-call regression below); pictures max 1 (8-bit) on 0.6% of pixels, each arm deterministic. No OOM (12 GB card). BUT the VAE decode 4.6 -> 10.2 s:
one-piece scratch per larger VAE conv (128ch@768^2 = 1.2 GB) with every old one retired until Dispose. Fixed (uncommitted, run 89 pending): 256 MB cap, tiles
in chunks (bitwise = one piece), geometric growth (COMMITTED after run 90). 12^2 (run 89, RTX 4070): Winograd 2.62x the direct conv on WebGPU, 2.49x CUDA, 1.95x
OpenCL: small N does not hurt it much. Next lever after that: fuse the weight transform (21.8 ms a call) into the GEMM's A load, or keep U when memory allows.
REGRESSION in ILGPU 5.4.72 (not ML): the store never records embedded-shader hits and the warm-up skips embedded shaders, so the GroupSize = 256 heavy kernels'
pipelines are built in the queue again (UNet call 1 read 5.7-6.0 s, CLIP 4.0-4.3 s). Data fixes it in 5.4.73 (used embedded shaders recorded source-free and
prebuilt next visit). ML 5.8.65 waits for it.

## 12-12: the VAE decoder (Lore, 2060 Chrome, AOT)

local.7 (Winograd, ILGPU 5.4.73): first-call stall gone (call 1 1.17-1.20 s), KSampler 28.1 s (34.2 off). VAE profile (?vaets=1): Winograd wins 683 ms GPU, but
one FusedAttentionPerQueryRegisterF32Impl dispatch (the mid-block self-attention, 9,216 tokens, one 512-wide head) was 1,358 ms = 54% of the decode's GPU time.
Memory (GPU counters, 12 GB card): the VAE's pool holds ~6 GB at 768^2 and never shrinks (a once-a-prompt model never reaches planned reuse), so the card ran at
11.8 GB from the first decode on, in both modes. Fixes (1afc57b6, 4110e15c): Kernels.GemmAttention (plain attention at widths % 64 as blocked GEMMs), Winograd
64 MB chunks + a 256 MB weight cap, ReleaseWorkingMemory (session AND executor) frees the conv scratch; SpawnGen calls Vae.Executor.ReleaseWorkingMemory()
after each decode.
local.9 (+ ILGPU 5.4.74-local.1): VAE GPU 2,506 -> 1,214 ms (attention 1,358 -> 56 ms: RegBlockedLarge 49.2 + softmax 6.6); decode node 4.2 s (timestamps on),
2.7 s for a second decode; KSampler 28.1 s. Data's deferred pipeline builds (5.4.74, true first visit, every Chrome GPU cache deleted): UNet call 1 7.55 ->
3.62 s, KSampler 34.5 -> 30.6 s; warm visit no regression. Memory: RESOLVED, no leak. "Card stays full after the release" was a sampling artifact (Lore: the
after-node samples landed inside the next node's peak); at ~1.5 s cadence the card returns to ~3.7 GB within 0.5-1.5 s of each ReleaseWorkingMemory, Winograd on
or off, and ILGPU's AllocatedDeviceBytes (4.4-5.0 GB after) was right throughout. Open (later): the decode's PEAK is ~11.7 GB on a 12 GB card in every build
(5.8.64 too), the VAE's 768^2 working set: an 8 GB card needs VAE tiling. Re-gate run 94 green (8380/0/809).
CLIP's cold first run (~5.4 s, a TRUE first visit only): ~4.6 s of Dawn worker pipeline compiles (Lore's trace; 0.85 s of IL->WGSL): Chrome's disk cache covers
later visits; nothing for ML.

## 12-12: 5.8.65 live (SpawnGen, Lore: 20 steps 28.05 s, call 1 1.17 s); the next lever

Full ?unetprofile (live, AOT, 2060), one call 682 ms GPU: CrossD40Rb 170.2/20, RegBlockedLargeBatched (Winograd GEMM) 148.4/55, FusedRegBlockedLargeLinear
112.8/61, RegBlockedLarge 39.7/64, Conv2DImplicitGemmLarge (1x1) 37.5/41, CrossD80 24.2/10, WinogradWeightTransform 22.3/49, Transpose 16.8/184, LayerNorm 11.2/48,
Slice 9.5/34, InstanceNorm 8.2/61, Mul 8.1/111, WinogradInput 7.1/55, BroadcastMul 6.7/119, AddInPlace 5.9/86, WinogradOutput 5.5/55, ... (small ops ~52 ms in ~1,200
dispatches).
- Winograd weight-transform cache: REJECTED for memory (16/9 of the 3x3 weights, ~1.7 GB more, beside a 11.7 GB VAE peak on a 12 GB card); the transform is
  bandwidth-bound (~6 GB a call).
- Winograd GEMM small-N tile (64x64 batched kernel for 24^2 / 12^2's 144 / 36 tiles): MEASURED NO WIN (run 96, RTX 4070): WebGPU 128 vs 64 tile 2.75 / 2.65 ms at
  96^2, 2.58 / 2.98 at 48^2, 2.90 / 3.48 at 24^2, 2.55 / 2.95 at 12^2 (CUDA, OpenCL: 64 slower or equal). The columns wasted at small N are not the limit.
  Reverted (no dead switch). Next: the small ops (fusion), or the 2060-specific GEMM rate.

## 12-12: the small ops (CUDA sdops profile, b1, 96^2; scratchpad sdops/sdops.cs) and the plan for the attention transposes

Where the ~1,200 small dispatches come from: (1) attention head split / merge: per module Q = Reshape(to_q, [B,-1,H,D]) -> Transpose(0,2,1,3) -> Mul(d^-1/4),
K = Reshape -> Transpose(0,2,3,1) (FuseAttention rewrites it to 0,2,1,3) -> Mul(d^-1/4), V = Reshape -> Transpose(0,2,1,3), out = Transpose(0,2,1,3) -> Reshape
[B,S,C] -> Cast -> to_out: 4 transposes x 32 modules (Transpose 16.8 ms / 184 on the 2060), then DiTKernels' all-heads path repacks head-major to token-major
(TmScale 2.3, TmPack 2.4, TmUnpack 2.1 ms); (2) GEGLU (ff/net.0: two Slices with SHAPE-DERIVED bounds (torch chunk), erf-Gelu, Mul): Slice 9.5 + GELU 3.3 ms;
(3) SiLU = Sigmoid + Mul (47): DONE (e505f4ac, FuseSiLU, bit-identical); (4) per-attention scalar shape math (Sqrt x3, Div, Cast): < 2 ms.
PLAN (attention transposes, ~21 ms a call): (a) optimizer pass after FuseAttention: Q's Reshape -> Transpose -> Mul(s) becomes Mul(Xq, s) on [B,S,C] (a scalar Mul is
layout-free), the same for K, V's Reshape -> Transpose becomes Xv, the output Transpose -> Reshape is dropped; the node gets seq_major_q / seq_major_kv /
seq_major_out and n_heads (the Reshape's constant H); single consumers only. (b) DiTKernels.TryAttentionTokenMajor: the tiled kernel already runs token-major
(q stride H*D, kv one buffer stride 2HD): q passed as is when scale = the default (else one scaled copy), K | V interleaved by one copy (as TmPack), the output
written token-major (no unpack); batch B > 1 as a loop (tokens of one image only). (c) Later: fuse to_k / to_v into one [C, 2C] linear whose output IS the
interleaved K | V (no copy, one GEMM). Gate: a hand-built ONNX fixture of the diffusers attention (both scale forms, B = 2, cross-shaped) vs onnxruntime, plus SD.
DONE (12-12, runs 98-100): the node owns its projections instead (SD's weights are external data: packed once on the GPU, cached per weight buffer),
packed QKV for self-attention (the tiled Self kernel reads q and k | v from one view), q + packed KV for cross; liveness-checked removal of torch's Shape ->
scale / reshape-shape arithmetic. SD 1.5 UNet (CUDA sdops, b1, 96^2): 32 modules fused, 1,024 -> 689 nodes, Transposes 160 -> 32, one call 0.36 -> 0.28 s on
the 4070. Browser (2060) measurement: next local to Lore.
MEASURED (Lore, 2060 Chrome AOT, 5.8.66-local.1 = packed attention + SiLU on ILGPU 5.4.74, vs live 5.8.65): one call 681.9 -> 649.9 ms GPU (-4.7%), passes
2,158 -> 1,246 (-43%); Transpose 16.8 -> 7.6 ms (184 -> 56), TmPack / TmScale / TmUnpack gone, Sigmoid gone (SiLU 2.4 ms / 47), Scale 369 -> 113 dispatches;
steady call 683 -> 655 ms; KSampler 28.10 -> 27.47 s; pictures max 1 (8-bit) on 0.07% of pixels. First call 1.30 -> ~1.78 s (host-side run +0.4 s): split pending
(deferral on 5.4.74 vs the first-call weight packing). The first AOT publish failed to boot: a stale AOT object in the worktree's obj (clean publish boots).
SPLIT (Lore): deferral costs ~0.15 s of a warm call 1 (3 pipelines nothing prebuilt; Data's 5.4.75 records dispatched group sizes so the warm-up prebuilds them);
the rest was FuseAttentionPackedProjections' O(n^2) node scans inside call 1 (SD compiles at the first run: dynamic shapes): fixed with a consumer index
(CUDA first call 7.86 -> 6.12 s, below 5.8.65's 6.45). GEGLU fused too (FuseGeGLU, 16 in SD; Slices 34 -> 2): SD UNet 1,024 -> 641 nodes.
MEASURED local.2 (Lore, 2060 Chrome, CLEAN AOT, + ILGPU 5.4.75-local.1 group-size store): one call 636.7 ms GPU (live 5.8.65: 682), steady 643-647 ms (683),
KSampler 26.5-26.7 s (28.10: -5.5%), call 1 1.18-1.35 s (1.30; local.1's +0.4 s gone), CLIP first run ~0.4 s (0.64), deferredPipelines 0 on a warm visit (Data's
5.4.75 closes it), Slice 9.5 -> 0.01 ms, GeGLU 4.4 ms (was GELU 3.3 + Slices 9.5 + Mul), pictures max 1 (8-bit) on 0.07% of pixels.

## Hardware reach (12-08, Lore's RTX 2060 = Turing sm_75)

Every tensor-core path we have (MmaGemm, MmaAttention, its exact form) gates on CudaCaps.TensorCores = sm_80: they emit mma m16n8k16 (bf16, or f16
for the exact form), which needs sm_80. On sm_75 none of them run. Turing has mma.sync m16n8k8 with f16 inputs and f32 accumulate (no bf16, no TF32),
and one k16 step is two k8 steps, so the SD-width attention is generated in the fp16 exact form (hi / lo halves) with a k8 variant for sm_75 and k16
for sm_80+. Chrome WebGPU on the 2060 (D3D12): shader-f16, subgroups, timestamp-query; NO chromium-experimental-subgroup-matrix, so the browser has
no tensor-core route there: its gains come from the portable kernels (shader-f16 storage / arithmetic where exact enough, subgroup reductions).

## 12-14: small ops after the 5.8.66 fusions (CUDA sdops, ML 5.8.67)

SD 1.5 a420 UNet, 768 (latent 96) batch 1, RTX 4070 CUDA, per-op synced: 0.28 s a call, 641 nodes (was 1,024 before 5.8.66). Fusions: packed attention
32, SiLU 47, GeGLU 16. By output name: Conv 132 ms (47%), FusedAttention (named "Reshape") 69 ms (25%), FusedLinear (named "Add") 65 ms (23%); the
genuine small ops are Mul 64 x 3.9 ms (the SiLU / GeGLU outputs' names), Transpose 32 x 2.0, Div 54 x 1.2, Cast 34 x 0.8, Concat 14 x 0.9, Slice 0.0:
~10 ms, under 4% of the call. The small-op lever (candidate (3) above) is spent on CUDA; whatever the browser still shows there is per-dispatch
overhead to read from Lore's next 2060 ?unetprofile, not graph shape. The levers left are the conv (47%) and attention (25%: self D40 on the 2060).

## 12-14: the live 5.8.67 profile on the 2060 (Lore, Chrome D3D12, AOT, warm, SD 1.5 768 b1, one eager call with timestamps)

1003 dispatches, 638 ms GPU; the captured warm call's wall ~655 ms (submit ~60, wait ~595): per-dispatch overhead is NOT a lever. Cold call 1: 1360 ms.
Raw: _DevComms/2026-12-14-0645-Lore-TO-Tuvok-sd15-768-unet-profile-live-5.8.67.txt.

| group | ms | dispatches |
|---|---|---|
| attention: SelfD40Rb (grid 224 x g256, mean 11.3 ms) / SelfD80 / SelfD160 / CrossD40Rb | 169.9 / 23.6 / 4.1 / 2.1 = 199.7 | 15 / 5 / ... |
| Winograd GEMM (RegBlockedLargeBatchedImpl) | 149.3 | 55 |
| linear: FusedRegBlockedLargeLinearActivation / RegBlockedLargeImpl | 112.3 / 37.7 = 152.4 | 61 / 38 |
| conv implicit GEMM + split-K | 48.1 | 52 |
| Winograd transforms (weight transform 21.6 a call: per call by design, the cache cost +1.7 GB) | 34.0 | 159 |
| small ops (LayerNorm 10.9, InstanceNormMeanVar 8.0, Transpose 7.8, AddInPlace 6.0, GeGLU 4.5, GroupNormApply 4.3, ...) | ~54.5 | ~583 |

Order: SelfD40Rb (27% of the call) first, then the Winograd GEMM; the weight transform only with a memory answer (cache fp32 U = +1.7 GB was
rejected; a per-model cache bounded by free memory, or transforming in the GEMM's B load, are the options).

## 12-14: SelfD40Rb, where the time goes (op counts from gen_tiled_attention.py kernel_rb40), and the next design

Per thread, per 32-key tile (RB_Q 128 queries x RB_K 32 keys a group, 256 threads, a thread 4 queries x 4 keys of S and 4 queries x 5 dims of O):
- S = Q K^T: 4 x 4 x 40 = 640 FMAs from 40 x 2 float4 shared loads: ~8 FMAs a memory op. Not the limit.
- softmax: 4 x (3 xor-shuffles + 4 exps + a correction exp).
- P V: for each of the 32 keys 4 broadcast shuffles (one per query) + 5 scalar V loads for 20 FMAs: 640 FMAs against 288 shuffle / load ops,
  ~2.2 FMAs an op. THIS is what holds the kernel near ~2.6 TFLOP/s on the 2060.
Candidate (to A/B on Lore's 2060, the only judge): P through shared memory instead of shuffles, V stored transposed [d][key] so a thread reads 4 keys
of one dim as a float4 (dims ct + 8 t stay conflict-free): per 4 keys 4 P float4 + 5 V float4 for 80 FMAs (~8.9 an op, 4x today's ratio). Cost: P is
RB_Q x RB_K floats (16 KB at 128 x 32), which does not fit beside Q (20 KB) + K + V (10 KB) in the 32 KB the WebGPU adapters give. Options to make room:
(a) RB_K 16 (P 8 KB, K / V 2.5 KB each: 33 KB, still 1 KB over; with Q 120 queries it fits), (b) RB_Q 64 with 128-thread groups (Q 10 KB + P 8 KB +
K / V 10 KB = 28 KB; occupancy halves per group, so 4 groups an SM), (c) keep P in the S registers and stage only one query row group's P at a time
(more barriers). Gate: Trellis2_FlashAttentionD40_RegisterBlocked_MatchesReference (float64 oracle) + bitwise-free (fp32, order changes the sum)
1e-5 vs the current kernel; then Lore's ?unetprofile A/B (SelfD40Rb 170 ms today).

## 12-15: D40 attention variants and a double-buffered large GEMM, measured (Lore's RTX 2060 is the judge)

Baseline (Lore, live 1c99c11, ML 5.8.71): SD 1.5 768 warm UNet call 569 ms GPU (638 on 12-14); SelfD40Rb 141.3 ms /15 (169.9: the whole-F4 restage),
RegBlockedLargeBatched (Winograd) 128.8 /55, FusedRegBlockedLargeLinearActivation 102.5 /61, RegBlockedLarge 30.3 /38.
- SelfD40Pv (495a3ffa; P through shared memory, V transposed, 64 queries / 128 threads, 29.3 KB): 4070 CUDA 1.24x, WebGPU 1.08x, but the 2060 -19%
  (169.6 vs 140.0 ms): 2 groups x 4 warps an SM on Turing's 64 KB against Rb's 2 x 8. Judge a shared-memory layout by warps an SM at 64 KB.
- SelfD40Vt (5c564e4e; Rb's shape, V transposed only, 31.4 KB): bit-identical; 4070 CUDA 1.15x, WebGPU 1.17x; 2060 neutral (142.5 vs 140.3 ms).
  Switch DiTKernels.UseRb40Vt; default pending a BrowserStack Apple M6 A/B (Lore).
- Large GEMM double-buffered (2 x 16 KB tiles, one barrier a k tile; run 160, NOT committed, patch kept in the session scratchpad large-db-v1):
  bit-identical, but 4070 CUDA 1.01-1.02x, OpenCL 0.85-0.93x, WebGPU 0.83-0.91x. The barrier is not what holds these kernels; do not retry.
- The same 4070 runs the 9216 x 320 x 1280 large linear at 11.5 TFLOP/s on CUDA and 6.9 on WebGPU. Our WGSL is not the gap (DemoConsole
  WGSLDUMP ... grouped): RegBlockedLargeBatchedImpl's k step is 4 vec4 workgroup loads + 64 fma, no emulated 64-bit ops, 2 barriers a tile. The fused
  linear's WGSL is ~9.7k lines, all in the activation epilogue (FusedActivate inlined per output: 128 accurate Exp_0 + 64 _f32_div_rn), branched on
  a uniform, so it costs code size only. What is left sits below the WGSL (Tint's robustness clamps, D3D12 / DXC); measure there before changing ML.

## Next (open)

1. Attention is still 2.6 s of fp32 portable flash: a tensor-core path for widths 40 / 80 / 160. MmaAttention is generated by
   tools/trellis2-harness/reference/gen_mma_attention.py with HeadDim = 128 fixed (QTile 128, KTile 64, 256 threads). Scope: a width parameter in the
   generator (per-width register / shared budgets); Q.K^T's k-dimension in steps of 16 (mma m16n8k16), so 40 pads to 48 with zero q / k columns
   (exact); P.V's n-dimension in steps of 8 (40 / 80 / 160 fine); the exact split (KernelExact: fp16 hi / lo pairs) for PreciseActivations.
   CUDA only; then DiTKernels.TryAttentionHeadMajor prefers it where UsesMmaAttention(D) for the new widths. Gate: the head-major oracle test at
   40 / 80 / 160 plus the SD 1.5 profile (sdprof) before / after.
2. (12-08 scoping) What exists: the fp16-WEIGHT ONNX Conv runs Conv2DGemm.Run -> SparseKernels.ConvTaps -> MmaGemm.KernelF16Gather on CUDA sm_80
   (implicit GEMM through the tap table; it rounds the ACTIVATIONS to fp16, a precision cut that the fp16-weight exports already accepted). The DiT
   Linear has the exact-activation form: MmaGemm.KernelF16x2Dense (activations fp16 hi + lo at a power-of-two scale, two MMA passes, fp16 weights).
   For fp32 weights at fp32 accuracy the missing kernel is a GATHER form with the weights split too (hi + lo fp16, as Conv2DGemm.RunF32 splits them
   for the portable path): three MMAs a k-step (Ah Wh + Al Wh + Ah Wl, from zero, fp32 add: the exact attention's arithmetic), plus an sm_75 (m16n8k8)
   variant. Generator: gen_mma_gemm.py (kernel_split). The same kernel in dense form serves the ONNX FusedLinear (the "Add" share).
   Was: Conv and Linear at ~4.5-5.5 TFLOP/s fp32: the ONNX Conv / FusedLinear path on the tensor cores (TF32 or fp16 with an exact split, as the
   native SD VAE / DiT paths do), measured against PyTorch on the same card before and after.
3. DONE on the 4070 (table above): target = PyTorch fp16, 0.065 s a 768 call at batch 1 (we are 10.6x off). Lore's 2060: same script when useful.
