# GEMM accuracy and speed against cuBLAS on the same card (2026-11-28, Tuvok)

TJ (2026-11-28): a fix that makes us slower than ComfyUI on the same hardware at the same quality is a bad fix; it means the problem is not solved
correctly. So the yardstick is PyTorch CUDA = what ComfyUI runs on this GPU, measured on this machine (D:\Projects\venv-torchcuda, torch 2.14.1+cu126).

## Measured, RTX 4070 (tools/anima-ref/torch_gemm_compare.py, Benchmark_Gemm_VsCublas)

Speed at the DiT shapes, 4096 tokens: qkv 1536 -> 4608 / mlp-up 1536 -> 6144 / mlp-down 6144 -> 1536. Accuracy: random [M, 2048] x [2048, 2048]^T,
bf16-exact weights, relRMS from float64 (cuBLAS: M = 1024; ours: M = 256; the per-element error is the same statistic).

| path | relRMS | TFLOPS |
|---|---|---|
| cuBLAS bf16 (ComfyUI's normal GPU dtype) | 2.6e-3 | 50.1 / 53.6 / 51.9 |
| OURS tensor cores fast (MmaGemm, bf16 activations) | 1.7e-3 | 33.2 / 33.6 / 34.6 |
| cuBLAS TF32 | 2.1e-4 | 26.6 / 25.6 / 23.6 |
| cuBLAS fp32 (ComfyUI --force-fp32) | 3.1e-7 | 16.9 / 17.1 / 16.1 |
| OURS tensor cores precise (MmaGemm x2, bf16 hi + lo activations) | 2.5e-6 | 19.6 / 19.9 / 21.1 |
| OURS tiled fp32 (TiledGemm): CUDA (tensor cores off) / OpenCL / WebGPU | 8.1e-7 | 11.0-10.0 / 11.4-12.0 / 7.7-9.9 |

On Anima block 0's real cross v projection: cuBLAS fp32 1.3e-7, numpy CPU fp32 2.7e-7, ours sequential 4.9e-7 (OpenCL) / 8.6e-7 (CUDA precise).

## DONE 2026-11-28
- Gap 2 CLOSED (81520fbb): MmaGemm.KernelF16x2Dense, fp16 hi + lo at power-of-two scales (max|A|, max|W| every call; a per-buffer cache was WRONG:
  streamed / dequantised weights reuse buffers -> NaN). 2.48e-7 at 18.4-18.8 TFLOPS: better than cuBLAS fp32 (3.1e-7 at 16.1-17.1) on both axes.
  The old bf16 split was 20.8-21.0 TFLOPS: ~11% given back for 10x accuracy; recovering it is open (per-row per-k-tile scales in the kernel instead
  of the two pre-passes, unscaled in the fused add).
- NEW, small M (2c1706f9): a GEMV for M < 4 (all backends but WebGL): 9x more accurate (~9e-8) and 4-14x faster than the tiled GEMM at M = 1. This was
  the rest of Anima's error (its adaLN modulations are M = 1): Anima DiT vs ComfyUI 1.78e-5 -> 2.74e-6 (float64 reference 2.4e-6); 8 LoRA steps
  1.07e-3 -> 5.8e-4 (float64 3.8e-4). Anima forward unchanged (0.26-0.35 vs 0.29 s, noisy).
- Gap 1 PARTLY (61cc5dfc): the fast path now packs A to bf16 and runs KernelBf16PackedV6Epi (V6 + nn.Linear epilogue): bit-identical to the dense
  kernel, 37.7-38.8 TFLOPS (dense 35.3-36.8). cuBLAS bf16 50-54: still 1.37x. V6 reached 46 TFLOPS at K 4096 (Bench_TrainingGemm_TensorCores); at the
  DiT's K 1536 the per-tile prologue / epilogue and the separate pack pass weigh more. Next: a larger N tile or 4 stages at short K; the pack fused
  into the producer (LayerNormModulate / GELU writing bf16 words); then a split-K or stream-K schedule for the small grids.
  MEASURED where the 1.37x is (tools/anima-ref/torch_bf16_outdtype.py, cuBLAS bf16 at the DiT shapes, TFLOPS qkv / mlp-up / mlp-down):
  bf16 out 56.0 / 56.7 / 59.1; fp32 out (torch.mm out_dtype) 54.0 / 56.0 / 57.9: the output width costs cuBLAS 2-4%, so it is NOT our gap.
  fp32 in through a separate cast 51.9 / 37.0 / 46.0; fp32 in + out with casts 42.7 / 40.3 / 45.5: doing OUR job (fp32 activations in and out) with
  separate passes, cuBLAS lands near our 37.7-38.8. Targets, in order: (a) the V6 main loop at K 1536 (~40 TFLOPS kernel-only vs cuBLAS 54-58 with
  fp32 out); (b) the activation pack fused into its producer, so no pass converts A.
- Still open: gap 3 (TiledGemm for WebGPU / OpenCL: 1.5x slower, 2.6x less accurate than cuBLAS fp32) and the precise kernel's 11%.

## Gap 3 next step (2026-11-29, Tuvok): vectorised shared-memory reads, then spend the headroom on accuracy
Already measured and rejected in gen_tiled_gemm.py: source unrolling (KU, no gain), a k step of 16 (slower on WebGPU and OpenCL), two-level sums (7x
accuracy, -20% speed). Untried: every shared read is a scalar 32-bit load (a thread's 8 x 8 tile reads 8 A + 8 B floats a k, strided 16 apart for
broadcasts), i.e. 16 loads per 64 FMAs. The SGEMM layout cuBLAS-class kernels use gives each thread two 4-row and two 4-column CONTIGUOUS chunks
(rows 4 ty..4 ty + 3 and 64 + 4 ty..; the same for columns), read as 128-bit loads: 4 loads per 64 FMAs. If that buys >= 20% (CUDA with the tensor
cores off, OpenCL, WebGPU), turn GEMM_TWO_LEVEL on (its 64 registers were the -20%) and land at today's speed or better with 7x the accuracy.
Unknowns to measure first: whether ILGPU emits ld.shared.v4 / a WGSL vec4 workgroup load for a 16-byte struct read from shared memory (AsAligned16,
as the global loads here use), and bank conflicts of the 4-wide layout (LD padding to keep the transposed A / B stores conflict-free).
MEASURED 2026-11-29 (tools/llm-bench/gen_sgemm_vec_bench.py: the console bench + Bench_TiledGemm_VecSharedReads; dense fp32 x bf16, the DiT shapes,
same summation order so the same error):
- CUDA (tensor cores off): 10.0-10.3 -> 14.4-15.3 TFLOPS (x1.43-1.47): the float shared arrays read through a 16-byte view (ViewCast -> ld.shared.v4).
  cuBLAS fp32 is 16.1-17.1: the gap goes from 1.6x to 1.1x, and the headroom (+45%) exceeds two-level accumulation's cost (-20%).
- NVIDIA OpenCL: x0.89-0.93 (slower): the OpenCL backend does not seem to emit vector local loads for it (Data checking).
- WebGPU: blocked. The WGSL backend has no ViewCast of a workgroup array; F4-typed shared arrays instead were invalid WGSL ("invalid vector swizzle
  character") and slower on CUDA / OpenCL (0.83-0.88x / 0.73-0.78x: a divergent branch a field store). Both reported to Data: 5.4.59-local coming.
DONE on CUDA (4fe4b403): gen_tiled_gemm.py vec=True (GemmVec / GemmGatherBf16Vec / GemmGatherF16SplitVec), picked by TiledGemm.For* on CUDA.
Benchmark_Gemm_VsCublas tiled fp32 11.0 / 10.5 / 10.0 -> 16.3 / 16.4 / 14.5 TFLOPS (cuBLAS fp32 16.9 / 17.1 / 16.1), 8.1e-7; SD VAE convs
1.45-1.76x with identical output hashes. Speed at cuBLAS parity on CUDA; accuracy (8.1e-7 vs 3.1e-7) is what is left there.
TRIED with it, two-level accumulation (GEMM_TWO_LEVEL=1): CUDA 2.93e-7 (better than cuBLAS's 3.1e-7) at 13.1 / 12.6 / 12.3 TFLOPS (0.77x cuBLAS):
still the 64-register cost, so not adopted (neither form beats cuBLAS on both axes). OpenCL two-level 8.7-9.3 TFLOPS (scalar 11-12).
DONE 2026-11-30 on SpawnDev.ILGPU 5.4.59: UseVec = CUDA / OpenCL / WebGPU. Benchmark_Gemm_VsCublas tiled fp32: OpenCL 16.8 / 16.1 / 15.6 TFLOPS (cuBLAS
16.9 / 17.1 / 16.1), WebGPU 9.5 / 10.7 / 10.3 (was 7.7-9.9); 8.1e-7 both; SD VAE conv hashes = CUDA's. Gap 3 SPEED closed on CUDA + OpenCL; WebGPU ~0.6x.
NEXT: (1) WebGPU's remaining 0.6x (its own profile: dispatch / workgroup size / bounds checks).
(2) Accuracy at this speed without the 64 registers: e.g. a two-level sum only over k-tiles (fold the 8 products of a k step into the running sum
through a pairwise tree in the 8 x 8 FMA order), or splitting K across the two warps of a column pair with one shared-memory add at the end.
TRIED (gen_sgemm_vec_bench.py Gemm2L): two-level on a 128 x 64 tile, 8 x 4 a thread (c 32 + p 32 = today's 64 accumulators): rms error 2.5x lower
(8.7e-9 vs 2.3e-8 of sum |a w|) but 10.6-11.7 TFLOPS on CUDA, below two-level on 128 x 128 (12.3-13.1) and the vec kernel (14.4-15.1): the smaller
tile's extra global / shared traffic costs more than the registers saved. Not adopted.

## The three gaps (each must close WITHOUT trading speed for accuracy)
1. Fast path: 1.5x slower than cuBLAS bf16 at the same quality -> MmaGemm tuning (tile shape, cp.async multi-stage pipeline, ldmatrix, epilogue).
2. Precise path: faster than cuBLAS fp32 but 8x less accurate. The bf16 hi + lo split keeps ~16 activation bits. Fix: fp16 hi + lo at power-of-two
   scales (MmaAttention.KernelExact's trick: 3e-6 -> 6e-8 there): 22 bits, still two MMA passes (same speed), weights bf16 -> fp16 exact under a
   per-tensor power-of-two scale. Target: <= 3e-7 at >= 19 TFLOPS (better than cuBLAS fp32 on both).
3. Tiled fp32 (WebGPU, OpenCL, CPU): 1.5x slower and 2.6x less accurate than cuBLAS fp32. The two-level sum (below) fixed the accuracy (7x on Anima)
   but cost 20% (a second register set): rejected. Needs a redesign: split K across warps within the CTA (each warp's sum is K / S long, one
   shared-memory reduction at the end: no extra registers), plus the speed work cuBLAS has (double-buffered shared memory, wider loads).

## Rejected: two-level accumulation in TiledGemm (gen_tiled_gemm.py GEMM_TWO_LEVEL=1, kept as an A/B switch, default output unchanged)
Anima DiT vs ComfyUI's dump 1.69e-5 -> 2.46e-6 on OpenCL, but TiledGemm 11.5 -> 9.3 TFLOPS (OpenCL), 10.3 -> 8.0 (WebGPU); folding every 4 k steps
was no faster (the cost is the registers, not the adds).

## Root cause of our per-call parity error (how this started)
Anima's DiT matched ComfyUI's CPU fp32 dumps to ~1-2e-5 a call where ComfyUI itself is ~2.5e-6 from float64; bisected op by op (bisect_block0.py):
every Linear carries it (attention adds nothing). gemm_accumulation_error.py: sequential fp32 over K = 4.92e-7 on the v projection (= the GPU's 4.9e-7).
