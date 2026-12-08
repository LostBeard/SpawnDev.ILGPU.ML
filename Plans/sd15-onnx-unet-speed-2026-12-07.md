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

## Yardstick: onnxruntime-gpu 1.32 (CUDA EP, cudnn EXHAUSTIVE) on the SAME model.onnx, same RTX 4070 (Bones's quality chain sharing the GPU)

| one UNet call, latent 96 x 96 | ours (GraphExecutor, tiled route) | ONNX Runtime CUDA |
|---|---|---|
| batch 1 | 0.83 s (attention 45%) | best 11.8 s of 31.4 / 16.7 / 11.8 (first call 224 s: cudnn search) |
| batch 4 (Lore's 768 x 768 batch 2 with cfg) | 7.4 s | FAILS: its unfused Softmax holds 4 x 8 x 9216^2 = 2.7e9 scores |

So on the export's own runtime we are ~14x faster at batch 1 and ORT cannot run Lore's case. The open yardstick is PyTorch (fp16, fused SDPA) /
ComfyUI on the same card: not measured yet (torch here is CPU-only; a CUDA torch venv on F: would do it).

## Next (open)

1. Attention is still 2.6 s of fp32 portable flash: a tensor-core path for widths 40 / 80 / 160 (MmaAttention is one width today).
2. Conv and Linear at ~4.5-5.5 TFLOP/s fp32: the ONNX Conv / FusedLinear path on the tensor cores (TF32 or fp16 with an exact split, as the
   native SD VAE / DiT paths do), measured against PyTorch on the same card before and after.
3. Measure the same model in PyTorch / ComfyUI on the 4070 (and Lore's 2060) for the real yardstick before declaring a target.
