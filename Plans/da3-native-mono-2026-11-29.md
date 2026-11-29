# Native Depth Anything 3 mono (ComfyUI's single-file safetensors) for SpawnGen's depth-control Anima template

Asked by Lore 2026-11-29: image_anima_lllite_depth_control_to_image needs ComfyUI's DA3 nodes (LoadDA3Model -> DA3Inference -> DA3Render). ML runs DA3 only
from ONNX exports (DepthEstimationPipeline, onnx-community depth-anything-v3-*); nothing reads the single-file safetensors, and no sky output.

## Inputs (on disk)

- Weights: `D:\Projects\da3\depth_anything_3_mono_large.safetensors` (Comfy-Org/Depth-Anything-3, geometry_estimation/; 1,336,748,056 bytes,
  sha256 9b44eda5...8f96, matches Lore's), all F32, 502 tensors. Logged in D:\Projects\_CLEANUP-tuvok.md.
- Gate: Lore's run 17 `_DevComms/anima-run17-da3-depth-2026-11-29/` (README): compositor-a.png 512 x 512, DA3Inference 504 / upper_bound_resize / mono,
  ComfyUI CPU fp32. Taps: the model input [1, 3, 504, 504] (ImageNet-normalised), DA3_GEOMETRY depth [1, 512, 512] (0.483 .. 1.629) and sky [1, 512, 512]
  (all 0 for this picture: a red check needs another picture or a synthetic), and five DA3Render IMAGEs (depth v2_style, v2 + sky clip, min_max,
  Turbo colour, sky mask). Confidence: refused for mono by ComfyUI itself.
- ComfyUI is GPL: black box only, never read its source. The DA3 reference code (ByteDance-Seed/Depth-Anything-3) and HF's Dinov2 are Apache-2.0: read
  those for the details below.

## Architecture from the header

- Backbone (HF Dinov2 naming): patch embed conv 14x14 / 14, 3 -> 1024; cls token; position_embeddings [1, 1370, 1024] = 37 x 37 + 1 (518 px) -> must be
  interpolated to 36 x 36 for 504; 24 layers (LN, q/k/v/o 1024, 16 heads x 64 presumably, layer_scale1/2, LN, MLP 1024 -> 4096 -> 1024, GELU); final layernorm.
- Head (DPT, Depth Anything v2 large layout): projects 1x1 1024 -> 256 / 512 / 1024 / 1024; resize_layers 0: ConvTranspose 4x4 s4 (256), 1: ConvTranspose
  2x2 s2 (512), 2: identity, 3: Conv 3x3 s2 (1024); scratch.layer1..4_rn 3x3 (no bias) -> 256; refinenet4 (one RCU) .. refinenet1 (two RCUs), out_conv 1x1;
  output_conv1 3x3 256 -> 128; output_conv2: 3x3 128 -> 32, act, 1x1 32 -> 1; sky_output_conv2: the same shape on the same 128-channel map.

## To verify from the Apache sources before writing a kernel (each one a place ports usually differ)

1. Which 4 backbone layers feed the head (intermediate outputs; whether the final layernorm applies to them) and cls-token handling (dropped or readout).
2. Position-embedding interpolation: mode (bicubic), antialias, align_corners, and the +0.1 offset trick DINOv2 uses.
3. Activations: output_conv2's middle (ReLU) and final (depth: exp? softplus? ReLU?), sky head's final (sigmoid?), and what "mono" returns (depth only
   scaled how?).
4. Fusion upsampling: bilinear, align_corners True (DPT) and the size each refinenet upsamples to; output_conv1's upsample (x2? to the input size?).
5. Pre-processing: upper_bound_resize to 504 (a 512 x 512 picture -> 504 x 504), the resize kernel (cv2 / PIL / torch, area / bilinear / bicubic), and
   ImageNet normalisation. The run's input tap lets the model be gated first, preprocessing second.
6. Post: the resize of depth / sky from 504 back to 512 x 512 (mode), then DA3Render's v2_style / min_max normalisation and the Turbo colour map
   (black box: derive from the five renders and the depth).

## Answers from the Apache source (2026-11-29, ByteDance-Seed/Depth-Anything-3 main; quoted lines in the fetch report)

1. configs/da3mono-large.yaml: vitl, out_layers [4, 11, 17, 23] (0-based block indices), cat_token False; head dim_in 1024, features 256,
   out_channels [256, 512, 1024, 1024]. get_intermediate_layers applies the FINAL norm to each intermediate output, then drops the cls token
   (slice 1 + registers; no registers here): no readout.
2. Position embeddings: unchanged at 37 x 37; else F.interpolate(mode bicubic, antialias False, align_corners unset, scale_factor =
   ((w0 + 0.1) / 37, (h0 + 0.1) / 37)) to w0 x h0 (36 x 36 at 504).
3. Heads: output_conv2 = 3x3 128 -> 32, ReLU, 1x1 32 -> 1; depth = exp(logits) (activation "exp"); sky = relu(logits). Mono only: if more than 10 sky
   and 10 non-sky pixels, depth where sky >= 0.3 is set to the 0.99 quantile of the non-sky depth (da3.py _process_mono_sky_estimation).
4. Fusion: refinenet4(l4, size l3) -> refinenet3(.., l3, size l2) -> refinenet2(.., l2, size l1) -> refinenet1(.., l1, scale 2); bilinear,
   align_corners True. Feature grids at 504 (36 x 36 patches): l1 144, l2 72, l3 36, l4 18 -> fused 288. output_conv1 at 288, then bilinear
   align_corners True to the input size (504), then output_conv2 at 504. The head runs in fp32 (autocast off); the backbone under bf16/fp16 autocast
   in the reference API (ComfyUI ran fp32 on CPU: our gate).
5. Pre: longest side to 504 by cv2 INTER_AREA (down) / INTER_CUBIC (up) on the uint8 picture, then each side to the nearest multiple of 14 (ties up),
   ToTensor, ImageNet mean / std. 512 x 512 -> 504 x 504, no crop or pad.
6. Post: the reference returns depth at the processed size; the resize back to 512 x 512 is ComfyUI's (black box: fit it from run 17's depth against
   ours at 504: bilinear / bicubic, align_corners).
Backbone: 16 heads x 64, MLP ratio 4, exact (erf) GELU. ComfyUI's file uses HF-Dinov2 names (embeddings / encoder.layer.N / layer_scale1.lambda1).

## Steps

1. Model on the tapped input: backbone + head on our kernels (DiTKernels / Trellis2 conv kernels where they fit), first against a float64 numpy
   reference built from the Apache code on the tapped input (taps per stage bisect conventions), then end to end against run 17's depth
   (pre-registered: rel-rms < 1e-4 on CUDA against the fp32 CPU reference).
2. Pre-processing from the picture: against the tapped input.
3. Post + renders: against the five render dumps.
4. API for Lore: load from the safetensors (ModelsHost / IModelSource, zero-copy), Run(picture on the device) -> depth, sky on the device; the renders as
   kernels (v2_style, min_max, Turbo, sky mask).
</content>
</invoke>
