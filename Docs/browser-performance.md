# Browser performance: first visits, page responsiveness, memory, kernel routes

What SpawnDev.ILGPU.ML does to make large models (Stable Diffusion, FLUX, LTX, TRELLIS.2) fast in a browser tab on WebGPU, and the switches an app can
use. Every default here is the measured best; the switches exist for A/B runs and for apps with unusual constraints. Measured numbers are an RTX 2060 in
Chrome unless stated (SpawnGen, AOT build, SD 1.5 768 x 768); the full record is in [CHANGELOG.md](../CHANGELOG.md) and
[Plans/sd15-onnx-unet-speed-2026-12-07.md](../Plans/sd15-onnx-unet-speed-2026-12-07.md).

## 1. First visits and return visits: shaders and pipelines

A WebGPU kernel costs twice before its first dispatch: IL -> WGSL generation (on the page thread) and pipeline creation (Tint -> HLSL -> DXC, in the GPU
process). ML removes both from the steady path:

| Mechanism | What it does | Where |
|---|---|---|
| **Shader store** (`ShaderCacheStore`) | Every generated shader is saved to OPFS; a return visit imports them instead of generating. On by default in the browser (`ShaderCacheStore.Enabled`). | ML + SpawnDev.ILGPU's `PersistentShaderCache` |
| **Warm-up** (`ShaderCacheStore.WarmOnceAsync`) | Sessions start it at load; the first run awaits it. It imports the store and prebuilds the pipelines the last visit used, in parallel (`PrecompileStoredPipelines`, default true), including the group sizes they were dispatched at (SpawnDev.ILGPU 5.4.75+). Diagnostics: `LastPrecompiled`, `LastWarmImportMs`, `LastWarmPrecompileMs`. | ML |
| **Build-time precompiled kernels** | ML's heavy kernels (the 128 x 128 convolution / linear / matmul and the tiled flash attention) ship their WGSL embedded in the DLLs (`[PrecompiledKernel(WebGPU, profile, GroupSize = 256)]`), so even a first visit generates none of them. | ML's csproj: `<SpawnDevPrecompileShaders>` + `<SpawnDevPrecompilePackaging>Embedded` |
| **Deferred pipeline builds** | A first dispatch whose pipeline is not built yet builds it asynchronously while the rest of the run keeps encoding; the batches behind it wait, in order. `WebGPUBackend.DeferPipelineBuilds` (default on from SpawnDev.ILGPU 5.4.74); `ilgpuWebGPUPlan.deferredPipelines` / `deferredBatches` / `deferredLabels` in the console show it engaging. | SpawnDev.ILGPU |

Measured, SD 1.5's first UNet call: 7.3 s -> 1.2 s on a return visit (12-11/12), 7.55 -> 3.62 s on a true first visit with deferral. `ShaderCacheStore.ClearAsync()`
empties the store (a "first visit" for measuring).

## 2. Keeping the page responsive

* **`GraphExecutor.BrowserYieldMs`** (default 200): a run gives the page a turn (a 1 ms timer) whenever that much host time has passed since the last
  one, so a cold run that generates kernels does not freeze the tab. Never inside a capture. 0 turns it off.
* Long GPU work is split into submissions below the browser's ~2 s GPU watchdog (attention query chunks, Winograd tile chunks, `GemmAttention` row chunks).

## 3. Memory between prompts

A session keeps its intermediate buffers pooled between runs. A model that runs many times per prompt (an SD UNet: 20-50 calls) plans them into shared
slots and holds only its working set; a model that runs ONCE per prompt (a VAE decoder) never reaches that plan and keeps every size's peak: an SD 1.5 VAE
decoder at 768 x 768 holds ~6 GB after its decode.

* **`InferenceSession.ReleaseWorkingMemory()`** (or `GraphExecutor.ReleaseWorkingMemory()` on an executor) frees the session's idle pooled buffers and its
  convolution scratch (Winograd / split-K) and returns the bytes freed; weights stay, the next run allocates again. Call it after a once-per-prompt model's
  output has been consumed. SpawnGen calls it on the VAE decoder after every decode (the card then returns to the UNet's working set within ~1 s).
* Activation scratch is capped: Winograd's tile chunks at `Conv2DKernel.WinogradScratchMaxBytes` (64 MB) and its transformed weights at
  `WinogradWeightScratchMaxBytes` (256 MB); `GemmAttention.ScoreChunkMaxBytes` (64 MB) for the attention scores.

## 4. Kernel routes (static switches, for A/B)

| Switch | Default | What it selects |
|---|---|---|
| `Conv2DKernel.UseWinograd3x3` | browser on, desktop off | Stride-1 3x3 convolutions as Winograd F(2x2, 3x3): 16 GEMMs on the 128 x 128 matmul. MORE accurate than the direct kernels in fp32 (each output sums C terms, not 9C); 1.7-3.0x faster on SD's shapes. |
| `Conv2DKernel.LargeSplitKBelowGroups` / `LargeSplitKTargetGroups` | browser 32 / 96, desktop off | The direct large conv splits K when its grid has fewer groups than this (the small 12^2 convs). |
| `DiTKernels.TiledAllHeads` (`ML_TILED_ALL_HEADS=0` off) | on | The portable flash attention runs every head in one dispatch. |
| `DiTKernels.UseRegisterBlockedD40` (`TRELLIS2_RB40=0` off) | on | The register-blocked width-40 flash kernel (SD's 40-wide heads). |
| `FusedAttentionOperator.UseTiledFlash` (`ML_FA_TILED=0` off) | on | ONNX attention at the tiled widths (40, 64, 80, 128, 160) on the portable flash kernels. |
| `Kernels.GemmAttention.Enabled` / `MinPairsPerHead` | on / 1M pairs a head | Plain attention at other widths (multiples of 64) as blocked GEMMs + softmax: an SD VAE's 512-wide head 1,358 -> 56 ms. |

ONNX graph rewrites (SiLU, GeGLU, packed-projection attention, ...) are listed with their `ML_OPT_SKIP` names in [operators.md](operators.md#graph-fusions-graphoptimizer).

## 5. For library authors: explicitly grouped kernels

A kernel loaded with `LoadStreamKernel` and dispatched with an explicit group size should be loaded with a matching `KernelSpecialization`
(`LoadStreamKernel(kernel, new KernelSpecialization(256, null))`). Without it, ILGPU generates the kernel at its default group size and patches the WGSL at
every dispatch; that patched shader is what the GPU builds. SpawnDev.ILGPU 5.4.75+ records and prebuilds the patched sizes on return visits, but a
specialized load is what lets a build-time `[PrecompiledKernel(..., GroupSize = N)]` shader be the dispatched one on a first visit too. (12-11: SD 1.5's
nine heavy kernels, unspecialized, cost ~5.5 s of in-queue pipeline builds in the first UNet call.)
