# SpawnDev.ILGPU.ML Documentation

Native GPU neural-network inference for .NET / Blazor WebAssembly, built on SpawnDev.ILGPU. Runs ONNX (and other) models as ILGPU compute kernels across all six backends (CUDA, OpenCL, CPU, WebGPU, WebGL, Wasm) — no ONNX Runtime dependency.

## Start here

| Doc | What it covers |
|-----|----------------|
| [**DEMO_AND_MODEL_STATUS.md**](DEMO_AND_MODEL_STATUS.md) | **Source of truth for what actually works.** Per-demo VERIFIED / PARTIAL / WIP status with the test that proves each one. Read this before trusting any "it works" claim elsewhere. |
| [**operators.md**](operators.md) | **Source of truth for ONNX op support.** Points at `OperatorRegistry.BuiltinOpTypes` — never hardcode counts or paste the op list elsewhere. |
| [**tflite.md**](tflite.md) | **TensorFlow Lite models**: what a run takes and gives, quantized and sparse models, values kept between runs, the operators that are not supported and why, how all others are held against TensorFlow Lite |
| [**tensorflow.md**](tensorflow.md) | **TensorFlow models** (SavedModel folders and frozen `.pb`): which files, inputs and outputs, branches, loops and lists, the operators that are not supported and why, how all others are held against TensorFlow |
| [**trellis2.md**](trellis2.md) | **TRELLIS.2 image & text to 3D** — the pipeline, measured desktop/browser performance, how the in-browser version fits (portable kernels, weight streaming + OPFS caching, background shader builds, AOT), API, tests, licences |
| [**assetgen.md**](assetgen.md) | **Text to character on the desktop**: `AssetGenerator` (draw, cut out, 3D, rig, animate on CUDA / OpenCL), the console tool and the WPF app (Examples 07 and 08) |
| [**flux3.md**](flux3.md) | **FLUX 3 Image Klein 5.6B** (`Flux3Pipeline`, `ImageGenerator`): text to image and edits of up to 10 reference pictures, the Qwen3 caption writer, gated against the reference code, runs in the browser. Weights are non-commercial (FLUX Kommunity License) |
| [**testing-on-another-machine.md**](testing-on-another-machine.md) | **Running the tests on another PC** (a tester session with a different GPU): the PMT command, the lane and filter variables, what a useful report holds, what not to run on a light GPU |
| [**video.md**](video.md) | **Video generation: LTX-Video 2B and Wan 2.2 TI2V-5B** (`LtxPipeline`, `Wan22Pipeline`): the `/video` studio (picture to video, keyframes, extend, Story with the AI story writer and narration, live previews), text or image to video on CUDA / OpenCL and in the browser on WebGPU, MagCache, the 8-bit exports, stage-by-stage parity with the reference, measured times and memory (Examples 11 and 12) |
| [**stable-diffusion.md**](stable-diffusion.md) | **Stable Diffusion 1.x / 2.x / SDXL** (`SdCheckpoint`, `SdUNet`, `SdVae`, `SdTextEncoder`): checkpoints and split loaders, LoRA, ControlNet, TAESD, merging and saving, ComfyUI's UNet patches, ToMe and ToDo token reduction, each gated against diffusers / ComfyUI |
| [**language-models.md**](language-models.md) | **Language models from GGUF files** (`GgufTextGenerationPipeline`, `GgufGenerator`): the two engines, the prefix cache, K/V precision, models larger than the card, Qwen4 with drafts and pictures |
| [**training.md**](training.md) | **LoRA fine-tuning of GGUF language models** (`GgufLoraTrainer`, `GraphAutograd`, `LoraRuntime`): training on the device, PEFT adapter files, inference with adapters on both text engines, the gates against PyTorch, measured speed and memory, the tools |
| [**test-time-search.md**](test-time-search.md) | **Many answers, one vote** (`GgufBatchDecoder`, `SelfConsistency`, `/self-consistency`): N answers of a small LLM decoded together (one pass over the weights per token for all of them), the vote and its exact early exit, why voting before a reward model, the decode kernels and measured speeds, the gates |
| [**scenes.md**](scenes.md) | **A scene from a sentence** (`SceneLayoutPlanner`, `SceneGenerator`, `GltfSceneComposer`, Example 09): a local LLM writes the layout, each distinct object is generated once, one glTF out |
| [**flux2.md**](flux2.md) | **FLUX.2 klein 4B text to image** (`Flux2Pipeline`): Qwen3-4B encoder + 3.9B flow transformer + VAE on ILGPU, 4-bit weights, gated against diffusers, runs in the browser |
| [**flux1.md**](flux1.md) | **FLUX.1 dev, Z-Image Turbo and Generate Text from ComfyUI's files**: the transformer calls, text encoders and qwen_3_4b as a language model, each gated against ComfyUI |
| [**rigging.md**](rigging.md) | **Auto-rigging and animation** (Kimodo moves on a rigged humanoid: `HumanoidRetargeter`, `AnimatedGlb`) — `SkinTokensRigger` (learned skeleton + skin weights, VAST AI SkinTokens, MIT) and `UniRigRigger`: the pipeline, measured accuracy against the PyTorch reference and speed on CUDA / WebGPU, the weights, the two quirks of the published model, tests, licences |
| [**system-one.md**](system-one.md) | **System One decision heads** — package API (choice/score/noul, masks, weights) + Classic Snake **demo** reference (`SnakeSystemOneSpec` is not NuGet) |
| [**browser-performance.md**](browser-performance.md) | **Fast in a browser tab**: the shader store and warm-up, build-time precompiled kernels, deferred pipeline builds, page yields (`BrowserYieldMs`), freeing memory between prompts (`ReleaseWorkingMemory`) and the kernel-route switches (Winograd, split-K, all-heads attention, `GemmAttention`) |
| [**workarounds.md**](workarounds.md) | **Workarounds for bugs outside this library**: each one with what was measured, where it sits in the code, its public tracking issue and the test that says when it can go. Today: `Vector128.Narrow` saturating in Blazor WebAssembly once a loop is hot (.NET 10) |
| [`../README.md`](../README.md) | Project overview, quick start, API, supported backends |
| [`../CHANGELOG.md`](../CHANGELOG.md) | Release-accurate fixes per version (often the most candid record) |
| [`../Plans/`](../Plans/) | Engineering roadmaps and design notes |
| In-app `/getting-started` | Install + first-run walkthrough (runs in the demo app) |

## Documentation policy (so the docs stop drifting from the code)

This folder exists because marketing copy had drifted ahead of reality (e.g. Home.razor claimed 71 operators when the registry had ~194). The rules:

1. **Operator support has one code SSO and one human doc.** Code: `OperatorRegistry.BuiltinOpTypes`. Human: [operators.md](operators.md) (includes implementation tiers — registered ≠ real math). Count = `BuiltinOpTypes.Count` (Home page renders it live). Don't hardcode the count or paste the op list anywhere else.
2. **"Works / verified / live" requires evidence.** A demo is only ✅ VERIFIED in `DEMO_AND_MODEL_STATUS.md` when a passing end-to-end test is cited for it. Adding a page ≠ verifying it. Unverified or stubbed demos are marked 🚧 WIP — honestly.
3. **"N tests passing" must cite a PMT run**, not a remembered number. The canonical pass/fail is the latest `PlaywrightMultiTest` results JSON.
4. **Loaders ≠ inference.** "We can load format X" is not "we run model X end-to-end." The status doc separates the two.

## Planned topic docs (not written yet — listed so they aren't claimed prematurely)

- `architecture.md` — multi-format engine, graph compiler, executor, fixed-shape decode
- `backends.md` — per-backend support matrix, sync-vs-async rules (see SpawnDev.ILGPU `Docs/async.md`)
- `weight-loading.md` — streaming load, OPFS/disk caching, hub model delivery (HTTP; torrent optional)

If you add one of these, link it here and delete it from this "planned" list — same rule as the demo status.
