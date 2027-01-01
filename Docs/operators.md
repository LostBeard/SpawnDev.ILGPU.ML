# ONNX operator support

**This file is the human single source of truth** for what "100% ONNX support" means, what we advertise today, and every remaining op TODO.

**Code single source of truth (advertised set):** [`OperatorRegistry.BuiltinOpTypes`](../SpawnDev.ILGPU.ML/Operators/OperatorRegistry.cs)

That set is the only authoritative list of op-types this engine **advertises** as supported right now. Everything that answers "do we support X?" must point at it — never maintain a second advertised list.

| Consumer | How it reads support |
|----------|----------------------|
| Live registry (`RegisterBuiltins`) | Locked to `BuiltinOpTypes` by `MLTestBase.Op_BuiltinOpTypes_MatchesLiveRegistry` |
| Model Inspector (demo `/inspector` + `ModelInspectorHelper`) | `KnownSupportedOps` → `BuiltinOpTypes` |
| Home page operator count | `BuiltinOpTypes.Count` (live; never hardcode) |
| `tools/audit-operator-support.cs` | Audits advertise vs `OpType =>` impl + silent-fallback shapes |

**Do not paste the advertised op list into README or UI copy.** Counts go stale the moment someone adds a `Register(...)`. Link here, or read `BuiltinOpTypes.Count` from code. **Do** keep the TODO / gap sections in *this* file current when policy or remaining work changes.

## Goal: 100% ONNX

"100% ONNX support" for this library means:

1. **ONNX standard opset** — every op-type models use from the empty / `ai.onnx` domain (real semantics, not stubs).
2. **`com.microsoft` contrib** — every op-type in ONNX Runtime's Microsoft contrib domain. Optimum / ORT / onnxruntime-genai fused exports (BERT blocks, GQA, MatMulNBits, etc.) are first-class, not optional.

The Model Inspector matches on the op-type name only. Every name that means different things in two domains (below) is there in both meanings.

Baseline: the 160 operators in ONNX Runtime 1.32's [`ContribOperators.md`](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md). **109 are supported, 51 are not** (listed under TODO below).

### How it is checked

- **The ONNX standard's own operator tests**: every case of `onnx.backend.test` (onnx 1.24), 2,136 cases of 198 operators with 2,757 comparisons, run by `Onnx_NodeTests_01` to `_12` on every backend. `references/onnx/node_tests_open.txt` lists each
  case that does not pass and why: random numbers (their values are numpy's), pictures the library has no decoder for, and values that only a 64-bit float can hold. A case that fails and is not listed fails the test, and so does a listed one that passes.
  Written by `tools/gen_onnx_node_tests.py`.
- **ONNX Runtime's operators**: `Onnx_RuntimeOperators_1` and `_2`, 603 cases of 93 operators with the values of ONNX Runtime 1.32; where it has an operator on graphics cards only, or rounds where the definition does not, numpy's. Written by
  `tools/gen_ort_node_tests.py`.

### The same name in two domains

`Attention`, `RotaryEmbedding`, `MoE`, `GatedDeltaNet`, `LinearAttention`, `CausalConvWithState` and `SwiGLU` mean something else in `com.microsoft` than in the ONNX standard or in this library. The loader names ONNX Runtime's `com.microsoft.<name>`.

### Fused operators that become several again

`SkipLayerNormalization`, `BiasGelu`, `FusedConv`, `QAttention`, `GroupNorm`, `MatMulNBitsMlp` and others in `ContribLowering.OpTypes` are only several ONNX operators in one. They are taken apart before the graph is optimized, so the fusions below see
what they look for, and there is one implementation of everything.

## What "supported" means

Being in `BuiltinOpTypes` means the op-type is **registered** and `IsSupported` / the Model Inspector will say yes. Execute must implement real semantics (or throw naming what is missing) — never Fill-zeros / CopyFrom-identity / Scale(×1) as a silent stand-in.

For whether a **demo / model** actually works end-to-end, see [DEMO_AND_MODEL_STATUS.md](DEMO_AND_MODEL_STATUS.md).

## Value types

Float activations stay on GPU as [`Tensor`](../SpawnDev.ILGPU.ML/Tensors/Tensor.cs). Non-float ONNX types use host [`OnnxValue`](../SpawnDev.ILGPU.ML/Tensors/OnnxValue.cs) (`Tensor | Sequence | Optional | String | Bytes`) via `OnnxOpContext.HostValues`.

## Implementation notes (code-verified)

### Correct inference no-ops

| Op | Behavior |
|----|----------|
| `Dropout` | Inference pass-through (`CopyFrom`). Correct per ONNX. |
| `Identity` | `CopyFrom` input → output. |
| `SequenceEmpty` | Writes an empty host Sequence. |

### Host `OnnxValue` ops

| Group | Ops | Notes |
|-------|-----|--------|
| Sequence | Construct, Empty, At, Insert, Erase, Length, Map, ConcatFromSequence, SplitToSequence | The host keeps the list, the device its elements (`HostValues`, `Operators/ListOperators.cs`). Lists go into and out of `If`, `Loop` and `SequenceMap`, which runs its body once for each element and may give several lists. Not yet: a list as an input or output of the whole model. |
| Optional | Optional, OptionalGetElement, OptionalHasElement | Real optional wrap/unwrap. |
| String | StringConcat, StringNormalizer, StringSplit | Host strings (not float Scale). |
| ImageDecoder | ImageDecoder | PNG, BMP, TIFF and PNM bytes (`OnnxValue.Bytes`) → values 0 to 255, as the standard says. JPEG, JPEG 2000 and WebP: set `PictureDecoder.Other` (SpawnDev.Codecs, or the browser). |

### GPU-wired detection / ROI

| Op | Notes |
|----|--------|
| `MaxRoiPool` | GPU kernel (`ElementWise.MaxRoiPool`), 4- or 5-element rois. |
| `RoiAlign` | GPU kernel; optional `batch_indices` staged into fparams. |
| `AffineGrid` | GPU; size from constant or inferred output shape (never silent zeros). |
| `MeanVarianceNormalization` | GPU for NCHW keep-channel (axes `{0,2,3}`) and contiguous suffix reductions; otherwise host via `Require`/`RequireAsync`. |

### CPU math with honest host read

These use `OperatorInputReader.Require` (sync readback on desktop; throws if unreadable — never silent zeros): `Det`, `NonMaxSuppression`, `NegativeLogLikelihoodLoss`, `SoftmaxCrossEntropyLoss`, `Unique`. `MeanVarianceNormalization` uses the same for non-GPU axes only.

### Aliases / contrib already landed

| Op-type | Notes |
|---------|--------|
| `RMSNormalization` | True RMS (no mean subtraction). |
| `SimplifiedLayerNormalization` | ONNX Runtime's name for it, with an optional bias. |
| `LayerNormalization` | Mean-centered — not interchangeable with the above. |

Internal (names of this library, not of a file): `FusedAttention`, `FusedLinear`, `FusedScaledMatMul`, `RoPE`, `ShortConv`, `Mamba2`, `CausalTaps`, `DepthMix`, `RowClip`, `HeadLinear`, `AddRMSNorm`, `RMSNormAdd`, `SiLU`, `Affine`, `SkipAdd` and others.

### From MediaPipe

`MaxPoolingWithArgmax2D`, `MaxUnpooling2D`, `TransformTensorBilinear`, `Landmarks2TransformMatrix` and `Resampler` are MediaPipe's additions to TensorFlow Lite. They are in no ONNX file; the TensorFlow Lite converter writes them ([tflite.md](tflite.md)).

### Graph fusions (`GraphOptimizer`)

ONNX graphs are rewritten before they run (`InferenceSession` with optimization on, the default). Each pass below changes what executes, never the result
beyond float rounding (the ones marked bit-identical give the same bits). A graph with dynamic input shapes is optimized inside its first run.
`ML_OPT_SKIP=<pass>[,<pass>..]` skips passes (desktop: environment variable) and `ML_OPT_TRACE=1` prints each rewrite (and why a candidate was skipped).

| Pass (`ML_OPT_SKIP` name) | Matches | Becomes |
|---|---|---|
| `FuseErfGelu` (`gelu`) | torch's exact GELU: Div(sqrt 2), Erf, Add 1, Mul, Mul 0.5 | `Gelu` (then folds into a preceding `FusedLinear`) |
| `FuseGroupNorm` (`groupnorm`) | torch's GroupNorm export (Reshape, InstanceNormalization, Reshape, Mul, Add) | `GroupNormalization` |
| `FuseSiLU` (`silu`) | Mul(x, Sigmoid(x)), either operand order, the Sigmoid read only there | `SiLU`, bit-identical |
| `FuseGeGLU` (`geglu`) | diffusers' GEGLU: chunk(2) as two Slices with shape-derived bounds (proved to be the two halves from the projection's width), Gelu on the second half, Mul | `GeGLU`, bit-identical |
| `FuseLinearLayers` (`linear`) | MatMul + bias Add (+ Relu / Gelu / Sigmoid / Tanh) | `FusedLinear` |
| `FuseAttention` (`attention`, also `ML_NO_ATTN_FUSION=1`) | decomposed attention (Q·Kᵀ, scale, Softmax, ·V; MatMul and Einsum forms) | `FusedAttention` |
| `FuseAttentionPackedProjections` (`attnpack`) | a `FusedAttention` fed by per-head Reshape + Transpose of plain to_q / to_k / to_v MatMuls (torch's sqrt(1/sqrt(D)) pre-scale proved node by node), output Transpose + Reshape back: the diffusers / SD UNet form | one `FusedAttention` (layout `tm_qkv_proj` / `tm_q_kv_proj`) that packs the projection weights once, runs one GEMM and reads q / k / v token-major in place |

On SD 1.5's ONNX UNet these took a call from 1,024 to 641 executed nodes (12-12; RTX 2060 in Chrome: 682 -> 650 ms GPU a 768 call, dispatches -43%).

---

## TODO: `com.microsoft` (51)

When one is implemented: `Register(...)` + `BuiltinOpTypes` (or `ContribLowering.OpTypes`), cases in `tools/gen_ort_node_tests.py`, then take it out here. A model that needs one is refused by name.

**Whole texts in one node (the search runs a decoder inside)**

- [ ] `BeamSearch`
- [ ] `GreedySearch`
- [ ] `Sampling`
- [ ] `WhisperBeamSearch`

**Attention over texts without their padding, or over chosen keys**

- [ ] `PackedAttention`
- [ ] `PackedAttentionProjection`
- [ ] `PackedMultiHeadAttention`
- [ ] `RemovePadding`
- [ ] `RestorePadding`
- [ ] `PagedAttention`
- [ ] `SparsePagedAttention`
- [ ] `SparseAttentionIndexer`
- [ ] `PackedSparseAttentionIndexer`
- [ ] `PackedSparseAttentionIndexerMerge`
- [ ] `DynamicSparseAttention`
- [ ] `LongformerAttention`
- [ ] `DecoderAttention`
- [ ] `DecoderMaskedSelfAttention`

**Layers of single models, on NVIDIA cards only in ONNX Runtime**

- [ ] `AttentionResidual`
- [ ] `GatedDeltaNetMixer`
- [ ] `GatedLowRankUpdate`
- [ ] `HyperConnectionLowRankMix`
- [ ] `Mamba2Verify`
- [ ] `MoEPacked`
- [ ] `RMSNormRotary`
- [ ] `MatMulPackedGroup`
- [ ] `MatMulBlockQuantizedFp4Weight`
- [ ] `MatMulBlockQuantizedFp8Weight`
- [ ] `GemmFloat8`

**Weights in the order of one processor (WordPiece BERT for NVIDIA's first tensor cores)**

- [ ] `QOrderedAttention`
- [ ] `QOrderedGelu`
- [ ] `QOrderedLayerNormalization`
- [ ] `QOrderedLongformerAttention`
- [ ] `QOrderedMatMul`
- [ ] `QuantizeWithOrder`
- [ ] `DequantizeWithOrder`

**Block floating point**

- [ ] `QuantizeBFP`
- [ ] `DequantizeBFP`

**Training with LoRA in the node**

- [ ] `MatMulNBitsQLoRA`
- [ ] `MatMulNBitsQLoRAMlp`
- [ ] `MatMulNBitsQLoRAQkv`

**State of a server that guesses several tokens ahead (they change memory in place)**

- [ ] `ConvStateReplay`
- [ ] `GatedDeltaNetStateReplay`
- [ ] `SpeculativePrefixCommit`

**Values that are not numbers of 32 bits: strings, 64-bit hashes, sparse tensors**

- [ ] `Tokenizer`
- [ ] `MurmurHash3`
- [ ] `NGramHashMapping`
- [ ] `VarlenNGramHashMapping`
- [ ] `SparseToDenseMatMul`

**Compiled for one vendor's runtime: nothing in the file that could be computed**

- [ ] `EPContext`
- [ ] `Snpe`

Refused parts of supported operators, each with a message that names it: `MoE` with `use_sparse_mixer`, integer weights already packed for one processor (`weights_prepacked`), `MatMulPacked` in the EXL3 formats, a bit mask as second output of
`BitmaskDropout`, `token_offset` of `GatedRelativePositionBias`, and the GGUF formats IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S, IQ1_M, TQ1_0 and TQ2_0 in `DequantizePacked`.

---

## How to check a model

1. Demo **Model Inspector** (`/inspector`) — advertise-list coverage against `BuiltinOpTypes`.
2. `dotnet run --file tools/audit-operator-support.cs` — silent-fallback sites on advertised ops.
3. ORT / CPU oracle for numerical truth (`tools/README.md`).
4. This file — remaining contrib TODOs above.

## Audit

```bash
dotnet run --file tools/audit-operator-support.cs
```

When changing the **advertised** set: update **only** `BuiltinOpTypes` + matching `Register(...)`, then update the TODO checkboxes / counts in this doc. When ORT adds new `com.microsoft` ops, append them here as unchecked TODOs until implemented.
