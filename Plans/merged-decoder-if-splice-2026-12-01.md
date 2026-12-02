# Merged decoders: one weight copy at two-file speed (audit V13) - 2026-12-01

> **STATUS 2026-12-02: SHIPPED in 5.8.53** (`Onnx/IfSplice.cs`, `InferenceSession.SetInputValue`, Whisper pipeline merged mode, `/whisper` on
> `decoder_model_merged.onnx`; test `Pipeline_Whisper_MergedDecoder_MatchesTwoFileDecoder`). Related, 5.8.56: shapes downstream of ANY
> `If`/`Loop`/`Scan` are no longer folded as compile-time constants (`GraphCompiler` `controlFlowTainted`), the ZipVoice fix. Open below this line
> is history + the remaining ideas (distilgpt2 merged, the latent SubgraphRunner plan-cache leak).

## The problem

Whisper's demo loads `decoder_model.onnx` AND `decoder_with_past_model.onnx` (onnx-community/whisper-tiny). MEASURED 2026-12-01 (python onnx,
sha256 of every initializer): all 38 large tensors of the with_past file (113.4 MB) are byte-identical to tensors of decoder_model (32 under
different names). So ~113 MB is downloaded twice and resident on the GPU twice. Any Optimum export ships the same pair (distilgpt2 too).

`decoder_model_merged.onnx` (118.6 MB) holds the 46 weights ONCE as top-level initializers, behind one `If` on the graph input
`use_cache_branch`: then_branch = the with-past decoder (809 nodes), else_branch = the full decoder (1010 nodes).

## What running it through `If` does today (whisper-harness `WHISPER_MERGED_AB`, CUDA, RTX 4070)

- Correct: prefill and 30 cached steps, argmax agree 30/30, max |logit diff| 4.2e-5 vs the two-file pair.
- Slower: 39.4 ms/step vs 32.6 ms (mean of steps 2..30, incl. the logits readback): +21%. In a browser add the per-step condition readback
  (IfOperator reads `use_cache_branch` back from the GPU every run) and per-node interop for the body.
- LEAKS: `SubgraphRunner.BuildExecutorCount` = 31 over 31 runs. The plan cache is keyed by the body's input SHAPES and the past grows each
  token, so every step builds a new plan: a full compile plus `Pool.AllocatePermanent` of every branch Constant (never freed), and the plan is
  added to `Registry.SubgraphPlans` and never evicted. Unbounded growth per token. Latent today (no shipped model runs an If whose inputs change
  shape per call), fatal for a merged decoder.
- Harness pitfall (cost an hour): the with-past branch returns 1-element PLACEHOLDERS for `present.*.encoder.*` (both branches must declare the
  same outputs). Roll forward only the decoder entries, as `SpeechRecognitionPipeline` already does.

## Result of the splice (same harness, CUDA, 2026-12-01)

`Onnx/IfSplice.cs` + `InferenceSession.SetInputValue` / `BranchInputs`: prefill and 30 cached steps through the merged file give logits
BITWISE IDENTICAL to the two-file pair (max |diff| 0, argmax 30/30), 29.4 ms/step vs 29.9 ms (parity; the If path was 39.4 vs 32.6), zero If
executions, zero subgraph plan builds, one weight copy.

## The fix

1. **Splice an `If` whose condition is a host-pinned graph input.** The caller names the value on the host (no GPU read): the session compiles
   the graph with that If replaced by the chosen branch's nodes, at top level, so the decoder runs exactly as the two-file graphs do (same
   compiler, fusions, capture eligibility), while the weights are the session's one copy. The two values are two compiled graphs of ONE
   session sharing `_weights`, like the existing shape-specialised executors (`ResolveExecutor` / `RecompileForShapes`).
2. **Bound the `SubgraphRunner` plan cache** (LRU per subgraph, dispose the evicted plan's executor and its permanent constants), so an If that
   does stay an If cannot grow without bound.
3. **Whisper uses the merged file**: `SpeechRecognitionPipeline` gets a merged-decoder constructor; prefill pins `use_cache_branch = false`,
   steps pin `true`; the demo page downloads one decoder file. Gate: the harness A/B (bitwise-close logits, steps/ms within noise of the
   two-file pair) + the Whisper demo tests + a live /whisper drive.
