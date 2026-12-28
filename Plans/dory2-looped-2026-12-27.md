# Dory 2.0 (`dory2`): NVIDIA's looped 4B model

TJ, 2026-12-27: support it, it works well with little memory, which is good for the browser. Released 2026-12-22, `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF` (BF16, 7.7 GiB), licence OpenMDW 1.1, commercial use allowed.
Paper: arXiv 2610.12582. Rules read from llama.cpp's open pull request #32766 (`src/models/dory2.cpp`, MIT; needs #32765, delta nets whose keys and values differ in size). It is not merged: names and numbers may still change.

## What it is

52 blocks of one part each (`layer_pattern`: M = delta net, `*` = attention, `-` = MLP), 14 at the entry, 24 in the middle, 14 at the exit. The middle ones run 1 to 4 times with the same weights. Each pass has states of its own.

| Passes | Block runs | States | K/V at 8K tokens, fp16 | K/V at 32K |
|---|---|---|---|---|
| 1 | 52 | 20 MiB | 192 MiB | 768 MiB |
| 2 (NVIDIA's advice) | 76 | 30 MiB | 288, or 192 with `last_loop` | 1,152 or 768 |
| 4 | 124 | 49 MiB | 480, or 192 with `last_loop` | 1,920 or 768 |

Weights: Q4_K_M 2.5 GiB, IQ3_S 1.8, Q2_K 1.6 (files of others; what they cost in quality is not known). Computed from the file's header, not measured on a device.

## Here already

- Loops with a cache slot for each pass, weights read once: `GGUFGraphBuilder.Inkling.cs` (`Slots`).
- Blocks of one part each, MLP with relu squared: `nemotron_h`.
- Delta net with 64 numbers a key and 32 a value, value heads of a key head side by side (`sideBySide` = 96 / 8 = 12): `GatedDeltaNetKernel`.
- Types BF16, Q4_K, Q6_K, IQ3, Q2_K; the tokenizer `pixtral` is to be checked.

## To build

1. **Three Householder steps a token** (`ssm.householder_count`): the scan runs 3 steps for each token, only the first one forgets, only the last one is read. A parameter of the kernel, no spread-out copies of q and of what is forgotten.
2. The input convolution in the order v, k, q over 3 v, 3 k and 1 q; output = scan * silu(gate), RMS norm for each KEY head's values (384), then the factors.
3. The state between passes: entry norm with scale and shift, the entry's output mixed in, a learned step (softplus(alpha) * sigmoid(update)), an exit gate.
4. Conditioning (scale, shift, gate, adapter of rank 256 in 38 blocks): depends only on the pass and the number of passes. **Compute it once at load** to vectors of 3,072 instead of 38 * 4 matrix products a pass and token.
5. Attention WITHOUT rotary positions.
6. The number of passes as an option of the request (1 to 4, default 2); another number means other states: no reuse of a prefix read with a different one.
7. `last_loop`: one K/V slot for each attention block, each pass writes over the one before. The recorded WebGPU step must keep that order.
8. Later: draft with one pass, check with more (no second model). Needs states put back, as for Qwen4's drafts.

## State (2026-12-27, 12:15)

- Points 1 to 5 and 7 are built, point 6 as a choice at load time (`passes` of `GgufGenerator.CreateAsync` and of the pipeline, `GGUFModel.Passes`). It compiled at the first try.
- Tests on CUDA, OpenCL, Velocity and CPU, all passed: the scan with several steps a token, the norm behind the gate, the passes as the caller's choice, the shared store, and all four small models against llama.cpp (largest difference of a log-probability 5.5E-05). WebGPU and Wasm: run 519, 24 of 24.
- The fourth model (`last_loop`) was 0.8 to 1.7 off at first. Not our fault: `llama-server` reads the last FOUR tokens of a prompt by themselves when the model has a running state, and a shared store makes the result depend on such a cut. Of all 16 cuts of the last four tokens only that one gives llama.cpp's values, and it gives them for both prompts and all steps. The fixture now says where the cut is (`"cut": 4`).
- llama.cpp's values: GitHub run 52121465588 (`_tuvok-handoff/kindgen_dory.sh`), cases 85 to 88 of `test-models/gguf-kinds.json`.
- The real file (niruai, Q4_K_M, 2.7 GB) against llama.cpp on GitHub (run 52143121278, `_tuvok-handoff/dory-real/`), five prompts of 33 to 237 tokens, CUDA: 1 pass 174 of 174 top tokens equal, 2 passes 174 of 176, 4 passes 177 of 177; of the 482 with a lead of 0.5 or more all. OpenCL the same for 1 and 4. K/V in F16 and BF16 change nothing for 4 passes.
- Speed on the RTX 4070, a token: CUDA 12.4 / 18.1 / 29.2 ms with 1 / 2 / 4 passes; Chrome 54 / 39 / 26 tokens/s, the first token after 0.4 / 0.7 / 0.9 s, 3.0 / 3.3 / 3.7 GB of card memory.
- DONE (12:43, run 520: 19 passed, 4 skipped, and the page itself in Chrome with `_tuvok-handoff/dory-real/page.cjs`): the chat page's own entry with a choice of 1, 2 or 4 passes, `passes` of `GetFitAsync` and `GetNeedsAsync` (the page said 3.8 GB whatever the number), `dory2` among the checked kinds. The page now says 3.6 / 3.7 / 3.8 GB for 1 / 2 / 4 passes; measured were 3.0 / 3.3 / 3.7. A question right after loading, before the warm-up is through, waited 4.7 s for its first token.
- Open: another number of passes for each request without loading again, drafts with one pass, IQ3_S (1.9 GB) and Q2_K (1.7 GB) for smaller cards.

### Notes

- Several steps a token in `GatedDeltaNetKernel` (the count travels in the upper bits of `sideBySide`: a kernel takes 14 parameters at most), `GatedDeltaNetOps.GateThenRmsNorm`, the operator's `steps`, `norm_groups` and `key_epsilon`, the state's size in `ExpertStore`, tests `GatedDeltaNet_Scan_SeveralStepsAToken_MatchesHost` and `GatedDeltaNet_GateThenNorm_MatchesHost`.
- Order of a token in our scan: q, the k of each step, the v of each step. The file's convolution has v, k, q: its rows are put into our order when it is read (it is fp32 in every file seen).
- Point 4: the small files (Q4_K_M, IQ3_S) have the conditioning matrices QUANTIZED (Q4_K, Q8_0, IQ3_S, BF16), and there is no dequantizer on the host. So a small graph of its own runs once on the device after the weights are there; its vectors become constants of the model's graph and the matrices are freed.
- `last_loop`: a prompt read in parts attends to the last pass's K/V of the parts before and to the running pass's of its own part, here as in llama.cpp. So the result depends on where the parts are cut. `per_loop` does not, and every file seen says `per_loop`: that stays the default.
- The norm of q and k is ours already: x / sqrt(sum of squares + 1e-6).

## Proof

Small models with random weights against llama.cpp built from the pull request's branch (`make_kind_models.py`): 1, 2 and 4 passes, both K/V modes, Householder 1 and 3. Then the real file at 1, 2 and 4 passes on CUDA, OpenCL and WebGPU.
Then measured in Chrome: load, tokens a second and peak of the card for 1, 2 and 4 passes. Then the AI Chat page with a choice of passes.
