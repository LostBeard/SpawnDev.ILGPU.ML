# Vision towers of GGUF models (2026-12-26)

Goal: pictures in a chat with every popular GGUF model that has a vision tower (`mmproj-*.gguf`). Today: Qwen4 and Qwen3.5 (`qwen3vl_merger` without deepstack) on both engines' session path, and Gemma 4 12B (`gemma4uv`) in a
pipeline of its own.

## What counts (3,000 most downloaded GGUF repositories, 2026-12-26: 1,210 carry a tower, 462 M downloads)

| Projector | Models | Downloads | State |
|---|---|---|---|
| qwen3vl_merger | Qwen4, Qwen3.5 and 3.8, Qwen3.5 MoE | 324 M | done |
| gemma4v | Gemma 4 E2B, E4B, 26B, 31B | 46 M | built (5.8.87); the real E2B gives llama.cpp's five answers (12-28); E4B, 26B, 31B not tried |
| inkling2v | Inkling 2 Mini | 22 M | built (5.8.87), checked with the real file on 12-28 |
| muse-glimmer-1.5 | Muse Glimmer 30B | 14 M | built (5.8.87), small models only |
| pixtral | Mistral 3, Ministral, Devstral, NemoChonk | 10 M | done 12-28 |
| qwen3vl_merger with deepstack | Qwen3-VL (dense and MoE) | 10 M | done 12-28 |
| qwen2.5vl_merger | Qwen2.5-VL | 4 M | done 12-28 |
| gemma3 | Gemma 3 | 2 M | done 12-28 |
| deepseek41v, glm5v, hy_v4_flash, nemotron_omni | large models | 9 M | later, with their text models |
| lfm2, lfm3vl | LFM2-VL, LFM3-VL | 3 M | later |

Sound (`gemma4a`, `lfm2a`, `voxtral`, ...) is a topic of its own.

## Shape of the work

1. **One graph for all towers** (`GGUFGraphBuilder.Vision.cs`), as llama.cpp's `build_vit`: patches -> blocks -> merge -> projector. A tower is a description: norm (RMS or layer), feed-forward form and activation, q/k norms, value norm,
   norms behind the parts, layer scales, attention scale, and hooks for the position (learned table, two tables, rotary by row and column in one of three orders) and for the merge. `BuildQwen3Vision` stays as it is until its values are proven unchanged on the shared one.
2. **One encoder** (`Pipelines.GgufVisionEncoder`, base class): upload, resize on the device, fingerprint, cut into patches, run, rows out. `Qwen3VisionEncoder` becomes one of its forms, with the same members. A form says: block size, sizes a picture may have, resize rule,
   the inputs of its graph, and how its tokens stand in the prompt. The pixels stay on the device from the upload on.
3. **The language model's side.** `ContextPictures` puts rows in the places of tokens. New needs:
   - models with plain rope: a picture's tokens count like text (no time, row, column);
   - what stands around a picture (`<|image>` ... `<image|>` in Gemma 4, breaks after each row in Pixtral's kind) comes from the form, not from the chat template;
   - a picture whose tokens see each other both ways (Gemma 3, the larger Gemma 4): one run, not causal inside the picture;
   - per-layer embeddings (Gemma 4 E2B, E4B): picture places take the row of token 0;
   - extra rows for the first blocks (deepstack).
   `GGUFGraphBuilder.TakesPictures` then goes by the pair of model and tower.
4. **References.** The original in PyTorch (transformers) decides; llama.cpp (a small program on libmtmd, built on GitHub) is the witness. Small towers with random weights, a few sizes, pixels from a formula, as for the kinds
   (`tools/gguf-kinds/make_vision_models.py`). Then real files: the picture's rows against the original, and an answer about a picture.

## Found while reading

- Gemma 4's pictures (`gemma4v` and `gemma4uv`): llama.cpp now resizes them bicubically without a border, like the original's processor. `Gemma4ImagePreprocessor` does it bilinearly with a black border. To check against transformers, then to fix.
- `gemma4v`: a linear layer may have limits for its input and output (`.input_min`, `.input_max`, `.output_min`, `.output_max`); values have an RMS norm of their own; attention scale 1.

## Real files, 12-28 (RTX 4070, build tw4; llama.cpp b13714 on the processor)

`bash ../_tuvok-handoff/real_files.sh <build>`. Text: greedy tokens with llama.cpp's own tokens fed (fp16 store); those where its lead was 0.5 or more in brackets. Pictures: five questions, how many answers are the same to the last token.

| Model | Text | largest difference of a log-probability | Pictures |
|---|---|---|---|
| Qwen3.5 9B Q4_K_M | 279 of 280 (263 of 263) | 0.20 | 2 of 5 |
| Mistral 7B v0.3 Q4_K_M | 257 of 258 (228 of 228) | 0.34 | - |
| Gemma 3 4B Q4_K_M | 263 of 272 (260 of 263) | 3.40 | 2 of 5 |
| Ministral 3 3B | 252 of 258 (226 of 226) | 0.18 | 2 of 5 |
| Qwen3-VL 4B | 277 of 280 (269 of 269) | 0.30 | 5 of 5 |
| Qwen2.5-VL 3B | 220 of 225 (198 of 198) | 0.25 | 5 of 5 |

- Where answers about pictures part, llama.cpp's lead was mostly small (0.08 to 0.74), but 5.1 for Gemma 3 and 1.35 for Ministral 3 at "shapes". Both answers name the right shapes and colors.
  **Gemma 3: we are the exact side.** `refs-py/towers_exact.py` (the picture reader in PyTorch, fp32) gives our rows to 4e-5 of 1.33; `refs-py/gemma3_picture_exact.py` (the whole model with the picture) gives our first-token log-probabilities to 0.008 ("shapes") and 0.018 ("note") rms, llama.cpp's are 1.49 and 3.46 away. At step 4 of "shapes" the exact model takes our word with a lead of 9.2 over llama.cpp's.
  **Ministral 3: we are the exact side too.** The picture reader is exact (6e-7 of 0.027), and `refs-py/ministral3_picture_exact.py` (the text part with the picture, PyTorch, fp32) gives our first-token log-probabilities to 0.002 ("shapes") and 0.003 ("bars") rms; llama.cpp's are 0.20 and 0.53 away. The exact model takes another word than llama.cpp at the place where our answer parts, in both pictures (by 0.77 and 0.30).
- The two tokens that our prompt for Gemma 3 seemed to lack were a fault of the comparison program's count (it left out the marks around the picture); both have 280.
- **Gemma 3's 3.40 is llama.cpp's, not ours.** `_tuvok-handoff/refs-py/gemma3_exact.py` (PyTorch, fp32, no cache, weights from the same file) is 3.43 from llama.cpp at the same step and prefers another word at the same six places (0, 1, 20, 24, 32, 35) as we do.
  Values between its blocks reach 110,766. llama.cpp's processor code rounds the inputs of quantized matrices to 8 bits; the same rounding put into the PyTorch model moves its answers by up to 6, so that is the probable cause, not a proven one.
- The filter for resizing is torchvision's own arithmetic (weights in 16 bits); before, about one level in 200 was one off.
