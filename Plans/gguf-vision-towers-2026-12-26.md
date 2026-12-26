# Vision towers of GGUF models (2026-12-26)

Goal: pictures in a chat with every popular GGUF model that has a vision tower (`mmproj-*.gguf`). Today: Qwen4 and Qwen3.5 (`qwen3vl_merger` without deepstack) on both engines' session path, and Gemma 4 12B (`gemma4uv`) in a
pipeline of its own.

## What counts (3,000 most downloaded GGUF repositories, 2026-12-26: 1,210 carry a tower, 462 M downloads)

| Projector | Models | Downloads | State |
|---|---|---|---|
| qwen3vl_merger | Qwen4, Qwen3.5 and 3.8, Qwen3.5 MoE | 324 M | done |
| gemma4v | Gemma 4 E2B, E4B, 26B, 31B | 46 M | 1st |
| inkling2v | Inkling 2 Mini | 22 M | 2nd |
| muse-glimmer-1.5 | Muse Glimmer 30B | 14 M | 3rd |
| pixtral | Mistral 3, Ministral, Devstral, NemoChonk | 10 M | 4th |
| qwen3vl_merger with deepstack | Qwen3-VL (dense and MoE) | 10 M | 5th |
| qwen2.5vl_merger | Qwen2.5-VL | 4 M | 6th |
| gemma3 | Gemma 3 | 2 M | 7th |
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
