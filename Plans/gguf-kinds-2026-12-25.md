# GGUF models: which kinds run, and what is missing

Asked for on 2026-12-25, after Worf ran BrainSpawn with ILGPU.ML 5.8.85 on a GeForce 940MX (2 GB) and counted the kinds (`general.architecture`) of the 100 most downloaded GGUF repositories on Hugging Face that day.
A kind counts as **checked** only when a real file gave the tokens of llama.cpp, Ollama or PyTorch.

## Work on the engines

| # | What | State |
|---|---|---|
| 1 | The general engine reads a long prompt in parts, sized by measured times (`PromptParts`): the first is small, and no single launch should take more than half a second. Both engines. | done, tested on the CPU; a slow card (940MX) is still to try it |
| 2 | Logits of the last position only. 1,700 tokens of Gemma 3 270M were 1.8 GB of logits. | on master, not in 5.8.85 |
| 3 | Q5_K for matrices and embedding tables: files named Q4_K_M of qwen35 have it. | on master, not in 5.8.85 |
| 4 | One answer from the header alone: `GgufSupport`, `HubModelSource.GetSupportAsync`. Loading an unknown kind prints what is not known. | done |
| 5 | Small models with random weights, one for each kind and form, held against llama.cpp: `tools/gguf-kinds/make_kind_models.py`, tests `GgufKinds_MatchLlamaCpp_*`. 53 models, reference llama.cpp b13714. | done |
| 6 | Experts with the gate and the up matrix in one tensor (`ffn_gate_up_exps`, llama.cpp's `--fuse-gate-up-exps`). | done |
| 7 | Chat templates: run the file's own Jinja template instead of a fixed set of formats. Worf's count of 395 popular files of qwen2, qwen3 and llama: 126 need it. The file's template comes first for every kind now: a survey of 229 popular files (94 different templates) gives Python's text in every case, while the formats built in here differed in about half of the conversations. | built, being tested |

## Kinds

The number is how many of the 100 most downloaded repositories have the kind.

| Kind | Of 100 | State |
|---|---|---|
| qwen35 (Qwen3.5, Qwen3.8 27B, 9B) | 28 | 0.8B checked, with pictures. Larger ones not tried: the 9B at Q4_K_M on a 12 GB card is the next to check. |
| qwen4exp (Qwen4 35B-A3B) | 20 | checked, on master, not in 5.8.85 |
| gemma4 | 7 | 12B, E2B and E4B checked (E2B and E4B on master, not in 5.8.85). In 5.8.85 3 to 6 % of the tokens of documents and code are wrong (the list of merges was ignored), fixed on master. The experts of the 26B-A4B are built (small model like llama.cpp's), the real 26B-A4B and the 31B not tried. |
| qwen35moe (Qwen3.6 35B-A3B) | 6 | built, small model like llama.cpp's; no real file yet. |
| muse-glimmer | 3 | built, small model like llama.cpp's; no real file yet. |
| inkling2_loop | 2 | read, not built: it needs inkling2 first (residuals of the attention across blocks, a convolution with a state), then blocks that are gone through several times with a gate for each time. |
| qwen3vl | 2 | text part built, also with experts; small models like llama.cpp's. Its vision tower as a GGUF file is not built (it hands pictures to the first blocks as well). |
| qwen3 | 2 or 3 | checked, on the batch decoder |
| qwen2, llama | - | checked, on the batch decoder |
| qwen3moe | 1 | built, small model like llama.cpp's; no real file yet. |
| lfm2moe | 1 | built, small models like llama.cpp's (both ways its experts are weighed); no real file yet. |
| hunyuan-dense | 1 | built, small model like llama.cpp's; no real file yet. |
| k2-horizon | 1 | built (norms over groups of values, a softplus gate on the attention, norms with weights for each head, experts with a sigmoid), small models like llama.cpp's; no real file yet. Not built: MoVA, the values of its 36B model, which come from 4 of 64 routed matrices. |
| deepseek41, nemochonk | 1 each | not read yet |
| lfm2 | - | 1.2B ran, but until 5.8.85 without the factors of its last norm (`token_embd_norm`, about 2.5) and without the window its files may set: the small models showed both. Since then the real LFM2.5-1.2B gives llama.cpp's log-probabilities: 0.0015 apart on average, 0.012 at most (F16; Q4_K_M against llama.cpp on the unpacked weights 0.016). |
| gemma3 | - | 270M checked, larger ones not tried. Runs of spaces were tokenized wrongly in 5.8.85, fixed on master. |
| gpt-oss | - | 20B checked, on master (5.8.85 leaves out the attention sinks of llama.cpp's files) |
| mistral, mistral3, gemma, gemma2, granite, granitemoe, minicpm, internlm2, arcee, seed_oss, smollm3, olmo2, exaone4, glm4, phi3, qwen2moe, nanbeige, ernie4_5 | - | built, small models like llama.cpp's; no real file on record. |
| gemma3n, mistral4, llama4 | - | not built |

Six of the hundred do not name a kind.

## What published files lack

On 2026-12-25 the header check (`GgufSupport`) was run over 229 files: one of each of the 200 most downloaded GGUF repositories and 29 chosen ones (small models of the kinds above). It read only the headers. 81 are of a kind that was checked
with a real file, 34 of one that was compared through small models, 107 do not run, 7 could not be read (moved or closed). Of the 107, 33 are no language models (speech, pictures, vision towers) and 4 are LoRA adapters. The rest lack:

| What | Where | State |
|---|---|---|
| weight types `Q3_K`, `Q2_K` | some matrices of the Q4_K_M files of Qwen3.8 27B (unsloth and others), whole Q2_K and Q3_K files | done |
| `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S`, `IQ1_M` | files with 1 or 2 bits of large models | done |
| `PTQ1_0`, `Q2_0`, `NVFP4`, `Q1_0`, `TQ1_0`, `TQ2_0`, `Q5_1` | Ternary-Bonsai 2, new formats of llama.cpp | done |
| `F8_E4M3` | few files | done |
| experts with gate and up in one tensor | gemma-4-26B-A4B of unsloth, Inkling | done |
| chat templates | 16 files whose model runs get ChatML, because their own template is not one of ours: Mistral, Phi, Granite, OLMo 2, EXAONE 4, GLM 4, ERNIE 4.5, Hunyuan, gpt-oss, K2-Horizon and others | built (row 7) |
| word splits `inkling2`, `spark2_5`, `seed-coder`, `tekken-num3` | Inkling, Spark, Seed-OSS | built, with 25 others of llama.cpp; being tested |
| a single tensor over 2 GB | the output matrix of a 27B model in F16 | open |
| kinds | dflash and gemma4-assistant (drafts for another model), nemochonk, deepseek41, spark2_5, inkling2_loop, qwen2vl, eagle3, granitehybrid, qwen3next, gemma3n, glm5-next | open |

## Order

1. On a card with 12 GB: qwen35 9B, gemma3 4B, ministral-3 (mistral3), then qwen35moe and gemma4 26B-A4B, against llama.cpp.
2. MoVA of k2-horizon (`attn_v_gate`, `attn_v_exps`), then inkling2 and inkling2_loop.
3. The other kinds that are not known: for each a look at its description and at llama.cpp (MIT) first, then a small file built for the test, then the real one.
