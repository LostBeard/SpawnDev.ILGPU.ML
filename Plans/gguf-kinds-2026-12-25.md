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
| qwen35 (Qwen3.5, Qwen3.8 27B, 9B) | 28 | 0.8B and 9B (12-28) checked, with pictures. 27B not tried. |
| qwen4exp (Qwen4 35B-A3B) | 20 | checked, on master, not in 5.8.85 |
| gemma4 | 7 | 12B, E2B and E4B checked (E2B and E4B on master, not in 5.8.85). In 5.8.85 3 to 6 % of the tokens of documents and code are wrong (the list of merges was ignored), fixed on master. The experts of the 26B-A4B are built (small model like llama.cpp's), the real 26B-A4B and the 31B not tried. |
| qwen35moe (Qwen3.6 35B-A3B) | 6 | checked: the first 8 blocks of Qwen3.5 35B-A3B, 96 of 96 steps. The whole model has not run yet. |
| dory2 (Dory 2.0 4B, looped) | new since the count | checked (12-27): the 4B at Q4_K_M, 1, 2 and 4 passes, 525 of 527 top tokens like llama.cpp's, all 482 with a lead of 0.5 or more. |
| muse-glimmer | 3 | built, small model like llama.cpp's; no real file yet. |
| inkling2_loop (Inkling-2-Mini), inkling2 | 2 | inkling2_loop checked (12-28): the real Inkling-2-Mini UD-Q2_K_XL on CUDA, 317 of 320 tokens like llama.cpp b13714's, all 299 with a lead of 0.5 or more; with pictures 5 answers equal or parting at leads of 0.12 or less. 55 ms a token on the RTX 4070 (97 before the attention over the depth got its own kernel); 1,500 tokens are read in 11 s: slow, to find out why. inkling2 itself: small models only. |
| qwen3vl | 2 | text part checked: Qwen3-VL 2B; with experts a small model like llama.cpp's. Its vision tower: checked with Qwen3-VL 4B (12-28). |
| qwen3 | 2 or 3 | checked, on the batch decoder |
| qwen2, llama | - | checked, on the batch decoder |
| qwen3moe | 1 | checked: the first 8 blocks of Qwen3 30B-A3B, 96 of 96 steps. The whole model has not run yet. |
| lfm2moe | 1 | checked: LFM2-8B-A1B, 94 of 94 steps. |
| hunyuan-dense | 1 | checked: Hy-MT2-1.8B. |
| granitehybrid (Granite 4 H), falcon-h1, mamba2 | 1 | built: Mamba 2 in place of the heads, beside them, or alone. Checked: Granite 4 H 350M (93 of 96 steps), Falcon-H1 Tiny 90M (92 of 96, near ties), Mamba 2 130M. |
| nemotron_h, nemotron_h_moe (Nemotron 3, Nemotron-H) | - | built: blocks of one part each, experts without a gate; three small models like llama.cpp's. Checked: Nemotron 3 Nano 4B, which has no experts. Their widths (2688, 1856) are no multiples of 256, so their experts run one after the other: a grouped product for types with blocks of 32 would make a token faster. |
| spark2_5 (Spark-X2.5, X2.6) | 3 | built (a gate for each head, windows with a rotary width of their own, exact GELU). Checked: Spark-X2.6 4B. |
| lfm3 (LFM3-1.7B) | - | built (LFM2's convolutions, a gate for each head, norms behind both parts, windows with a rotary base of their own). Checked: LFM3-1.7B. Its decision models (`attention.causal` false) are refused. |
| minicpm5_moe (MiniCPM5-15B-A2.5B) | - | checked: its first 10 blocks, 76 of 77 steps (at the other one the two likeliest tokens lie 0.03 apart). |
| qwen2vl (Qwen2-VL, Qwen2.5-VL, UI-TARS) | - | checked: Qwen2.5-VL 3B, with pictures (12-28). |
| k2-horizon | 1 | built (norms over groups of values, a softplus gate on the attention, norms with weights for each head, experts with a sigmoid). Checked: K2-Horizon 4B, without experts. Not built: MoVA, the values of its 36B model, which come from 4 of 64 routed matrices. |
| bert, nomic-bert, nomic-bert-moe, gemma-embedding, gemma-embedding2 (vectors and rerankers, `GgufEmbedder`) | - | checked against the originals in PyTorch: bge-small, mxbai-large, bge-m3, MiniLM, bge-reranker-v2-m3, Nomic Embed 1.5 and 2, EmbeddingGemma 1 and 2; Qwen3-Embedding and Qwen3-Reranker too. Files leave parts out: a bias behind the experts of Nomic 2, the dense layers of some EmbeddingGemma files. |
| eurobert | - | built, a small model like llama.cpp's; no real file yet. |
| jina-bert-v2 | - | built (attention with a bias that grows with the distance), two small models like the original's; no real file yet. |
| deepseek41, nemochonk | 1 each | not read yet |
| lfm2 | - | 1.2B ran, but until 5.8.85 without the factors of its last norm (`token_embd_norm`, about 2.5) and without the window its files may set: the small models showed both. Since then the real LFM2.5-1.2B gives llama.cpp's log-probabilities: 0.0015 apart on average, 0.012 at most (F16; Q4_K_M against llama.cpp on the unpacked weights 0.016). |
| gemma3 | - | 270M checked, larger ones not tried. Runs of spaces were tokenized wrongly in 5.8.85, fixed on master. |
| gpt-oss | - | 20B checked, on master (5.8.85 leaves out the attention sinks of llama.cpp's files) |
| mistral3, gemma, gemma2, granite, granitemoe, minicpm, internlm2, arcee, smollm3, olmo2, exaone4, phi3, nanbeige, ernie4_5 | - | checked: Ministral 3 3B, Gemma 2B, Gemma 2 2B, Granite 3.3 2B, Granite 3.1 1B-A400M, MiniCPM4 0.5B, InternLM2.5 1.8B, AFM 4.5B, SmolLM3 3B, OLMo 2 1B, EXAONE 4 1.2B, Phi-4-mini, Nanbeige 4.3 3B, ERNIE 4.5 0.3B: all steps like llama.cpp's. |
| glm4, qwen2moe | - | checked: the first 16 blocks of GLM-4 9B (73 of 73 steps), the first 8 of Qwen1.5-MoE (96 of 96). |
| seed_oss, muse-glimmer | - | checked: the first 5 blocks of Seed-OSS 36B (96 of 96 steps) and of Muse Glimmer 1.5 30B (73 of 73). |
| mistral | - | built, small models like llama.cpp's; no real file on record. |
| deepseek2 (GLM-4.7-Flash, GigaChat 3.1) | - | built: latent attention, one K/V row a token; three small models like llama.cpp's, and the first 8 blocks of GLM-4.7-Flash (96 of 96 steps). Files with `attn_kv_b` in one piece (from before May 2025) are refused. |
| qwen3next (Qwen3-Next 80B-A3B, Qwen3-Coder-Next) | - | built: Qwen3.5's delta net with the value heads of a key head side by side, both forms of its files; two small models like llama.cpp's, and the first 4 blocks of Qwen3-Coder-Next (96 of 96 steps). |
| flint (40B) | - | built: sinks for each head, windows and turning by two lists of the file; two small models like llama.cpp's; no real file yet. |
| bailingmoe3 (Ling 3), kimi-linear, hy_v3 (Hy-MT3) | - | built: a delta net that fades for each channel, latent attention, experts chosen by groups; two small models of each like llama.cpp's; no real file yet. Ling-3.0-flash is refused: it limits the factors of its MLPs. |
| gemma3n (Gemma 3n E2B, E4B) | - | built (four streams of rows, embeddings for each block, gates cut in the first ten blocks), a small model like llama.cpp's; no real file yet. Its towers for pictures and sound are not built. |
| mistral4, llama4, laguna | - | not built |

Six of the hundred do not name a kind.

## Files of Ollama's registry

Worf read the headers of 40 popular models there on 2026-12-26 (5.8.86-local.4): 38 have a kind that the engine builds. What was missing:

| What | State |
|---|---|
| Files of Ollama's own converter use other names for keys and tensors: `mistral3.rope.scaling.beta_fast` (ministral-3), `olmo3.*`, `dense.0` (embeddinggemma), `ffn_latent_in` (nemotron_h_moe), `rope.global.freq_base` (early gemma3) and others; some leave out what Ollama's engine knew. | renamed where a header is read (`OllamaFiles`), by the rules Ollama itself uses to rewrite them. Next: ministral-3 3B and 8B against a reference. |
| The same for GLM-4.7-Flash (`glm4moelite`), whose `attn_k_b` and `attn_v_b` lie in one tensor | open, together with the old DeepSeek files (`attn_kv_b`) |
| nomic-embed-text | built and checked since (`GgufEmbedder`) |
| deepseek-r1, mistral, phi3, phi4-mini, granite, tinyllama, llama2, falcon3, olmo2, llava carry a template that was not read: asked in ChatML | done: the file's own template is run |
| gpt-oss, ministral-3 and lfm2.5 have no template in the file; Ollama keeps it beside the model | open: a template of ours, chosen by the control tokens in the vocabulary |
| codellama:7b has none either, and nothing in the file says whether it is a chat model | open: the caller has to be able to name the format |
| Ollama's files hold the tower for pictures in the same file (`v.*`, `mm.*`) | open, with the vision towers |

## By downloads

On 2026-12-25 the 2,000 most downloaded GGUF repositories were counted by the downloads of the last month (703 million): 57 % are of a kind that was checked with a real file, 15 % of one that is expected to run, 28 % of one that does not run
(speech, pictures and vision towers among them) or cannot be told from outside.

| Kinds that do not run yet | Downloads, millions | |
|---|---|---|
| nemochonk (95B), deepseek41, deepseek4, glm5-next, glm4moe, hy_v4_flash | 7.8, 7.4, 3.1, 2.6, 1.7, 0.9 | too large for the devices this library is for |
| dflash | 7.8 | drafts for another model |
| bert, gemma-embedding, nomic-bert | 5.7, 0.4, 0.4 | built and checked since (see above) |
| lfm3, qwen2vl, minicpm5_moe | 4.0, 3.9, 0.7 | built since (see above) |
| qwen3next (80B), bailingmoe3 | 2.4, 1.7 | built since (see above) |
| flint | 0.5 | built since (see above) |
| mistral4, laguna | 0.5, 0.4 | later |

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
| word splits `inkling2`, `spark2_5`, `seed-coder`, `tekken-num3` | Inkling, Spark, Seed-OSS | done, with 25 others of llama.cpp |
| a single tensor over 2 GB | the output matrix of a 27B model in F16 | open |
| kinds | dflash and gemma4-assistant (drafts for another model), nemochonk, deepseek41, eagle3, gemma3n, glm5-next | open |

## Order

1. On a card with 12 GB: qwen35 9B, gemma3 4B, ministral-3 (mistral3), then qwen35moe and gemma4 26B-A4B, against llama.cpp.
2. MoVA of k2-horizon (`attn_v_gate`, `attn_v_exps`); the speed of Inkling-2-Mini.
3. The other kinds that are not known: for each a look at its description and at llama.cpp (MIT) first, then a small file built for the test, then the real one.
