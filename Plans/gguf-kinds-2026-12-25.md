# GGUF models: which kinds run, and what is missing

Asked for on 2026-12-25, after Worf ran BrainSpawn with ILGPU.ML 5.8.85 on a GeForce 940MX (2 GB) and counted the kinds (`general.architecture`) of the 100 most downloaded GGUF repositories on Hugging Face that day.
A kind counts as **checked** only when a real file gave the tokens of llama.cpp, Ollama or PyTorch.

## Work on the engines

| # | What | State |
|---|---|---|
| 1 | The general engine reads a long prompt in parts. Today only the batch decoder (qwen2, qwen3, llama) and mixtures of experts do; lfm2, gemma3, gemma4 and qwen35 run it in one pass: about 1,700 tokens of LFM2 1.2B reset the driver of the 940MX. The parts have to fit a slow card: by the time they take, not only by a number of tokens. | open |
| 2 | Logits of the last position only. 1,700 tokens of Gemma 3 270M were 1.8 GB of logits. | on master, not in 5.8.85 |
| 3 | Q5_K for matrices and embedding tables: files named Q4_K_M of qwen35 have it. | on master, not in 5.8.85 |
| 4 | One answer from the header alone: does this kind run, checked or only expected to, on which engine, and can the types of all its tensors be read (a file's name does not say). Loading an unknown kind says so: today the builder makes a graph of any file, and the answers can be nonsense. | open |

## Kinds

The number is how many of the 100 most downloaded repositories have the kind.

| Kind | Of 100 | State |
|---|---|---|
| qwen35 (Qwen3.5, Qwen3.8 27B, 9B) | 28 | 0.8B checked, with pictures. Larger ones not tried: the 9B at Q4_K_M on a 12 GB card is the next to check. |
| qwen4exp (Qwen4 35B-A3B) | 20 | checked, on master, not in 5.8.85 |
| gemma4 | 7 | 12B, E2B and E4B checked (E2B and E4B on master, not in 5.8.85). In 5.8.85 3 to 6 % of the tokens of documents and code are wrong (the list of merges was ignored), fixed on master. The 26B-A4B and the 31B not tried; the 26B-A4B is a mixture of experts, which this kind has no path for that was ever tested. |
| qwen35moe (Qwen3.6 35B-A3B) | 6 | not tried. qwen35's blocks and the routed experts both exist; what the file adds is to be read from llama.cpp first. |
| muse-glimmer | 3 | not known to the library |
| inkling2_loop | 2 | not known to the library |
| qwen3vl | 2 | not tried as a GGUF file |
| qwen3 | 2 or 3 | checked, on the batch decoder |
| qwen2, llama | - | checked, on the batch decoder |
| qwen3moe | 1 | not tried; the experts have a path (shared expert included) |
| lfm2moe | 1 | not tried |
| deepseek41, hunyuan-dense, k2-horizon, nemochonk | 1 each | not known to the library |
| lfm2 | - | 1.2B checked |
| gemma3 | - | 270M checked, larger ones not tried. Runs of spaces were tokenized wrongly in 5.8.85, fixed on master. |
| gpt-oss | - | 20B checked, on master (5.8.85 leaves out the attention sinks of llama.cpp's files) |
| mistral, mistral3, gemma, gemma2, gemma3n, granite, granitemoe, llama4, phi | - | named in the graph builder, no real file on record. Until one is checked they count as not tried. |

Six of the hundred do not name a kind.

## Order

1. Items 1 and 4 above.
2. On a card with 12 GB: qwen35 9B, then gemma3 1B and 4B and a mistral, against llama.cpp.
3. qwen35moe, then gemma4 26B-A4B: both reuse the experts of Qwen4.
4. The kinds that are not known: for each a look at its description and at llama.cpp (MIT) first, then a small file built for the test, then the real one.
