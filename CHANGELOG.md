# SpawnDev.ILGPU.ML Changelog

Notable changes per release. Pre-stable; API will change between preview drops.

## 5.8.91 (not released)

- **CUDA: a chat's K/V store grows with the chat beside a pool of experts** (`GgufGenerator`). It has the addresses of the longest chat from the start and memory for the first 4,096 tokens; the experts have the rest until the chat needs it, and
  get it back when a much shorter one begins. Nothing is copied, recorded steps stay valid. Tests `GrowingStore_SameBits`, `GrowingStore_TakesRowsFromAFile`.
- **Long texts are read up to 13 % faster by a mixture of experts that does not fit on the card** (CUDA, `GgufGenerator`). For a prompt of 8,192 new tokens or more the experts' pool lends memory, so that it is read in parts of 8,192 tokens instead of
  1,024, and has it back before the answer begins. Qwen4-35B-A3B Q4 on an RTX 2060, 32,637 tokens: 56.1 -> 49.7 s, with drafts 60.8 -> 52.6 s, the same answers. Env
  `GGUF_MOE_LONG_PART=0` turns it off. Test `GrowingStore_LendsToALongPrompt`.
- **Qwen4's attention over its lists of key blocks is 4 to 5 times as fast in long prompts on NVIDIA cards** (RTX 20 series on; `FusedAttentionKernel.ListedCores`, tensor cores, fp16 store). Each position reads 2,051 keys of its own, and every query head read them
  alone; now the eight heads that share them read them once. RTX 4070, 8,192 positions: 76.7 -> 16.4 ms a block. Queries and weights are rounded to fp16, as in other models' prompts. Env `GGUF_ATTN_LISTED_CORES=0` turns it off.
  Test `FusedAttention_KeyList_OnTensorCores_MatchesFp64`, times with `tools/llm-bench/listed_cores_bench.cs`.
- **Another question about the same long text does not read the text again** with models that keep states (Qwen3.5, Qwen4, LFM2, Mamba 2). The place shortly before the end of a long prompt is kept, and so is the one behind the answer before. Qwen4 with a text
  of 100,349 tokens: 246 -> 2.3 s to the first word. Where experts have to be brought, the places are kept without a pass through the model of their own. Tests `GgufGenerator_KeptStates_ReadNoSystemTextTwice`, `KeptStates_InsideAPrompt_SameBits`.
- **Fixed: after a very long chat no picture could be looked at** with a mixture of experts that does not fit on the card (CUDA, `GgufGenerator.AddVisionAsync`: "a step needs 8"). The chat had the experts' memory, and gave it back only at the first step of
  the next one. Now it makes way for the part of the model that sees; `contextGoes` is called before, to keep it. New: `ForgetContextAsync`, and `VisionFitsBeside(tokens)`, which says whether that part should go again before such a chat is read.
- **Saved contexts: what would be saved, and for which prompt they are of use**: `GgufGenerator.ContextTokenIds`, `KeepsStates`, `GoesOnFrom(prompt)` and `PrefixToSave(tokens)`, for a program that keeps several long chats on the disk.
- **Fixed: a prompt whose parts have more different lengths than the session keeps compiled graphs for** could end with an `ArgumentNullException`, when its parts pass the blocks together (experts that are not all on the device).
- **A page can use the models that are already on the user's computer, without a download or a copy** (`OpfsModelCache.LinkAsync`). The user chooses a file or a folder, its files become entries of the cache, and everything above reads them where they are: after a
  reload too, in every worker, from `showDirectoryPicker`, `showOpenFilePicker` or a drop (Chrome, Edge). `LinkForThisVisitAsync` does it with a File from `<input type="file" webkitdirectory>`, for Firefox and Safari on a computer, until the page ends; needs SpawnJS
  3.0.26. Files without a known repository get names (`UserFiles`) that no request ever carries. `ModelLinkException` says when the browser wants to ask again, or the file has changed or is gone. No download, trim or clear touches the user's file.
- **Fixed: in a shared worker, reading a stored model of more than about 0.5 GB to find out its version ended with "Out of memory"** (`IModelSource.HashStoredAsync`, "Check for updates"). No other worker can be
  started there, and .NET's own SHA-256 keeps the whole file in memory in a browser. The hash runs part by part on that thread now (`Sha256` of SpawnJS 3.0.26).
- **Qwen 3.6 35B A3B writes about 4 % faster on a card that does not hold all its experts** (CUDA; UD-Q4_K_XL with drafts on an RTX 2060 12 GB, 32,768 tokens of context: 45.0 -> 47.5 tokens a second, the same tokens). Most of it: the card begins
  right behind the router's readback (`MoEOperator.FlushBehindReadback`). Windows' driver holds launches back while the host goes on with more, and the card stood idle for 140 to 250 us a block. The router's scores go straight to page-locked memory.
- **Products over Q8_0 rows are 15 to 19 % faster on an RTX 2060** where their groups have 64 threads: they reserve the shared memory that they use, no longer that of 256 threads, which the card takes from its cache (2048 -> 12288: 121 -> 103 us). Same
  bits; Q4_0 0 to 8 %, the others as before. Test `ShapedRows_TheSharedMemoryThatFits_TheSameBits`.
- **A newer version is also noticed by its size.** `IModelSource.CheckForUpdatesAsync` says `Newer` for a stored file whose sha256 nobody recorded when the published one has another size; until now that stayed `Unknown`, and the file had to be read
  through first (Worf, Dory 2.0's replaced files).
- **Faster writing with Qwen3.5 (and the other delta nets): fewer steps between the kernels.** The convolution moves its history on in its own launch instead of by three copies a layer; a head's query and gate are read where they lie, without a Split (`NormFirstHalf`,
  `GateSecondHalf`, formed by `StepFusion`); a Slice that takes everything is its input; the sum of two values is one launch without a copy before it. Qwen3.5 0.8B on an RTX 4070: 347 -> 273 operations a token, 520 -> 541 tokens a second; Qwen3.5 9B 81.5 -> 82.1 by the first of them.
  The same bits. Env `GGUF_CONV_MOVES=0`, `GGUF_HALVES=0` are the A/B.

- **CUDA: a token's queries and keys are normed and turned in one launch** instead of three (`NormTurnPair`, formed by `StepFusion`; models with norms on queries and keys: Gemma 3 and 4, Qwen3.5): 3.85 -> 1.85 us a layer, 0.3 to 1 % more tokens a second
  (RTX 4070: Gemma 3 4B 153 -> 155, Gemma 4 E2B 225 -> 226.6, Qwen3.5 0.8B 538 -> 542). The same bits. Env `GGUF_NORM_TURNS=0` is the A/B.

- **Chats with Qwen3.5 are written much faster when their tokens are drawn** (`Strategy = "top_p"` or `"top_k"`, as in every chat; RTX 4070, Qwen3.5 0.8B, a story at top-p 0.95 and temperature 0.8): in Chrome 137 -> 337 tokens a second, on CUDA 320 -> 460, the same text.
  The device draws from up to 4,096 tokens itself (`DeviceSampler.WideCap`; 64 until now, and the host drew the others after reading all scores back), and models with running states (Qwen3.5, LFM2) run a step ahead for drawn tokens too. Tests `DeviceSampler_DrawsFromWideNuclei`,
  `GgufGenerator_StepsAhead_SameTokens`. DemoConsole: `GGUFDRAWS`.
- **WebGPU: Qwen3.5 0.8B writes 294 -> 377 tokens a second in Chrome** (the best token each time, behind 256 tokens): Q5_K matrices times one token use packed dot products with inputs in 8 bits, like llama.cpp (less than half the time), and the four products of a delta net run in one launch. Tests `PackedTokenQ5K_MatchesTheSumOfRoundedInputs`,
  `PackedDelta_MatchesTheSumsOfRoundedInputs`.
- **Fixed: the host's top-p draw added up probabilities in single precision**, and a nucleus of some hundred tokens ended up to three tokens early (2E-4 of its mass). A seeded answer can differ from 5.8.90's from such a draw on.

- **The chat memory in 8 bits, for long chats: `KVCachePrecision.Q8`** (`GgufGenerator.CreateAsync(..., kvPrecision:)`). The store has llama.cpp's `q8_0`: 32 values share a step, 8.5 bits a value, 53 % of 16 bits. The attention kernels of CUDA, OpenCL and WebGPU read
  it where it lies, a prompt on CUDA's tensor cores with the bits of a 16-bit store of the same values. RTX 4070, Qwen3.5 0.8B, Gemma 3 4B and Gemma 4 E4B against 16 bits: prompts at 97 to 100 % of the speed; writing up to 0.8 % slower behind 260 tokens, 1 to 3 % faster behind 4,000.
  Qwen4 35B A3B on an RTX 2060, whose experts get the memory: behind 118,000 tokens 41.6 -> 35.1 ms a token (one run), and a saved chat of 41,000 tokens 1,000 -> 587 MB.
  The answers move as they do with llama.cpp's rounding (KL against 32-bit floats 6E-5 to 7E-4 behind 1,000 tokens; 16 bits: 5E-8 to 3E-6), so 16 bits stay the default. Models whose scores are changed (Gemma 2, Inkling 2), heads that do not fill blocks of 256 values, the batch decoder and the other backends
  keep 16 bits; `gen.KvPrecision` says what is used. In a browser prompts are read by slower kernels from it. Tests `EightBitStore_GgmlsBytes_ReadAsTheirValues`, `EightBitStore_Models_GiveWhatRoundedRowsGive`. DemoConsole: `GGUFSPEED ... kv=q8`, `GGUFKVDIST ... stores=store8`.

**Fixed**

- **CUDA: one token times a Q6_K matrix gives the same bits whatever ran before it.** A kernel that rounded the row itself took one step for 16 inputs, a row that the launch before had rounded has one for 32, and which of the two ran depended on earlier calls and on where the buffer pool put the row. Both take 32 now, as for Q4_K and Q5_K.
  The difference was in the last bits of 16-bit rounding. Test `RowPairs_SameBits`, which allowed it until now.

**Faster**

- **CUDA: one token times a wide Q6_K matrix, 2 to 10 % less time** where the launch before does not round the row (8192 -> 2048: 36.4 -> 32.7 us on an RTX 4070). It had a rounding launch of its own, which pays for Q4_K and Q5_K only.

**Tools**

- DemoConsole `GGUFCUTS`: reads the same prompt in parts of other sizes and says how far the scores of the next token move, over the whole vocabulary. The same parts twice have to give the same bits.
- DemoConsole `GGUFREPEAT`: reads a text several times and names the first step whose bits differ; `junk=<byte>` fills the free memory before, to find reads of memory nobody has written. `GGUFKVDIST` has 8-bit stores with other scales and with a rotation before (`q8b<n>`, `t8b<n>`).

## 5.8.90 (2027-01-01)

**New**

- **When each sentence was said, for subtitles.** `SpeechRecognitionPipeline.Timestamps = true` makes Whisper write its times with the words, by the rules of OpenAI's own decoder, and fills `TranscriptionResult.Segments`; `ParakeetTdtPipeline`
  always fills it, to 80 ms. On the test sound both sentences get the times that OpenAI's program gives. `GpuArgMax.ArgMaxWithAsync` reads the best entry and a part of the row in one go. Tests `SpeechTimes_*`, `Pipeline_Whisper_Timestamps_TwoSentences`,
  `Pipeline_Parakeet_Timestamps_TwoSentences`.
- **Whisper's spectrum on the device is ten times as exact** (the error against the exact transform was up to 1.7E-3, now below 2.5E-4): the angles are reduced to one turn before they become 32-bit numbers.
- **A prompt can be read in parts that fit the memory that is left:** `GgufBatchDecoder.PromptWithinBudget`, for an iPhone, which ends the page of a program that holds more. Qwen2.5 1.5B Q4_K_M works with 180 MB for 1,024 tokens at once and with 23 MB for 128.
- **The next token is chosen six times as fast in the browser:** `GpuArgMax` works in groups there too. Chrome, RTX 2060, 151,936 values: 105 -> 16 microseconds.
- **Prompts are read faster in the browser:** the inputs of a prompt's products are rounded to 8 bits, as llama.cpp and Unsloth round them, which halves the products and nearly halves the inputs to load. Chrome, 1,024 tokens: Gemma 4 E4B Q4_K_M 2,198 -> 3,250 tokens a second on an RTX 4070, 640 -> 1,262 on an RTX 2060 (Qwen3 4B Q4_K_M there 471 -> 890);
  E2B Q4_0 7,637 -> 10,018 and 2,819 -> 3,741. `FusedDequantMatMul.Rounding = ProductRounding.Exact` (env `GGUF_ROUNDING=exact`) keeps the 16-bit inputs. Matrices of fewer than 262,144 weights keep them in any case.
  The answers are level with llama.cpp's rounding, measured against 32-bit floats over 14 texts: Qwen3 4B 0.99 times its divergence (95 % 0.93 to 1.05), Gemma 4 E4B 0.97, 0.70 to 1.35.
- **Long prompts are read faster in the browser: attention in pairs of fp16.** Queries and weights of a prompt's attention lie two in a word, so that a load serves twice as many products: loads are the limit in Chrome. The attention of
  512 tokens behind 1,280 on an RTX 4070: heads of 128 2,702 -> 2,001 us, of 256 1,712 -> 1,152, of 64 1,722 -> 1,176. Whole models, 4,000 tokens: Qwen3 4B Q4_K_M 1,556 -> 1,787 tokens a second, Gemma 3 4B 2,411 -> 2,516, where attention is a
  smaller part. Needs fp16 in shaders; `GGUF_PROMPT_PAIRS=0` switches it off.
  Another 12 % less since these kernels write their output in fours and check the window with one comparison (1,908 -> 1,675 us for heads of 128 on an RTX 4070): the shader compiler sees then that a row begins at a multiple of four.
- **Gemma 4 reads long prompts faster in the browser:** the attention of its global layers (heads of 512) runs on the kernels for prompts too, and no longer in slices of 128 tokens. 512 tokens behind 3,072, a layer of E2B in Chrome: 48.4 -> 15.1 ms on an RTX 2060,
  13.2 -> 5.3 on an RTX 4070. Whole prompts of 4,000 tokens: E2B Q4_0 2,618 -> 3,723 tokens a second on the RTX 2060, 7,624 -> 9,773 on the RTX 4070; E4B Q4_K_M 2,853 -> 3,208 there.
- **A prompt in the browser waits once for the device, not twice:** a decode step that is not replayed ended with a wait for its completion, before the read of its result waited again (`InferenceSession.SkipCompletionWait` reached only `RunAsync`). Found by Tuvok.
- **Products over weights of 16 bits are up to 2.5 times as fast** where they are large: they run on the 128 x 128 tile that products over 32-bit weights have, with the same bits. Gemma 4 E2B's per-layer projection on an RTX 2060: 16.3 -> 6.4 ms in Chrome, 12.6 -> 5.5 on CUDA; its prompts of
  4,000 tokens 3,723 -> 3,860 a second in Chrome.
- **Less device memory for a chat in the batch engine (Qwen, Llama, SmolLM, Mistral):** the scratch of earlier, shorter prompts goes when a longer one needs more, and buffers that the joined matrices never write are not made: 60 instead of 104 KB for
  each token of a part of a prompt in Qwen3 0.6B. On an iPhone that model held 1,400 MB after a few questions, 1,080 of them weights and the chat's memory.
- **Loading a model on an iPhone holds less memory beside it:** the pieces of a large matrix wait for the device too (up to 183 MB of Qwen2.5 1.5B's output matrix were on their way at once, 80 at most now), and on a page without shared memory the
  array of each piece is given back as soon as it is written, instead of 1 GB of them waiting for the browser's garbage collection. The weights of sessions (speech), of picture and 3D models, and Gemma 4's per-layer table wait for the device there too; they never did.
- **Short prompts are answered sooner in the browser.** A prompt of few tokens was cut into too few pieces to keep a card busy; it gets smaller ones now (16 rows x 16 outputs, or 32 x 24, instead of 64 x 32). Chrome on an RTX 2060, until the first word: Qwen3 4B Q4_K_M 78 -> 48 ms after 16 tokens, 103 -> 88 after 64.
- **A model that is dropped for another one is gone before the next one loads (Safari, iPhones):** `ModelResidency` waits for the device behind the drop as well. WebKit gives the memory of destroyed buffers back only in such a wait
  (SpawnDev.ILGPU 5.4.104), and a phone that held both models froze.
- **Fixed: a tool call whose brackets close in the wrong order was shown as text.** Qwen3 0.6B ends a call whose last argument is a list with `"}]}`. It is a call again when it is valid JSON with the brackets in order and names a tool that was offered. Found by Worf
  (BrainSpawn).
- **Fixed: 2 to 63 rows times a matrix of 16-bit floats took as long as they were many,** on every backend: one output at a time, where a prompt of 64 rows had a kernel that computes in blocks. Gemma 4 E4B has one such matrix; for 40 rows the product took 25.6 ms on an RTX 2060 and takes 2.1. Both together: 195 -> 156 ms until the first word. The same goes for such products with a bias or an activation.
- **Qwen3.5 reads prompts faster on NVIDIA cards (CUDA):** 0.8B Q4_K_M on an RTX 4070, 4,000 tokens: 19,830 -> 23,890 tokens a second, 256 tokens: 14,690 -> 16,800. The gated delta net sends its loads off several at a time, the convolution in front of it computes four tokens a thread, and Q5_K matrices take a prompt's inputs in 8 bits, as Q4_K's do since 5.8.89
  (0.57 to 0.99 of the time in 28 sizes; for every model with Q5_K weights). The answers stay closer to the unrounded ones than with llama.cpp's rounding (Qwen3.5 0.8B, eight texts, mean KL divergence 1.2E-4 against 4.7E-4). `ProductRounding.Exact` brings back 16 bits.
- **Q6_K matrices for a written token (CUDA, cards from the RTX 30 series on):** the row is rounded to 16 bits in the kernel, as for Q4_K and Q5_K: 0.78 to 0.98 of the time in twelve sizes. SmolLM2 1.7B Q4_K_M on an RTX 4070 writes 289 -> 301 tokens a second (with another kernel for its 8192 -> 2048 Q4_K matrices).
- **One launch fewer in each delta net layer of a written token:** the convolution and the norms of the queries and keys run together, with the same bits (Qwen3.5 0.8B on an RTX 4070: 446.7 -> 453.2 tokens a second).
- **Matrices of different types that read the same input, in one launch (CUDA):** the four of a Qwen3.5 delta net layer (Q5_K, Q4_K and twice Q8_0) for a written token. Qwen3.5 0.8B on an RTX 4070: 450.8 -> 488.0 tokens a second. Behind 4,000 tokens 429.5 -> 460.1. Qwen3.5 9B, whose wider rows keep a launch a matrix, reads 256 tokens at 3,407 instead of 3,192 tokens a second, with 72 graph steps fewer. `FusedDequantMatMul.MixedRows` or `GGUF_MIXED_ROWS=0` is the A/B.
- **Attention of a written token where every head has keys of its own (CUDA, heads of 64, 16-bit stores):** a kernel of its own, a warp for 64 keys. SmolLM2 1.7B on an RTX 4070 writes 300.9 -> 321.0 tokens a second behind 256 tokens and 188.3 -> 209.2 behind 4,000. `GGUF_ATTN_OWN_KEYS=0` is the A/B.
- **Position rotation (RoPE) of a prompt:** the table of sines and cosines serves all layers of a run that ask for the same one, carries Mistral 3's stretch by position (queries and keys then go in one launch again), and on CUDA four pairs go a thread. The same bits, but for the stretch, which is now multiplied into the table (within 5E-6 in the test). Ministral 3 3B reads 256 tokens about 1 % faster on an RTX 4070 (8,080 -> 8,169 a second, two runs each), Mistral 7B and Llama 3.2 3B within the spread of the runs. `GGUF_ROPE_WIDE=0` and `GGUF_ROPE_KEEP=0` are the A/B.
- **Prompts with 8-bit inputs (CUDA, tensor cores of sm_80 and later), about 5 % faster and more:** the tensor cores' sums over Q4_K and Q5_K weights start at the bits of 1.5 x 2^23, so they are floats already and need no conversion, which the card does at half the rate. And Q6_K weights are read as they lie in the file (`S8Q6KRows`, 33 to 320 rows, large matrices only), with each group of 16 weights at its own scale: within 6E-8 of float64 with the same rounded inputs. RTX 4070, 256 tokens, before and after: Ministral 3 3B 8,198 -> 8,681 tokens a second, Mistral 7B 4,225 -> 4,628. Rounding of the inputs as before, llama.cpp's; `ProductRounding.Exact` is untouched. Short prompts gain most: tiles of 16, 32 and 48 rows for prompts that short, the inputs rounded by up to 1,024 threads a row, and eight bytes of weights a thread, so that an instruction touches each row of a matrix once (the L1 cache takes an address a cache line and cycle). Qwen3 4B with 16 / 24 / 40 / 64 / 256 tokens: 1,611, 2,217, 3,134, 4,561 and 7,766 tokens a second. `GGUF_ROWS8_OF_Q6K=0` turns the new Q6_K kernel off.
- **Mistral 3 (Ministral 3, Mistral Small 3.x) in the faster engine:** `GgufBatchDecoder` runs it on CUDA, OpenCL and WebGPU (`GgufBatchDecoder.Kinds`), with its YaRN and the queries that grow from position 16,384 on. Pictures stay with the session engine. Ministral 3 3B
  Q4_K_M on an RTX 4070 against llama.cpp b13729, prompts of 16 / 24 / 40 tokens: 87 / 83 / 91 -> 96 / 92 / 105 % of its speed.
- **Prompts on CUDA, one launch fewer before Q4_K products that read a layer's norm:** the norm rounds its rows for them, with the same bits. 1 to 3 % more tokens a second for prompts of 24 to 256 tokens (Qwen3 4B, Llama 3.2 3B, Mistral 7B). Env `GGUF_ROUND_AHEAD=0` turns it off.
- **Prompts on CUDA, batch engine:** the token ids and the draw's settings are handed over without waiting until the card is idle, so the program has its thread back while the prompt is read. A prompt of 40 tokens about 1 % faster with SmolLM2 1.7B; no difference with Llama 3.2 3B.
- **Batch engine: no step behind the last token of an answer that nothing but its length can end** (`IgnoreEos` and no stop tokens). Such an answer is complete one step sooner.
- **Written tokens, batch engine on CUDA cards with a large cache (RTX 40 series on):** while a small launch runs, a second stream reads 2 MB of the matrix that comes next into the card's L2 cache. RTX 4070, tokens a second behind 256: SmolLM2 1.7B 321 -> 334, Mistral 7B 93.5 -> 95.3,
  Llama 3.2 3B 184.6 -> 187.4, Qwen3 4B 145.8 -> 146.9; the same answers. `GgufBatchDecoder.FetchAhead` (env `GGUF_FETCH_AHEAD=0`) switches it off.
- **Short prompts on NVIDIA cards (CUDA, tensor cores of sm_80 and later) are read much faster, most of them as fast as by llama.cpp b13729 or faster** (RTX 4070, measured by turns): products of 9 to 64 rows over Q4_K and Q4_0, and of 9 to 32 over Q6_K, read every weight once, through a ring in shared memory, as llama.cpp's `mmq-few.cu` does
  (`MmaFew`). Of 30 measurements with prompts of 16 to 100 tokens (Llama 3.2 3B, Mistral 7B, Qwen3 4B, Ministral 3 3B, SmolLM2 1.7B, Qwen2.5 1.5B) 29 are at 100 to 124 % of its speed, one at 99, each with one length repeated; with another length each time see `Docs/language-models.md` (Gemma 4 E2B is behind there: 80 % at about 90 tokens). Gate and up of Gemma 4 E2B (Q4_0, 1536 -> 2 x 12288, 16 rows): 138 -> 61 us. `GGUF_FEW=0` switches the kernels off.
- **Prompts whose length lies between two tiles (CUDA):** products went in tiles of 128 rows, so 130 tokens took nearly as long as 256. The rows behind the last whole tile now have a launch of their own, on the kernels for few rows (Q4_K, Q6_K, Q4_0). RTX 4070, tokens a second: Qwen3 4B Q4_K_M 130 tokens 4,316 -> 5,330,
  264 5,990 -> 6,869, 520 7,152 -> 7,531; Gemma 4 E2B Q4_0 140 tokens 8,996 -> 10,945, 192 11,676 -> 14,163. `GGUF_ROWS8_REST=0` switches it off.
- **A question of another length than the one before costs less (CUDA):** its small tables are uploaded without a wait, the graph is compiled for it faster, and with Qwen, Llama and Mistral models a longer question no longer makes the next step be recorded again. RTX 4070, another length each
  time, about 350 tokens: Gemma 4 E2B 11,708 -> 14,458 tokens a second; Qwen3 4B writes 149.6 -> 154.2.
- **Gemma and Qwen3.5 on CUDA no longer wait for the card inside a prompt or a step,** only where the chosen token is read: the one stream keeps the order. With the kernels above Gemma 4 E2B reads 16 / 40 / 100 tokens at 110 / 120 / 109 % of llama.cpp's speed (before: 96 / 87 / 99 %). `ML_CUDA_DRAINS=1` brings the waits back.
- **Gemma 4 E2B and E4B: a launch fewer for each block of a prompt, on every backend:** the per-layer gate reads its part of the table itself (GeGLU with `start` and `width`, made by `StepFusion`).
- **The row of a written token is rounded once (CUDA):** the launch that writes it rounds it for the product behind it, in both engines. Qwen3.5 9B on an RTX 4070 80.3 -> 81.1 tokens a second, Gemma 3 4B 151.8 -> 152.6 from the gates alone.
- **Dory 2.0's delta net:** a layer takes 1.42 ms instead of 2.07 for 1,024 tokens (RTX 4070, the layer alone).

**Changed**

- The kernels that only CUDA runs (`MmaPacked`, `MmaS8Gemm`, `MmaKQuantGemm`, `MmaWhole`) are in the assembly SpawnDev.ILGPU.ML.Kernels, which a browser build with AOT leaves to the interpreter. `FusedDequantMatMul.W16` and `Vec4LoadMatMul.F4` are `W16` and `F4` in the namespace SpawnDev.ILGPU.ML.Kernels now.

## 5.8.89

**New**

- **The browser is twice as fast on RTX 20, 30 and 50 cards:** the products on packed dot products, until now only on for the RTX 40 series, run on every NVIDIA card from the GTX 16 and RTX 20 series on, and Gemma 4's drafts with them. Chrome on an RTX 2060: Gemma 4 E4B Q4_K_M writes 22.0 -> 54.5 tokens a second and
  reads 1,024 tokens at 501 -> 666, E2B Q4_0 43.6 -> 85.8 and 2,157 -> 2,798. Measured on the RTX 20 and 40 series; `FusedDequantMatMul.PackedRows = false` (env `GGUF_PACKED_ROWS=0`) switches them off.
- **Drafts for Gemma 4 in the browser:** four drafts and the step that checks them are recorded in WebGPU and run one behind the other, without waiting for the page. Chrome on an RTX 4070, a program of 200 tokens: E2B Q4_0 163 -> 261 tokens a second, E4B Q4_K_M 99 -> 174; RTX 2060, E2B 91 -> 127, E4B 59 -> 86. How much it is depends on how many drafts are right: E4B with another program, the RTX 4070 97 -> 142 and the RTX 2060 62 -> about 71, there nothing in the first answer.
  A text whose drafts are seldom right takes 2 to 4 % longer: whether drafts would pay again is found out between steps that go on running. The answers are the same: beside a draft model a token has the same bits whether it is computed alone or with others (`GgufGenerator.DraftModelServes` tells where that holds). Steps without drafts run ahead of the page, on CUDA too.
  Single tokens take inputs of 8 bits there, rounded as in llama.cpp: each matrix of E4B has the same error as there, measured on the model's own inputs. So the same prompt can get another answer when it is asked again, at temperature 0 too: its last token is computed alone then. `ProductRounding.Exact` gives 16 bits, and the same answer (measured with Qwen2.5 1.5B).
- **Prompts read 14 to 27 % faster on NVIDIA cards from the RTX 30 series on, with llama.cpp's rounding as the limit:** large Q4_K matrices take a prompt's inputs in 8 bits with a step for 32 values, as llama.cpp's own kernels do. RTX 4070, 256 / 1,000 / 4,000 tokens: Qwen3 4B 5,650 -> 6,830 / 5,550 -> 6,900 / 4,920 -> 5,965 tokens a second, Gemma 4 E4B 7,025 -> 8,080 / 7,830 -> 9,640 / 7,530 -> 9,130, Gemma 3 4B 6,270 -> 7,510 / 6,230 -> 7,870 / 6,080 -> 7,550.
  Prompts of 33 to 64 tokens as well, 40 / 48 / 64 tokens: Qwen3 4B 2,190 -> 2,560 / 2,310 -> 3,000 / 3,040 -> 3,870, Gemma 4 E4B 1,960 -> 2,210 / 2,290 -> 2,630 / 3,040 -> 3,500.
  Q6_K, Q8_0 and Q4_0 matrices too, from about 320 to 450 tokens on by their size: they are written out as 8-bit whole numbers first (Q6_K's weights are rounded a little by it, the others not at all). At 4,000 tokens: Qwen3 4B 5,980 -> 6,320, Gemma 4 E4B 8,900 -> 9,430, Gemma 3 4B 7,550 -> 8,090, Ministral 3 3B 7,040 -> 7,670, Mistral 7B 3,810 -> 4,080, Gemma 4 E2B Q4_0 20,100 -> 25,600; E2B with 400 tokens 14,500 -> 17,500.
  The answers stay closer to the unrounded ones than with llama.cpp's rounding (mean KL divergence, eight models, 13 pairs of model and text: about 3 times on average, no closer in one pair; a single text can come out twice as high or low by chance), because single tokens and small matrices keep inputs of 16 bits or more. `FusedDequantMatMul.Rounding = ProductRounding.Exact` (env `GGUF_ROUNDING=exact`) brings back the kernels of before.
- **Long prompts read up to 8 % faster again on NVIDIA cards (CUDA):** the attention of a prompt goes from the store of keys and values straight into the tensor cores, without a stage in shared memory, and adds the values up in 16 bits as llama.cpp does (`ProductRounding.Exact`: in 32 bits). With Qwen3 the norms of the heads, their rotation and the store run in one launch, with the same bits.
  RTX 4070, 4,000 tokens: Qwen3 4B 6,340 -> 6,820 tokens a second, Llama 3.2 3B 8,640 -> 9,080, Ministral 3 3B 7,670 -> 8,020, Mistral 7B 4,090 -> 4,210, SmolLM2 1.7B 14,600 -> 15,260, Qwen2.5 1.5B 16,400 -> 17,150, Gemma 4 E2B Q4_0 26,370 -> 27,080, Gemma 3 4B and Gemma 4 E4B 1.5 %.
- **The browser writes 3 to 11 % faster again, with llama.cpp's rounding as the limit:** on the cards with packed dot products a written token's inputs go into the large Q4_K, Q6_K and Q4_0 products in 8 bits with a step for 32 values, as in llama.cpp's own kernels, and Q6_K, until now without them, runs on packed dot products too.
  Chrome on an RTX 2060: Gemma 4 E4B Q4_K_M 54.5 -> 60.6 tokens a second, E2B Q4_0 89.6 -> 92.2. `ProductRounding.Exact` brings back 16 bits.
- **Fewer launches a token in the browser:** the norm in front of a block's large matrices rounds its result for them in the same launch (Gemma 4 E2B in Chrome on an RTX 2060: 810 -> 740 launches a token, 95 -> 97.5 tokens a second). Same bits.
- **A page answers sooner after it is loaded:** the weights are read ahead by several workers while the ones before go to the card, the batch engine (Qwen, Llama) keeps its shaders from one visit to the next as the other engine did, and the tokenizer is made while the weights come. Chrome on an RTX 4070, model stored, the first word after a page load: Qwen3 4B 7.2 -> 2.6 s, Gemma 4 E4B 6.3 -> 4.9, Gemma 4 E2B 5.1 -> 3.4. Reading ahead needs a page with shared memory (COOP / COEP headers); without it everything loads as before.
  In Safari a load waits for the device every 64 MB: a phone keeps a copy of everything that is still on its way, and an iPhone 17 could lose its device at the end of Qwen3 0.6B's first load without it (4 of 6 loads without the waits, 0 of 7 with them). Env `GGUF_UPLOAD_ROOM_MB` sets the distance, 0 switches it off.
- `GGUFModel.Metadata` holds the merges of a vocabulary as `GGUFStringList` (a list of strings that is decoded when it is read), its scores as `float[]` and its token types as `int[]`. `GetMetadataStringArray` and the other readers give what they gave before.
- **Answers in a given form:** `GenerationConfig.Constraint` holds an answer to a JSON schema, a grammar or a list (`TokenConstraint`: which token fits, what was written, what to leave out). Tokens are drawn on the device as before, only one that does not fit is drawn again. Both GGUF engines, drafts, and `TextGenerationPipeline`. (asked by Data)
- **A small model that drafts for Gemma 4** (Google's `mtp-*.gguf`): `draftModel` of `GgufGenerator.CreateAsync` and of the pipeline. It proposes four tokens a round, the model checks them in one step, and only its own tokens are taken: every measured answer was the one without drafts. Rounds weigh what drafts bring against what they cost on the card, and pause where they do not pay. On an RTX 4070 (CUDA) E4B writes 124 tokens a second instead of 93 over four texts, code 212;
  E2B 193 instead of 172, code 267. Steps with drafts are recorded on CUDA.
- **Gemma 4 E2B and E4B from a slow drive write at full speed from the first answer:** the per-layer table that is read into the file cache behind the load gives way to the tokens of an answer now. E2B on a network drive: 60 to 75 tokens a second for the first eight answers before, 200 now. (seen by Data)
- **Prompts over Q6_K matrices on NVIDIA cards from the RTX 30 series on:** a kernel without a barrier or a stage in shared memory, the same bits. RTX 4070, one matrix with 128 to 512 rows: 5 to 25 % less time; Q4_K_M models (Q6_K is a part of them) read 256 tokens 2 % faster.
- **Steps of two to eight tokens read a matrix once** on NVIDIA cards with tensor cores (Q4_0, Q5_K, Q6_K, Q8_0, small Q4_K; `FusedDequantMatMul.TokenRows`), and so do small 32-bit matrices on every graphics card: five tokens cost about what one costs.
- **Writing 11 to 16 % faster on NVIDIA cards (CUDA):** a word's matrices that read the same input run in one launch, norms read memory once, the attention spreads over the whole card and stays fast with long contexts. RTX 4070, 256 tokens read: Gemma 3 4B 121 -> 140 tokens a second, Gemma 4 E2B 172 -> 199, E4B 95 -> 110,
  Ministral 3 3B 149 -> 168, Qwen3-VL 4B 118 -> 136; with 4,000 tokens before it 95 -> 109.
- **Writing up to 7 % faster again on NVIDIA cards (CUDA):** the kernels for one token times a Q4_K matrix hold fewer registers and share the cores evenly, and the batch engine (Qwen, Llama) computes the attention of a step as the other engine does.
  RTX 4070, 256 tokens read: Qwen3 4B 130 -> 139 tokens a second, Llama 3.2 3B 167 -> 178, Qwen3 1.7B 198 -> 207, Gemma 3 4B 140 -> 144; RTX 2060: Qwen3 4B 78 -> 83.
- **Long contexts write faster on NVIDIA cards (CUDA):** past 1,024 tokens a step's attention runs in larger pieces, whose results take a quarter of the memory traffic. RTX 4070, Qwen3 4B behind 4,000 tokens: 112.6 -> 118.1 tokens a second, Llama 3.2 3B 145.9 -> 151.0; on the general engine 108.6 -> 119.0, behind 7,500 tokens 92 -> 103.
  RTX 2060, behind 4,000: 65 -> 70.
- **Is there a newer version of a stored model?** `IModelSource.CheckForUpdatesAsync` compares stored files with what is published for them now: same, newer, or unknown with the reason (publishers replace files under the same name and size). `HashStoredAsync` records the hash of a file that was stored without one. Small files, for which Hugging Face publishes no sha256, are compared by git's hash.
- **Prompts in the browser on RTX 40 cards** (Q4_K, Q5_K, Q6_K, Q8_0, Q4_0): 16-bit inputs on packed dot products (`FusedDequantMatMul.PromptDots`). RTX 4070 in Chrome, one matrix: Q4_K 1.3 to 2.4 times as fast from 64 tokens on, 2.3 to 4.3 times at 32; Q6_K up to twice, Q5_K 1.4 to 1.6, Q8_0 1.1 to 1.6, Q4_0 1.1 to 1.3 times.
- **A prompt's attention in the browser** (`PromptAttention`, from 32 tokens on, heads of 256 from 64): RTX 4070 in Chrome, 32 heads of 128: 512 tokens behind 1,280 take 2.5 instead of 4.6 ms, 256 tokens 0.19 instead of 0.27. The same kernel serves cards without tensor cores (OpenCL), 1.3 to 2.4 times as fast on an RTX 2060.
- **Short prompts of 9 to 64 tokens on NVIDIA cards (CUDA) read up to 2.3 times as fast:** Q4_K and Q6_K matrices run in whole numbers on the tensor cores of RTX 20 cards and later (`FusedDequantMatMul.WholeRows`; up to 40 tokens on RTX 30 and later). Qwen3 4B, 12 / 16 / 24 / 40 tokens: RTX 2060 307 -> 691, 406 -> 923, 592 -> 925, 777 -> 1,050
  tokens a second; RTX 4070 669 -> 1,186, 923 -> 1,561, 1,418 -> 2,017, 1,974 -> 2,160.
- **Gemma 4 E2B and E4B write 1 to 2 % faster on NVIDIA cards (CUDA):** the gate of the per-layer values runs in one launch, and more threads share the small 32-bit matrices. RTX 2060, E4B: 68.7 -> 69.6 tokens a second.
- **The card goes straight on to the next token on NVIDIA cards (CUDA), batch engine (Qwen, Llama) as well:** a step is queued before its token is read (`GgufGenerator.StepsAhead`), and a recorded step leaves the next position on the card itself, so nothing is copied between two steps. RTX 2060, Qwen3 4B: 84.2 -> 85.0 tokens a second.
- **Fixed: Llama and Qwen files with linear or YaRN rope scaling gave wrong answers on the batch engine** (the default for them), which read every token at an unscaled position. Linear scaling is applied now; files whose scaling also multiplies the values run on the other engine.
- **Qwen4 with experts in the computer's memory:** a short prompt computes the experts that are on the card while the others arrive. RTX 2060, new prompts of 256 tokens: Q4 170 -> 184 tokens a second, Q2 264 -> 290. (measured by Lore)
- **Qwen4 UD-Q2_K_XL and other mixtures with experts of 2 and 3 bits, prompts on NVIDIA cards:** the experts are unpacked 16 weights at a time, with the same bits. RTX 4070, a launch of 145 experts: IQ3_XXS 1,606 -> 511 us, IQ3_S 684 -> 531.
- **A prompt's norms read memory once on NVIDIA cards (CUDA).** RTX 4070, 256 tokens: Gemma 4 E4B 3,442 -> 3,577 tokens a second, E2B 6,247 -> 6,561.
- **The cores share a prompt's products evenly (CUDA):** a product whose last round of tiles was nearly empty no longer takes as long as a full one. RTX 4070, 256 tokens: Ministral 3 3B reads 10 % faster, Mistral 7B 4 %, Gemma 3 4B 2 %; others stay as they were.
- **Qwen4 reads prompts faster on an RTX 20 card:** its Q8_0 and Q5_K matrices are unpacked inside the tensor cores there too (RTX 2060, 256 tokens: Q2 308 -> 350 tokens a second, Q4 185 -> 195; Lore's measurement).
- **A prompt's feed-forward computes its activation inside the product on NVIDIA cards with tensor cores** (GeGLU, SwiGLU; `FusedDequantMatMul.GatedProducts`), with the same bits: gate and up never reach memory. RTX 4070, 256 tokens: Gemma 4 E2B 5,900 -> 6,930 tokens a second, E4B 3,470 -> 3,884, Qwen3 4B 4,643 -> 4,899.
- **A model's first runs hold far less memory on WebGPU:** at most 32 MB of a pool's buffers lie idle until the reuse plan is known (`BufferPool.IdleLimitBytes`). Depth Anything V2 in Chrome 629 -> 388 MB, its first run 4.9 -> 5.1 s; RMBG-1.4 897 -> 641 MB. (Lore)
- **Tool calls that small models write slightly wrong are read:** doubled braces (Qwen2.5 1.5B wrote 50 of 60 calls so, as its own template shows them), a tab or line end as such inside a string (Qwen3), `\<` (Ministral 3), and
  values as text where the tool declares a number, a truth value or a list (Llama 3.2). What is cut short, or can be meant in two ways, stays unread. Of 960 calls by eight models up to 4B, 673 are right instead of 489.
- `GGUFGraphBuilder.WhyDraftModelDoesNotFit` tells from two headers whether a draft model belongs to a model, as `WhyTowerDoesNotFit` does for vision towers. `GgufGenerator.TokensToKnowRounds` is public: how many tokens a warm-up has to write until the
  costs of rounds with drafts are known. (both asked by Data)
- `GGUFGraphBuilder.PictureToken` is public: the token a model's chat template writes for a picture. (asked by Data)
- **Several engines on one card (CUDA), each with an accelerator of its own or all on one:** a chat that recorded its step ended the process when another engine allocated at that moment (speech, embeddings, training). Recordings no longer concern
  other threads, two at once wait for each other, what others make on the same accelerator does not count against one, and the step waits for the accelerator's own stream first: behind other work it could start from an older state. (needs ILGPU 5.4.103; found by Worf)
- **A recording that fails is tried again** in the next answer, up to three times: the card may only have been full at that moment. Before, the chat stayed slow until the session was closed, and with a draft model an error ended the answer.
- **Short prompts on RTX 30 cards and later** (CUDA): matrices in Q5_K, Q6_K, Q8_0 and Q4_0 are unpacked inside the cores instead of being written out as 16-bit numbers first, with the same bits (`FusedDequantMatMul.Packed16`). RTX 4070, 48 / 256 tokens:
  Qwen3.5 9B 590 -> 952 / 1,721 -> 2,121 tokens a second, Gemma 4 E2B 1,657 -> 2,199 / 4,158 -> 5,597, five others 3 to 18 % at most sizes. Prompts of 9 to 64 tokens have tiles of their own: 16 tokens read 4 to 14 % faster.
  RTX 20 cards and the like (Turing): Q4_K_M models, up to 512 tokens. RTX 2060, 256 tokens: Qwen3 4B 1,338 -> 2,065, Llama 3.2 3B 1,731 -> 2,646, Gemma 4 E4B 984 -> 1,403. (measured by Lore)
- **Writing with Q5_K matrices on CUDA:** one token times Q5_K takes its inputs in 16 bits, as Q4_K does since 12-30: 2560 -> 6144 81 -> 47 us, 4096 -> 14336 211 -> 146 (RTX 2060), 40 -> 28 and 99 -> 91 on an RTX 4070. Q4_K takes the same kernels for short rows and few outputs (3584 -> 1024: 23 -> 13 us and 11.2 -> 7.6). Qwen3.5 0.8B Q4_K_M, whose largest matrix of a block is Q5_K, writes 218 -> 229 tokens a second. `GGUF_ROW16_SHAPES=0` is the A/B.
- **Qwen4, Qwen3.5: a prompt goes through Gated DeltaNet in blocks of 32 tokens** on graphics cards: 1,024 tokens 5.2 -> 2.1 ms a block of the model (RTX 4070, 32 heads of 128). The products of keys and queries are formed once for each key head: a scan of 1,024 tokens takes 4.0 instead of 13.0 ms at the shape of Dory 2.0 4B and 2.9 instead of 4.9 at Qwen's (RTX 2060); Dory reads 256 tokens at 710 instead of 528 tokens a second there.
- **Faster prompts on NVIDIA cards with tensor cores (CUDA, Turing and later):** the attention of a prompt runs on them in every GGUF model whose heads are 64, 128, 256 or 512 wide, with or without a sliding window. Reading 4,000 tokens on an RTX 4070: Ministral 3 3B 1,946 -> 4,995 tokens a second, Gemma 3 4B 3,031 -> 5,126,
  Gemma 4 E4B 2,542 -> 3,644, E2B 3,738 -> 6,303. `FusedAttentionKernel.FlashPrompts`.
- **Faster writing in the browser:** `GgufGenerator.StepsAhead` (on): a recorded step is queued before the token it goes on from has been read, so the card does not wait for the page. Gemma 3 4B in Chrome on an RTX 4070 54.4 -> 64.6 tokens a second, the same tokens. Not for Gemma 4 E2B and E4B and Qwen4, whose tokens have to pass through the page.
- **Q4_K rows:** in the browser on an RTX 40 card with 16-bit inputs on packed dot products (large matrices 1.2 to 1.5 times as fast, `FusedDequantMatMul.PackedRows`; an Intel HD 620 was half as fast with them, so other chips keep the kernel before; a GeForce 940MX and an Intel HD 620 get groups without idle lanes instead, 6.6 -> 7.1 and 5.1 -> 5.5 tokens a second), on CUDA without idle lanes for models 2,048 values wide and more (Gemma 3 4B and Gemma 4 E4B write 5 % faster, `EvenRows`).
- `GgufGenerator.RemoveVisionAsync`: a chat that goes on in words gives the memory of its vision tower back, in a mixture of experts to the experts. The conversation stays, pictures included.
- `GgufVisionEncoder.EncodeAsync` takes a `CancellationToken`: a picture that is not wanted any more stops between two blocks of the tower. (asked by Data)
- Prompts without tensor cores: 16-bit weights and the batch decoder's Q8_0 go to the faster tiles too (Q8_0 in Chrome 1.7 to 2.4 times as fast from 256 tokens on).

**Fixed**

- `GgufBatchDecoder.FusedAttention` can be switched on after the first step; it ended with a null reference before.
- **Prompts on NVIDIA cards with tensor cores: an input above 65,504 made every later number invalid** (the cores take 16-bit floats). Such rows are scaled by a power of two now; all others keep their bits. No model we measured comes near it (largest: Qwen3 8B, 5,396).
- `InferenceSession.DeviceBytes` and `GgufGenerator.DeviceBytes` count a draft model, a draft block's K/V store, and the working buffers of drafts and checks.
- `GgufGenerator.AddVisionAsync` and `RemoveVisionAsync` in a mixture of experts whose experts do not all fit: the memory earlier prompts work in was kept free a second time, so fewer experts stayed on the device after the first picture. (found by Data)
- Qwen4 on the desktop with experts that do not all fit: a long prompt could end in a NullReferenceException (two parts of a prompt handing over to each other; seen once in five runs of 5,041 tokens).

## SpawnDev.ILGPU.ML.WebTorrent 1.0.16

**Models over WebTorrent: SpawnDev.ILGPU.ML.WebTorrent 1.0.16 on SpawnDev.WebTorrent 4.2.35** (from 4.2.33)

- Safari, and every browser on an iPhone: peers now and then did not connect for up to a minute or more.
- A web seed that fails is no longer asked again without a pause.
- Torrent video plays in Safari 16 and 17; a failed first connection is made up for within seconds.
- Needs SpawnDev.ILGPU.ML 5.8.90.

## SpawnDev.ILGPU.ML.WebTorrent 1.0.15

**Models over WebTorrent: SpawnDev.ILGPU.ML.WebTorrent 1.0.15 on SpawnDev.WebTorrent 4.2.33** (from 4.2.32)

- Desktop: a connection made while the PC is busy could be reported as connected and never open its data channels, so nothing came from that peer. Fixed in SpawnDev.RTC 2.5.30.
- Web seeds behind a redirect work in Safari, and torrents are offered again after their tracker was away.
- Needs SpawnDev.ILGPU.ML 5.8.89, as 1.0.14 does.

## SpawnDev.ILGPU.ML.WebTorrent 1.0.14

**Models over WebTorrent: SpawnDev.ILGPU.ML.WebTorrent 1.0.14 on SpawnDev.WebTorrent 4.2.32** (from 4.2.30)

- Security, desktop apps: a TURN server that ends its TCP connection, or many empty UDP packets, could end the process with a stack overflow (fixed in SpawnDev.RTC 2.5.27). The browser is not affected.

## 5.8.88

**New**

- **The vision tower of a model can come later.** `GgufGenerator.CreateAsync` and `GgufTextGenerationPipeline` take `pictures: true`, and `GgufGenerator.AddVisionAsync` loads the tower when the first picture comes: a chat in words needs neither its file nor its memory, and the conversation is not read again. In a mixture of experts the
  pool on the device gives up what the tower needs. (asked by Data for BrainSpawn)
- **Pictures for more models:** Mistral Small 3.x, Ministral 3, Devstral and Pixtral 12B; Qwen3-VL and Qwen2.5-VL; Gemma 3 from 4B on. Ran with real files beside llama.cpp: Ministral 3 3B, Qwen3-VL 4B, Qwen2.5-VL 3B, Gemma 3 4B and Qwen3.5 9B.
- `GGUFGraphBuilder.WhyTowerDoesNotFit`: whether a vision tower belongs to a model, from the two headers. A tower of another model is refused with that reason before anything of it is loaded.
- **Inkling-2-Mini is checked with its real file, text and pictures,** and a token takes 55 ms instead of 97 on an RTX 4070 (UD-Q2_K_XL): attention over the depth of the model is twelve times as fast on a graphics card. 317 of 320 tokens are llama.cpp's, and all 299 where the likeliest token leads by 0.5 or more.
- **Pictures of Gemma 4 E2B are checked with its real file:** all five answers are llama.cpp's.
- `SentencePieceTokenizer.EncodeContinuation`: the tokens of a text that goes on behind others, without the space that `Encode` puts in front of it for many vocabularies. For an answer that broke off and is to be continued. (asked for by Data)
- `GgufGenerator.SavePrefixAsync` and `LoadPrefixAsync`: the beginning of a context (a long system text, for example) goes into a file with what the model computed for it, and a program that starts again reads only what follows. For both engines. The file is taken only by the model, engine and K/V precision that wrote it, and a damaged one is refused. A model with states beside its K/V rows (Qwen4, Dory, LFM2, Mamba) is saved up to the last place its states are known for: the end of the system text, of the last prompt or of the last answer. (asked for in #7)
- `GenerationConfig.PenaltyRestFrom` and `PenaltyRestTo`: two token ids between which the repetition and the presence penalty rest, for example the opening and closing token of a tool call, whose JSON has to repeat itself. What was said there is not penalised in the text behind it either. Both engines; null (the default) changes nothing. (asked for by Data)
- `kvPrecision: F32` works on the batch decoder too (it was ignored there), and `GgufGenerator.KvPrecision` says on both engines what the K/V store holds.
- Qwen4 with a very long context on a small card: with `drafts: null` the draft block is left out when the card would hold less than 15 % of the experts, because drafts then cost more than they save. RTX 2060, 262,144 tokens set: text 113 ms a token with drafts and 75 without, code 98 and 88. `GgufGenerator.DraftsLeftOut` says so, `drafts: true` loads it anyway. (asked by Worf, measured by Lore)
- `GgufGenerator.BringPopularExpertsAsync`: what the pipeline's `WarmUpAsync` does for a mixture of experts, for an application that uses the generator itself. Call it last, behind the warm-up and the system text. (asked by Data)
- `WarmUpAsync` reads the system text first and brings the popular experts behind it, and what was just used keeps its count: before, the text pushed the popular experts out again, or they pushed out what every question needs. Measured with Qwen4 35B-A3B on an
  RTX 2060: with UD-Q2_K_XL, where 7.2 GB hold more than half of the experts, a first question without a system text lacks 443 experts instead of 1,173, and behind one 395 instead of 632 and 778 instead of 825; with UD-Q4_K_XL, a third of them on the card, 3 to 5 % fewer. On CUDA an expert
  comes from host memory so fast that the time stays the same. In a browser the first answer with UD-Q2_K_XL lacks 1,025 instead of about 5,700 and runs at 8.8 instead of 5.6 tokens a second; with UD-Q4_K_XL it is as fast as without. (found through Data's question and Lore's measurements)
- The experts of a mixture of experts are read from the disk in blocks of 8 MB, each while the one before is put in its place, instead of one expert at a time: Qwen4 35B-A3B UD-Q4_K_XL loads in 108 s instead of 117 from a SATA SSD, close to what the disk gives. (measured by Lore)
- `HubModelSource.OpenOllamaAsync` takes `mustStore` too: a download into a full browser storage fails instead of streaming a model that was to be kept. (found by Data)
- `GgufGenerator.ExpertMemoryBytes` and `ExpertMisses`, as on the pipeline, and `ExpertMissesByBlock`. (asked by Data)
- `ModelNeeds.Of` and `GetNeedsAsync` count the draft block of Qwen4 too with `drafts: true`: its weights and its own K/V store, 2 KB a token (about 0.5 GB for 256k). (asked by Worf)
- On the processor (Velocity), attention has a kernel of its own (`FusedAttentionKernel.EnableProcessorAttention`, on by default): 8 times as fast for a prompt of 128 tokens in Qwen2.5 0.5B. A single new token has a kernel of its own too (`EnableProcessorOneQuery`): about three times as fast again.
- On the processor (Velocity), the Gated DeltaNet of Qwen3.5, Qwen4, Qwen3-Next, Kimi Linear, Ling 3 and Dory 2.0 has a kernel of its own (`GatedDeltaNetKernel.EnableProcessorScan`, on by default): its scan takes 3 ms instead of 110 for 64 tokens at the size of Dory 4B.
- On the processor (Velocity), Q8_0, Q4_0, Q5_0, Q4_K, Q5_K, Q6_K, F16 and BF16 matrices are kept in rows of eight, in the memory they had: `InterleavedRows`, on by default (`GGUF_PROCESSOR_ROWS=0` turns it off). Qwen2.5 0.5B on a 12-thread PC: Q8_0 reads 460 tokens/s instead of 1.2 (170 in the first prompt after the start) and writes 44 instead of 1.0, together with the attention kernels and SpawnDev.ILGPU 5.4.102. Models that are trained stay as the file has them. The layout of eight rows side by side follows the one by Joshua Bredwell and Kira Bredwell (`Rpgdudester`, #6).

**Fixed**

- ONNX decoders with `past_key_values` inputs compressed their keys and values to 4 bits (TurboQuant) at every step, and nothing read them back: time and memory for nothing. Off by default now (`GraphExecutor.CompressKVCache`). The README said that GGUF models use this compression; they never did. (found through a question of Worf)
- Pictures are resized with the exact arithmetic of the originals' image processors (torchvision's bicubic and bilinear filters for bytes), so every device gives the same levels as they do. Before, about one value in 200 was a level off.
- `thinking: false` works for templates that know levels of effort in place of a switch (Inkling 2): they are asked for the level "none". Inkling-2-Mini thinks even at that level, so its answer is opened as a text when no tools are offered; with tools it may still think. (found by Data)
- A picture that the decoder in `PictureDecoder.Other` cannot read is no longer reported as "no decoder for JPEG files": the message says that the file is damaged or not of a kind that decoder reads. (found by Data)
- A model with recurrent states or short convolutions (Qwen3.5, Qwen4, LFM2 and others) left a copy of them on the device when it was unloaded, 53 MB for Qwen3.5 9B. (found by Data)
- In a web worker, a model that did not fit into the browser's storage could not be loaded: streaming it without storing it asked for `window`, which a worker does not have. The pictures of `MediaInterop` had the same fault. And a range that failed several times names the last reason now. (found by Lore)
- On CUDA and OpenCL the weights of a GGUF model took more of the card than they have, 520 MB for Qwen4 35B-A3B: the driver rounds each buffer up to pieces of 2 MB. They share buffers of up to 256 MB now, and a mixture of experts keeps more experts on the card with that memory. On an RTX 4070 Qwen3.5 9B leaves 152 MB more free. `InferenceSession.ShareWeightBuffers = false` brings the old way back. (found by Lore)
- `ModelNeeds` said that experts in 16-bit float or fp32 can stay outside the device. They can't, and in 16 bits they take twice their size in the file there; both are counted now.
- A mixture of experts that was loaded a second time in one process stayed in its file and wrote at a fraction of its speed: the closed model's memory (21 GB for Qwen4) still counted as taken. The loader now has it given back before it decides, and asks the system how much is free instead of .NET, whose figure can be several GB behind. `GgufGenerator.ExpertsStayInFile` says when a model does stay in its file. (found by Lore and Worf)
- Blazor with AOT: a page could stop with "Assertion at loader.c:1826", even one that never used attention. Five calls in `FusedAttentionKernel` made the AOT compiler build code for a type that does not exist. (found by Lore, cause proven by Data)
- The kernel classes of the picture, video, sound and 3D models (`SparseKernels`, `SdKernels`, `SkinTokensKernels`) and the face pipelines left small buffers, and the sums of a group norm, on the device until a garbage collection. They have a `Dispose` now and every model that owns one calls it. (found by Data)

## SpawnDev.ILGPU.ML.WebTorrent 1.0.13

**Models over WebTorrent: SpawnDev.ILGPU.ML.WebTorrent 1.0.13 on SpawnDev.WebTorrent 4.2.30** (from 4.2.28)

- Security, desktop apps: a peer could stop a WebRTC connection with one malformed packet. In a public swarm that can be any peer.
- WebRTC transfers are many times faster over Wi-Fi, and a packet lost at the start of a connection no longer holds it up for seconds.

## 5.8.87

**New**

- **Dory 2.0 (`dory2`), a looped model.** Its middle blocks run one to four times with the same weights, so a small file gives the answers of a deeper model, at the price of time instead of memory. `passes` of `GgufGenerator.CreateAsync` and
  `GgufTextGenerationPipeline` chooses the number, the file's own without it. The tokens of the 4B model (Q4_K_M, 2.7 GB) are llama.cpp's. In Chrome on an RTX 4070: 54, 39 and 26 tokens a second with one, two and four passes, with about
  3.0, 3.3 and 3.7 GB of graphics memory. It is on the AI Chat page of the demo. [Docs/language-models.md](Docs/language-models.md).
- **Chats in the model's own format.** Every model's prompt is now written by the Jinja template in its file, as in llama.cpp and transformers. Models with another format than ChatML, Llama 3, Gemma or Qwen4 (Mistral, Phi, Granite, OLMo,
  DeepSeek's distilled models, TinyLlama and many more) got ChatML before, which they were not trained on: they answered with control tokens as text, or did not stop. The formats built in here were also not always the file's: Qwen3.8 was
  written as Qwen4, LFM2-8B-A1B got a piece of its template as its system text, LFM2.5-24B no BOS, and models with a system text of their own lost it. They remain for files without a template. Prompts of the same conversation can therefore
  differ from the last version's. What stands in a message is never read as a control token. `ChatFormat.Template` is the new value for the other formats, and `ChatTemplates.DetectChatFormat(template, architecture, out fault)` judges a
  template before its file is read. [Docs/language-models.md](Docs/language-models.md).
- **Reasoning and tool calls come apart from the answer, in every form that models have for them.** `GgufTextGenerationPipeline.ReplyAsync` returns a `ChatReply` with `Reasoning`, `Answer` and `Calls`, and gives the pieces while they are written;
  `ChatTemplates.ReaderFor(model, tokenizer, prompt, tools)` makes the `ChatReplyReader` for a loop of your own, `ChatTemplates.ReadReply` reads a finished text. Before, `ParseToolCalls` knew the calls of ChatML, Qwen3.5 and Gemma 4
  and bare ones in JSON and Python, and reasoning was the application's affair. Now those of Mistral, GLM, DeepSeek, Seed, LFM2.5, gpt-oss, K2-Horizon, Muse, Inkling 2, Granite 3 and Phi-4-mini are read too, by `ParseToolCalls` as well. A parameter that is declared as a string stays one when its value looks like a number,
  and a call that was cut short is named (`UnreadCalls`) instead of being lost or shown as text. A call that lacks nothing but its last braces is read, with marks or without (small models forget them); one whose arguments are cut never runs with half of them.
- **Decoded text has the marks of reasoning, messages and calls now**, also where the vocabulary has them as control tokens (`<|channel|>`, `[TOOL_CALLS]`, `<|tool_call_start|>` and others): without them nobody could tell a thought of gpt-oss from its answer. An application that shows the
  text of such a model as it comes should use the reader. User-defined tokens of byte-level vocabularies are decoded as they are; letters outside of the byte alphabet were lost.
- An answer also ends at the token that the model's template writes behind one, whatever its name (ERNIE 4.5's `<|end_of_sentence|>`). A file that names a plain word as its end (Hy-MT2-7B has `$`) no longer cuts answers off there. A result of a tool (role `tool`) reaches files without a template of their own in a form they know.
- Files whose tokenizer puts its leading space only in front of a whole text (`tokenizer.ggml.metaspace.prepend_scheme` = `first`, Nanbeige 4.3) got one behind every turn marker of a chat as well. They have it only at the start now, as they were trained.
- The server example (`Examples/06.OllamaServer.Console`) gives reasoning and tool calls in the fields of each protocol, for all of these models, and streams while tools are offered; it follows `think`, `reasoning_effort` and Anthropic's `thinking`.
- The word splits of 29 more tokenizers (`tokenizer.ggml.pre`), so that files of Inkling 2, Spark 2.5, Seed-Coder, Kimi K2, Bailing, EXAONE MoE, MiniCPM5, DeepSeek's first models and others are not refused for it. They are held against llama.cpp's token ids.
- **GGUF files with every weight type llama.cpp writes.** New are Q2_K and Q3_K (also in some matrices of Q4_K_M files), Q5_1, IQ1_S to IQ4_XS (the files of 1 to 3 bits of large models), the ternary types TQ1_0, TQ2_0 and PTQ1_0, Q1_0, Q2_0, NVFP4 and
  8-bit floats. They stay in their format on the device, as the other types do, for matrices, embedding tables and experts. `GGMLTypes.TypeSize` refuses a type it does not know instead of guessing its size.
- Mixture-of-experts files with an expert's gate and up matrix in one tensor (`ffn_gate_up_exps`, llama.cpp's `--fuse-gate-up-exps`), as unsloth's Gemma 4 26B-A4B has them.
- **Gemma 4 with pictures and sound: a system prompt, and the prompt read in steps of up to 64 rows** (`Gemma4MultimodalPipeline`), by Joshua Bredwell and Kira Bredwell (`Rpgdudester`, #5). Until now it was read row by row: a question with 6 s of sound
  to the 12B on an RTX 2060 had its first word after 29.4 s, now after 5.9 s, with the same answer. Measured here on an RTX 4070: 4.86 s row by row, 0.65 s in steps of 64; with a picture 4.03 and 0.57 s. `GenerateAsync(systemPrompt:)`, `StartChat(systemPrompt:)`, `PrefillChunk`. The prompt is now what Google's template writes: no empty system turn, and
  with thinking off the empty thought block where the model's template has one (12B, 26B-A4B), without which the 12B thought at length instead of answering. Logits are computed for the last row only.
- **Search by meaning with GGUF models: `GgufEmbedder`.** Vectors of texts from BERT's kinds (`bert`: bge, bge-m3, MiniLM, E5, mxbai; `nomic-bert`, and `nomic-bert-moe` with its experts), EmbeddingGemma 1 and 2, EuroBERT and files of kinds that write text (Qwen3-Embedding, Jina 5), and the scores of rerankers
  (bge-reranker, Qwen3-Reranker). With their tokenizers, which the library reads from the file now: word pieces, and XLM-RoBERTa's unigrams with its table of character replacements (154 of 154 texts as Hugging Face's tokenizers and sentencepiece). Checked with 11 real files of 16 and 32 bits against the original in
  PyTorch: the same tokens for every text and vectors at most 0.0007 of their largest value apart, scores 0.00005. The exception is Nomic Embed 2, whose files leave out what the model adds behind its experts: 0.07, and 0.003 when the original leaves it out too. BERT's kinds are computed with the exact GELU, as they were trained. `GgufSupport.Task` tells what a file is for, so that a list of chat models can leave these out; `GgufGenerator` refuses them and names the way to go.
- `FusedAttention` takes a `window` without causality: a token sees as far ahead as back. Training follows it.
- BERT's word pieces: a word with the Turkish capital İ was unknown to models without capitals. Now the accents go first, as in the original, and the word is cut into its pieces.
- **Inkling 2 and its looping form (`inkling2`, `inkling2_loop`: Inkling-2-Mini).** Short convolutions behind the keys, the values and each block, attention whose scores know the distance and that has a sink for each query, attention over the depth of the model in
  the place of plain residuals, and blocks that are gone through several times and hear of the pass before. Three small models with random weights give llama.cpp's log-probabilities; no real file was tried for this version (since then: Inkling-2-Mini, above). The keys and values of every pass are kept apart, the
  experts of a looped block lie in memory once. New operators `CausalTaps`, `DepthMix` and `RowClip`, `FusedAttentionKernel.RelativeScores`, `ExpertActivation.Situ`, `ExpertScoring.AnySum`. Not built for it: drafts. Its pictures are read (`Inkling2VisionEncoder`), which this list did not say; nor did it name those of Gemma 4 (`Gemma4VisionEncoder`) and Muse Glimmer (`MuseGlimmerVisionEncoder`).
- **Split models whose files do not have llama.cpp's names:** `first.gguf|folder/second.gguf` goes wherever the name of a model's file does (`InferenceSession.CreateFromGGUFFileAsync`, the hub's `OpenGgufAsync`, `GetFitAsync`,
  `RemoveGgufAsync`, ...). The GSQ-RCO files of Qwen4 keep their second part, which all of them share, in a folder `ngram`.
- **34 more kinds that write text are checked with a real file each**, so `GgufSupport` says `Checked` for them (the list is in [Docs/language-models.md](Docs/language-models.md)): up to 96 greedy steps on three texts and a chat, with the 100 likeliest tokens of every step held against llama.cpp on the same weights,
  unpacked to 16 bits, because its own products round the inputs to 8. The likeliest token was the same in all steps of 31 of these files, in 92 and 93 of 96 for the two smallest (Falcon-H1 Tiny 90M, Granite 4 H 350M) and in 76 of 77 for MiniCPM5 15B; log-probabilities lie 0.0002 to 0.026 apart on average (one step of the shortened GLM-4.7-Flash 1.1).
  Nine large ones ran with their first 4 to 16 blocks only, in both programs: GLM-4 9B, Qwen1.5-MoE, Qwen3 30B-A3B, Qwen3.5 35B-A3B, MiniCPM5 15B-A2.5B, GLM-4.7-Flash, Qwen3-Coder-Next, Seed-OSS 36B, Muse Glimmer 1.5 30B.
- GGUF files that `llama-quantize` cut or copied are read: they name four dimensions for every tensor, and a norm's weights of [2048, 1, 1, 1] were taken for something else.
- **DeepSeek 2's latent attention (`deepseek2`: GLM-4.7-Flash, GigaChat 3.1).** One short row of keys for all heads, which holds the values as well, and two matrices for each head; experts chosen by a sigmoid or a softmax, YaRN in the scores. Three small models with random weights give
  llama.cpp's log-probabilities, and so does GLM-4.7-Flash. The K/V store holds that row once (`GGUFDecodeKVCache.ForModel`, `ValuesAreKeys`), so 1,000 tokens of GLM-4.7-Flash take 54 MB in bf16. New operator `HeadLinear`. Files from before May 2025, with `attn_kv_b` in one piece, are refused.
- **Qwen3-Next and Qwen3-Coder-Next (`qwen3next`)** run: Qwen3.5's delta net with its heads in another order, and the first files, which keep a block's inputs in one matrix. Two small models with random weights give llama.cpp's log-probabilities, and so does Qwen3-Coder-Next.
- **Flint (`flint`)** runs: a sink for each head, and two lists in the file that say which blocks have a window and which turn their queries and keys. Two small models with random weights give llama.cpp's log-probabilities.
- **Ling 3 (`bailingmoe3`), Kimi Linear (`kimi-linear`) and Hunyuan 3 (`hy_v3`: Hy-MT3 30B-A3B).** The first two are a delta net in which each channel of a key fades at its own pace, by a softplus or by a sigmoid with a floor, and every few blocks the latent attention of DeepSeek 2, in Ling with a gate for each
  head. Experts may stand in groups, of which only the best are chosen from (`expert_group_count`), in every kind. Six small models with random weights give llama.cpp's log-probabilities; no real file was tried yet. `GatedDeltaNetKernel.Forward(forget)`, the `MoE` attributes `groups` and `groups_used`.
  Refused: Ling 3 without the floor of its forgetting, and files that limit the factors of their MLPs (`swiglu_clamp_exp`: Ling-3.0-flash).
- Attention with more than 16 heads on a K/V head, or heads wider than 512 values, decodes on the kernels that spread the keys over many groups. Before, one thread walked the whole context for each head.
- **Gemma 3n (`gemma3n`: E2B and E4B).** Four residual streams beside each other, which every block foretells and corrects by numbers it computes from the token, a way of low rank beside the attention, a row of its own for every token and
  block, and a gate in the first blocks of which only the largest twentieth goes through. A small model with random weights gives llama.cpp's values. Text only.
- **Spark 2.5 (`spark2_5`: Spark-X2.5 and X2.6 4B).** A gate for each head, windows in three of four blocks with a rotary width and base of their own, and a feed-forward part with GELU in its exact form. Checked with Spark-X2.6 4B.
- **Nemotron 3 and Nemotron-H (`nemotron_h`, `nemotron_h_moe`).** Each block is one part: Mamba 2, attention, or an MLP or experts. The experts have no gate, `down(relu(up(x))^2)`, may work on narrower rows than the rest of the model, and may
  differ in number and width from block to block. Checked with Nemotron 3 Nano 4B, which has no experts; the ones of three small models with random weights give llama.cpp's log-probabilities. `ExpertActivation.Relu`, the `MoE` attribute `gateless`, `GGUFGraphBuilder.LayerMixer.None`.
  Not built: a pool for experts whose number differs between blocks, so such a model has to fit on the device whole.
- **LFM3 (`lfm3`: LFM3-1.7B).** The short convolutions of LFM2 with a gate for each head of its attention blocks, norms behind both parts of a block, windows with a rotary base of their own, and rotary factors from the file for the blocks
  without a window. Checked with LFM3-1.7B.
- **MiniCPM5 with experts (`minicpm5_moe`: MiniCPM5-15B-A2.5B) and the text part of Qwen2-VL and Qwen2.5-VL (`qwen2vl`).** Qwen2.5-VL 3B is checked; of MiniCPM5 a small model with random weights gives llama.cpp's log-probabilities, no real file was tried yet. Not built for `qwen2vl`: its vision tower.
- **Mamba 2: Granite 4 H (`granitehybrid`), Falcon-H1 (`falcon-h1`) and Mamba 2 itself (`mamba2`).** A state that every token changes and reads, in place of the attention or beside it, so a token costs the same at every position and the
  context takes no memory. On every backend, WebGL included. Checked with Granite 4 H 350M, Falcon-H1 Tiny 90M and Mamba 2 130M. New operator `Mamba2`, `Mamba2Kernels`, `GGUFGraphBuilder.LayerMixer.Mamba2`.

**Changes what existing models give**

- A prompt begins with the BOS token where the file does not say whether it does and llama.cpp puts one for its sort of tokenizer, such as the vocabulary of Llama 2 in stories260K. It was left out before. (seen by Data)
- **The K/V store of the session engine holds 16-bit IEEE floats now (`KVCachePrecision.F16`), not bf16.** The same memory and the same speed on CUDA and in Chrome (WebGPU), at an eighth of the rounding error; llama.cpp stores them too. On ten models of 270M to 8B the
  chances of the next token are 19 to 95 times closer to those with an fp32 store, and over 2,570 tokens another one came first 2 times instead of 12. Greedy answers can therefore differ from the last version's where two words were
  about equally likely. `kvPrecision: KVCachePrecision.BF16` brings the old store back. The batch decoder stores fp16 already.

**Faster**

- **Models on the processor**, by SpawnDev.ILGPU 5.4.101, whose Velocity backend no longer turns most operations of a large kernel into calls and shifts whole vectors at once. One row times a matrix of 16384 x 4096 (what a chat
  does for every word): Q8_0 85 -> 62 ms, Q4_0 260 -> 146 ms on 12 logical processors.

**Fixed**

- Attention with heads of 1,024 values or more ended in a division by zero on CUDA, and on WebGPU where groups of 32 threads can exchange values, wherever the kernels that spread the keys did not take it.
- The norm of Qwen4's hyper-connections (`HyperConnectionKernels.NormScale`) runs on WebGL.
- **Pictures left memory on the device.** Every FLUX.2 and FLUX.3 picture left 4 MiB at 512 x 512 (larger ones that much for every tile), every reference picture half a MiB, every foreground mask 4 MiB, and
  `ImageGenerationPipeline` the outputs of its three networks when no graph capture ran: the outputs of these sessions were never given back to their pool.
- **The room for experts changed the last digit of a mixture-of-experts model's logits.** Steps of up to 8 tokens whose experts did not fit in the pool at once ran on other kernels, and on WebGPU the weights of the chosen experts
  then came from the processor's `exp` instead of the device's. Such a step now runs a few tokens at a time on the same kernels, with the device's weights. No answer was wrong before; now it does not depend on the memory of the card.

## 5.8.86

Needs SpawnDev.ILGPU 5.4.99 (math functions, sorts and scans on WebGPU faster and more exact, a second model in the same page loads after `CompilerCachePolicy` released the first one's caches, no more compiler crashes on Intel's OpenCL; recorded WebGPU steps that stop on the device
and go on since 5.4.97).

**PyTorch checkpoints**

- **`PyTorchLoader` and `InferenceSession.CreateFromPyTorch` read the files torch.save writes.** Before, the names were found and no weight was loaded: the reader looked for the type and the place of the values one position off, and did not
  know half of the commands. Now all commands of pickle protocols 0 to 5 are known (still without running anything of the file), and so are views (transposed, expanded, every second column), shared weights, `nn.Parameter`, whole modules
  saved by `torch.save(model)`, the files of training runs (the weights under `state_dict`, `model_state_dict` or `model`, without the optimizer) and **the format before PyTorch 1.6**. New: `PyTorchCheckpoint.Tensors`,
  `PyTorchLoader.ToSafeTensors`, which gives the weights to everything that reads SafeTensors without copying them, `TensorMeta.Stride`. `TensorMeta.DType` is now PyTorch's own name (`float32`), never the class (`torch.FloatStorage`).

**Changes in the API**

- **Breaking: `GatedDeltaNetKernel.Forward(qkv, a, b, ...)` takes q, k and v in one buffer,** `[seq, 2 * numKHeads * headKDim + numVHeads * headVDim]`: a token's q heads, then its k heads (both L2-normed), then its v heads. The
  scan binds 8 storage buffers now, what WebGPU promises everywhere, instead of 10: Qwen3.5 and Qwen4 failed in Firefox on a Mac, which allows 9. `GatedDeltaNetOps.CausalConvSiluWithHistory` writes that buffer (it replaces
  `CausalConvSiluSplit` and `CausalConvSiluSplitWithHistory`), and `L2NormHeads` has an overload for heads that lie apart.
- **Breaking: no kernel of the library binds more than 8 storage buffers now**, so four more calls take other buffers. `TurboQuantKernels.FusedQuantizedAttention` and `FlashQuantizedAttention` take one `codebook` for keys and values, behind both
  packed views: `(Q, K_packed, V_packed, codebook, K_norms, V_norms, output, ...)`. `RecurrentKernels.LstmStep` takes and gives its state in one buffer each, h of the whole batch and then c, and `GruStep` one `gates` buffer of
  `3 * batch * hidden` values. Models and pipelines need no change.
- **Breaking, TensorFlow Lite:** `TFLiteBuiltinOps.ToOnnxOpType` is gone, because most operators become more than one node; `TFLiteTensorType` has the numbers of the file format for UInt32, UInt16 and Int4 (they were shifted).
- **Breaking, TensorFlow graphs:** `TFOpMapping` and `TFAttrValue.TensorBytes` are gone; `TFAttrValue.Tensor` has the value of a constant, `TFGraphDef.Functions` the functions of the file. `InferenceSession.CreateFromTFGraphDef` and `TFGraphDefGraphBuilder.BuildGraph` take
  `TFGraphDefOptions`: the shapes of inputs of which the file says none, and which values are the outputs.
- **Removed: `Training.QuantizedKVCache`.** Its `FusedAttention` gave noise (it did not transform the query or the result, and its codebook was eight times too coarse for 64 values a head), and nothing in the library used it. `Kernels.QuantizedKVCache` is the one that works: `Append`, `AdvanceToken`, `FlashAttention`.

**Changes what existing models give**

- **GGUF tokenizer: text is split into the pre-tokenizer's words before merging**, as llama.cpp does (66 pre-tokenizer names; an unknown one is refused). Every model with a GPT-2 style vocabulary (Qwen, Llama 3,
  SmolLM, ...) got wrong tokens for indentation, runs of spaces, digits and line ends. 1,575 of 1,575 texts equal llama.cpp's now, and it is far faster (40 documents: 7.7 s -> 0.3 s).
- **Tokens of Gemma 4 and Gemma 3.** Gemma 4's file gives every piece the same score, its order stands only in a list of 514,906 merges, and that list was ignored: 3 to 6 % of the pieces were wrong in documents and code
  (`Tensors`, `InferenceSession`), while short plain sentences came out right. Gemma 3's runs of spaces were never found, so indented code was split wrongly. Both give llama.cpp's ids now, which are also those of Hugging Face's
  tokenizers and of sentencepiece. Decoding with these vocabularies keeps the spaces a text begins with; one was lost.
- **ONNX quantized operators give ONNX Runtime's integers.** `QuantizeLinear` cut int8 off at 0 and ignored `axis`, `QLinearConv` ran on the raw integers, `QLinearMatMul` did not round. They, and ONNX Runtime's own `QLinear*`
  operators, are rewritten at load into `DequantizeLinear`, the ordinary operator and `QuantizeLinear`, with scales per axis or block and int8, uint8, int16 and uint16.
- `Gelu` honours `approximate = "tanh"` (it always computed the exact form), and the Gemma family uses it, as its configuration says. Gemma 3 270M: 160 of 160 tokens as PyTorch, log-probabilities within 0.001.
- `Gemm` ignored `beta`, scaled `C` by `alpha`, and read every `C` as one value a column; a full matrix or one value a row works now.
- A linear layer with fp16 weights and a fused sigmoid or tanh left the activation out.
- Several `LSTM`, `GRU` or `RNN` nodes of different sizes in one model: a smaller one that ran after a larger one overwrote values of its own output `Y` with leftovers of the larger one's state.
- **gpt-oss from llama.cpp's files ran without its attention sinks and without YaRN**: 88 of 250 tokens as llama.cpp, now 249 of 250. Loading a GGUF names the tensors that no node uses, so such a gap is reported.
- Chats with Qwen3 and Qwen3.5 follow the template's reasoning: Qwen3.5's prompt ends in an open `<think>`, and the reasoning of earlier answers is no longer sent back.
- Gemma 4's prompts are what Google's own chat templates write, for all sizes: the system turn, thinking on and off, tools, tool calls and their results, and earlier answers without their thoughts.
- Gemma on WebGPU: a sliding window was lost when a decode step was captured and replayed; the windowed blocks then attended to the whole context.
- The demo's `/video` page draws at 832x480 unless told otherwise. Its old default, 640x352, is below what Wan 2.2 can draw cleanly: colours were posterised and surfaces blotchy, in the official implementation too.
- LTX-Video, picture to video: the picture gets a light blur and the losses of a JPEG of quality 50 before it is encoded, on the device, as Lightricks' own code does it with a frame of H.264. The model learned from compressed video and let a
  flawless drawing stand still (found by Worf). `LtxCondition.Compression` sets the amount, 0 turns it off; ready `Pixels` are taken as they are.
- **LFM2 and LFM2.5 wrote far too randomly.** Their files give the last norm's 2,048 factors the name `token_embd_norm`, which nothing looked for, so they were left out and every logit was about 2.5 times too small: the most likely
  token was mostly still the right one, but sampled answers were as random as at 2.5 times the temperature that was asked for. If you lowered the temperature to make up for it, set it back. An LFM2 file that sets a window for its attention gets it now.
  The real LFM2.5-1.2B gives llama.cpp's log-probabilities within 0.012 (F16, on average within 0.0015).
- LFM2 on WebGPU goes on from the last answer in a chat's next turn; it read the whole prompt again. And when recording a decode step fails, decoding goes on from the right position (it was two tokens further).
- **GGUF models beyond Qwen, Llama and Gemma 3 are built by the rules of their kind.** A file of a kind that nobody had looked at was run as if it were a Llama, and its answers could be another model's. Now 25 more kinds have their
  own scales, norms, windows, rotary settings and experts: Gemma, Gemma 2, Mistral 3, Granite (also its experts), MiniCPM, InternLM 2, Arcee, Seed-OSS, SmolLM 3, OLMo 2, EXAONE 4, GLM 4, Phi-3, Hunyuan, Nanbeige, ERNIE 4.5, Muse-Glimmer,
  K2-Horizon, the text part of Qwen3-VL, and the experts of Qwen2, Qwen3, Qwen3.6, LFM2 and Gemma 4. 53 small models with random weights give llama.cpp's log-probabilities within 0.001 (for the Gemma kinds of a llama.cpp built without its half-precision table
  for GELU). Real files of these 25 kinds were not tried yet; `GgufSupport` says so of each.
- GGUF rules that only show with unusual files: the last norm inside Qwen3.5's Gated DeltaNet takes the file's epsilon (it was always 1e-6, which the published files have too), Gemma 4 and Muse-Glimmer cap their logits at 30 when the
  file does not say it, and `'ſ` (the long s) ends a word in the splits of Llama 3, Qwen and GPT-4o.
- A GGUF file with blocks for speculation behind its own (`nextn_predict_layers`) ran them as ordinary blocks, unless it was Qwen4.
- `SentencePieceTokenizer.FromGGUF` throws `NotSupportedException` for a kind of tokenizer it does not know (`bert`, `t5`, `rwkv`, ...). It took such a vocabulary for a SentencePiece one and gave wrong tokens.
- `GgufGenerator` computes the logits of the last position only (1 GB less per 1,000 prompt tokens with a vocabulary of 248,320). `lastPositionLogits` on the loaders sets it per load.

- **ONNX `Div` divided along the wrong axis when a count happened to fit:** one divisor a row (`[n, 1]`) or a channel was taken for one a column as soon as there were as many of them as columns. A layer norm over a text
  exactly as long as the model is wide came out wrong. Quotients of integers are computed in integers (a float quotient, cut off, gave 0 for 41 / 41), and x / 0 is infinity or NaN as the standard says, no longer 0.
- ONNX `Where` with inputs of equal element counts and different shapes spreads them by their shapes.
- **Sizes that a model puts together from small tables** (the pads of a list of sides, say) are computed right while it loads. `Concat` of constant tables always gave one flat list, whatever its axis, and `Gather` took a single number
  where a row or a column was asked for; every size behind such a node was wrong.
  `Slice` along several axes cut the first of them only, and one that goes backwards (a shape turned round, `Shape(x)[::-1]`) came out empty.
- **ONNX operators give what the standard's own tests ask for** (onnx 1.24: 2,136 cases of 198 operators, 2,757 comparisons). Before, 1,128 of them failed: 715 were refused, and **413 gave wrong values without a word**. Now 21 are left, each listed with
  its reason (numpy's random numbers, pictures the library cannot decode, values only a 64-bit float holds). A model that uses one of these gives other, right results now:
  - `MaxPool`, `AveragePool`, `LpPool` with `SAME_UPPER`, `SAME_LOWER` or dilations; `ConvTranspose` in 3-D; `Resize` in `tf_crop_and_resize` and other modes; `RoiAlign`, `AffineGrid` in 3-D, `Pad` with `wrap`; `SpaceToDepth`, and `DepthToSpace` in `CRD`.
  - `ReduceMean`, `ReduceProd` and others over axes that are not the last ones; `ArgMax` and `ArgMin` with `select_last_index`; `Max` and `Min` of more than two inputs; `Compress`, `OneHot` along an axis, `GatherND` with batch dimensions, `ScatterND` with `min`, `max`,
    `add` and `mul`; `NonMaxSuppression` with several classes.
  - `Elu`, `Selu` and `Celu` with their `alpha`; `BatchNormalization` in training mode; `LayerNormalization`'s second and third output; the losses with weights; periodic windows; `DFT`, `STFT` and `MelWeightMatrix`.
  - Integers: `Div` rounds towards zero, `Mod` follows its sign rule, `BitShift` and the bitwise operators keep to their width, and `Cast` rounds to the 8-bit and 4-bit float types.
- **`RNN`, `GRU` and `LSTM` ignored their options:** other activations, `clip`, `input_forget`, texts of different lengths (`sequence_lens`) and `layout = 1` were left out silently. They count now, on every backend.
- **Lists of tensors (`SequenceAt`, `SequenceInsert`, `Optional`, ...) keep their values, and go into and out of `If`, `Loop` and `SequenceMap`.** An element was overwritten as soon as the memory of the tensor it came from was lent
  out again, and a list made in a branch or a loop was lost at its end. `SequenceInsert` counted places from the end wrongly, `ConcatFromSequence` ignored `axis` and `new_axis`, `SplitToSequence` ignored its sizes and every axis but the
  first, `SequenceMap` gave one output only. Checked against ONNX Runtime.
- **A `Loop` whose state begins empty, such as a result that grows step by step, runs.** It was taken for a step with nothing to do.
- **TensorFlow Lite models give what TensorFlow Lite gives**, held against its interpreter in 438 cases of 162 operators. Every released version read a part of these files wrongly:
  - Operators above number 127 could not be read, and from number 79 on the names were shifted, so 43 operators ran as another one. An operator without a translation was left out without a word, or replaced by one that looks like it.
    It is refused by its name now.
  - INT8 weights with a scale for each channel were all unpacked with the scale of the first. Constants of whole numbers, bools and INT16 were not read.
  - `FULLY_CONNECTED` did not turn its weights, `ARG_MAX` always took the last axis, `CAST` always gave floats, `CONCATENATION` ignored its activation, and the activations RELU_N1_TO_1 and TANH ran as others.
  - Quantized models round behind every operator to what the file's integers can hold, and take and give the file's integers.
  - A depthwise convolution without a bias read its bias behind the end of a buffer.
- **Constants of the shapes [n, 1] and [1, n] meet as rows and columns.** Where such small values were computed on the processor, they were taken for two lists of the same length, so a causal mask built from
  constants was n numbers in place of a table. ONNX models too.
- **TensorFlow graphs (`.pb`) give what TensorFlow gives**, held against it in 516 cases of 299 operators. In every released version few of them could:
  - Every attribute of a node was read one field too early, so strides, paddings, axes and types had their default values. Constants of whole numbers and bools were wrong, and a dimension of size 0 was left out.
  - Operators were replaced by others that look like them (`Elu` and `Selu` did nothing, `GreaterEqual` was `Greater`, `LogSoftmax` was `Softmax`, `Rsqrt` was `Reciprocal`), or left out without a word. An operator without a translation is refused by its name now.
  - Reductions and concatenations did not know their axes, the second output of a node was taken for the first, and only the last node of the file was an output.
  - Any file that begins with a line feed was taken for such a graph.
- **An output that follows from constants alone is among the results of a run.** The optimizer computed it, and it was missing then. ONNX models too.
- **`Conv` over three dimensions** (weights of rank 5) gave wrong numbers. `Conv` with `SAME_UPPER` or `SAME_LOWER` padded a dilated kernel as if it had no dilation, and groups with the channels last mixed up the channels.
- A `Reshape` to a scalar inside a `Loop`, `Scan` or `If` body stopped the load.
- `MLContext.Create` enables the browser backends' scans and sorts too, as `AllAcceleratorsAsync` does. A page that added WebGPU alone could not run `ScatterND` or `ScatterElements` with more than a few values to add up.
- **Graph fusions no longer remove a value that an `If`, `Loop` or `Scan` body reads, or that the caller asked for as an output.** Two normalization fusions did.
- **A download that arrives damaged is refused (desktop).** The sha256 of the stored file is held against the ones the models host and Hugging Face publish; when it is neither, also after asking both again, the file is removed and an
  `IOException` names it and both hashes. Such a file used to load and give wrong results. Files nobody publishes a hash for are kept as before, and so are large files in a browser.
- `ImageDecoder` gives values from 0 to 255, as the standard says; it gave 0 to 1. It reads PNG (all kinds), BMP, TIFF and PNM; `PictureDecoder.Other` takes a decoder for the rest.

**New**

- **Qwen4 35B-A3B**, a mixture of experts of 36 GB, on a 12 GB card (CUDA): hyper-connections, Gated DeltaNet, the n-gram table read row by row from the file, sparse attention past 2,051 tokens, its chat format, and speculative
  decoding with the model's own drafts (on by default on CUDA; the same tokens). About 37 ms a token on an RTX 2060.
- **Pictures in a chat, with Qwen4 and Qwen3.5** (and on the AI Chat page): `CreateAsync(..., mmproj: stream)` on `GgufGenerator`, or `CreateFromStreamAsync` on `GgufTextGenerationPipeline`, loads the vision tower, `Vision.EncodeAsync` takes a picture of any size, `GenerateAsync(..., pictures: ...)` several of them in one chat.
- `HubModelSource.KeepStoredAsync` asks the browser to keep what the site stores: Firefox gives a site 10 GB, and half of the disk with it. `BrowserModelFit.NeedsRoom` says when that is worth asking.
- Fixed: in Safari a model of more than one 128 MB part could not be opened after its download (Safari stores whole chunks where a part of one is written; SpawnJS 3.0.20 writes a copy of the part). `OpfsModelCache` drops such parts
  of an earlier download instead of going on after them.
- Fixed: `OpfsModelCache` in Firefox did not get over the visitor clearing the site's storage while the page is open; the next download failed.
- [Docs/language-models.md](Docs/language-models.md): chats from GGUF files, the two engines, memory, pictures.
- **Gemma 4 E2B and E4B**, by Joshua Bredwell (`Rpgdudester`, #4): the last blocks attend over the keys and values of an earlier one, and every block adds an embedding of its own, read row by row from the file. Text only so far. Google's own Q4_0 files give llama.cpp's tokens (171 of 171 each, fed the same text), at 22 and 38 ms a token on an RTX 4070 with CUDA.
- **The same mesh every time:** TRELLIS.2's device simplifier (`GpuMeshSimplifier`) summed the vertices' errors in the order the threads ran, so one picture and one seed could give two slightly different GLB files. (found by Worf)
- **LoRA training in a browser and on small cards:** `GgufLoraTrainer.CreateFromStreamAsync` takes any seekable stream (a model in OPFS) and never holds the file in memory. With `LossOnLabeledPositionsOnly` the logits exist for a part of
  the labelled positions at a time: 825 of them with Qwen3's 151,936 tokens asked for three buffers of 512 MB, now for one of 64 MB. Same loss and gradients. (Worf)
- **Pictures that stay on the device, also from SD Turbo:** `ImageGenerationInput.DeviceImage` gives `ImageGenerationResult.DeviceImage`, as FLUX.2 does. `ImageTensorKernels.FromRgba` and `ToRgba` turn packed pixels (a canvas, a
  PNG file) into such a picture and back. `Flux2ReferenceImage.FromPrepared` takes a reference picture that `Flux2ReferencePrep.PrepareDeviceAsync` has shrunk already: of ten large photos only one at a time lies on the device in full size. `ModelResidency.EnsureRoomForAsync(key, extraBytes)` makes room for one run that needs more than usual, beside a model that is loaded. (Worf)
- **A picture can be stopped:** `Cancel` on `ImageGenerationRequest`, `Flux2Request` and `Flux3Request`, inside a download, before each stage and denoise step and between pictures. The device then holds what a finished
  picture leaves there. `ImageGenerationPipeline.CreateAsync` (SD Turbo) and `Flux3CaptionWriter.WriteAsync` have overloads with a token.
- A cancelled request stops while its prompt is read, about half a second of work later at most (or one layer, if that takes longer); it used to run to the prompt's end, and the next request waited. Complete parts of the prompt stay
  (1,024 tokens each on the batch decoder and with mixtures of experts), and the same prompt goes on behind them. `InferenceSession.RunDecodeStepAsync` takes a `CancellationToken`, and `GenerationStats.PrefillTokens` says how much of a cancelled prompt was read.
- **A system text is read once** with Qwen4, Qwen3.5 and LFM2 too, whose states describe one position: a new conversation with the same system text, or a history that differs from what was generated, had the whole prompt read again. Now it goes on
  behind the system text, or at the end of the last prompt. `WarmUpAsync(system: ...)` on `GgufTextGenerationPipeline` reads the system text before the first message. The answers are those of a fresh start.
- GGUF files with weights of the types IQ3_XXS, IQ3_S and IQ4_XS: the experts of Unsloth's UD-Q2_K_XL of Qwen4-35B-A3B. They stay in their format on the device, as the other types do.
- `kvPrecision` on `GgufGenerator`: the K/V store in bf16 (as before), fp32, or the new fp16, which has the size of bf16 and an eighth of its rounding error.
- Device memory goes back when it should: `InferenceSession.ReleaseWorkingMemory` and `Dispose` free the kernels' own scratch too (attention's split keys and values stayed until the garbage collector ran), and `ReleaseWorkingMemory` what a session kept for each size of input (a vision tower's
  position embedding, resized for every size of picture). A `GgufGenerator` load that fails leaves nothing behind, and its `DeviceBytes` counts the vision tower.
- Fixed: a prompt run again beside a recorded decode step (WebGPU) or a captured CUDA graph could free buffers the recording still writes (WebGPU: "used in submit while destroyed").
- Fixed: a recorded graph with a softmax (CUDA, WebGPU) lost buffers it reads when the same session then ran a larger input.
- **Mixture-of-experts models larger than the device's memory**: the experts stay in host memory and move through a pool on the device, sized from what is free (`expertCacheBytes`). The output does not depend on the pool's size.
- With a GGUF file and little free host memory the experts stay in the file and are read when they are needed (an eighth of the computer's memory stays free). Qwen4 35B-A3B then takes 1.6 GB of host memory instead of 13.8, and is slower: 300 tokens in 30 s
  instead of 16 for a chat's first question, 16 instead of 11 for its fourth (RTX 2060, CUDA). The stream must stay open. `GGUF_MOE_IN_FILE=1` or `0` decides it by hand.
- **They run in the browser too (WebGPU)**: Qwen4 35B-A3B in Chrome on an RTX 2060 takes about 110 ms a token in a chat's second answer, with a pool of 7 GB. The experts are chosen on the device, so a decode step is recorded as with other models, and it stops
  only where an expert is not in the pool. `ExpertRouting.Enabled` (null: on for WebGPU) turns it off or on.
- A page cannot ask how much device memory is free. `DeviceRoom` measures it before a mixture-of-experts model of more than 2 GB is loaded there (3.3 s on an RTX 2060), and sets it as the accelerator's `DeviceMemoryBudgetBytes` when the model does not fit. While it searches, a few parts of 512 MB at most go through the memory of the PC, not the whole card.
  An application that sets a budget or `expertCacheBytes` itself is not measured.
- What a GGUF model needs, before anything of it is downloaded: `HubModelSource.GetNeedsAsync` (its header by ranged requests: download, weights, experts, working memory) and `GetFitAsync` (that held against this browser: what is stored already, the room left,
  and in words what speaks against it). `RemoveGgufAsync` removes all files of a model from the browser's storage. The AI Chat page asks this way before it loads Qwen4.
- `GgufSupport.OfKind("qwen35")` gives the standing of a kind by its name alone, for a list of models whose headers were not read.
- **Does this GGUF model run here?** `GgufSupport.Of(header)`, and `HubModelSource.GetSupportAsync(repo, file)` before anything is downloaded, answer from the file's header: `Checked` (real files of the kind gave another engine's tokens), `Expected` (its
  rules are built, no real file was tried) or `NotSupported`, with what is missing in words, the engine it would get and its chat format. The answer comes from the code that would load the model. `GetFitAsync` has it too, and loading a model that does not
  pass prints a warning.
- Split GGUF models (`name-00001-of-00003.gguf`), from files and from the hub. GGUF types IQ4_NL and Q5_K. YaRN and linear RoPE scaling from the file's keys.
- Demo: every page says when the browser is building a model's GPU programs, and how many. On a first visit that takes seconds to more than a minute, and the page looked as if it hung.
- SD Turbo runs on Wasm, for machines without a GPU: 256 x 256 in 41 s instead of 304 (fp16 convolutions on the CPU kernels). `/generate` falls back to it.

- **Models from ONNX Runtime's optimizer, Optimum and onnxruntime-genai:** 109 of the 160 operators of its own domain (`com.microsoft`), before 22. Among them are the attention operators with their caches (`Attention`, `MultiHeadAttention`, `GroupQueryAttention`), `MatMulNBits`,
  `GatherBlockQuantized`, `QMoE`, `MoE`, the fused layers of BERT, T5, Gemma and Stable Diffusion, and the quantized ones. Checked against ONNX Runtime 1.32 in 603 cases. [Docs/operators.md](Docs/operators.md) lists what is missing; a model that needs one of
  those is refused by its name.
- **Weights of a few bits in ONNX files stay packed on the device** (`MatMulNBits`, `GatherBlockQuantized`, `QMoE`, `DequantizePacked`), instead of taking 4 bytes each.
- **TensorFlow Lite: all built-in operators that have a kernel there**, except those for text and 64-bit random numbers. Also branches, loops and calls, variables, states of recurrent layers
  (`session.HasVariables`, `session.ResetVariables()`), sparse weights, and the custom operators of MediaPipe, speech commands and object detection. [Docs/tflite.md](Docs/tflite.md).
- **TensorFlow SavedModels**, the folders that `tf.saved_model.save`, Keras and TensorFlow 1 write, without converting them first: `InferenceSession.CreateFromSavedModelAsync` from a folder, a server or any source of streams. The
  weights go from the files to the device one by one. [Docs/tensorflow.md](Docs/tensorflow.md).
- **TensorFlow: frozen graphs of TensorFlow 1 and 2** with 299 operators, before about 80 names, most of them wrong. Also functions, branches and loops in both forms, lists that loops fill, so the recurrent layers of Keras, spectra with complex numbers inside the graph, and pictures with channels
  first. [Docs/tensorflow.md](Docs/tensorflow.md).
- ONNX's newer operators: `Attention`, `RotaryEmbedding`, `LinearAttention`, `CausalConvWithState`, `GroupedMatMul`, `DequantizePacked` and the others of onnx 1.24.
- `ML_SLOW_STEPS=5` (or `SlowSteps.Report = 5`) writes the five steps a model kept the device busy longest with, after every asynchronous run. For cards whose driver is reset when one launch takes too long: the error names another step then.

**Faster**

- **Long prompts are read in parts that fit the device,** on both GGUF engines and for every kind; before, only the batch decoder and mixtures of experts did. The first part is small, and the next ones are sized by the times measured, so that no single
  launch keeps the device for more than about half a second: a prompt of about 1,700 tokens read in one pass reset the driver of a GeForce 940MX (found by Worf). The answers are the same.
- **`TextGenerationPipeline` keeps the keys and values of an ONNX decoder** (`past_key_values.*` in, `present.*` out, with or without `use_cache_branch`): a token no longer runs the whole text again. The past has a fixed size
  with a mask over its unused rows, so every token runs the same recorded shapes, and older GPT-2 exports, which count positions from the length of the past, work the same way. The tokens are ONNX Runtime's. DistilGPT-2 with
  OpenCL on a processor: 0.28 s a token, however long the text is. `KeepsPast` says whether a model can. The demo's `/text-gen` uses it, now with the graph optimizer.
- **Picture, video and 3D models start sooner in the browser:** the large matrix products they share had one shader for every kind of weights, with the end of the kernel written out 64 times. Now each kind has a small shader of its own
  (13,289 -> 259 basic blocks), and the pages build only what they use, while the model still downloads. The first launch in Chrome on an RTX 2060: 21 s before, about 1 s now, with the same bits and the same speed afterwards.
- **Attention spreads its keys over many thread groups** (WebGPU, OpenCL, CUDA; no subgroups needed). RTX 4070:
  a decode step at 1,024 keys on WebGPU 1.5-1.8 -> 0.11-0.13 ms, at 4,096 keys 5.8-6.8 -> 0.13-0.15 ms; Gemma 3 270M reads 1,769 tokens on WebGPU in 151 ms instead of 2,067, on CUDA in 106 instead of 144, on OpenCL in 125 instead of 173.
- Attention with a sliding window walks the window instead of every key.
- **Short prompts, or the few new tokens of a longer one, are read faster on cards without tensor cores** (9 to 63 tokens, Q4_K_M and Q6_K files). They went to a kernel that takes the weights byte by byte: 40 tokens of Llama 3.2 1B on a GeForce 940MX with OpenCL now go at 46 a second instead of 10.
  Up to 32 of them have a tile of their own (11 to 20 % less time than the one of 64), and where that is faster they go through the kernels of a decode step, eight at a time: on an Intel HD 620 10 tokens take 0.6 s, with a tile 2.8. The chip decides
  (measured on these two); `FusedDequantMatMul.RowGroupsTo` or `GGUF_ROW_GROUPS` sets the number of tokens by hand.
- **Files whose table of words is in `IQ3_S`, `IQ3_XXS` or `IQ4_XS` answer.** Qwen 2, Qwen 3 and Llama files of these types with an output matrix of their own (IQ3_XS, IQ3_M and IQ4_XS files of bartowski and mradermacher) loaded, were called fit to run, and failed at the first question:
  the batch decoder had no lookup for such a table (found by Worf).
- **Prompts on slow cards without tensor cores:** a prompt that is read in parts has no part of fewer than 64 tokens but the last one. LFM2 1.2B on an Intel HD 620 ended with parts of 32, which take twice the time a token (found by Worf). The rows behind whole
  tiles no longer cost a whole tile: 65 tokens took nearly as long as 128. And a part whose time is known is not timed again: every prompt of 32 tokens and more was, which cost 12 % of a short one on a GeForce 940MX.
- On CUDA with tensor cores: attention with heads of 72 (Qwen4's vision tower) 57.4 -> 6.0 ms over 4,096 tokens, and linear layers with fp16 weights 1.5 to 6 times faster from 16 rows on (RTX 4070). The whole tower on an RTX 2060: 768 x 768 2,642 -> 392 ms.
  Where the device has no room for the copy of keys and values these kernels read, they take a few heads at a time instead of leaving the picture to the slow kernel (2048 x 2048 beside the full model).
- Steps of two to eight tokens read each weight once: four tokens of a cut of Qwen4 on an RTX 2060 33 -> 13 ms.
- `GgufGenerator` and `GgufTextGenerationPipeline` on WebGPU decode by replaying a recorded step without being asked to (`EnableWebGPUDecodeCapture` was off by default), and Qwen3.5 can (its Gated DeltaNet state had ruled that out).
- WebGPU submits by the amount of queued work instead of after every heavy node: D-FINE-S 54 / 49 -> 45 / 42 ms a picture.
- `CopyToHostAsync(offset, count)` reads only that range. After a long prompt every token of a mixture-of-experts model copied a megabyte per block.
- A GGUF read straight over HTTP in the browser (`FetchRangeStream`) is read in the order of the file, and a range request after a jump begins small. Before, the loader jumped about in the file and each jump asked for 64 MB: by its header, a
  model of 676 MB (Qwen2.5 0.5B) took 3.3 GB. Loads through the model cache were not affected.
- Many small ranges of a model in browser storage are read in one call: 32,768 rows in 0.35 s, one by one about 35 s.
- **Decoding on CUDA has kernels laid out by the shape of the matrix,** for the types and shapes they are the faster ones for. RTX 4070, times as fast as before: Q5_K 1.0 to 7.9 (it had no vector kernel), Q8_0 0.9 to 4.2, Q4_K with rows of up to 1,024 values 1.0 to 5.7,
  Q6_K with rows of 256 values 1.2 to 1.9. `FusedDequantMatMul.ShapedRows` (`GGUF_SHAPED_ROWS=1` / `0`) turns them on or off for all.

**Fixed**

- `Asin` and `Acos` are right to six digits on every device. WebGL on Windows took Direct3D's own, which are off by up to 7e-5 (0.00007 for the arcsine of 0).
- **A desktop download no longer waits forever for a host that stopped sending.** `HttpClient.Timeout` ends with the headers of a response, so a connection that stayed open and went silent held the load for good. After 60 seconds without a byte
  (`HttpClientModelSource.StallTimeout`) the file is asked for again from the bytes already stored; a slow line that moves is left alone. `HuggingFaceClient.DownloadAsync`, `InferenceSession.DownloadBytesChunkedAsync`, `WeightLoader` and the model
  inspector have the same limit.
- `HttpClientModelSource` puts the HTTP status into the `HttpRequestException` of a failed download. Without it a file that is not there (404) was taken for a broken connection and asked for five times, for about 15 seconds.
- **Two tabs that load the same model:** one loads it, the others wait and then open the same files. Before, the second tab wrote parts the first one had stored and could set a finished entry back to "not complete" while the first was
  reading it. New: `IExclusiveModelStore.TryHoldAsync` (one lock of the browser per entry) and `ModelDownloadProgress.InAnotherTab`, true while another tab is loading the file. Removing or clearing an entry that another tab is loading
  throws, evicting passes over it.
- **`WavDecoder` read every WAV file as if it had 16 bits:** files of 8, 24 or 32 bits and of floats became noise, more than two channels were mixed up. It reads all of them now, and A-law and mu-law; `WavDecoder.Decode` gives the sample rate too.
- TensorFlow constants whose last values are all the same are written up to the first of them; the rest was missing.
- Demo: /whisper took every WAV file for one of 16 kHz, so a usual recording (44.1 or 48 kHz) was heard at the wrong speed. It and /tts take any recording the browser can play now.
- **Safari ended the page when a mixture-of-experts model took much of the card.** WebKit counts the buffers of a page as its memory, ends it at about 8 GB (a Mac with up to 16 GB of RAM), and is fast until then, so there is
  nothing to measure, and trying it out ended the page by itself. The loader tries nothing there and takes at most 5.4 GB, with what the page holds already, and leaves a prompt's memory free too: about 2,000 MB for the experts of Qwen4 35B-A3B.
- **Safari kept a second copy of every downloaded model on the disk,** where neither the page nor the user finds it ([WebKit bug 337393](https://bugs.webkit.org/show_bug.cgi?id=337393)). The store writes its parts through a worker there now;
  other browsers write as before. Needs SpawnDev.SpawnJS 3.0.21.
- **A download that goes silent goes on:** a connection can stop without an error, and the download then stood still. When nothing has arrived for 15 seconds (`HttpModelDownloader.AskAgainAfter`; longer on a slow line), the part everything waits for
  is asked for a second time, and the first answer counts. The first request keeps running, so a slow line loses nothing.
- **A stored model could look as if it were missing,** and was then downloaded again, when it was opened at the moment another tab wrote its record: the record is gone (Chrome) or empty (Safari) for an instant. `OpfsModelCache` now waits for it.
- ONNX constants stored as int16, uint16, uint32, uint64 or packed int4, uint4, int2 and uint2 are read; a model with one failed to load.
- Decoding kept every scratch buffer it had outgrown (split K/V attention: 2.1 GB at 32,000 tokens). They grow by doubling now.
- A run in which a node throws gives its buffers back to the pool.
- **A model load that ended early kept its memory:** a stop or a lost connection while a GGUF file was loading left every quantized weight on the device until a garbage collection (session engine), and in ONNX files the
  fp16, integer or bool weight being read. `Gemma4MultimodalPipeline`, `AsyncDepthPipeline` and `PromptMatchScorer` kept their first model when the second failed to load. And when the device was lost, the load
  reported that the waiting had failed, not why it had ended.
- **Models that read their file while they run (Gemma 4 E2B and E4B, Qwen4) lost it** when `InferenceSession` had opened it itself in a browser (`CreateFromHuggingFaceAsync`, `CreateFromFileAsync`, `CreateFromGGUFAsync`): it was closed after the
  load. The session keeps it now and closes it with itself, as `CreateFromGGUFFileAsync` did already.
- `Flux2Pipeline` and `Flux3Pipeline` loaded their weights with the token given to `CreateAsync`: cancelling it later broke every run.
- `ScatterND` compared every output element with every update. ZipVoice builds a table of positions that way once the reference and the new sound are longer than about 1,000 frames: 13.3 billion comparisons in one launch, which made Windows
  reset the driver of a GeForce 940MX. The work now grows with the updates plus the outputs, on every backend but WebGL. (found and measured by Worf)
- FLUX.2 with a kept transformer: a new prompt loaded the text encoder beside the last picture's 3.2 GB of feature maps. They are freed first.
- The WebGPU, CUDA and session captures refuse graphs whose launches depend on data read back during the run (mixture-of-experts routing by the host); such a capture ended the CUDA process.
- `OpfsModelCache` keeps an entry whose files another tab holds open, instead of losing track of it.

**Models over WebTorrent: SpawnDev.ILGPU.ML.WebTorrent 1.0.12 on SpawnDev.WebTorrent 4.2.28** (from 4.2.26)

- v2 and hybrid torrents get the hashes that other clients compute, so a torrent made with this version has another info hash than one made of the same files before. Torrents that are already in use go on working.
- Safari no longer keeps a hidden copy of every stored file, which could fill the visitor's disk, and stores torrents of several files rightly.
- An interrupted download goes on where it was. Magnet links that have only a v2 hash work.

**Tests**: comparisons fail on NaN and on short outputs. The xUnit project is gone; what only it covered runs on every backend with the other tests.

**Training on drivers that do not clear new memory**

- **A new `TrainableModel` starts with a bias of zero on every driver.** Its buffer was allocated and never written, and the first forward pass read it. NVIDIA hands out cleared memory, so nothing showed there; on PoCL, an OpenCL driver
  for processors, the network started with garbage and did not learn. ML's OpenCL tests now also run on GitHub's machines, which have no GPU, with PoCL and with Intel's OpenCL driver for processors (`.github/workflows/opencl-tests.yml`).

**Files from strangers**

- **Security: a TensorFlow Lite file whose tables lie far apart** could keep `TFLiteLoader.LoadFromStreamAsync` and `InferenceSession.CreateFromTFLiteStreamAsync` busy without end in sight: it was parsed from the start for each of them. Up to 5.8.85.
- A GGUF file whose number of attention heads is 0 or a list with a number for each layer, or whose vision tower does not say how wide it is, is refused with a message that says so. It ended in a division by zero.

## 5.8.85

5.8.84 with safe readers for model files, 3D models, recordings and motion clips. Nothing else changed.

- **Security: model files and 3D models from strangers.** A GGUF file of arrays inside arrays and an ONNX file of graphs inside graphs ended the process; a GLB, ONNX or PyTorch file with a length that leads backwards was read for
  ever; counts and lengths took memory before anyone looked whether the file has as many bytes. All of them are refused now (GLB, GGUF, ONNX, TensorFlow, CoreML, TensorFlow Lite, SafeTensors, PyTorch). Up to 5.8.84.
- **Security: sizes that only the file claims.** A number of layers far beyond the tensors that are there built a graph until the memory was gone (GGUF, SafeTensors with its config.json); a tensor of a few bytes and a huge shape took device or
  host memory for the shape, or was filled up with the bytes behind it (GGUF, ONNX, TensorFlow Lite, PyTorch); a small file could name the same bytes as thousands of tensors. The heads and widths in a GGUF file's metadata
  are compared with its tensors: caches were made and kernels read by them, behind the end of a buffer if the file said so. SafeTensors whose tensors lie over one another are refused, as the format
  wants it. Up to 5.8.84.
- **Security: the same for recordings, meshes, rigs and motion clips.** `WavDecoder` never returned from a chunk whose length leads backwards; `OBJExporter.Load` gave out faces of vertices that do not exist; `RiggedGlb`, `GltfSceneComposer`,
  `MotionClip` and TensorFlow constants believed any size a file claims; packed archives could unpack to any size. Up to 5.8.84.
- **Security: a tensor whose shape has more values than an int counts is refused.** The product wrapped around to a small number, so the memory was smaller than the shape says. Up to 5.8.84.
- **Tool calls of Gemma 4 with a list the model forgot to close (`call:f{a:[1}`) were read for ever** and took all memory; lists inside lists ended the process. A chat template of many blanks kept the search for its system prompt busy for hours.
- **ONNX files with their weights in a second file:** whole numbers of 8 bytes without a `length` were read by half. `BufferPool`'s three functions that load weights from a stream take the number of bytes as a `long`.
- `WavDecoder` reads recordings whose length was never filled in and files with a chunk of odd length. `OBJExporter.Load` reads faces of more than four corners and faces counted from the end. A rig whose joints do not come after the joint they hang
  on is refused: its positions were wrong.
- **GGUF: `general.alignment` was never applied,** so a file whose tensors start at another boundary than 32 bytes was read at the wrong place.
- **SafeTensors:** `SafeTensorsParser.ParseShards` read F32 at the wrong place and failed on F16 and BF16; `F8_E4M3` and `F8_E5M2` were decoded as F16; the smallest F16 numbers became 0. A tensor whose bytes do not fit its shape is refused.
- `GLTFLoader` reads files of other programs: values side by side (`byteStride`), offsets that are left out, 8 bit indices, meshes without indices.

## 5.8.84

5.8.83 with one fix, for every app that opens picture or splat files from other people. Nothing else changed.

- **Security: a picture file from a stranger could end the process.** An Exif table that points at itself was followed without end (a stack overflow, which .NET cannot catch), a PNG was unpacked without a limit and could name
  a chunk of 2 GB, and a WebP chunk could lead backwards for ever. `PngDecoder.DecodePixels` reads the rows of the picture and nothing else, and gives null for a size the file cannot fill. `SPZParser` and `PLYParser` refuse
  more points than the file has bytes for, and `PLYParser` reads `char`, `ushort` and `uint` properties. Up to 5.8.83; with files from others, check the size with `GetDimensions` first.

## 5.8.83

On SpawnDev.ILGPU 5.4.92. Its Wasm backend now keeps buffers in place between launches by default ("buffer homes"): a buffer read the same way by
launch after launch gets one place in the workers' memory instead of being copied in each time. 5.4.92 also fixes 5.4.91's placement of a view after an
odd-length buffer, which could trap an atomic ("unaligned access").

- **Wasm: chat decode faster with no change in this package.** qwen2.5 0.5B Q8_0 on 12 threads, homes off -> on: 705-709 -> 641-677 ms a token
  (runs 240 and 242). Kokoro (text to speech) is unchanged, 2.77-2.88 s a sentence either way. `WasmAccelerator.KeepBuffersResident = false` restores the old behaviour.
- The chat pages (AI Chat, Self-Consistency) use ILGPU's default buffer handling again instead of setting their own.
- Tests: 84 model downloads load as seekable streams instead of whole-file byte arrays; the Kokoro and GGUF decode profiles measure settled runs
  (homes off / on / off / on) and print ILGPU's residency counters and per-dispatch breakdown.
- Release gate: all lanes on SpawnDev.ILGPU 5.4.91, 8542 passed, 0 failed (run 245, 3bb90e2c, HeavyModel excluded). On 5.4.92: the Wasm lane 1214 passed,
  0 failed, and the HeavyModel set (Kokoro, Whisper, DA3 Small) on every lane 80 passed, 0 failed (run 246).

## 5.8.82

On SpawnDev.ILGPU 5.4.85 (a Wasm kernel's measured time is kept per shape).

- **Wasm: quantized (GGUF) multiplies made for CPU workers.** Every GGUF multiply on Wasm took GPU kernels with emulated thread groups. Now a thread decodes a few
  weight rows (Q8_0, Q4_K and Q6_K a block at a time) and takes their dot products with every input row. 1024 -> 4864 alone: Q4_K, 64 rows 121 -> 7 ms, one row
  21 -> 2 ms. (A chat model decodes no faster yet: its time is in launching, which ILGPU is working on.)
- **Wasm: 1-D convolutions run on the 2-D CPU kernels.** Kokoro (text to speech), 1.62 s of speech: 6.4 -> 3.5 s on 12 threads; on the live demo, a Windows 11
  machine with 4 threads and no GPU, 58 -> 20 s.
- Demo: AI Chat picks its backend as the other demos do, so a machine without a GPU runs it on Wasm instead of an emulated WebGL.
- Wasm attention below 256 x 256 tokens a head stays on the per-query kernel, which is faster there since SpawnDev.ILGPU 5.4.84 (128 tokens: 6.8 against 8.3 ms).
- Release gate: all lanes 8541 passed, 1 failed (run 219, ec0e759e): that attention test at 128 tokens, fixed above. The changes after it touch Wasm only:
  the Wasm lane of the full gate again on them, 1214 passed, 0 failed (run 223).

## 5.8.81

On SpawnDev.ILGPU 5.4.83 (gives a Wasm launch workers by its measured time, and leaves large buffers in place between launches).

**Wasm, for machines without a usable GPU: vision models are 4 to 5 times faster.** One picture on 12 threads: RMBG 1.4 (background removal) 27.1 -> 5.5 s, Depth Anything V2
Small 13.1 -> 2.8 s. With ILGPU's older worker count the same code takes 11.9 and 6.9 s.

- Convolutions never take the GPU kernels (256-thread groups, emulated on CPU workers) any more. Large ones have a new kernel: 4 output channels by 8 columns at a time over a
  padded copy of the input (128 -> 64 channels at 512x512: 4.7 -> 0.4 s).
- Plain attention runs as matrix multiplies (6 heads, 1,370 tokens: 580 -> 70 ms).
- Layer and RMS norms, alone or joined with the residual add, run one thread a row (1,370 x 384: 28 -> 2 ms).
- All backends: 2-D transposed convolutions compute which taps meet an input where they tried every one (Depth Anything on Wasm: 300 -> 60 ms). Same results.
- Release gate: all lanes 8540 passed, 2 failed (run 212, SpawnDev.ILGPU 5.4.83): two tests of the Winograd and split-K convolutions expected Wasm to take
  those routes, which it no longer does; they now switch Wasm's own kernels off, as the other route tests do (run 214, all lanes: 10 passed, 0 failed).

## 5.8.80

On SpawnDev.ILGPU 5.4.82 (joins neighbouring sums of one thread into vector instructions on Wasm).

- **Dynamically quantized (int8) linear layers are one node instead of five**: the optimizer turns `MatMulInteger`, `Cast`, `Mul`, `Mul`, `Add` into ONNX Runtime's
  `MatMulIntegerToFloat`, which models may also contain themselves. ZipVoice's decoder: 5,950 -> 4,483 nodes a step.
- **`MatMulInteger` no longer copies a weight to subtract a zero point of 0**, and subtracts the others in one dispatch instead of three.
- **Wasm matrix multiplies work on 32 columns at a time and large-image convolutions have a stride-1 loop of their own**, which 5.4.82 vectorizes: 512^3 27 -> 10 ms,
  32 channels at 256x256 83 -> 39 ms. (On one and four workers: ILGPU 5.4.82 gives a dispatch one worker per 65,536 items, whatever an item costs.)
- `DynamicQuantizeLinear` finds the maximum and minimum together (three dispatches instead of five), and **rounds halves to even as ONNX does** (it rounded them up).
- Together, ZipVoice (3 s of cloned speech, first synthesis): WebGPU 5.8 -> 3.6 s, WebGL 84 -> 61 s, Wasm 80 -> 47 s.
- Release gate: all lanes 8534 passed, 0 failed (run 204, SpawnDev.ILGPU 5.4.82).

## 5.8.79

On SpawnDev.ILGPU 5.4.81.

- **1-D convolutions no longer pay a division and a remainder for every product**: Kokoro on Wasm 40.9 s -> 9.6 s for a 1.6 s sentence (RTX 4070 PC, 12 threads).
  `Conv1D` and `ConvTranspose1D` find the taps that count once per output. Same products in the same order.
- **Wasm has its own matrix multiply and convolution** (`Kernels.WasmGemm`, `Conv2DKernel.Wasm.cs`) instead of the GPU kernels, whose 256-thread groups it has to
  emulate: MatMul and fused linear 1.2 to 14 times faster with the same bits; convolutions of large images with few channels up to 4 times (the others keep the tiled
  kernels, which are faster there). Demo pages on Wasm, the same PC: Text to Speech 70 -> 19 s, Text Generation 63 -> 8 s, Background Removal 43 -> 30 s, Super
  Resolution 8.5 -> 2.9 s, Depth 23 -> 16 s.
- **FIX: `Conv` on [N, C, L] computed only the first item of a batch, and gave wrong results when the two ends are padded differently** (causal models).
- Demo: Text to Speech offers WebGL, for a PC with a GPU but no WebGPU (12.6 s against 19.3 s on Wasm, RTX 4070 PC).
- Release gate: all lanes 8520 passed, 0 failed (run 194, SpawnDev.ILGPU 5.4.81).

## 5.8.78

On SpawnDev.ILGPU 5.4.81 (Wasm radix sorts ~28% faster; on WebGL a host write into part of a buffer uploads only that part).

- **TFLite models load from a stream without entering .NET memory.** `InferenceSession.CreateFromTFLiteStreamAsync` (and `CreateFromStreamAsync`, `CreateFromFileAsync`,
  `CreateFromTFLiteAsync` in a browser) reads the file's tables only, then sends each weight to the GPU on its own. Both TFLite loaders no longer upload a second copy of
  every weight under its "_dequantize" name unless a node reads it.
- **FIX: the smallest float16 weights of a TFLite model were read as 0** (subnormals; 191 of BlazeFace's 101,390 weights).
- SpawnDev.ILGPU.ML.WebTorrent 1.0.11 on SpawnDev.WebTorrent 4.2.26: a browser downloading from a desktop seeder could stall for seconds to minutes after one lost
  packet, mostly past the first 60 MB.
- Demo: the webcam works again on Object Detection, Face Detection, Pose, Style Transfer and Depth to 3D (the camera was attached before its video element existed, so
  it never started). Text Generation and Depth to 3D run on every backend; live pages can switch backends while the camera runs.
- Release gate: all lanes 8504 passed, 0 failed (run 189, SpawnDev.ILGPU 5.4.81).

## 5.8.77

On SpawnDev.ILGPU 5.4.80.

- **First use in a browser: fused linear layers with an activation compile 12 times faster** (Depth Anything's MLPs). The activation's code stood in the shader once
  per output (64 times, 458 KB of WGSL); it now runs in one loop after the sums are stored (156 KB). Chrome, RTX 4070, the demo's /depth: first visit 27.4 s ->
  4.4 s, later visits 8.7 s -> 0.9 s. Same results; the loop costs at most 0.07 ms a layer on CUDA.
- Release gate: all lanes 8489 passed, 0 failed (run 186, SpawnDev.ILGPU 5.4.80).

## 5.8.76

On SpawnDev.ILGPU 5.4.80 (embedded shaders rebuilt: most now serve every device, Macs included).

- **Kokoro text to speech works on WebGPU on Macs.** The LSTM step bound 11 storage buffers and Chrome gives an Apple GPU 10, so every model with an LSTM
  failed there ("requires 11 storage buffer bindings"). Peephole weights now share the bias buffer. GGUF Qwen 3.5's recurrence kernel had the same problem; its
  parameters are scalars now. A new test generates every kernel with many buffers and fails above 10. `RecurrentKernels.LstmStep` lost its separate peephole view.
- **Attention on Wasm uses its own barrier-free kernel again.** Since 2026-12-07 plain attention took the GPU routes there too (256-thread groups and barriers,
  which Wasm emulates on its workers). `FusedAttentionOperator.GroupedOnWasm` brings them back for comparisons.
- Demo: on a machine without a usable GPU, pages prefer Wasm to the WebGL Chrome emulates on the CPU (2 to 7 times faster on the live pages); Depth, Snake and
  Speech to Text show run errors at the top of the page.
- SpawnDev.ILGPU.ML.WebTorrent 1.0.10 on SpawnDev.WebTorrent 4.2.25: a restored torrent adds the client's default trackers, so a model cached without trackers
  announces again after a reload.
- Release gate: 8484 passed, 1 failed (run 182: a test that required the GPU attention route on Wasm, corrected; every attention test then passed, run 184), on
  SpawnDev.ILGPU 5.4.80. Macs: run 181, 44 passed, 0 failed.

## 5.8.75

On SpawnDev.ILGPU 5.4.79.

- **WebGL works on Apple GPUs for the models that broke there** (TJ, the demo's benchmark page on a Mac). Apple's driver silently aborts a WebGL draw whose
  threads loop for long; it returns zeros and every later draw in the page fails. ILGPU's new WebGL check named the kernels, and on WebGL they now split their
  work: instance / group normalization, global pooling and reductions, attention, wide convolutions, GGUF matrix multiplies, ScatterND. Attention on WebGL
  also does far less work (each score is computed once). ILGPU 5.4.79 reports such an abort by the kernel's name instead of returning zeros.
  Open: ZipVoice on WebGL on a Mac no longer breaks the GPU but did not finish within 10 minutes.
- **Loading a model from a URL in a browser keeps it out of .NET memory.** `InferenceSession.CreateFromFileAsync`, `CreateFromOnnxAsync` and
  `CreateFromGGUFAsync` downloaded the whole file into a `byte[]`; the download now stays in JavaScript and the weights stream to the GPU (an 86 MB model:
  7-9 MB allocated in .NET). `CreateFromTFLiteAsync` downloads the same way but still reads the file into .NET: TFLite has no streaming loader yet.
- `atan2` of a negative zero has the right sign on Apple GPUs.
- Demo: every page falls back to WebGL or Wasm when WebGPU is missing and says so, the Backend dropdown really switches, and errors show on the page.
- Release gate: all lanes 8469 passed, 0 failed (run 178, SpawnDev.ILGPU 5.4.79); WebGL on three Macs 132 passed, 0 failed (run 179).

## 5.8.74

On SpawnDev.ILGPU 5.4.78. With SpawnDev.ILGPU.ML.WebTorrent 1.0.9.

- **A full storage quota evicts all the room a file needs, or nothing** (Lore, 12-16, live SpawnGen on a Mac with a small quota: every page load evicted
  ~200 MB of cached models for a 3.4 GB UNet that could never fit, streamed it anyway, and the next page downloaded the 200 MB again). When everything
  that may be evicted is smaller than the rest of the file, it all stays cached and the model streams uncached. Judged from the cache's own sizes at the
  failure, not `navigator.storage.estimate()`.
- **SpawnDev.ILGPU.ML.WebTorrent 1.0.9: SpawnDev.WebTorrent 4.2.24.** In Chromium browsers every healthy peer connection was torn down and remade each
  25 s (each incoming data channel was set up twice); dropped peers now also close their WebRTC connection. 1.0.8 and earlier have both bugs.
- Demo: the AOT publish leaves the unit tests and the desktop-only WebRTC stack to the interpreter (the Pages build had outgrown its runner); the Snake
  and DrawToLearn logic moved to its own project. PMT clears stale publish output before each publish.
- Release gate: all lanes 8458 passed, 0 failed (run 168, SpawnDev.ILGPU 5.4.78).

## 5.8.73

On SpawnDev.ILGPU 5.4.78.

- **A refused cache write no longer fails a model load** (Lore, 12-15: on a BrowserStack Mac, Chrome's OPFS threw "Failed to write data to data pipe"
  seconds after a quota eviction let SD 1.5's UNet resume). A store write that fails for any reason other than a full quota is now
  `ModelStoreWriteException` (never retried in place: the store failed, not the network), and the load streams that model uncached with its partial
  removed, as for a full store (`HttpModelDownloader.StreamUncachedWhenFull`).
- **A model load that fails part-way disposes what it built.** Every `InferenceSession` builder disposes its buffer pool and operator registry when it
  throws. Abandoned, those buffers were finalized during a later load and released GPU buffers an upload still named ("ilgpuWebGPUPlan.submitBatch:
  upload target ... is not held"); SpawnDev.ILGPU 5.4.78 also keeps a queued upload's target alive until submit.
- **SD 1.x attention at head width 40: V stored transposed** (`TiledAttention.SelfD40Vt` / `CrossD40Vt`, default; `DiTKernels.UseRb40Vt = false` or
  TRELLIS2_RB40VT=0 restores the previous kernel). Bit-identical. RTX 4070: CUDA 1.15x, WebGPU 1.17x at SD 1.5 768; Lore's RTX 2060 (Chrome,
  D3D12) even; Apple M6 (Metal) 0.5% faster a UNet call. The variant with P through shared memory (`UseRb40Pv`, off) is faster on the 4070 but 19%
  slower on the 2060 (it halves the warps an SM on Turing).
- Release gate: all lanes 8458 passed, 0 failed (run 165, SpawnDev.ILGPU 5.4.78).

## 5.8.72

On SpawnDev.ILGPU 5.4.77. With SpawnDev.ILGPU.ML.WebTorrent 1.0.8.

- **SpawnDev.ILGPU.ML.WebTorrent 1.0.8: HubModelStream no longer uses hub.spawndev.com's model proxy.** TJ (12-15): the hub is a WebTorrent tracker
  only; its Hugging Face proxy (`/magnet`, `/hf`, `/ollama`, `/model`) is retired. Files and web seeds come from models.spawndev.com
  (`ModelsBaseUrl`), and `GetMagnetAsync` / `GetOllamaMagnetAsync` build the magnet from the `{file}.torrent` beside each mirrored file (BEP 52
  hybrid, the info-hashes the hub's magnets carried; `xs` = the .torrent, `ws` = the file, `tr` = the hub tracker). A file without a .torrent
  throws `FileNotFoundException` (no hub fallback). Versions up to 1.0.7 stop working once the hub proxy is retired.
- PMT: a page whose main thread never yields can no longer stall a lane (`WaitForConditionAsync` bounds each poll; the single-pass runner has a host
  clock backstop); `Tensor_CopyToStreamAsync_SurvivesABusyDevice` yields to the browser's event loop (it livelocked the WebGPU lane for an hour once).
- Release gate: all lanes 8451 passed, 0 failed (run 157, SpawnDev.ILGPU 5.4.77).
- **SystemOne: batched choice.** `SystemOneDecisionHead.ChooseBatchAsync` answers many states in one forward (each row as `ChooseAsync` would);
  the Snake demo's policy evaluation plays its games in lockstep with it: WebGPU 49.3 -> 6.6 s, WebGL 42.2 -> 6.1 s, identical games.

## 5.8.71

On SpawnDev.ILGPU 5.4.77.

- **A full browser storage quota no longer fails a model load** (Lore, 12-15: on a fresh BrowserStack Mac profile FLUX.2 Klein failed after SD-Turbo
  and SD 1.5 with "The operation failed because it would cause the application to exceed its storage quota"). TJ's rule: models cached by EARLIER
  sessions are evicted, least recently used first (partials first), and the download resumes from its last durable byte; models THIS page session
  opened are never thrown away (`OpfsModelCache.SessionStartMs`); when only those are left, the model streams uncached from the source
  (`FetchRangeStream`: fetch ranges, bytes kept in JS, so the GPU upload stays zero-copy) and its partial is removed (a kept partial was evicted and
  rewritten by every next download). `HttpModelDownloader.StreamUncachedWhenFull` (default true; false = fail with `ModelStoreFullException`, "The
  browser's storage for this site is full: ..."), `LastQuotaEvictedBytes`, `LastStreamedUncached`. Lore's gate (Apple M6, fresh profile, SpawnGen):
  SD-Turbo, SD 1.5, FLUX.2 Klein all finish, pictures identical to the known-good runs, no file of the session evicted.
- TiledGemm: the WebGPU-only VecW form is the documented exception to the one-form rule: measured slower on CUDA (+20-24%) and OpenCL (+5-21%)
  (run 147); `TiledGemm.VecWOnCudaOpenCL` re-measures it. MathCost_MLHotPaths_Bench and Sd_VaeConv_Benchmark time both forms on every lane.
- Release gate: all lanes 8443 passed, 0 failed (run 152, SpawnDev.ILGPU 5.4.77); the quota tests (run 151).
- SystemOne_Snake_BehavioralClone_AgreesWithTeacher prints its phase times (WebGL: training ~109 s, the 10 policy games ~42 s on an RTX 4070 box).

## 5.8.70

On SpawnDev.ILGPU 5.4.77 (5.4.76's shared-memory race fix + 5.4.77's Metal accuracy: on Apple GPUs WGSL let Metal regroup the accurate math's
error-free transforms, so sin / cos lost up to 24 ulp, sinh(88.7) was NaN, cosh 53 ulp, pow 14 ulp; now guarded there, unchanged elsewhere).

- **Correct on Apple GPUs (TJ's DAv3 Mac depth bug).** On a BrowserStack Mac (Apple Silicon, Chrome) DAv3's depth was uncorrelated with
  onnxruntime (corr 0.04), and the 128 x 128 linear and the D40 flash attention were wrong. Cause (Data, ILGPU): threads wrote single floats
  into shared tiles that the compute loop reads as 16-byte vectors, and in WGSL lanes of one vec4 written by different invocations race
  (spec 8.5.1.3); Metal turned the lane stores into whole-vector read-modify-writes and lost writes. SpawnDev.ILGPU 5.4.76 scalar-backs any
  such shared array on every GPU (correct everywhere).
- **The hot kernels keep their 16-byte shared reads.** ML's large linear / matmul (`gen_linear_large.py`), large convs (`gen_conv2d_large.py`)
  and the D40 register-blocked attention (`gen_tiled_attention.py`) now allocate their tiles as F4 and store WHOLE F4s (each thread loads 4
  consecutive rows / channels / pixels / keys at one k), so 5.4.76 keeps array<vec4> for them. Same values in the same places, same sums in
  the same order: bit-identical (FusedLinear_LargeTile_MatchesRegBlocked_BitForBit, ConvSmallTile_MatchesTheLargeTileKernel_BitForBit,
  Sd_ConvExact_MatchesFloat64 on WebGPU, CUDA, OpenCL). The new load order also coalesces better: SD's D40 self-attention 15.6 -> 13.5 ms
  (MathCost_MLHotPaths_Bench, RTX 4070 WebGPU); the large conv ~5 TFLOP/s on 5.4.76.
- **The portable tiled GEMM has a WebGPU form of its own (VecW):** the DiT linears and the sparse / VAE convs. Its Vec form (16-byte reads of
  both tiles) writes single lanes and is scalar-backed by 5.4.76+ on WebGPU (the DiT linear 12.5 -> 14.7 ms); a whole-F4 B tile cost CUDA
  10-40%, so CUDA / OpenCL keep Vec and WebGPU takes VecW: A stored as whole F4s and read 16 bytes at a time, B scalar. RTX 4070 WebGPU: DiT
  linear 4096 x 2048 -> 8192 12.52 ms (Vec 14.68; 5.4.75 12.45-12.59); SD VAE decoder convs sum 104 ms fp16 (Vec ~112), 117 ms with the low
  halves (Vec ~124). Bit-identical (output hashes unchanged). `TiledGemm.EnableVecW` = the A/B switch.
- Demo: every generated WGSL kernel with a scalar-backed shared array prints `[ScalarBacked] <kernel>: <reason>` (PMT_CONSOLE_LOG=ScalarBacked).
- Release gate: all lanes 8440 passed, 0 failed (run 146, SpawnDev.ILGPU 5.4.77); the Apple set on a BrowserStack Mac 20/20 (run 143, 5.4.76).
- Tests: Bench_LargeConv_VsLargeLinear_SameGemm fills its inputs on the device; Ltx_DiTLinear_ProductionSize_MatchesHostReference skips
  Velocity (its message always said GPU backends); MathCost_MLHotPaths_Bench ramps GPU clocks before timing.

## 5.8.69

- **TRELLIS.2 no longer loses the WebGPU device on slower GPUs.** The mesh tail (DeviceMeshDenoiser: 4 rounds x (1 + 5 + 12) passes over the
  full remeshed surface; DeviceUvAtlas: normal smoothing, chart-normal passes, chart-grow rounds; TextureBaker: raster, near-raster, hash, bake,
  each dilation) never ended its command buffer, so in the browser each stage went to the GPU as ONE submission, and Windows resets a GPU whose
  one submission runs past ~2 s. On an RTX 2060 (Lore, SpawnGen), TRELLIS.2 after a Wan 2.2 run in the same page lost the device ~215 s in
  ("A valid external Instance reference no longer exists"; Display event 4101) in 3 of 5 runs. Now one command buffer a pass (browser only,
  microseconds each, the same dispatches in the same order). Lore's gate: Wan 2.2 -> TRELLIS.2 x4 plus all 18 SpawnGen examples in one page,
  all pass, 0 resets.
- `MathCost_MLHotPaths_Bench` keeps the GPU busy ~1 s before each measurement: short synced bursts left an RTX 4070 at 210-615 MHz (P8/P5) for
  a whole run and read SD's D40 attention at 32-34 ms instead of 15.6.
- Release gate: all lanes 8440 passed (run 135, SpawnDev.ILGPU 5.4.75); its 2 failures were a bench overrunning its 30 s budget with the same
  ramp (taken back out of that bench; run 136 green). Lore's TRELLIS.2 gate on an RTX 2060 above.
- PMT: `PMT_REMOTE=browserstack` (from SpawnDev.ILGPU's PMT) runs the browser lanes on a BrowserStack Mac / Windows browser. It reproduced
  TJ's DAv3 Mac depth bug (depth uncorrelated with onnxruntime on Apple Metal); the fix is in SpawnDev.ILGPU 5.4.76 (a WGSL data race: lanes
  of a shared vec4 written by different threads), verified 20/20 on the Mac.

## 5.8.68

On SpawnDev.ILGPU 5.4.75 (accurate default math: MathF exp / tanh / pow / atan2 ... accurate on WebGPU, and on CUDA without the toolkit; WebGL keeps GLSL's own,
an NVIDIA D3D11 driver miscompiles the accurate exp next to a log). Release gate: ML full gate on 5.4.75's code (local.3 = tag bc0ff0b5's library) 8440 passed,
1 failed (a new test's bound, fixed and green: run 125) (run 124). Third opinion for 5.4.75 (TJ's request to Data): ML's A/B and its WebGL catch are below.

- **Attention keeps the hardware exp** (`IntrinsicMath.Fast.Exp`, new in 5.4.75: exp2(x log2 e), within 4 + 1.25|x| ulp; arguments here are score - max <= 0):
  the generated portable flash kernels (gen_tiled_attention.py, 672 sites), FusedAttention (46), SD's native attention and the reference-attention softmax. With the
  accurate default these kernels ran 2.6-2.8x slower on WebGPU. MathCost_MLHotPaths_Bench, RTX 4070 WebGPU, 5.4.74 / 5.4.75 accurate / 5.4.75 + Fast.Exp:
  SD 1.5 768 self-attention (9216 x 9216 x 8, D40) 17.05 / 44.83 / 17.77 ms; a D64 self-attention (4096 x 4096 x 16) 28.04 / 79.14 / 13.6-15.5 ms (faster than
  5.4.74: the native exp2). Softmax, SiLU and the GELU-tanh epilogue are memory-bound and unchanged; everything elementwise stays on the accurate MathF. CUDA with
  the toolkit: D40 unchanged, D64 19.9 -> 13.0 ms. 17 attention tests (float64 / CPU / ORT oracles, LTX at 10k and 41k tokens, D40 register-blocked, biased,
  GQA / SWA, packed-attention fusion) green on all 6 lanes.
- **Pow with a constant exponent** (ONNX `Pow`, `ElementWiseKernels.PowScalar`): exponent 2 = x * x, 0.5 = sqrt with pow's edges, -1 = 1 / x, 1 = a copy, 3 =
  x * x * x (GELU-tanh exports carry Pow(x, 3)): exact or within 2 ulp in every math mode, instead of the general pow. `PowScalar_SpecialExponents_MatchCorrectlyRoundedPow`.
  It also found that 5.4.74's NATIVE pow on WebGPU / WebGL is wrong for negative bases (pow(-1, 2.5) = 1, want NaN); 5.4.75's pow is right.
- **New tests**: `MathEdge_ExpLogTanh_SpecialValues_MatchDotNet` (exp / log / tanh / sigmoid on -inf, -1e30, ..., 0, 88, 89, +inf, NaN, subnormals, every lane;
  WebGL's GLSL exp within its documented 3 + 2|x| ulp), `MathCost_MLHotPaths_Bench`, `DA3Small_EmulatedF16_MatchesNativeF16` (WebGPU: the Apple path, Half
  emulated: bit-identical for the fp32 DA3-Small). ML's full gate on 5.4.75-local.2 caught 7 WebGL NaN failures (training losses, SystemOne) from the accurate
  exp in the cross-entropy kernel; 5.4.75 ships with WebGL's GLSL exp because of it.

## 5.8.67

Release gate: all lanes 8424 passed, 0 failed (run 114, SpawnDev.ILGPU 5.4.74). Verified in SpawnGen by Lore on 5.8.67-local.2: TJ's 1024x768 x 257 upscale
clip in Chrome (RTX 2060) every latent frame uniform after the upscaler, 0 of 33 sampled frames grid, 257 frames at 1024x768 (19 min 40 s, was 22 min 28 s
broken); the same on CUDA (0 grid frames); 10 of 10 large example variants on WebGPU (LTX, LTX i2v, SD-Turbo, SD 1.5, FLUX.2 / FLUX 3 Klein, LLM) passing with
every sampled frame scored.

- **FIX: LTX two-pass clips in the browser came out as a flat grid in bands of frames** (TJ 12-13: 1024x768 x 257 with upscale, Chrome; CUDA clean).
  `SparseKernels.ConvTaps`' browser-only row chunks (a command buffer per 2^37 flops, the GPU watchdog) sliced the neighbour table at `taps` ints a row, but
  every gather kernel reads `nbr[m * 27 + tap]` (`SparseKernels.NbrStride`). A 27-tap convolution was unaffected; the latent upsampler's 9-tap conv (10,395 rows,
  chunks of 7,281) read past chunk 1's slice from row 2,427 (garbage: latent frames 8-22) and chunk 2 convolved the wrong voxels until its slice ran out
  (a displaced picture in 23-26, garbage from 27). Now sliced at the row stride. Any browser `ConvTaps` with fewer than 27 taps past one chunk was exposed
  (ONNX fp16-weight convs through `Conv2DGemm` above ~683^2 at 128 channels); `SdKernels.Conv` chunks itself correctly first. Found with the new per-frame
  stats (`[LtxStats] upscaled`: frames 8-22 / 27+ at half the spread). Tests: `ConvTaps_BrowserChunks_9And27Taps_MatchOneCall` (browser chunks == one call,
  float64 reference; red-checked: fails at row 26 with the old slice), `Ltx_LatentUpsampler_257Frames_FramesUniform` (TJ's size, every stage's frames uniform;
  failed on WebGPU before the fix, run 110), `Ltx_FirstPass_257Frames_KeepsEveryFrame`, `Ltx_Upscale_257Frames_NoGridFrames` (the whole clip, Lore's grid score).
- **LTX two-pass output at the requested size** (`LtxRequest.ResizeToRequest`, default true; `LtxVae.ResizeTo`): the official `LTXMultiScalePipeline` resizes the second
  pass's frames to the request (`F.interpolate` bilinear, align_corners false, no antialias, on the clamped 0..1 frames); we returned the second-pass size (TJ asked for
  1024x768 and got 1344x960). Fused into every result form's frame kernel on the device (`FrameRgbaResized`, `ChunkFramesNhwc01Resized`, `FramePlanesResized`).
  `Ltx_ResizeToRequest_MatchesTorchInterpolate` (vs torch 2.14's output), `Ltx_ResizeToRequest_FrontEnds_ChunksAndParts`.
- **`LtxPipeline.LatentFrameStats`** (env `LTX_FRAME_STATS=1`): per-step and post-upscaler `[LtxStats]` console lines with each latent frame's mean and spatial deviation
  (diagnosing TJ's 257-frame clip, whole latent frames flat).
- **`Ltx_DiTSelfAttention_ProductionSize_MatchesHostReference`**: LTX's DiT self-attention at 10,395 and 41,580 tokens (32 x 64, packed qkv, the portable kernel's
  query chunks) vs float64; chunked == one dispatch (runs 103/104: 4e-7 on WebGPU, CUDA, OpenCL).
- **`Ltx_DiTLinear_ProductionSize_MatchesHostReference`**: LTX's qkv / feed-forward linears at 10,395 tokens (bf16 weights) vs float64 on rows at every browser row-chunk
  edge; chunked == one call (runs 106/107: WebGPU 3.5e-6 with edges 4,081 / 5,446 / 8,162, OpenCL 3.5e-6, CUDA's bf16-activation path 6.2e-3).

## 5.8.66

Release gate: all lanes 8401 passed, 0 failed (run 102, SpawnDev.ILGPU 5.4.74). SD 1.5 768 on an RTX 2060 in Chrome (Lore, 5.8.66-local.2): a 20-step run
28.10 -> 26.6 s, one UNet call 682 -> 637 ms GPU, GPU dispatches -45%, SD's ONNX UNet 1,024 -> 641 nodes.

- **GEGLU fuses into one `GeGLU`** (`GraphOptimizer.FuseGeGLU`, `ML_OPT_SKIP=geglu`): diffusers' feed-forward gate as torch exports it (chunk(2) as two
  Slices with shape-derived bounds, erf-GELU, Mul) when the bounds are proved to be the two halves (int64 evaluation from the projection's width). The SD 1.5
  UNet's 16; bit-identical to the unfused Gelu + Mul (CPU accelerator, `ML_OPT_SKIP=geglu` A/B). `Fusion_GeGLU_MatchesOnnxRuntime`.
- `FuseAttentionPackedProjections` indexes consumers once an iteration: SD's graph is optimized inside the FIRST run (dynamic input shapes), and the pass's
  per-question node scans had added ~1.4 s to SD's first CUDA call (6.45 -> 7.86 s; now 6.12 s with all three new fusions).

- **Packed-projection attention** (`GraphOptimizer.FuseAttentionPackedProjections`, `ML_OPT_SKIP=attnpack`): the diffusers / SD UNet attention as torch exports
  it (per-head Reshape + Transpose of to_q / to_k / to_v, torch's sqrt(1/sqrt(D)) pre-scale, the output Transpose + Reshape back) becomes ONE `FusedAttention`
  that owns its projections: the weights packed once ([C, 3C] self, [C, 2C] k | v cross), one GEMM, and the tiled / width flash kernels read q / k / v
  token-major in place (`DiTKernels.TryAttentionTokenMajor`; new layouts `tm_qkv(_proj)` / `tm_q_kv(_proj)`; elsewhere an unpack fallback). The pre-scale is
  matched node by node before the kernels' 1/sqrt(D) replaces it. SD 1.5's UNet: 32 modules, 1,024 -> 689 nodes, 160 -> 32 Transposes; RTX 4070 CUDA one 768
  call 0.36 -> 0.28 s. `Fusion_PackedAttention_MatchesOnnxRuntime` (self at width 40, cross at width 24, batch 2).

- **Mul(x, Sigmoid(x)) fuses into one SiLU** (`GraphOptimizer.FuseSiLU`, `ML_OPT_SKIP=silu`): the SD 1.5 UNet's 47 resnet / time-embedding activations, two
  dispatches and an intermediate each. Bit-identical (the SiLU kernel uses the Sigmoid kernel's expression). `Fusion_SiLU_MatchesOnnxRuntime`.
- SpawnDev.ILGPU 5.4.74: deferred pipeline builds ON (a first dispatch's pipeline builds in parallel with the rest of the run instead of inside the
  queue; Lore, RTX 2060 Chrome, a TRUE first visit: SD 1.5's first UNet call 7.55 -> 3.62 s, the 20-step run 34.5 -> 30.6 s). No ML change.

## 5.8.65

Release gate: all lanes 8380 passed, 0 failed (run 94, SpawnDev.ILGPU 5.4.73). SD 1.5 768 on an RTX 2060 in Chrome (Lore): a 20-step run 34.2 -> 28.1 s,
the first UNet call 7.3 -> 1.2 s, the VAE decode's GPU time 2.5 -> 1.2 s.

- **Plain attention at other head widths as GEMMs** (`Kernels.GemmAttention`, the FusedAttention operator's route after the tiled flash widths; widths a
  multiple of 64, >= 1M query-key pairs a head): per head, kT once, then per chunk of query rows (scores <= 64 MB) q kT on the register-blocked matmul, a
  group-per-row softmax with the scale inside, and scores v. An SD 1.5 VAE decoder's 9,216-token 512-wide mid-block attention was ONE 1,358 ms per-query dispatch on
  an RTX 2060 in Chrome (54% of the decode's GPU time; Lore). The same fp32 attention in another sum order; `AttnOp_FusedAttention_GemmRoute_MatchesCPU`.
  Measured (Lore, 2060): the VAE decode's GPU time 2,506 -> 1,214 ms (the attention 1,358 -> 56 ms).
- **Winograd memory**: input/output chunks capped at 64 MB (`WinogradScratchMaxBytes`), the transformed weights at 256 MB (`WinogradWeightScratchMaxBytes`); and
  `InferenceSession.ReleaseWorkingMemory()` now also frees the session's Winograd / split-K scratch (`Conv2DKernel.ReleaseScratch`). For a once-a-prompt model
  (an SD VAE decoder: ~6 GB of pooled 768^2 activations kept on a 12 GB card, Lore), call `ReleaseWorkingMemory()` after its run.

- **Winograd F(2x2, 3x3) for stride-1 3x3 convolutions** (`Conv2DKernel.UseWinograd3x3`, browser on): 16 GEMMs on the 128x128 matmul (new
  `RegBlockedLargeBatchedImpl`) plus three light transforms; the weights are transformed each call into a scratch (no stored copy: SD 1.5's would be +1.7 GB).
  MORE accurate than the direct kernels in fp32 (each output sums C terms, not 9C; 0.30-0.55x the max error vs fp64 in numpy; `Conv_Winograd3x3_AtLeastAsAccurateAsDirect`
  holds it to <= the direct kernel's max and RMS error on WebGPU, CUDA and OpenCL). RTX 4070 WebGPU, SD shapes: 1.7-3.0x the direct large conv; RTX 2060 Chrome
  (Lore): an SD 1.5 768 UNet call 839.6 -> 684.2 ms GPU (-18.5%), a 20-step run -5.8 s. Scratch capped at `Conv2DKernel.WinogradScratchMaxBytes` (256 MB): the
  tiles run in chunks (bit-identical to one piece) and the scratch grows geometrically, so an SD VAE decoder's 768^2 convs no longer allocate (and retain) GBs.
- SpawnDev.ILGPU 5.4.73 (its shader store records the embedded shaders a visit used, so the next visit prebuilds their pipelines).

- **SD 1.5 in Chrome: the first UNet call 7.2-7.5 s -> 2.2 s, a 20-step run -11%** (RTX 2060, Lore): the heavy explicitly grouped kernels (large conv / linear /
  matmul, tiled attention) load with `KernelSpecialization(256)`, so their WGSL is the one dispatched (before, each 256-thread dispatch patched a @workgroup_size(64)
  shader and built its pipeline inside the queue: nine GPU-process stalls, ~5.5 s), and their WGSL is precompiled at build time and embedded in the DLLs
  (`[PrecompiledKernel(..., GroupSize = 256)]`, SpawnDev.ILGPU's Embedded packaging: a cold page generates none of them). `ShaderCacheStore.WarmOnceAsync` prebuilds
  the last visit's stored pipelines, in parallel, before the first run (SpawnDev.ILGPU 5.4.72 `PrecompileStoredShadersAsync`). A first-ever visit still builds
  each new pipeline at its first dispatch; SpawnDev.ILGPU 5.4.73's deferred pipeline builds take that out of the queue with no ML change.

- **Cold first runs give the browser page turns** (`GraphExecutor.BrowserYieldMs`, 200 ms): `RunAsync` hands the page a 1 ms timer between nodes once that much host time
  has passed (never inside a capture). A cold first run generates each node's kernels synchronously inside it: SD 1.5's first UNet call blocked Chrome's page 8.2 s,
  CLIP's 4.8 s (Lore). A warm run rarely reaches it. Outputs unchanged (a yield at every node vs none: bitwise, Chrome).
- Split-K measured on the RTX 2060 (Lore): -31 ms GPU a UNet call (869.7 -> 838.5), pictures within one 8-bit level on 0.1% of pixels; the steady calls are GPU-bound,
  so it reaches the wall clock. WebGPU: `Conv_LargeSplitK_MatchesUnsplit` green.

- **Large conv split-K where its grid cannot fill the GPU** (`Conv2DKernel.LargeSplitKBelowGroups`, browser 32 groups, desktop off; target 96): the K tiles in ranges, one
  a group, raw partial sums, then an ordered reduce (+ bias, activation). The browser's SD 12^2 convs ran 20 groups at ~1 TFLOP/s on an RTX 2060 (Lore's eager
  timestamps). Another sum order than the unsplit kernels (fp32 rounding only): `Conv_LargeSplitK_MatchesUnsplit` (SD 1280 -> 1280 at 12^2 and an odd batched,
  strided, ReLU shape) on CUDA and OpenCL; the unsplit kernels regenerate byte for byte.

- **Portable flash attention: all heads in one dispatch** (`DiTKernels.TiledAllHeads`, default on): the ONNX attention route ran a dispatch a head, so on an RTX 2060
  (30 SMs) a 96^2 head of 9216 queries was 72 groups (2.4 waves), 48^2 18, 24^2 5 (Lore's eager timestamps); now the token-major pack the tensor-core width kernels use
  feeds every head to one dispatch (576 / 144 / 40 groups). The same kernel and per-query arithmetic: all heads == a dispatch a head, bitwise, at D 40 / 80 / 160 on
  WebGPU, CUDA and OpenCL (`Trellis2_HeadMajorAttention_AllHeadsOneDispatch_MatchesPerHead`). RTX 2060 in Chrome (Lore): D40 -17%, D80 -34%, D160 -75%; an SD 1.5
  768 UNet call 922.7 -> 869.6 ms (-5.8%).

## 5.8.64

Release gate: all lanes 8363 passed, 0 failed (run 72, SpawnDev.ILGPU 5.4.69).

- **LTX / LTX-2 decode: two-level tiling** (Plans/ltx-decode-two-level-tiling-2026-12-10.md): where the whole-clip prefix to a checkpoint does not fit, the planner runs
  it whole to an earlier checkpoint, then in tiles (that range's halos) whose exact cores fill a checkpoint store of whole-frame parts, then the stage tiles read boxes
  across the parts. TJ's 1344x960 x 257 with device RGBA in Chrome's 6 GiB: checkpoint 2 with 6 x 2 x 4 stage tiles (halo 7) after 2 x 1 x 2 prefix tiles from
  checkpoint 1 (halo 6), instead of 9 x 2 x 6 tiles from checkpoint 1 (halo 10): ~2.2x one-pass work instead of ~13x by recompute arithmetic. Every plan that fits
  today is unchanged. Bitwise == one pass: forced two-level plans (CUDA, Chrome) and the planner's own (200 MiB budget, CUDA and Chrome); LTX-2's tiled decode unchanged.
- **LTX: frames as packed RGBA8 on the device** (`LtxRequest.DeviceRgbaFrames`, `WanVideo.DeviceRgbaParts`, `LtxVae.DecodeDeviceRgbaPartsAsync`): one int a pixel in parts
  of whole frames, nothing read back, a third of the float frames' memory, and the decode plan gets the difference. TJ's 1344x960 x 257 in Chrome planned 3,080 tiles
  around 3.8 GB of float frames (~140x halo recompute; the GPU ran at full speed doing ~35x the work, Lore's eager timestamps); around 1.3 GB of RGBA it plans 108.
  `LtxVae` logs each decode's plan and its inputs. Same bytes as `RgbaFrames` (Chrome: one part and parts of 5 frames, 0 bytes differ).
  `LtxRequest.RgbaRounding = RgbaRounding.Truncate01`: ComfyUI's IMAGE + savers byte for byte ((int)(255 * clamp((v + 1) / 2, 0, 1)) in float32): equal to truncating
  the float device frames, 0 of 1253376 channel values differ (Chrome).
- **LTX / LTX-2 video decode: the page keeps breathing** (`LtxVae.BrowserYieldFlops`): the decode queued the whole-clip prefix and a row of tiles without a wait,
  and Chrome blocked `GPUQueue.submit` on the page thread for 5-6.5 s every ~45 s at 1024x768 x 257 (Lore). The decoder ranges are async now and wait for the
  GPU every ~1e12 flops in the browser (both VAEs share the tiler). The same dispatches and bits: in Chrome a decode with a wait after every conv / resnet equals one
  without (0 of 1253376 values differ); tiled == one pass, bitwise, for LTX (Chrome) and LTX-2 (CUDA).
- **LTX-Video no longer freezes the page at large sizes** (`LtxDiT.ForwardAsync`, used by `LtxPipeline`): a whole denoise step was queued in one synchronous
  `Forward`, and at ~25k tokens (1024x768 x 257, second pass) Chrome blocked `GPUQueue.submit` on the page thread until the GPU drained: 97% of a 148.7 s long task
  was self time in `submit` ("Page Unresponsive"; Lore's CPU profile, RTX 2060). The async form waits for the GPU between groups of blocks in the browser
  (`LtxDiT.BrowserYieldFlops`, default 1e12: one block a wait at that size, a few waits a step at small sizes). The same dispatches and the same bits: the LTX
  stages test in Chrome runs it with a wait after every block, 0 of 76800 values differ.

## 5.8.63

Release gate: all lanes 8363 passed, 0 failed (run 57, SpawnDev.ILGPU 5.4.69).

- **Browser SD 1.x: -8% a UNet call on an RTX 2060 in Chrome** (998.7 -> 919.7 ms at 768, 20-step run 95.2 -> 88.2 s; Lore's same-session A/B):
  - **Register-blocked D = 40 flash attention** (`TiledAttention.CrossD40Rb / SelfD40Rb`): the scores as a 4 x 4 micro-tile GEMM a thread, one exp a score,
    ~3.5 FMAs a shared / shuffle op against ~1.7. 30 KB of shared memory: taken where the backend shuffles and a group may hold it (desktop browsers),
    else the previous kernels. CrossD40 262.9 -> 203.1 ms on the 2060; 4070 WebGPU 1.23x, CUDA portable 1.86x. `DiTKernels.UseRegisterBlockedD40`
    (default on). Gate: `Trellis2_FlashAttentionD40_RegisterBlocked_MatchesReference` (float64 oracle).
  - **3x3-specialised 128 x 128 conv** (`Conv2DKernel.UseLarge3x3Kernel`, default on): kH = kW = 3 constants, same bits; conv -5% on the 2060, OpenCL
    18-20%, CUDA ~5%.
  - Experiment, opt-in: `Conv2DKernel.UseLarge3x3TapMajor` (tap-major k order; another sum order): net +1.7% on the 2060, so off.

## 5.8.62

Release gate: all lanes 8360 passed, 0 failed (run 52, SpawnDev.ILGPU 5.4.69).

- **ShaderCacheStore now fronts SpawnDev.ILGPU's own store** (`SpawnDev.ILGPU.PersistentShaderCache`, SpawnDev.ILGPU 5.4.69): ML's store, lifted into ILGPU by Data,
  so a page that loads several SpawnDev libraries keeps ONE store for all of them instead of one per library writing the same set; ILGPU also stamps every entry
  with its kernel's source, so a kernel changed in any library is regenerated. The API is unchanged (every member forwards; still on by default in the browser);
  ML's pre-12-09 OPFS directory is removed once per page. `ShaderCacheStore_RoundTrip_ReturnVisitImportsEveryKernel` (now also checking the old directory is empty)
  + the ColdStart set on WebGPU: 8/0 (run 51): MobileNetV2 first visit 801 ms / 6 generated, return visit 55 ms / 0 generated.

## 5.8.61

Release gate: all lanes 8359 passed + the 1 network-timeout failure passing on rerun (run 49 + run 50, SpawnDev.ILGPU 5.4.67).

- **The 128x128 fused linear and MatMul read shared memory 16 bytes at a time too** (gen_linear_large.py, LIN_VEC4 default on): bit-identical
  (`FusedLinear_LargeTile_MatchesRegBlocked_BitForBit`, run 47 30/0). RTX 4070: 18-22% faster on CUDA and OpenCL (run 48); Chrome on an RTX 2060 (Lore): fused linear
  122 -> 115 ms a 768 UNet call (-6%), MatMul neutral.

- **The 128x128 portable conv reads shared memory 16 bytes at a time** (gen_conv2d_large.py, CONV_VEC4 default on): bit-identical
  (`ConvSmallTile_MatchesTheLargeTileKernel_BitForBit`, run 46 29/0). RTX 4070: CUDA's portable path 14-20% faster, OpenCL 8-12%; Chrome on an RTX 2060 (Lore): neutral
  (449 -> 441 ms a 768 UNet call's convs, at the noise level).

## 5.8.60

Release gate: all lanes 8360 passed, 0 failed (run 44, SpawnDev.ILGPU 5.4.67, forks 2.4.48).

- **SpawnDev.ILGPU 5.4.67**: its Wasm backend saves a barrier kernel's locals once per function instead of at every barrier site (Data: `TiledAttention.CrossD80`
  18,130,194 -> 186,113 bytes of WebAssembly, under V8's 7,654,321 limit), so the WORKAROUND in `DiTKernels.TryAttentionHeadMajor` is removed: FusedAttention takes the
  portable flash kernels on Wasm again. `AttnOp_FusedAttention_TiledFlashRoute_MatchesCPU` on the Wasm lane: 3/0 (run 43, on 5.4.67-local.2, the same fix as the stable).

## 5.8.59

SD 1.5 768 x 768: one UNet call on an RTX 4070 (CUDA) 0.69 -> 0.29 s at batch 1, 2.69 -> 0.99 s at batch 4; a 20-step batch-2 run on an RTX 2060 (CUDA; 5.8.58 ran
out of memory there) ~1314 s on the first build that ran it -> 72 s, and in Chrome on the same card 167 -> 138 s. Every tensor-core path keeps fp32 accuracy (values
split into fp16 hi / lo halves). Depends on SpawnDev.ILGPU 5.4.66 (forks 2.4.48). Release gate: all lanes 8359 passed (run 41) + its 3 failures fixed (rerun 61/0).

- **A 3x3 / stride 1 portable conv with the input staged once** (`Conv2D3x3PatchImpl`, tools/gen_conv3x3_patch.py; `Conv2DKernel.Use3x3PatchKernel`): per
  8-channel chunk each group loads its 10 x 18 input patch into shared memory and forms the 9 taps from it, instead of gathering every input 9 times from
  global. The same FMAs in the same order: bit-identical to the 64x64 kernel (`ConvSmallTile_MatchesTheLargeTileKernel_BitForBit`; run 38 29/0 on WebGPU /
  OpenCL / CUDA). At the same GEMM as the large linear (Bench_LargeConv_VsLargeLinear_SameGemm, RTX 4070): WebGPU 320->320 96^2 19.6 -> 3.5 ms (the linear's
  rate), 1280 24^2 6.8 -> 5.5; OpenCL 20-25% faster. Not on CUDA (1-3% slower there). OFF BY DEFAULT: on the target (Lore, Chrome on an RTX 2060, local.22)
  the SD 1.5 768 UNet's 3x3 convs went 394 -> 413 ms against the 128x128 kernel; kept as an opt-in for per-shape A/B.

- **The plain register-blocked MatMul gets the 128x128 / 8x8 kernel too** (`RegisterBlockedMatMul.RegBlockedLargeImpl`, tools/gen_linear_large.py matmul;
  `RegisterBlockedMatMul.LargeTileMinGroups` 16 in the browser, 64 on the desktop): bit-identical to the 64x64 one (`FusedLinear_LargeTile_MatchesRegBlocked_BitForBit`
  now covers it; run 36 23/0 on WebGPU / OpenCL / CUDA). For Chrome on an RTX 2060 (Lore: RegBlocked 81 ms of a 1072 ms SD 1.5 768 UNet call); measured on local.21: 81 -> 52 ms, call 1036 ms, run 138 s, pictures clean).

- **A 128x128 / 8x8 register-blocked fused linear** (`FusedRegBlockedLargeLinearActivation`, tools/gen_linear_large.py) for grids of at least
  `FusedLinearKernel.LargeTileMinGroups` (16 in the browser, 64 on the desktop) 128x128 tiles: the portable Conv2D's change, bit-identical to the 64x64 kernel
  for None / ReLU / GELU / SiLU (`FusedLinear_LargeTile_MatchesRegBlocked_BitForBit`; run 35 29/0 on WebGPU / OpenCL / CUDA). For Chrome on an RTX 2060,
  where the 64x64 one was 249 ms of a 1201 ms SD 1.5 768 UNet call (Lore). Measured by Lore on local.20: 249 -> 122 ms, call 1072 ms GPU, whole 768 b2
  run 143 s, pictures clean.

- **Portable D40 attention** (`TiledAttention.CrossD40` / `SelfD40`, gen_tiled_attention.py): 4 lanes x 2 queries a thread instead of 8 x 4 (the same
  128 queries a group): a lane owns 10 dims of the 40-wide head, 4 shuffles a key instead of 12. Flash oracle (D40 self + cross), the FusedAttention route
  and the width test's portable control pass on WebGPU / OpenCL / CUDA (run 34 9/0). For Chrome on an RTX 2060 (Lore: CrossD40 310 ms of a 1278 ms SD
  1.5 768 UNet call). Measured by Lore on local.19: CrossD40 310 -> 276 ms, the call 1238 -> 1201 ms GPU, pictures clean (same compositions).

- **A 128x128 / 8x8 portable Conv2D kernel** (`Conv2DImplicitGemmLargeImpl`, generated by tools/gen_conv2d_large.py) for convolutions with at least
  `Conv2DKernel.LargeTileMinGroups` (64) of its tiles that the 1x1 kernel does not take: half the shared-memory loads per FMA, the same FMAs in the same order,
  so bit-identical (`ConvSmallTile_MatchesTheLargeTileKernel_BitForBit` gains it and two multi-tile shapes; run 33 44/0 on WebGPU, CUDA, OpenCL). Direct-conv
  bench: CUDA 256->256 768^2 129 -> 88 ms (1.47x), OpenCL ~83 ms; WebGPU on an RTX 4070 512->512 192^2 31.0 -> 29.6 ms. On the target (Lore, Chrome on an
  RTX 2060, local.18, SD 1.5 768 UNet call): conv 647 -> 483 ms, call 1435 -> 1278 ms GPU, whole 768 b2 run 171 -> 156 s, picture check passed.
  Browser default `LargeTileMinGroups` 16 (every SD conv on the large kernel): Lore measured conv 483 -> 445 ms, run 156 -> 147 s; desktop stays 64.

- **ONNX MatMul with a shared 2-D fp32 weight on the CUDA tensor cores** (the same fp32-accurate linear as FusedLinear, zero bias): SD 1.5 768 UNet
  MatMul 24 -> 21 ms (b1), 82 -> 54 ms (b4); call 0.29 s / 0.99 s on an RTX 4070. `Op_MatMul_SharedWeight_TensorCoreRoute_MatchesFloat64` (relRMS 2.3e-7).
- **CUDA graph capture no longer suspends the conv / linear GEMM paths**: the recording now runs the same kernels as the direct forward (its warm passes
  allocate their scratch; the capture refuses to record while they still allocate). With fp32-weight convolutions on the tensor cores the suspended capture
  replayed a different computation (`Warm_MobileNetV2_DirectVsCapture`: 1987 of 2000 values differed; found by the CUDA sweep, run 30). WebGPU still
  suspends (its replay of the GEMM conv was 6x slower). CUDA capture tests: run 32 11/0.
- **The portable implicit-GEMM Conv2D** (`Conv2DImplicitGemmImpl`): each thread's output pixels decoded once and the tap once per k tile, the next k tile
  prefetched into registers. The same FMAs in the same order: bit-identical (`ConvSmallTile_MatchesTheLargeTileKernel_BitForBit`; run 31 30/0 on WebGPU +
  CUDA). 10-13% on CUDA's portable path, but only ~1% on the target (Lore, Chrome on an RTX 2060, SD 1.5 768 UNet call: 654 -> 647 ms; still ~1.4 TFLOP/s).
- **SessionGraphCapture.CapturePinnedBytes** and a warning (status + console) when a WebGPU capture WITHOUT KeepDrains pins more than `PinnedWarnBytes`
  (1 GiB): Lore 12-08, the SD 1.5 768 UNet replayed in 5.2 s pinned vs 1.46 s with drains. Verified by Lore on local.17: it fires with 9959 MiB pinned.

- **Tensor cores for the SD 1.x UNet at fp32 accuracy (CUDA)**: SD 1.5 768 x 768 UNet call on an RTX 4070 0.69 -> 0.36 s at batch 1, 2.69 -> 1.25 s at
  batch 4 (PyTorch on the same card: fp16 0.065 / 0.259 s, fp32 0.223 / 0.863 s).
  - Attention at head widths 40 / 80 / 160 (`Trellis2.MmaAttentionWidths`, generated by `gen_mma_attention_widths.py`): MmaAttention.KernelExact's fp16
    hi / lo form, for sm_80+ (m16n8k16 with an m16n8k8 tail) AND Turing sm_75 (m16n8k8 only: RTX 20 cards had no tensor-core attention at all). 320 -> 76 ms
    a call. Max error vs float64 at or below the portable fp32 kernel's (`Attn_WidthTensorCores_MatchFloat64`). Off: `DiTKernels.WidthTensorCoreAttention`
    / env ML_MMA_WIDTHS=0.
  - fp32-weight NCHW convolutions (`Conv2DGemm.RunF32TensorCores`, `MmaGemm.KernelF16x3Gather`): activations and weights each fp16 hi + lo at
    power-of-two scales, three MMAs a step; relRMS 1.6e-7 to 2.6e-7 vs float64 (`Conv2DGemm_Fp32Weights_TensorCores_MatchesCpuReference`). sm_80+,
    inC a multiple of 32. 234 -> 152 ms a call. Off: `Conv2DGemm.F32TensorCores` / env CONV_F32_TC=0.
  - fp32-weight ONNX FusedLinear (`Conv2DGemm.LinearF32TensorCores`): the same kernel as a one-tap gather (row m reads row m), weight [K, N] split to
    [N, K] hi / lo, the activation applied after (the same erf GELU). relRMS 1.1e-7 to 2.4e-7 (`Linear_Fp32Weights_TensorCores_MatchesCpuReference`); every
    FusedLinear test passes on the route (run 24 13/0). SD UNet "Add" (FusedLinear) 84 -> 67 ms at b1, 322 -> 209 ms at b4: call 0.34 s / 1.13 s.
  - Verified on a real RTX 2060 (sm_75, Lore): SD 1.5 768 b2 cfg 20 steps 174 -> 123 s, pictures clean.
  - The fp32-weight conv / linear GEMM split along K where its output tiles are fewer than two per SM (`KernelF16x3GatherSplitK`, partials added in
    split order with the bias: deterministic): the SD UNet's 24^2 / 12^2 convs 2.53 -> 1.98 / 1.37 -> 0.74 ms; Conv 151 -> 133 ms a b1 call (0.32 s).
  - Turing (sm_75) variants of that GEMM (m16n8k8, `KernelF16x3GatherSm75` / `SplitKSm75`): RTX 20 cards get the conv / linear path too. Gated forced
    on an sm_89 card with an assertion that no sm_80-only kernel loads (`Conv2DGemm_Fp32Weights_TensorCores_Sm75_MatchesCpuReference`, run 26 7/0).
    Verified on a real RTX 2060 (Lore, local.15): SD 1.5 768 b2 cfg 20 steps 79 s whole run (local.14 123 s, local.11 177 s), pictures clean.
  - Width TC attention: all heads in ONE dispatch (token-major layout) with PER-HEAD power-of-two scales (`SplitPairsHeads`, Scl[3h..]): a quiet head keeps
    its bits. SD attentions 8 x 2304 D80 2.72 -> 1.59 ms, 8 x 576 D160 1.82 -> 0.49 ms; UNet attention 75 -> 53 ms (b1), 307 -> 208 ms (b4); call 0.30 s /
    1.02 s. Oracle adds a 256x-quieter head, per-head relative error (run 28 5/0).

- **ShaderCacheStore: `MaxBytes` 8 -> 32 MB, and every import logs its size and time** (`LastImportBytes`, `LastImportMs`). Lore 12-07: a SpawnGen
  page that used several models had ~14 MB of shaders (393 kernels), so it stored nothing and every visit regenerated all of them. The 8 MB cap guarded
  the heap when the export was a string; ILGPU 5.4.54 writes it straight into one buffer. At the measured rates 14 MB imports in ~1-2 s against
  ~14 s to regenerate; the import log is the measurement this bound answers to.

- **ONNX FusedAttention on the portable flash kernels** (Lore 12-07: SD 1.5 768 x 768 batch 2, 20 steps took ~22 min on CUDA and 1193 s in Chrome
  on an RTX 2060): plain attention (no mask / window / offset / sinks / grouped heads) at head widths 128 / 64 / 160 / 80 / 40 runs on DiTKernels'
  tiled flash kernels (`DiTKernels.TryAttentionHeadMajor`: k | v packed per head, a scale other than 1/sqrt(D) on a copy of q, 256-byte-aligned
  per-head pitches). SD 1.5's 40 / 80-wide heads fell to FusedAttentionKernel's per-query kernel: 92.5% of a UNet call. RTX 4070, one call at
  96 x 96 latent: batch 4 50.2 -> 7.4 s; batch 1 0.83 s against onnxruntime-gpu's 11.8 s on the same file (which cannot run batch 4: its unfused
  scores are 2.7e9 floats). `FusedAttentionOperator.UseTiledFlash` / ML_FA_TILED=0 switch it off.

- **`ChunkedAttention`: attention the flash fusion cannot take, chunked past the limits** (Lore 12-07: an unfused attention is the general form
  of SD 1.5's 4 GB scores). A new optimizer pass folds scores = A·B → elementwise steps (Mul / Div / Add / Sub / Cast / Where, any other inputs:
  real masks, biases) → Softmax(−1) → [Cast] → probs·V into one node carrying the original nodes. While the scores fit (the buffer limit; on
  WebGPU / WebGL the per-dispatch pair cap) it runs those operators on the whole tensors: the same result. Past that, per leading index and
  query-row chunk with each mask / bias sliced by its broadcast shape, a submission each in the browser. Takes DistilBERT, GPT-2 / DistilGPT2 and
  the DDPM UNet's attention among the demo models (their ONNX Runtime gates pass); the SD 1.5 UNet stays on flash attention (32/32).

- **Browser GPU watchdog in the ONNX executor** (Lore 12-07, RTX 2060 in Chrome: SD 1.5 at 768 x 768 batch 2, once its attentions fused,
  hung the device on the first step, DXGI_ERROR_DEVICE_HUNG): `GraphExecutor` ends the command buffer after every heavy node (MatMul, Gemm, Conv,
  FusedAttention, ...; a submit, no wait), and the FusedAttention operator splits a dispatch above `DiTKernels.MaxAttentionPairsPerDispatch` into
  chunks of whole heads (whole grouped-query groups), or a too-large head into query-row chunks (kv_offset moved with them), each submitted on
  its own; a slice off WebGPU's 256-byte binding alignment goes through a pooled copy. WebGPU and WebGL only (the Wasm backend has no GPU
  watchdog); `AttnOp_FusedAttention_BrowserChunks_MatchCPU`.

- **ONNX attention fusion: torch's decomposed `scaled_dot_product_attention` form** (Lore 12-07: the a420/stable-diffusion-v1-5_onnx UNet at
  768 x 768 batch 2 asked WebGPU for a 4 GB scores tensor; 0 of its 32 attentions fused). K^T made in one transpose from the [B, S, H, D] reshape
  (perm [0,2,3,1]) and THEN pre-scaled by sqrt(scale) now fuses: the transpose is rewritten to give K and the scalar Mul kept. All 32 fuse
  (checked on the real graph); `AttentionFusion_TorchSdpaForm_PreScaledSeqMajorK_FusedMatchesCpu_AllBackends`.

- **TRELLIS.2 device remesh: temporaries freed at their last use** (corner hash and slots, corner points and ids, distances after the quad count;
  voxel hash, quad flags / offsets, edge directions and the band voxels after the vertex count): all of them lived until the method returned, ~11.6 GB
  at 41.2M band voxels (the 46,668-token measurement), about a third less at the peak now.

- **TRELLIS.2: the token cap on WebGPU rises from 20,971 to the reference's 49,152.** The sparse decoders hold a level's per-voxel maps as row bands
  when one buffer would pass the device's limit (the last level at 1024 was 16.1M voxels x 64 channels = 4.1 GB at 46,668 tokens): each band's 3x3x3
  conv reads exactly the rows its neighbour table names (marked, compacted, gathered from the bands, renumbered), everything else is row-local or
  parent-indexed. Bit for bit one band (`Trellis2_DecoderBands_MatchOneBand`). The device remesher no longer carries its quads through a
  [band voxels x 3, 4] buffer (1.98 GB at 41.2M band voxels): the compaction looks the neighbours up again. The cap now follows the mesh simplifier's
  quadrics (about 40,960 bytes a token: 52,428 on WebGPU). The shape decoder's features are freed once the mesh is extracted (the texture decoder needs
  only the subdivisions), and the band-voxel guard checks bytes as well as elements.

- **Wan VAE: exact spatial tiles, automatic** (`TileHalo` = 13 latent cells, `LastTileGrid`): when a frame's up path would pass the buffer limit, the
  middle block runs on the whole frame and the up stages + head per tile, each with its own causal caches; the cores are pasted back. Bit for bit
  the whole-frame decode (`Wan_VaeTiles_MatchWholeFrame`; a 4-cell halo control differs). 1920 x 1088 decodes whole at 2 GiB (8 MB under), wider
  pictures tile. The blended `DecodeTiledAsync` (1.8e-2 off) stays for callers that ask for it.

- **LTX-2: `Ltx2Transformer.CheckTokens` states the real bound before the weights load** (every batch x tokens x 4096 buffer within the device's
  limit and int counts: 65,535 video tokens a stream with guidance on WebGPU; 1920 x 1088 x 121 is 32,640).
- **LTX-2 transformer: k / v projected per batch item**: the k | v buffer was B x rows x 2 x 4096 floats (2.14 GB at 1920 x 1088 x 121 with guidance,
  past WebGPU's 2 GiB); attention already ran one item at a time, so the projections, k-norm and RoPE now do too and the buffer is one item's.

- **TRELLIS.2: `TextureSize` bounded before the generation** (`TextureBaker.MaxTextureSize` / `CheckTextureSize`): the bake holds 6 floats a texel
  twice, so a size above 9,459 failed on WebGPU (and int dispatch sizes wrapped at 18,918) after the whole sampling. `GenerateAsync`, `ToGlbAsync`,
  the bake and AssetGenerator's region edits reject it up front with the device's bound.

- **Row-chunked loops never leave a chunk under 16 rows** (`DiTKernels.NextChunk`): `Linear` takes the tensor cores from 16 rows and a GEMV under 4,
  so a short last chunk rounded differently from the same rows in one call (LTX-2's 16-row chunk check was 5.5e-7 off one chunk; FLUX 3's 7-token
  chunks differed everywhere). The remainder joins the previous chunk (buffers hold chunk + 15 rows): chunked feed-forwards are bit-identical to one
  call, except with `PreciseActivations` (LTX-2), whose fp16 split scales by max|x| of the call: a chunk's own max, 3.9e-7 relative. SdVae bands default to 512 MB (or the device limit, if smaller): a one-band decode of 2048^2 on CUDA planned 14.8 GB.

- **Wan VAE: causal convolutions in row pieces when the cached + chunk frames pass a buffer** (`ConvCausalRows`): stage 3 at 1920 x 1088
  concatenated 3 frames of 544 x 960 x 512 floats (3.2 GB) even one frame at a time. Each piece gathers its rows plus a one-row halo of every frame
  (cache frames unpacked from their halves as before); the new cache is written from the same halves after the last piece. Bit for bit
  (`Wan_VaeDeviceFrames_MatchHostPath` runs its frame-parts decode with 1-3-row pieces).

- **SdVae (SD 1.x / 2.x / XL, FLUX.1, Z-Image, FLUX.2 VAEs): the decoder's up levels and the encoder's down levels on row bands.** Two full-size work slots of H x W x 256 floats
  passed WebGPU's 2 GiB buffer limit from about 2.1 megapixels (1536^2, 2048 x 1152), and the GroupNorm dispatch size wrapped int above 8.4 MP.
  Each map is now held as bands within the device's buffer limit; a 3 x 3 conv gathers its rows plus a one-row halo from the bands, normalising
  them on the way (the normalised map is never stored), and GroupNorm sums chunks of whole rows (`SdKernels.GroupNormStatsBands`), so any banding
  is bit-identical to one band. Three full maps live at once instead of five. `DecodeBandBytes(h, w)` / `EncodeBandBytes(H, W)` give the memory those levels hold;
  `LastBandCount` what the last decode used. The one-band results move at float-order level (GroupNorm's chunks are whole rows now).

- **Z-Image, Qwen-Image and Wan 2.2 transformers: feed-forwards in token chunks** (`MlpChunkFloats`): Wan's hidden was N x 14,336 floats (past 2 GiB at
  1920 x 1088 from 73 frames; W8A8 quantises blocks within a row, so chunks stay exact); Z-Image's gate|up was N x 20,480 floats (past 2 GiB
  from 2576^2), Qwen-Image's MLP hidden max(I, T) x 12,288 (from 3360^2, earlier with references); the scaled-input buffers shrink with them. Their
  ComfyUI gates now run with 64-token chunks forced.

- **FLUX.2 / FLUX 3 transformers: the fused single-block projection split, the MLPs in token chunks** (`MlpChunkFloats`, 2^27 floats): the
  q | k | v rows of `to_qkv_mlp_proj` / `qkv_mlp` project for every token (attention needs them all), the MLP rows a token chunk at a time
  (projection, SwiGLU, `to_out` into the chunk's rows); the double blocks' feed-forwards are chunked too. FLUX.2 held N x 27,648 floats (past 2 GiB
  at 1024^2 with four one-megapixel references, within its 10-reference limit), FLUX 3 N x (3 Dim + 2 Mlp) up to its 4096 x 4096 pictures. Bit for
  bit: each output is the same sum it was in the fused product (forced-chunk checks in the transformer tests).

- **LTX-2 transformer feed-forwards in row chunks** (`Ltx2Transformer.FfnChunkFloats`, 2^27 hidden floats a chunk): the hidden activations, the
  scaled-input buffer and the LoRA product were each B x nv x 16384 floats (4.28 GB at 1920x1088 x 121 with guidance, three of them with the distilled
  LoRA on); now one chunk's. Rows are independent; the precise split-activation path's scale is per call, so chunks may round the low half
  differently (held to the ComfyUI gate and 1e-6 of the one-chunk call).

- **Fix: reference attention never ran on WebGL** (every model's attention there, since WebGL has no flash kernel): its row softmax rewrote a whole row
  from one thread, and WebGL's transform feedback captures one element per store site per thread ("a store site ... wrote two different elements in
  one thread"). WebGL now runs the flat form (row max and 1 / sum from one thread a row, then each element normalised in place: the same arithmetic);
  the biased attention's reference path too. Found by the new query-chunk test, which also holds the result to attention in double on the host.
- **Wan 2.2 / 2.1 device frames in parts**: `WanVae.DecodeDeviceFramePartsAsync` (and `MaxBufferBytes`), `Wan22Pipeline` fills
  `WanVideo.DeviceFrameParts` (1920x1088 frames passed one 2 GiB WebGPU buffer from 89 frames). `TiledDecode` (diffusers' blended mode, to be
  replaced by exact tiles) still writes one buffer.

- **Reference attention (WebGL, and any backend without a flash kernel for a head width) in query chunks**: callers size their score buffer with
  `DiTKernels.ScoresElements` (H * Nq * Nk capped by the device's buffer limit and int.MaxValue, never below one query row) and
  `ReferenceAttention` runs as many query rows as it holds at a time (exact; each chunk its own command buffer in the browser). WebGL's 1 GiB
  buffers held an H x N^2 score matrix only to ~4.7k tokens. All 16 models that allocate one now use it.

- **SdVae (Z-Image / FLUX.1 / SD VAEs) in the browser**: its convolutions already ran in dispatches of `MaxFlopsPerDispatch`; each is now its own
  command buffer (the same Windows GPU watchdog as LTX's).
- **TRELLIS.2 token bound from the real buffer limit, on every backend**: the cascade's cap read `MemorySize` and only on WebGPU (OpenCL's 3.2 GB
  allocation limit and WebGL / Wasm's 1 GiB were ignored); the cascade stopped at 1024 still over a cap its decoder cannot hold, and the plain
  512 / 1024 pipelines had no check at all: past the bound the run now fails after the sparse structure (seconds) with the real bound, not at the
  decode after the flows (minutes). Exact chunking of the decoder's last level, which would lift the bound, is in the size plan.

- **Fix: LTX-Video denoise hung slower GPUs in the browser (Windows TDR, DXGI_ERROR_DEVICE_HUNG)** at the node's own default 704x480 x 121 on an
  RTX 2060 in Chrome (Lore 12-07; since at least 5.8.50): a whole DiT step went to the GPU as one command buffer, and Windows resets a GPU whose one
  submission runs past ~2 s. The DiT now submits a command buffer per block third (`DeviceSync.Submit`, as TRELLIS.2 and Wan do), the portable
  attention submits each query chunk on its own, and `DiTKernels.Linear` splits a product past `MaxLinearFlopsPerSubmit` (2^37 flops) into row chunks
  submitted separately, as does `SparseKernels.ConvTaps` (the LTX / Wan / TRELLIS VAE convolutions: one at 704x480 x 121 is ~2.3 TFLOP) (browser
  only; exact: rows are independent). Desktop backends are unchanged (each launch is its own submission there).

- **FLUX.2 / FLUX 3 pictures as ComfyUI's IMAGE on the device**: `Flux2Request.DeviceImage` / `Flux3Request.DeviceImage`,
  `Flux2Pipeline.DecodeDeviceImageAsync`, `Flux2Image.DeviceImage` / `TakeDeviceImage` (`Flux2Image` is now `IDisposable`): no RGBA through the
  .NET heap (Lore 12-07). The tiled decode divides its blend straight into the IMAGE (`TileFinalizeImage01`).
- **FLUX.2 reference pictures from the device**: `Flux2ReferenceImage.FromDevice` / `Image01`, prepared on the device exactly as the bytes are
  (`Flux2ReferencePrep.PrepareDeviceAsync`: Pillow Lanczos with 8-bit passes above 1 MP, centre crop).
- **FLUX 3: the latents go into the VAE on the device** (they were read back to the host and uploaded again).
- **FLUX 3: reference tokens stay on the device** (`Flux3Pipeline.EncodeReferencesDeviceAsync`, `Flux3Transformer.Prepare(FV ...)`; the cache of the last
  references is kept there); `Flux2ReferenceImage.Image01` works for FLUX 3 too.
- **`HubModelSource.ListCachedFilesAsync`**: every complete hub file a browser holds as (repo, file, size, content id), from the cache alone (the
  hive advertises what a peer holds; Lore 12-07). A file is listed only when the URL recorded with it gives back its own cache key.
- **LTX preview made on the device**: `LtxPipeline.PreviewRgba` (`LtxPreviewRgba`, `LatentPreview.DeviceRenderer`): only the preview's RGBA comes
  back, not the x0 latent (15.5 MB a step at 1344x960 x 185).
- **`DiTKernels.Linear` in row chunks past int.MaxValue elements**: the fallback kernel's `M * N` extent wrapped silently on CUDA / OpenCL.
- Plans/size-limits-audit-2026-12-07.md: what still breaks at sizes the APIs accept, with a design for each.

- **LTX-Video VAE decode at any size the API accepts (automatic, exact tiles).** 1024x768 x 185 frames with Upscale (second pass 1344x960) asked
  WebGPU for 7.6 GB buffers (limit 2 GiB) and failed with 55 validation errors. `LtxVae` now plans every decode from the device's real limits
  (`Accelerator.MaxBufferLengthInBytes`, SpawnDev.ILGPU 5.4.66, and the free memory): one pass when it fits (unchanged), otherwise the decoder runs
  whole up to the latest checkpoint that fits and tiles the stages after it. Every layer of this decoder is local (per-voxel pixel norm, 3x3x3
  convolutions, constant timestep embeddings), so each tile carries a halo as deep as the layers after the cut reach and its core is the one-pass
  result; nothing is blended. `LtxVae.LastPlan` says what ran; `MaxBufferBytes` / `MemoryBudgetBytes` override the limits. Every buffer also stays
  under int.MaxValue elements (the kernels index with int: one-pass decodes past 2^31 elements overflowed silently before).
- **LTX-2 video decoder: the same automatic exact tiling** (`Ltx2VideoDecoder.LastPlan`, `MaxBufferBytes`, `MemoryBudgetBytes`,
  `DecodeDeviceFramePartsAsync`; `Ltx2Pipeline` returns `DeviceFrameParts`). Its decoder failed from about 1024x544 at 121 frames on WebGPU (3.5 GB
  at 1280x704x121). Reflection padding instead of zeros changes nothing: the clip's edges are a tile's edges wherever it applies. Planner, tiled
  driver and the host / RGBA / parts front ends are shared (`Ltx/LtxDecodeTiling.cs`). Gates: `Ltx_VaeDecode_TiledMatchesOnePass`,
  `Ltx2_VideoDecode_TiledMatchesOnePass` (forced tiles from every checkpoint: 0 of up to 58.5M values differ on CUDA and WebGPU; one cell less halo
  must differ), `Ltx_VaeDecodePlan_FitsDeviceLimits`.
- **Test: `Ltx2_Pipeline_DeviceFrames_MatchHostPath` runs two steps**: eight steps twice streamed the 19B transformer from SATA past PMT's 600 s cap
  (killed 11-25 and 12-07); the device-vs-host comparison does not depend on the step count.
- **Device frames in parts.** A clip larger than one device buffer comes back as several buffers of whole frames:
  `LtxVae.DecodeDeviceFramePartsAsync`, `WanVideo.DeviceFrameParts` / `TakeDeviceFrameParts` (`DeviceFrames` is the single buffer when there is one,
  null otherwise; `TakeDeviceFrames` throws on a split clip).
- **LTX two-pass (Upscale): the latent stays on the device between the passes** (first pass, `LtxLatentUpsampler.UpsampleDeviceAsync` with its
  AdaIN in float32 on the device, second pass).
- **LTX conditioned sampler builds its token sequence on the device**: starting noise packed there, the conditions encoded with
  `LtxVaeEncoder.EncodeDeviceAsync` and blended in by kernels (it packed and blended on the host, reading every condition latent back).
- **`LtxCondition.Images01` / `LtxCondition.Device`**: a condition as ComfyUI's IMAGE on the device ([F, H, W, 3] in 0..1), resized to cover and
  centre-cropped there (`LtxKernels.ImageCover`, `PrepareImage`'s arithmetic): no picture through the .NET heap (Lore 12-07). Works with Upscale.
- **Wan VAE spatial attention in query chunks** (`WanKernels.SpatialAttention` rowsPerChunk): the N x N score buffer passed 2 GiB at Qwen-Image's
  native 1328x1328 (3.04 GB). Rows per chunk come from the buffer limit; sizes that fit run as one chunk, unchanged; a chunked run is the same math.

## 5.8.58 - 2026-12-02 - SpawnDev.ILGPU 5.4.65, SpawnDev.SpawnJS 3.0.13

- Depends on SpawnDev.ILGPU 5.4.65 (WebGL `BufferRetypeCount`) and SpawnDev.SpawnJS 3.0.13 / SpawnJS.Blazor 3.0.13 (`Array<T>` foreach and
  ranged reads in one interop call). No code change.
- Sweep on SpawnDev.ILGPU 5.4.65-local.1 (the 5.4.65 release commit's bits): 8244/0/714, the same as 5.8.57.

## 5.8.57 - 2026-12-02 - SpawnDev.ILGPU 5.4.64 (WebGL batch decoder)

- Gate: ML on SpawnDev.ILGPU 5.4.64-local.1 8244/0/714 (Data's downstream run, same ML source as 5.8.56); `GgufBatchDecoder_GreedyMatchesGenerator`
  on WebGL with the default Half KV cache = the generator (was "!!!!!!!!").

- **SpawnDev.ILGPU 5.4.64.** On WebGL a Half / BFloat16 / FP8 output written from two or more store sites stored the value's integer instead of its
  bit pattern. `GgufBatchDecoder`'s half-precision KV cache (the default) writes each K pair from two sites in `QkvPostImpl`, so every key was
  garbage on WebGL, all logits tied and greedy decode emitted token 0 ("!!!!!!!!"); V (one site) and an F32 cache were right, which is how it was
  isolated (A/B: Half cache vs F32 cache, nothing else different).

## 5.8.56 - 2026-12-01 - ZipVoice: no constant folding downstream of control flow

- Full gate 8244/0/714 at 7f1e7d92.

- **Fix: shapes downstream of an `If` / `Loop` / `Scan` are no longer folded as compile-time constants.** The compiler predicts those shapes from the
  branch it can see; that is fine for sizing (the executor re-resolves at run time) but it also skipped the runtime readback for them as if they were
  proven. ZipVoice's decoder takes its positional-table `If`'s rebuild branch on long utterances: a `Tile`'s repeats were folded as 0 and the
  relative-position bias was an EMPTY tensor. Up to 5.8.53 wrong zero handling papered over it (ZipVoice spoke, with a garbage bias); 5.8.54's correct
  zero-size handling turned it into a hard failure ("Shapes [1210,1,464640] and [1210,1,384] are not broadcastable", a scalar sized as 4 GB on WebGPU).
  A `Tile`'s repeats downstream of control flow are now read at run time, not baked into `_resolved_repeats`.
- `TensorHelpers.BroadcastShape`: only a real 0 differs from `Max`, so an unknown compile-time `-1` against `1` stays `1`.
- ZipVoice browser test: a long utterance (2534 frames) that must take the `If`'s rebuild branch; with the fix reverted it does not finish.

## 5.8.55 - 2026-12-01 - SpawnDev.ILGPU 5.4.63, WebGL group-reduction kernels

- Full gate 8244/0/714 at bdaf720e (SpawnDev.ILGPU 5.4.63).

- **SpawnDev.ILGPU 5.4.63** (WebGL refuses shared memory / barriers / broadcast at launch with more than one thread per group, instead of computing
  wrong values; 2D / 3D indices right on WebGL and CPU). `SpawnDev.ILGPU.ML.WebTorrent` builds against SpawnDev.WebTorrent 4.2.12.

- **WebGL: the group-reduction kernels get flat forms** (`Kernels.GroupReduce`). WebGL has no shared memory / barriers, so a kernel that reduces across
  a group computed WRONG values there silently (red-checked: head norm 7.27 vs 1.42, GEMV 0.40 vs -3.85, ...); from SpawnDev.ILGPU 5.4.63 it throws at
  launch. Each now has a one-thread-per-output form chosen by capability AND group size (the CPU accelerator caps a group at 64, so the 128- and
  256-thread groups never ran there either): SkinTokens `Gemv`, the per-head RMS norm (moved to `Pipelines.HeadRmsNorm`), LTX `ChannelStats`,
  Gemma 3 `NormalisedStack`, `FusedDequantMatMul.RepackQ8_0Grouped`. `Gemm_Q8_0G_MatchesOracle_AllRoutes` now also checks values on WebGL.

## 5.8.54 - 2026-12-01 - SAM 2.1, zero-size tensors

- Full gate 8236/0/715 at 697bdcd6 (SpawnDev.ILGPU 5.4.62).

- **SAM 2.1 image segmentation** (`Pipelines/Sam2Segmenter`, hiera-tiny ONNX, Apache-2.0, on models.spawndev.com): `EncodeAsync` once per image (packed RGBA on
  the device), `PredictAsync` per prompt (points with include / exclude, optional box) writes 3 sigmoid masks at the input resolution into the caller's
  buffer and returns their IoU scores + object score. Exact parity with onnxruntime (IoU, object score, logits) on Cuda / OpenCL / WebGPU; encode
  ~100 ms (Cuda / OpenCL) / 120-180 ms (WebGPU) per 1024 view, prompt 32-80 ms.
- **Zero-size tensors** (ONNX allows a 0 dim; SAM 2's decoder with no box): broadcast takes a size-1 dim to the other side's size including 0; the
  compiler treats only NEGATIVE input dims as dynamic; a compile-time zero is kept when an input really is empty; the run-time element-wise / Expand /
  Reshape / Range overrides accept a zero that comes from this run's data. Before, an empty input became one element of garbage (WebGPU) or a divide-by-zero
  (CUDA / OpenCL). `tools/onnx-node-ab`: node-by-node A/B of any ONNX graph against onnxruntime.

## 5.8.53 - 2026-12-01 - Merged decoders, weights once

- Full gate 8226/0/711 at 504593be (SpawnDev.ILGPU 5.4.62); Whisper merged-decoder tests 8/8 on Cuda / OpenCL / WebGPU.

- **Merged decoders run as plain graphs, weights once** (audit V13): an ONNX `If` whose condition is a graph input (Optimum's`n  `decoder_model_merged.onnx`, `use_cache_branch`) is spliced at load into both branches at top level; `InferenceSession.SetInputValue` /`n  `BranchInputs` pick the branch on the host and each value runs its own compiled graph over the shared weights. Whisper-tiny on CUDA: logits bitwise`n  identical to the two-file pair over a prefill + 30 steps, 29.4 vs 29.9 ms/step (through the If it was +21% and rebuilt the branch plan every`n  step). `SpeechRecognitionPipeline` takes a merged decoder (`UsesMergedDecoder`); the Whisper demo loads one decoder file instead of two`n  (~113 MB less to download and keep on the GPU). The merged file is mirrored on models.spawndev.com.

## 5.8.52 - 2026-12-01 - Constant-node tensors stream

- Full gate 8219/0/711 at 306e393c (SpawnDev.ILGPU 5.4.62).

- **Big Constant-node tensors stream** (audit V3, last piece): the stream parser field-walks nodes, so a Constant's value tensor over 64 elements gets a
  stream offset (it went into the managed heap with the node bytes) and becomes an initializer of the same name. Small Constants stay nodes.

## 5.8.51 - 2026-12-01 - INT32 / INT64 / BOOL initializers stream

- Full gate 8212/0/711 at d562380e (SpawnDev.ILGPU 5.4.62).

- **INT32 / INT64 / BOOL ONNX initializers stream** (audit V3): over 64 elements they go to the device (a typed temp + one GPU convert; BOOL non-zero -> 1)
  instead of RawData on the managed heap (a GPT-2 style 1024 x 1024 BOOL mask is 1 MB). Small ones stay host constants for shape inference. The managed
  fallback loop gains the INT8 / UINT8 / INT32 / INT64 / BOOL decodes it lacked.

## 5.8.50 - 2026-11-30 - Hugging Face content ids; UINT8 initializers stream; GpuWeights odd sizes

- Full gate 8212/0/711 at 2bdfe02b (SpawnDev.ILGPU 5.4.62).

- **UINT8 ONNX initializers stream** (audit V3; SpawnDev.ILGPU 5.4.62): quantised uint8 weights go to the device like int8, no longer through RawData on the managed heap.
  Blocked until now by two ILGPU bugs found here: `PrecisionConvert<byte>` converted signed (255 -> -1; fixed in 5.4.61) and a WebGPU byte view loaded
  sign-extended (255 -> 4294967295; fixed in 5.4.62).

- **`GpuWeights`: odd byte sizes stream** (audit V12): a tensor whose bytes are not whole words (an odd-count bf16 / f16, U8 / F8 bytes) streamed nothing; now
  the whole-word prefix streams (JS -> GPU in a browser) and only the last 1-3 bytes are a host write. `UploadAsync` copies `count` elements, not the whole buffer.

- **Content ids for unmirrored files** (Lore, SpawnGen browser offload): `GetContentIdAsync` on `HubModelSource` / `HttpClientModelSource` for a file neither
  cached nor mirrored now answers Hugging Face's own sha256 at the source's `Revision` (`ModelsHost.HuggingFaceContentIdAsync`: the tree API's `lfs.oid`, one
  listing per repo + revision), the bytes the download would fall back to. Was null, so a browser could not name the weights it wanted to offload.

## 5.8.49 - 2026-11-30 - RNN / GRU on the accelerator; TrimAsync scratch first; bf16 / fp8 initializers stream

- Full gate 8198/0/711 at b8d80445 (SpawnDev.ILGPU 5.4.61).

- **RNN and GRU run on the accelerator** (audit V9): like LSTM since 5.2.x, no readbacks. They ran the whole recurrence on the HOST (X and initial_h read back
  every call, W / R / B read back and cached, Y / Y_h uploaded again). `RecurrentKernels.RnnStep` (one dispatch a step) and `GruStep` (two: gates, then the state,
  because the reset gate scales Ht-1 element-wise). layout = 1 keeps the host path.

- **`ModelResidency.TrimAsync` gives back idle pool scratch before dropping a model** (Data, Hive SetBudget): a lowered budget that fit the models but not
  models + idle scratch dropped a model it did not need to; the load path already reclaimed scratch first.

- **bf16 / fp8 ONNX initializers stream** (audit V3): the stream parser now gives BFLOAT16 and the four FP8 formats a stream offset, so their weights go to the device
  through the streaming loader (bf16 / OCP fp8 JS -> GPU with a GPU upcast, FNUZ fp8 in bounded chunks) instead of RawData on the managed heap. UINT8 still materialises
  (its convert lowers signed). Test `OnnxStream_LowPInitializers_StreamAndLoadExactly` (a hand-written ONNX per dtype, exact values, every lane run).

## 5.8.48 - 2026-11-30 - Per-model figures for offload planning (ModelResidency.Known)

- Full gate 8184/0/711 at 419e2f76 (SpawnDev.ILGPU 5.4.60).

- **Per-model figures in `ModelResidency`** (SpawnGen / Hive offload planning): `Known` (`ModelStats`: device bytes, last / best load seconds, loads, resident,
  `FirstRunSeconds`, `PeakRunBytes`, load seconds per `loadKind`), the `Loaded` event, `Seed(key, bytes, seconds, kind, firstRun, peak)` to advertise figures from an
  earlier session, and `AcquireAsync(..., loadKind)` overloads ("cache" / "download"). The first lease after a load measures the first run (WebGPU pipeline creation lands
  there) and, when nothing else loaded or ran meanwhile, its peak working set (allocation growth); `ModelLease.ReportRun` overrides both.

## 5.8.47 - 2026-11-30 - Hive: continuation decode, planner-controlled eviction; streamed external-data loads

- Full gate 8177/0/711 at f6e48743 (SpawnDev.ILGPU 5.4.60).

- **Planner-controlled eviction (`ModelResidency`, SpawnDev.Hive)**: `AcquireAsync(key, load, expectedBytes, tag, mayDrop)` drops ONLY idle models whose key `mayDrop`
  accepts, least recently used first, no more than needed; when that cannot fit it throws `ModelRoomException` (`ShortBytes`, `Needs` = the other models that would also have to
  go) having added and dropped nothing (never loads over the budget). `CanFit(bytes, mayDrop)` returns the same plan (`ModelDropPlan`). Existing overloads unchanged.
- **`CreateFromHuggingFaceAsync` streams external-data ONNX** (audit V2): the `.onnx_data` weights file opens as a stream too, instead of the whole model and weights file as
  byte[]. MEASURED DAv3-small in the browser: 104.7 MB weights file, 18.0 MB managed allocated by the load, output identical to the in-memory load.

- **`GenerationConfig.Continuation`** (default false): the generation continues text already shown, so a SentencePiece vocab keeps the first token's
  leading space (the joint between a resumed partial reply and its continuation). Both GgufGenerator engines. For SpawnDev.AI / Hive resume.

## 5.8.46 - 2026-11-30 - fp32 GEMM at cuBLAS speed on CUDA / OpenCL; zero-copy GGUF, mmproj and mask loads

- Full gate 8170/0/711 at 4a73e82d (SpawnDev.ILGPU 5.4.60).

- **Tiled fp32 GEMM at cuBLAS speed (CUDA, OpenCL; faster on WebGPU)** (the exact / tensor-cores-off path: SD VAE and DA3 convolutions, Trellis2 sparse conv, Anima precise):
  16-byte shared-memory reads (`GemmVec` / `GemmGatherBf16Vec` / `GemmGatherF16SplitVec`, chosen by `TiledGemm.For*` on CUDA / OpenCL / WebGPU; `TILED_GEMM_VEC=0` = A/B).
  MEASURED RTX 4070: 11.0 / 10.5 / 10.0 -> 16.3 / 16.4 / 14.5 TFLOPS at the DiT shapes (cuBLAS fp32 16.9 / 17.1 / 16.1); SD VAE convolutions 1.45-1.76x;
  outputs bit-identical. Also on OpenCL and WebGPU since SpawnDev.ILGPU 5.4.59 (its vector local / workgroup loads): OpenCL 10.6-11.8 -> 15.6-16.8 TFLOPS
  (cuBLAS parity on the same card), WebGPU 7.7-9.9 -> 9.5-10.7; SD VAE conv output hashes identical to CUDA's on both. Wasm / WebGL / CPU keep the
  scalar reads.
- **SentencePiece decode `continuation`**: `CreateStreamingDecoder(continuation: true)` / `Decode(ids, continuation: true)` keep the first word-start
  marker's space, for a stream that continues text already shown (SpawnDev.Hive resuming a partial reply on another peer). Byte-level BPE unchanged.
- **`ForegroundMask.LoadAsync`** (path or stream): the model streams to the device. The path constructor is obsolete; it read the whole file into a
  byte[] (isnet-general-use: 410.6 MB managed allocated a load, now 41.6 MB transient), and now streams too. Output bit-identical.
- **Gemma 4 multimodal projector streamed (zero-copy)**: `Gemma4MultimodalProjectorGpu.LoadAsync(accelerator, seekableStream)` parses the mmproj header and
  streams each tensor to the device, widening f16 / bf16 there; `Gemma4MultimodalPipeline.CreateAsync` / `CreateFromStreamsAsync` use it (the stream overload
  now needs a SEEKABLE mmproj stream). It read the whole mmproj into a byte[] and widened every tensor on the host: mmproj-gemma-4-12B-it-bf16 (175 MB)
  allocated 384.7 MB managed a load, now 32.2 MB; projections bit-identical.
- **GGUF streaming load reads only what the host needs (zero-copy, audit V1)**: `CreateFromGGUFStreamAsync` (the browser / `GgufGenerator` path) read EVERY
  non-quantized tensor into a byte[] before building the graph and kept them for the session, including the F16 / BF16 linear weights it then streamed to
  the device a second time. The graph build now records the tensors it consumes on the host (norms, biases) and only those are read, after the build.
  And an F16 / BF16 token-embedding table now stays two bytes a value on the device (`FusedDequantGather` F16 / BF16 rows; the tied LM head reads the
  same buffer through `FusedDequantMatMul`), instead of a host-widened float[] uploaded as f32. MEASURED host reads of a load: smollm2-360m (F16)
  723.8 -> 0.25 MB, qwen3:1.7b Q8_0 117.9 -> 0.50 MB (qwen3:8b Q4_K_M read 303.2 MB before, the same F16 attn_v pattern); greedy text unchanged
  (smollm2 / qwen2.5-0.5b / gemma3-270m identical to the in-memory load and to the pre-change output).

## 5.8.45 - 2026-11-29 - Few-row tensor-core GEMVs; speculative decoding; native Depth Anything 3 mono

- **Native Depth Anything 3 mono: `Da3Mono` + `Da3Renderer`** (for SpawnGen's depth-control Anima template, ComfyUI's LoadDA3Model / DA3Inference /
  DA3Render): ComfyUI's single-file `depth_anything_3_mono_large.safetensors` streamed to the device (DINOv2 ViT-L/14 + DPT head, fp32 activations, weights
  as fp16 high + low halves on the exact GEMMs). `EstimateAsync(IMAGE)` pre-processes as ComfyUI does (8 bits by truncation, ONE Pillow LANCZOS step to the
  size rule, reproduced in integer arithmetic; ImageNet normalisation), runs the model and resizes back (bilinear); no mono sky overwrite, as ComfyUI's
  DA3Inference. `Da3Renderer(accelerator)` renders without the model: min_max, v2_style (grey / Turbo; the sky always excluded), the sky clip, sky_mask.
  MEASURED against three ComfyUI runs (CUDA / OpenCL): the model input bit-identical (0 of 762,048 / 762,048 / 508,032 values, one of them a non-8-bit
  600 x 392 picture), depth rel-rms 7.8e-7 .. 1.8e-6, sky 1.6e-6 .. 5.6e-6; the exact renders 3e-6 or better, v2 within ComfyUI's own sampling noise
  (it takes its quantiles from a random sample). Gates: `Da3Mono_MatchesComfyUi_Run17`, `Da3Mono_FromPicture_MatchesComfyUi_Run17`,
  `Da3Mono_SkyAndSizes_MatchComfyUi_Run18`, `Da3Renderer_TurboMinMax_MatchesComfyUi_Run19`.

- **Few-row GEMVs on the tensor cores (CUDA sm_80+): 2..8 rows for about the cost of one.** Batched decode steps and speculative checks multiply a few rows
  by each weight; the float multi-row kernels redid the decode and the input loads per row (issue-bound: 4 rows cost 3-4x one). `MmvKQuant` (Q4_K and
  Q6_K) puts 16 output columns against all 8 rows in one m16n8k16 MMA, so a weight is decoded once for every row. Accuracy stays at the float path's
  level, not the f16 prefill GEMM's: Q4_K nibbles and Q6_K values are exact in f16, the activations are divided by a power of two per 32-value block
  (exact; real activations pass f16's range) and split into hi + lo f16, and the block scales are applied in fp32 after the MMA (worst 2.4e-7 of
  sum |x w| on real activation ranges, `Gemv_Q4KMmvTensorCores_MatchesOracle`). MEASURED RTX 4070, qwen3:8b shapes, 4 rows vs 1: gate|up 146 vs 143 us
  (the float rows kernel 426), q 27 vs 23, down 71 vs 61. Env `GGUF_MMV_TC=0` is the A/B.

- **Same-device speculative decoding, greedy: `SpeculativeGenerator(target, draft, k)`** (for SpawnDev.Hive). A small draft model proposes up to k tokens;
  the target checks them all in one forward and keeps the longest prefix matching its own choices plus its own next token, so the output IS the target's
  greedy output (a rejected proposal costs speed, never a different token). `LastStats` / `AcceptanceRate` report rounds, proposed and accepted tokens.
  Engine pieces on `GgufBatchDecoder`: `VerifyAsync(ids)` (a prefill-style forward with every row's greedy token; only the candidates are read back) and
  `Rewind(position)` (the cache is position-addressed: nothing is copied; captured decode steps follow, as they read the position from a device buffer).
  Gated on CUDA, OpenCL and WebGPU: `SpeculativeGenerator_Greedy_EqualsTheTargetsGreedy` (40 tokens identical to plain greedy at k = 1, 4, 7, with the same
  model as draft, every proposal accepted, and with a disagreeing LoRA draft, 18 of 128 accepted at k = 7) and `GgufBatchDecoder_RewindAndVerify_MatchStepByStep`
  (a rewound run's logits equal a fresh run's bit for bit).

## 5.8.44 - 2026-11-29 - Content ids for model files; GenerationResult.Stats; ModelResidency.CanFit; AnimaKernels.ControlPicture

- **`AnimaKernels.ControlPicture`** (Lore): the 3-channel picture of a control LLLite (ComfyUI's "any control" template, anima-lllite-any-test-like-v2) straight
  from ComfyUI's IMAGE as it is on the device, [H, W, 3] in [0, 1], to the trunk's [3, H, W] in [-1, 1] in one pass (no separate transpose; the 4-channel
  inpainting sibling is `InpaintPicture`). `AnimaLLLite` takes that file as it is (3 channels, 6 res blocks, a 64 / 32 trunk, q-only modules, all read from
  the weights). Gated against ComfyUI on Lore's run 16: `Anima_LLLiteAnyControl_MatchesComfyUi`.

- **`ModelResidency.CanFit(bytes)`** (`ModelFit`, for SpawnDev.Hive's planner): would a model of this size fit, before anything loads: free memory as the
  device answers within the budget, plus idle pool scratch, then the idle kept models that would be dropped for it (a leased one never is), with
  `ReserveBytes` kept on top. `FitsWithoutDropping` says whether it fits without dropping a model. `OpfsModelCache.ListAsync` is now public (it was only
  reachable through `IModelStore`), the same call as `FileModelStore.ListAsync`. Test `ModelResidency_CanFit_CountsFreeScratchAndIdleModels`.

- **`GenerationResult.Stats`** (`GenerationStats`, for SpawnDev.Hive's per-model telemetry): prompt tokens prefilled and reused from the prefix cache, time
  to first token, total time and tokens generated, measured inside both GGUF engines (so no caller time is in them), with prefill and decode tokens per
  second. A model's first call compiles its kernels inside the prefill (an average should skip it). Test `GgufGenerator_Stats_SplitPrefillAndDecode`.

- **Content ids for model files** (`IModelSource.GetContentIdAsync`, for SpawnDev.Hive's cross-peer cache, Lore): `sha256:<hex>` of the exact bytes
  `OpenAsync` returns, or null when a source cannot say (Hive then shares nothing). Stores record it per entry (`IContentIdStore` on `OpfsModelCache` and
  `FileModelStore`), and any new download record drops it, so a resumed or restarted download never carries an id for other bytes. Desktop
  (`HttpClientModelSource`) hashes the completed file; the browser takes the models host's published sha256 (`ModelsHost.MirrorContentIdAsync`, from the
  repo's `mirror-manifest.json`, with its commit) when the bytes came from it, and hashes files up to `HttpModelDownloader.HashLocallyMaxBytes` (16 MiB)
  itself. A file not yet held answers the id its next download will have; a copy cached before this change answers null. `LocalFolderModelSource`
  hashes the file once per path, length and write time. Plan: `Plans/content-id-2026-11-29.md`.

## 5.8.43 - 2026-11-29 - Downloads retry a dropped connection in place; Hive managed-residency API (TryAcquireResident, GGUF sizes, LoRA strength)

- **`ModelResidency.TrimAsync` over a clamped-zero budget:** zero free now counts as at or over the budget, so lowering `BudgetBytes` below what is allocated and
  calling `TrimAsync` drops the idle models even with the default `ReserveBytes` of 0. The accelerator clamps its free answer at 0, so a "free below 0" test never
  fired (Data, Hive M1: budget 343 MB, 2,874 MB allocated, an idle 2,187 MB model kept). Test `ModelResidency_TrimOverBudget_ClampedZeroFree_DropsIdle`.

- **A dropped connection no longer fails a model download** (`ModelDownloadRetry`, used by `HttpModelDownloader` in the browser and `HttpClientModelSource` on the
  desktop): a transient failure (the network: fetch's "Failed to fetch" / "NetworkError" / "Load failed", HttpClient's transport errors and timeouts; HTTP 5xx, 429,
  408; a truncated body) is retried in place from the last durable byte, with 1-16 s backoff; an attempt that got further resets the count, and
  `ModelDownloadRetry.MaxAttemptsWithoutProgress` (5) attempts in a row that add nothing give up with the last error. A 4xx is still final. Found on the live
  5.8.42 /video page: "Failed to fetch" 0.92 GB into the 6.39 GB text encoder failed the page; only a reload resumed it. The HTTP errors now carry their
  status code. Test `HttpModelDownloader_ADroppedConnectionResumesInPlace`: one drop resumes (1 retry, the rest fetched, identical bytes); a source that never
  gets further gives up after the limit; a 404 is not retried.

- **For SpawnDev.Hive's managed residency (Data, Hive M1):** `ModelResidency.TryAcquireResident<T>(key, tag)`: a lease only if the model is on the device now; it never
  loads, makes room or evicts, and hands out nothing for a model still loading or draining (released while leased). A host that serves only its assigned models refuses the
  rest instead of swapping. `GgufGenerator`, `GgufTextGenerationPipeline`, `GgufBatchDecoder` and `LoraRuntime` implement `IDeviceSized`, so `ModelResidency` stops measuring
  chat models by the device's growth during their load: 100.0 % of what the load allocated on both engines, with and without LoRA (CUDA, OpenCL, WebGPU;
  `GgufGenerator_DeviceBytes_MatchTheAcceleratorsCount`).
- **LoRA strength:** `LoraAdapterSet.Strength` (init, default 1; `set with { Strength = 0.5f }`), applied on both GGUF engines by `GgufGenerator.CreateAsync(lora:)`; also
  `new LoraRuntime(..., strength)` and `LoraRuntime.Load(..., strength)`. Fixed at load: the scale is a kernel scalar a captured decode graph replays. Strength 0 gives the
  base model and 1 the default adapter bit for bit; at 0.5 both engines generate the same tokens (`Lora_Strength_ScalesTheDeltaOnBothEngines`).

## 5.8.42 - 2026-11-29 - Lane-split attention (no warp shuffles, OpenCL wide heads 28x faster); SpawnDev.ILGPU 5.4.58

- **SpawnDev.ILGPU 5.4.58**: WebGPU native f16 is checked at device creation; a device whose f16 results do not round (Mesa on Linux, Intel's Windows
  driver) runs the emulated Half path instead (Data; Chromium 591244206, gfx-rs/wgpu#11161). Native f16 on the RTX 4070 is unchanged.
- **Lane-split attention** (`FusedAttentionKernel`, no warp shuffles): heads of 128..2048 on devices the register kernel does not run on (OpenCL; WebGPU
  without 32-lane subgroups; CPU, Wasm) now take the register kernel's layout (D / 16 lanes a query, 16 dims each in registers, every lane busy) with
  the cross-lane dot summed through shared memory 16 keys at a time, instead of the per-query kernel (a thread a query, at most 8 a group). Float32 with
  16-byte-aligned views loads Q / K / V 128 bits at a time (bit-identical to the scalar loads). RTX 4070, 4096 x 4096 tokens, one head of 512 (FLUX's VAE
  tile): OpenCL 19.2 ms (per-query 543), CUDA 20.6 (its register kernel 21.2, which stays first), WebGPU 77.5 (per-query 397; its register kernel 77.6).
  Within 2.5e-7 of float64 on every backend (`FusedAttention_WideHeads_PerQueryMatchesFloat64`); env GGUF_ATTN_LANESPLIT=0 / GGUF_ATTN_LANESPLIT_VEC4=0
  turn it / its 128-bit loads off.

## 5.8.41 - 2026-11-28 - FLUX 3 Klein VAE hang on AMD GCN (WebGPU) fixed; SpawnDev.ILGPU 5.4.57

- **Warp-shuffle kernels run on 64-wide subgroups again** (SpawnDev.ILGPU 5.4.57): 5.4.56 reports the adapter's true subgroup width, so AMD GCN on
  WebGPU (an RX 590 reports 64/64) has WarpSize 64, and the exact-width `SupportsWarpShuffle(acc, 32)` turned off the register attention, the GGUF
  vector / shuffle decode attention and the shuffle GEMVs there. None of those kernels uses Warp.WarpSize or Warp.LaneIdx (lane = tid & 31, xor offsets
  under 32), so they now gate on `SupportsWarpShuffleLanes(acc, 32)`: any subgroup that is a multiple of 32 lanes. FLUX 3 Klein's VAE decode had hung that
  card's D3D12 device (DXGI_ERROR_DEVICE_HUNG) on 5.8.40 / 5.4.56; on 5.8.41 it runs text-to-image in 123-137 s (151 s on 5.4.55), and all 17 browser
  examples pass there (Lore).
- **Attention heads wider than 256 no longer fall to the per-element kernel** (`FusedAttentionKernel`): the per-query kernel (a thread per query, its
  accumulator in shared memory) now takes heads up to 2048 with fewer threads a group (4 at 512). The per-element fallback recomputes the whole q.k dot for
  every output element (O(SQ * SKV * D^2)); FLUX's VAE mid-block attention (one head of 512) became a multi-second dispatch there and hung an RX 590 on
  WebGPU (D3D12 DEVICE_HUNG) once SpawnDev.ILGPU 5.4.56 reported its 64-wide subgroups and the 32-lane register kernel stopped qualifying (Lore, FLUX 3 Klein).
  Heads 512 and 384 within 2.5e-7 of float64 on CPU / CUDA / OpenCL / WebGPU / Wasm; at 1024 x 1024, D 512 the per-query path is 10-12x faster than the old
  fallback (CUDA 44.7 vs 515 ms, OpenCL 28.5 vs 296, WebGPU 36.9 vs 395; `FusedAttention_WideHeads_PerQueryMatchesFloat64`).

## 5.8.40 - 2026-11-28 - Anima LoRA; GEMMs beat cuBLAS fp32 on the precise path, small-M GEMV, V6 fast path; SpawnDev.ILGPU 5.4.56

- **Anima LoRA** (`Anima.AnimaLora`, `AnimaDiT.AddLora`; PEFT lora_A / lora_B, e.g. circlestone-labs anima-turbo-lora-v0.2): `strength (x A^T) B^T` added to
  each patched DiT Linear (before its activation), the bf16 base untouched. ComfyUI keeps the patched weight exact: the same merge re-rounded to bf16 misses its
  output by 0.21 (float64 reference `tools/anima-ref/anima_lora_ref.py`, `check_lora.py`). Only the DiT blocks are patched (ComfyUI's adapter output is
  unchanged; this file's adapter lora_B are all zero). Against ComfyUI (SpawnGen's run 10, with the GEMM work below): strength 1.0 7.6e-6 / 7.8e-6,
  0.5 2.5e-6 (CUDA); red checks 0.60 (wrong strength) and 0.73 (no LoRA); 8 turbo steps 5.8e-4 from ComfyUI's final latent where float64 itself is 3.8e-4
  (the LoRA's trajectory amplifies rounding ~50x for any implementation: `tools/anima-ref/replay_lora_steps.py`). The rank-r down projection runs
  `AnimaKernels.LoraDown` (the general GEMM tiles a 32-wide output badly): 0.33 against 0.26 s a call at 512 x 512 (CUDA). Tests `Anima_Lora_MatchesComfyUi`,
  `Anima_Lora_EightStepsMatchComfyUi`, `AnimaKernels_LoraPieces_MatchHost`.
- **GEMMs measured against cuBLAS on the same card** (PyTorch 2.14.1+cu126, RTX 4070; `Benchmark_Gemm_VsCublas`, `tools/anima-ref/torch_gemm_compare.py`,
  Plans/gemm-accumulation-precision-2026-11-28.md):
  - Precise tensor-core path (`DiTKernels.PreciseActivations`, the ComfyUI-parity models): activations as fp16 hi + lo at power-of-two scales
    (`MmaGemm.KernelF16x2Dense`, 22 bits) instead of bf16 hi + lo (16 bits): 2.48e-7 from float64 at 18.4-18.8 TFLOPS, where cuBLAS fp32 is 3.1e-7 at
    16.1-17.1 (the bf16 split was 2.46e-6 at 20.8-21.0). FLUX.1 against ComfyUI 3.3e-5 / 5.5e-5 -> 4.8e-6 / 6.5e-6; the Anima adapter 9.2e-6 -> 1.6e-6.
    `ML_PRECISE_SPLIT=bf16` = the old kernel.
  - Small-M Linears (M < 4, every backend but WebGL): a GEMV (a group per row and 8 outputs, a shared-memory tree over K): ~9e-8 from float64 where the
    tiled GEMM was 3e-7 .. 9e-7, and 4-14x faster at M = 1. The adaLN modulations are M = 1: the Anima DiT against ComfyUI 1.78e-5 -> 2.74e-6 (the
    float64 reference is 2.4e-6 from the same dump), LTX-2's adaLN 7.9e-7 -> 1.5e-7. `ML_GEMV=0` = off. Test `DiTKernels_SmallMLinear_MatchesFloat64`.
  - Fast tensor-core path (bf16 activations): packs the activations once and runs the cp.async / ldmatrix V6 pipeline with nn.Linear's epilogue
    (`MmaGemm.KernelBf16PackedV6Epi`): bit-identical, 37.7-38.8 TFLOPS (the dense kernel 35.3-36.8). cuBLAS bf16 is 50-54 (56-58 with fp32 output);
    the rest is open (the plan). `ML_MMA_V6=0` = the dense kernel.
- **SpawnDev.ILGPU 5.4.56** (Data): among others the WebGL fix for device helpers with a division (`KernelMath.Activate` did not compile on WebGL, so
  every activated `DiTKernels.Linear` there failed: found by `AnimaKernels_LoraPieces_MatchHost`).

## 5.8.39 - 2026-11-28 - Anima (DiT, LLM adapter, ControlNet-LLLite); exact-attention NaN fix; mirror-index retry

- **Anima** (circlestone-labs; Cosmos-Predict2-2B MiniTrainDIT + its LLM adapter, one file): `Anima.AnimaDiT` (28 blocks, 2048 wide, returns the flow
  velocity) and `Anima.AnimaLlmAdapter` (Qwen3-0.6B final states + T5 ids -> the 1024-wide context rows), on the shared DiT kernels plus `AnimaKernels`
  (the Cosmos patch layout, rotate-half RoPE, the cos-first timestep sinusoid). Conventions from the spec in `tools/anima-ref` (a float64 reference checked
  against SpawnGen's ComfyUI taps). Against ComfyUI's dumps: the adapter 2.8e-6 .. 1.0e-5 relative RMS, the DiT's denoised output 7.5e-6 .. 1.8e-5 on the
  first two sampler calls (both CFG rows), CUDA and OpenCL; 0.26 s a call at 512 x 512 on an RTX 4070 (CUDA). Tests `Anima_LlmAdapter_MatchesComfyUi`,
  `Anima_DiT_MatchesComfyUi`, `Anima_DiT_StagesMatchComfyUiTaps` (HeavyModel; need the weights and the dumps on disk).
- **Anima ControlNet-LLLite** (`Anima.AnimaLLLite`, v2: kohya-ss sd-scripts, e.g. anima-lllite-inpainting-v2): the conditioning trunk turns a picture into
  one row per DiT token, and each module perturbs the input of a self-attention q / k / v or the MLP's first Linear; set `AnimaDiT.LLLite`.
  `AnimaKernels.InpaintPicture` builds the 4-channel inpainting picture (masked RGB + mask). Against ComfyUI's AnimaLLLiteApply (black box; float64
  reference `tools/anima-ref/anima_lllite_ref.py`, checked by `check_lllite.py`): the denoised output of both sampler calls 4.9e-6 .. 7.0e-6 (CUDA,
  OpenCL), the LLLite's own effect 0.90; about 10% on a call (0.32 against 0.29 s at 512 x 512, CUDA). Test `Anima_LLLite_MatchesComfyUi`.
- **Fixed: NaN from the precise (exact tensor-core) attention when k and v are separate blocks** (`MmaAttention.SplitPairs`, CUDA with
  `PreciseActivations`, the default for the ComfyUI-parity models): the split pass took an element's column from `e % kvStride`, which is only right when k
  and v share each row (vOff < kvStride, as every model so far laid them out). With all keys first and then all values (vOff = Nk * kvStride, Anima's DiT),
  every value was centred and scaled as a key and left fp16's range. It now places each element by its row and column in each region. No model shipped
  before used that layout; Anima found it (760 of 16384 head vectors NaN in block 0). `Ltx2_ExactAttentionKernels_MatchFloat64` now runs every pass in
  both layouts (all lanes; red-checked: the old split gives a non-finite output).
- **`UnigramTokenizer.FromTokenizerJson` reads the older tokenizer.json format without `model.type`** (google-t5/t5-base's: only `unk_id` and the
  vocab; found by Lore: it threw KeyNotFoundException). An untyped model is read as Unigram when its vocab is [piece, score] pairs and refused otherwise; a
  typed non-Unigram model is still refused. `UnigramTokenizer_ReadsTokenizerJsonWithoutModelType` (host only; red-checked with the old read).
- **The models-host mirror index is read again after a failed read** (`ModelsHost`): a read that failed (the 20 s timeout, no network) was kept for the
  life of the process, so every file was then tried on the models host first: in a browser tab a 404 and a wasted round trip per unmirrored file until the
  page reloaded. Found in the 5.8.38 sweep (one process hit the timeout; `ModelsHost_TheHuggingFaceTokenNeverReachesTheModelsHost` failed on it, 4/4 alone).
  A failed read now stands for `MirrorIndexRetryAfter` (30 s), then the next request reads the index again; a good read is kept as before.
  `ModelsHost_AFailedMirrorIndexReadIsRetried` (offline, the discard port), all 7 lanes; red-checked with the retry disabled (1 read instead of 3).

## 5.8.38 - 2026-11-27 - GridSample border/reflection padding; SpawnJS 3.0.12, ILGPU 5.4.55

- **GridSample: border and reflection padding** (`GridSampleOperator`, `ElementWiseKernels.GridSample`). 5.3.x ran them as zeros in silence, then they
  threw; SpawnScene's RaCo-ALIKED keypoint sampling uses border (Bones: 9 of 59 photos placed instead of 57). PyTorch / ONNX / onnxruntime semantics:
  border clamps the source coordinate, reflection mirrors it (about pixel centres with align_corners, about the outer edges without). Nearest and
  cubic still throw. `Op_GridSample_PaddingModes_MatchOnnxRuntime`: 6 cases vs onnxruntime 1.24.3, max |diff| <= 4.8e-7 on all 7 lanes.
- **Dependencies: SpawnJS 3.0.12 and SpawnJS.Blazor 3.0.12** (were pinned at 3.0.8 / 3.0.7, so every ML consumer resolved SpawnJS 3.0.8), **ILGPU
  5.4.55** (its SpawnJS floor is 3.0.12). No new build warnings in ML.
- **Built with SDK 10** (`global.json`, 10.0.100 latestFeature): the machine got SDK 11 on 2026-11-27 and the repo had no global.json, so 5.8.36 and
  5.8.37 were built with SDK 11 (checked: 5.8.37 restores and runs in a net10 app on SDK 10.0.403).

## 5.8.37 - 2026-11-27 - video pipelines say what they load; cached browser models reopen at half the cost

- **Video pipelines say "loading ..." while a model file downloads** (`Wan22Pipeline`, `LtxPipeline`, `Ltx2Pipeline`). Opening a hub file waits for its whole
  download, and each stage reported its work before opening its file: the live /video page (5.8.36, driven 2026-11-27) said "encoding the prompt" through the
  6.4 GB umT5 download and "decoding the video" through the 1.4 GB VAE download. Now every stage reports "loading the text encoder / transformer / VAE" before
  its first open and names its work after it; a "running step 1 of N" message follows the transformer's load (the step messages still start with "step "
  only for finished steps, which the timing tests key on). Tests: `VideoPipelines_SayLoadingBeforeTheFirstFileOpens` (all three pipelines, no model read,
  every backend: 7/7) and `Wan_Pipeline_EveryFileOpensUnderALoadingMessage` (HeavyModel, the real files: tokenizer, umT5, DiT, VAE); both red-checked by
  removing the fix (they reproduce the live page's messages).
- **Reopening a cached browser model file costs about half** (`OpfsModelCache`): an open listed the parts with two awaited calls per part in sequence
  and rewrote the sidecar ("last used") every time. Now one directory listing and every part's File at once, and no rewrite when this cache's last
  recorded use was the same entry (any other entry used in between still makes the next use count). A complete 48-part entry: 55 to 29 ms per reopen
  (`Benchmark_OpfsModelCache_ReopenAPartedEntry`, all browser lanes). OPFS and range-source tests 54/54.
- **The umT5 encoder opens its file twice per prompt, not 26 times** (`UmT5Encoder`): the layer reads share one stream, rewound per layer. Wan/LTX
  prompt encodes in the browser skip 24 reopens of the 6.4 GB file (0.7-1.4 s). Reference parity unchanged (`Wan_UmT5_MatchesReference`,
  `Wan_UmT5_Quantized_MatchesReference`); `Wan_Pipeline_EveryFileOpensUnderALoadingMessage` fails above 2 opens (red-checked: 26).
- **Demo: what a page says while a model downloads is measured, not guessed.** The model card (`ModelLoadProgress`, 18 pages) showed the page's own
  coarse percent and an "x / y MB" computed from it (/text-gen: "15 %, 49.5 / 330.0 MB" through its whole 330 MB download), and /generate said
  "READY" through its 4.4 GB of FLUX.2 downloads (the page marks the model loaded before the weights come). The card now shows the shared source's
  real bytes whenever a download runs. The download bar moved from `DemoLayout` to `MainLayout`: /ai-chat, /self-consistency, /inspector, /models,
  /getting-started and /cache download without `DemoLayout` and showed none.
- **`tools/demo-smoke/demo_page_run.py`**: one driver for every heavy demo page (video, generate, image-to-3d, text-to-3d, text-gen, ai-chat): the
  page's own steps in a separate Chrome profile, a hard kill mid-download and a second session, then checks that the result shows, the interrupted
  download continued, the profile grew by the models' size only, and progress (bar or the page's measured line) plus "loading" showed while bytes
  arrived. All six pass on a local publish (2026-11-27).

## 5.8.36 - 2026-11-27 - browser model cache: interrupted downloads continue, nothing left on disk; download progress on every demo page

- **Browser model cache: an interrupted download keeps its bytes, and nothing is left on disk** (`OpfsModelCache`). TJ ran the live /video demo
  (2026-11-27): no progress on the page, and his OS drive nearly filled. Cause: an entry was ONE file written through `createWritable()`, and Chrome keeps
  everything written there in a swap file until `close()`. MEASURED on the live 5.8.35 site: a browser that ended mid-download left the real file at
  0 bytes, the sidecar saying 1.02 GB were received, and the 1.02 GB swap file on disk for good; the retry downloaded the file again from byte 0
  (6.4 GB for the Wan text encoder). The resume test had "interrupted" a download with a clean close, which is not how a download dies.
  Now an entry is a directory of part files (`PartBytes`, 128 MiB), each committed when full: an interruption loses at most the part being written, the
  next attempt continues after the last committed part (the store reports committed parts, never the sidecar's count), the only swap file is one part
  long, and a complete entry is read as one Blob over its parts (no copy; still a JS-side `IJSReadStream`). `PutAsync` writes the same way. Entries of
  earlier versions (one file) stay readable; an incomplete one is replaced. Swap files left by earlier versions are removed when the cache opens
  (`SweepOrphansAsync`, files older than `OrphanSwapMinAge`; Chrome itself refuses to remove the swap file of a live writer).
  `OpenOrDownloadAsync` / `OpenCachedAsync` now return `Stream` (they returned `OPFSStream`).
  Tests: `OpfsModelCache_ADownloadWhoseWriterDiesKeepsItsPartsAndContinues` (the writer is abandoned, never closed: the store offers the committed
  parts, the retry transfers only the rest, the directory holds the model plus at most one part; red-checked by not committing full parts) and
  `OpfsModelCache_SweepNeverCostsAWriteInProgress`.
- **Demo: every page shows the downloads that are running** (`ActiveDownloadsBar` in `DemoLayout`, from the shared `HubModelSource.ActiveDownloads`:
  file, bytes of total, MB/s). /video downloaded 13.4 GB behind a bar at 0 % that said "encoding the prompt". /video also says before the click how many
  GB Generate will download and where they go, and leaving the page cancels its run (the download continues from its parts next time).
- `tools/demo-smoke/video_demo_run.py`: drives a deployed (or locally served) /video with the defaults in a Chrome profile on a chosen drive, can end
  Chrome mid-download and run again, and fails when a file is fetched twice, the profile outgrows the models, no progress is shown, or no video
  appears. Run after every Pages deploy.

## 5.8.35 - 2026-11-26 (nuget.org) - faster browser session creation (OPFS read-ahead), the shader cache off the create path

- Docs: the Chrome cost behind `SkipCompletionWait` (session and captured replay) is cited upstream: ~2.9 ms per waited submit (Chrome 159 / Edge 148;
  Node + Dawn 0.09-0.16 ms), tracked at https://issues.chromium.org/issues/40286576 (Data's numbers: comment 6), cause traced in
  https://issues.chromium.org/issues/42240322, repro page https://lostbeard.github.io/webgpu-wait-latency-test/.
- `ShaderCacheStore`: the import no longer delays session creation. The async factories START it (it overlaps the model's parse) and await it just before
  compiling, where the first kernels load; and the file is read out of OPFS in one 1 MB read, then imported from memory (the parser's own small reads
  each crossed into JS). Bones (2026-11-26): ~72 ms at the start of every return visit's create.
- **Browser: session creation from an OPFS-backed stream is read through multi-MB windows** (`Hub.JSReadAheadStream`, internal; applied by
  `CreateFromOnnxStreamAsync` to any seekable `IJSReadStream`). Every weight upload and every parser buffer refill was its own async OPFS read (a few
  hundred for MobileNetV2); now a JS read fetches 8 MB or more and reads inside it are JS subarrays (weights still go JS -> GPU, never into .NET) or
  copies for the parser's small structure reads. MEASURED (`ColdStart_MobileNetV2_CreateFromOpfsVsMemory`, three alternated rounds): create from the
  OPFS stream 276-327 -> 109-152 ms (upload 200-218 -> 53-68, parse 38-43 -> 23-26; a MemoryStream of the same file: 57-85). Bones found it (the demo
  page: ~240 ms of upload). The caller still owns its stream. Every browser lane 3431/0.
- `ShaderCacheStore`: a page's FIRST export goes `FirstExportQuietMs` (250 ms) after its first run that generated shaders; later ones keep the 3 s
  coalescing. Bones (2026-11-26, 5.8.34): a page closed within 3 s of its first run stored nothing, so its next visit generated every shader again (a closing
  page cannot finish an async OPFS write). Measured: stored 293 ms after the run; the round-trip test requires it within 1.5 s with no flush (red-checked with
  the old 3 s). 5.8.34 in the field (Bones, Chrome 159, 5 rounds): return visit click-to-answer 1730 -> 1211 ms, first run 835 -> 272 ms; Data's SpawnDev.AI
  demo first token 7.9 s first visit, 5.4 s on the next (7.6-9.0 s every visit before).
## 5.8.34 - 2026-11-26 (nuget.org) - browser shader cache for returning visitors, deterministic random operators

- **Browser: a returning visitor's shaders are imported, not generated again** (`ShaderCacheStore`, on by default in the browser on WebGPU). A model's cold
  first run was mostly ILGPU translating kernels to WGSL in the browser's .NET (MobileNetV2: the first Conv node 450 ms of a ~770 ms first run, loading the
  61 KB implicit-GEMM kernel; shader resolve 8-9 ms, Chrome's compile async), every visit. ILGPU's session export / import (SpawnDev.ILGPU
  Docs/precompiled-shaders.md) was there, unused: the store keeps the export in OPFS (`ilgpu-ml-shaders`), imports it before any kernel loads (every async
  session factory and every executor run, once per page), and rewrites it in the background when new shaders appear (after `ExportQuietMs`, 3 s, of none;
  `MaxBytes` 8 MB). MEASURED (RTX 4070, Chrome): fresh accelerator first run 279-326 ms generated vs 45-60 ms imported (7 of 7 kernels, IR skipped);
  `ShaderCacheStore_RoundTrip_ReturnVisitImportsEveryKernel`: first visit 755 ms, return visit 67 ms, 0 misses, outputs bit-identical; the store 201 KB.
  The file is named by a hash of the ILGPU build and the MVIDs of ML, ML.Kernels and the entry assembly, so a rebuild never imports an old kernel's shader
  (ILGPU keys entries by signature; from 5.4.54 it also stamps each with the assemblies its shader came from and rejects a mismatch). Export and import
  stream (ILGPU 5.4.54 `ExportCacheTo` / `ImportCacheFromAsync`): no whole-JSON string. The unit-test page keeps the store off (every PMT run republishes
  with new MVIDs, and a page compiling hundreds of kernels exported 4.35 MB at a time); cold-start tests turn it off (they measure generation).
- **SpawnDev.ILGPU 5.4.54** (shader-cache stamps, streaming export / import).
- Tests: `Sd_VaeConv_Benchmark` and the measurement tests that create fresh accelerators (`ColdStart_MobileNetV2_ShaderCacheImport`,
  `ShaderCacheStore_RoundTrip_ReturnVisitImportsEveryKernel`, `Warm_MobileNetV2_SmallTileAB_GpuTime`) are `HeavyCpu`: PMT runs them in a fresh page (Phase C).
  The shared light page retains every context (~0.9 MiB per test); `Sd_VaeConv_Benchmark` ran it out of heap (OutOfMemory) in the 5.8.33 sweep and twice
  more today. WebGPU lane 1183/0 after.
- **`InferenceSession.RandomAtMean` and `InferenceSession.RandomSeed`** (Lore, 2026-11-26): the Stable Diffusion VAE encoders exported to ONNX sample their
  posterior inside the graph (`mean + std * RandomNormalLike`, output `latent_sample`), so every encode differed by ~1e-2 in nearly every latent value (sd_turbo,
  SD 1.5; ComfyUI's encode: 0 of 65536 differ), and image-to-image / inpainting were not reproducible for a fixed seed. `RandomAtMean`: RandomNormal(Like)
  output their `mean`, RandomUniform(Like) their midpoint, so those encoders give the posterior mean, the deterministic encode. `RandomSeed`: each random
  operator is seeded from the session seed and its node's output name (FNV-1a), so the same seed repeats a run exactly; a `seed` attribute in the model still
  wins; Bernoulli (it seeded from `Environment.TickCount`) and Multinomial follow it too. Defaults unchanged (fresh samples, ONNX semantics). Test:
  `InferenceSession_RandomAtMean_And_RandomSeed`, 7/7 lanes, red-checked.
## 5.8.33 - 2026-11-26 (nuget.org) - one GPU wait per captured replay, a small-grid convolution kernel, robust model stores

- **Convolutions: a 32x32-tile implicit-GEMM kernel for small grids** (`Conv2DKernel.SmallTileMaxGroups`, `SmallTileMaxGroups1x1`): the same 256 threads and
  16-wide k blocks with 2x2 outputs per thread, so a convolution whose 64x64 grid launches few workgroups launches four times as many; each output sums the same
  k terms in the same order, so the results are the 64x64 kernel's BIT FOR BIT (`ConvSmallTile_MatchesTheLargeTileKernel_BitForBit`, CUDA / OpenCL / Wasm /
  WebGPU, red-checked). Found with ILGPU 5.4.53's per-dispatch timings: MobileNetV2's late layers launched 3-16 workgroups and took ~0.9 of its 1.64 ms.
  MEASURED (RTX 4070): MobileNetV2 WebGPU GPU time 1.58 -> 1.24 ms (alternated timed replays, twice); desktop 512->512 3x3 at 7x7 1.80x CUDA / 1.78x OpenCL,
  deep-K pointwise (960->160 at 7x7, 576->96 and 384->64 at 14x14) 1.08-1.20x. Defaults: up to 32 groups on the desktop, 8 where the 1x1 kernel would take the
  convolution (it beats the 32x32 kernel on wide pointwise grids: 160->960 at 7x7 0.91x, 96->576 at 14x14 0.80x); OFF in the browser, where it is one more
  42 KB shader to compile (MobileNetV2 first run 774 -> 846 ms, paid back after ~210 runs), like the 1x1 kernel. A page that runs a model many times can set
  `SmallTileMaxGroups = 32`. Tests: `ConvSmallTile_DesktopAB`, `Warm_MobileNetV2_SmallTileAB_GpuTime`, `ColdStart_MobileNetV2_SmallTile`.
- **WebGPU: a captured replay no longer waits for the GPU before returning** (`WebGPUGraphCapture.SkipCompletionWait`, null = follow the session's
  `SkipCompletionWait`, on by default): a replay ends with its submit, and the caller's readback is the one wait. MEASURED (Data, 2026-11-26, plain JS in
  installed Chrome, RTX 4070): Chrome charges ~2.9 ms for ANY submit that is waited on, however small (Node / Dawn: 0.07-0.14 ms; mapAsync adds nothing), and
  a replay plus its readback waited twice. MobileNetV2 captured replay with readback ~8.0 -> 5.1 ms (ONNX Runtime Web: 4.9), outputs bit-identical to the
  direct run; capture tests 11/0 on WebGPU.
- **SpawnDev.ILGPU 5.4.53** (timed replays report each dispatch: label, GPU ms, workgroups). `Warm_MobileNetV2_DirectVsCapture` prints the per-dispatch
  convolution times: the late layers that launch 3-16 workgroups take 0.07-0.14 ms each, ~0.9 of the model's 1.64 ms of GPU time (the early ones, 196
  workgroups, ~0.02 ms): too few workgroups for the GPU, the next kernel target. Also prints the run's phases (the executor's OpProfile), the round trips
  and a submit-budget A/B (within clock noise).
- **Model stores: a sidecar that cannot be read no longer reads as "no record"** (Lore, 2026-11-26: SpawnGen's server failed to load SD 1.5 twice with "being
  used by another process" on the UNet and VAE `.meta` sidecars). `FileModelStore` swallowed every read error and returned no sidecar, so a complete model looked
  unrecorded and the downloader started over from byte 0, truncating a multi-GB file; Lore's loads failed only because the lock was still held at the next
  sidecar write. Now: sidecar reads share everything (read/write/delete) and retry a sharing violation (10 attempts, 10 ms doubling to 500 ms, about 2.1 s; settable),
  a sidecar that still cannot be read THROWS; sidecar writes go to a temporary file and replace the sidecar atomically (a reader sees the old record or the new
  one), retried the same way. On Windows the replace is a POSIX-semantics rename (FileRenameInfoEx, NTFS): measured, File.Move cannot replace a sidecar
  that a reader sharing delete holds open (access denied for as long as it is held), and on-access scanners open files exactly that way; other file systems fall
  back to File.Move. A held file reports access denied on replace and a sharing violation on open: both are retried. `RemoveAsync` and the model file's open retry too. `OpfsModelCache`: NotFoundError is "no sidecar", NoModificationAllowedError
  (another tab or worker holds it) is retried, anything else throws; `TrimAsync` keeps an entry whose sidecar it cannot read instead of evicting it first.
  Test: `FileModelStore_SidecarHeldByAnotherHandle_WaitsInsteadOfForgetting` (Windows: a held sidecar is waited for on read and write, a sharing reader never
  blocks a write, a hold longer than the retries throws).
- `ModelResidency`: a lazy model's measuring window ends at the next growth start (another load, another lazy window), not only at its lease's end. In a prompt
  that runs its models one after another, that is the model's own first run, though its lease stays open until the prompt ends. Before, the window ran to the
  lease's end and took in what loaded meanwhile, and the largest size seen is the one remembered (Lore, RX 590, "Speak and listen": Kokoro remembered at 2.56 GB
  = Kokoro + Parakeet's 2.4 GB load; Kokoro's file is 0.3 GB). A window or load that begins while another load is still running is not measured (it keeps its
  prior size; logged "not measured"). Tested in `ModelResidency_NotSized_MeasuredByTheDevice` (Lore's prompt shape, and the overlapping case).

## 5.8.32 - 2026-11-26 (nuget.org) - model residency, faster browser cold starts and convolutions

- NEW `ModelResidency` (one per accelerator, owned by the app; approved by TJ 2026-11-25): keeps models on the device while there is room, drops the least recently used idle one when the
  next would not fit, loads it again on next use. `AcquireAsync(key, load, expectedBytes, tag)` gives a lease; a leased model is never dropped; drops are async and drain the device first; idle pool
  scratch is reclaimed before any model; an unknown size with a budget drops every idle model before the load; one model over the budget loads with a log line. `ReleaseAsync(tag)`, `ReleaseAllAsync`,
  `TrimAsync`, `Invalidate()` (lost device), `Register` / `Touch` / `EnsureRoomForAsync` for engines that load themselves, `Evicted` and `Log`. `IDeviceSized.DeviceBytes`. No budget set = nothing is
  ever dropped. Nothing uses it yet. Tests `ModelResidency_*` (fake device, 6) red-checked: leased eviction, reversed LRU, no drain, unknown size, swallowed load failure.
- **SpawnDev.ILGPU 5.4.50** (forks 2.4.40): `Accelerator.DeviceMemoryBudgetBytes` / `AllocatedDeviceBytes`. `ModelResidency.BudgetBytes` now sets the accelerator's budget, so the manager, the
  accelerator's free-memory answer and its idle-scratch reclaim use one number; `TrimAsync` and making room decide from the accelerator's own count of what is allocated.
- NEW `InferenceSession : IDeviceSized`: `DeviceBytes` = weights, the quantized / low-precision copies it owns and its executors' pooled buffers, each buffer counted once. MEASURED against
  `AllocatedDeviceBytes` (SqueezeNet, 7 backends): exact right after loading; after a run, kernel scratch is not in it (73.5 % counted on CUDA, OpenCL and WebGPU, 84.7 % Wasm, 100 % CPU, Velocity,
  WebGL). Dispose gives back all but the accelerator's shared parameter caches (60-72 bytes). Tests `InferenceSession_DeviceBytes_MatchesTheAcceleratorsCount` and
  `ModelResidency_RealDevice_BudgetDropsTheIdleModel` (two copies under a budget that holds one: the second drops the first and both classify the cat; every backend).
- `Flux2Pipeline`, `Flux3Pipeline`, `LtxPipeline`: NEW `Residency` (+ `ResidencyKey`). With a `ModelResidency` set, each run leases its weights from it: kept while there is room, dropped
  when another model needs it, loaded again on the next run; Dispose releases the pipeline's own. Without one, `KeepTransformerResident` / `KeepLoaded` work as before. Tests
  `Flux2_/Flux3_Residency_KeptAndReloaded_SamePicture`, `Ltx_Residency_KeptAndReloaded_SameClip` (CUDA): kept, dropped and reloaded, the output is the same byte for byte (FLUX.2 2474 MB,
  FLUX 3 3472 MB, LTX DiT + VAE 3120 MB). Red: disposing the kept transformer behind the manager crashes the kept run.
- `ModelResidency`, from Lore's SpawnGen migration (41 load sites, lazy model wrappers):
  - With a budget and no size, room is made for the largest model the manager has measured (kept, remembered, registered), not for everything: a 1 TB budget dropped every idle
    model at each first load. With nothing measured it still drops every idle model first. NEW `UnknownSizeBytes` = the app's own guess.
  - Sizes are read again from `IDeviceSized` when a lease ends and before a drop; the size remembered per key is the largest seen (a lazy wrapper holds nothing at acquire).
  - NEW `ModelLease.EnsureRoomAsync(bytes)`: room for a load that happens inside the lease (scratch first, then idle models; never the leased one). Without it only ILGPU's idle-scratch
    reclaim made room there.
  - NEW `KnownSizes` / `SeedKnownSizes`: remembered sizes survive a reload or a server restart.
  - Tests `ModelResidency_LazyModels_EnsureRoom_KnownSizes`, `ModelResidency_ModelSource_GetSizeAsync`, `UnknownSizes_*` updated; 4 red-checks.
  - A model that does not implement `IDeviceSized` is measured from the accelerator's own allocation count: over its load (not when another load overlapped it), or from its
    lease's `EnsureRoomAsync` to the lease's end for a model that loads inside the lease (errs high: the run's scratch still held counts). Lore measured 0 GB for every SpawnGen model before.
  - `lease.EnsureRoomAsync()` / `EnsureRoomAsync(0)` = the caller does not know the size (Lore's lazy pipelines call it after every acquire): room for what the key was
    measured at before, less what the model holds now (a kept model drops nothing); a key never measured follows the unknown-size rule. Measuring starts there either way.
    Lore's RX 590 gate (6 GB budget): a FLUX.2 measured at creation (0.2 GB, its weights load later) was kept beside FLUX 3 and the device was lost; measured from this call
    to the lease's end it is 5.7 GB, and the failing sequence ran 10 / 10.
  - With a budget set, free memory is the accelerator's own count alone (budget - allocated, exact on every backend); the models' summed sizes stand in only where the
    device cannot say. Lore's RX 590 gate (17 workflows x 2 passes, 6 GB budget: 34 / 34, no device loss) showed the summed sizes overcounting (7.3 GB of kept models
    with 4.9 GB allocated: a size measured over a load includes the run's idle scratch), and capping by them made room early ("-1555 MB free" with 809 MB free). The
    measurement itself waits for SpawnDev.ILGPU 5.4.51's ReclaimableDeviceBytes.
  - The make-room log line shows its arithmetic: what is needed, what is free of the budget, what is allocated, how much of it is kept models and how much other, what idle scratch gave
    back. Lore saw a 10 MB load drop a 3.6 GB model with 3.9 GB of models under 6 GB: the budget counts everything on the device. Test `ModelResidency_NotSized_MeasuredByTheDevice`, 3 red-checks.
- **WebGPU: `InferenceSession.SkipCompletionWait` is ON by default** (opt-in since 5.3.2): a run ends with a submit instead of awaiting GPU completion; everything stays
  ordered on WebGPU's one queue (a readback waits for the run, pooled buffers are re-used only by later work, host writes are flushed first). The completion wait was a second
  round trip before the readback's own: MobileNetV2's warm run with readback 14.5 / 18.9 -> 11.7 / 16.3 ms (Chrome, RTX 4070), outputs identical. Set it false where a run must
  have completed when RunAsync returns (timing a run without reading it). Whole ML suite on the WebGPU lane: 1176 passed, one failure, below.
- Fused conv activations on the low-precision (fp16 activation) path: applied in place to the half output (`PrecisionAwareKernels.ActivationInPlace`, the same float
  expressions) instead of declining the half path; "convact" had sent every Conv -> Relu of a mixed-precision graph back to fp32 (`MixedPrecision_Executor_F16MatchesF32_AllBackends`
  caught it: the f16 working set stopped dropping). A BatchNorm-folded Conv still runs fp32 (the unfused BatchNorm had no half path either).
- The make-room log line's "kept models" leaves out the incoming model's own reservation (Lore: it read larger than "allocated").
- Measured: the browser's warm-run host split for MobileNetV2 (`Warm_MobileNetV2_DirectVsCapture`): GPU wait 6.5 - 11 ms (GPU clock state), readback wait 2.6, argument
  packing 1.8, shader / bind group / encode / submit 0.6, graph executor + pool + upload ~4.9 ms.
- **SpawnDev.ILGPU 5.4.51** (`ReclaimableDeviceBytes`). ModelResidency measures a model that does not report its size by the growth of HELD bytes (allocated minus the idle
  scratch the pools could give back), not raw allocation growth: Lore's RX 590 gate had 7.3 GB of "kept models" with 4.9 GB allocated, because a load's or run's idle scratch
  was counted as the model. Test `ModelResidency_NotSized_MeasuredByTheDevice` (50 allocated, 30 idle: 20), red-checked (raw allocation: 50).
- **1x1 convolution kernel** (`Conv2D1x1GemmImpl`, `Conv2DKernel.Use1x1Kernel`): 1x1, stride-1, unpadded convolutions read the input directly instead of through the im2col
  decode (two integer divisions and the padding checks per element). Its own kernel: a branch inside the general one made OpenCL's 3x3 convolutions 7-10 % slower. 1x1 shapes
  20-35 % faster on CUDA and OpenCL, 3x3 unchanged; MobileNetV2's WebGPU GPU time -18 / -19 % (alternated timed replays). **On by default on the desktop, off in the browser:**
  there it is one more large kernel to compile on a model's first run (MobileNetV2 994 -> ~1280 ms, interpreted .NET + Chrome) for 0.3 - 1.6 ms a run.
- The BatchNorm fold is one kernel (weight and bias in one dispatch: one compile on the first run, not two); the conv activation epilogue is not inlined (16 inlined copies
  made the implicit-GEMM shader 58 -> 84 KB and Chrome's compile of it 87 -> 218 ms; now 61 KB). Conv and model tests 923 / 0 on every backend.
- NEW measurement tests: `Warm_MobileNetV2_PassAB_GpuTime` / `Warm_MobileNetV2_1x1KernelAB_GpuTime` (two captured sessions in one page, alternated timed replays),
  `ColdStart_MobileNetV2_No1x1Kernel`. Finding: at full GPU clocks MobileNetV2's whole WebGPU GPU time is 1.3 - 1.6 ms; most of a 13 - 18 ms warm run is host work.
- **Conv -> Relu / Clip(0, 6) applied in the convolution's stores** (GraphOptimizer pass "convact"; `ML_OPT_SKIP=convact` turns it off). The NCHW direct, implicit-GEMM and
  depthwise kernels apply it with the standalone ops' own expressions (the same bits, -0 and NaN included); every other convolution path applies it in place after
  (`Conv2DKernel.ApplyActivationInPlace`). The code rides in the top byte of an int the kernels already take (ILGPU's kernel loaders allow no more parameters than they
  have); sizes over 2^24 are refused. MobileNetV2: 36 Relu fused, 111 -> 75 WebGPU dispatches, GPU time -0.7 ms (A/B in one page, `Warm_MobileNetV2_PassAB_GpuTime`).
  Test `ConvActivation_Fusion_MobileNetV2_BitIdentical` (epilogue and in-place path both bit-identical to the unfused graph on WebGPU and CUDA; it caught an in-place path
  that skipped the activation before this was committed). Conv and model tests 908 passed on every backend (the two compile tests count the fused graph's nodes).
- **Small-output convolutions take the implicit-GEMM kernel** (Conv2DKernel: the spatial minimum of 64 outputs is gone). MobileNetV2's 7x7 layers ran on the naive
  per-output kernel: 9 convolutions, 3.04 of its 5.69 ms WebGPU GPU time (timestamps, `SessionGraphCapture.ProfileReplayAsync`, new). Now 4.69 ms; warm run 14.8 -> 13.0 ms.
  CUDA / OpenCL: 960->320 at 7x7 0.44 / 0.37 -> 0.14 ms, 320->1280 0.24 -> 0.06, nothing slower (`Conv_DirectVsTiled_Crossover`). Conv and model tests 914 / 0 on every backend.
- **Conv -> BatchNormalization folded into one Conv** (GraphOptimizer pass "convbn"; `ML_OPT_SKIP=convbn` turns it off): the BatchNorm's scale and shift go into the
  convolution's weight (in place, once, on the device: the weights never come back to .NET) and a folded bias on its first run, as ONNX Runtime does. Only where safe: the
  Conv's output feeds that BatchNorm alone, its weight is read by no other node, the parameters are per-channel initializers, inference mode, not channel-last. Half and
  low-precision weights run the convolution and then the BatchNorm (bit-identical to the unfused graph). MobileNetV2: 53 pairs, 53 of its 164 WebGPU dispatches; output within
  2.5e-6 of its range of the unfused graph, same top-1; warm run on WebGPU 25.0 -> 21.6 ms (CUDA unchanged). Test `ConvBatchNorm_Fusion_MobileNetV2_MatchesUnfused`
  (folded, fallback, unfused; run 1 = run 21 bit for bit, so no second fold), red-checked; conv and model tests 900 passed on every backend (two compile tests now count the
  folded graph's nodes).
- **fp32 convolutions (fp32 activations and weights) run on the direct implicit-GEMM kernel again, not Conv2DGemm.RunF32.** NEW benchmark `Conv_DirectVsTiled_Crossover`
  (RTX 4070, one backend at a time, MobileNetV2's 1x1, ResNet 3x3 and SD-VAE-sized 3x3 convolutions): the direct kernel is as fast or faster on CUDA, OpenCL and WebGPU
  (512->512 at 64x64: 4.25 / 3.71 / 4.37 ms against 4.91 / 4.02 / 5.68), the one exception 320->1280 at 7x7 by 0.1 ms on the desktop; the outputs agree within 4e-6 of
  their range. RunF32 brought TiledGemm.Gemm, a 308 KB shader that was 3.9 s of Chrome's cold compile. **MobileNetV2 in the browser: first run 2388 -> 849 ms, second
  94 -> 30 ms, 11 -> 7 shaders, Chrome's compile 4.2 -> 0.23 s.** The fp16-activation route keeps RunF32 (not measured yet). Conv and model tests 905 / 0 on every backend.
  (Tried first: TiledGemm with its inner loops kept rolled, 285 KB and slower to compile; Data: ILGPU's unused-helper text costs Dawn no measurable compile time.)
- **Kernels load on first use, one by one** (ElementWiseKernels, NormalizationKernels, ActivationKernels, PoolingKernels, Conv2DKernel, GatherKernel, ScatterKernel,
  AttentionKernels): the first call of any one used to load the class's whole set, so MobileNetV2's first run compiled about 30 kernels it never runs (every element-wise
  kernel for one ReLU, every normalization for one BatchNorm), each a C# compile and a browser shader compile. Scoped run 1105 / 0 / 58 on every backend.
  `Sd_VaeConv_Benchmark` reports a hash of its output (a kernel change that keeps the arithmetic must keep it).
- NEW test `ColdStart_MobileNetV2_ShaderCompile_SerialVsParallel` (a measurement): MobileNetV2's first WebGPU run compiles 51 shaders (1.3 MB WGSL); Chrome compiles them in 5.0 s one at
  a time, about 4 s all at once, and TiledGemm.Gemm (308 KB, reached by every fp32 convolution through Conv2DGemm.RunF32) is 3.9 s of it.
- NEW `IModelSource.GetSizeAsync(repoId, filePath)` (default member: null): a file's size without downloading it. LocalFolderModelSource (file length), HubModelSource (cached copy, else one
  ranged probe), RangeStreamModelSource.
- `IDeviceSized` on GpuWeights, StreamedModelWeights, Flux1Weights, Flux2Weights, Flux2Transformer, SdCheckpoint, QwenImageTransformer, ZImageTransformer (their existing sizes).
- Docs: `streamThreshold` (CreateFromStreamAsync, CreateFromOnnxStreamAsync, ParseFromStreamAsync) has been ignored since July; its doc described the old behaviour.

## 5.8.31 - 2026-11-25 (nuget.org) - models load whole from hosts that compress responses

- **Models load whole from hosts that compress responses (GitHub Pages gzips .onnx and .tflite).** Found by Bones (article demo: MobileNetV2, 14,246,826 bytes, Content-Length
  13,120,039). It is also what failed BlazeFace in September (229,746 -> 199,050 bytes), then blamed on the browser cache and a service worker.
  - `InferenceSession.DownloadBytesChunkedAsync` (every `CreateFromFileAsync` / `CreateFromOnnxAsync` / `CreateFromTFLiteAsync` / GGUF URL load) took Content-Length as the end of
    the body. With Content-Encoding it is the COMPRESSED size while the browser hands back decoded bytes, so the model was cut off ("Sub-message extends past end of data").
    It is a size hint now: the body is read to its end. Fewer bytes than an unencoded Content-Length is still rejected as truncated.
  - Cross-origin loads no longer need a CORS preflight: the request sent a `Cache-Control` header (not CORS-safelisted), which static hosts refuse (GitHub Pages: OPTIONS 405), so the
    load failed with "Failed to fetch". In the browser it is the fetch cache mode now.
  - `HttpModelDownloader` (the OPFS model cache): when the host hides Content-Range cross-origin, the size of the first 512 KB segment was taken as the file's size, and a larger model
    was stored as COMPLETE at 512 KB. The size is unknown then and the segments find the end; every segment must be exactly the bytes asked for. The models host and Hugging Face
    expose Content-Range and were not affected.
  - Ranged requests in the browser (`FetchRangeStream`, `HttpRangeStream`, the downloader, the size probe) bypass the HTTP cache. After a page fetched a compressed file
    without a range, Chrome answered later ranges of it wrongly (ERR_CACHE_OPERATION_NOT_SUPPORTED, the whole file, or an empty body).
  - `HttpModelDownloader` / `HttpClientModelSource` rejected a whole, compressed download as "truncated"; `ModelsHost.ProbeSizeAsync` could report the compressed size.
  - A request that falls back to Hugging Face keeps its per-request options (response streaming): the fallback download was buffered whole in the browser.
  - Tests: `DownloadBytesChunked_CompressedContentLength_ReturnsTheWholeBody`, `HttpClientModelSource_CompressedContentLength_StoresTheWholeFile`,
    `Download_GzippedByGitHubPages_IsWhole` (live, every browser path, two files). Red-checked: each of the four browser parts put back alone fails it with its symptom.
  - Checked by Bones with the published, trimmed ImageAI example on 5.8.31-local.1: a gzip server at Optimal and Fastest (Content-Length above the file size), and a cross-origin
    load from GitHub Pages (Chrome 159); 5.8.30 fails both gzip cases.

## 5.8.30 - 2026-11-25 (nuget.org) - background removal works on WebGL again

- **Background removal works on WebGL again.** `BackgroundRemovalPipeline` (the mask's range check) and `RgbaStats.IsFullyOpaqueAsync` used `Atomic.Max`, which
  WebGL does not have, so both failed there from 2026-10-19 (5.8.x) on: "Atomic.Max is not supported on the WebGL backend". They (and
  `RgbaStats.BorderTouchAsync`) now count with 1024 strided threads and one fold, no atomics (`Preprocessing.DeviceCount`), on every backend. The tests were
  skipping WebGL through the atomics gate, and the pipeline test that failed is in the HeavyModel category, which the release sweeps leave out; the gates are
  gone, and `ImageDevice_OneOutlierAnywhere_IsSeen` checks that no element is missed. `ImageDevice_` + the real RMBG pipeline: 42 tests on 7 lanes, no skips.
- `GraphExecutor` no longer swallows a `NullReferenceException` while it reads a runtime constant back. It was a workaround for an ILGPU 4.9.4 WebGPU bug in
  a one-element staging buffer; that code now reuses one staging buffer, and the catch could only hide real failures. Pipeline tests (WebGPU / WebGL / CUDA): no
  NullReferenceException in 130 passes.
- `FetchRangeStream.FailedRequests`: how many of a stream's range requests failed (each is tried again). Diagnostics.
- Tests: `HuggingFace_RangeReadersResolveOnce` allows one extra resolve per failed request (a Chrome cache error, ERR_CACHE_OPERATION_NOT_SUPPORTED, failed the
  5.8.29 sweep once; a failed request resolves again by design). With no failure it still requires exactly one (red-checked: never pinning the CDN URL
  gives 16 resolves and 0 failures).

## 5.8.29 - 2026-11-25 (nuget.org) - SpawnDev.ILGPU 5.4.49

- On SpawnDev.ILGPU 5.4.49 (5.8.28 was on 5.4.46). A kernel that fails to compile no longer breaks later kernels in the same context: an app that tries a
  kernel and catches the failure (ML does this for the DiT attention) could leave helpers without a body, and unrelated kernels then failed. The per-type Q4_K group GEMV compiles on WebGPU (a barrier under a condition read from a view), so the code that
  kept it off WebGPU is gone. No speed change: `M == 1` Q4_K already runs `ForwardRows` there, and this GEMV is reached only with
  `ForceGenericRows` (GGUF_GEMV_ROWS_GENERIC=1). The multi-row GEMMs stay off WebGPU (prefill runs the tiled GEMM; not measured against it).
  Test `FusedDequantMatMul_GenericGemv_WebGpuGemvOn_CompilesAndMatchesOracle` (fails on WebGPU with 5.4.46).

## 5.8.28 - 2026-11-24 (nuget.org) - the browser model cache: a size cap, and recovery when the browser clears the site's storage

- **The browser model cache recovers when the browser clears the site's storage mid-session.** `OpfsModelCache` kept one OPFS directory
  handle for the page's life; once the browser cleared the origin (seen 2026-11-24 on the live site in Chrome, OPFS went to 0 entries),
  every model load after that failed within 2 s with "A requested file or directory could not be found at the time an operation was
  processed", downloads included. `OpenOrDownloadAsync` (the path every model load takes) now treats that NotFoundError as a cache miss:
  it reopens (recreates) the directory and retries once, so the file downloads again. A file deleted WHILE it is being read still fails
  that one run; every load after it recovers. Test `ModelsHost_OpfsCacheRecoversWhenTheBrowserClearsStorage` (red-checked).
  Every other cache operation recovers too (list, size, trim, clear, put, and planning with a cap), parallel loads that fail on the same
  stale directory reopen it once, and two concurrent first calls no longer let one read "OPFS is not available". Continuing a partial
  download into a file that vanished now fails and restarts; it used to extend an empty file to the resume point, leaving zeros that
  counted as downloaded bytes. Tests `OpfsModelCache_EveryOperationRecoversWhenTheBrowserClearsStorage` and
  `OpfsModelCache_ContinuingAVanishedFileFailsInsteadOfZeroFilling` (each part red-checked).
- **`RangeStreamModelSource.MaxCacheBytes`: a cap on the model cache, counted from its own files, with least-recently-used eviction.**
  Chrome's storage numbers cannot bound the cache: its quota is a sliding window, and its usage figure can miss most of what OPFS holds
  (measured: 42.25 GB in the cache's files, `estimate()` usage 3.60 GB of a 14.3 GB quota). Uncapped, the cache grew until the browser
  cleared the whole origin. With the cap set, `PlanCacheAsync` plans only what fits next to the requested files already cached, evicts
  least-recently-used entries outside the requested set to make that room before any download starts, and streams what cannot fit.
  The requested files and active downloads are never evicted. New `OpfsModelCache.TrimAsync(maxBytes, keep)` (partial downloads go first,
  then complete entries by last use; a cache hit counts as a use) and `HubModelSource.Cache`. Default null: no cap, unchanged behaviour.
  Test `RangeStreamModelSource_CacheCapEvictsLeastRecentlyUsedOutsideTheSet` (red-checked: without the hit-time update, and with the
  order reversed, it fails).
- TRELLIS.2: when the guided sparse decoder's child count does not match the guide, the error now says whether the subdivision logits
  changed or the count did not run (it synchronizes, recounts and host-counts the positive logits and NaNs), instead of only
  "decoder has 0".
- Checked by Lore on the real Studio page (RX 590, Chrome 158) on 5.8.28-local.4: storage cleared between runs passes 8 of 8 with a 24 GB
  cap and 8 of 8 without one (5.8.27 fails every run after the clearing); caps of 0.25 and 0.02 GB evict and stream as planned (9 of 9).

## 5.8.27 - 2026-11-23 (nuget.org) - FLUX.2 / FLUX 3 no longer lose the device on slower GPUs in the browser; SpawnDev.ILGPU 5.4.46

- **FLUX.2 / FLUX 3 no longer lose the device on slower GPUs in the browser** (Lore, RX 590 in Chrome). Two causes, both "too much work in one
  WebGPU command buffer for a slow card's 2 s driver watchdog":
  - **Native forwards with no per-block submit.** FLUX.2 Klein lost the device in 3 of 17 FIRST runs of a page on 5.8.26 (0 of 19 later runs),
    ~20 s in: only a page's first run encodes the prompt (the embeddings are reused), and `Flux2TextEncoder` sent all 27 layers x 512 tokens
    (~2.7 TFLOP) as ONE command buffer. Now a command buffer per layer / block (`DeviceSync.Submit`: a browser flush, nothing on the desktop)
    in every native forward that had none: FLUX.2 and FLUX 3 text encoders, FLUX 3 transformer, Qwen-Image transformer and vision encoder,
    Z-Image, SD UNet and ControlNet, ACE-Step DiT / condition encoder / Oobleck, CLIP vision, and the Qwen3 decoder's prefill (a one-token
    decode step stays one command buffer).
  - **GraphExecutor submitted only every 64 nodes.** FLUX.2 Klein (1 of 3 passes) and FLUX 3 Klein (live site) lost the device in their ONNX
    VAE decode ("GE final sync"): 64 full-resolution convs in one command buffer. New `GraphExecutor.SubmitWorkBudgetFlops` (default 128
    GFLOP; per executor `SubmitWorkBudgetFlopsOverride`; 0 = off): on WebGPU, `RunAsync` and `Run` end the command buffer before a node that
    would take the estimated queued work past the budget (`EstimateNodeFlops` from the node's shapes). No wait, no buffer recycling, no math
    change (bit-identical, tested on every backend; red-checked on both paths). Diagnostic `LastRunWorkSubmitCount`.
  - Lore on 5.8.27-local.2 (RX 590, Chrome, a fresh browser per first run): FLUX.2 Klein 0 losses in 30 first runs + 0 in 10 warm runs
    (before: 4 in 27 first runs; 30 clean by chance is under 1 in 100), FLUX 3 Klein 0 in 10 first runs, no driver reset. Run times
    unchanged (FLUX.2 Klein 71-73 s first, 38-39 s warm; FLUX 3 Klein 142-143 s first).
- Tests: SpawnDev.UnitTesting.Browser 2.7.2. PMT replaces a browser test's page when the test overruns its done-wait (it kept running beside
  the next test and could change shared state under it).

## 5.8.26 - 2026-11-23 (nuget.org) - FLUX.2 picture edit runs on slower GPUs in the browser; compiler caches freed after a model's warm-up; SpawnDev.ILGPU 5.4.46

- **FLUX.2 Klein picture edit completes on an RX 590 in Chrome** (Lore, 2026-11-23, SpawnGen on 5.8.26-local.2: the edit in 105 s and TRELLIS.2 in
  1020 s, no driver reset; on 5.8.24 / 5.8.25 the edit lost the WebGPU device four times, 25-62 s in). The FLUX.2 transformer's forward went to the GPU
  as one command buffer, and an edit's reference tokens roughly double the sequence over text to image. It now ends a command buffer after every double
  and single block (`DeviceSync.Submit`: a browser flush, nothing on the desktop; `Flux2_Transformer_MatchesTheReference` unchanged).
- **Streaming model loads survive a transient connection reset** (`FetchRangeStream`). The first failure of any range handed the WHOLE rest of the
  stream to the Hugging Face twin, which streams several times slower: one ERR_CONNECTION_RESET during a 0.5 GB GGUF load turned 89 s into 302 s. A fast
  network failure with no HTTP answer is now retried on the models host once per range; an HTTP error answer (404 / 403 / 429 / 5xx) and a timeout still
  fall back at once. New diagnostic `FetchRangeStream.NetworkErrorRetries`.
- **Compiler caches freed after a model's warm-up** (`CompilerCachePolicy`; TJ go 2026-11-23, SpawnDev.ILGPU 5.4.45). Once per model, right after its first
  successful run, ML calls `accelerator.ReleaseCompilerCaches()`: `InferenceSession` after its first run (every ONNX pipeline), `GgufGenerator` after its first
  generate (prefill + decode; its session defers via the new `InferenceSession.DeferCompilerCacheRelease`), and the top-level runs of FLUX.2, FLUX 3, Wan 2.2,
  LTX, LTX-2 and TRELLIS.2. Default ON for WebGPU / WebGL / Wasm, OFF for CUDA / OpenCL / CPU (`CompilerCachePolicy.ReleaseAfterWarmup`: null = by backend,
  true / false = always / never). An app that assembles a model from components itself (SD, Z-Image, Qwen-Image, FLUX.1, ACE-Step stages) calls
  `CompilerCachePolicy.ModelWarmedUp(accelerator)` once after the first complete run. MEASURED (KernelLifetime_* tests, A -> B -> GC -> A, release ON vs OFF): a
  disposed model leaves 6.5-16 MiB of compiler state on the browser heap without it, ~0 on Wasm and ~4 MiB on WebGPU (its shader cache, by design) with it;
  reloading a released model compiles nothing on WebGPU / WebGL / Wasm (5.4.45's artifact cache), first-run overhead 0.3-0.5 s; warm runs unchanged. Once per
  model, never per call or on a timer: a kernel compiled for the first time after a release re-imports shared code (~5-15 ms), so lazy loads stay rare.
- **SpawnDev.ILGPU 5.4.46** (via 5.4.45): compiled kernels live with their owner (WebGPU's resolve cache now weak); the shader artifact cache covers Wasm and WebGL,
  so a model reloaded after a release compiles nothing in the browser (release-ON reload overhead WebGL 3965 -> 366 ms, Wasm 937 -> 474 ms); 5.4.46 emits
  deterministic WGSL / GLSL, so a recompiled kernel no longer adds a duplicate WebGPU pipeline per model switch (asserted by KernelLifetime_LlmDepthSwitch_*:
  57 cached shaders before and after the reload, 5.4.45 went to 75 with the artifact cache off). 5.4.43 tiles WebGL buffers to MAX_TEXTURE_SIZE (Lore's
  no-GPU SD-Turbo).

## 5.8.25 - 2026-11-20 (nuget.org) - tensors stay on the GPU for SpawnGen (device frames, device VAE paths); SD VAE convs 2x; SpawnDev.ILGPU 5.4.42

- **Video frames stay on the device** (`DeviceFrames`; Lore / TJ, rule 4: SpawnGen's IMAGE is device-resident). `WanRequest` / `LtxRequest` / `Ltx2Request.DeviceFrames`
  returns `WanVideo.DeviceFrames`: an owned `MemoryBuffer1D<float>` [Frames, Height, Width, 3] in 0..1 = clamp((x + 1) / 2, 0, 1), ComfyUI's VAEDecode and its IMAGE type
  (SpawnGen used to rebuild IMAGE from RGBA bytes / 255, which quantised). Every decoded chunk is converted on the device (`LtxKernels.FramesNhwc01`) straight into it;
  nothing is read back. Wan's tiled decode runs entirely on the device (`WanVae.DecodeTiledDeviceFramesAsync`: each tile's 12-channel output kept on the device, the row /
  column blends as kernels with the host path's float weights, each tile's crop unpatchified and converted into the output, no whole-clip 12-channel assembly).
  `WanVideo : IDisposable` (Dispose frees the frames); `TakeDeviceFrames()` hands them over (the property clears, Dispose leaves them). MEASURED 2026-11-19 on CUDA:
  Wan / LTX / LTX-2 untiled device frames == the host path through the same formula BIT FOR BIT (921,600 / 1,253,376 / 110,592 values; red-checked: a 0.49 scale
  differs in 919,153 of 921,600); Wan tiled within the blends' FMA rounding of the host tiled path (55,186 of 2,150,400 values differ, at most 1.2e-7).

## 5.8.24 - 2026-11-19 (nuget.org) - TRELLIS.2 runs on slower GPUs in the browser; Hugging Face resolves once per file; exact attention at fp32 accuracy; SpawnDev.ILGPU 5.4.40

- **SpawnDev.ILGPU 5.4.40** (stable 2026-11-19, Data): the Wasm sub-view copy fix (5.4.39) and a workaround for a Mono wasm interpreter bug that aborted
  browser pages (`conv.i8` of a managed pointer on 32-bit; dotnet/runtime#137923).
- **TRELLIS.2 image to 3D completes on an RX 590 in Chrome** (Lore, 2026-11-19, SpawnGen's browser Studio on 5.8.24-local.3, WebGPU on D3D12: 871 s for the
  512 pipeline, no errors; before it lost the device every run). The two changes below.
- **Wan 2.2 in the browser: a command buffer per DiT block** (Lore: the 5B Turbo lost the WebGPU device on the RX 590 in Chrome, ~50 s into the first
  forward). `WanDiT.Forward` went to the GPU as one command buffer; at 1280x704x9 (2,640 tokens) a forward is ~26 TFLOP. It now ends a command buffer
  after every one of its 30 blocks (`DeviceSync.Submit`: a browser flush, nothing on the desktop). The VAE decode already waits after every block.
  Verified on the RX 590 in Chrome with the 5.8.24 package (Lore): 1280x704x9 Turbo completes in 421 s, a clean frame.
- **TRELLIS.2 in the browser: a command buffer per block** (Lore: image to 3D lost the WebGPU device, DXGI_ERROR_DEVICE_HUNG, on an RX 590 in Chrome;
  the same card completes it on the desktop over OpenCL in 552 s). In the browser `DeviceSync.Fence` is a flush, and DINOv3 (24 layers) and every
  FlowDiT forward (all three flows) went to the GPU as ONE command buffer: ~1 s on an RTX 4070 for a 1.3B-parameter flow forward at 4,096 tokens,
  several seconds on a slower card, past the ~2 s Windows GPU watchdog. `DeviceSync.Submit` (browser: flush, no wait; desktop: nothing) now ends a
  command buffer after every DINOv3 layer (forward and weight conversion), every FlowDiT block, every sparse-structure-decoder block and every sparse-VAE
  MLP chunk. Desktop code paths are unchanged. Lore's RX 590 run with it (5.8.24-local.2) got through DINOv3 and all three flows (the
  sparse-structure flow alone 560 s) and then lost the device in the device remesh, which led to:
- **TRELLIS.2: no single dispatch runs long** (2026-11-19). Every nearest-triangle search (`MeshDistanceGrid`: the remesh's band voxels and distances,
  the projection, the texture bake's texel projection) runs over chunks of at most `MeshDistanceGrid.MaxSearchThreadsPerSubmit` points (2^18; env
  `TRELLIS2_SEARCH_THREADS`), and every sparse conv of the SLat decoders over row chunks of at most `SparseVaeDecoder.MaxConvMacsPerSubmit` multiply-adds
  (2^35; env `TRELLIS2_CONV_MACS`; the upsample conv was ~1.8 T multiply-adds in one piece), each chunk its own command buffer in the browser. One
  dispatch over every band voxel of a 2.1M-triangle mesh was the RX 590's hang. Rows and points are independent: chunked == one dispatch BIT FOR BIT
  (`Trellis2_DeviceChunking_MatchesOneDispatch`: 458,179 texture voxels; `Remesh_DistanceGrid_ChunkedSearchesMatchOneDispatch`: all five search entry
  points at 64-point chunks, red-checked). MEASURED with Nsight Systems, a whole 512 image-to-3D run on the RTX 4070: 39,720 launches, the longest 30.3 ms.
  On the RX 590 in Chrome the device remesh that hung now takes 19.0 s (1,057,983 band voxels -> 1,456,856 faces).
- **`Trellis2ImageTo3D.Trace` / `TraceSync`**: a line per step before the first pipeline stage (pipeline created, weights prefetch started, image prep,
  DINOv3 weights loaded / converted, kernels precompiled, the DINOv3 forward), the device drained before each with `TraceSync`, so the last line printed
  is where a hang happened. The demo's Image to 3D page turns it on with `?trace=1`.
- **Hugging Face ranges resolve once, not once per request** (Lore's find, 2026-11-19). Hugging Face answers `/resolve/` with a 302 to a signed CDN URL
  and counts every `/resolve/` request against its "resolver" limit: 3,000 per 5 minutes per client (anonymous; `ratelimit: "resolvers";r=2999;t=118`).
  The three range readers sent every range there: `FetchRangeStream` one per 16 MiB chunk (a 27 GB LTX-2 checkpoint streamed in the browser: ~1,700 a
  load), `HttpModelDownloader`'s segments one each (down to 512 KiB), `HttpRangeStream` one per read. Now the first response's final URL takes the rest
  of the file (`Response.url` in the browser; `RequestMessage.RequestUri` on desktop; the browser's HttpClient hides it, so `HttpRangeStream` asks
  `fetch` with a one-byte range), chunks in flight wait for the first answer, a failure on the signed URL (it expires) resolves again, and a 429
  waits out Retry-After / the ratelimit window. MEASURED against a public Hugging Face LFS file: desktop 8 reads -> 1 resolver request, 7 straight
  to us.aws.cdn.hf.co; browser `FetchRangeStream` 16 chunks -> 1, the downloader 19 segments -> 1, `HttpRangeStream` 8 reads -> 2 (was one each:
  red-checked, 20 / 8 / 16 with the pinning off). `ResolveRequests` (`HttpModelDownloader.LastResolveRequests`) counts them. A local server shaped
  like the Hub covers the expiry: 20 reads, 1 resolve, 1 more after a 403.
- **LTX-2 keyframe-guided attention on the tensor cores** (`DiTKernels.TensorCoreBiasedAttention`, env `TRELLIS2_MMA_BIAS_ATTN=0` turns it off;
  `BiasedAttention`: the guides' two-group score bias, `MmaAttention.KernelExactBias` / `KernelBias`, generated from the plain kernels by one transform).
  Default ON since a pre-registered nine-seed keyframe clip test (768 x 512 x 121, strength 0.6): mean |frame difference| from the CUDA fp32 clip 0.194,
  OpenCL 0.454 (0.198 vs 0.201 without OpenCL's diverged seed 31337). A first three-seed run had missed by 6% (0.229 vs 0.215); TJ chose the bigger test. MEASURED 2026-11-19, RTX 4070, 6528 tokens (a 384-token guide frame), 32 heads x 128: portable 193.6 ms,
  exact tensor-core 61.3 ms (3.2x), bf16 tensor-core (PreciseActivations off) 23.7 ms. Its ComfyUI gates pass with it on (the two-guide call 1.27e-5).
- **The exact tensor-core attention is now at fp32 accuracy: fp16 halves instead of bf16** (`MmaAttention.KernelExact`, the precise path's default since
  5.8.22). Each of q, k, v and the probabilities is hi + lo in fp16 (22 bits a value where bf16 gave 16), with power-of-two scales (exact) from a device-side
  max-abs pass (`MmaAttention.MaxAbs` / `Pow2Scale`) to fit fp16's range. Found by the guided kernel: the bf16 form's 3e-6 per call failed the two-guide
  ComfyUI gate (1.22e-4, bar 1e-4); a float64 emulation of its arithmetic on LTX-2's own activations reproduced the kernel (3.4e-6 vs 3.3e-6) and put fp16
  halves at 6e-8. MEASURED 2026-11-19 against float64: random cases 4.4e-7 to 6.1e-7 (bf16 halves 5.7e-6 to 9.1e-6, the portable fp32 kernel 2.9e-7 to
  3.6e-7); keys with a large common part 4.3e-7 (portable 4.7e-6); LTX-2's guided self-attention 2.7e-7 (bf16 halves 3.2e-6); Qwen-Image's first block,
  scores to 3.5e4, 5.7e-5 (bf16 halves 6.6e-4, portable 5.2e-4). Against ComfyUI on CUDA, all 16 exact-attention gates pass: the two-guide call 1.22e-4 ->
  1.27e-5, Qwen-Image call 0 1.74e-4 (bf16 halves 2.44e-4, portable 1.78e-4), LTX-2 call 0 proj_out 1.32e-5. Plain self-attention at 6144 tokens 46.6 ->
  48.4 ms (the conversions and the max-abs pass; portable 142 ms).
- **The kernel assembly, stage 2: MmaFlashAttnBwd** (the training flash-attention backward) moved into SpawnDev.ILGPU.ML.Kernels: in the 5.8.23 AOT
  build it was 24% of the remaining clang time on SpawnDev.ILGPU.ML.dll (115 of 476 s, Bones' trace). It takes `KernelAttnDims`, a public (kernel parameter types must be:
  ILGPU emits launchers into a dynamic assembly) layout twin of `BackwardKernels.AttnDims`, hidden from IntelliSense; `Kernel_LayoutTwins_MatchTheirPublicStructs`
  pins the twin's size and every field's name, type and offset (red-checked). Public API unchanged.

## 5.8.23 - 2026-11-19 (nuget.org) - browser AOT leaves the GPU kernels interpreted; LTX-2 in-place image to video; fp8 LoRA compat exact; SpawnDev.ILGPU 5.4.38

- **SpawnDev.ILGPU 5.4.38** (stable 2026-11-19; ML gate on its local.2: 7,812 / 0 / 495, zero outcome changes against the 5.4.37 gate, no kernel hit the new
  fail-loud check for unimplementable calls): accurate WebGPU / WebGL log, a WGSL short-circuit miscompile fixed, Math / MathF remaps (Log2, Cbrt, ...), and
  its ArgumentMapper rewritten without the polymorphic generic recursion that mono AOT expands to its depth cap (Bones: 94-100% of the dedup pass in it;
  a standalone repro 8,050 s -> 5 s).
- **The demo's browser AOT publish: 16.7 minutes, from 2 h 40 min** (MEASURED 2026-11-19 by Bones, this commit's code, a clean clone restoring from nuget.org,
  12 threads; the baseline 02df20f on 2026-11-16, GitHub's runner 2 h 40 min). The two single-threaded tails are gone: clang -O2 on SpawnDev.ILGPU.ML.dll's
  bitcode 3,481 s -> 386 s (the generated kernels left to the interpreter, below), and mono's aot-instances pass 1,049 s of JIT -> 10.1 s (53,952 instances,
  19.2 -> 0.19 ms each: SpawnDev.ILGPU 5.4.38's ArgumentMapper). dotnet.native.wasm 30.4 MB gzip / 18.65 MB brotli (the live build of an older commit: 31.7 /
  19.17; different commits, not a clean A/B); the interpreted SpawnDev.ILGPU.ML.Kernels assembly adds 0.63 MB gzip / 0.45 MB brotli.
- **LTX-2 in-place image to video** (`Ltx2Guide.InPlace(frameMask)`, ComfyUI's LTXVImgToVideoInplace; SpawnGen's request): a guide with 0 guide frames, only the
  denoise mask (the start picture encoded into the first latent frame at 1 - strength). MEASURED 2026-11-18 against ComfyUI (128 x 96 x 9, cfg 4, 2 steps,
  CUDA): strength 1 calls 2.9e-6 / 9.8e-7, sampled final latent 2.4e-5; strength 0.6 calls 7.9e-6 / 7.2e-6, final 8.3e-5 (`Ltx2_InPlaceI2V_MatchesComfyUi`;
  without the mask 0.66 / 0.81: red-checked). The guided gates are unchanged.
- **SpawnDev.ILGPU 5.4.37** (stable, 2026-11-18; ML gate on its local.1: 7,812 / 0 / 495, no Pass -> Fail). Its CUDA page-lock now binds the context on any thread, so:
- **Streamed block images are page-locked on CUDA** (`StreamedModelWeights.PageLockImages`, env `ML_STREAM_PAGELOCK=0` turns it off): uploads are a straight DMA.
  MEASURED 2026-11-18, LTX-2 768 x 512 x 121 two-row calls from an NVMe drive, alternating A/B, 6 calls each way: upload 5.8 -> 4.5 s a call, the call 0.5 to
  1.7 s faster (from a SATA drive the reads set the pace). Every registration is released when the weights are disposed: the read-ahead test counts them,
  red-checked (a pool that forgets them fails it).
- **The ComfyUI-compatible fp8 LoRA rounding is now exact to ComfyUI's arithmetic** (`Ltx2Transformer.ComfyCompatibleFp8Lora`). Checked against ComfyUI's
  own patched weights (SpawnGen dumps, every tensor of every fp8 block), two half-precision steps were missing from the 11-17 rule: the exponent is
  floor(half(log2 y)) (just below a power of two that reaches the next integer, so the step there is the upper binade's), and frac + u is rounded to half
  before the comparison with 1 (it matters below 2^-6). MEASURED, blocks 1 and 42 (56 tensors, CUDA): 2,830 -> 327 of 771,751,936 elements differ, every one
  a one-step tie of float32 summation order; the block-1 LoRA gate against ComfyUI's calls 3.2e-5 -> 8.0e-6 (call 0), 2.9e-5 -> 7.3e-6 (final latent).
  `Ltx2_Fp8CompatWeights_MatchComfyUiDump` now requires every differing element to be such a tie (`Ltx2Fp8Rounding.RoundsTo`: the rule gives ComfyUI's value
  for a half value within 2 steps of ours), red-checked with a wrong seed key (33.6% differ, nearly all not ties).
- **The generated GPU kernels are in their own assembly, `SpawnDev.ILGPU.ML.Kernels`, shipped inside this package** (lib/net10.0, next to
  SpawnDev.ILGPU.ML.dll; no new package dependency). A browser AOT build now leaves them to the interpreter: the package's
  `buildTransitive/SpawnDev.ILGPU.ML.targets` lists the assembly in the Wasm SDK's `_AOT_InternalForceInterpretAssemblies`. In a browser these
  methods never run as .NET code (SpawnDev.ILGPU compiles kernels from their IL, which an interpreted assembly keeps); AOT-compiling them was most of
  the cost. MEASURED 2026-11-18 (Bones, the demo's AOT publish, clang -O2 on SpawnDev.ILGPU.ML.dll.bc): kernel methods were 83% of a 58-minute
  compile (TiledAttention alone 36 minutes) and 74% of the library's machine code (33.4 of 45.0 MB). An app that runs a CPUAccelerator in the
  browser and wants these kernels compiled sets `SpawnDevMLAotKernels=true`.
  - Stage 1 moves the six self-contained generated classes: TiledAttention, TiledGemm, MmaGemm, MmaAttention, MmaFlashPrefill, Q8Gemm (namespaces
    unchanged, still internal). `DiTKernels.Activate` moved with them as `KernelMath.Activate` (same body, still not inlined). MmaKQuantGemm, MmaS8Gemm
    and MmaFlashAttnBwd follow once the public nested types they use (FusedDequantMatMul.W16, Vec4LoadMatMul.F4, BackwardKernels.AttnDims) move down.
  - Verified: the generators reproduce the moved files byte for byte (only the Activate rename differs); scoped PMT over every moved class on all
    lanes: every outcome equal to the 5.8.22 release sweep.

## 5.8.22 - 2026-11-18 (nuget.org) - exact tensor-core attention by default; LTX-2 speed; fp8 LoRA compat weights match ComfyUI; SpawnDev.ILGPU 5.4.36

- **`Ltx2Transformer.ComfyPatchedFp8WeightsAsync`**: the ComfyUI-compatible fp8 LoRA mode's patched 8-bit weights of one block, read back as F8_E4M3 bytes
  plus scale (the same device code the forward pass runs), and `Ltx2Fp8Rounding.ToE4M3`. Test `Ltx2_Fp8CompatWeights_MatchComfyUiDump` compares them with the
  weights ComfyUI stores after patching, per tensor, for every block dumped (LTX2_FP8_DUMPS). MEASURED 2026-11-18, block 1 attn1.to_q / to_k, CUDA:
  109 of 33,554,432 elements differ (3.3e-6, each by one fp8 step: the last float32 bit of B A), scales bit-equal; with a wrong seed key 33.7% differ.
- **Attention on the tensor cores at near-fp32 accuracy** (`DiTKernels.ExactTensorCoreAttention`, `Ltx2Pipeline.ExactTensorCoreAttention`,
  `Ltx2Transformer.ExactTensorCoreAttention`, `DiTKernels.DefaultExactTensorCoreAttention`; env `TRELLIS2_MMA_EXACT_ATTN=0` turns it off for every model on
  `DiTKernels`; CUDA cards with tensor cores, head width 128; **on by default wherever `PreciseActivations` is on**). With `PreciseActivations` on, attention ran the portable fp32 flash kernel, the slowest stage of an LTX-2 call. The new kernel
  (`MmaAttention.KernelExact`) keeps q, k, v and the probabilities as two bf16 values each (hi + lo), runs three tensor-core passes per product, adds the partial
  sums in fp32, and centres the keys first (the mean key is subtracted: a softmax does not see a term common to all keys, but the split would spend its bits
  on it). MEASURED 2026-11-18, RTX 4070:
  - Speed: LTX-2's video self-attention (6144 x 6144 tokens, 32 heads x 128) 140.4 -> 46.5 ms; the GPU work of a precise two-row call at 768 x 512 x 121
    34.2 -> 23.7 s. (The bf16 kernel of `PreciseActivations = false` takes 18.5 ms.)
  - One attention against a float64 reference (relative RMS): fp32 kernel 3e-7, this kernel 4e-6 to 9e-6, bf16 kernel 2e-3 to 5e-3. It is NOT fp32-exact.
    Whether it should be the default was settled by a test fixed before it ran: LTX-2 distilled clips (768 x 512 x 121) with seeds 42, 7 and 1234, mean
    |frame difference| (0..255) from the CUDA clip with the fp32 kernel: this kernel 0.0230 / 0.0075 / 0.0213 (mean 0.0173), the same exact path on OpenCL
    0.0205 / 0.0186 / 0.0221 (mean 0.0204). It moves a clip less than changing backend does, so it is the default; `PreciseActivations = false` for scale: 3.09.
    Models whose precise path it now runs: LTX-2 (transformer, text connectors), FLUX.1, Qwen-Image, Z-Image, ACE-Step (DiT, condition encoder, code LM).
  - Against ComfyUI's float32 references, with it on / with the fp32 kernel: LTX-2 final projection 5.9e-6 / 1.2e-5; LTX-2 LoRA final latent 9.3e-6 / 5.3e-6;
    FLUX.1 calls 9.9e-6, 2.0e-5 / 5.6e-6, 2.3e-5; Qwen-Image calls 2.4e-4, 1.3e-4 / 1.8e-4, 1.8e-4; Z-Image passes its gate either way.
  - Why the centring: Qwen-Image's first block has keys whose common part is 4.5 times their variation and scores up to 3.5e4. Without centring the kernel was
    4.6e-2 from float64 there and the model 1.0e-2 from ComfyUI; with it 6.6e-4 (the fp32 kernel: 5.2e-4) and 2.4e-4.
    `Ltx2_ExactAttentionKernels_MatchFloat64` holds both exact kernels to 2e-5 on four kinds of input and requires the kernel without centring to be at
    least ten times worse on keys with a common part; `QwenImage_AttentionKernels_OnRealActivations` reports the kernels on Qwen-Image's own q / k / v.

- **LTX-2 speed, measured where the time goes** (RTX 4070, 768 x 512 x 121; `Ltx2_RealSize_Benchmark` with repeated calls). A two-row model call is 44 s from a SATA
  drive: about 30 s of GPU work, 8 s of upload, 5 s waiting on reads (the reads run behind the GPU work; an earlier note here called the sampling disk-bound, which
  was wrong for this recipe). Three opt-in switches on `Ltx2Pipeline`, all off by default (the pipeline's behaviour is unchanged):
  - `PreciseActivations = false`: the transformer on the tensor cores with bf16 activations: about half the GPU work, one call 5.8e-3 (relative RMS) from the exact
    result. A two-row call 38.8 -> 20.9 s with the files on an NVMe drive (44.0 -> 39.7 s on the SATA drive, where the disk then sets the pace).
  - `HostCacheBytes`: host RAM that keeps streamed transformer / LoRA blocks between steps. The distilled clip from the SATA drive with 6 GB: 458 -> 424 s.
  - `ReadAheadBytes` (`StreamedModelWeights.ReadAheadBytes`: the one-block prefetch became a read-ahead queue with a byte budget; default one block, as before):
    with 2 GB from the SATA drive a two-row call 44.0 -> 40.6 s, the distilled clip 458 -> 439 s, bit-identical; 2.0 to 5.3 GB of host memory committed.
  - The drive matters most: the distilled clip takes 458 s with the files on the SATA drive, 240 s on the NVMe drive, 169 s there with the tensor cores too.
  - **Streamed blocks upload straight from their host image** (`GpuWeights`: a block image is already an array, so its tensors go array to device instead of
    through the stream copy's chunk buffer; desktop backends; every model on `StreamedModelWeights`). LTX-2, 16.2 GB a call: about 1 s a call less (uploads
    8.4 -> 7.5 s exact, 6.2 -> 5.1 s on the tensor cores; a two-row call from the NVMe drive 20.9 -> 19.9 s), outputs bit-identical.
  - **Block images are reused** (`StreamedModelWeights`: a pool of two buffers instead of a fresh array of the block's size per streamed load): LTX-2, another
    0.5 to 1 s a call (NVMe, tensor cores: 19.9 -> 19.3 s) and 12 gen-2 collections in a benchmark run where there were 54 to 278 in a clip. Page-locked buffers
    upload faster still on CUDA (5.8 / 3.5 s against 6.9 / 4.5 s, measured) but need a fix in SpawnDev.ILGPU first (its CUDA page-lock scope does not bind the
    device context: it fails off the thread that holds it).
  - Regression set after the read-ahead change, CUDA: LTX-2 call / sample / Gemma / LoRA, FLUX.1 (plain and fp8 scaled), Z-Image, Qwen-Image, Qwen-Image Edit 2509
    and 2511 transformer gates all pass at their usual times.

## 5.8.21 - 2026-11-17 (nuget.org) - LTX-2 19B (video with sound) against ComfyUI, on ComfyUI's own files; SpawnDev.ILGPU 5.4.36

- **SpawnDev.ILGPU 5.4.36** (Wasm buffers stay in the linear memory between dispatches). ML Wasm-lane gate on 5.4.36-local.1: 1105 / 0 / 64, no Pass -> Fail, time
  0.982x of 5.4.35; the training / backward tests 1.6-2.05x faster.
- **LTX-2 19B (audio + video) on desktop GPUs** (`Ltx2`; [Docs/video.md](Docs/video.md): ported from Hugging Face diffusers' Apache-2.0 LTX-2 code and transformers' Gemma 3; Plans/ltx-2-19b-2026-11-17.md),
  each part on ComfyUI's own inputs against SpawnGen's float32 taps, CUDA:
  - `Gemma3TextEncoder`: Gemma 3 12B from ComfyUI's text-encoder files (gemma_3_12B_it_fp4_mixed: NVFP4 + fp8 layers), streamed per layer, the token table never uploaded;
    the 49 hidden-state slots normalised into LTX-2's features: layers 1e-5, features 1.1e-5 (`Ltx2_Gemma3Encode_MatchesComfyUi`).
  - `Ltx2TextConnectors`: the text projection and the video / audio connectors (registers, split RoPE): conditioning 3.2e-5 (`Ltx2_TextConnectors_MatchComfyUi`).
  - `Ltx2Transformer`: the 48-block audio-video DiT, the guidance pair batched through each streamed block: call 0's blocks 2e-5 to 6e-5, outputs 4.6e-5 / 1.3e-5
    (`Ltx2_Transformer_Call0_MatchesComfyUi`).
  - `Ltx2AvModel`: the model call in ComfyUI's form (packed [video [128, F, H, W] | audio [8, Ta, 16]] latents, sigma, context [B, 1024, 7680], fps -> denoised
    x - sigma v) and the template's sampler (CFG on the denoised latents, Euler): the whole two-step run from ComfyUI's noise to 1.1e-4 (`Ltx2_Sample_MatchesComfyUi`).
  - `Ltx2VideoDecoder` (the checkpoint's BF16 vae.decoder: no timestep conditioning, REFLECT spatial padding): frames 9.4e-6 (`Ltx2_VideoDecode_MatchesComfyUi`).
  - `Ltx2AudioDecoder` (audio VAE decoder, causal in time, + the HiFi-GAN vocoder, 24 kHz): spectrogram 5.9e-7, waveform 3.6e-5 (`Ltx2_AudioDecode_MatchesComfyUi`).
  - `Ltx2LatentUpsampler` (ltx-2-spatial-upscaler-x2-1.0: the second pass's x2 latent upscale; ComfyUI's LTXVLatentUpsampler applies no AdaIN): 4.8e-6
    (`Ltx2_LatentUpsample_MatchesComfyUi`).
  - `Ltx2VideoEncoder` (the checkpoint's BF16 vae.encoder, for image-to-video): 4.9e-6 (`Ltx2_VideoEncode_MatchesComfyUi`).
  - **`Ltx2Pipeline.GenerateAsync`: a prompt to a clip with sound in one call** (`Ltx2Request` / `Ltx2Clip` / `Ltx2Paths`): Gemma encode, connectors, the sampler on
    the device (LTXVScheduler sigmas with CFG, or the distilled LoRA's 8 steps), video and audio decode; the stages open one after another, so one large model is on
    the device at a time. MEASURED, RTX 4070, 768 x 512 x 121 frames + 4.8 s of stereo: distilled 458 s (encode 26, sampling 419 = 52 s a step: a step
    streams 16.2 GB of checkpoint blocks and 6.7 GB of LoRA blocks, about that long to read from a SATA drive at 0.43 GB/s; video decode 12, audio 0.9); the full recipe,
    20 steps at CFG 4 with the negative prompt, 946 s (sampling 904 = 45 s a step: a two-row call is about 30 s of GPU work and 8 s of upload, the reads run behind it);
    the frames are a coherent clip of the prompt (`Ltx2_Pipeline_GeneratesClip`).
  - **Keyframe guides** (ComfyUI's LTXVAddGuide; `Ltx2Request.Keyframes` / `Ltx2Keyframe`, `Ltx2Guide` on the model call): per-frame timesteps, the guide tokens' RoPE
    boxes, ln(strength x mask) on the attention between noisy and guide tokens (`DiTKernels.BiasedAttention`, a biased flash kernel), ComfyUI's masked sampling.
    Against ComfyUI: guided calls 3.5e-6 (strength 1), 6.6e-6 (0.6), 1.7e-5 (pixel mask), 1.0e-5 (two guides); 384 x 256 x 25 call 1.0e-5; guided sampling 4.6e-5
    (`Ltx2_GuidedCall*`, `Ltx2_GuidedSample_MatchesComfyUi`). Image to video through the pipeline: the guided frame against the picture, luma correlation 0.997; 471 s.
  - `Ltx2Schedule`: ComfyUI's LTXVScheduler in float32 (worst 8.9e-7 over 37 ComfyUI schedules) and the distilled lists (`Ltx2_Schedule_MatchesComfyUi`).
  - The model call and the sampler run on the device (the latent crosses to the host once, at the end); every LTX-2 VAE / upscaler convolution splits its rows into
    bounded dispatches (`SparseKernels.MaxConvWorkPerDispatch`), bit-identical to one dispatch, so a real clip's decode has no multi-second dispatch.
  - `Ltx2Lora` + `Ltx2Transformer.AddLora` (PEFT lora_A / lora_B, e.g. the distilled LoRA 384; applied on the fly as strength (x A^T) B^T, streamed per block): on bf16 layers,
    where ComfyUI's patched weight is float32 W + B A, calls 5.5e-6 and the final latent 5.3e-6 (`Ltx2_Lora_Bf16Subset_MatchesComfyUi`). On fp8 layers ComfyUI re-rounds
    W + B A into fp8 STOCHASTICALLY (seeded, repeatable); the default here keeps W + B A exact (the LoRA's full effect): 7.4e-3 from ComfyUI on block 1 against the
    LoRA's own 2.2e-2 (`Ltx2_Lora_Fp8Subset_DistanceFromComfyUi`).
  - **`Ltx2Transformer.ComfyCompatibleFp8Lora` / `Ltx2Request.ComfyCompatibleFp8Lora` (opt-in): ComfyUI's result on fp8 layers.** The patched weight is re-rounded to
    F8_E4M3 with ComfyUI's seeded rounding, reproduced from measurements alone (`Ltx2Fp8Rounding`: MT19937 seeded with the crc32 of the tensor's key, 8-bit draws, the
    scaled weight through half precision): block 1 against ComfyUI 3.3e-5 on CUDA, 3.2e-5 on OpenCL (`Ltx2_Lora_Fp8Subset_CompatMode_MatchesComfyUi`); the device chain
    equals the host rule on every element of a 16384 x 4096 matrix (`Ltx2_Fp8CompatRounding_MatchesHostRule`). The stream is vectorized (0.23 ns a draw, 17.7x the plain
    form) and generated on the thread pool per block (`Ltx2_Fp8CompatStream_MatchesPlainFormAndUploads`). Use it to reproduce a ComfyUI render; leave it off otherwise.
  - Fixed: `Ltx2Transformer`'s input-scale scratch was smaller than the text cross-attention's k / v input, so an fp8 checkpoint WITH per-tensor scales would have
    failed in that Linear at small video sizes.
  - First run of the LTX-2 kernel tests on the browser and CPU lanes (they had only run on CUDA / OpenCL) found and fixed:
    - `SparseKernels.ConvTapsBf16Exact` threw NotSupportedException where the tiled GEMM does not run (CPU, Velocity, WebGL): the LTX-2 VAEs' convolutions now
      fall back to a plain exact kernel there (3.6e-7 against the host, the tiled kernel's figure), in row ranges like the tiled path.
    - `DiTKernels.ReferenceAttention` / `BiasedAttention` on the reference kernels with q and k / v in ONE buffer bound it twice, which WebGPU refuses
      ("Storage buffer aliasing"): a single-binding scores kernel for that case.
    - `Ltx2Kernels.ReflectTable` wrote a voxel's 27 neighbours from one thread, which WebGL's transform feedback cannot capture: one table entry a thread.
    - The vectorized stream of the ComfyUI-compatible mode returned wrong bytes in the browser: **in Blazor WebAssembly (.NET 10) `Vector128.Narrow` saturates once
      its loop is hot** (it truncates on desktop and while cold): right for 342 rounds, then FF for every word above 255. The generator masks to the low byte before
      it narrows (a marked workaround for a runtime bug; the test carries a hot-loop canary that reports the runtime's behaviour on every run). Tracked in
      [issue #3](https://github.com/LostBeard/SpawnDev.ILGPU.ML/issues/3) and [Docs/workarounds.md](Docs/workarounds.md).
    `Ltx2_Fp8CompatRounding_MatchesHostRule` passes on all seven lanes (the division and half-precision rounding on the device are exact on WebGPU, WebGL and Wasm too).
    `Trellis2_BiasedAttention_MatchesHostReference` is gated on WebGL like `Trellis2_FlashAttention` (the attention kernels need shared memory or a row of stores).
  - `Ltx2AvModel.SampleAsync` also runs batch 1 (cfg 1: the conditioned prompt only, the template's second pass).
  - Where ComfyUI differs from the reference code (found with float64 references; we follow ComfyUI): Gemma's RMSNorm scale 1 + w is formed in bf16; the DiT's q / k norms
    use epsilon 1e-5; video-to-audio attention reads the video after the audio-to-video update.
- **Fixed: the CUDA "precise activations" GEMM lost accuracy with long sums** (`DiTKernels.PreciseActivations`, MmaGemm.KernelBf16x2Dense: the parity path of FLUX.1,
  Z-Image, Qwen-Image, ACE-Step, LTX-2). It accumulated inside the tensor cores, whose fp32 accumulation truncates: the error grew linearly with K, 5.7e-4 at K 188160 (2.2e-3
  with positive data; `Ltx2_PreciseGemm_KSweep`). Each k step now runs from zero and is added to the accumulators with an ordinary fp32 add: 2.9e-6 / 1.5e-6 at K 188160,
  flat in K and below the fp32 tiled GEMM (7.5e-6). Speed: 1.73x the single-pass bf16 GEMM on [1024, 3072] x [3072, 3072] (its floor is 2 MMA passes). LTX-2 vs ComfyUI
  after: text projection 4.6e-4 -> 2.2e-6, Gemma features 1.1e-5 -> 2.3e-6, transformer output 4.6e-5 -> 1.2e-5; NVFP4 Gemma call 6.8e-6 -> 3.0e-6.
- **Fixed: SentencePiece BPE tokenization** (`SentencePieceTokenizer`, llama / mistral / gemma vocabs; found by SpawnGen wiring LTX-2). `Encode` was a greedy longest match,
  which is not what SentencePiece does: "sways" came out "▁sway" + "s" where SentencePiece gives "▁s" + "ways". Now SentencePiece's own BPE: characters, user-defined
  pieces kept whole, the highest-scoring adjacent merge first (leftmost on ties), byte fallback for what is left. New `FromSentencePieceModel` reads a `tokenizer.model` /
  ComfyUI's `spiece_model` (add_dummy_prefix, remove_extra_whitespaces and the special ids from the model). Gemma 3's prompt in LTX-2's template: all 115 ids equal
  ComfyUI's, from the spiece model and from Ollama's gemma3 GGUF vocabulary alike (`Ltx2_GemmaTokenizer_MatchesComfyUi`). Every GGUF model on a SentencePiece vocab
  now gets the ids its reference implementation produces. Byte-level BPE (qwen, llama 3, smollm) is unchanged.
- **Fixed: the tiled GEMM's gathered rows with BF16 weights.** `TiledGemm.Gemm`'s gather loop decodes F16 weights only, so BF16 weights through it were wrong
  (2.1 relative). New `TiledGemm.GemmGatherBf16` (its own kernel: `Gemm` keeps three k-loops, no WebGPU cost) behind `SparseKernels.ConvTapsBf16Exact`: 3.6e-7 vs a host
  loop (`Ltx2_ConvBf16Exact_MatchesHost`). No existing caller passed BF16 + gather.
- **`StreamedModelWeights`**: NVFP4 matrices (U8 codes + fp8 block scales + fp32 second scale; `Matrix` / `MatrixExact` decode them), ComfyUI's per-layer `comfy_quant`
  tags validated at open (float8_e4m3fn or nvfp4; an explicit `full_precision_matrix_mult: false` is refused), and `HostOnly` tensors read on demand (`ReadRowsAsync`).
- **NVFP4 weights** (`Kernels.Nvfp4`: ComfyUI's mixed fp4 checkpoints, e.g. gemma_3_12B_it_fp4_mixed): high nibble first, e2m1 codes, one fp8 e4m3 scale per 16 inputs in cuBLAS's
  swizzled 128 x 4-tile layout, x weight_scale_2; decoded EXACTLY to bf16 (e2m1 x e4m3 fits), weight_scale_2 moved to the input. Against ComfyUI's own dequantisation of a
  Gemma 3 layer (SpawnGen's dump): weights bit-exact (nvfp4 and fp8), real calls 6.8e-6 / 4.0e-6 (`Nvfp4_GemmaLayer_MatchesComfyUi`).
- **Streaming weights that do not fit the card** (`StreamedModelWeights`): `Prefetch` (on by default) reads the next streamed block while the GPU runs this one; `HostCacheBytes`
  (default 0) keeps streamed blocks' file images in host RAM between calls; `StreamSeconds` reports the time a caller waits on streaming. Qwen-Image Edit 2511 (14.6 GB streamed
  per call from a USB 3.0 drive): 52.1 s -> 44.8 s with read-ahead, 31.7 s with a warm 5.8 GB RAM tier, results identical (`QwenEdit2511_Streaming_Benchmark`).

## 5.8.20 - 2026-11-17 (nuget.org) - ACE-Step 1.5 (music) against ComfyUI; SpawnDev.ILGPU 5.4.35

- **SpawnDev.ILGPU 5.4.35.** Wasm: a disposed buffer's JS objects are released after the work queued before it finishes (was immediate: "RangeError: offset is out of
  bounds"). ML Wasm-lane gate on 5.4.35-local.1: 1101 / 0 / 62, identical to 5.4.34, time 1.003x; light precision gates on every lane green on the stable package.
- **ACE-Step 1.5** (ComfyUI's audio_ace_step_1_5_split: acestep_v1.5_turbo, qwen_0.6b_ace15, ace_1.5_vae; MIT source ace-step/ACE-Step-1.5; Plans/ace-step-1.5-2026-11-16.md),
  each part on ComfyUI's own inputs (SpawnGen's float32 CPU dumps and module taps), CUDA:
  - `OobleckDecoder`: the audio VAE's decoder, latent [64, T] at 25 fps to stereo 48 kHz (1920 samples per frame): 3.1e-6.
  - `AceStepDiT`: the 24-layer diffusion transformer (GQA 16 / 8, adaLN, cross-attention, k2 / s2 conv in / out): 1.5e-4 on a model call.
  - `AceStepConditionEncoder`: lyric encoder, timbre encoder, text projector, packed [lyrics | timbre | text]: 6.3e-6. ComfyUI runs no sliding window: both default to full
    attention (`SlidingWindow = -1`; ACE-Step's own 128 window is the test's control, 0.47 off on the lyrics).
  - Caption conditioning: Qwen3-0.6B through `Flux2TextEncoder` with ComfyUI's padding rule (keys from the first <|endoftext|> on masked): 2.1e-5; lyrics are the embedding rows.
  - `AceStepGenerator`: the whole codes-off text-to-music graph (ids, noise, silence latent -> Euler steps -> latent -> audio): latent 1.8e-4, audio 3.9e-4 on a 2-step run.
  - Codes on: `AceStepCodeLm` (the 1.7B code LM on a new `Qwen3KvDecoder`: KV cache, CFG with the negative prompt, temperature / top-p / top-k / min-p, seeded) matches
    ComfyUI teacher-forced (prompt 5.8e-5, steps <= 9.2e-7); `AceStepCodeDecoder` (FSQ + detokenizer) 1.2e-5; the whole codes-on graph latent 3.4e-4, audio 8.7e-4.
  - `AceStepPrompts`: ComfyUI's caption / lyric / LM prompts, re-encoding to its ids exactly on 6 measured runs. `OobleckEncoder` (VAE encode): posterior 3.0e-6.
  - `AceStepSilenceLatent`: ACE-Step's MIT silence_latent.pt (ComfyUI's own silence table is not shipped: a whole run on the MIT one is 1.6e-2 from ComfyUI's).
  - The Oobleck VAE runs its convolutions as implicit GEMMs (tiled GEMM, fp32 activations, hi / lo fp16 weight halves; polyphase transposed convs): 10 s of audio decodes in
    1.4 s (was 10.5 s), parity unchanged (5.3e-6).
- `Flux2.Qwen3KvDecoder`: a Qwen3 causal LM with a key / value cache for any size (exact host rotary tables); `Qwen2Tokenizer.Decode`.
- `Flux2Weights.FusedQkvSplit`: the q | k | v split of a Hugging Face Qwen3 file is recorded before the adapter fuses it, so `Flux2TextEncoder` runs any Qwen3 size (it only accepted
  Qwen3-4B's fused layout). FLUX.2, Z-Image and Qwen-Image text encoder gates unchanged.

## 5.8.19 - 2026-11-16 (nuget.org) - Qwen-Image Edit 2511 matches ComfyUI; ComfyUI's fp8mixed files; fp8 streamed weights in the browser

- **Qwen-Image Edit 2511** (ComfyUI's `qwen_image_edit_2511_fp8mixed`): `QwenImageTransformer.ReferencesAtTimestepZero` modulates the reference pictures' tokens with the
  time embedding at t = 0 (noise tokens, text and norm_out keep the call's t: ComfyUI's "index_timestep_zero", diffusers' zero_cond_t). `OpenAsync` turns it on when the file
  carries ComfyUI's `__index_timestep_zero__` marker. Against ComfyUI's calls (SpawnGen's dumps, float32 CPU): 1 picture at sigma 1 and 0.756, 2 pictures at sigma 1, worst
  CUDA 1.01e-3 / OpenCL 9.8e-4; the references at the call's t (2509's way) miss at 0.61 (`QwenEdit2511_Transformer_MatchesComfyUiCalls`).
- **ComfyUI's mixed-precision ("fp8mixed") safetensors** in `StreamedModelWeights`: per-layer `weight_scale` / `input_scale` (the same meaning as fp8_scaled's scale_weight /
  scale_input), the U8 `comfy_quant` blobs and empty `__...__` markers are not loaded as weights, `HeaderNames` lists every header name, and `_quantization_metadata` is
  checked: a layer other than float8_e4m3fn with full-precision matmul is refused, never run differently. ComfyUI's fp8mixed linear is exact f8 x scale in fp32 (its tap: 3e-7
  vs exact, 1.2e-3 vs bf16-rounded weights), which `MatrixExact` + `ActivationScale` compute. `OpenWithScalesAsync` hands the per-load adapter the scales: Qwen-Image fuses
  q | k | v only when the parts share one scale (2511's do not: they run as three GEMMs). Gate `StreamedWeights_Fp8Mixed_ScalesBlobsAndMarker` (light, every lane, in memory).
- **Fix: 8-bit streamed weights on WebGPU / WebGL / Wasm.** `StreamedModelWeights.Matrix` / `MatrixExact` called the synchronous `Synchronize()` before the first decode
  scratch allocation, which browser backends refuse; a scratch too small is now retired and freed at the next async drain (`BlockAsync`) or `Dispose`.
- **Tests run on a fresh clone** (issue #2): the large gitignored demo models and DA3 references load from models.spawndev.com (LostBeard/spawndev-ilgpu-ml-demo-models,
  the exact bytes the references were made from); `DirectOnnx_DistilGPT2_Cuda` runs for real and checks 12 greedy tokens against onnxruntime.
- `QwenImageTransformer.Probe` also reports each block's text stream, block attention outputs, norm_out and proj_out. Gate `QwenEdit2511_Stages_MatchComfyUiTaps`
  (SpawnGen's stage taps of one call): block 0 attention img 1.8e-3 / txt 1.5e-5, blocks 0 / 29 / 59 at 1.6e-4 - 6.9e-4, proj_out 4.2e-4. The 2511 calls' remaining ~1e-3 is
  float32 conditioning of block 0's image attention, not a difference in the math: a float64 rebuild from the file's weights gives ComfyUI's text output to 7.7e-7, and the
  same rebuild in float32 moves the image rows by 9.9e-4 (the image queries' softmax is that sharp).

## 5.8.18 - 2026-11-16 (nuget.org) - Qwen-Image Edit 2509, Qwen-Image and FLUX.1 Krea match ComfyUI; CLIP vision ViT-H; SpawnDev.ILGPU 5.4.34

SpawnDev.Phonemizer 1.1.2 alongside (LICENSE only).

- **SpawnDev.ILGPU 5.4.34.** WebGPU / WebGL MathF.Sin / Cos / Tan are now accurate at large arguments (Cody-Waite reduction; 5.4.33's D3D native functions were 2.7e-4 off at
  |x| = 2000), a double narrowed to Half / bf16 / FP8 rounds once, and the CPU accelerator launches faster. Gate `QwenEdit_InKernelRope_MatchesHostTables` (light, every lane):
  the in-kernel rotary embedding vs host tables at positions to 600, under 2e-5 (5.4.33: 3.8e-5 on WebGPU / WebGL). Full ML sweep on 5.4.34-local.2: 7748 / 0 / 482, every
  lane 0.94 - 0.97x the time of 5.4.33's.

- **Qwen-Image Edit 2509 (ComfyUI's TextEncodeQwenImageEditPlus), checked against ComfyUI** (SpawnGen's dumps and module taps; Plans/qwen-image-edit-2509-2026-11-15.md):
  - `QwenVisionEncoder`: Qwen2.5-VL-7B's vision tower from `qwen_2.5_vl_7b_fp8_scaled` (`Flux2Weights.LoadVisionAsync`; 8-bit matrices exact): window attention, 2D rope, 2 x 2
    merger. CUDA 6.1e-5 / OpenCL 2.5e-5 (`QwenEdit_VisionTower_MatchesComfyUi`); several pictures in one call give ComfyUI's per-picture rows.
  - `Flux2TextEncoder.Encode(ids, real, pictures)`: picture rows spliced between vision_start / vision_end, M-RoPE (transformers' `get_rope_index`). 1 picture 1.5e-4, 2 pictures
    3.1e-4 on CUDA (`QwenEdit_TextEncoderWithPictures_MatchesComfyUi`; a 1 x N strip control 0.10 - 0.38).
  - `QwenImageTransformer.OpenAsync(.., references, ..)`: reference latents, packed as ComfyUI does (`Flux1Kernels.PatchifyWrap`: odd sides wrapped). `Ids` follows ComfyUI's
    layout (text after the noise latent; reference k on frame k; odd grids centred -(n/2)..), exactly ComfyUI's pe_embedder input; `diffusers: true` gives diffusers'. Calls:
    1 picture 3.2e-4 / 1.9e-4, 2 pictures 3.0e-4 / 3.3e-4 (`QwenEdit_Transformer_MatchesComfyUiCalls`; diffusers' layout 0.41). `UsePositionIds` for custom layouts.
  - Rotary from host cos / sin tables (`SkinTokensKernels.AxesRopeTables` / `RopeTables`), also the text-only path.
- **CLIP vision ViT-H** (`ClipVisionEncoder`, ComfyUI's `clip_vision_h.safetensors`, for Wan 2.1 i2v): penultimate_hidden_states 4.5e-5, image_embeds 2.2e-6 vs ComfyUI's
  CLIPVisionEncode (`ClipVisionH_MatchesComfyUi`). `SparseKernels.PreciseActivations`: fp16-weight linears in fp32 on CUDA (no fp16 rounding of the activations).
- **`Flux2TextEncoder` per-call length** (SpawnGen: ComfyUI encodes any length): `maxTokens` at construction, each `Encode` computes `ids.Length` rows; unpadded = padded bit for bit.

- **Min-p and the presence penalty** (`GenerationConfig.MinP`, `PresencePenalty`, strategy `"sample"`: ComfyUI's TextGenerate sampling mode, requested by SpawnGen), on the GGUF batch
  decoder: min-p after top-k and the nucleus (Hugging Face's order: the tokens with logit >= max + T ln(min_p) stay, the best always), on the host sampler and in both device draw
  paths (the candidates and the exact whole-row path); the presence penalty subtracted once per distinct token of the repetition window, after the repetition penalty. Gate
  `GgufBatchDecoder_MinPAndPresence_MatchHostSampler`: device draws equal the host sampler 64 / 64 in six cases on CUDA, OpenCL, WebGPU and Wasm (each case changes 47 to 64
  draws). The session engine refuses them (NotSupportedException) instead of ignoring them. Min-p takes [0, 1] like ComfyUI's widget and Hugging Face's MinPLogitsWarper
  (1 = only the best token and its ties; SpawnGen hit "[0, 1)" at 1): the floor is clamped to the best logit on every path, and both device draw entry points share one argument
  check. Two more gate cases, min-p 1 at T 2, equal greedy on all 64 rows (red with the old "[0, 1)" check).
- **Fix: the automatic Q8_0 load trusted the browser backends' memory estimate** (WebGL reports a fixed 256 MB): it now decides only on CUDA and OpenCL, which report their real
  memory; elsewhere 16-bit matrices load as stored unless Q8 is asked for.

- **SpawnDev.ILGPU 5.4.33.** A float -> BFloat16 -> float round trip inside a kernel now rounds on every GPU backend (5.4.32 kept the float, so `v - bf16(v)` came out zero).
  Gate `Bf16HiLo_SplitsFp16Exactly` (light, every lane): `WanComfyFormat.ToBf16HiLo` (fp16 -> bf16 hi + bf16 lo, how `StreamedModelWeights` keeps an fp16 bias exactly) bit for bit
  against the host; red on 5.4.32's five GPU backends. Full ML sweep on it: no outcome changes against 5.8.17, and Half / BF16 tests A/B'd against 5.4.32 run no slower.
- **SpawnDev.ILGPU 5.4.32.** Its float -> Half conversions round on every backend (5.4.31 left them unrounded in registers on Wasm and WebGL; OpenCL in some kernel shapes), its
  OpenCL division and sqrt are correctly rounded, and the Wasm backend emits structured control flow. Gate `Sd_HiLoSplit_RoundsOnEveryBackend` (light, every lane): the VAE loader's
  fp32 -> (hi, lo) fp16 split bit for bit against the host's IEEE halves, normal and subnormal lo halves and the conv-weight permutation; red on 5.4.31 Wasm and WebGL (every lo zero).
- **fp32 VAEs keep their fp32 precision** (`SdWeights.KeepLowHalves`: every fp32 VAE file the SD-family loaders read; found against ComfyUI's FLUX.1 ae dumps). Weights were held as
  fp16, which put a few latent cells of ComfyUI's encode 5e-3 off. An fp32 weight is now stored as fp16 hi + fp16 lo (lo = fp16(v - hi)) and each convolution runs a second pass on
  the low halves; the GroupNorm parameters stay fp32. MEASURED against ComfyUI (CUDA): FLUX.1 ae encode 2.8e-4 / 2.0e-5 / 8.0e-5 (was up to 5e-3), decode 9.6e-7; FLUX.2 VAE encode
  5.3e-5, decode 5.0e-6. fp16 / bf16 VAE files are unchanged (no low halves).

- **fp32-class activations on CUDA's tensor cores** (`DiTKernels.PreciseActivations`; found by SpawnGen: the same Z-Image calls matched ComfyUI to 1.9e-5 on an RX 590 and 5.6e-3
  on CUDA). The tensor-core GEMM rounded every activation to bf16. The new `MmaGemm.KernelBf16x2Dense` stages each activation as bf16 hi + bf16 lo and runs both MMA passes into
  the same fp32 accumulators (the bf16 weights are exact), and attention takes the fp32 flash kernel. MEASURED against ComfyUI's fp32 dumps (RTX 4070): FLUX.1 4.7e-3 -> 3.3e-5,
  Z-Image 5.6e-3 -> 3.2e-5, Qwen-Image 4.3e-2 -> 2.4e-4; warm call times unchanged at 256 px. ON by default in `Flux1Transformer`, `ZImageTransformer`, `QwenImageTransformer`;
  opt-in on `Flux2TextEncoder` (FLUX.2's reference is bf16) and anywhere else (env ML_PRECISE_ACT=1 for A/B runs). Other backends compute in fp32 already.
- **The text encoders' precision on CUDA**: `UmT5Encoder.PreciseActivations` (T5-v1.1-XXL's outlier activations suffer most: FLUX.1's T5 against ComfyUI 6.1e-3 -> 3.2e-4 on the
  prompt rows) and `SdTextEncoder.ExactActivations` (CLIP-L pooled 3.3e-4 -> 1.34e-6), both off by default (the Wan / LTX / SD gates were measured on the bf16 path).
  ComfyUI's 8-bit scaled text-encoder matrices run exact in `Flux2TextEncoder` (`Flux2Weights.MatrixExact` + `ActivationScale`: the unscaled decode, the input times the scale):
  Qwen-Image's encoder 3.1e-3 -> 4.5e-5.
- **FLUX.1's split templates** (standalone `flux1-*-fp8_scaled` / bf16 transformer, `t5xxl_fp8_e4m3fn_scaled` or fp16, `clip_l`): gates against SpawnGen's dumps of ComfyUI's Krea graph
  (`Flux1Split_*`); with no FluxGuidance node ComfyUI passes guidance 3.5. Standalone clip_l: 1.34e-6. The fp8_scaled T5 runs exact with `UmT5Encoder.PreciseActivations` (the
  8-bit values unscaled, each scale applied to the input, or to its part's output columns in the fused q | k | v): 2.25e-4 on the prompt rows (folded into bf16: 4.1e-3). The Krea
  fp8_scaled transformer holds its F16 biases exactly as bf16 hi + lo (`StreamedModelWeights`), which needs SpawnDev.ILGPU 5.4.33: before it, a float -> BFloat16 -> float round trip
  in GPU kernels did not round (found here: lo all zero on CUDA / OpenCL / WebGPU / WebGL / Wasm; reported, fixed in 5.4.33) and the model was 1.3e-3 / 2.6e-3 from ComfyUI.
  MEASURED on 5.4.33 (RTX 4070) against ComfyUI's calls: CUDA 2.50e-5 / 4.81e-5, OpenCL 2.27e-6 / 2.77e-5 (`Flux1Split_Fp8ScaledTransformer_MatchesComfyUiCalls`); one hooked
  Linear CUDA 8.25e-6, OpenCL 8.55e-7, the host reference 1.49e-7 (`Flux1Split_ScaledLinear_MatchesComfyUiLayer`).
- **Qwen-Image from ComfyUI's files** (Docs/flux1.md): `QwenImageTransformer` (20B, ported from diffusers' `QwenImageTransformer2DModel`, Apache-2.0; `qwen_image_fp8_e4m3fn`, blocks
  streamed past the budget; per-call text length), the Qwen2.5-VL-7B text encoder through `Flux2TextEncoder` (now sized from its weights: biases, no q / k norms, unfused 8-bit
  q / k / v, final norm; ComfyUI's fp8_scaled file kept 8-bit and decoded exact with the scale moved to the input; the vision tower is not read), and the Wan 2.1 VAE
  (`WanVae` detects it: 16 channels, 8x, flat block list; `WanComfyFormat.AdaptVaeAsync` takes bf16 files and sets the 16-channel constants). MEASURED against ComfyUI: the two
  cfg calls 2.4e-4 / 2.9e-4 (timestep = sigma, output x - sigma v), VAE encode 1.75e-4 (LATENT is raw) and decode 5.0e-5, text ids identical to ComfyUI's, ComfyUI's
  whole 2-step cfg-4 run rebuilt on these blocks lands on its final LATENT at 5.5e-5 (the transformer works in the normalised latent: raw = model * std + mean).
- **Per-call caption / text length**: `ZImageTransformer.ForwardAsync(..., captionTokens)` and `QwenImageTransformer.ForwardAsync(..., textTokens)` (open for the maximum): a prompt and
  its negative under cfg share one open transformer (requested by SpawnGen). Gated: a call of another length between two equal calls leaves the second identical to the first.
- **ComfyUI's fp8_scaled files in `StreamedModelWeights`** (FLUX.1's `flux1-dev-fp8_scaled` style): `scale_weight` becomes each 8-bit matrix's decode scale (it was ignored: every
  matrix decoded at scale 1), `scale_input` and the `scaled_fp8` marker are skipped, and a scaled file with an unscaled 8-bit matrix is refused. No ComfyUI dump of such a file yet.
- **Generate Text on 8 GB cards**: `GgufBatchDecoder.Float16MatrixLoad` converts 16-bit matrices to Q8_0 as they stream in, automatically past 75% of the device's memory
  (ComfyUI's `qwen_3_4b.safetensors` is 8.05 GB of bf16). Against ComfyUI's greedy tokens: 13 of 23 with thinking off, 159 of 159 with thinking on (bf16: 23 / 23, 159 / 159).

- **FLUX.1 dev from ComfyUI's files** (`Flux1Weights`, `Flux1Transformer`, Docs/flux1.md; requested by SpawnGen): the 12B transformer from the all-in-one
  `flux1-dev-fp8.safetensors` (8-bit floats, no scales), its blocks streamed from the file past a residency budget (`StreamedModelWeights`, generic: 8-bit
  matrices stay 8-bit on the device and are decoded just before their GEMM). MEASURED against ComfyUI's own model calls (SpawnGen's dumps, fp32 CPU): 4.71e-3 and
  5.34e-3 relRMS on the denoised estimate (ComfyUI's call: timestep = sigma, output x - sigma * v); guidance 1 instead of 3.5 misses by 0.116 (control). The T5-XXL
  and CLIP-L inside the same file load through `UmT5Encoder` (prefix + 8-bit embedding rows) and `SdTextEncoder.PooledAsync`: T5 6.13e-3 on the prompt rows, CLIP-L
  pooled 3.33e-4.
- **Fix: the T5 / umT5 tokenizer gave an empty prompt a stray space piece** (`UnigramTokenizer.Encode`): "" encoded as [3, 1] where the reference tokenizer's
  whitespace split gives the end token alone [1]; trailing spaces also added a piece. ComfyUI's empty-prompt T5 conditioning was 1.46 relRMS off on its real row,
  now 1.26e-3. Prompts that were cleaned first (Wan, LTX: `CleanWhitespace` strips) are unchanged. Gate `Flux1_T5Tokenizer_EmptyAndEdgeSpaces`.
- **Z-Image Turbo from ComfyUI's files** (`ZImageTransformer`, ported from diffusers' `ZImageTransformer2DModel`, Apache-2.0): `z_image_turbo_bf16.safetensors`,
  blocks streamed past the budget. MEASURED against ComfyUI's model calls: 5.62e-3 and 3.56e-3 with model time 1 - sigma and output x + sigma * out; the other three
  conventions miss by 1.46 to 2.85 and the gate asserts they lose. Its text encoder is `qwen_3_4b.safetensors` through `Flux2TextEncoder`, now with a chosen layer
  count and taps (Z-Image reads the state after layer 35; FLUX.2 keeps 9 / 18 / 27) and `Qwen2Tokenizer.ChatPromptNoThinking`: 3.84e-3 / 3.86e-3 against ComfyUI's
  conditioning, the state after layer 34 misses by 0.19.
- **ComfyUI's Generate Text on its own text-encoder files** (`SafeTensorsGguf.FromHfQwen3Async`): a Hugging Face Qwen3 safetensors file seen as a GGUF model over
  the same bytes, so the GGUF batch decoder runs `qwen_3_4b.safetensors` with no conversion or copy (the batch decoder now also reads F16 / BF16 norm vectors).
  MEASURED against SpawnGen's black-box token ids of ComfyUI's greedy run: prompt ids identical, generated tokens identical (23 of 23 then the end of the turn
  with thinking off; 159 of 159 with thinking on). Gate `TextGenerate_ComfyQwen3_MatchesComfyUiTokens`.

## 5.8.17 - 2026-11-14 (nuget.org) - ComfyUI's Wan 2.2 / FLUX.2 / FLUX.1 files load as they are; the VAE decodes right on AMD OpenCL

- **Fix: CUDA graph replays could read an input the caller had not finished writing.** `CudaGraphCapture.ReplayAsync` copied the new inputs on its own stream while
  the caller's preprocessing wrote them on the default stream, with nothing ordering the two. Found by the 5.8.17 sweep: `Pipeline_YOLOv8_GraphCapture_MatchesDirect`
  saw replayed detections drift run to run (car 0.7725 direct, 0.7685 to 0.7734 replayed); it failed 10 of 10 times alone, also on the 5.8.16 code (a latent race).
  The replay now drains the default stream before the copies: 3 of 3 green, the CUDA capture gates 15 passed / 0 failed.

- **Fix: the VAE's upsampling went wrong on AMD OpenCL at sizes that are not powers of two** (found by SpawnGen on an RX 590 with the FLUX.2 VAE at 192 x 256:
  0.27 relRMS from ComfyUI's picture). The nearest-upsample neighbour table (`SdKernels.BuildTable`, every native VAE and the SD UNet's resizes) divided
  `(float)inH / outH` on the device; OpenCL allows fp32 division 2.5 ulp of error and the RX 590 returned 24 / 48 = 0.49999997, so `floor(2 * scale)` = 0 and
  13,110 of 27,648 entries pointed at the wrong pixel. Power-of-two sizes divide exactly, which is why 512 px pictures never showed it. The scale is now divided on
  the host and only multiplied on the device, as torch does. Found by comparing per-stage decoder taps from the RX 590 with CUDA's (first divergence: the first
  upsample). New light gate `Sd_UpsampleTable_NonPowerOfTwo_MatchesHost` (every backend); NOT red on this machine's GPUs (NVIDIA and WebGPU happen to divide these
  quotients so that the floor lands right), red on the RX 590. SpawnDev.ILGPU 5.4.32 also builds OpenCL programs with correctly rounded division (Data).
- **Fix: the native VAE on the CPU accelerator**: GroupNorm launched 256-thread groups, the CPU accelerator allows 64 ("Invalid group dimensions"). The group is now
  the largest power of two the accelerator allows (256 on every GPU: unchanged results). Gate `Flux2_ComfyVae_DecodesOnCpuAccelerator`: ComfyUI's latent decodes to
  1.1e-4 of ComfyUI's picture on the CPU accelerator.
- **FLUX.1's autoencoder** (ComfyUI's `ae.safetensors`, shared by the FLUX.1, Z-Image, HiDream and Lumina templates) loads through `SdVae.LoadAsync`: the quant
  convolutions are optional (it has none), 16 latent channels. MEASURED against ComfyUI's own VAE Encode / Decode (SpawnGen's dumps): encode 5e-4 to 5e-3, decode
  7.7e-5 relRMS; ComfyUI's LATENT holds the RAW latent [16, H/8, W/8] (the scaled / shifted reading is 0.64 off). Gates `Flux1_ComfyAe_RoundTrip` (36.1 dB),
  `Flux1_ComfyAe_MatchesComfyUi`.

- **FLUX.2 klein: ComfyUI's files load as they are** (the split Load Diffusion Model / Load CLIP / Load VAE graph of ComfyUI's FLUX.2 templates; requested by SpawnGen;
  read from the files' headers and measured outputs only). Docs/flux2.md "ComfyUI's files".
  - **VAE** `flux2-vae.safetensors`, either naming (Comfy-Org/flux2-klein: Black Forest Labs' names, Comfy-Org/flux2-dev: diffusers names; the same fp32 weights) on the native
    LDM VAE: `SdVae.LoadAsync` gains BFL's `encoder.quant_conv` / `decoder.post_quant_conv` names; `Flux2VaeNorm.FromSafeTensorsAsync` reads the batch-norm statistics from
    the file (`Flux2VaeNorm.BatchNormEps` = 1e-4, which the file does not carry). Native decode vs our ONNX decoder on the same weights 4.5e-6.
  - **ComfyUI's LATENT layout** `[128, H/16, W/16]` (patchified 2 x 2 AND batch-normalised: the tokens transposed), MEASURED against ComfyUI's own VAE Encode / Decode:
    new `Flux2Kernels.VaeToLatent` / `LatentToVae` / `LatentToTokens` / `TokensToLatent`; encode 5.8e-4, decode 1.1e-4 from ComfyUI.
  - **Transformer** `flux-2-klein-4b.safetensors` (bf16; 149 tensors bit-identical to our export) and black-forest-labs' `flux-2-klein-4b-fp8.safetensors` (8-bit floats,
    one scale per matrix) through `Flux2Weights.LoadAsync` (`Flux2ComfyFormat`: names, the final modulation's halves exchanged). The 8-bit matrices stay 8-bit on the
    device (4.24 GB) and are decoded into the dequantisation scratch just before each GEMM. Whole pipeline on them: 24.4 dB from the reference picture (bf16 29.3, our 8-bit
    blocks 29.2: the format errs 2.7% per matrix).
  - **Text encoder** `qwen_3_4b.safetensors` (Hugging Face Qwen3-4B names): only the 27 layers the pipeline uses are read, q / k / v and gate / up fused at load; 217 tensors
    bit-identical to our export, 6.23 GB on the device. `GpuWeights` gains an internal zero-copy rename.
  - Gates (CUDA, HeavyModel): `Flux2_ComfyVae_*` (3), `Flux2_ComfyTransformer_*` (3), `Flux2_ComfyTextEncoder_AsOurExport`; red-checked (quant-conv names, dy / dx,
    the halves exchange, the q / k / v order each fail their gate).

- **On SpawnDev.ILGPU 5.4.31** (5.4.30 and 5.4.31: two silent wrong-result fixes. Unsigned division by a constant power of two was emitted as a signed
  shift on every compiled backend; ML's IL has no such division (one `div.un` in the whole assembly, by a variable). On OpenCL, signed `+ - * <<` were
  undefined on overflow in the generated C; ML has one kernel that overflows by design: the int8 Q6_K unpack `Q6S8` (`(v | 0x80808080) - 0x20202020`,
  a per-byte subtract that crosses INT_MIN), which is now defined wrap-around on OpenCL instead of relying on the compiler. CUDA: division and remainder
  by a constant power of two are shifts now.)
- **Wan: ComfyUI's repackaged VAE file loads as it is** (Comfy-Org/Wan_2.2_ComfyUI_Repackaged `split_files/vae/wan2.2_vae.safetensors`, Apache-2.0):
  `Wan22Pipeline.LoadWeightsAsync` recognises ComfyUI's layout and rewrites it into ours on the device (`WanComfyFormat`): torch's [co, ci, k...] convolutions
  permuted to the gather layout [co, taps, ci], the fp16 RMS-norm gammas to fp32, the reference's latent mean / std added. Read from the file's header only.
  New gate `Wan_ComfyVae_LoadsAsOurExport` (CUDA, OpenCL): every fp16 tensor bit-identical to our export, the gammas within fp16 rounding, the latent constants
  exact. **The DiT too** (`split_files/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors`): q / k / v fused as our export fuses them, fp16 -> bf16 (the reference
  runs bf16) one tensor at a time with its fp16 buffer freed after a device wait (peak: the fp16 model plus one tensor; the 10 GB file fits a 12 GB card), the
  modulation / patch-embedding reshapes. Gate `Wan_ComfyDit_LoadsAsOurExport` (CUDA, OpenCL; our bf16 export read from disk tensor by tensor): every value
  bit-identical or one bf16 step away. ComfyUI's fp16 was rounded from the reference's fp32 master (ours fp32 -> bf16 directly), so fp32 -> fp16 -> bf16 can
  land one step off (found by the first strict version of the gate: bits BC73 vs BC74). The umT5 (Hugging Face T5 names, an fp8-scaled variant) follows.
  `GpuWeights` gains internal load-time setters (the displaced buffer is returned, disposed by the caller after the device is idle). Both gates HeavyModel.
- **Wan: ComfyUI's umT5 text encoder files load as they are** (`split_files/text_encoders/umt5_xxl_fp16.safetensors` and
  `umt5_xxl_fp8_e4m3fn_scaled.safetensors`): `UmT5Encoder.CreateAsync` recognises the Hugging Face T5 names (`shared.weight`, `encoder.block.N.layer...`) and
  rewrites each layer into ours as it streams (`WanComfyFormat.AdaptT5Async`: q / k / v fused, `wi_0` / `wi_1` / `wo` -> gate / fc1 / fc2, everything bf16), so
  the encoder still holds one layer on the device. The embedding rows are read from the file at fp16 precision. With the VAE and the DiT above, all three files
  of ComfyUI's Wan 2.2 5B template now load without a separate export. Read from the files' headers only.
  - **`F8_E4M3` tensors** (ComfyUI's "scaled fp8": 8-bit floats with one fp32 `scale_weight` per matrix): `GpuWeights` loads the dtype (`IsF8`, `F8Words`),
    `WanComfyFormat.DecodeF8E4M3` decodes value * scale to bf16 on the device. Gate `Wan_F8E4M3_Decode_AllBytes_Exact` (every backend): all 256 bytes at each
    word position times 4 scales, bit-exact against an independent host decode; red-checked on all 7 backends (exponent bias off by one).
  - **Measured** (RTX 4070, CUDA and OpenCL, the reference's three prompts; gates `Wan_ComfyUmT5_*`, HeavyModel):
    fp16 file: 5,680,910,336 values (24 layers, final norm, the whole embedding table) against our bf16 export: 93.74% bit-identical, 6.257% one bf16 step away
    (ComfyUI's fp16 was rounded from a wider master, so fp16 -> bf16 double-rounds 1 value in 16), 100,387 below fp16's normal range. Context against the
    reference as it runs 2.3e-2 to 3.2e-2 (our own export: 2.1e-2 to 2.8e-2).
    fp8 scaled file: every matrix 2.64e-2 to 2.70e-2 relative RMS from the fp16 file's (the 8-bit float's own rounding; the bf16 rounding of value * scale adds
    0.2% to that in quadrature), the norms and bias tables bit-identical; context 6.0e-2 to 7.4e-2 against the reference. For scale, our 8-bit block export
    (`umt5_xxl_enc_q8`, 6.4 GB) is 2.6e-2 to 3.4e-2: the hosted q8 file is the more accurate 8-bit encoder.
    Red-checked: a scale paired with the wrong matrix (relRMS 0.90) and q / k / v fused in the wrong order both fail their gates.
- **Wan: the tokenizer comes from ComfyUI's umT5 file too**, so a ComfyUI models folder is all the pipeline needs (no google/umt5-xxl download):
  `Wan22Pipeline.LoadTokenizerAsync` accepts a `.safetensors` file and reads the SentencePiece model ComfyUI stores in it (the U8 tensor `spiece_model`,
  4.5 MB, read by offset), through the new `UnigramTokenizer.FromSentencePieceModel` (a `ModelProto` reader: pieces, scores, unk / eos ids; the 300 T5
  sentinels google's tokenizer.json appends are appended the same way). New `Wan22Paths.ComfyUI(modelsFolder)`: `diffusion_models/`, `vae/`, `text_encoders/`
  with ComfyUI's file names, the tokenizer read from the text encoder file. `UnigramTokenizer.Score(id)` is public. Gate
  `Wan_Tokenizer_ComfySpiece_MatchesTokenizerJson` (both ComfyUI umT5 files): all 256,300 pieces and their scores bit-identical to tokenizer.json's, the
  reference's three prompts give the reference's ids, edge cases (space runs, emoji, sentinels, Chinese, accents) give tokenizer.json's ids.

## 5.8.16 - 2026-11-12 (nuget.org) - Wan VAE attention 15x on AMD OpenCL; Wan building blocks public

- **On SpawnDev.ILGPU 5.4.29** (a CUDA miscompile: a chained narrowing conversion such as `(byte)(int)f` folded into one saturating float-to-8-bit convert;
  ML's kernels have none: every float-to-byte conversion clamps first).

- **Wan: the building blocks are public** (for a caller running its own graph, e.g. SpawnGen's ComfyUI-style split Wan graph; the pipeline now calls exactly these,
  so the Wan parity gates cover them): `Wan22Pipeline.LoadWeightsAsync(accelerator, source, repo, file)` (the DiT / VAE weights from any `IModelSource`, as the
  pipeline loads them), `Wan22Pipeline.LoadTokenizerAsync` + `Wan22Pipeline.TokenizePrompt` (the exact ids the pipeline feeds `UmT5Encoder`: cleaned, `</s>`,
  at most 512, no padding) and `WanVae.GetLatentNormalizationAsync()` (the 48 latent means and stds: the DiT and VAE work in `(z - mean) / std`, ComfyUI's
  LATENT holds the raw `z * std + mean`). Docs/video.md: The building blocks. Checked by SpawnGen against ComfyUI's own Wan 2.2 VAE (CPU fp32, 256x160 picture,
  raw units via this normalisation): encode relRMS 1.9e-4 (max |diff| 6.6e-4), decode back mean |diff| 0.0026.
- **Wan VAE: the spatial attention runs on the register-blocked GEMM** (`WanKernels.AttentionGemm`, env WAN_ATTN_GEMM=0 is the A/B): q, k^T, v packed dense, then
  scores = q k^T and o = scores v on `MatMulKernel`, with a softmax of one 256-thread group per row. The per-element kernels streamed two 1,024-float rows from
  global memory for EVERY score. MEASURED (1280x704 x9 Turbo, warm, per latent frame): AMD RX 590 on OpenCL (SpawnGen) 12.1-12.8 s -> 0.75-0.82 s (~15x),
  its decode 167.5 -> 132.4 s and the whole clip 260 -> 225 s; RTX 4070 CUDA 1,001 -> 256 ms (3.9x); NVIDIA OpenCL 321 -> 368 ms (its caches hid the old
  kernel; the decode total 23 -> 24 s, noise).
  Same results: the Wan parity gates on CUDA and OpenCL (decoder middle 1.6e-4, encoder middle 1.1e-4 to the reference, pipeline unchanged). The tiled decode
  costs 1.8x the untiled one here (the overlap's convolution area), not more.
- `WanRequest.Trace` / `WanVae.Trace` also times every VAE convolution ("[Wan] vae conv NAME rows x cin->cout xTAPS: ms, GFLOPS", device-synced on the desktop
  backends). MEASURED (RTX 4070 OpenCL, 1280x704 x9): 212 convolutions, 17.6 s of the ~24 s decode, the large 3x3x3 ones at 8.9-9.1 TFLOPS.
- VideoGen.Console: `--trace` (the VAE stage times).

## 5.8.15 - 2026-11-12 (nuget.org) - short prompts: first token 2.7x (default) / 2.2x (int8) faster on CUDA

- **On SpawnDev.ILGPU 5.4.28.** Its fixes that ML needs: the delegate-specialization launcher cache was keyed by the accelerator's hash code, so a new
  accelerator could get a disposed one's launcher (ML's 5.8.15 sweep on 5.4.27 failed `Vad_Reset_ReproducesTheStreamExactly` with "this WebGPU accelerator
  has been disposed", in suite order only); and WebGPU read an in-kernel `view.Length` too large for a host sub-view not on a 256-byte boundary (ML's
  TurboQuant sign flip and face letterbox use the length as data; new gates `TurboQuant_SignFlip_UnalignedSignsSubView`, `FaceStages_Letterbox_UnalignedBlobSubView`,
  red on WebGPU with 5.4.27).

- **FIX: Wan's default repo paths named a text encoder the models host does not serve.** `Wan22Paths.InRepo()` defaulted to `umt5_xxl_enc_bf16.safetensors`;
  models.spawndev.com serves only the 8-bit umT5 (the 11.4 GB bf16 file is not hosted, by design), so a default repo load failed at the text encoder (404; SpawnGen
  found it). The default is now `umt5_xxl_enc_q8.safetensors`, as `LtxPaths.InRepo` already does. No quality cost: the 8-bit umT5 is 2.6e-2 to 3.4e-2 from the bf16
  reference against the bf16 port's 2.3e-2, the reference itself 2.2e-2 to 2.8e-2 from exact math (`Wan_UmT5_Quantized_MatchesReference`). `Wan22Paths.InFolder`
  keeps the bf16 file (local exports). New gate `ModelsHost_RepoDefaultFiles_AreServed`: every file Wan's and LTX's default repo paths name must be served (byte 0
  by Range request).

- **Time to first token: the batch decoder hands out a completed token read before it queues the next step** (`GgufBatchDecoder`'s device-draw loop;
  env GGUF_HANDOUT_FIRST=0 is the A/B). The loop queued decode step P + 1 and only then awaited step P's tokens, to keep the device one step ahead. On the
  desktop backends the read is synchronous (the read IS the wait), so every token waited for the next step's encode and run, the FIRST token included:
  the time to first text paid a whole uncaptured decode step (nsys, RTX 4070, qwen3:1.7b, 29-token prompt: ~3.6 ms of a 12.5 ms start). A read that has
  already completed is now handed out first; an asynchronous read still in flight (WebGPU) keeps the overlap. The device draws are keyed by (seed,
  sequence, position), so no token changes. Gates (CUDA): greedy vs generator (qwen and other architectures), device draws and top-k vs the host sampler,
  prefix reuse, the pipeline's batch engine, the int8 bit-identity: green. MEASURED (interleaved x3, prompt tokens / time to first text): 29-token prompt
  default 1,878 -> 2,551 tok/s (+36%), int8 opt-in 2,253 -> 3,319 (+40%; Ollama's own prompt_eval timer: ~3.4k); 1,830-token prompt +1.8-2.7%. Decode
  reads 0.3-0.7% lower: the first step's time moved from the first-text time into the decode window (total time unchanged).

- **Short prompts: 32-row A tiles for the tensor-core GEMMs** (prompts of at most 64 tokens; new `MmaS8Gemm.S8Q4KDirectM32` / `S8Q4KDirectSwiGLUM32` /
  `S8Q4KM32` / `S8Q6KM32`, `MmaKQuantGemm.Q4KV2M32SplitK` / `Q6KV2M32SplitK`, `MmaGemm.KernelF16PackedV6M32SplitK`; env GGUF_S8_M32_MAX, GGUF_KQ_M32_MAX,
  GGUF_F16_M32_MAX (rows; 0 = off) are the A/Bs). The GEMMs tiled the prompt's rows by 128, so a 29-token prompt spent 4.4x the needed MMAs on padding
  rows: nsys (RTX 4070, qwen3:1.7b Q4_K_M) had Ollama's mmq at ~20 us a GEMM, ours 64-140 us. ggml sizes its token tile to the batch; these kernels use
  32 rows (8 warps of 32 x 16, or 4 of 32 x 32 for F16), the same staging, scales and epilogues, and split K on top when the grid is still small.
  Correctness: the K-quant M32 kernel is bit-identical to V1 at every oracle shape (forced on, several row tiles included); `Gemm_Int8Act_MatchesGgmlQ8_1Scheme`
  gained 29 / 47 / 64-row shapes (3.6e-8 to 1.0e-7 to the scheme) and a check of the fused SwiGLU kernel against silu(g) u of the plain GEMM (worst 1.8e-7);
  `Gemm_F16_MmaSplit_MatchesFp32` asserts the M32 route (worst 1.8-4.6e-7 of sum |x w|); the decoder bit-identity and greedy gates green. MEASURED
  (29-token prefill, interleaved x3): default 1,284 -> 1,890 tok/s (+47%), int8 opt-in 1,892 -> 2,320 (+23%); long prompts and decode unchanged.

- **Short prompts: split-K on the default path's K-quant tensor-core GEMMs too, and on the int8 opt-in's unpacked Q4_K / Q6_K GEMMs**
  (new `MmaKQuantGemm.Q4KV2SplitK` / `Q6KV2SplitK`, env GGUF_KQ_SPLITK=0 is the A/B; `MmaS8Gemm.S8Q4K` / `S8Q6K` gain kSplit). The split size is now
  floor(SMs / tiles), so the split grid is one wave (a grid of more than half the SMs does not split): ceil(SMs / tiles) put 16 tiles x 3 = 48 blocks on
  46 SMs, a 2-block tail wave. A slice count that would leave the last slice empty (its prologue reads past K) is reduced so every slice has K tiles.
  Correctness: `Gemm_MmaKQuant_MatchesOracle_AndIsTaken` gained a split arm (route asserted, held to the oracle bound; the bit-identity ladder runs with
  the split off), `Gemm_Int8Act_MatchesGgmlQ8_1Scheme` covers S8Q4K / S8Q6K split shapes (2.9-5.5e-8 to the scheme), the decoder bit-identity and
  greedy-vs-generator gates green. MEASURED (RTX 4070, qwen3:1.7b Q4_K_M, 29-token prefill, interleaved): default path all splits off ~931 -> on
  ~1,282 tok/s (+38%; the previous entry's S8 / F16 split alone gave ~1,064), int8 opt-in ~1,480 -> ~1,888 (+28%). Long prompts unchanged (prefill
  chunks of 1,024 rows never split: 56+ tiles).

- **Short prompts: split-K for the tensor-core GEMMs' small grids** (`MmaS8Gemm.S8Q4KDirect`'s kSplit, new `MmaGemm.KernelF16PackedV6SplitK`; env
  GGUF_S8_SPLITK=0 / GGUF_F16_SPLITK=0 are the A/Bs). A short prompt's GEMMs had fewer 128 x 128 tiles than the GPU has SMs, each block looping over all of
  K while most SMs sat idle: nsys (RTX 4070, qwen3:1.7b Q4_K_M, 29 tokens) had the o projection on 16 blocks of 46 SMs (63 us) and the F16 v projection on
  8 (121 us; on the OverlapV critical path: 27 per-layer idle gaps, 5.3 ms of a 15.6 ms prefill). Now K is split so the grid fills the SMs once; each slice
  writes partial sums and a reduce adds them in slice order (deterministic). Same math: `Gemm_Int8Act_MatchesGgmlQ8_1Scheme` covers split shapes (2.9-4.7e-8
  to the scheme), `Gemm_F16_MmaSplit_MatchesFp32`'s small shapes split (worst 0.7-1.6e-7 of sum |x w|, BETTER than unsplit's 0.7-1.3e-6: shorter fp32
  chains), the decoder bit-identity and greedy-vs-generator gates green. MEASURED (RTX 4070, qwen3:1.7b Q4_K_M, interleaved x2): prefill at 29 tokens
  915 / 933 -> 1,062 / 1,065 tok/s with the default (+15%), 1,422 / 1,456 -> 1,796 / 1,835 with the int8 opt-in (+26%); long prompts unchanged (+0.5-1%).
  For reference, Ollama prefills these 33 tokens at ~3.4k tok/s.

- **On SpawnDev.ILGPU 5.4.27** (CUDA dynamic shared memory above 48 KB through the per-kernel opt-in, `MaxSharedMemoryPerGroupOptIn`; Velocity's
  adaptive team count). No change for ML's kernels yet. CUDA check on it: the int8, F16-split, overlap, shuffle-attention and greedy-vs-generator gates,
  9 passed, 0 failed.

- **Opt-in int8 prefill GEMM: the per-tile scale work is spread over all eight warps** (`MmaS8Gemm.S8Q4KDirect{SwiGLU}`). Only warps 4..7 computed the weight
  rows' (d sc, dmin m) each tile, so every tile's barrier waited on them; now each of the 256 threads computes one sub-block's pair. Same values (the
  scheme test 3.9-9.8e-8; the decoder bit-identity tests green). MEASURED (ncu, RTX 4070, qwen3:1.7b Q4_K_M gate | up with SwiGLU, 1,024 rows): 843 ->
  821 us, barrier stalls 16.1k -> 9.3k. Investigated and not taken (measured): a 128-value K tile with 3 stages in 96 KB of dynamic shared memory (needs
  SpawnDev.ILGPU 5.4.27's opt-in; it launched and computed the scheme but ptxas spilled at 255 registers: 864 us), source-level software pipelining of the
  n tiles (identical SASS).

## 5.8.14 - 2026-11-11 (nuget.org) - opt-in int8 activations: prefill +42% over the default

On SpawnDev.ILGPU 5.4.26. Release sweep (full default, HeavyModel excluded): 7,664 passed, 0 failed, 475 skipped, 1 h 13 m (RTX 4070, Chrome). LLM-path
HeavyModel subset (CUDA, OpenCL, WebGPU): 80 passed, 0 failed, 21 skipped. The default (fp32 activations) is unchanged; with the opt-in int8 activations
(GGUF_INT8_ACT=1) qwen3:1.7b Q4_K_M on CUDA prefills ~14.1k tok/s at 1,830 tokens (default ~9.9k) and decodes ~261 / ~243 tok/s (default ~237 / ~222).

- **On SpawnDev.ILGPU 5.4.26** (Velocity: an adaptive host path for wide barrier-free launches; no change for ML's GPU kernels).
- **Opt-in int8 activations: gate | up with SwiGLU in the int8 GEMM's epilogue** (`FusedDequantMatMul.ForwardGateUpSwiGLUInt8`,
  `MmaS8Gemm.S8Q4KDirectSwiGLU`; with `Int8ActFuse`, GGUF_INT8_ACT_FUSE=0 is the A/B): the direct Q4_K kernel stages the joined gate | up rows remapped so
  each 8-row block pair is (gate, up) of the same 8 ff columns, a thread holds g and u, and it writes silu(g) u straight to the down projection's input -
  the M x 2 Nff gate | up output never reaches memory and the SwiGLU launch is gone (nsys: it was 5% of an int8 prefill). Same MMAs and the same SwiGLU
  expression: `GgufBatchDecoder_Int8ActFused_BitIdentical` and the 854-token `GgufBatchDecoder_OverlapV_LongPrefill_BitIdentical` stay bit-identical.
  MEASURED (RTX 4070, qwen3:1.7b Q4_K_M, int8 on, quiet, interleaved x2, all producer fusions off vs on): prefill 1,830 tokens 13,127 / 13,018 -> 14,271 /
  14,041 tok/s (+8%; the prefill quantize fusion alone was +2%), 29 tokens 1,467 / 1,470 -> 1,486 / 1,498; decode 258.0 -> 262.2 / 262.5. The opt-in's
  long-prompt prefill is now ~14.1k tok/s against the default's ~9.9k (+42%).

- **Opt-in int8 activations: F16 weights' prefill as Ollama runs it** (`Int8ActF16Round`, on with `Int8ActGemv`; env GGUF_INT8_ACT_F16=0 keeps the split):
  the activations rounded to f16 and ONE tensor-core GEMM (ggml casts the activations to f16 for an F16 weight on CUDA) instead of the default's hi + lo
  split (two GEMMs, fp32-path accuracy; the default is unchanged, `Gemm_F16_MmaSplit_MatchesFp32` green). nsys before: the split F16 GEMM (qwen3 Q4_K_M's
  attn_v) was 11% of an int8 prefill. `Bench_Int8Act_TeacherForced_KLD` with it: prefill KL 3.9e-3 mean, top-1 the same 10 of 10 (decode unchanged).
  MEASURED (RTX 4070, qwen3:1.7b Q4_K_M, int8 on, quiet, interleaved x2): prefill 1,830 tokens 12,810 / 12,686 -> 13,311 / 13,283 tok/s (+5%), 29
  tokens 1,353 / 1,362 -> 1,503 / 1,513 (+10%). The opt-in's prefill against the default fp32 is now ~13.3k vs ~9.9k at 1,830 tokens (+34%).

- **Opt-in int8 prefill reads Q4_K straight from the GGUF rows** (`MmaS8Gemm.S8Q4KDirect`, default with the int8 GEMM; env GGUF_S8_DIRECT=0 runs the
  unpack + S8Q4K pair): no per-call unpack pass and no N x K int8 scratch. A 64-value K tile is one Q4_K sub-block pair, ONE 32-byte nibble chunk a row:
  one ldmatrix of it gives both blocks' fragments (w & 0x0F0F0F0F, (w >> 4) & 0x0F0F0F0F), and the W rows' threads compute the pair's (d sc, dmin m)
  from the super-block header, loaded one tile ahead (loaded at issue time it stalled them: 1% behind the unpack pair at long prompts). Same scheme:
  `Gemm_Int8Act_MatchesGgmlQ8_1Scheme` runs both Q4_K kernels (3.9-9.4e-8). MEASURED (RTX 4070, qwen3:1.7b Q4_K_M, int8 on, quiet, interleaved x2):
  prefill 29 tokens 1,208 / 1,222 -> 1,352 / 1,369 tok/s (+12%), 1,830 tokens 12,618 / 12,542 -> 12,682 / 12,654 (+0.7%).

- **Opt-in int8 activations: prefill's producers write the q8_1 form too** (`Int8ActFor` now covers M > 1 rows on the int8 GEMM; GGUF_INT8_ACT_FUSE=0 is the
  A/B): the residual-add + RMSNorm and the SwiGLU write their rows' q8_1 beside the floats, and the int8 GEMM reads them (`Forward(..., Q8Act?)`), so a
  prefill launches no quantize for q|k, gate|up and down (nsys: 354 quantize launches left in a bench run, the attention outputs). The same bytes:
  `GgufBatchDecoder_Int8ActFused_BitIdentical` and `GgufBatchDecoder_OverlapV_LongPrefill_BitIdentical` (854-token prefill) stay bit-identical.
  MEASURED (RTX 4070, qwen3:1.7b Q4_K_M, int8 on, quiet, interleaved x2): prefill 1,830 tokens 12,352 / 12,300 -> 12,634 / 12,542 tok/s (+2%), 29
  tokens 1,206 / 1,196 -> 1,215 / 1,220; decode 257.6 / 257.8 -> 261.7 / 261.1 (the decode fusion, as before).
  **Where the opt-in stands now** (same machine, interleaved x2, default fp32 vs int8): prefill 9,930 / 9,920 -> 12,516 / 12,563 tok/s at 1,830 tokens
  (+26%), 942 / 929 -> 1,216 / 1,217 at 29 (+30%); decode 237.3 / 236.9 -> 261.7 / 259.8 short, 222.0 / 221.8 -> 243.8 / 243.6 long (+10%). The int8
  GEMM's +9% in 5.8.13's entry was measured before the OverlapV fix, with v's GEMM sharing q|k's matmul instance.

## 5.8.13 - 2026-11-11 (nuget.org) - FIX: wrong logits on long prompts on CUDA (since 5.8.11); opt-in int8 prefill

On SpawnDev.ILGPU 5.4.25. **Upgrade from 5.8.11 / 5.8.12 if you run GGUF models on CUDA** (workaround there: GGUF_OVERLAP_V=0). Release sweep (full
default, HeavyModel excluded): 7,664 passed, 0 failed, 475 skipped, 1 h 09 m (RTX 4070, Chrome). LLM-path HeavyModel subset (CUDA, OpenCL, WebGPU):
80 passed, 0 failed, 21 skipped.

- **Fix (CUDA, since 5.8.11): wrong logits on prompts over 512 tokens when v's block type differs from q|k** (`GgufBatchDecoder.OverlapV`). v's
  projection on the second stream and q|k's on the main stream shared one `FusedDequantMatMul`, whose prefill GEMM stages the weights in per-instance
  scratch from 512 rows: v's weights could overwrite q|k's mid-GEMM. MEASURED (RTX 4070, qwen2.5 1.5B Q4_K_M, v Q6_K in some layers, an 854-token
  prompt): logits off by up to 27 (a logit range of 35) against overlap off; greedy text happened to match for 32 tokens. Models whose v is F16 (qwen3
  Q4_K_M) stage no v weights and were not affected. v's GEMM now has its own instance: overlap on and off are bit-identical (new
  `GgufBatchDecoder_OverlapV_LongPrefill_BitIdentical`, red before the fix). 5.8.11 / 5.8.12 users: GGUF_OVERLAP_V=0 avoids it.
- **Opt-in int8 activations now cover prefill: int8 tensor-core GEMMs, Ollama's MMQ scheme** (`MmaS8Gemm`, with `Int8ActGemv`; env
  GGUF_INT8_ACT_GEMM=0 is the A/B; CUDA sm_80+). M > 1 rows of Q4_K / Q6_K: the activations quantized to q8_1, the weights unpacked per call to int8 with
  per-32-value scales, `mma.sync m16n8k32 s8` (Q6_K: two m16n8k16 a block, one per 16-value scale), int32 per block scaled into fp32
  (C += da ws dot - (da sum qa) wm). Built on the f16 V6 GEMM's staging (an int8 k32 fragment has the f16 k16 one's word layout), 8 warps of 64 x 32 (ncu:
  64 x 64 spilled the epilogue's registers). New `Gemm_Int8Act_MatchesGgmlQ8_1Scheme`: the GEMM computes the scheme to 3-9e-8 on ragged Q4_K / Q6_K shapes;
  `Bench_Int8Act_TeacherForced_KLD` adds prefills of 32..320 tokens: KL 4.3e-3 mean against fp32, the same top-1 token 10 of 10. MEASURED (RTX 4070,
  qwen3:1.7b Q4_K_M, int8 on, interleaved x2): prefill 1,830 tokens 9,859 / 9,901 -> 10,747 / 10,766 tok/s (+9%), 29 tokens 948 / 948 -> 1,161 /
  1,154 (+22%); the gate|up GEMM 1,028 (f16) -> 807 us. The int8 GEMM is issue-bound on its per-32-value epilogue (ncu: IMMA pipe ~28% busy).

## 5.8.12 - 2026-11-10 (nuget.org) - faster CUDA prefill; opt-in int8-activation decode (Ollama's scheme)

On SpawnDev.ILGPU 5.4.25. Release sweep (full default, HeavyModel excluded): 7,663 passed, 0 failed, 469 skipped, 1 h 12 m (RTX 4070, Chrome;
5.8.11: 7,659 / 0 / 445, 1 h 09 m; the added skips are the CUDA-only int8 tests on the other lanes). LLM-path HeavyModel subset (CUDA, OpenCL,
WebGPU): 78 passed, 0 failed, 17 skipped. qwen3:1.7b Q4_K_M on CUDA: prefill ~9.85k tok/s at 1,830 tokens (5.8.11: ~8.0k); decode unchanged by
default (~237 / ~222 tok/s), ~261 / ~242 with the opt-in int8 activations.

- **On SpawnDev.ILGPU 5.4.25** (a type-cycle guard; no generated-code change for ML's kernels).
- **OPT-IN int8 activations for Q4_K decode, Ollama's MMVQ scheme** (`FusedDequantMatMul.Int8ActGemv`, env GGUF_INT8_ACT=1; OFF by default). The
  activation vector is quantized to ggml's q8_1 (32-value blocks, d = amax / 127, q = round(x / d)) and the Q4_K GEMV runs on dp4a
  (`GemvQ4_KDp4aVecImpl`: the float kernel's layout, four 128-bit activation loads a lane instead of sixteen). The accuracy cost is Ollama's for the
  same technique: new `Gemv_Q4K_Int8Act_MatchesGgmlQ8_1Scheme` shows the kernel computes the q8_1 scheme to 1e-8, and the scheme itself differs from
  fp32 activations by mean 2-3e-4 (worst ~1e-3) of sum |w x|. MEASURED (RTX 4070, qwen3:1.7b Q4_K_M, quiet, interleaved x2): decode 234.2 / 237.1 ->
  255.9 / 251.1 tok/s short, 221.8 / 221.9 -> 238.0 / 238.2 long (+7.5%); greedy text matches fp32 for ~140 tokens, then a coherent alternative.
- **Opt-in int8 activations: the producers write the q8_1 form** (with `Int8ActGemv`; env GGUF_INT8_ACT_FUSE=0 is the A/B). The quantize was its own
  launch before each Q4_K GEMV (~98 a token, 1.15 us each). Now the fused residual-add + RMSNorm (`AddRMSNormFusedQ8`, four values a thread with
  their shuffle chains interleaved), the SwiGLU (`SwigluJoinedQ8Impl`) and the attention chunk merge (`AttnCombineGroupQ8Impl`) write it beside
  their float output, and the GEMV reads it (`FusedDequantMatMul.Q8Act`). The same bytes: new `AddRmsNormQ8_Fused_BitIdentical` (residual, normed
  and GEMV outputs bit-identical to the unfused pair) and `GgufBatchDecoder_Int8ActFused_BitIdentical` (qwen2.5 1.5B Q4_K_M, graph capture: logits
  bit-identical, 32 greedy tokens the same), each red-checked per producer. MEASURED (RTX 4070, qwen3:1.7b Q4_K_M, quiet, interleaved x2): the
  fused norm 4.80 us (the plain one 4.89); decode 255.7 / 255.8 -> 259.7 / 259.8 tok/s short, 237.8 / 237.6 -> 242.0 / 241.0 long (+1.6%). With
  int8 activations decode is now +9.6% short / +9.0% long over the default fp32 activations (237.2 / 222.2 tok/s on the same runs).
- **Opt-in int8 activations cover Q6_K's split GEMV** (ggml's vec_dot_q6_K_q8_1 in dp4a: `GemvQ6_KDp4aSplitImpl`, N <= `Q6SplitMaxN`, i.e. ffn_down and
  v; env GGUF_INT8_ACT_Q6=0 is the A/B). New `Gemv_Q6K_Int8Act_MatchesGgmlQ8_1Scheme`: the scheme to 1-4e-8, its cost against fp32 activations mean
  2-7e-4 (red-checked: a wrong -32 offset in one byte gives 3.1e-3). MEASURED (RTX 4070, qwen3:1.7b Q4_K_M, quiet, interleaved x2): ffn_down 30.91 ->
  27.40 us; decode 258.9 / 257.9 -> 261.1 / 261.2 tok/s short, 239.8 / 239.7 -> 242.4 / 242.7 long (+1.1%). The LM head stays on fp32 activations: a
  dp4a kernel in the plain layout was slower there (558 -> 596 us), and the logits keep no int8 rounding.
- **What the int8 opt-in costs, end to end** (new `Bench_Int8Act_TeacherForced_KLD`, llama.cpp's quantization metrics): qwen3:1.7b Q4_K_M, 331
  teacher-forced steps of plain prose, int8 activations (Q4_K + Q6_K split, fused) against the default fp32: KL divergence mean 5.5e-3 (median 1.9e-3,
  p99 4.9e-2), the same top-1 token at 96.4% of steps, perplexity +1.13% (46.45 -> 46.97). The kernels compute ggml's q8_1 scheme to 1e-8 (keeping d
  in float where ggml rounds it to fp16), so this is Ollama's cost for the same technique or less.
- `Bench_OllamaGreedyDivergence_Margin` takes a model, prompt (or raw prompt ids), system message, thinking flag and step count by env (GREEDY_DIV_*)
  and returns its report.

- **CUDA prefill: F16 weights on the tensor cores with split activations** (`FusedDequantMatMul.EnableMmaF16`, default on for sm_75+; rows from 9).
  F16 weights (qwen3 Q4_K_M's attn_v) took the fp32 tiled GEMM at M > 8: 279 of 1,051 ms of a profiled run's prefill kernel time. Now they feed the
  tensor-core GEMM in place, with the activations split A = hi + lo * 2^-11 (both f16, exact scaling) and the GEMM run on each, so A is not rounded to
  f16 (alone ~2e-4 of sum |x w|). MEASURED (RTX 4070): error 0.7-1.3e-6 of sum |x w| (the tiled fp32 GEMM 0.3-0.4e-6; the rest is the tensor cores'
  f32 accumulation), new `Gemm_F16_MmaSplit_MatchesFp32` (red-checked: without the lo half 3.5e-5); qwen3:1.7b Q4_K_M prefill 8,054 / 7,989 -> 9,867 /
  9,839 tok/s at 1,830 tokens (+23%), 810 / 808 -> 918 / 940 at 25 (+14%), greedy text identical. Env GGUF_GEMM_MMA_F16=0 is the A/B.

## 5.8.11 - 2026-11-10 (nuget.org) - faster CUDA decode; joined vs separate projections fixed under FP contraction

On SpawnDev.ILGPU 5.4.24. Release sweep (full default, HeavyModel excluded): 7,659 passed, 0 failed, 445 skipped, 1 h 09 m (RTX 4070,
Chrome). qwen3:1.7b Q4_K_M on CUDA decodes at ~235 tok/s at a short prompt and ~219 at an 1,800-token prompt (5.8.10: ~213 / ~200). The
model-inspection heavy group ran 41 s in this and the validation sweep (the ~2 min of 5.8.8 - 5.8.10 sweeps did not recur).

- **On SpawnDev.ILGPU 5.4.24.** CUDA: v's projection GEMV runs on a second stream beside the q|k GEMV and the head norms
  (`GgufBatchDecoder.OverlapV`, default on; captured as parallel branches of the step's graph with 5.4.24's `CudaStream.WaitFor` fork / join) when
  v's block type differs from q / k (Q4_K_M), no LoRA applies and kernels are not profiled. MEASURED (RTX 4070, qwen3:1.7b Q4_K_M, three
  interleaved rounds): decode 225.6 -> 234.6 tok/s short (+4.0%), 213.2 -> 218.9 long (+2.7%), prefill ~+3.5%; greedy text identical. Env
  GGUF_OVERLAP_V=0 is the A/B.

- **Fix: joined and separate q|k|v projections disagreed on CUDA with FP contraction on** (since FP contraction became the default in 5.8.7, 2026-11-08):
  the compiler fused the rotation `x0 * c - x1 * s` into multiply-adds differently in `RopeImpl` and the fused `QkvPostImpl`, so a model loaded
  with joined projections drifted 2.6e-4 / 6.2e-4 from the same model with separate ones (`GgufBatchDecoder_GreedyMatchesGenerator`'s joinOk,
  limit 1e-6; green with `ML_FP_CONTRACT=0`). Both kernels now write the rotation's FMAs out (`float.MultiplyAddEstimate`), so the two routes are
  bit-identical again with contraction on or off.
- **qwen3 decode: the q and k head norms in one launch** (`HeadNormQkImpl`; the q heads then the k heads are contiguous in each joined row): 85.5
  -> 45.3 us a token on CUDA (nsys), the same math per head (greedy text identical).

- **Q6_K decode GEMV: fewer instructions a unit, bit-identical** (`Q6Unit`): the four int8 scales come from two word reads with a branchless sign
  extension (were four byte reads, each with a signed divide and modulo and a branch), and the four 6-bit values of a word are assembled at once
  (`(lo & 0x0F0F0F0F) | ((hi & 0x03030303) << 4)`, byte-wise, no carries) instead of one at a time: the same ints, so the same sums. Nsight Compute
  had the qwen3:1.7b Q6_K LM head issue-bound (SM 85.5% beside DRAM 80.9%). MEASURED (nsys, RTX 4070): the LM head 657 -> 557 us a token (-15%, now
  ~458 GB/s); greedy 256-token text identical before and after. Q6_K tests green on every lane.

- **On SpawnDev.ILGPU 5.4.23** (its Inliner always inlines trivial methods: a large kernel's struct-constant branch, `if (default(TR).Flag)`,
  could keep its dead arm when the inlining budget ran out first). ML's decode kernels are unchanged in speed on it (CUDA, nsys, every kernel
  within 2%).
- **WebGPU: the group top-K candidate kernels and the group attention merge are default there too** (were CUDA-only). MEASURED (Chrome, RTX
  4070, Qwen3-0.6B Q8_0, GPU timestamps, interleaved x2): candidate selection 0.091 -> 0.029 ms a step; the merge 0.275 -> 0.136 ms a token at a
  1,826-token prompt (0.075 -> 0.080 at 25 tokens); the decode step's timestamped total 3.07 / 3.25 -> 3.00 / 3.00 ms short, 3.66 / 3.46 -> 3.26 /
  3.25 ms long. `Bench_Qwen3_0_6B_WebGPU_DecodeStepProfile` joins the 1.7B bench (same vocabulary; the 1.7B file is slow to fetch from the
  models host).

- **CUDA decode candidate selection on group kernels** (`TopKKernels.ChunkMaxGroupImpl` / `FloorGroupImpl` / `SelectGroupImpl`,
  `GgufBatchDecoder.TopKGroup`, default on for CUDA; `DrawRowsAsync` follows it). Each step's top-64 over the vocabulary scanned each 256-value
  chunk on one thread (neighbouring threads 1 KB apart) and ranked the 594 chunk maxima with every thread re-reading all of them from device
  memory. Now a group per chunk (a thread per value, tree reductions) and the maxima ranked from shared memory with four independent counters:
  the same candidates; the chunks' softmax mass summed pairwise (error vs f64 2.5e-8 - 1.4e-7, the serial sum's 7.5e-7 - 8.3e-7). MEASURED (nsys,
  RTX 4070, qwen3:1.7b Q4_K_M, 151,936 logits): ChunkMax 61.6 -> 4.3 us, Floor 28.8 -> 8.4, Select 76.3 -> 4.3; decode (quiet, interleaved x2,
  greedy and sampled alike) 215.6 / 215.8 -> 222.5 / 222.7 tok/s short, 202.5 / 202.7 -> 208.2 / 209.0 long. `TopKKernels_ExactTop64` runs both
  kernel sets (exact top-64 on CUDA, WebGPU, OpenCL, Wasm) and now checks the mass. Env GGUF_TOPK_GROUP=0 / 1 is the A/B.

## 5.8.10 - 2026-11-09 (nuget.org) - faster CUDA decode: GEMVs, fused norm, attention and its chunk merge

On SpawnDev.ILGPU 5.4.22. Release sweep (full default, HeavyModel excluded): 7,659 passed, 0 failed, 445 skipped, 1 h 12 m (RTX 4070,
Chrome; 5.8.9: 7,654 / 0 / 443, 1 h 13 m). qwen3:1.7b Q4_K_M on CUDA decodes at ~213 tok/s at a short prompt and ~200 at an 1,800-token
prompt (5.8.9: ~192 / ~160). Every attention change is bit-identical to the kernel it replaces. Known: the model-inspection heavy group
still runs ~2 min in a full sweep (33 s alone); a memory sampler showed ~7.5 GB free during it, so memory pressure is ruled out.

- **CUDA decode attention chunk merge: a group per (row, head)** (`AttnCombineGroupImpl`, `GgufBatchDecoder.AttentionCombineGroup`, default
  on for CUDA). The per-value merge had every thread re-read every chunk's (max, sum) twice from global memory and take every exp; the group
  finds the chunk max, weights and sums once in shared memory, then sums each value in the same order with the same fused multiply-adds
  (four partials loaded ahead): bit-identical. MEASURED (nsys, RTX 4070, qwen3:1.7b Q4_K_M, per call, short / long prompt): 2.62 / 15.97 us ->
  2.00 / 3.07 us; decode (quiet, interleaved x2) 186.4 / 186.0 -> 200.2 / 199.6 tok/s long (+7.4%), short unchanged (~213). Long-prompt CUDA
  decode is ~200 tok/s with the attention entry below (174 before). Env GGUF_ATTN_COMBINE_GROUP=0 / 1 is the A/B.

- **CUDA decode attention on the vector kernel, with four-ahead P.V and warp-shuffle reductions** (`GgufBatchDecoder.AttentionVec` now
  default on for CUDA as well as WebGPU; new `AttentionShuffle`, default on for CUDA). The vector kernel's 16-byte K loads replace the ILP
  kernel's per-thread row walks (scalar loads 2 KB apart across a warp, half the group idle at 64-key chunks); with `AttentionIlp` its P.V now
  loads four V rows ahead; each head's chunk max and exp-sum reduce by `Warp.ShuffleXor` (2 group barriers instead of 17), pairing the sum as the
  tree did, so every variant is bit-identical to its base kernel. MEASURED (nsys, RTX 4070, qwen3:1.7b Q4_K_M, per call, short / long prompt):
  ILP kernel 16.97 / 38.52 us -> 15.17 / 23.01 us; decode (quiet, interleaved x2) 212.9 / 211.9 -> 215.3 / 212.9 tok/s short, 174.2 / 174.4 ->
  188.8 / 188.5 long (+8.3%). New `GgufBatchDecoder_ShuffleAttention_BitIdentical`: every variant's logits bit-identical to its base (Qwen2.5-0.5B
  G = 7 D = 64, Qwen3-0.6B G = 2 D = 128; CUDA, WebGPU), red-checked (a changed sum pairing moves 607k logits). New
  `GgufBatchDecoder.LastDecodeAttentionKernel` and `KvCacheIsHalf`. Env GGUF_ATTN_VEC / GGUF_ATTN_SHUFFLE / GGUF_ATTN_ILP = 0 / 1 are the A/B.
  WebGPU with subgroups (where the vector kernel already ran) now takes the four-ahead P.V, 64-key chunks and the shuffle reductions too:
  MEASURED (Chrome, qwen3 1.7B Q8_0, attention GPU ms a token, short / long) 0.509 / 0.807 -> 0.401 / ~0.60, decode 170.2 / 154.9 -> 170.7 /
  157.5 tok/s (the Q8_0 GEMVs, 4.47 ms a token, dominate there). WebGPU without subgroups keeps the plain kernel.

- **CUDA fused residual Add + RMSNorm reduces with warp shuffles in double** (`AddRMSNormFusedShuffleImpl`: two group barriers instead of five, no
  f32 step in the reduction). MEASURED (nsys, RTX 4070, qwen3:1.7b): decode norm 5.71 -> 4.88 us (56 a token), prefill rows 3-5% faster; error
  vs an f64 reference unchanged. New `AddRmsNormFused_MatchesCpu` (no direct test existed): residual bit-exact, normed output within 2e-6 relative,
  1 / 3 rows of 1,536 - 4,096, both kernels on CUDA. Env GGUF_RMS_SHUFFLE=0 is the A/B.

- **CUDA Q6_K decode GEMV split along K** (`GemvQ6_KVecSplitImpl`: four warps a group share the same four outputs, each a quarter of K; shuffle,
  then one shared-memory step) for N <= 8192 (the LM head keeps the plain kernel, which already streams at 81%). Nsight Compute had the two-warp
  kernel at 0.35 waves and 21% achieved occupancy on qwen3:1.7b Q4_K_M's ffn_down (2048 x 6144). MEASURED (RTX 4070): 41.55 -> 30.91 us a GEMV
  (249 -> 334 GB/s); decode (quiet, interleaved x2) 202.7 / 203.0 -> 209.2 / 209.0 tok/s short, 167.5 / 168.2 -> 172.4 / 172.6 long. Default on for
  CUDA, opt-in elsewhere (`FusedDequantMatMul.Q6VecSplit`, env GGUF_Q6_VEC_SPLIT=1 / 0). `Gemv_Q6KVec_MatchesOracle_AndIsTaken` runs both kernels
  and the decode shape.

- **CUDA F16 decode GEMV: one output a warp** (`GemvF16VecShuffle1Impl`, shuffle reduction, 4x the warps of the four-output kernel; where
  `CanShuffle32`). MEASURED (RTX 4070, qwen3:1.7b Q4_K_M, whose attn_v is F16): nsys 20.56 -> 10.83 us a GEMV (201 -> 387 GB/s); decode tok/s
  (quiet machine, interleaved x2) 192.6 / 191.9 -> 202.6 / 203.3 short, 159.9 / 160.0 -> 167.2 / 168.5 long (+5-5.6%). Default on for CUDA,
  opt-in elsewhere (`FusedDequantMatMul.F16VecRows1`, env GGUF_F16_VEC_ROWS=1 / 4). Unlike Q4_K, where two outputs a warp was slower, F16 has no
  decode work, so re-reading the input per row is cheap. `Gemv_F16Vec_MatchesOracle_AndIsTaken` runs both kernels on every lane.

## 5.8.9 - 2026-11-09 (nuget.org) - WebGPU shuffle-kernel correctness on browsers without subgroups; faster CUDA Q4_K decode GEMV

On SpawnDev.ILGPU 5.4.22. Release sweep (full default, HeavyModel excluded): 7,654 passed, 0 failed, 443 skipped, 1 h 13 m (RTX 4070,
Chrome; -3.9% vs 5.8.8). Upgrade from 5.8.8 if you run ML on WebGPU: 5.8.8 picked its warp-shuffle kernels (the vector decode attention is
on by default there) from WarpSize == 32, which a browser without the subgroups feature also reports. Known: one model-inspection test
runs ~100 s late in a full sweep (33 s alone) since 5.8.8; under investigation.

- **Shuffle kernels gated on `SupportsWarpShuffle` (SpawnDev.ILGPU 5.4.22)**, not on `WarpSize == 32`: a WebGPU accelerator without subgroups
  reports WarpSize 32 but emulates a "warp" as the whole workgroup, so a WarpSize gate would have run the vector decode attention (default on for
  WebGPU), the register attention and the Q4_K shuffle GEMV with lanes that do not exchange values the way the kernels assume - wrong numbers
  on such a browser. Migrated: FusedDequantMatMul.CanShuffle32, GgufBatchDecoder.VecAttentionFits, FusedAttentionKernel register attention,
  Trellis2 DiTKernels shuffle attention, and two test gates. Gates: Gemv_Q4KVec, GgufBatchDecoder_VecAttention_MatchesGrouped,
  Attn_RegisterPerQuery_MatchesCpu, Trellis2_FlashAttention on all 7 lanes: 20 passed, 0 failed, 10 intended skips.
- **CUDA Q4_K decode GEMV reduces its warp sums with Warp.ShuffleXor** (`GemvQ4_KVecShuffleImpl`) instead of shared memory and six group
  barriers. MEASURED (nsys, RTX 4070, qwen3:1.7b Q4_K_M captured decode, interleaved): 13.91 -> 13.47 / 15.75 -> 14.86 / 40.61 -> 39.39 us per
  GEMV (2048 / 3072 / 12288 rows), decode +1-1.5%. Default on for CUDA, opt-in elsewhere (`FusedDequantMatMul.Q4KVecShuffle`, env
  GGUF_Q4K_VEC_SHUFFLE); gated on `CanShuffle32` (NVIDIA OpenCL reports 32-wide warps but has no subgroup shuffle). `Gemv_Q4KVec_MatchesOracle_AndIsTaken`
  runs both reductions and a decode shape (K 2048, N 3072). Where decode goes (nsys): the GEMVs are 3.98 ms of a 5.2 ms token; small matrices
  stream at 40-56% of bandwidth (occupancy-bound), large ones at 69-78%.


## 5.8.8 - 2026-11-09 (nuget.org) - accurate CUDA math without the prefill cost, explicit multiply-add, exact f16 dequant

On SpawnDev.ILGPU 5.4.21. Release sweep (full default, HeavyModel excluded): 7,654 passed, 0 failed, 443 skipped, 1 h 16 m
(RTX 4070, Chrome; -4.6% vs the 5.8.7 sweep). Net effect on CUDA (qwen3:1.7b Q8_0): prefill 293 tok/s short / 7,690 long with
the CUDA toolkit installed or not, against 5.8.7's 232 / 7,435 on a machine with the toolkit (5.8.7 on SpawnDev.ILGPU 5.4.18 was
273 / 7,727 only because its exp was off by up to 64 ulp); decode unchanged. Every machine now computes the same accurate math.
`EnableFloatingPointContraction()` is no longer needed for speed in an app that builds its own `Context`.

- **On SpawnDev.ILGPU 5.4.21**: `XMath.Exp2`, floor, ceiling, sqrt and rsqrt are single instructions on CUDA with or without
  LibDevice; without the toolkit `MathF.Exp` is an accurate inline exp (2.07 ulp, was 63.8). MEASURED (CUDA_PATH set vs unset,
  interleaved x2): 293 / 7,691 vs 293 / 7,687-7,702 tok/s prefill, the per-kernel profile identical (257 ms for 1,831 tokens).
  Also: -0 constants keep their sign on WebGPU / WebGL, codegen is culture-independent (a comma-decimal Windows locale made
  shaders fail to compile).
- **ML's hot loops multiply-add explicitly (`float.MultiplyAddEstimate`)**, so a `Context` built WITHOUT
  `EnableFloatingPointContraction()` runs them as fast as `MLContext.Create()` does. 961 accumulations (`acc += x * y`,
  `acc -= x * y`, `acc = acc + x * y`) in 33 hot-path files (GEMM / GEMV / dequant matmul, attention, convolution, norms,
  recurrent / SSM, the GGUF decoder, training backward + LoRA, the diffusion / DiT kernels) plus the generated tiled attention,
  tiled GEMM and Q8 GEMM (their generators emit it; unrolled score dots become MultiplyAddEstimate chains in contraction
  order). Everything else stays strict on purpose: dequant formulas (two decode variants are documented bit-identical),
  reference-matched image code (Pillow / ComfyUI) and Trellis2 mesh geometry (an edge-collapse choice can flip on one ulp).
  MEASURED (RTX 4070, qwen3:1.7b Q8_0, interleaved x2): contraction on and off now give the same numbers - OpenCL long
  prefill 1,320-1,327 tok/s both (strict was 1,257 before), CUDA 7,356-7,427 both. With the flag on nothing changes
  (CUDA 232 / 7,412-7,427 vs 232 / 7,435 prefill). Gate: CUDA / OpenCL / WebGPU lanes 3,308 passed, 0 failed.
- **On SpawnDev.ILGPU 5.4.20** (CUDA: nested-loop miscompile fixed in 5.4.19; an implicitly grouped kernel's `if (i < n)`
  no longer becomes a warp-uniform branch at O2 in 5.4.20). Since 5.4.19 CUDA finds the toolkit's LibDevice, so MathF.Exp
  etc. are the accurate `__nv_expf` (1.93 ulp, a call) instead of a 64-ulp inline exp: CUDA prefill fell 270 -> 232 tok/s
  (short) / 7,698 -> 7,388 (long) with the same kernels (MEASURED with CUDA_PATH set vs unset).
- **Flash prefill and MMA attention: the log2-domain softmax calls `XMath.Exp2`** instead of `MathF.Exp(x * ln 2)` (it
  undid its own log2(e) scaling and paid an exp call per score; 2^x is one `ex2` instruction, its error does not grow with
  x), and **the dequant kernels' f16 -> f32 conversion is built from bits** (`FusedDequantMatMul.HalfToFloat[Finite]`; was
  `MathF.Pow(2f, exp - 15)` - a `__nv_powf` call per scale in the GEMM / GEMV inner loops with LibDevice, and not exactly a
  power of two without it). MEASURED (RTX 4070, qwen3:1.7b Q8_0, CUDA, LibDevice, interleaved x2): prefill short 232 -> 294
  tok/s (+26%; the old 64-ulp exp gave 270), long 7,388 -> 7,534; decode unchanged. Gates: `MmaFlashPrefill_MatchesCausalGqaOracle`,
  `GgufBatchDecoder_FlashPrefill_MatchesThreeKernelPath`, `Trellis2_FlashAttention_MatchesHostReference` (all backends that run
  them); new `F16_DequantHalfToFloat_AllBitPatterns_Exact`: all 65,536 patterns bit-identical to .NET's (float)Half on all 7
  backends (red-checked: an exponent-bias mutation fails it on all 7). It also found SpawnDev.ILGPU 5.4.20 emitting a `-0f`
  constant as +0 on WebGPU / WebGL (reported; ML no longer uses that constant). ML's CUDA lane on 5.4.20: 1,106 passed, 0 failed.
- `GGUFLastPositionLogits_MatchesFullLastPosition` reports its phases (session create, first run = compile, warm re-run).

## 5.8.7 - 2026-11-08 (nuget.org) - DETR detectors, flow-scoped graph capture, ComfyUI deep shrink + attention multiply, browser decode +7%

Stable: the four 5.8.7-local packages below, together. On SpawnDev.ILGPU 5.4.18 (flow-scoped dispatch-plan recording; WebGL floor / float-to-int
inside loop nests fixed - ANGLE's D3D compile folded them, which made DeformConv wrong on WebGL; strict float math by default). Release sweep (848003b9, full default, HeavyModel
excluded): 7,647 passed, 0 failed, 443 skipped, 1 h 19 m (RTX 4070, Chrome).

- **`MLContext.Create()` enables floating-point contraction** (`Context.Builder.EnableFloatingPointContraction()`): SpawnDev.ILGPU 5.4.18 stopped
  CUDA / OpenCL from fusing `a * b + c` on their own, and ML's hot loops were written for the fused form. MEASURED (RTX 4070, interleaved x2, strict vs contracted): qwen3:1.7b Q8_0 prefill at 1,830 tokens CUDA -2.5%, OpenCL -5%; decode -0.5 to -1%; D-FINE-S CUDA captured 30 vs 29.5 ms (both match onnxruntime). An app that
  builds its own `Context` for ML on CUDA / OpenCL should add the same call until ML's hot loops move to `float.MultiplyAddEstimate` (env
  ML_FP_CONTRACT=0 builds strict, for an A/B). Browser backends are unaffected.
- `SdKernels.Bislerp` takes a stats scratch (two kernels a pass: WebGL's transform feedback stores one element a thread).

- D-FINE, RT-DETR / RT-DETRv2 run and match onnxruntime (three engine bugs fixed); `DetrDetectionPipeline` with Pillow-exact preprocessing.
- A graph capture records only its own async flow (SpawnDev.ILGPU 5.4.17 + the GraphExecutor capture flags); CUDA graph capture of large graphs no
  longer kills the process; Split / Concat one dispatch per output.
- Deep shrink `SdResize.Area` / `SdResize.Bislerp` and `SdUNet` / `SdTextEncoder.ScaleAsync` (ComfyUI's attention-multiply nodes), each equal to ComfyUI.
- Col2Im and DeformConv corrected per ONNX; GridSample refuses modes it does not implement.
- Chrome WebGPU LLM decode at long prompts +7% (`GgufBatchDecoder.AttentionVec`).

## 5.8.7-local.4 - 2026-11-08 (local feed) - browser decode attention from 16-byte loads

GGUF decoder / generator gates on WebGPU with the route on by default: 18 passed, 0 failed (41 min).

- **Browser LLM decode at long prompts +7%: `GgufBatchDecoder.AttentionVec`** (default on for WebGPU; env GGUF_ATTN_VEC=0 / 1). The grouped-query decode
  attention's scores now come from 16-byte K loads: D / 8 lanes share a key row, each lane dots one 16-byte unit (8 halves) with its 8 query values per head,
  and the row's dot is reduced across the lanes with Warp.ShuffleXor (subgroups on WebGPU). The old score loop had each thread walk a whole K row a half at a
  time - D scalar loads a key, rows 2 KB apart across a warp. Dead chunks (a captured step launches every chunk the cache holds) leave at once. fp16 caches,
  32-wide warps, D / 8 a power of two up to 32. MEASURED, Chrome WebGPU, RTX 4070, Qwen3-1.7B Q8_0, interleaved A/B over two rounds: 1,826-token prompt
  154.5 / 152.7 tok/s against 144.7 / 142.3 (attention 0.81 against 1.22 ms a token); 25-token prompt unchanged (167.0-167.9; one live chunk a head is
  latency-bound). Gate `GgufBatchDecoder_VecAttention_MatchesGrouped` (Qwen2.5-0.5B G 7 D 64, Qwen3-0.6B G 2 D 128; CUDA and WebGPU): logits within the
  float-order bound (step 1 5.8e-5 - 1.3e-4, step 4 1.3e-4 - 2.6e-4 rel RMS), 32 greedy tokens the same, the route switch captures again. Red-checked: the
  wrong 16-byte unit puts the logits 1.09 off.

## 5.8.7-local.3 - 2026-11-08 (local feed) - ComfyUI's attention-multiply nodes

- **`SdUNet.ScaleAsync` / `SdTextEncoder.ScaleAsync(Func<string, float?> factor, bool restorable = true)`**: scale weights in place, `W = W * factor`, by
  file-level name - including the parts fused away (`...attn1.to_q.weight` scales the q rows of `attn1.qkv.weight`). Ordered and restorable like
  `MergeAsync` (ResetAsync). Factor builders for ComfyUI's four nodes (Lore, SpawnGen): `SdMerge.UNetAttentionMultiply("attn1" | "attn2", q, k, v, out)`,
  `SdMerge.UNetTemporalAttentionMultiply`, `SdMerge.CLIPAttentionMultiply`. Gate `Sd15_AttentionMultiply_MatchComfyFormulas` (SD 1.5, self + cross + CLIP):
  every one of the 982,581,444 saved values equals the file's weight times the factor ComfyUI's OWN key rules give its checkpoint name (240 tensors),
  and ResetAsync gives the plain prediction back bit for bit; CUDA and OpenCL. Red-checked: scaling the fused tensor from row 0 put 46 M values off.

## 5.8.7-local.2 - 2026-11-08 (local feed) - deep shrink area + bislerp; Col2Im and DeformConv corrected

- **`SdResize.Area` and `SdResize.Bislerp`** - the last two of PatchModelAddDownscale's methods (Lore, SpawnGen). Area = torch's F.interpolate(mode="area")
  (adaptive average); Bislerp = ComfyUI's `comfy.utils.bislerp` (W then H, each output a slerp of the neighbouring channel vectors with lerped norms,
  ComfyUI's neighbour/ratio arithmetic and edge cases). Gate `Sd_Resize_AreaAndBislerp_MatchComfyUI` against ComfyUI's OWN functions run under torch
  (tools/gen_sd_resize_reference.py): integer and non-integer shrinks and growths with zero / identical / opposite vectors planted - max|diff|
  1.2e-5 on CUDA, OpenCL and WebGPU. `SdKernels.Bislerp`; deep shrink routes through it.
- **Col2Im was wrong for every real use** (its first test against onnxruntime: max rel 2.95 on all backends): it read `block_shape` as an attribute
  (it is input 2, so the 1x1 default was always used), took pads as symmetric, ignored dilations, and its shape inference read the image_shape
  tensor's SHAPE as its values. Now per opset 18, with input values folded in before inference (as for STFT).
- **DeformConv was wrong and could fault** (max rel 3.48; an illegal memory access on CUDA): the bilinear corner checks missed the lower bound of the
  +1 neighbours (a sample at x0 = -2 read input[-1]), the bias was added along the last dimension instead of per output channel, dilations and the
  optional mask (DCNv2) were ignored, pads were taken as symmetric. Rewritten per opset 19 with bias and mask fused into the kernel.
- Gates against onnxruntime: `Op_LRN_`, `Op_Col2Im_`, `Op_Col2Im_Dilated_`, `Op_DeformConv_`, `Op_DeformConv_MaskGroups_MatchesOnnxRuntime` (mask, group 2,
  offset_group 2, stride 2, dilation, asymmetric pads, batch 2) on CUDA, OpenCL and WebGPU.

## 5.8.7-local.1 - 2026-11-08 (local feed) - DETR family + DetrDetectionPipeline; flow-scoped capture

On SpawnDev.ILGPU 5.4.17-local.1 (flow-scoped dispatch-plan recording).

### DETR family: D-FINE, RT-DETRv2 run and match onnxruntime; `DetrDetectionPipeline`; CUDA graph capture of large graphs

Reported by Riker (AssistZ, 2026-11-06), who wants Apache-2.0 detectors (D-FINE-S) in place of YOLOv8.

- **Three engine defects kept the DETR family from running or from matching onnxruntime** (all three exported by transformers / onnx-community):
  - `GraphOptimizer.StrengthReduce` turned `Add(x, 0)` / `Mul(x, 1)` into Identity whenever the constant had one element, ignoring its RANK:
    `Add([40,1,1], zeros[1,1,1,1])` is torch's rank promotion, and dropping it made D-FINE's anchor-grid Concat [3] instead of [4]. A rank-r constant
    now qualifies only when the other operand's rank is known and >= r (rank 0 always).
  - MatMul ignored ONNX's rank-1 rules (`[S,K] x [K] -> [S]`, `[K] x [K,N] -> [N]`): D-FINE's box integral `MatMul(softmax [1200,33], [33])` came out
    [1200,33] and became a batch of 33 two decoder layers later. One `MatMulOperator.OutputShape` now serves shape inference, the executor's runtime
    override and `FusedScaledMatMul`, which also stops striding a shared 2-D B per batch entry (it runs MatMul's own dense path).
  - `FuseLinearLayers` fused a following Clip and `FusedLinear` ran it as ReLU ("RELU6 approximation", wrong for every Clip): D-FINE's
    `Clip(-10, 10)` zeroed negative query embeddings (logits off by 4.05). Clip is no longer fused; an unknown FusedLinear activation throws. A Gemm
    with its own C no longer fuses with a following Add (the Add's bias was dropped).
  - Result against onnxruntime 1.26 (cat, 640): D-FINE-S logits max|diff| 9.5e-4, boxes 1.6e-5; D-FINE-N 9.9e-4 / 1.6e-5; RT-DETRv2-R18
    1.4e-4 / 6.4e-5 on WebGPU, the same on CUDA and OpenCL.
- **`DetrDetectionPipeline`**: the model's own preprocessing (PIL-exact stretch to 640, /255, no mean/std), sigmoid (query, class) pairs above a
  threshold, highest first, as transformers' `post_process_object_detection`, no NMS; an optional source rect (tile one uploaded frame with no copy);
  managed / TypedArray / GPU-view overloads; `EnableGraphCapture`. The per-query scan runs on the GPU (7 floats a query read back). D-FINE-S on the
  street picture gives transformers' 26 detections. D-FINE-S at 640 on an RTX 4070: **WebGPU 92 ms direct, 32.7 ms replayed** (1,326 dispatches;
  463 / 93 ms before the Split fix below), **CUDA 40 ms direct, 30 ms replayed**.
- **`ImagePreprocessKernel.ForwardPil`**: Pillow's `Image.resize(BILINEAR)` (antialiased when shrinking) bit for bit - coefficients in double as
  Pillow's `precompute_coeffs`, 22-bit fixed point, both passes with Pillow's uint8 rounding in one kernel; 0 of 95,232 bytes differ on CUDA,
  OpenCL and WebGPU. Hugging Face processors resize with PIL, and 4-tap bilinear is a sharper, aliased picture when shrinking 1920 -> 640.
- **Split** made one copy dispatch per (outer index, output): D-FINE-S's 10 Splits were 25,208 of a forward's 26,457 WebGPU dispatches (326 ms of
  463). One strided block copy per output now (`ConcatKernel.BlockCopy`), and the same for Concat with more than 4 inputs.
- **CUDA graph capture of D-FINE**: 22 operator sites (GridSample, Col2Im, DFT, STFT, CumSum, LRN, LpNorm, Trilu, ...) uploaded their params with a
  host `CopyFromCPU` per call, which synchronises the stream - illegal inside a capture. They use content-addressed, write-once device params now
  (`OperatorRegistry.ParamsView`). The broadcast scalar fast path under capture rented a pool buffer, swapped in an arena view and returned THAT
  ("ALIEN-RETURN"), leaking the rented one per call; dead outputs (e.g. TopK's unread values) were returned only at drains a CUDA capture suppresses.
  Either left the capture pass short of a buffer: **cuMemAlloc mid-capture, an access violation that killed the process.** A pool miss inside a CUDA
  capture now throws a named exception (the capture falls back to a direct forward) instead.
- **A graph capture belongs to the async flow that started it** (Riker, AssistZ, RX 590: a YOLOv8 capture recorded with the video and
  audio loops running took 280 dispatches where a quiet one takes 250, and the video loop's frame copy threw "cannot run while a WebGPU dispatch plan
  is recording"). SpawnDev.ILGPU 5.4.17 scopes a dispatch-plan recording to its flow (Data); here `GraphExecutor.SuppressDrains` /
  `UseCaptureParamSlots` / `KeepDrainsDuringCapture` and `FusedAttentionKernel.UseStableCaptureSlots` claim the flow that sets them and read true only
  there (one field read outside a capture), a second flow claiming while one holds them throws, and `ForwardGeneration` is per forward. Gate
  `Pipeline_YOLOv8_CaptureWithConcurrentLoop_RecordsOnlyItsOwnWork`: a second session detects in a loop throughout the recording and replays; the
  plan records the quiet count (250 = 250, with 9 loop frames during the recording) and replays the quiet answer. Red-checked on SpawnDev.ILGPU 5.4.16: the replay submitted a buffer the loop had freed
  ("used in submit while destroyed"). `Capture_Flags_AreScopedToTheirAsyncFlow` gates the flags alone. (A CUDA capture stays process-global by CUDA's
  rules: no other work may run during it.)
- GridSample refuses modes its kernel does not implement (nearest, bicubic, border, reflection) instead of running them as bilinear + zeros.
- Tooling: DemoConsole `MODELDIFF` (a whole model against onnxruntime outputs, optional capture), `ML_OPT_SKIP=<pass,...>` (skip optimizer passes, to
  bisect without a rebuild), `ML_OPT_TRACE=1` (print each FusedLinear rewrite), `Bench_DFineS_WebGPU_Profile` (per-op dispatches, capture vs direct).

## 5.8.6 - 2026-11-06 (nuget.org) - Q8_0 regrouped in place: browser decode +13%

Stable. Full sweep 7,555 passed, 0 failed; `Training_DecoderLora_OverQ8Grouped_MatchesNative` (LoRA over the regrouped layout vs the native one,
Qwen3-0.6B Q8_0: logits within 7.4e-5 where the adapter moves them 3.1 - 6.5) on CUDA, OpenCL and WebGPU. On SpawnDev.ILGPU 5.4.16 and SpawnJS 3.0.8.

- **Q8_0 regrouped in place on the device (`GGMLType.Q8_0G`; `GgufBatchDecoder.GroupQ8`, env GGUF_Q8_GROUPED=0 for the A/B).** The decoder regroups its
  Q8_0 matrices at load (`FusedDequantMatMul.RepackQ8_0Grouped`, in place, no extra memory): per 8 blocks (the same 272 bytes) the 8 fp16 scales as a
  16-byte header, then the 256 int8 values, so the quants read as 16-byte chunks instead of 32-bit words recombined across 34-byte blocks. Every reader
  handles it: the one-row GEMV (`GemvQ8_0GVecImpl`: a warp per 4 rows, a lane per 16 values), a word-wise kernel for 2-8 rows, the tensor-core prefill's
  dequantize, and `DecodeOf` (the tiled prefill GEMM, the embedding gather, the per-element fallback). Measured twice before building it
  (`Bench_Q8RepackedLayout_Gemv`: DRAM-cold slices of a 140 MB matrix, WebGPU timed by timestamped plan replay): WebGPU o-proj 281 -> 314, q|k
  302 -> 351, gate|up 363 -> 440, down 334 -> 405 GB/s; CUDA (against the Q8_0 vector kernel) 321 -> 340, 337 -> 386, 438 -> 442, 404 -> 423.
  End to end, Qwen3-1.7B Q8_0 on an RTX 4070: **Chrome WebGPU decode 147.4 -> 166.3 tok/s** (1,826-token prompt 130.6 -> 145.4), the GEMVs 5.16 -> 4.48 ms
  a token, the LM head 0.92 -> 0.69 ms; CUDA 163.3 -> 165.4 (interleaved A/B). Gate `Gemm_Q8_0G_MatchesOracle_AllRoutes` (device regrouping
  byte-exact; vector, word-wise, misaligned and prefill routes against the CPU oracle; CUDA, OpenCL, CPU, WebGPU).

- `GgufBatchDecoder.ProfileRecordedStepAsync()` (WebGPU diagnostic): the last recorded decode step's GPU floor and per-kernel GPU ms (timestamped replay),
  and `Bench_Qwen3_1_7B_WebGPU_DecodeStepProfile`. MEASURED (Chrome, RTX 4070, Qwen3-1.7B Q8_0, 5.8.5): decode 147.4 tok/s = 6.78 ms a token against
  6.53 ms of GPU time (345 dispatches), so browser decode is GPU-bound (AOT would not move it). The Q8_0 GEMVs are 5.16 ms of it (79%, ~355 GB/s of the
  4070's ~504; the LM head 0.92 ms), attention 0.53 ms (1.21 ms at an 1,826-token prompt), the norms 0.40 ms. `GemvQ8_0VecImpl` on WebGPU: 5.94 ms
  (slower; stays off there).

## 5.8.5 - 2026-11-06 (nuget.org) - in-place LoRA change fix for recorded decode steps; Q6_K vector GEMV

Stable. Full sweep 7,546 passed, 0 failed. On SpawnDev.ILGPU 5.4.16 and SpawnDev.SpawnJS 3.0.8. Confirmed on the consumer side by Data (SpawnDev.AI
lora-test on CUDA 10/10 with the graph on; the OpenCL session engine's one differing line is a near-tie: syn-30 step 3, logits 11.40754 vs 11.39705).

- **Fix: in-place LoRA changes on a decoder with recorded decode steps** (found by Data, SpawnDev.AI lora-test on 5.8.4): `GgufBatchDecoder.Lora`
  reset the prefix cache but not the recorded steps, so a CUDA graph or WebGPU plan kept replaying the previous adapter set's kernels and buffers
  (Data: 2 of 24 greedy tokens right after `Lora = null`; the WebGPU plans had the same bug since adapters at inference shipped). The setter now drops
  the recordings. Gate `Training_DecoderLora_SwapInPlace_DecodeMatchesFresh` (A, none, A, B against fresh decoders; red-checked: 1/24 on CUDA and WebGPU).
- **`GemvQ6_KVecImpl`** (`FusedDequantMatMul.Q6Vec`, GGUF_Q6_VEC=0; WebGPU only with `Q6VecWebGPU` until measured there): one-row Q6_K GEMV, a lane per
  16 values, four outputs a warp. Q4_K_M files keep ffn_down and the LM head in Q6_K. qwen3:1.7b Q4_K_M on CUDA: decode 180.9 -> 190.5 tok/s, long
  prompt 153.6 -> 160.5 (139.5 before 5.8.4; Ollama 273.4). Gate `Gemv_Q6KVec_MatchesOracle_AndIsTaken`.
- Packaging: a stable build fails unless `PackageReleaseNotes` starts with `v$(Version) ` (5.8.2 - 5.8.4 shipped 5.8.1's notes; found by Data).

## 5.8.4 - 2026-11-06 (nuget.org) - GGUF decode ~2x faster on CUDA (Q8_0), pipeline output leaks fixed, YOLO any size + graph capture

Stable. Full sweep 7,536 passed, 1 failed: `WebGPUTests.Vad_SpeechPad_MovesTheSegmentStartEarlier`, a NullReferenceException inside SpawnDev.ILGPU's
WebGPU shader creation (`WebGPUComputeShader` constructor), which no change here touches; the VAD tests rerun alone passed 11/11 twice (reported to the
SpawnDev.ILGPU owner). On SpawnDev.ILGPU 5.4.16 and SpawnDev.SpawnJS 3.0.8.
Headline (RTX 4070, qwen3:1.7b Q8_0 against Ollama 0.34.4 on the same GGUF, `tools/OllamaCompareBench`): CUDA decode 80.3 -> 164.8 tok/s (Ollama 191.5),
1,830-token prompt decode 70.9 -> 142.5 (176.7), prefill 1,265 -> 7,478 tok/s (16,141). WebGPU in Chrome 128-140 -> 145-147 tok/s.

- **Turing V6 GEMM** (`FusedDequantMatMul.EnableMmaSm75V6`, default on, `GGUF_GEMM_SM75_V6=0` = V5): the Turing V5 with XOR-swizzled 64-byte
  rows, so two stages take 32 KB and two blocks fit an SM's 64 KB of shared memory (V5's 40 KB fit one: 4 warps per SM). Bit-identical.
  MEASURED by Seven with Nsight on the RTX 2060: the V5 GEMMs were 79% of GPU time at ~17 TFLOPS. On the RTX 4070's Turing path: 43.0 -> 44.5
  (q / o), 48.0 -> 51.4 (down), 42.8 -> 48.6 (gate / up) TFLOPS; training step 2.04 -> 1.95 s, identical loss trajectory.
- **Turing V7 GEMM** (`FusedDequantMatMul.Sm75V7Mode`, default: reductions >= 8,192; env `GGUF_GEMM_SM75_V7=0` off / `1` every
  GEMM): 256 x 128 block tiles (85 FLOP per loaded byte vs 64). Seven's 2060 Nsight: its GEMMs are DRAM-bound (a 128 x 128 tile tops out
  near 21.5 TFLOPS at 336 GB/s; the K = 14,336 GEMMs ran ~14.5). Bit-identical. RTX 2060 step: V6 4,654 ms, V7 on the long reductions
  4,533, V7 everywhere 4,893 (identical losses).
- `KernelTimings` (env `GGUF_KERNEL_TIMING=1`, desktop): synchronized per-piece times inside the GEMM ops (dequant, packs, scale, GEMM),
  printed by `TrainLoraProbe --profile`; for machines without a profiler.
- **LLM decode and prefill vs Ollama (qwen3:1.7b, RTX 4070)**. New `tools/OllamaCompareBench`: Ollama 0.34.4 (llama.cpp) and our engine on the SAME
  GGUF blob, prompt and settings (short and ~1,830-token prompts, greedy and top-p, 256 tokens, median of 3), Ollama unloaded before ours runs; and
  `Bench_Qwen3_1_7B_VsOllama_Rate` for the browser lanes. Baseline, Q8_0 on CUDA: decode 80.3 tok/s against Ollama's 191.5 (long prompt 70.9 / 176.7),
  prefill 1,265 against 16,141; WebGPU in Chrome 140.8 (long 127.3). Nsight: the Q8_0 GEMVs ran ~200 GB/s, the decode attention 2 ms a token (a
  thread per key walking its K row serially), the LM head 1.6 ms. Changes, each A/B'd on CUDA (the others on):
  - **`GemvQ8_0VecImpl`** (`FusedDequantMatMul.Q8Vec`, GGUF_Q8_VEC=0): one-row Q8_0 GEMV, a lane per block pair (17 aligned word loads), 64 inputs as
    sixteen float4 loads shared by four outputs a warp. Decode 87.8 -> 148.1 tok/s. Off on WebGPU (`Q8VecWebGPU`): no gain measured there (Dawn's
    compiler already makes the word-wise kernel fast; WebGPU run-to-run noise is about 5%). Gate `Gemv_Q8Vec_MatchesOracle_AndIsTaken`.
  - **Decode attention** (`GgufBatchDecoder.AttentionIlp`, GGUF_ATTN_ILP; default CUDA / OpenCL): `AttnPartialGqaIlpImpl`, chunks wholly past the
    position leave at once (through `Group.BarrierOr`, uniform in WGSL), K / V loads issued ahead of their FMAs. Same sums, same order:
    bit-identical. Decode 133.9 -> 148.1 (long prompt 107.1 -> 128.1).
  - **CUDA graphs for decode steps** (`GgufBatchDecoder.CaptureCuda`, GGUF_BATCH_CUDA_GRAPH=0): a step's kernels recorded once per (live sequences,
    temperature) and replayed with one `cuGraphLaunch`; the capture records without running, so the real step's results stand. 142.6 -> 148.1.
    `InvalidateCapturedSteps()` for callers that flip a static kernel switch; a grown penalty window now invalidates captured steps too (it did not).
  - **Q8_0 prefill on the tensor cores** (`FusedDequantMatMul.EnableMmaQ8`, GGUF_GEMM_MMA_Q8=0; CUDA sm_75+): rows dequantized to f16, then the
    K-quants' scratch GEMMs. 1,830-token prefill 1,265 -> 7,478 tok/s. Gate `Gemm_MmaQ8_0_MatchesOracle_AndIsTaken`.
  After (CUDA, Q8_0): decode 148.1 (Ollama 191.5), long-prompt decode 128.1 (176.7), prefill 7,478 (16,141). Data's consumer check (SpawnDev.AI.Server
  chat-bench, AiChatEngine, 5.8.4-local.1): 82.5 -> 148.0 tok/s at a 26-token prompt, 71.9 -> 123.5 at 1,602 tokens, greedy text byte-identical to 5.8.3.
  Second round (Nsight on the new step: 6.5 ms a token, Ollama 5.2):
  - **`GemvF16VecImpl`** (`FusedDequantMatMul.F16Vec`, GGUF_F16_VEC=0): one-row F16 GEMV, a lane per 8 values. Ollama's qwen3:1.7b Q8_0 file holds an F16
    attn_v, which ran on the per-element kernel (~150 GB/s, 0.78 ms a token). 157.4 -> 163 tok/s. Gate `Gemv_F16Vec_MatchesOracle_AndIsTaken`.
  - **RMSNorm reductions** (`RMSNormFused`, `AddRMSNormFused`): the group's partials reduce by a shared-memory tree to 32, then thread 0 adds those in f64;
    thread 0 used to add all 256 alone (11.3 us of a one-row 2,048-wide norm, two a layer). Float-rounding-level change.
  - **Attention merge reads live chunks only** (bit-identical) and 64-key chunks by default with `AttentionIlp` (128 / 64 / 32 keys: 163.1 / 164.8 / 166.8
    tok/s short, 138.1 / 142.5 / 134.6 long). Gates: the batch decoder's model tests
  (greedy vs generator, GQA vs per-head, F16 cache, prefix reuse, top-k, device draws, route change) on CUDA, OpenCL and WebGPU, 84 passed.
- **Fix: `ObjectDetectionPipeline` at input sizes other than 640** (reported by Riker from AssistZ): it passed no detection count to
  `YoloPostProcessor.Process`, whose default is 8400 (the anchors at 640), so a 320 input threw IndexOutOfRangeException. The count now comes from the
  head's shape ([1, 4 + classes, N]: 2100 at 320), and `Process` rejects a count its output cannot hold with an ArgumentException naming the right one.
  Gate `YoloPostProcessor_DetectionCountFollowsInputSize`. (The hub's yolov8n export bakes 640 into five head constants: a separate model limit.)
- **`ObjectDetectionPipeline.EnableGraphCapture`** (opt-in; asked for by Riker, AssistZ): the detector's forward recorded once per input size and replayed
  per frame (`Graph.SessionGraphCapture`: a WebGPU dispatch plan, a CUDA graph), with `CaptureStatus`. MEASURED (RTX 4070, YOLOv8n, street sample,
  median of 3 frames after warm-up): WebGPU in Chrome 53.3 -> 23.6 ms (250 dispatches replayed), CUDA 25.2 -> 9.2 ms; the same 14 detections.
  Opt-in because a GPU-bound card gains nothing and the recording pins memory (CLAP on Riker's RX 590). Gate `Pipeline_YOLOv8_GraphCapture_MatchesDirect`.
  Riker's RX 590 (AssistZ, Chrome WebGPU, 5.8.4-local.1, 80 frames a setting, off / on / off again): 640 129.5 / 55.0 / 128.8 ms, 320 ~92 / ~36 ms;
  a frame's four inferences ~520 -> ~230 ms. The capture's GPU memory cost there is still to be measured, so it stays opt-in for now.
- **Fix: pipelines leaked one output set per run** (found by Riker on AssistZ: YOLOv8n without capture grew Chrome's GPU memory ~4.3 MB per inference,
  65 -> 1,449 MB over 320, still rising). A session's outputs are pool-rented and, outside the decode loops, returned only by
  `InferenceSession.ReturnOutputs` or `OutputsLiveUntilNextRun`; 23 pipelines did neither. Reproduced on the RTX 4070 (WebGPU): one 4 MiB rent per
  frame never returned (+120 MiB over 30 frames); after the fix flat (64.6 MiB, +0 rents). Now returned once read: object detection, classification,
  pose, background removal, super-resolution, style transfer, zero-shot (CLIP), DINOv2, face detection and recognition, Smart Turn, speaker embedding,
  Silero VAD, CLAP; `OutputsLiveUntilNextRun` on text classification, text generation, TTS encoder / vocoder, the Whisper encoder, Image3D and the
  DDPM UNet. `SessionGraphCapture.LastRunReplayed` tells a caller whether it owns the outputs (a replay's belong to the capture). Gate
  `Pipeline_YOLOv8_DirectFrames_DoNotGrowDeviceMemory` (WebGPU buffer accounting over 40 frames).
- Two structural gates (`GgufBatchDecoder_ChunkedPrefill_MatchesOneForward`, `GgufBatchDecoder_FlashPrefill_MatchesThreeKernelPath`) pin the f32 GEMM: they
  compare chunkings and attention kernels, and the Q8_0 tensor-core prefill's f16 operands move their logits 0.007-0.03 apart.
- **Demo: /train verified live** (GitHub Pages, Chrome, WebGPU): 6 drawings per class through the page, trained in 1.2 s, 30 of 30 new drawings right.
  Its panels now wrap instead of squeezing the results column when the content area is narrow.
- `TrainableModel.UseAdam(beta1, beta2)`: Adam (bias-corrected, the existing `TrainingKernels.AdamUpdate`) instead of plain SGD; the
  learning rate passed to the train step becomes Adam's step size. Call before `Build`. SGD stays the default.
- **Demo: Draw to Learn (/train) now learns.** MEASURED by the new gate `Training_DrawToLearn_ClassifiesNewDrawings` (the page's own code
  in `Demo.Shared/Games/DrawToLearn`, hand-drawn-like circles, squares and triangles, 6 per class, 120 new ones classified): the former
  recipe (10 x 10 average of the whole canvas, 784-64-N, 50 SGD steps at 0.01) scored 36 to 50% over 7 seeds, near chance (33%); the
  new one 95.0 to 99.2%: drawings cropped to their strokes, scaled to 28 x 28 and blurred, 47 rotated / stretched / shifted copies each,
  784-128-N with 200 Adam steps (~0.4 s on CUDA). The page also takes touch and pen input, honours the backend picker (WebGPU, WebGL,
  Wasm), starts with a class selected and three classes, and retrains on demand.
- **Demo: home page rewritten** around the flagship demos (Text to 3D, image generation, the video studio, chat, many answers one vote,
  speech, Draw to Learn) with status badges from `Docs/DEMO_AND_MODEL_STATUS.md`, what the library can do today (generative models, LLMs,
  LoRA training, speech, formats), measured times, and the backends. The stale roadmap (image generation and 3D listed as planned) is gone.

## 5.8.3 - 2026-11-05 (nuget.org) - LoRA training 2.5x faster again (4.5 -> 1.78 s per step); Turing; faster prefill

Stable. Full sweep 7513 passed, 0 failed. On SpawnDev.ILGPU 5.4.16 (`Unsafe.AsPointer` in kernels gives inline PTX shared-memory
addresses for `ldmatrix` / `cp.async`) and SpawnDev.SpawnJS 3.0.8.

- **Training speed**: the llama3.1:8b LoRA step at 1,600 tokens (rank 16 q/k/v/o, checkpointed, RTX 4070) 4.5 s -> 1.78 s; RTX 2060 (Turing)
  31.5 s -> 10.45 s by 39d5fc8b (later items not yet measured there). Gradients unchanged (directional derivative 3.8e-4 - 1.1e-3).
  - **Fused (flash) attention backward** (`BackwardKernels.UseFlashAttentionBackward`, default on, head dim 128, CUDA sm_75+): two generated
    kernels (`tools/llm-bench/gen_mma_flash_attn_bwd.py`) keep the scores in registers instead of ten memory passes over [heads, Sq, Skv] fp32
    matrices, and skip the causal / window blocks no row can see. Deterministic (no atomics). Same numerics: bf16 operands on sm_80, f16 on
    Turing with a power-of-two scale (per query row for dQ, per tensor for dK). FusedAttentionGrad 548 -> 94 ms per step; the 384 MiB score
    buffers are gone. Gate `Backward_Attention_Flash_MatchFp32` (causal, kv offset, dout x 1e-6, sliding window, non-causal, G 2 and 4; bf16
    <= 4.5e-3, f16 <= 5.0e-4 vs fp32; red-checked).
  - **Fused LoRA projection** (`GraphAutograd.FusedLora`, default on, ranks that are a multiple of 8): `AddLora` emits one LoraLinear node
    (y = yBase + scale (x A_T) B_T, keeping xa) instead of MatMul, MatMul, Mul, Add; its autograd is one LoraLinearGrad (dx, dA_T, dB_T) instead of
    Mul, two Gemm transA (one through a materialised 1600 x 4096 transpose), MatMulGradInput through a transposed B and a scale pass. Split-K
    dots with an ordered reduction (deterministic), 16-byte loads, four rows per thread in the combine. LoRA kernels ~290 -> ~79 ms per step;
    step 2.29 -> 2.09 s. Gate `Training_FusedLora_MatchesFourOpForm` (loss, logits and all 28 gradients vs the four-op form at ranks 8 / 16,
    with and without checkpointing; all six backends; red-checked).
  - **Gradient sums folded into the producing node** (`GraphAutograd.FuseGradientSums`, default on): a sum whose part comes from
    MatMulGradInput or LoraLinearGrad passes the running sum in as an accumulate input, added in the GEMM / combine epilogue
    (`MmaGemm.Kernel{Bf16PackedV4,F16Sm75PackedV2}Acc`), instead of a full-size Add node. Bit-identical (tested bitwise; the 8B loss trajectory
    is unchanged to the last digit). Step 2.09 -> 2.05 s, -218 MiB VRAM.
  - **Attention backward GEMMs on tensor cores** (`BackwardKernels.UseTensorCoreAttentionBackward`; the materialised path, now the fallback for
    head dims other than 128).
  - **Tensor-core GEMMs rebuilt**: packed 16-bit operands, double-buffered tiles, 64-bit fragment loads, then `cp.async` + `ldmatrix` (V4) and
    column-major block order (the large operand is read from DRAM about once); K-quant prefill GEMMs V2 / V3 (256-row tiles); nibbles to
    float without I2F; Q4_K / Q6_K transpose-dequant decoding 4 values per scale read. All bit-identical to the kernels they replace.
  - **V5 tensor-core GEMM** (`FusedDequantMatMul.EnableMmaV5`, sm_80+, `GGUF_GEMM_V5=0` = V4): 4 warps of 64 x 64 per 128 x 128 block instead
    of 8 warps of 64 x 32 (a third less shared-memory traffic per FLOP); bit-identical (same MMAs per output, same K order). llama3.1:8b
    shapes: 43.7 -> 46.0 (q / o), 49.4 -> 52.0 (down), 45.4 -> 48.4 (gate / up) TFLOPS. Step 2.01 -> 1.94 s.
  - **V6 tensor-core GEMM** (`FusedDequantMatMul.EnableMmaV6`, sm_80+, `GGUF_GEMM_V6=0` = V5): three cp.async stages with XOR-swizzled
    64-byte rows (3 stages fit 48 KB of static shared memory); bit-identical. +1.5 - 4% over V5; step 1.94 -> 1.875 s.
  - **Flash prefill attention with ldmatrix** (`MmaFlashPrefill.KernelLdm` / `KernelLdmSm75`, now used by the batch decoder's prefill and
    the training forward): K and V fragments by ldmatrix / ldmatrix.trans instead of scalar shared loads, V staged untransposed. Bitwise
    the previous kernels (asserted). 1,600 tokens x 32 heads on an RTX 4070: 0.903 -> 0.662 ms (sm_80), 0.815 -> 0.758 ms (Turing form).
  - **Sibling projections as one GEMM** (`GraphAutograd.GroupSiblingProjections`, MatMulGroup, `FusedDequantMatMul.ForwardGroup`): q | k | v
    and gate | up (forward and recompute) dequantize side by side into one f16 scratch, pack their shared input once, and run one V6 GEMM
    whose epilogue writes each output's columns into its own tensor (`MmaGemm.KernelF16PackedV6Split`). k and v alone (N = 1024) filled
    ~1.1 waves at 31 TFLOPS. Bit-identical to separate MatMuls (tested bitwise; red-checked); anything else falls back to the MatMul op.
    Step 1.863 -> 1.81 s.
  - **SwiGLU in the gate | up GEMM** (GateUpSwiGLUDown, `GraphAutograd.FuseSwiGLUDown`, `FusedDequantMatMul.ForwardGateUpSwiGLUDown`):
    in the checkpointed forward, where nothing else reads gate / up / SwiGLU, gate and up are dequantized row-interleaved so the GEMM epilogue
    (`MmaGemm.KernelF16PackedV6SwiGLU`) writes silu(g) u as the down GEMM's packed f16 input. Bit-identical (tested bitwise; red-checked).
  - **Turing V5 GEMM** (`FusedDequantMatMul.EnableMmaSm75V5`, default on; `GGUF_GEMM_SM75_V5=0` = PackedV2): 64 x 64 warp
    tiles with ldmatrix and register-staged double buffering, bit-identical to PackedV2; with it on, Turing also runs the sibling-projection
    groups and the gate | up SwiGLU epilogue (`KernelF16Sm75PackedV5Split` / `SwiGLU`). Through the Turing path on an RTX 4070: training
    step 2.18 -> 2.02 s, identical loss trajectory. RTX 2060 (Seven): 5,804 -> 5,564 ms per 1,600-token step, identical loss and
    gradients (10.45 s at 39d5fc8b).
  - **Scratch memory**: buffers a growth replaces are freed after every training step (`InferenceSession.ReleaseRetiredScratch`; they were
    held until the session was disposed), and the training scratch grows to the need plus an eighth instead of the next power of two.
  - `TrainLoraProbe --labeled N` (only the last N positions labelled, like a chat answer) and A/B switches `--no-group --no-fused-lora
    --no-sums --no-scratch`. 2,560 tokens with a 200-token answer: 2.65 s per step on an RTX 4070.
  - **Scratch-operand K-quant GEMM** (`FusedDequantMatMul.EnableMmaScratch`, M >= 512, f16 weight <= 256 MiB): the weight is dequantized once
    to f16 with the GEMM's own decode helpers (bit-identical words), then the 16-bit V4 GEMM.
  - **Turing (sm_75)**: f16 tensor-core input gradient with a device power-of-two scale, the Sm75 flash attention forward, and the Turing
    variants of every kernel above (`FusedDequantMatMul.ForceSm75Mma` runs them on newer cards for tests).
  - Row statistics (attention, RMSNorm backward, cross-entropy) one group per row.
  - **Dequantize at bandwidth**: the scratch GEMM's Dequant{Q4K,Q6K}F16 store two 16-byte vectors per thread (Q4_K 4096 x 14336: 806 -> 346 us), and
    the backward's Q4_K / Q6_K dequant-transpose runs 64 x 64 tiles with packed 32-bit stores and 16-value decodes (the block header and
    scale once, the nibbles as 16-byte reads) (`BackwardKernels.UseDequantTranspose64`; 4096 x 14336 Q4_K ~666 -> ~300 us). Both
    bit-identical (the training loss trajectory is unchanged to the last digit; the test compares dx bitwise). Step 2.35 -> 2.29 s.

## 5.8.2 - 2026-11-05 (nuget.org) - LoRA training on GGUF models (4.8x faster), DINOv2 image embeddings, ONNX Resize fix

Stable release of everything since 5.8.1: this section plus 5.8.2-local.11 and 5.8.2-local.10 below. Full sweep 7500 passed, 0 failed.

- **Training speed**: a llama3.1:8b LoRA step at 1,600 tokens (rank 16 q/k/v/o, checkpointed, RTX 4070) 21.7 s -> 4.5 s; the Vertex v2.1
  run (1,225 lines) trained in 2.06 h where v1 (755 lines) took 9 h. Gradients unchanged (directional derivative 1.3e-3 - 1.9e-3).
  - **Attention backward as batched GEMMs** (`BackwardKernels.UseGemmAttentionBackward`, default on, not WebGL): S = Q K^T, the row
    statistics from S, P, dP, dS and dQ / dK / dV on the register-blocked batched matmul in fp32, per chunk of query heads within
    `GemmAttentionScoreBudgetBytes` (384 MiB); GQA heads summed into their kv head. 9.26 -> 0.94 s per step.
  - **Input gradient through quantized weights on tensor cores** (`BackwardKernels.UseTensorCoreQuantT`, CUDA sm_80+): W decoded and
    transposed once per call to bf16, then the bf16 MMA GEMM (bf16 for its fp32 exponent: gradients sit below f16's range). 8.48 -> 1.13 s.
  - **Training forward attention on the tensor-core flash kernel** (`GraphAutograd.TensorCoreForwardAttention`): a training graph's
    FusedAttention nodes are marked `train_tc` and run the batch decoder's MmaFlashPrefill (hd 128, causal). Inference graphs unchanged.
  - Gates: `Backward_Attention_MatchesFiniteDifference` (GEMM / blocked / per-element), `Backward_MatMulTransposedQuant_TensorCores_MatchReference`
    (2.5e-3 vs float64, also at dy x 1e-7), `AttnOp_FusedAttention_TrainTensorCore_MatchesCPU` (2.8e-4); each red-checked.
- **TrainLoraJsonl**: v2 data (tool-choice-only dev lines, `--exclude-source`, per-file and per-tool scores, `--dry-run`), `--progress`,
  `--save-every` checkpoints, `--gpu-share` (live via `<out>/gpu-share.txt`), NaN-safe train log. `TrainLoraProbe --no-tc --no-gemm-attn`.
- `Dinov2EmbeddingPipeline.Dim` is set at load from the compiled output shape (it read 0 until the first embed; Riker). The gate asserts it.

## 5.8.2-local.11 - 2026-11-04 (local feed) - DINOv2 image embeddings; ONNX Resize scales fix; faster LoRA at inference

- **LoRA q|k|v and gate|up in one launch** (`LoraRuntime.FuseAdjacent`, default on; `ApplyAdjacent`): the batch decoder's fused q|k|v and
  gate|up outputs take their adapters as ONE packed down + up launch instead of one pair per projection. Bit-identical to per-projection
  (`Training_DecoderLora_MatchesTrainingForward` compares both; red-check: a wrong part offset differs by 4.05). Parts without an adapter
  fall back to per-projection. SmolLM2-360M, r16 on all 7 projections, RTX 4070 shared with a training run: decode 45.0 / 41.0 tok/s fused
  vs 37.8 unfused (base 52).
- **LoRA prefill as a GEMM** (`LoraRuntime.PrefillGemm`, from `PrefillGemmRows` = 16 rows): x A^T runs on the tiled `MatMulKernel` instead
  of one reduction group per value. Same setup, 512-token prompt: first token +107 / +51 ms over base, vs +153 ms without (noisy: shared GPU).
- `tools/LoraDecodeBench`: `--unfused`, `--no-prefill-gemm`.
- **ONNX Resize, scales form (fix)**: with a constant `scales` input, linear and cubic Resize mapped source coordinates with out / in
  instead of the GIVEN scale. They differ whenever in x scale is not an integer: DINOv2 interpolates its 37 x 37 position embedding to
  16 x 16 at scale (16 + 0.1) / 37, and our tokens were 5% off onnxruntime (max 0.93 at |token| 18.7); now 7.9e-5. The linear path also
  routes `asymmetric` and `pytorch_half_pixel` now (they fell through to half_pixel). The sizes form is unchanged. Resize / depth / CLAP /
  YOLO / style / CLIP tests on CUDA, OpenCL, WebGPU: 261 passed, 0 failed.
- **DINOv2 image embeddings** (`Dinov2EmbeddingPipeline`, `SmallRepo` / `BaseRepo` = Xenova/dinov2-small / -base ONNX of facebook/dinov2,
  Apache-2.0, mirrored on the models host): RGBA in, GPU preprocessing as the checkpoints' processor (antialiased bicubic short edge 256,
  center crop 224, ImageNet normalisation), out a pooled L2-normalised descriptor (CLS + mean patch token, the DINOv2 paper's feature) and
  the patch tokens on request. For place retrieval (AssistZ). Gate `Dinov2_Small_MatchesOnnxRuntime` (+ `Dinov2_Base_`, HeavyModel) against
  onnxruntime (`tools/gen_dinov2_reference.py`): tokens 1e-4 relative, end-to-end descriptor cosine 0.9999 from RGBA, street vs cat 0.002.
  Warm 970 x 646 frame to descriptor on an RTX 4070 shared with a training run: small 21 ms CUDA / 36 ms WebGPU, base 40 / 42 ms.

## 5.8.2-local.10 - 2026-11-04 (local feed) - training at real lengths; LoRA at inference on both engines; two leaks and a Wasm race fixed

- **GraphExecutor leak (fix)**: outputs an operator produces but the NODE does not name (an optional output the graph did not ask for;
  ONNX "" outputs) were rented every run and never returned, all under the shared pool name "_anon_{i}". MEASURED on the training graph
  (SoftmaxCrossEntropyLoss's optional log_prob): +1 device allocation and +32 MiB per step, without end; any ONNX model with an unused
  optional output leaked the same way per forward. Now a node-unique pool name and the dead-output release.
  `Training_StepsDoNotGrowThePool` (+0 over 5 steps; red +5).
- **GatherND on Wasm (fix)**: the operator disposed the previous call's params buffer per call, so a GatherND still queued on the Wasm
  worker pool read freed memory ("[GE node-192 sync] Arg_NullReferenceException" on MoveNet once the stable node order put two GatherNDs
  together; per-op sync passed). Now content-addressed, write-once params (Kernels.ContentParamBuffers). The recurrent operator's scratch
  grow retires the old buffer instead of disposing it (same hazard). `Diagnostic_MoveNet_StableVsFifoOrder`: all four combinations pass.
- **`GenerationResult.StopTokenId`** (both engines): the id that ended a generation (EOS / stop token; null for length, stop string,
  cancel), so a training pair appends the end-of-turn id the model actually emitted. Asked by Data / Seven.
- **Training speed**: register-blocked transposed-quant matmul (64 x 64 tiles, 4 x 4 per thread) and blocked attention backward
  (8 rows / keys per iteration): a llama3.1:8b training step at 1,600 tokens ~66 s -> 21.7 s on an RTX 4070 (profiled with
  `tools/TrainLoraProbe --profile`).
- Full default sweep 7495/0.

- **`GraphCompiler`'s topological sort is STABLE**: among ready nodes, the one earliest in the given list runs first, so a list that is already a
  valid order (ONNX files, GGUFGraphBuilder) is kept exactly. FIFO scheduled every node as soon as its inputs existed, which pulled the training
  graph's recompute nodes into the forward pass. Values are unchanged; the schedule follows the producer's order.
- **Activation checkpointing** (`LoraOptions.CheckpointLayers`, GraphAutograd `checkpointLayers`): each decoder layer's forward is re-emitted
  before its backward, so only layer inputs persist. smollm2:360m at 512 tokens: same loss and gradients, +2.06 vs +2.97 GB, 3.3 vs 3.75 s/step.
- **Loss on labelled positions only** (`LoraOptions.LossOnLabeledPositionsOnly`): the LM head runs on the gathered rows that carry a label, never
  forming full-vocabulary logits for every position (new `GatherRowsGrad` op). Same loss and gradients as the full path vs torch.
- **Gradient accumulation**: `GgufLoraTrainer.AccumulateAsync` / `ApplyAsync` (one AdamW step on the mean of a batch's gradients).
- **LoRA at inference on BOTH engines**: `GgufGenerator.CreateAsync(..., lora: LoraAdapterSet.Load(safetensors, adapter_config.json))` - a
  `LoraRuntime` on the batch decoder, the adapters inserted into the graph on the session engine; `GgufGenerator.Lora` swaps adapters on a
  resident batch-decoder model (forgets the prefix cache). Both engines generate the same tokens with the same adapter (CUDA/OpenCL/WebGPU);
  the decoder with adapters reproduces the training forward on every projection type (fused q|k|v and gate|up included).
- **llama3.1:8b on an RTX 4070** (checkpointed, rank 8 q/v): 512 tokens 14.5 s/step, 1,024 tokens 24 s/step; gradients checked by directional
  derivative at each length; the decoder with the trained adapters matches the training forward (6.6e-3 on logits up to 8).
- **Tools**: `tools/TrainLoraJsonl` (format-3 JSONL with prompt_ids/target_ids -> PEFT adapters; dev loss; greedy generation eval through
  GgufGenerator, per engine), `tools/LoraDecodeBench` (decode tok/s with and without an adapter), `tools/TrainLoraProbe` (`--checkpoint`, `--labeled-only`).

## 5.8.2-local.9 - 2026-11-04 (local feed) - real training: graph autograd + LoRA; GeneratedTokenIds

TJ (via Seven): "Training is something we have promised in SpawnDev.ILGPU.ML since day 1 and it is currently VERY limited in that area, and I would
like to change that." Plan and measurements: `Plans/training-autograd-lora-2026-11-04.md`.

- **Graph autograd** (`Training/GraphAutograd.cs`): reverse-mode differentiation as a graph rewrite. The backward pass is appended to the forward
  graph as ordinary nodes and runs on the same executor and kernels, on every backend. Rules for the llama-family op set (Add, Mul, MatMul,
  Reshape, RMSNormalization, AddRMSNorm, SwiGLU, RoPE incl. rope_freqs, FusedAttention with GQA / causal / window / kv offset, Gather); an op on
  the gradient path without a rule throws. `CreateFromGGUF` / `CreateFromGGUFStreamAsync` / `CreateFromGGUFFileAsync` gain a `graphTransform` hook.
- **Gradient ops** (`Operators/TrainingOperators.cs`, `Training/BackwardKernels.cs`): RMSNormGrad, SwiGLUGrad, RoPEGrad, FusedAttentionGrad
  (blocked shared-memory kernels for long prompts), SoftmaxCrossEntropyLossGrad, MatMulGradInput (dx through a FROZEN weight in any loaded form:
  GGUF-quantized blocks decoded in-register by a tiled kernel, low precision, f32). Each checked against central finite differences of a float64
  CPU forward on all 7 lanes.
- **LoRA** (`GgufLoraTrainer`, `LoraAdapterFile`, `LoraRuntime`): PEFT semantics and files (adapter_model.safetensors + adapter_config.json; Python's
  safetensors reads them), AdamW in torch.optim.AdamW's order, `CreateFromFileAsync` for models past 2 GB. `GgufBatchDecoder.Lora` applies adapters
  UNMERGED at inference (merging a rank-r delta into Q4_K blocks would requantize it away).
- **Parity**: one step on a tiny llama equals float64 torch on all 7 backends (loss, every adapter gradient ~1.5e-6 relative, AdamW 1.2e-7);
  12 AdamW steps on smollm2:360m match float64 torch at every step within 1.3e-5 (CUDA, OpenCL); llama3.1:8b Q4_K_M on an RTX 4070: directional
  derivative 2.4e-4, loss 12.66 -> 11.48 in 3 steps at seq 128, 6.5 s per step, +5.8 GB VRAM; the decoder with the trained adapters reproduces the
  training forward (max |diff| 9.3e-3 on logits up to 8.5).
- **`SoftmaxCrossEntropyLoss` op (fix)**: now on the device and per the ONNX spec: `ignore_index` honoured and the mean taken over the rows NOT
  ignored (it read the logits back to the host and divided by every row).
- **`GenerationResult.GeneratedTokenIds`** (both engines): the ids the model generated, the terminating stop / EOS token excluded. Asked by Data
  for exact training pairs (re-encoding generated text does not reproduce non-canonical tokenizations).

## 5.8.2-local.8 - 2026-11-04 (local feed) - FusedLinear split-K; CLAP capture opt-in

- **`ClapAudioClassifier.EnableGraphCapture` is now OFF by default (memory; reverses local.7)**: Riker measured local.7 on an RX 590 in Chrome: bit-identical, but no speedup (median 74.4 -> 73.9 ms per event; the card is GPU-bound and a replay only removes host encoding work) and +700 MB of Chrome GPU memory, one-time and flat. Reproduced on the RTX 4070 by the reworked `Bench_ClapAudioTower_CaptureVsDirect`, which now reports the capture's ONE-TIME cost (it only gated growth after capture before): +323 MiB storage / +4,937 buffers / +2,727 pool allocations recorded without drains (WebGPUGraphCapture pins every intermediate of the recorded pass, and capture runs drop planned reuse so the warm passes fill size buckets). New `SessionGraphCapture.KeepDrains` (per instance) records with the forward's drains: +132 MiB / +2,876 / +666, still bit-identical; the classifier uses it when capture is opted into. With split-K, capture gains nothing on CUDA (11.3 vs 11.5 ms) and 32.7 -> 23.7 ms on WebGPU (4070). Open: record under the planned-reuse slots so a capture costs what a direct forward does.

- **`FusedLinear` split-K for GEMMs with few output tiles (speed)**: a register-blocked GEMM with fewer than 64 output tiles of 64x64 and K >= 512 now splits the K reduction across groups (S chosen from the shape only, 2..~11) and sums the partials in a fixed order with the bias and activation in a second pass. Found with the new `Bench_ClapAudioTower_OpProfile`: FusedLinear was 51% of CLAP HTSAT's GPU time and its worst node (M=64, K=3072, N=768: 12 tiles on a 46-SM card) ran at ~0.46 TFLOPS. Interleaved A/B in one process (RTX 4070, median of 6 rounds): WebGPU in Chrome direct forward 42.0 -> 32.0 ms; CUDA FusedLinear GPU time 5.81 -> 4.30 ms (the CUDA direct forward is host-bound: 11.8 -> 11.7 ms); captured WebGPU replay 22-23 -> 20.0 ms. Not bit-identical to the unsplit sum (embedding max |diff| 5e-7). `FusedLinearKernel.SplitK` (default on) is the A/B switch; the scratch is grow-only, never allocated while a capture is recording, and released with the operator. `FusedLinear_SplitK_MatchesCpu` (double reference, seven shapes incl. ragged edges and the no-split cases) 4/4 on CUDA/OpenCL/WebGPU/Wasm; red-check (reduce drops the last partial) fails at 0.8 relative error.

## 5.8.2-local.7 - 2026-11-04 (local feed) - CLAP audio-tower capture

- **`ClapAudioClassifier` replays its audio tower (speed)**: the tower's input is always [1,1,1001,64], so it is recorded once (`SessionGraphCapture`: a CUDA graph on CUDA, a dispatch plan on WebGPU) and replayed for every later clip. `EnableGraphCapture` (default on) and `AudioCaptureStatus`. `Bench_ClapAudioTower_CaptureVsDirect` (RTX 4070, two runs, steady state): CUDA 16.7-17.0 -> 12.9-13.6 ms per forward (1.23-1.32x), WebGPU in Chrome 40.4 -> 22.3-23.4 ms (1.73-1.81x), one-time setup 0.7 s / 1.6-1.7 s; replayed embeddings bit-identical to the direct forward on two clips; 100 replays: pool allocations +0, live WebGPU buffers +0. All CLAP tests 22/0 on CUDA, OpenCL and WebGPU with it on (OpenCL has no capture and runs direct).

## 5.8.2-local.6 - 2026-11-04 (local feed) - PadKernel params-buffer leak

- **`PadKernel` leaked a parameters buffer per call (memory)**: every Pad allocated a fresh params buffer and kept it until the kernel was disposed (to dodge a params race under async Wasm dispatch). Found by Riker in AssistZ with `WebGPUBufferAccounting.TopCreationSites`: 12 x 88-byte buffers per CLAP forward, +3,600 live buffers over 300 audio events, Chrome's dedicated GPU memory +0.95 MB per event (on local.3 too: not new). The buffers are now cached by CONTENT, as `TransposeKernel` already did: each is written once and never overwritten, so the race stays impossible, and a fixed-shape workload allocates each distinct pad once. `Bench_ClapAudioTower_PoolPeak` now also gates every live WebGPU buffer (`WebGPUBufferAccounting.LiveBufferCount`), not only the pool's: +0 over 200 forwards; red with the old PadKernel (+2,400). Pad tests 135/0 on all six lanes.

## 5.8.2-local.5 - 2026-11-04 (local feed) - planned reuse on WebGPU, ZipVoice leak fix, ReferenceAttention guard

- **Planned buffer reuse on WebGPU too (memory, browser)**: `GraphExecutor.PlannedReuseOnWebGPU` (static, default on; environment variables do not reach Blazor WASM). Both WebGPU captures set `UseCaptureParamSlots` for their whole window, so a capturing executor's plan is dropped as on CUDA; outside captures a plan gives rent k the same slot buffer every run (more stable buffer identity than the buckets, for the bind-group cache). ReDimNet2-B6 in Chrome WebGPU: steady-state pool 682 -> 372 MiB, embeddings bit-identical (`Bench_SpeakerEmbedding_PoolPeak` now runs on WebGPU). Gate: the WebGPU lane, 1,076 passed / 0 failed. WebGL / Wasm stay on the buckets.

- **ZipVoice: per-utterance leak fixed; control-flow capture measured faithful and fast (memory + speed)**: `IlgpuZipVoiceGraphs` read back the encoder's `text_condition` and the vocoder's `mag` / `x` / `y` and never returned them to their sessions - +4 device allocations every utterance, capture or not (found with the new harness `ZIPVOICE_REPEAT=N`; now flat). With `AllowControlFlowCapture` the decoder capture is LIVE in the real pipeline and the captured render equals the direct one in 0 of 73,216 samples (it differed in ALL samples when first tried on 2026-09-03). Steady state for a repeated utterance length on CUDA (RTX 4070): decoder 204 ms vs 380-426 ms (4 steps), utterance 230-320 ms vs 406-511 ms; a NEW length pays observe + warm + record (decoder 1,252 vs 672 ms), so the switch stays opt-in for varied-length speech. Per decoder step (int8, new `Bench_ZipVoice_DecoderCaptureVsDirect`, bit-identical): CUDA 126.5 -> 50.2 ms (2.52x), WebGPU in Chrome 336 -> 74.5 ms (4.52x). `tools/zipvoice-harness`: `ZIPVOICE_CF_CAPTURE=1` now actually lifts the refusal (it set only the static switch, which the per-instance one overrides).

- **`DiTKernels.ReferenceAttention` validates its scores buffer (correctness)**: the reference path materializes H x Nq x Nk scores; a smaller view (the placeholder a caller passes where a flash path is expected) was indexed past its end - an "X index out of bounds" assertion that killed the process on the CPU accelerator and an access violation on Velocity (`Trellis2_Flow20kTokens_OpTimes`), a silent out-of-bounds write on a GPU. It now throws an `ArgumentException` naming the size and `UsesFlashAttention`, and refuses a score count past the int index range. The 20k-token flow benchmark skips where no flash path exists (CPU, Velocity). Production callers (FlowDiT, DinoV3Extractor) already size scores by `UsesFlashAttention`.

## 5.8.2-local.4 - 2026-11-04 (local feed) - planned reuse on by default, ZipVoice CUDA capture + If leak fix

- **Test fix: `DA3Small_Pipeline_5D_ElideDispatch`** turns input-independent folding off for both runs: folding (on by default, newer than the test) binds the shape ops once and skips them before the elide decision, so the elide-on run elided nothing ("elided=0"). Not a library bug.
- **ZipVoice CUDA graph capture works, and an If leak is fixed (memory + speed)**: four bugs, each hidden behind the previous one (found by the HeavyModel desktop sweep; Plans/heavy-test-failures-2026-11-04.md):
  1. `If` with a one-Constant branch (`TryWriteConstantBranch`) replaced the output the executor had pre-rented without returning it: one orphaned pooled buffer per such If per forward, in every run (ZipVoice's fm_decoder: 5 x 512 KB per forward). It now returns it as `SubgraphOutputCopy.CopyOrAdopt` does. This leak is also why capture always refused ZipVoice ("accelerator child objects still growing").
  2. The `NodeProbeFirst64` / `CapturedOutputs` diagnostics synchronized and read back inside a CUDA capture (invalidating it, with the error swallowed); they now skip capture passes like the per-node readbacks do.
  3. The constant branch uploaded with `CopyFromCPU` inside the capture window (an access violation); it now uses `CaptureParamArena.CaptureConstWrite` like every other constant write.
  4. `If` read its condition back from the device inside the capture (an access violation): in a capture's warm pass an input-data-INDEPENDENT condition is now published into the capture seed (`OnnxOpContext.IsInputTainted`, new), and `OperatorInputReader` refuses a device readback inside a CUDA capture with a clear exception instead of crashing.
  Result: `Pipeline_ZipVoice_CaptureReplayFidelity` - capture live, replay 0 of 16,800 values different at the captured inputs and at a changed timestep; `_SpeaksInTheBrowser` / `_CaptureEligibilityProbe` (CUDA) no longer crash. New diagnostics: `ML_TRACE_REFS=<substring>` (refcount decrements and pool returns of matching tensors), and the capture trace (`ML_CAPTURE_TRACE` in the ZipVoice tests) now logs the CUDA stream's capture status before and after every node.
- **Planned buffer reuse is ON by default** on CUDA / OpenCL / CPU / Velocity (with ImmediateRelease; never WebGPU / WebGL / Wasm, never in a capture regime); `ML_PLANNED_REUSE=0` turns it off. Gate: the default desktop sweep with it on by default, 4,176 passed / 0 failed (37.5 min). ReDimNet2-B6 steady-state pool 682 -> 372 MiB on CUDA. A HeavyModel desktop sweep found no failure caused by it; the pre-existing heavy failures it surfaced (ZipVoice capture leak on CUDA, DA3 elide, Trellis2 flow crash) fail identically with it off: Plans/heavy-test-failures-2026-11-04.md.

## 5.8.2-local.3 - 2026-11-04 (local feed) - CLAP probe, planned buffer reuse (opt-in)

- **CLAP probe on audio embeddings (AssistZ)**: `ClapProbe` - class-balanced logistic regression on `ClapAudioClassifier` embeddings, fitted on LABELLED AUDIO instead of text prompts (two classes = AssistZ's Lab/probe_eval.py fit_logistic exactly; more = the multinomial form); `Predict`, `PredictLabel`, `ToJson` / `FromJson` (source-generated, trim safe). `ClassifyWithEmbeddingAsync` returns the zero-shot scores AND the embedding from one audio-tower run (`AudioTowerRuns` counts them). On AssistZ's labelled DayZ set (903 clips, truth from the game logs), reproduced on our CUDA and OpenCL: leave-one-run-out gunfire 618/619 (prompts 616/619), no-shot called gunfire 1/169 (33/169); held out: a 150 m automatic burst 30/30 (20/30), real footsteps 0/55; a 600 s recording with no shots 0/100 (11/100). `tools/clap-probe-eval`. Gate `ClapProbe_FitMatchesNumpyReference` (red without class balancing: 0.605 off). Also measured in transformers: the prompts' gunfire/footsteps call tracks clip LEVEL (a 150 m burst peak-normalized to -24 / -18 / -12 / -6 dBFS: 9 / 18 / 29 / 30 of 30) - the checkpoint's dB features carry no per-clip normalization; the probe does not depend on it.
- **Planned buffer reuse (memory, CUDA / OpenCL / CPU / Velocity)**: `BufferPool.PlannedReuse` (env `ML_PLANNED_REUSE`). The pool's power-of-two buckets keep each size's own peak (a free 64 MiB buffer cannot serve a 32 MiB rent), so a pool settles at the sum of every size's peak: ReDimNet2-B6 held 682 MiB for 256 MiB peak live. Finer size classes and best-fit fallbacks only reach 593-848 MiB (measured, rejected; Plans/activation-arena-2026-11-03.md). A compiled executor rents and returns in the same order every run, so its runs are recorded until two consecutive rent sequences match (the first run is not steady state), then every rent returned within the run gets a slot by greedy-by-size interval packing: one real buffer per slot, shared by rents whose lifetimes never overlap, handed out only after the recorded Return that freed it (the pool's own safety). Slots are shared by all plans of a pool (runs never overlap), so alternating input shapes cost the larger plan, not the sum. Plans are built at the start of the run after the recording (by then the caller has returned the outputs), and the free buffers of rents that outlive a run are reserved, so a warm forward never allocates; a plan build allocates at most once (`PlannedReuseAllocations`). A run that deviates falls back to the buckets; capture-regime runs (CUDA graph) drop their executor's plan; a reclaim drops every plan first; a disposed executor's plan is forgotten. Slot packing checks overlap by binary search over each slot's sorted intervals (big graphs record tens of thousands of rents). **Opt-in for now** (`ML_PLANNED_REUSE=1`). ReDimNet2-B6 on CUDA: steady-state pool 682 -> 372 MiB, embeddings bit-identical. Gates: `PlannedReuse_RepeatedRuns_BitIdenticalAndPlanned` (red with overlapping lifetimes sharing slots unguarded; the runtime busy-slot guard alone also catches that plan and falls back), `PlannedReuse_TwoExecutorsOnePool_ShareSlots`, `Bench_SpeakerEmbedding_PoolPeak` (five embeddings, bit-identical); desktop sweep with planning forced on: 4,167 passed, the one failure (`ControlFlow_IfSqueeze_NoLeakAcrossForwards`) fixed as above.

## 5.8.2-local.2 - 2026-11-03 (local feed) - CLAP larger_clap_general

- **`ClapAudioClassifier` takes the checkpoint**: `CreateFromHubAsync(accelerator, source, ClapAudioClassifier.LargerGeneralRepo)` loads laion/larger_clap_general (Apache-2.0; Xenova ONNX mirrored to the models host: audio tower 282 MB, text 502 MB). The logit scale is per checkpoint (`KnownLogitScale`: 18.66 default, 38.66 larger; the exported towers do not carry it), and an unknown repository needs `logitScale:` passed. Neither checkpoint wins everywhere (MEASURED in transformers, 2026-11-03): on an AssistZ DayZ recording the larger one read 17 of 18 one-second windows of an automatic-rifle burst as "machine gun fire" where the default read 6 as "footsteps", but it scored clean read speech as "a dog barking" or "rain" under every label wording tried, where the default with "This is a sound of ..." put speech first. Gates `Clap_Towers_Larger_MatchTransformers` and `Clap_Classifier_Larger_EndToEnd` (fixture via `tools/clap-reference/make_fixtures.py out.json laion/larger_clap_general`), both checkpoints green on CUDA / OpenCL / WebGPU. Warm classify per clip (RTX 4070), larger: CUDA 16-18 ms, OpenCL 18-21 ms, WebGPU 46-65 ms.

## 5.8.2-local.1 - 2026-11-03 (local feed) - CLAP zero-shot audio classifier, cubic Resize align_corners, exact GPT-2 BPE

- **`Resize` mode="cubic" honours every coordinate mode, `cubic_coeff_a` and `exclude_outside` (correctness)**: cubic with `coordinate_transformation_mode=align_corners` fell back to BILINEAR, and the kernel hard-coded half_pixel, a = -0.75 and edge clamping. CLAP's HTSAT stretches its 1001-frame log-mel to 1024 with torch bicubic, align_corners=True: that Resize was 2.6% off onnxruntime and the audio tower's embedding at cosine 0.9996 (found node by node with `tools/ort_node_reference.py` + `first_divergence.py`; every one of 4,211 compared nodes now agrees). half_pixel, align_corners, asymmetric and pytorch_half_pixel run on the kernel; any other mode throws instead of resizing by a different rule. Gate: `Resize_CubicModes_MatchOnnxRuntime` (five mode / coefficient / exclude_outside cases against onnxruntime 1.24.3, `tools/gen_resize_cubic_reference.py`), red with the old bilinear routing (|d| 0.79).
- **`BPETokenizer.Encode` is GPT-2's exact byte-level pre-tokenization (correctness)**: the GPT-2 split regex over UTF-8 bytes. The hand-written splitter it replaces cast each UTF-16 char to a byte (any non-ASCII character encoded as the wrong byte) and split digits, contractions and runs of whitespace differently from GPT-2. Affects every `Encode` caller (GPT-2, Whisper prompts, zero-shot). New `EncodeRoberta` (`<s>` ids `</s>`, unpadded). Gate: `Clap_Tokenizer_MatchesTransformers` (11 strings token-identical to transformers' RoBERTa tokenizer, accents and an emoji included), red without the whitespace-lookahead alternative.
- **CLAP zero-shot audio classification**: `ClapAudioClassifier` (Xenova/clap-htsat-unfused from the models host; laion/clap-htsat-unfused, Apache-2.0): `CreateFromHubAsync(accelerator, source)`, `ClassifyAsync(pcm48k, labels)` -> per label logit + softmax probability, text embeddings cached per label, built on `ClapFeatureExtractor`. The text ONNX has no attention_mask, so each label runs alone at its own length. Gates: `Clap_Towers_MatchTransformers` (text and audio towers cosine >= 0.9999 to transformers' ClapModel, logits within 0.05, CUDA / OpenCL / WebGPU), `Clap_Classifier_EndToEnd`.

## 5.8.1 - 2026-11-03 - on SpawnDev.ILGPU 5.4.15: tensor-core GGUF prefill (CUDA sm_75+), F16 KV + grouped-query decode attention, SpectralFrontend, ImmediateRelease

Released on SpawnDev.ILGPU 5.4.15 (the 5.4.15-local.N entries below are the steps that led to it). Measured on an RTX 4070 with llama3.1:8b (Q4_K_M): a 4,400-token prefill 18.3 s -> 2.7 s (241 -> 1,640 tok/s), 194 new tokens over a reused 4,206-token prefix 1.49 s -> 0.19 s, decode at a 4.2k context 28.8 -> 45 tok/s; on an RTX 2060 (sm_75) the Turing tensor-core kernels pass SpawnDev.AI / Vertex's GPU tests.

- **`GraphExecutor.ImmediateRelease`: a dead intermediate goes back to the pool at its last use (memory; found by Data, SpawnDev.AI)**: ReDimNet2-B6 (51 MB of weights) held a 2,141 MiB pool after one 6 s speaker embedding, 2,377 MiB after two (the biggest piece of Vertex's speech stack on a 6 GB RTX 2060). `RunAsync` held every dead buffer until the next drain (up to `MaxPendingReleaseBytes`, 512 MiB of them), so the peak working set was the live tensors plus up to half a gigabyte of dead ones, and every pool bucket kept its own peak. On a backend whose work is ordered against later use of the same buffer (CUDA's stream, OpenCL's in-order queue, WebGPU's queue on a plain forward, CPU and Velocity) that wait guards nothing: a later write to a recycled buffer executes after the queued read. Default on there; never on Wasm / WebGL or during a capture pass; env `ML_IMMEDIATE_RELEASE=0` for the deferred schedule. Same model, CUDA: pool 2,141 -> 682 MiB, peak live 846 -> 256 MiB, flat over repeated embeddings (`Bench_SpeakerEmbedding_PoolPeak`). Full sweep (all lanes) and the heavy pipelines on CUDA / OpenCL / WebGPU (speaker embedding, Kokoro, Parakeet against onnxruntime, Whisper, the GGUF decoders, embeddings) pass on it.
- **Subgraph outer-scope reads are reference-counted (fix; a latent use-after-release)**: a tensor that an If branch or a Loop / Scan body reads from the enclosing graph, without it being a declared node input, was not counted as used by that node, so when the branch was its last reader it went back to the pool before the If ran. The deferred release schedule hid it (the buffer stayed intact until the next drain); `ImmediateRelease` exposed it: `ControlFlow_IfSqueeze_NoLeakAcrossForwards` on WebGPU rented the branch's output into the input's own buffer ("Storage buffer aliasing detected in kernel 'Kernel_ScaleImpl'"). `CompiledNode.ImplicitInputNames` (collected recursively through nested subgraphs) are now counted and released like inputs (`RefInputNames`). Red-check: with them off the test fails again.
- **`BufferPool` waits for the device before it frees a free bucket on CUDA / OpenCL (defensive)**: with `ImmediateRelease` a free bucket can hold a buffer a queued kernel still reads, and a memory-pressure reclaim can come from another session on the same accelerator (Data's case: SpawnDev.AI's chat, speech and speaker engines share one). The pool's reclaims used to `Flush()` only (enough on WebGPU, a no-op on desktop); `DrainBeforeFree` synchronizes on CUDA / OpenCL first. Test `ImmediateRelease_TwoSessionsUnderForcedReclaim_MatchUndisturbed` (two ReDimNet2 sessions on one accelerator, a forced reclaim every 3 / 7 rents, every embedding bit-identical to the undisturbed one) passes on both. NOT proven by a red-check: with the wait removed the test still passes on CUDA and OpenCL here (the drivers' frees may synchronize, or the test cannot hit the window), so the wait is kept as a guard, not as a measured fix.
- **Tests: nine SIMT-kernel and decode-vs-recompute tests pin the SIMT GEMM route (`PinSimtGemm`)**: the first full sweep after the local.13 / local.14 tensor-core GEMMs found them failing on CUDA (they shipped on focused gates): the f16 tensor-core route took the M &gt; 1 rows of the RegBlocked / MultiRow / tiled-GEMM / generic oracle tests (their kernels never ran), and the KV-cache / last-position / recompile / LFM2 tests compared an fp32 M = 1 GEMV with an f16 M &gt; 1 GEMM on synthetic weights with logits near 1e3 (outside their tolerances; one LFM2 argmax flipped). Those tests are about other kernels and the caches; the tensor-core GEMM keeps its own f16-tolerance oracle and the real-model llama.cpp log-probability gate on the default route.
- **`SpectralFrontend` (new, `Preprocessing/`; asked for by Riker for AssistZ: live 48 kHz stereo game audio)**: short-time power spectra of multi-channel audio on the device, every backend. Frames come from a planar GPU ring buffer (`[channel][ringLength]`, ringLength a power of two) addressed by their END sample: frame k covers `[end_k - N, end_k)`, `end_k = firstEnd + k * hop`, positions counted from the stream's start and wrapped through the ring; every end must lie in the ring's live range `[writePos - ringLength + N, writePos]` (`CheckRange`, which `Power` runs: an end outside throws). A power-of-two N up to 4096 runs a radix-2 FFT (the real frame as an N/2-point complex FFT in shared memory, 256 threads a frame and channel; not on WebGL); other N (Whisper's 400) a direct real DFT. Windows Hann, 4-term Blackman-Harris, Rectangular (periodic). Outputs stay on the device: power `[frames][channels][N/2 + 1]`, linear or 10 log10(max(p, floor)); `SetBands` + `PoolBands`: triangular bands on a mel or log scale between two frequencies, per channel, linear or dB, with the per-band level difference of channel 0 over channel 1 in dB (`BandFilters` exposes the filters). Gates: `SpectralFrontend_Power_MatchesDft_AcrossTheRingWrap` (CPU double DFT; frames ending at the ring's wrap, straddling it, at the oldest valid end and the newest, batched; N = 2048 Hann and Blackman-Harris on the FFT, N = 400 on the DFT; log power; ends one past either side throw), `SpectralFrontend_Bands_AndLevelDifference_MatchOracle` (48 mel and 32 log bands, 40 Hz .. 20 kHz; a 0.5x right channel reads +6.02 dB), every lane; red-checks (no bit reversal, the wrap by `%`, a band's weights one short, the level difference's sign) each fail them.
- **On SpawnDev.ILGPU 5.4.15-local.5** (Data, from ML's local.14 gates): on OpenCL an in-kernel `SubView` of an emulated Half view (NVIDIA, no cl_khr_fp16) started at twice its offset: the view is carried as `float*` and the sub-view's address advanced 4 bytes per element. `GgufBatchDecoder`'s attention kernels take per-sequence sub-views of the F16 caches, so batched steps read past the cache on OpenCL (NaN logits, CL_INVALID_COMMAND_QUEUE). Fixed with a packed 4-bit sibling on Wasm / Velocity / OpenCL. ML's decoder gates on CUDA / OpenCL / WebGPU: 32/0.
- **`MmaFlashPrefill.KernelSm75`**: the tensor-core flash prefill on Turing too (two m16n8k8 per 16 k, scalar f16 packs; taken on sm_75, or forced by `FusedDequantMatMul.ForceSm75Mma`). `MmaFlashPrefill_MatchesCausalGqaOracle` runs both variants; a red-check (the second k8 MMA reading the first's K register) fails it; the llama.cpp gate with the sm_75 kernels forced: long batch 0.1949 / 1.259.
- **Prefill attention on tensor cores (CUDA sm_80+, head dim 128, F16 caches; performance)**: with the GEMMs on tensor cores, the tiled SIMT prefill attention was 40% of a 4,400-token llama3.1:8b prefill (1,674 ms). `MmaFlashPrefill` (generated by `tools/llm-bench/gen_mma_flash_prefill.py` from Trellis2's non-causal bf16 flash kernel): causal (rows at positions p .. p + R - 1, so a prefill over a reused prefix too), grouped-query (head h reads kv head h / G), K / V read straight from the F16 caches as f16 words, Q and P rounded to f16, `mma.sync` m16n8k16 f32 accumulation, 128 rows x 64-key tiles with an online softmax. `GgufBatchDecoder.FlashMma` (default; env `GGUF_FLASH_MMA=0` for the SIMT kernel), route "mma" in `LastFlashKernel`; F32 caches and other head widths keep `FlashPrefillGqaImpl`. Same run: attention 1,674 -> 203 ms, the whole prefill 4,200 -> 2,683 ms (1,048 -> 1,640 tok/s), 194 new rows over a reused 4,206-row prefix 343 -> 194 ms. Gates: `MmaFlashPrefill_MatchesCausalGqaOracle` (CPU double-precision causal GQA attention on the same f16 K / V; a reused prefix, partial row tiles, G = 1 / 2 / 4; each output within 4e-3 x sum p |v|), red-checks (the causal mask one key late, the kv head by h % kvH) each fail it; the llama.cpp log-probability gate (long batch 0.1949 / 1.259). sm_75: see KernelSm75 below.
- **Q6_K prefill GEMMs on tensor cores (CUDA sm_75+; performance)**: Q4_K_M files keep half of `ffn_down` and `attn_v` (and the head) in Q6_K, which still took the SIMT kernels: after the Q4_K tensor-core GEMM, `down` was 39% of a 4,400-token llama3.1:8b prefill. `MmaKQuantGemm` (renamed from `MmaQ4KGemm`; generator `tools/llm-bench/gen_mma_kquant_gemm.py`, from `gen_mma_q4k_gemm.py`) adds `Q6K` / `Q6KSm75`: a K tile of 32 is one quarter of a Q6_K half (low nibbles of `ql` and two bits of `qh` per value, an int8 scale per 16, value = d x sc x (q - 32), llama.cpp's layout); the 210-byte super-blocks are only 2-byte aligned, so each thread stages its 16 values from 8 + 8 16-bit loads. Routes "mma-q6k" / "mma-q6k-sm75". RTX 4070, llama3.1:8b: a 4,400-token prefill 5,857 -> 4,164 ms (751 -> 1,057 tok/s; `down` 2,276 -> 755 ms; SIMT, same run: 10,819 ms), 194 new rows over a reused 4,206-row prefix 432 -> 330 ms. Gates: `Gemm_MmaKQuant_MatchesOracle_AndIsTaken` (renamed from `Gemm_MmaQ4K_...`; both types, both variants), red-checks (the high bits at shift 0, the other half's scale) each fail it; the llama.cpp log-probability gate long batch 0.1949 / 1.268.
- **Q4_K prefill GEMMs on Turing tensor cores (sm_75: RTX 20, GTX 16; asked by Data for Vertex's RTX 2060)**: `MmaQ4KGemm.KernelSm75`, the same kernel built from what sm_75 has: two `mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32` per 16 k (the k16 A fragment's a0 / a1 and a2 / a3 are the two k8 A fragments, B's two registers the two k8 B fragments) and f16 pairs packed by two `cvt.rn.f16.f32` + `mov.b32` (`cvt.rn.f16x2.f32` is sm_80+). Taken on CUDA sm_75 (`CudaCaps.TuringTensorCores`); `FusedDequantMatMul.ForceSm75Mma` (env `GGUF_GEMM_MMA_SM75=1`) runs it on a newer card, which is how it is gated here (no Turing card on this machine): `Gemm_MmaQ4K_MatchesOracle_AndIsTaken` now runs both variants (route "mma-q4k-sm75"); a red-check (the second k8 MMA reading the first k8's B register) fails it at 28x the bound; the llama.cpp log-probability gate with it forced: long batch 0.1945 / 1.256, short 0.058 / 0.318 (the sm_80 kernel's). A real Turing card has not run it yet.
- **`GgufBatchDecoder`: grouped-query decode attention no longer slower at short context (fix; measured for Data's watch item)**: on WebGPU, short prompt, captured steps, Qwen3-0.6B (G = 2) decoded at 216 tok/s with `GqaAttention` against 251 per-head (Qwen3-4B, G = 4: 62.7 against 67.6); the F16 cache cost nothing. Three changes, each measured: (1) the kernel's chunk is `AttChunk / G` keys (G rounded up to a power of two; `GqaChunk`, env `GGUF_GQA_CHUNK` for the A/B), so a step launches as many groups as the per-head kernel's, each with the same work (WebGPU, same run: chunk 256 / 128 / 64 / 32 = 216.7 / 220.0 / 226.7 / 237.0 tok/s, per-head 255.0); (2) the per-head max / exp-sum reductions run as one tree for all G heads; (3) both decode attention kernels index the caches through per-sequence sub-views with 32-bit offsets (their inner loops did an emulated 64-bit add per K element and a 64-bit multiply per V row on WebGPU), and G is a type parameter (`Gqa2`..`Gqa8`) so the kernel is compiled per G. After them, one interleaved WebGPU run on a shared card: per-head 222.2, GQA 225.2-226.0 tok/s; CUDA llama3.1:8b at 4.2k: 30.1 (per-head) / 29.8 (GQA, 256-key chunks) / 27.7 ms a step (GQA, default chunks).
- **`GgufBatchDecoder.GqaAttention` / `FusedAttention` / `GqaChunk` changed after a captured WebGPU step take effect (fix)**: a captured step replays the kernels it recorded, and changing the route did not invalidate the capture (only a buffer reallocation did). The setters now force a new capture. Gate `GgufBatchDecoder_RouteChange_CapturesAgain` (WebGPU): an unchanged repeat must replay, a changed `GqaAttention` or `GqaChunk` must capture again; red-checks (either setter without the invalidation) fail it (captures 2 -> 2: the old kernels replayed). `GgufBatchDecoder_GqaAttention_MatchesPerHead` checks a new capture happened (`CaptureStats`; its own sequence re-captures through a reallocation too, so it compared the two kernels before the fix as well) and runs on F32 caches (a different chunking moves the F16 rounding of later rows: 1.7-2.2e-4 relative RMS after four steps with F16 caches, 1.2e-6 with F32).
- **`GgufBatchDecoder_GqaChunk_ShortDecodeRate`, `GgufBatchDecoder_KvCacheAndGqa_ShortDecodeRate`** (measurements, progress lines); `tools/llm-bench/dump_wgsl.cs` takes further type arguments for generic kernels.
- **Q4_K prefill GEMMs on tensor cores (CUDA sm_80+; performance)**: after the prefill attention fix the prefill was the GEMMs (SIMT, gate-up ~7.6 TFLOPS, down ~4.8; 67% of a 4,400-token llama3.1:8b prefill). `MmaQ4KGemm` (generated by `tools/llm-bench/gen_mma_q4k_gemm.py`, the structure of Trellis2's tensor-core GEMM) takes `FusedDequantMatMul.Forward`'s M &gt; 1 rows of Q4_K: 128 x 128 tiles, K tiles of 32 = one Q4_K sub-block, each weight row's half sub-block dequantised (d x sc, dmin x m of the sub-block) to f16 pairs in shared memory, the activations rounded to f16, `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` with fp32 accumulation, the next tile's loads issued before the current tile's MMAs. Taken on CUDA sm_80+ when input and weights are 16-byte aligned (`EnableMmaGemm`, env `GGUF_GEMM_MMA=0` for the SIMT kernels; `LastGemmKernel` reports "mma-q4k" or "simt"); sm_75 and other backends keep the SIMT kernels. Both GGUF engines' prefills use it. RTX 4070, llama3.1:8b, same run: a 4,400-token prefill 10,674 -> 5,857 ms (412 -> 751 tok/s; gate-up 4,056 -> 1,185 ms), 194 new rows over a reused 4,206-row prefix 723 -> 432 ms. Gates: `Gemm_MmaQ4K_MatchesOracle_AndIsTaken` (CPU dequant oracle, M = 200 / 16 / 1000 and N = 300 / 130 / 257 against the 128-tiles, each output within 2e-3 x sum |a w| for the f16 operands; the route; a misaligned input on the SIMT kernels), red-checks (a sub-block's min from the wrong scale byte, the high nibbles read as low, an activation pair swapped) each fail it; the llama.cpp log-probability gate unchanged (long batch mean 0.1944 / max 1.252, before 0.1945 / 1.248). Q6_K matrices (half of llama's ffn_down, attn_v) still take the SIMT kernels.
- **PlaywrightMultiTest: a browser test that times out prints the console's last 200 lines** (unfiltered): a stalled test's own progress lines were dropped with the timeout (two 28-minute WebGPU timeouts printed nothing).
- **`GgufBatchDecoder`: prefill attention 4.5x faster, grouped-query aware (performance; found by Data, SpawnDev.AI: the first token of a long chat came 1.4 s after the question on a 4070, 2-5 s on a 2060)**: the profiled prefill (`Bench_OllamaEngineRate_Profile` with `OLLAMA_BENCH_FILLER_WORDS`) showed the tiled prefill attention at ~0.6 TFLOPS, 47% of a 4,400-token prefill and 59% of a 194-row prefill over a reused 4,206-row prefix: groups of 8 rows x 8 keys and 64 threads (six barriers per 8 keys), an 8-way shared-memory bank conflict on the key rows, and each K / V row read once per query head. `FlashPrefillGqaImpl` takes a group of 256 threads per (block of rows, kv head): 32 query vectors (the block's rows times the G query heads sharing the kv head), 32-key tiles, scores from padded 32-wide D chunks in a 4-key register block, the tile's online softmax from per-query partial maxima / sums, P.V in a 4-vector x 4-lane register block with V staged 16 keys at a time; 15,232 bytes of shared memory (under WebGPU's guaranteed 16 KB). Taken when the head width is a multiple of 32 up to 128 and G <= 32 (`FlashGqa`, env `GGUF_FLASH_GQA=0` for the older kernel; `LastFlashKernel` reports the route). CUDA, RTX 4070, llama3.1:8b: prefill attention 8,504 -> 1,890 ms of a 4,400-token prefill (18.3 -> 11.8 s, 241 -> 373 tok/s); the 194 rows over the reused prefix 1,493 -> 798 ms (attention 886 -> 187 ms). The prefill is now the GEMMs (gate-up 38%, down 29%). Gate `GgufBatchDecoder_FlashPrefill_MatchesThreeKernelPath` checks both tiled kernels against the three-kernel path by the route each reports (G = 2 at D = 128, G = 7 at D = 64 with idle query vectors), CUDA / OpenCL / WebGPU; red-checks (causal mask one key late, the head mapping lost, the output rescale skipped) each fail it.
- **`Bench_OllamaEngineRate_Profile`** profiles both prefills per kernel; the kernel profiler's first entry no longer counts the time before its own synchronisation (a decode step's "embed" read 29 ms).
- **`GgufBatchDecoder_KvCacheAndGqa_ShortDecodeRate`** (measurement): short-prompt decode with F32 per-head, F16 per-head and F16 GQA attention, interleaved, Qwen3-0.6B and Qwen3-4B.
- **`GgufBatchDecoder`: F16 K / V caches (performance, memory; default on)**: the caches were F32, so every decode step's attention read 4 bytes per cached value and a long context held twice the memory it needs. They are F16 now (`HalfKvCache`, static, read when a decoder is created; env `GGUF_BATCH_KV_F32=1` keeps F32; `KvCacheBytes` reports the size). The kernels that write or read the caches (QKV post-processing, the cache store, flash prefill, the decode attention partials, scores, PV, the beam fork) are generic over the element type and convert at load / store, so the arithmetic stays F32. CUDA, RTX 4070, llama3.1:8b, a 4,224-token prompt: 28.8 -> 32.3 tok/s, attention 17.6 -> 13.4 ms a step. Gate `GgufBatchDecoder_HalfKvCache_MatchesF32` (the same prompt on both cache types: greedy tokens and logits within F16 rounding) on CUDA, OpenCL, WebGPU. `GgufBatchDecoder_FlashPrefill` pins F32 caches: it compares two kernel orders, and F16 rounding of the cached rows amplified their difference to 4-7e-3.
- **`GgufBatchDecoder`: grouped-query attention reads each K / V row once (performance; default on)**: on a GQA model (llama 3: 32 query heads over 8 kv heads) the decode attention ran a group per query head, so each cached K and V row was read once per query head that shares it (4x on llama 3). `AttnPartialGqaImpl` runs a group per (row, kv head, chunk) with the G query heads staged in shared memory, each key dotted against all G; its partials are the per-head kernel's, so the combine is unchanged. Taken when G <= 8 and the head dim <= 128 (`GqaAttention`, env `GGUF_BATCH_GQA=0` for the per-head kernel). With F16 caches, same bench: 32.3 -> 42.8 tok/s, attention 13.4 -> 7.0 ms a step. Gate `GgufBatchDecoder_GqaAttention_MatchesPerHead` on CUDA, OpenCL, WebGPU.
- **`FeatureExtractionPipeline`: inputs run at a bucketed length (performance; default on)**: every text ran at the model's maximum length (128 tokens for the MiniLM family) whatever its token count. It now runs at the next power of two at or above the count, at least `MinRunLength` (16), when the session can recompile its graph for a new shape (`InferenceSession.SupportsShapeRecompile`; `BucketLengths = false` for the old behaviour, `LastRunLength` reports the length used). Padding is masked out of the pooling, so the vector is the same: `Embeddings_RealTokenizer` now checks a short text at 16, 16 ids at 16 and 17 at 32, each against the 128-length run at cosine >= 0.99999 (CPU, Velocity).
- **`Bench_OllamaEngineRate_Profile`**: `OLLAMA_BENCH_FILLER_WORDS` builds a long prompt (as SpawnDev.AI chat-bench's third argument), and with it the bench times a prefix-reuse prefill (a ~200-token tail over a reused ~4.2k-token prefix) against the same prompt from row 0. Measured on CUDA, llama3.1:8b: 194 new rows in 1,414 ms (137 tok/s) against the whole 4,400 tokens in 17,449 ms (252 tok/s). Prefill is the next work item.
- **On SpawnDev.ILGPU 5.4.15-local.4** (Data: ArrayView.Cast throws on a misaligned start, packed views count bits; WebGL 64-bit sub-views): GEMV / fused-GEMM + device draws on every lane 240/0, focused GGUF 237/0, the llama.cpp log-probability gate unchanged (long batch 0.1945 / 1.25).
- **Top-k on the device in GgufBatchDecoder (performance)**: a generation with top-k > 0 (and T > 0) drew every token on the host: the candidates read back each step, the row when k passed them, the step pipeline stalled on each read (Data, CUDA llama3.1:8b on local.8: top-p + penalty 49.5 tok/s against 58.4 greedy). The draw kernel takes k (`Draw(..., topK)`, `drawI[5]`; `DrawRowsAsync(..., topK)`): on the candidates when k is at most `Candidates` and they are the row's top K, the nucleus over the first k within e^20 (SampleAsync's rule); otherwise on the whole row, the kept set = the logits above kappa (the k-th best value, by a 33-pass bisection on the count) and those equal to kappa up to the k-th token by id, then the existing nucleus and draw searches over that set. `GenerateAsync` (and so the batch text engine) no longer leaves the device for top-k. Its barriers stay in uniform control flow (`Group.BarrierOr`): a branch on `topK` (a storage-buffer read) made Chrome reject the pipeline ("'storageBarrier' must only be called from uniform control flow"; naga accepts it). Gate `GgufBatchDecoder_DeviceDraws_MatchHostSampler` + 8 top-k cases against `SampleLogits(..., topK)` with the same uniforms (candidates, forced whole row, k past the candidates, k cutting 300 ties with the nucleus at and inside the cut, k past the window): 64/64 on every case, every lane with device draws; red-checked (k ignored on the candidates; the tie cut ignored in the nucleus mass).
- **SpawnDev.ILGPU 5.4.15-local.3 (forks 2.4.14-local.1): the Q4_K vector GEMV's 128-bit loads on OpenCL and WebGPU too.** The kernel's `AsAligned16` float4 / int4 loads were four 32-bit loads on OpenCL (ILGPU's OpenCL backend dereferenced the struct pointer) and the int4 weight loads on WebGPU (the vec4 binding covered four-float structs only); both are vector accesses now (ILGPU's change, made for this). Measured (gemv_rows_bench llama8b, RTX 4070, OpenCL, Q4_K M=1): 182-205 -> 284-461 GB/s. Found through the decode GEMV above (Data's chat-bench: OpenCL llama3.1:8b moved 36.8 -> 41.5 tok/s on local.8 where CUDA doubled). End to end (Bench_OllamaEngineRate_Profile, OpenCL, greedy, llama3.1:8b): batch decoder 60.3 tok/s (CUDA 59.6), session engine 24.6 (its OpenCL path is bound elsewhere: a lead). GEMV tests on all lanes 236/0, focused GGUF 237/0.
- **Q4_K decode GEMV on 128-bit loads (performance)**: a one-row Q4_K GEMV (every decode step's main matrices: llama 3, qwen, Q4_K_M files) ran on the word-wise kernel at 135-144 GB/s on an RTX 4070 (llama3.1:8b shapes), a third of the card: it re-read the input vector for every output and decoded the super-block header per nibble word. `GemvQ4_KVecImpl`: a lane per t-unit (64 values), the 16-byte header as one 128-bit load with its 6-bit scales decoded in registers, the nibbles as two, the 64 inputs as sixteen float4 loads read once for four outputs a warp, a shared-memory reduction (no warp intrinsics: CUDA, OpenCL, WebGPU, CPU, Wasm). 411-460 GB/s on the same shapes, float (not the int8-activation approximation of the opt-in dp4a kernel, which it matches). Default on where the input and weight views are 16-byte aligned (`FusedDequantMatMul.Q4KVec`, GGUF_Q4K_VEC=0 the A/B); `LastRowsKernel` names the kernel that ran. Gate `Gemv_Q4KVec_MatchesOracle_AndIsTaken` (oracle, partial last warp, the route, a misaligned input on the word-wise kernel); `tools/llm-bench/gemv_rows_bench.cs ... llama8b` measures it. End to end (CUDA, greedy, Ollama files): llama3.1:8b batch decoder 29.8 -> 59.6 tok/s, session engine 27.7 -> 49.8; qwen3:8b batch 28.0 -> 52.2, session 21.2 -> 30.9; the llama.cpp log-probability gate unchanged.
- **GGUF tokenizer: token types, special ids, Decode (fix; found by the llama 3 gate)**: `SentencePieceTokenizer` read GGUF token type 2 as control and 1 as unknown; the enum (llama.cpp, SentencePiece) is 1 normal, 2 unknown, 3 control, 4 user-defined, 5 unused, 6 byte. On real GGUFs no control token was found, so BOS / EOS fell back to ids 1 / 2: '"' and '#' in llama 3's and qwen's vocabularies (`GgufGenerator` and the batch text engine stopped at a lone '#' as if it were EOS), &lt;eos&gt; / &lt;bos&gt; swapped in gemma's; control tokens decoded as text. Now the enum is right (`TypeControl` etc.), `FromGGUF` takes the GGUF's own `bos_token_id` / `eos_token_id` / `unknown_token_id` (llama 3.1: EOS = &lt;|eot_id|&gt;), control tokens decode to nothing (user-defined pieces such as &lt;think&gt; and gemma4's tool-call markers stay text, as in llama.cpp). `Decode` returned a byte-level vocab's GPT-2 alphabet ("TheĠthree...") and byte-fallback runs as one char per byte; it now joins `TokenToBytes` as UTF-8, like the streaming decoder. Gate `SentencePiece_GgufTokenTypes_SpecialIdsAndDecode`; the tokenizer tests' vocabularies now use the real enum.
- **Llama 3.x rotary factors (rope_freqs) on both GGUF engines (fix; asked by Data, SpawnDev.AI)**: llama 3.1 / 3.2 / 3.3 GGUFs carry `rope_freqs.weight`, per-frequency factors that divide each rotary pair's angle on every layer (ggml: theta / freq_factors[i]). The session engine (`GGUFGraphBuilder`) applied them only to gemma4's global layers, so llama 3.x ran without them: nothing changes at short range, the answer changes once positions reach the scaled (slow) frequencies. `GgufBatchDecoder` refused the model, so llama3.1:8b always fell back to the session engine. Now the graph builder passes the factors to every llama-lineage layer (gemma4 unchanged: global layers only) and the batch decoder divides its rotary table by them (F32, one per pair, checked in `Supports`). Gate `Llama3RopeFreqs_BothEngines_MatchLlamaCpp`: this machine's Ollama llama3.1:8b, a 22-token and a 2194-token prompt, each engine teacher-forced along llama.cpp's greedy answer (Ollama 0.34.4) with its log-probabilities compared to llama.cpp's own top-8 at every step (long case, CUDA: mean |diff| 0.19 with the factors, 0.47 without them, either engine), the short answer's greedy text = llama.cpp's, and the batch decoder loads the model. (Free-running greedy text forks from llama.cpp at a tie llama.cpp itself scores 0.006 apart, and a top-1 check did not see the missing factors.)
- **F16 / BF16 matrices in the fused GEMM and the batch decoder (Data, SpawnDev.AI)**: real Ollama exports keep some tensors in F16 (qwen3's attn_v, smollm2's token_embd), so every desktop Ollama model fell back from `GgufBatchDecoder` to the session engine. `FusedDequantMatMul.Accepts` (= `Supports` + F16 / BF16; `Supports` stays the session engine's loader routing) and type codes 7 / 8 in `DecodeOf`: one to eight rows on `ForwardRows`' kernel, more on the tiled GEMM, WebGL on a per-element kernel; `GgufBatchDecoder` loads them. Gates `FusedDequant_F16BF16_MatchOracle` (all six lanes, subnormals included), F16 / BF16 in the ForwardRows and tiled-GEMM oracles, `GgufBatchDecoder_OllamaF16Tensors_MatchGenerator` (this machine's Ollama qwen3:1.7b and smollm2:360m: Auto now picks the batch decoder, greedy = the session engine, CUDA + OpenCL).
- **Prefill: a tiled GEMM for every block type and a tiled prefill attention (fix; found by Data, SpawnDev.AI)**: SpawnDev.AI lost the WebGPU device twice in a full run on the batch engine (a ~600-token turn over a ~3.1k-token history on qwen3-0.6b, then qwen3-4b's prompt) while other applications loaded the GPU. Measured: `FusedDequantMatMul`'s M > 1 path was a per-element kernel (a thread per output walking K) on WebGPU for every type and on CUDA / OpenCL for Q8_0 (~43 GFLOPS: a qwen3-4b Q4_K_M 600-token prefill took 111 s on WebGPU), and `GgufBatchDecoder`'s prefill attention was the split-K kernel built for decode rows (3.1 s of attention for 600 rows over a 3k cache on CUDA). Now `TiledGemmImpl` (64 x 64 x 16, 256 threads, 4 x 4 a thread, 8 KB of shared memory, WGSL-valid; every block type through `DecodeOf`) takes M > 1 wherever the tuned CUDA / OpenCL Q4_K / Q6_K kernels do not (`EnableTiledGemm`, GGUF_GEMM_TILED=0 the A/B; this also speeds the session engine's GGUF prefill), and `FlashPrefillImpl` (8 query rows x 8-key tiles, online softmax) takes a prefill's attention (`FlashPrefill`). A WebGPU prefill submits after every layer, and runs in chunks of `PrefillChunk` rows (default 1024; exact). MEASURED (RTX 4070, each lane alone): WebGPU qwen3-4b 600-token prefill 111 s -> 1.5 s; qwen3-0.6b 600 new over 3k 5.8 s -> 0.81 s, full 3.6k 26 s -> 2.7 s; CUDA 600 over 3k GEMMs 2.64 s -> 0.15 s. Gates `TiledGemm_AllTypes_MatchOracle` (Q8_0 / Q4_K / Q6_K / Q4_0, CUDA / OpenCL / WebGPU / Wasm), `GgufBatchDecoder_FlashPrefill_MatchesThreeKernelPath` (logits within 1e-3, past position 0 too), `GgufBatchDecoder_ChunkedPrefill_MatchesOneForward` (logits identical).
- **WebGPU decode capture: the first answer after a load (fix)**: `WebGPUDecodeCapture.TryCaptureAsync` handed back its P0+1 probe's logits (the token fed a second time, into the same pinned buffers) as the answer for the step that built the capture, and `GgufGenerator` decoded that request's second token from them. Every first answer after a model load with `EnableWebGPUDecodeCapture` (SpawnDev.AI's default) was therefore off from its second token: SmolLM2 answered "1111...", Qwen2.5 mostly survived because its repeated token happened to predict the same word (max logit difference from the direct step: 8.9 and 12.9). The step's own outputs are now recomputed after the probes (`StepOutputs`; `Outputs` stays the plan's tensors). Gates `WebGPUDecodeCapture_StepOutputs_MatchTheDirectStep` (difference 0) and `GgufGenerator_WebGPUCapture_FirstRequestMatchesDirect`; found by the new engine gate.
- **`GgufTextGenerationPipeline` decodes with `GgufBatchDecoder` (new default, `GgufEngine.Auto`)**: for the models the batch decoder loads (qwen2, qwen3, llama without rope_freqs; `GgufBatchDecoder.Supports`) on CUDA, OpenCL and WebGPU, the pipeline now runs on it instead of `GgufGenerator` (`ChooseEngine`, `Engine`, `EngineReason`; `engine: GgufEngine.Generator` keeps the old engine, and `Session` throws on the batch engine with that hint). MEASURED, Qwen2.5-0.5B Q8_0, one chat answer (top-p 0.9, T 0.7, penalty 1.15, 256 tokens), each lane alone: WebGPU 67.8 -> 260.8 tok/s, CUDA 104.6 -> 165.1, OpenCL 47.3 -> 184.0. The /ai-chat page gets it without a change (it now names the engine in its model bar and perf line). The same choice is `GgufGenerator.CreateAsync(accelerator, stream, maxSeqLen, model?, onProgress, engine, ownsStream)` (asked for by Data for SpawnDev.AI: one decoder behind the GgufGenerator surface): same `GenerateAsync`, stops, streaming, `LastReusedPrefix`; it takes an already-parsed header and exposes the one it used (`Gguf`); the pipeline now holds one `GgufGenerator` (`Generator`). `InferenceSession.CreateFromGGUFStreamAsync` takes an already-parsed header (`parsedHeader`). What the chat needed was built into the decoder: a prefix cache across requests (`reusePrefix`, `LastReusedPrefix`: a conversation's next turn prefills only its new part), top-k (host draws from the candidates; the device draw kernel stays top-p), `shouldContinue` (an async per-token callback that can end a generation: stop strings), `LastStopTokens`, load progress, and weights streamed to the GPU (a browser JS stream goes JS -> GPU, never the .NET heap: the matrices used to arrive as managed arrays, ~145 MB for Qwen2.5-0.5B's embedding). The text side (prompt fitting, the UTF-8-safe streaming detokenizer, stop strings) moved into `GenerationText` / `TextStream`, shared by both engines. Seeded sampling is reproducible on each engine, not across them (the batch decoder's device draws take their uniform from seed, sequence and position). Gates: `GgufTextGenerationPipeline_BatchEngine_MatchesGenerator` (Qwen2.5, Qwen3, SmolLM2: greedy, penalty, seeded top-k, a second turn with reuse, stop strings, cancel, stop reasons), `GgufBatchDecoder_PrefixReuse_MatchesFullPrefill`, `GGUF_SingleSequence_PipelineVsBatchDecoder_Rate`, `GgufBatchDecoder_TopK_MatchesHostSampler`; `WeightCensus_GgufChat_Qwen05B` on the batch engine: 638.5 MiB JS -> GPU, 0.27 MiB through the .NET heap. Release gate rerun: WebGPU 64.0 -> 254.6 tok/s, CUDA 97.7 -> 166.7, OpenCL 48.5 -> 194.3.
- **`GgufGenerator` / `GgufTextGenerationPipeline`: sampled tokens drawn on the device** (`DeviceSampling`, default on; not on WebGL): a sampled step (top-p, top-k, or greedy with a repetition penalty) read the vocabulary's logits back (~600 KB per token for Qwen2.5) and drew on the host; the direct path also copied the row and called `SynchronizeAsync` before the read (two waits). Now `Kernels/DeviceSampler` applies the penalty (each distinct token of the window once), takes the row's exact top-64 and its softmax mass at the temperature (`TopKKernels`) and draws with the generation's own uniform, so a step reads back one int and a seeded generation draws the same tokens as the host sampler (ties to the lower id). The draw's settings go up in one upload before the step's forward is queued (`DeviceSampler.Stage`: on CUDA and OpenCL a host-to-device copy waits for the work queued before it, so a copy after the forward cost a second round trip). When the candidates cannot answer (a nucleus wider than 64 tokens, top-k above 64) the host samples the row with the same uniform. `DeviceSamplerCounts` says which path ran. Gate `GGUF_DeviceSampling_MatchesHostSampler`: Qwen2.5-0.5B + Qwen3-0.6B (Q8_0), top-p / top-k / greedy + penalty, the device text equal to the host's on CUDA, OpenCL and WebGPU, the device path proven taken; it prints each arm's decode rate. MEASURED (RTX 4070, 256 tokens, top-p 0.9 T 0.7 + penalty 1.15, each lane alone): WebGPU (Chrome, decode capture) Qwen2.5-0.5B 62.2 -> 73.9 tok/s and Qwen3-0.6B 57.4 -> 64.4, against 74.9 / 64.5 for plain greedy in the same run: a sampled token now costs what a greedy one does. CUDA 113.7 -> 117.2 and 99.1 -> 98.0 (the logits read is cheap over PCIe); OpenCL 50.1 -> 51.5 and 25.7 -> 25.7 (lanes run one after another).
- **`TopKKernels`: the floor and the final sort in parallel** (shared by `DeviceSampler`, `GgufBatchDecoder` and `DeviceVectorIndex`): both ran on one thread per row, insertion-sorting through device memory, about 0.9 ms per draw on an RTX 4070 (it made the device draw slower than reading the whole row back on CUDA: 100.6 against 111.4 tok/s). Now one thread per value computes its rank (better = larger, or equal with the lower index: the same order) and writes itself to that slot (only maxima above float.MinValue take a floor slot, as before: a row with fewer than 64 finite chunks keeps the float.MinValue floor instead of gathering every -Infinity); launch with `TopKKernels.FloorThreads` / `FinalThreads`. Gate `TopKKernels_ExactTop64_FillsAndForgetsEachCall` (the output contract: a sparse row, rows near +10 and near 0, nothing surviving from the previous call), and `DeviceVectorIndex_MatchesHostReference` now searches plainly right after a search scoring near 10.
- **`HttpRangeStream` (desktop): a stalled response no longer hangs the read (fix)**: a range response whose body stopped mid-way blocked forever, because `HttpClient.Timeout` stops applying once the headers arrive (a test held an idle connection to the models host for 25 minutes). `StallTimeout` (60 s, restarted by every chunk) and `Attempts` (4): a stall, a dropped connection or a short body resumes from the bytes already received. A server that ignores Range (200 with the whole file) now throws instead of handing back the file's first bytes as the bytes at the read's offset. Gate `HttpRangeStream_ResumesStalledAndDroppedBodies_RefusesIgnoredRange` (a local server that stalls, drops, ignores Range and stays silent). The browser twin `FetchRangeStream` already had a timeout.
- **SpawnDev.ILGPU 5.4.15-local.2** (Data: a WebGL buffer allocated by a device copy before any kernel bound it got a float texture; an int kernel reading it drew nothing. Retyped on bind, and a failed WebGL draw now throws with the GL error and every binding's sampler and texture format).
- **`DeviceVectorIndex` (new, `Retrieval/`; asked for by Data for SpawnDev.AI's memory engine)**: rows of `Dim` floats on the device, searched there: score = `dotWeight` x (row . query) + `addend[slot]`, slots masked by `allow` left out, the best k (up to 64) ranked on the device (exact, ties to the lower slot), one read of k (slot, score) pairs. `Add` (reuses the lowest freed slot) / `AddRange` (one upload, from the host or the device), growth by doubling with `CapacityChanged`, `Remove` zeroes the row on the device and frees the slot. WebGL ranks the scores on the host. The ranking is the decoder's exact top-64, moved into `Kernels/TopKKernels` with the chunk size a parameter (the index picks it so a row has at least 64 chunks; at a fixed 256 an index of 4,000 to 16,000 rows would have had no floor). Gate `DeviceVectorIndex_MatchesHostReference` (host brute force, 10,000 x 384, growth, allow + addend, removals, a tiny index, 5,000 ties; red-checked: the allow mask ignored, a removed row left in place): green on CPU, CUDA, OpenCL, WebGPU and Wasm. Green on all six lanes since SpawnDev.ILGPU 5.4.15-local.2: on WebGL the index that grew twice scored nothing (the score kernel's output stayed at its initial zeros) because the grown int buffer, first allocated by the growth's device copy, got a float texture that an int kernel could not read (found and fixed by Data in SpawnDev.ILGPU, which now also throws on a failed WebGL draw).
- **`FeatureExtractionPipeline`: pooled on the device** (Data's finding): it copied the whole last hidden state ([128, 384] floats) to the host after a `SynchronizeAsync` and mean-pooled + normalised in C#. Now three one-store-per-thread kernels pool and normalise on the device and only the embedding is read; inputs live in reused buffers. New `EmbedAsync(ids | text, ..., ArrayView1D<float> destination)` (no read at all) and `EmbedBatchAsync(texts, destination)` (rows into one buffer). Gate: `Embeddings_RealTokenizer_RelatedScoresHigherThanUnrelated` (pinned to onnxruntime) plus the device-destination and batch rows = `EmbedAsync`.
- **`ModelsHost`: Ollama-layout install URLs** (for SpawnDev.AI's installer, which writes the cache Ollama reads): `GetOllamaManifestUrl(model, tag)` = `{base}/ollama/{model}/{tag}/manifest` (the registry's manifest bytes verbatim), `GetOllamaBlobUrl(digest)` = `{base}/ollama/blobs/sha256-{hex}` (content-addressed, shared across models; takes `sha256:<hex>` or `sha256-<hex>`, refuses anything else), `GetOllamaIndexUrl()` = `{base}/ollama/index.json`. No Hugging Face fallback for them. The DemoConsole gains `WGSLDUMP` (offline WGSL of any kernel).
- **CUDA before Ampere (fix; Seven, an RTX 2060)**: the tensor-core kernels (`Trellis2/MmaGemm`, `MmaAttention`: `mma.sync.aligned.m16n8k16` with f16 / bf16 operands, `cvt.rn.f16x2.f32`, `cvt.rn.bf16x2.f32`, all sm_80) were chosen on any CUDA device, so on a Turing card (sm_75: every RTX 20 and GTX 16) every ONNX Conv that reached them (the f16 conv in `SparseKernels`) failed to load (`CUDA_ERROR_INVALID_PTX`, ptxas "Feature ... requires .target sm_80 or higher"), taking Vertex's hearing path down (Parakeet, Nemotron, Smart Turn). New `Kernels/CudaCaps` reads the device's compute capability: the tensor-core kernels from sm_80, the dp4a GEMVs (`FusedDequantMatMul`, opt-in) from sm_61; below that the portable kernels the other backends run. These are ML's only hand-written PTX (`CudaAsm`) users. Test `CudaCaps_ChoosesKernelsByComputeCapability` (the thresholds from Maxwell to Blackwell, and this device's choice against its own capability); the sm_75 card itself, verified by Seven on the RTX 2060 (Vertex's GPU category: 20 passed / 33 failed on 5.8.0, 52 / 1 on 5.8.1-local.1 with no sm_80, INVALID_PTX or INVALID_HANDLE anywhere in the run; the one failure is a tool-choice test under investigation). Pascal and older (the dp4a gate) is held only by the threshold test: no such card here.
- **Repetition penalty: once per distinct token (fix), and on the device in `GgufBatchDecoder`**: `TextGenerationSampler.ApplyRepetitionPenalty` penalised a token once per occurrence in the window (1.3^5 = 3.7x for a token seen five times); transformers' `RepetitionPenaltyLogitsProcessor` (read in transformers 5.20.2: it gathers the original logit at every listed id, penalises it once and scatters it back) and llama.cpp penalise each distinct token once, and so does it now. It sits behind the `/ai-chat` page (`GgufGenerator`, `RepeatLastN` window) and `TextGenerationPipeline`. Test `Sampler_RepetitionPenalty_PenalizesSeenTokens` adds a repeated token (red-checked: the old loop fails it). `GgufBatchDecoder.Draw` / `GenerateAsync` take `repetitionPenalty` and `repeatLastN`: each sequence's drawn tokens go into a ring on the device as the draw kernel writes them (so the window follows pipelined and captured steps with no host involvement; WebGPU capture passes restore it outside the recording windows), and a kernel penalises each row's logits before the candidates, one thread per window slot, a slot skipped when a more recent one holds the same token. At penalty 1 the kernel is not dispatched (it cost WebGPU 7% of a one-sequence step: 135.7 against 146.0 tok/s). The host-draw path reads the rows and applies `ApplyRepetitionPenalty`. Gates: `GgufBatchDecoder_DeviceDraws_MatchHostSampler` adds penalty cases on built logits against `ApplyRepetitionPenalty` + `SampleLogits(u)` (windows with repeats and negative logits; greedy, sampled, whole row forced; and the window's edges: 20 drawn tokens in a 12-token ring, the last 8 penalised, the best token newest and the next two only outside the window), all equal on CUDA, OpenCL, WebGPU, Wasm; `GgufBatchDecoder_GreedyMatchesGenerator` adds greedy device = the host path at penalty 1.3 over the last 8 (and different from unpenalised greedy), the pipelined penalised run = riding along, and the device window after 71 draws (the ring wrapped) = the last 8 tokens each sequence drew. Red-checked: compounding on the device, the host fix reverted, the newest token skipped (caught by the window-edges case; the model gate alone missed it: greedy never wanted to repeat its newest token), no ring restore around the WebGPU captures (greedy device then differs from the host and pipelined from riding along). A first red-check of "no distinct-token check" passed: two threads racing on one logit both write the once-penalised value; the check exists to make one thread the writer.
- **Face pipelines on the device** (`YuNetFaceDetector`, `SFaceRecognizer`; found by Data reviewing SpawnDev.AI's face engine): the letterbox and the alignment were .NET pixel loops into a managed float array uploaded each call, the aligned-face conversion a .NET loop, and both waited twice per read (`SynchronizeAsync` before `CopyToHostAsync`); the detector read all twelve output tensors back one by one (13 waits, about 540 KB) and decoded 8,400 anchors on the host. Now: `DetectAsync` and `EmbedAsync` take managed bytes, a JS `TypedArray` (its bytes go to the device without entering .NET) or an `ArrayView1D<int>` already on the device, with a `PixelOrder` (Bgra, Rgba), all three funnelling into one device path; the letterbox, the alignment (OpenCV `alignCrop`, rounded to bytes as its 8-bit output is) and the conversion are kernels writing the network input in a reused buffer; the anchors are decoded and thresholded on the device and appended through a counter, so one read of about 16 KB brings the count and the faces (overlap suppression of those few stays on the host). WebGL cannot hand out slots from an atomic (its `Atomic.Add` is a vote emulation returning 0) and captures one element per store site per thread, so there the decode writes every anchor's sixteen numbers, one thread each, and the host filters one read. The first decode kept the counter in the faces buffer: WebGPU then typed the binding atomic and emitted the plain stores as plain assignments, which Tint rejects, and the invalid pipeline ran as a silent no-op (reported to and fixed by Data in SpawnDev.ILGPU, 5.4.15-local.1); the counter has its own buffer now regardless (an atomic-typed buffer makes every store atomic). New gate `Face_DeviceStages_MatchHostReference`, no model, all six backends: the letterbox = the host's to 0.02 levels (CUDA / OpenCL fuse a multiply-add into the sample coordinate: up to 1.0e-3 measured, 0 elsewhere) and an RGBA picture = its BGRA twin, the alignment within one level of the host and of OpenCV's crops, the conversion exact, the anchor decode = the host's field for field (3,254 and 143 faces from built outputs, one read and two) in both modes (WebGL: dense only). Red-checked: no half-pixel centre, red and blue swapped, the count not copied, a wrong dense field. `Pipeline_FaceRecognition_MatchesOpenCvAndSeparatesPeople` on the device path: CUDA, OpenCL, WebGPU and CPU, embeddings cosine 1.00000 to OpenCV's, the same person 0.738 / 0.607, different people at most 0.257. Tool: the ML DemoConsole's `WGSLDUMP <type> <method> <out.wgsl>` writes any kernel's WGSL offline (SpawnDev.ILGPU `ShaderCompiler`, no GPU).
- **`GgufBatchDecoder` on WebGL (fix)**: the candidate gather takes its slots from `Atomic.Add`, which WebGL cannot return (SpawnDev.ILGPU's vote emulation returned 0, so the candidates were silently wrong there; 5.4.15-local.1 refuses such a kernel at load). On WebGL the forward now ends at the logits (`NoCandidates`) and a draw reads its row (`SampleLogits`, the reference the candidates are gated against); device draws throw `NotSupportedException` there (no groups). `GgufBatchDecoder_GreedyMatchesGenerator` now runs on WebGL in a short form: 8 greedy tokens, one sequence and two rows, = the generator's (no decoder gate ran on WebGL before, and the first run failed: the three-kernel attention's softmax, a thread per row rewriting the row from a loop, stores more than one element per store site, which WebGL's transform feedback cannot capture; it is now a row-statistics kernel and an elementwise normalise, the same arithmetic). Red-checked: candidates left on under WebGL are refused at kernel load by 5.4.15 (`UnsupportedKernelFeatureException: Atomic.Add`).
- **SpawnDev.ILGPU 5.4.15-local.1** (Data: WGSL atomic struct-field plain access, WebGPU readbacks throw pending shader errors, WebGL `Atomic.Add` refuses what it cannot emulate).
- **`GgufBatchDecoder`: tokens drawn on the device, steps pipelined**: the draw is a kernel at the end of each step (`Draw`, `StepDrawnAsync`, `ReadDrawnAsync`; `GenerateAsync` by default, `DeviceSampling = false` for the host draws). It draws from the 64 candidates as `SampleAsync` does, or, when more than 4096 tokens reach the floor or the nucleus is wider than the candidates, exactly from the whole row: the nucleus' last logit is found by bisecting the float's order key (33 passes, each a group sum over the row), ties taken in id order by a scan over the threads' contiguous id ranges, the draw the same search for u x the nucleus mass. Its uniform is a hash of (seed, sequence, position) (`DrawUniform`), so a draw does not depend on which other sequences are in the step, and `SampleLogits(..., double u)` is the host's draw from the same uniform. The token goes where the next step reads its input, so no step waits for the host: `GenerateAsync` queues step P before it reads the tokens of P (two read rings: WebGPU keeps one staging buffer per source buffer), and a sequence that drew a stop token rides one step more. WebGPU captured steps keep the input tokens aside and put them back before each capture pass, outside the recording windows. The host-draw path waits once per step instead of twice (`SynchronizeAsync` before the candidates read was a second round trip; the read is ordered after the queued kernels on every backend), and the candidates are read only when a draw needs them. Qwen2.5-0.5B Q8_0, warm, one / four sequences: WebGPU 105.0 / 315.5 tok/s before, 130.8 / 356.2 with one wait per step, 146.8 / 560.9 with device draws (the single-sequence engine's captured WebGPU decode: 114.5); CUDA 151.8 / 525.0 and OpenCL 175.1 / 588.8 with device draws, 154.2 / 534.5 and 178.0 / 595.2 with host draws (on desktop every host write already synchronises the stream, so the draws move nothing there). The `/self-consistency` page in Chrome: eight answers 17.1 s, 225.8 tok/s (19 s, 208 before). Gates: `GgufBatchDecoder_GreedyMatchesGenerator` now checks device draws against `SampleLogits(u)` over 24 steps of four sequences (the candidates path 96/96, the whole row forced 96/96, T 1.5 top-p 0.99 with 91 nuclei wider than the candidates 95/96 plus one float tie 1e-8 from a boundary; a mismatch counts as a tie only when u is within 1e-5 of the device token's interval), the pipelined `GenerateAsync` against an unpipelined loop riding all four sequences along, and greedy device draws = host draws; the new `GgufBatchDecoder_DeviceDraws_MatchHostSampler` runs the candidate and draw kernels on built logits without a model (`DrawRowsAsync`): 64 rows of 50,003 per case, random, forced, flat, 300 exact ties at the nucleus cut spread over the row, ties at the maximum (greedy and T 0.3), all equal on CUDA, OpenCL and WebGPU. Red-checked: the candidates draw with 1 - u, the mass above the cut dropped (caught only by the tie case: without ties a fallback gives the right answer), the same at the draw, the bisection cut to 16 passes, the read started before its step, and no restore around the WebGPU captures.
- **Models host**: mirrored to models.spawndev.com (sha256 matched against Hugging Face, re-downloaded through the public domain): `bartowski/Qwen2.5-Math-1.5B-Instruct-GGUF` (the Q4_K_M the self-consistency page loads), `onnxmodelzoo/udnie-9` and `onnxmodelzoo/pointilism-9` (two of the style page's five styles came from Hugging Face), `onnxmodelzoo/mobilenetv2-12` (models page). The models page listed RMBG 1.4 as `Xenova/rmbg-1.4`, which Hugging Face answers 401: now `briaai/RMBG-1.4`. Audit (`tools/audit-demo-models.mjs`, storage cleared per route) of 17 routes: zero Hugging Face requests, all pass. The Whisper page printed its real-time factor as "1.589...:F1x realtime": now "1.6x realtime".
- **Faster quantised decode (Q8_0, Q4_K, Q6_K)**: `FusedDequantMatMul.ForwardRows` has word-wise kernels for the three types. A thread decodes one word of weights once (the block scale read once, the fp16 exponent built in the float's bits instead of a `MathF.Pow` per element, Q4_K's minimum folded into the weight) and multiplies it into all M rows, with neighbouring threads on neighbouring words so the weight and input reads coalesce. `Forward` at M = 1 (every GGUF decode step) now takes them too, WebGPU included (it ran the per-element kernel): they barrier only in the final reduction. RTX 4070 (`tools/llm-bench/gemv_rows_bench.cs`): one row 2.2x the Q8_0 GEMV, 2.5x the Q4_K one, 3x the Q6_K one; eight rows 1.5x to 3x the per-element multi-row kernel. Qwen2.5-0.5B Q8_0 greedy decode: CUDA 94.6 to 140.3 tok/s, WebGPU (decode capture) 85.7 to 114.5 tok/s, token-identical; batched, four sequences: CUDA 186.9 to 252.5, WebGPU 126.4 to 175.4 tok/s. Gate `Gemv_Rows_AllTypes_MatchOracle` (Q8_0 / Q4_K / Q6_K / Q4_0 at M = 1, 3, 8 against the CPU dequant oracle; red-checked); the GEMV and fused-dequant suites pass on CUDA, OpenCL, WebGPU and CPU. `GGUF_GEMV_ROWS_GENERIC=1` (or `ForceGenericRows`) restores the old kernels; the opt-in CUDA dp4a / warp GEMVs keep precedence.
- **Self-consistency** (`SelfConsistency`): the last `\boxed{}` of a reasoning chain, a normaliser that folds the spellings LaTeX allows for one answer, and the vote (most votes, ties to the first seen). `GgufBatchDecoder.GenerateAsync` gained `onFinished`, and a finished sequence now leaves the batch (it rode along to the end of the longest one, so a step often ran mostly idle rows): `StepAsync(tokens, sequences)` advances only the given sequences, the cache kernels find each row's region through a sequence map. Gate: the shrinking batch gives the same tokens as riding along (red-checked). Its norms ran a thread per row walking the row twice: 46% of a step (`ProfileKernels` / `tools/llm-bench/batch_profile.cs`: a sync after each kernel, time by kernel). Now the library's group RMSNorm, each residual add fused with the norm after it (`AddRMSNormFused`, the residual stream alternating between two buffers): Qwen2.5-Math-1.5B Q8_0 on CUDA, one sequence 38.8 to 78.5 tok/s, eight 226.9 to 359.0 tok/s; the gate's four sequences (0.5B over HTTP) CUDA 249.7 to 434.4, OpenCL 374.5 to 489.5, WebGPU 166.8 to 195.5 tok/s. Attention is now split-K (`FusedAttention`, on where a group can be a head wide): a group per row, head and chunk of 256 keys computes the chunk's scores, max, exp-sum and P.V, and a second kernel merges the chunks, replacing scores, a thread-per-row softmax and a P.V that walked every key per output. At a 905-token context (1.5B Q8_0, CUDA) one sequence 30.8 to 74.2 tok/s, eight 147.8 to 274.8 tok/s. Gate: at 489 tokens the logits match the three-kernel path to 2-4e-6 after the prefill and four decode steps on CUDA, OpenCL and WebGPU (red-checked). Where their block types agree, q, k and v (q and k when v differs, as in Q4_K_M) are joined into one matrix at load and gate and up into another, with bias, rotary and the cache store in one kernel and SwiGLU reading the joined rows (`JoinProjections`, env `GGUF_BATCH_SEPARATE=1` to turn off): a layer goes from 19 kernel launches to 11. Gate: bit-identical logits to separate projections on CUDA, OpenCL and WebGPU (red-checked); four sequences CUDA 473.1 to 530.9, OpenCL 511.2 to 603.1, WebGPU 191.7 to 240.1 tok/s. The 50 MATH problems (greedy plus 8 samples each) now take 22.3 minutes instead of 52.8 on CUDA, with the same scores. On WebGPU a decode step is captured once per (live sequences, temperature) and replayed with one interop crossing (`CaptureWebGPU`, on by default; WebGPUDispatchPlan), the position patched into the scalars that carry it, found by diffing captures at two positions; attention keeps one shape for the whole generation (every chunk the cache holds). Gate: captured decode = step-by-step encoding token for token over 157 replayed steps and three plans (red-checked); four sequences 240.1 to 288.2 tok/s. The kernels now read the position from a one-int device buffer instead of a scalar, so a captured plan has nothing to patch: a step is three small writes and the replay. WebGPU, one sequence (warm) 88.2 to 105.0 tok/s, four 293.2 to 315.5. The decoder now also reads qwen3 (per-head q / k RMS norms, no biases, the head width from `attention.key_length`: Qwen3-0.6B's query is 2048 wide on a 1024 model) and llama (rotary on adjacent pairs, `GGUFGraphBuilder.UsesNormRope`; SmolLM2); a missing bias is zeros, and partial rotary or `rope_freqs` (llama 3 scaling) throw `NotSupportedException`. Gate `GgufBatchDecoder_OtherArchs_GreedyMatchesGenerator`: Qwen3-0.6B and SmolLM2-360M greedy = the existing generator, three rows identical, on CUDA, OpenCL and WebGPU (red-checked both ways). `tools/prm-harness/sc_eval.cs` runs the pilot's 50 MATH-500 problems on our engine (greedy plus 8 samples decoded together) and `score_sc.py` scores them with math_verify. Demo page `/self-consistency` ("Many Answers, One Vote", not yet verified in a browser): N answers stream side by side and the vote updates as they box results. `SelfConsistency.IsDecided(vote, pending)`: true when the pending chains cannot change the winner (an exact early exit); the page stops the other answers then ("Stop when the vote is decided", on by default; in Chrome both example runs were decided after 5 of 8). Test `SelfConsistency_ExtractNormalizeVote`.
- **Batched decoding: N continuations of one prompt together** (`GgufBatchDecoder`, Qwen2-family GGUF): the prompt is prefilled once and its K/V forked into one cache region per sequence; every step feeds the N sequences' tokens as one batch, so each quantised matrix is read once per step for all N (`FusedDequantMatMul.ForwardRows`: a multi-row GEMV, one coalesced pass over a weight row for up to 8 rows; the general kernel streamed the row once per output). `GenerateAsync` samples each sequence with its own generator (greedy or temperature + top-p). Gate `GgufBatchDecoder_GreedyMatchesGenerator` (Qwen2.5-0.5B Q8_0): greedy identical to the existing generator, four greedy rows identical, four samples distinct, on CUDA, OpenCL and WebGPU. Measured (CUDA, Qwen2.5-Math-1.5B Q8_0, 160 tokens, file on disk): one sequence 21.4 tok/s, eight 140 tok/s in total (8 answers for 1.2x the time of one). Why: Plans/test-time-search-2026-10-31.md (on 50 MATH-500 problems, the majority of 8 samples took Qwen2.5-Math-1.5B from 66% to 80%; a PRM added ~2). Each step stays on the device until a few thousand floats come back: the embedding rows are gathered and dequantised there, and every row ends with its exact 64 best tokens (ties to the lower id: the 64th-best chunk maximum is a floor at least 64 tokens reach; those tokens are gathered and sorted) plus its softmax mass in partial sums. `SampleAsync` draws from them, the same draw as `SampleLogits` on the full row (reading the row only when the nucleus is wider than the candidates). Gate: 96 of 96 sampled draws equal the full-row sampler, and at most a tenth may fall back to the row. Over HTTP (Qwen2.5-0.5B Q8_0, one / four sequences): CUDA 9.8 / 13.3 to 34.6 / 186.9 tok/s, WebGPU 2.6 / 10.7 to 22.5 / 126.4 tok/s. API: `PrefillAsync` / `StepAsync` take the temperature and no longer return logits (`ReadLogitsAsync` reads them).
- **On SpawnDev.ILGPU 5.4.14** (packed int8 dot products: `IntrinsicMath.Dot4I8Packed`, WGSL `dot4I8Packed`, CUDA dp4a, `Capabilities.PackedInt8DotProduct`).
- **W8A8 with two-level activation scales; on by default for Wan in the browser** (`Q8Linear`, `Flux2Weights.EnableW8A8` / `AutoW8A8`, `Flux2Weights.Linear`; Wan's DiT, LTX's DiT and the T5 encoders call their matrices through it): 8-bit weight blocks times 8-bit activations on packed int8 dot products, int32 accumulation, no bf16 copy of the matrix; generated kernels (`tools/trellis2-harness/reference/gen_q8_gemm.py`: 128x64 tiles, 8x4 outputs per thread, padded shared rows). The activation scales are the new part: a float scale per block of 32 and a power-of-two exponent per sub-block of 8 (the sub-block quantised up to 2^7 times finer), the sub-blocks' int32 dots shifted into one integer sum per block, so the float fold stays one per block while the precision follows the sub-blocks. Measured on Wan 2.2 Turbo 832x480 x33 against the bf16 video (8-bit weights alone 30.8 dB): one scale per 32 values 27.4 dB, per 16 27.8, per 8 30.2, two-level 32.4 dB. A model takes W8A8 automatically on WebGPU with native packed dots only when it costs no more than its 8-bit weights (within 1.5 dB; `Wan_W8A8_ClipCost`, enforced for the default scales): Wan does (Chrome: transformer 5.0 -> 4.5 s per step, 31.6 dB vs the float video); LTX-Video does not (25.6 vs 32.1 dB); the T5 encoders always use the float GEMM (one prompt went to 0.14 relRMS). CUDA keeps its tensor cores. Gates: `W8A8_Linear_MatchesAndTimes` (every Wan layer shape, identical on every lane; red-checked: 1.10 without the signed-byte correction, 0.63 without the sub-block shift), `Wan_W8A8_MatchesDequantizedGemm` (one forward 3.2e-3 / 3.7e-3), `Wan_W8A8_ClipCost`, `Wan_W8A8_OverHttp`, `Ltx_W8A8_OverHttp` (measurement).
- **MagCache for Wan 2.2** (`WanRequest.MagCache` = `WanMagCache`, `WanDiT.CacheResiduals` / `Forward(..., reuseResidual)`, `WanRequest.MeasureMagRatios`; console `--magcache`, `/video` on by default for the standard transformer): calls whose residual MagCache's calibrated magnitude ratios predict reuse the last one instead of running the 30 blocks (Ma et al., NeurIPS 2025; its rule, defaults and TI2V-5B tables, Apache-2.0). Gates: the skip pattern equals MagCache's own code for 30, 40 and 50 steps (`WanMagCache_Decisions_MatchMagCache`); a reused call equals the full call on the same input and the cache leaves a full call bit-identical (`Wan_MagCache_ReuseEqualsFullCall`, CUDA + OpenCL; red-checked: 3.77 without the residual). Our calibration reproduces MagCache's table (mean |diff| 0.0017). Measured (RTX 4070, 640x352 x17, 50 steps): 1.39x at 28.6 dB PSNR vs the plain clip (threshold 0.04), 1.59x at 27.6 dB (0.12); in Chrome WebGPU at 30 steps (`Wan_MagCache_OverHttp`): 26 of 60 skipped, 139 s -> 97 s, 24.2 dB. `/video` now runs the standard transformer at 50 steps with MagCache (about the cost of 30 plain steps).
- **Token reduction for Stable Diffusion** (`SdUNet.TokenMerge` = `SdTokenMerge`, `SdUNet.TokenDownsample` = `SdTokenDownsample`): ToMe for SD (tomesd's bipartite soft matching) with ComfyUI's TomePatchModel placement (queries merged) or tomesd's (queries, keys and values), and ToDo (keys and values downsampled: nearest, nearest-exact, area). Every step runs on the device: fp32 similarity GEMM in row chunks, ranks by counting, per-destination member lists by count / prefix / fill. Gate `Sd15_TokenReduction_MatchesTomesdAndToDo` vs diffusers with tomesd's own matching and ToDo's interpolation: 1.1e-6 to 3.5e-6 on CUDA (exact math) and OpenCL, every method 0.25 to 0.36 away from plain; red-checked (1.4e-1). Measured (`Sd15_TokenReduction_PictureQuality`, RTX 4070): one 1024 px prediction 606 ms plain, 373 ms ToMe 0.5, 294 ms ToDo 2x; the 512 px DDIM-20 picture: ToDo nearest 1.25x at 21.0 dB PSNR against the plain picture, ToMe 0.5 1.11x at 20.2 dB.
- **Narrated stories** (`StoryNarrator`, `LtxStoryWriter.WriteAsync(..., narrate: true)` returning `LtxStory` with `Shots` and `Narration`): the story writer also writes one short narrator line per shot, and Kokoro speaks each line from the moment its shot starts (a line longer than its shot is spoken faster, up to 1.3x; lines never overlap; one track as long as the video). `/video` Story mode gets Narrate (on by default), a narrator voice and an editable narration box; the sound plays with the clip (Replay plays it again) and goes into the downloaded WebM (VP9 + Opus). Measured in Chrome: shots and narration written in 60 s, the narration spoken in about 7 s after the last shot (Kokoro 82M), the 10.7 s story downloaded as a 5.7 MB WebM with its sound track. The narration request numbers the shots: unnumbered, Qwen3 4B narrated the first shot twice and never reached the last. Gate `StoryNarrator_Mix_PlacesLinesWithoutOverlap`, red-checked.
- **AI story writer** (`LtxStoryWriter`, `/video` Story mode "Write the shots", one-click example "AI writes the story"): one idea becomes a shot list, written in the tab by Qwen3 4B (the 2.4 GB file the FLUX 3 caption writer already uses), one LTX-Video prompt per line, shown as it is written and editable; then each shot extends the clip from the last. Measured in Chrome (RTX 4070, WebGPU): 3 shots written in 46 to 50 s including the model load, the whole 257-frame story in 221 s from one click (`tools/drive-video-page.cs` with `VIDEO_DRIVE_AISTORY=1`). Host-side gate `LtxStoryWriter_Parse_OneShotPerLine` (it caught a parser bug on its first run).
- **Fix: `thinking: false` now reaches Qwen3** (`ChatTemplates.BuildChatPrompt`; `BuildChatMLPromptTokens(..., emptyThinking)`, `HasThinkingSwitch`): the flag only reached gemma4, so Qwen3 always reasoned first. A ChatML model whose template has `enable_thinking` now gets the template's empty `<think></think>` block. Found when the story writer spent its token budget reasoning and returned one cut-off shot of three. `SceneLayoutPlanner` (which asked for no reasoning) now gets it; `Flux3PromptUpsampler` now passes `thinking: true` so FLUX 3 captions are written exactly as before (the pages show the reasoning as it grows). Gate `ChatML_ThinkingOff_EmitsQwen3EmptyThinkBlock`, red-checked. ⚠️ For callers: a consumer that appended its own empty `<think></think>` block after `BuildChatPrompt(thinking: false)` (because ML did not) now sends it TWICE; SpawnDev.AI's chat did, and its Qwen3-0.6B answered its first request with an echo of the question (found 2026-11-01 as an apparent 5.8.1-local.1 regression; the word-wise GEMVs were cleared by `GGUF_WordwiseGemv_TokenIdenticalToPerTypeGemv`). Check the prompt's tail or `ChatTemplates.HasThinkingSwitch` before adding one.
- **`/video`, rebuilt as a studio:** one-click examples (animate the kitten, a landscape, a street at dusk; **keyframes**: fly from outside a house into its living room; **a story in three shots**; a two-pass fox), five modes (text to video; animate a picture; morph / keyframes between a first and a last picture; **Story**: one shot per line, each extending the clip, 10+ second videos; **extend** the clip on screen from its last 17 frames, the new frames appended), pictures from files or **the camera**, and a **live preview**: the clip forms on screen at every denoising step. Driven end to end in Chrome by `tools/drive-video-page.cs` (RTX 4070, WebGPU): kitten 59 s, extension +80 frames in 58 s, keyframes 58 s, a 257-frame story in 2.4 min.
- **`LtxPipeline.KeepLoaded`** (and IDisposable): the DiT, the VAE decoder and encoder and the latent upscaler stay on the device between generations (about 5 GB with the 8-bit DiT); `/video` "Keep loaded" (off by default, for GPUs above 8 GB). Measured in the browser, a 704x480 x97 image-to-video clip: first 59 s (T5 17.7 s, VAE encode 3.1 s, DiT load 9 s, 7 steps 17 s, decode 11 s), the same prompt again 35 s, with Keep loaded 30 s.
- **RGBA frames** (`LtxRequest.RgbaFrames`, `WanRequest.RgbaFrames`, `WanVideo.FramesRgba`, `LtxVae` / `WanVae.DecodeRgbaFramesAsync`): the clip converted to 8-bit RGBA on the device and read back a frame at a time instead of a float array of the whole clip (393 MB at 704x480 x97). The browser tab ran out of .NET memory after four float clips; with RGBA frames a three-shot story after three clips is fine. Bit-identical to `GetFrameRgba` of the float frames (0 bytes differ, CUDA / OpenCL / WebGPU).
- `Examples/11.VideoGen.Console --ltx --end-image PATH`: the last frame as a keyframe (with `--image`, a morph / fly-through between two pictures).
- **Live previews:** `LtxPipeline.Preview` / `Wan22Pipeline.Preview` hand out every step's x0 estimate (`x - sigma * v`, per token in the conditioned path), and `LatentPreview.Ltx` / `.Wan` turn a latent into colours with linear maps fitted by least squares over clips this library decoded (`tools/ltx-harness/fit_latent_preview.py`; the console's `--save-latent` writes the latents it fits from).
- **Prompt encodings are cached** (`LtxPipeline`, `Wan22Pipeline`: the last 8 prompts): the 5 to 6 GB text encoders stream once per prompt, so a new seed, another mode, an extension or the second pass of the recipe with the same prompt skips them (in the browser about half the time of a short clip).

## 5.8.0 - 2026-10-30 - on SpawnDev.ILGPU 5.4.13: LTX-Video in every mode (image to video, keyframes, clips, the x2 upscaler two-pass recipe), video on 8 GB GPUs, SD UNet patches

- **Wan 2.2 Turbo in 4 bits** (`wan22_ti2v_5b_dit_turbo_q4.safetensors`, 3.1 GB, hosted; demo "Turbo 4-bit", console `--turbo --dit turbo_q4`): with the tiled decode, 1280x704 x33 peaks at 4.8 GB (94 s on an RTX 4070), so the fast 4-step model runs at its native size on 8 GB GPUs. New gate `Wan_TurboDiT_Quantized_MatchesBf16` puts the cost on record (one forward vs the bf16 Turbo: 8-bit 1.6e-2 / 5.7e-2, 4-bit 0.15 / 0.37; clips from the 4-bit file match the 8-bit one's subject and motion). The Wan repo on models.spawndev.com gets a README with per-file change notices and the Apache-2.0 licence text.
- **Wan 2.2: tiled VAE decoding** (`WanRequest.TiledDecode`, `WanVae.DecodeTiledAsync`, console `--tiled-vae`; diffusers' `AutoencoderKLWan.enable_tiling()`: 256 px tiles, 192 px stride, blended before the pixel unshuffle): the 720p decode needs 2.5 GB instead of 8.4 GB, so 1280x704 runs on an 8 GB card with the 4-bit DiT (peak 4.8 GB measured). Gated against diffusers' own tiled decode (diffusers' Wan 2.2 VAE checked against the official one first: 8e-7): 2.9e-4 CUDA / 2.5e-4 OpenCL, the tiling's own effect identical to the reference's (1.769e-2); red-checked.
- **LTX fits 8 GB GPUs** (measured): the VAE decoder, encoder and latent upscaler recycle their large temporaries by size and free each as soon as it is consumed (`ActivationPool`, also used by the Wan 2.2 VAE: its 720p decode 10.2 -> 8.4 GB, 832x480 x49 5.4 GB, every Wan VAE gate and the browser pipeline unchanged; three full-size activations live instead of five, no allocation or fence per convolution). Peak device memory over the baseline, RTX 4070 CUDA, 8-bit DiT and T5: text to video 704x480 x 97 6.5 -> 4.5 GB, the two-pass recipe -> 896x576 9.2 -> 6.2 GB (every other stage 3.2 GB or less); results bit-identical (all LTX gates re-run, CUDA / OpenCL / WebGPU); the browser two-pass run 103 -> 92 s. `tools/ltx-harness/gpumem.py` measures peak memory per stage of a VideoGen.Console run.
- **LTX-Video's two-pass recipe and the x2 latent upscaler** (configs/ltxv-2b-0.9.8-distilled.yaml): `LtxRequest.Upscale` runs a first pass at 2/3 of the size (the official arithmetic), `LtxLatentUpsampler` (ltxv-spatial-upscaler-0.9.8: 3D convolutions, GroupNorm resblocks, per-frame 2x2 pixel shuffle, AdaIN; fp16 export `export_upsampler_f16.py`, hosted with its own licence file) and a second pass at twice the size from the upsampled latent re-noised to sigma 0.9094 (`LtxRequest.Latents`, `SecondPassSigmas`); `UpsampleLatentAsync`, `FirstPassSize`. 704x480 x 97 with a first frame -> 896x576 in 35 s on CUDA, 103 s in the browser (8-bit DiT). `/video` gets a Two-pass option for LTX, the console `--upscale`. Gated against diffusers' pipelines chained: the upscaler 4.1e-6 against fp16-rounded weights (the fp16 export itself costs 7.1e-4), each two-pass stage on the reference's input 6.5e-6 / 5.9e-5 (also in the browser); red-checked. At small sizes the sampler amplifies tiny differences (the reference vs itself with an fp16 encoder: 9.7e-4 at 288x192), measured and documented.
- **Fix (licence text, my error in this release cycle):** Docs/video.md, the CHANGELOG and the `/video` hint said the LTXV 0.X licence has no revenue threshold. It has one: entities with annual revenues of at least $10,000,000 must obtain a paid commercial licence from Lightricks (section 2). Corrected everywhere, including the model repo's README.
- **LTX-Video image to video and video conditioning** (diffusers' `LTXConditionPipeline`): `LtxRequest.Conditions` (`LtxCondition`: a picture or a clip, frame index, strength; `LtxCondition.Image` for image to video), with the VAE encoder ported (`LtxVaeEncoder`: the causal 3D encoder with the 0.9.5 residual space-to-depth downsamplers, 694M parameters, fp16 export `export_vae_encoder_f16.py`, hosted beside the decoder), per-token timesteps in the DiT (`LtxDiT.Forward` with `LtxTimestepSegment` runs, token-major latents, `SetPositions` for explicit token positions: the reference's causal time positions and keyframes at later frames), the masked per-token Euler steps and the image-conditioning noise. `PromptEmbedding`, `DenoiseAsync` (the latent before the decode) and the reference's draws as optional inputs. `/video`, `Examples/11.VideoGen.Console --ltx --image` and `Examples/12.VideoGen.Wpf` take a first frame for LTX. Gated against the real `LTXConditionPipeline` (480x320 x 25, its draws): exact math 1.4e-4 on the final latent (condition latent 5.6e-6) on CUDA, 1.2e-4 on OpenCL, 1.9e-4 in the browser (WebGPU, files over HTTP), 5.2e-2 with the bf16 tensor cores, 1.2e-1 with the hosted 8-bit DiT (identical on CUDA and WebGPU: the quantisation's cost); the encoder 1.9e-4 / 1.7e-4 vs the float32 reference; the conditioned DiT 3.5e-5; a keyframe at a later frame (strength 0.7) and clip conditioning (a 17-frame clip at frame 8, a 9-frame clip at frame 0 with strength 0.6) match the pipeline to 2.3e-4 / 7.2e-6 per latent frame; red-checked four ways. The reference ran with TF32 off: PyTorch's default TF32 convolutions had put 8e-4 into its own encoding of the picture.
- **HyperTile now matches ComfyUI's node** (found by SpawnGen's parity test against ComfyUI: 40 % off the picture): ComfyUI tiles only the queries; k / v are projected from the untiled tokens and reshaped by q's batch, so query tile t attends to the band of flat tokens [t * L, (t + 1) * L), not its own tile. That pairing is the default; `SdHyperTile.TileKeysAndValues = true` keeps true tiled attention. Gated vs diffusers with ComfyUI's pairing: 2.7e-6 OpenCL (true tiles 2.8e-6), the two modes 0.43 apart; red-checked (0.35).
- **Latents of any size** (ComfyUI parity): the UNet no longer requires sides that are multiples of 8. Odd sides halve upward and every upsampling block resizes (nearest) to the size of the skip connection it meets next, as ComfyUI's `Upsample(output_shape = hs[-1].shape)` and diffusers do; for multiples of 8 this is exactly the old 2x. Gated at a 36x44 latent vs diffusers: 5.5e-5 CUDA / 9.2e-7 OpenCL.
- **LTX-Video in the browser and hosted:** `LostBeard/LTX-Video-2B-0.9.8-distilled-ILGPU` on models.spawndev.com (bf16 + 8-bit DiT, 8-bit T5, VAE decoder, tokenizer, the LTXV licence and change notices), so the `/video` LTX option and `LtxPipeline.DefaultRepo` load without setup. 704x480 x 97 frames in 72 s on WebGPU (RTX 4070); every stage gated in the browser against the reference. **Fix:** `LtxVae.DecodeAsync` without decode noise failed on WebGPU ("storage buffer aliasing": the latent was passed as its own noise); a separate kernel now runs without noise. `LtxPaths.InRepo` defaults to the hosted 8-bit T5. **Fix:** `Examples/11.VideoGen.Console` defaulted `--text` to bf16, which the models host does not serve (Wan and LTX): the default is q8. The licence description in Docs/video.md is expanded (use restrictions, redistribution terms, and the $10M-annual-revenue commercial clause of section 2).
- **Self-Attention Guidance pieces** (ComfyUI's SelfAttentionGuidance): `SdUNet.RecordMiddleSelfAttention` + `ReadMiddleAttentionAsync()` give the middle block's first self-attention as ComfyUI's per-key mass (softmax mean over heads, summed over queries; three bounded kernels, the prediction unchanged), and `SdGuidance.SagBlur` is ComfyUI's create_blur_map (mask grid, nearest upsampling, 9-tap Gaussian with reflect padding); the caller does ComfyUI's post-CFG step. Gated vs diffusers + ComfyUI's code: mass 3.2e-4 CUDA / 1.4e-6 OpenCL with no threshold flips, blur map 9.8e-9; red-checked.
- **HyperTile** (ComfyUI's HyperTile node): `SdUNet.HyperTile = new SdHyperTile(tileSize, swapSize, maxDepth, scaleDepth)` runs the self-attention of the first resolutions inside tiles (see the entry above for the k / v pairing). ComfyUI's code taken literally: the token grid round(sqrt(hw * W / H)) x round(sqrt(hw * H / W)) (transposed for non-square latents) and its random_divisor, whose torch.randint excludes the last candidate (swap size 1 or 2 is deterministic). Gated vs diffusers with ComfyUI's patch (2 x 2 tiles at 32x40): CUDA 6.0e-4 / OpenCL 2.8e-6 against a 0.28 effect; red-checked with the untransposed grid (1.6e-1).
- **Deep shrink** (ComfyUI's PatchModelAddDownscale, Kohya deep shrink): `SdUNet.DeepShrink = new SdDeepShrink(block, factor, afterSkip, down, up)` (bicubic / bilinear / nearest-exact, torch's F.interpolate semantics). Set it for the steps inside ComfyUI's sigma window. Gated vs diffusers with ComfyUI's patch at 36x44: 6.8e-5 CUDA / 9.2e-7 OpenCL, red-checked. Every existing SD gate re-run green on CUDA and OpenCL (56 / 0).

## 5.7.0 - 2026-10-30 - on SpawnDev.ILGPU 5.4.13: Stable Diffusion (SD 1.x / 2.x / SDXL), LoRA, ControlNet, TAESD

- **Stable Diffusion checkpoints** (`SdCheckpoint`, namespace `SpawnDev.ILGPU.ML.StableDiffusion`; [Docs/stable-diffusion.md](Docs/stable-diffusion.md)): the single-file `.safetensors` ComfyUI and CivitAI use (SD 1.x, SD 2.x 512 / 768-v incl. the sgm layout of `sd_turbo.safetensors`, SDXL base) streamed once onto the GPU as fp16, giving the UNet, the CLIP text encoder(s) and the VAE; the caller keeps the sampler, CFG and latents. Family, prediction type (ComfyUI's rules) and latent scale come from the tensors. LoRA merge (`ApplyLorasAsync`: kohya / PEFT / LDM / the old diffusers attention-processor keys, text-encoder keys, linear and LoCon, removable bit-identically; gated on LCM-LoRA SD 1.5 / SDXL, a text-encoder LoRA, pixel-art-xl). Split loaders for ComfyUI's UNETLoader / VAELoader / CLIPLoader / DualCLIPLoader (`SdUNet / SdVae / SdTextEncoder.LoadAsync`, `SdTextEncoder.LoadSdxlAsync`; LDM, diffusers, Hugging Face and OpenCLIP names). Gated against diffusers on the same files (RTX 4070): SD 1.5 UNet 5.4e-5 CUDA / 9e-7 OpenCL (85 / 217 ms per step at 512), a 20-step picture 7.2e-3 CUDA, 4.8e-5 OpenCL, 7.4e-5 in the browser (WebGPU, checkpoint over HTTP); SDXL UNet 6.2e-5 at 1024 (436 ms per step); SD 2.1 768-v 4.0e-4; VAE 1.1e-5 / 2.2e-4; LCM-LoRA 1.6e-3. SpawnGen matched ComfyUI's own renders on an RX 590 (SD 1.5 0.19 %, SDXL 0.0001, SD-Turbo 0.0000-0.0002). `BPETokenizer.EncodeCLIP` gains `padToken` (0 for the OpenCLIP towers). ControlNet (`SdControlNet`: ComfyUI's `control_model.*` single files and diffusers-format files incl. SDXL ControlNets; SD 1.5 canny residuals 8.3e-4 / eps 4.5e-4, SDXL canny 6.8e-4 / 3.4e-4 vs diffusers; caller-owned residual sets so one ControlNet can appear twice in a chain), TAESD / TAESDXL previews (`SdTaesd`, 1.2e-3 to 1.5e-3), LoRA and prediction-type inference on standalone components (`SdUNet.ApplyLorasAsync / InferPredictionAsync`, `SdTextEncoder.ApplyLorasAsync`).
- **Model merging and saving** (ComfyUI's ModelMerge* / CLIPMerge* / CheckpointSave / ModelSave / CLIPSave / VAESave, for SpawnGen): `SdUNet.MergeAsync` / `SdTextEncoder.MergeAsync` blend another loaded model in, tensor by tensor (`W = W * Self + W_other * Other`, computed in fp32 on the device), with `SdMerge.Simple / Add / Subtract / Blocks` reproducing ModelMergeSimple, ModelAdd, ModelSubtract and ModelMergeBlocks / SD1 / SDXL (longest block prefix wins, as ComfyUI). Merges and LoRAs apply in call order like ComfyUI's graph: a LoRA set applied after a merge stays replaceable, a merge on top of LoRAs bakes them in, `ResetAsync` returns to the file's weights (the originals are kept on the device; `restorable: false` skips that copy). `SdCheckpoint.SaveAsync` and `SdUNet / SdTextEncoder / SdVae.SaveAsync` write the current weights as a .safetensors file in the LDM layout (fp16, fp32 or bf16; ComfyUI's `v_pred` marker for v-prediction models), undoing the load-time layouts (convolution gather order, the transposed OpenCLIP projection, fused q | k | v rows) on the device and streaming out through `CopyToStreamAsync` (no .NET heap copy in the browser). Gated on CUDA: SD 1.5 and SD 2.1 saved and compared with the source files tensor by tensor, every value bit-exact at fp16 and the reloaded UNet's prediction bit-identical; ModelMergeBlocks 0.2 / 0.5 / 0.8 of SD 2.1 base with 768-v plus CLIPMergeSimple 0.3: 1.22e9 values, none more than one fp16 unit in the last place from ComfyUI's formula; the merge / LoRA order on SD 1.5 with LCM-LoRA. Each gate red-checked.
- **Inpainting UNets** (SD 1.5 / 2.x / SDXL inpainting, 9 input channels; ComfyUI's InpaintModelConditioning): `SdUNet.ConcatChannels` and `ForwardAsync(latent, concat, ...)` overloads (device and host) take the mask and the masked image's latent as diffusers and ComfyUI concatenate them, joined on the device. Gated vs diffusers on stable-diffusion-v1-5/stable-diffusion-inpainting (split loader, diffusers names): eps 7.5e-5 CUDA / 9.3e-7 OpenCL; the same UNet saved as an LDM single file and loaded through `SdCheckpoint` predicts bit-identically.
- **UNet patches: FreeU, FreeU_V2 and Perturbed-Attention Guidance** (ComfyUI's FreeU / FreeU_V2 / PerturbedAttentionGuidance nodes): `SdUNet.FreeU = new SdFreeU(b1, b2, s1, s2, V2)` and `SdUNet.PerturbMiddleSelfAttention` (PAG's perturbed pass: the middle block's self-attention returns its values; the caller combines `cfg + (cond - perturbed) * scale`). FreeU follows ComfyUI, not diffusers: the scales are chosen by the channel count of the features entering an output block, after ControlNet residuals, and ComfyUI's Fourier filter (threshold 1) is computed exactly from four DFT coefficients per channel (no FFT). Gated on SD 1.5 against diffusers with ComfyUI's code put in (the deepest level 4x5, an odd side): CUDA 1.3e-3 (the plain prediction's own 1.2e-3), OpenCL 3e-6; each patch moves the prediction 5.5e-2 to 9.7e-2 and switching it off is bit-identical; red-checked.
- **Fix: `MediaStreamCapture.StartWebcamAsync` never opened a camera.** SpawnDev.SpawnJS's `GetUserMedia(video: true, audio: false)` sent its constraints as an anonymous object, which reached the browser as `{}` ("At least one of audio and video must be requested"); fixed in SpawnDev.SpawnJS 3.0.7. The start also did not await the video's `play()` (a fixed 100 ms delay stood in for it, and a rejected play was an unobserved exception); it is awaited now, and the new `LastVideoError` says why a start returned false. New test `Webcam_StartWebcam_DeliversFrames` (Chromium's fake camera, browser lanes). The test harness never actually gave Chrome its fake camera (the flags were set as a `PLAYWRIGHT_ARGS` variable Playwright for .NET does not read, and only clipboard permission was granted): it now passes `--use-fake-device-for-media-stream` / `--use-fake-ui-for-media-stream` and grants camera and microphone.
- **Fix: a model whose graph has an InstanceNormalization node without an attribute dictionary failed to load** (`NullReferenceException` in the GroupNorm fusion of `GraphOptimizer`; the TFLite loader builds such nodes). It now fuses with ONNX's default epsilon. Test `Fusion_GroupNorm_InstanceNormWithoutAttributes_UsesDefaultEpsilon`. Found by a compiler-warning audit (Plans/warning-audit-2026-10-30.md), which also removed dead code and fixed broken XML documentation.
- **Portable flash attention at head widths 160 / 80 / 40** (the SD 1.x UNet's 8 heads); the D 128 / 64 kernels are unchanged.
- **Fix: odd-length biases in the tiled GEMM wrappers** (`SparseKernels`, `DiTKernels`): an fp16 / bf16 bias of odd length lost its last element when read as 32-bit words, so the last output channel of an odd-width linear / convolution got a wrong bias on WebGPU (read past the binding; CUDA / OpenCL happened to be right). Found by the SD VAE's 3-channel output in the browser.
- `SparseKernels.Linear` / `ConvTapsExact` gain `exact` / an fp16 bias (fp32 activations, no tensor cores).
- **Models host:** `mirrors.json` on models.spawndev.com lists the mirrored repos; a file it does not list goes straight to Hugging Face (no 404 probe per file). **Fix:** the browser OPFS cache now hits for a file served by Hugging Face (it re-downloaded every load: 2.1 GB per session for SD 1.5).
- **On SpawnDev.ILGPU 5.4.13** (from 5.4.3; SpawnDev.SpawnJS 3.0.7): 5.4.4's WebGPU byte copies / uploads / fills at unaligned offsets, WGSL fixes (an atomic buffer read across blocks, byte sub-view elements, struct initialisation), CUDA's ISA probe for older drivers and Half below sm_53; 5.4.5's loop unrolling no longer unrolls a constant-trip loop whose back edge starts inside an inner loop (silently wrong on every IR backend), `SubView(...).Length` is the sub-view's own length on every backend, WGSL / GLSL loop back-edge and Velocity loop fixes, pinned CopyFromCPU / CopyToCPU(ref T), and a kernel compile that needs far less memory (the generator's merge cache as bit sets: 5.5 GB -> 489 MB peak on the largest Codecs kernel, shaders byte-identical). 5.4.6 to 5.4.12: a guarded integer division no longer runs unguarded, big Velocity kernels no longer overflow the stack or exceed .NET's IL limits, Velocity loop / if-else / bool fixes, WebGPU sub-word and atomic fixes, WebGL store, sub-view and 64-bit fixes, Wasm sub-word sign and `ArrayView.Length` in helpers, CUDA / OpenCL loop-exit phi temporaries, sub-word conversion signs on every IR backend, and `OptimizationLevel.O2` as the default (5.4.9). 5.4.13 (found by ML): O2 had made Velocity's code 1.7x slower in loops (style transfer 4.4 s -> 2.6 s, = O1), and on OpenCL a kernel taking an fp16 sub-view at an offset read and wrote the wrong place (the SD merge of SD 2.1's token table corrupted other tensors). Release sweep on 5.4.13-local.3 (= 5.4.13; all lanes, RTX 4070, 2026-10-30): 7264 pass / 0 fail / 259 skipped, 59:40 (5.6.0: 7243 / 1 / 244, 61:30).

## 5.6.0 - 2026-10-23 - on SpawnDev.ILGPU 5.4.3: LTX-Video 2B (distilled) text to video

- **Video generation: LTX-Video 2B 0.9.8 distilled** (`LtxPipeline`, namespace `SpawnDev.ILGPU.ML.Ltx`; [Docs/video.md](Docs/video.md)): a 2B DiT (28 blocks, every latent position a token, full-width RoPE, qk RMS norm), the T5-v1.1-XXL encoder (`UmT5Encoder` gains the shared position bias of block 0, metadata `shared_bias`), the 7-step distilled Euler sampler with the latent kept on the device, and the timestep-conditioned 32x32x8 VAE decoder. 704x480 x 97 frames in 51 s on an RTX 4070 (CUDA; 7 denoise steps 9 s, VAE decode 5 s, the 9 GB T5 streamed from disk 24 s); 8-bit DiT (2.0 GB) and T5 (5.0 GB) exports give the same clips. Gated stage by stage against diffusers: the DiT matches the float32 reference to 4.4e-5 (600 tokens) and 7.3e-5 (2400 tokens) with the bf16 tensor cores off, 1.5e-2 / 8.5e-3 with them on (the bf16 reference is itself 5.2e-2 / 4.0e-2 from exact math); VAE decode 1.4e-4; sampler loop 7.5e-3 / 4.5e-3 per step; each gate red-checked. New `/video` Model selector, `--ltx` in `Examples/11.VideoGen.Console`, a Model selector in `Examples/12.VideoGen.Wpf`. Text to video only; the VAE encoder (image to video) and the x2 latent upscaler (the recipe's second pass) are not ported. The weights are under the LTXV Open Weights License 0.X.
- **On SpawnDev.ILGPU 5.4.3** (from 5.4.2): a nested ternary of integer constants (`v >= 40 ? 2 : (v >= 15 ? 1 : 0)`) was compiled wrong on every GPU backend and Velocity (an SSA phi typed as bool by its first predecessor), and a WGSL loop-header if/else shape hung the WebGPU device. The ML lanes are green on it: WebGPU 1054 pass / 0 fail, CUDA + OpenCL 2060 / 0.
- **Model inspection by URL:** `ModelInspectorHelper.InspectAsync(HttpClient, url)`, `CheckCompatibilityAsync(HttpClient, url)`, `InspectWithCompatibilityAsync(HttpClient, url)` and `OpenUrlForInspectionAsync` read only the structure over HTTP byte ranges. A response stream from `HttpClient.GetStreamAsync` cannot seek, so the `Stream` overloads have to read every weight byte to get past it: GPT-2 (623 MB) took over 120 s in the browser that way, and takes 0.8 s with 3.7 MB fetched by URL. A server that ignores `Range` gets the plain stream (correct, not structure-only). This also fixes `ModelInspector_Compatibility_Onnx_Meaningful`, the intermittent failure in the 5.4.0 and 5.5.0 release gates.

## 5.5.0 - 2026-10-22 - on SpawnDev.ILGPU 5.4.2: video generation (Wan 2.2), the Conv implicit GEMM, SpawnGen fixes

- **Video generation: Wan 2.2 TI2V-5B** (`Wan22Pipeline`, namespace `SpawnDev.ILGPU.ML.Wan`; [Docs/video.md](Docs/video.md)): text to video and image to video on CUDA / OpenCL and in the browser on WebGPU. The umT5-XXL text encoder (streamed layer by layer, the prompt and the negative prompt in one pass), the 5B DiT with classifier-free guidance and the UniPC flow sampler, and the Wan2.2 video VAE (decoder and the encoder for the first frame), all gated stage by stage against the reference implementation. 8-bit exports of the DiT (5.6 GB) and the text encoder (6.4 GB) match the 16-bit models within their own rounding. `Wan22Pipeline` reads its files from an `IModelSource`; new `LocalFolderModelSource`. Browser, 640x352 17 frames 30 steps: 176 s on an RTX 4070. New `/video` demo page, `Examples/11.VideoGen.Console` and `Examples/12.VideoGen.Wpf`. The files are on the models host (`LostBeard/Wan2.2-TI2V-5B-ILGPU`: 8-bit and 4-bit DiT, VAE, 8-bit umT5, tokenizer; 16.6 GB).
- **Wan2.2-TI2V-5B-Turbo** (step-distilled, 4 steps, no guidance) is the default of the `/video` page and the examples (`--turbo`): `WanRequest.Sampler = WanSampler.FewStep` (x0 prediction, fresh-noise re-noising) and `GuidanceScale <= 1` (one forward per step, the negative prompt is not encoded). 1280x704 x33 frames in 79 s on an RTX 4070; in the browser 832x480 x33 in 131 s and 1280x704 x17 in 166 s. `export_dit_bf16.py` reads a single source checkpoint.
- **Wan at 1280x704 x121 frames on a 12 GB card:** the VAE decoder keeps its causal caches as fp16 pairs (`WanKernels.PackHalf2` / `UnpackHalf2`, exact on every backend), decodes the last two stages a frame at a time when a chunk is big (`WanVae.MaxSliceBytes`, identical output) and assembles the video on the host chunk by chunk. VAE decode of 1280x704 x17: 175 s (VRAM spill) to 17 s; in the browser 832x480 x33 62 s to 45 s.
- **ONNX 2D Conv as an implicit GEMM (`Conv2DGemm`): SD-Turbo 7x faster on CUDA, 3x on OpenCL.** NCHW group-1 convolutions with fp16 weights (the SD VAE and UNet) no longer run the direct per-output-element kernels (2.5 % of an RTX 4070's FP32 peak, 4 % of an RX 590's, and single dispatches of about 2 s that hit the Windows watchdog on a WebGPU RX 590): the activation goes channel-last, a neighbour table of the taps (padding, stride, dilation, batch) feeds the library's tiled GEMM (tensor cores on CUDA, the portable tiled kernel on OpenCL and WebGPU), the result returns to NCHW in the caller's precision (fp32 or fp16 activations). RTX 4070, SD-Turbo 512x512, warm: 1 step 4273 -> 581 ms (CUDA) and 4629 -> 1573 ms (OpenCL); VAE decode 3.5 s -> 0.5 s (CUDA); UNet step 795 -> 230 ms (CUDA); a cold image on WebGPU 1.7 s. fp32-weight convolutions (most other models), grouped and depthwise ones keep the direct kernels. Off switch `CONV_GEMM=0`; suspended while a graph capture records (a recorded plan of it replayed slower than the direct run). New test `Conv2DGemm_MatchesCpuReference` (five shapes incl. stride 2 with asymmetric padding, dilation, 1x1, batch 2, fp32 and fp16 activations; 1e-4 to 2e-4 relative RMS on CUDA, OpenCL and WebGPU). New `SDTurbo_StageTimings`.
- **Fix: the exact tiled VAE decode (`ImageGenerationPipeline.VaeTileGrid` > 0) threw at 256x256 and also at 512x512** (reported by the SpawnGen project): it hard-coded a 512x64x64 latent and did not recognise the fused `GroupNormalization` nodes of the optimised graph. Any latent size works now and the tiled decode matches the full decode (0.00 levels of 255 on CUDA and OpenCL; new gate `SDTurbo_ExactTiledVae_MatchesFullDecode_At256And512`). The `VaeTileGrid` documentation now says 0 and -1 are the full decode.
- New test `Gather_ClipSizedEmbeddingTable_ReturnsTheRequestedRows` (a 49408x1024 table, float and int ids, every backend): it cleared the Gather kernel when an AMD RX 590 produced noise from SD-Turbo (the cause was the weight stream upload in SpawnDev.ILGPU 5.4.1, fixed in 5.4.2).
- **Fix: `TiledGemm.Fits` bounded a gathered convolution's input by rows x taps x channels instead of rows x channels**, so a 3x3x3 convolution on a large, cache-extended input (the Wan VAE at 640x352) silently fell back to the naive kernel: the browser decode took 113 s, now 18 s (CUDA, OpenCL and WebGPU decode identical pixels). Generator `gen_tiled_gemm.py` and `SparseKernels.ConvTaps` updated.
- `UnigramTokenizer` (SentencePiece Unigram from `tokenizer.json`, used by umT5), `Flux2Weights` can borrow a `GpuWeights` (`ownsWeights: false`).

## 5.4.0 - 2026-10-21 - on SpawnDev.ILGPU 5.4.1: Velocity CPU backend, faster WebGPU, models host, TRELLIS.2 cascade, picture editing

- **Built on SpawnDev.ILGPU 5.4.1 (SpawnDev.ILGPU.Fork 2.4.1): Velocity is the CPU backend.** `Context.Builder.AllAccelerators()` (so `MLContext.Create()` / `CreateContext()`) now registers the Velocity SIMD accelerator instead of the plain CPU accelerator on 64-bit desktop processes (the browser and 32-bit processes are unchanged), so `context.CreateCPUAccelerator(0)` no longer works on them. New `MLContext.CreateCpuAccelerator(context)` (the Velocity accelerator where the context has one, the plain CPU accelerator otherwise), `MLContext.CreatePlainCpu()` / `CreatePlainCpuContext()` (only the plain interpreting CPU accelerator, the exact reference). Tests: `CPUTests` keeps running on the plain CPU accelerator, a new `VelocityTests` class is the `velocity` lane of the PMT scheduler (`PMT_LANES=velocity`, `PMT_VELOCITY_PARALLELISM`, default 1); the speed and crash guards that name `AcceleratorType.CPU` now treat Velocity the same way (relax them test by test where Velocity is fast enough). The console harness, tools and the xunit fixture use `MLContext.CreateCpuAccelerator`. 5.4.0 also remaps `MathF.Truncate`, so every compiled backend generates different code for kernels that use it. 5.4.1 removes the dead debug-assert chains from the WebGPU, WebGL and Wasm shaders and loads each kernel's scalar parameters once at entry: MEASURED on the DiT at 19,786 tokens (RTX 4070, Chrome 156) the GEMM shader is 592 KB -> 331 KB, its cold first launch 6.6 to 7.1 s -> 1.25 s, WebGPU self attention 547 ms -> 484 ms (-11 %), one 30-block flow forward 22.5 s -> 20.6 s, GEMM TFLOPS unchanged (about 8). Verified on this build: WebGPU lane 1048 passed / 0 failed, WebGL and Wasm lanes 2041 / 0, full gate on 5.4.0 with no Velocity-specific failure.
- **Models come from `https://models.spawndev.com` (a Cloudflare R2 bucket: free egress, plain static files, CORS open, Range answered 206 on the first request), with Hugging Face as the fallback.** The SpawnDev hub no longer serves models (it keeps the WebTorrent tracker and redirects its old `/hf`, `/ollama` and `/src`
  endpoints to the new host for clients already in the wild). New `ModelsHost` (`GetUrl`, `GetOllamaUrl`, `GetArchiveMemberUrl`, `GetFallbackUrl`, `SendAsync` with the fallback, `ProbeSizeAsync`, a `Fallback` event); the same path layout as Hugging Face, so the fallback is a host swap. Wired into every transport:
  `HttpModelDownloader`, `FetchRangeStream`, `HttpRangeStream`, `HttpClientModelSource`, `HubModelSource`, `InferenceSession`'s chunked download. A Hugging Face token is sent only to Hugging Face, never to the models host.
  `HuggingFaceClient.HubBaseUrl` / `DefaultHubBaseUrl` are now `[Obsolete(error: true)]` (use `ModelsBaseUrl`). Release-archive members (the ZipVoice vocoder) are plain files on the models host, so the hub's `/src` warm-up loop is gone from the TTS page.
  Gate `tools/check-model-urls.cs` replaces `check-no-direct-huggingface.cs`: `huggingface.co`, `models.spawndev.com` and the hub's address may appear only in allowlisted files.
- **Streaming caption.** `Flux3PromptUpsampler.ExpandAsync(..., onText)` and `CaptionWriter.WriteAsync(..., captionText)` hand the caption to the page as it is written (the model's `<think>` text first, then replaced by the caption), and the Image Generation and Text to 3D pages drive the header bar from the Qwen3 download and show the caption growing.
- **`ImageGenerator`** (library): FLUX 3 Image Klein (with the Qwen3 caption writer), FLUX.2 klein or SD-Turbo behind one call, with reference images, 1-N pictures, sizes, 4-bit or 8-bit FLUX weights and SD-Turbo's steps / guidance / negative prompt: the browser Image Generation page's pipeline for any host.
  `Flux3CaptionWriter` moved into the library (the demo's `CaptionWriter` delegates to it). `AssetGenerator` draws with FLUX 3 (`ImageModel.Flux3Klein`, `WriteCaption`, `UsedCaption`) and builds from a picture you already have (`GenerateFromPictureAsync`: a transparent picture is used as is, any other is cut out first).
- **Examples.** `03.ImageGen.Console` is the `/generate` page on the command line (`--model flux3|flux2|sd`, `--ref` reference images, `--pictures`, `--size`, `--bits`, SD-Turbo options, `.png` output, interactive commands). New `10.ImageGen.Wpf`: the same page as a Windows app.
  `07.AssetGen.Console` and `08.AssetGen.Wpf` gain FLUX 3 with the caption writer, image to 3D from your own picture (`--image` / "Image to 3D"), auto-pick or draw 4 / 8 and pick (and draw more), triangle and texture choices, arm clearance and separate saves of the model, the rig and the animation. `--out` with a long path is no longer cut to 40 characters.
- Tests: `ModelsHost_*`, `Flux3_PromptUpsampler_StreamsTheCleanedCaptionAndReturnsTheSameAnswer`, `ImageGenerator_*`, `AssetGenerator_HasTransparencyMeansAnyPixelBelowFullAlpha` (each red-checked); the test sites that streamed models from the hub use `ModelsHostStreamLoader`.
- **Known upstream bug (no workaround): installed Chrome 151.0.7922.174 kills the GPU process on the third FLUX 3 picture** when the 5.6B transformer stays resident (`/generate` "Pictures: 4", `/text-to-3d` "Draw 4"; 5 of 5 runs, "The GPU process died due to out of memory"). The same build passes on Chromium 153 (the PMT browser, which is why no test saw it) and on installed Chrome 156.0.8078.48 (`/generate` x4 393 s, the `/text-to-3d` knight chain 737 s); update Chrome. Measurements: `Plans/chrome-151-resident-flux3-device-loss-2026-10-20.md`.
- New `tools/audit-demo-models.mjs` + `tools/audit-scenarios/` (`AUDIT_KEEP_ON_FAIL=1` stops at a failure and leaves Chrome open for inspection; `CHROME_EXE` picks the browser; scenarios `/generate#flux3x4`, `/generate#flux2x4`): drives every demo route in a real Chrome with its storage cleared and passes a route only if it rendered a real result with no request to the hub or to huggingface.co and no failed request or console error.


- **TRELLIS.2 cascade pipelines: `1024_cascade` (the reference's default) and `1536_cascade` (the finest the released model does), on the desktop and in the browser.** `Trellis2Options.Cascade` (+ `Resolution` 1024 / 1536; `07.AssetGen.Console --resolution 1024c|1536c`, the Image to 3D page's new Detail choices "Ultra (1024 cascade)" and "Max (1536 cascade)"): the structure at 32^3 and the shape latent from the 512 checkpoint, the shape decoder's own upsampling gives the high-resolution token set (quantised to the target grid, duplicates removed, resolution stepped down 128 at a time while over the token cap, as the reference does), then the 1024 shape and texture flows run on those tokens. MEASURED on one RTX 4070 12 GB, T.png (the reference's example), seed 42, 1M faces, 4096 texture: **1024c 201 s** (the reference's own pipeline, same card: 461 s); **1536c 1138 s, peak 11.9 GB of the 12 GB** (the reference's 1536_cascade fails on this card with a CUDA driver error); **the browser (Chrome 156) builds 1024c in 1403 s** (103.8 MB GLB). Details in `Plans/trellis2-cascade-2026-10-21.md`.
  What the browser needed (all general, none cascade-specific): `FlowSampler.SampleAsync` waits for the device after every step. `Sample` only flushed, so a flow with 25 s of GPU time per model call (20k tokens) queued all 12 steps within 0.3 s of CPU time and Chrome lost the device seconds in (`DXGI_ERROR_DEVICE_HUNG`, 6 of 6 runs; bisected by skipping op families, then per-op and per-kernel drains: every op, every forward and 134 s of back-to-back forwards passed alone; only the 24-deep queue failed). Every flow in `Trellis2Pipeline` uses it. Test `Trellis2_FlowSampler_AsyncMatchesSync` (bit-identical to `Sample` with guidance and rescale; red-checked).
  The decoder's big tensors no longer need a buffer over 2 GiB (the WebGPU limit here): the upsample conv (`SparseVaeDecoder.ChunkFloats`) and the ConvNeXt MLP hidden tensor (3.7 GB at 1024) run over chunks of voxel rows; counts after the remesh are identical with a 4 M-float chunk and the default. Portable flash attention splits its queries into dispatches of at most `DiTKernels.MaxAttentionPairsPerDispatch` (a single 20k-token attention is 2.4 TFLOP; test `Trellis2_FlashAttention_MatchesHostReference` compares chunked and whole bit for bit, red-checked). On WebGPU the cascade's default token cap is derived from the device's buffer limit (`maxBufferSize / (400 voxels x 64 ch x 4 B)` = 20,971 tokens on a 2 GiB adapter), so "Max (1536)" in a browser steps down towards 1024 instead of failing; the finest level of a 1536 decode is a 4 GB tensor, which needs a device with larger buffers (desktop).
  Int-key limits relaxed for 1536 (`SparseKernels.BuildHash`, `DeviceRemesher`: grid^3 up to 2^32 - 1, grid 1625). New HeavyModel test `Trellis2_Flow20kTokens_OpTimes` (per-op times at the 1024 flow's size on CUDA and WebGPU).
- **Demo viewer on three.js (r170, vendored in `wwwroot/js/lib/three/`)**: PBR materials, image-based lighting, ACES tone mapping, a shadow floor; the same `window.glbViewer` API (show / play / pose / resume / skeleton / animations / dispose). The old hand-written viewer drew the base colour only, so the same GLB looked flat next to the reference's renders. `08.AssetGen.Wpf` copies the viewer folder; `tools/render-glb.mjs` renders a GLB to PNG; `tools/threejs-viewer/` is a comparison viewer. The Image to 3D page also gains a Triangles choice up to 1M (the reference's default decimation target) and a 4096 texture, and writes a `[VRAM]` console line at every stage.

- **"Change this picture" (FLUX reference-image editing) in the Text to 3D, Image to 3D and Image Generation demos.** `PictureEditor.EditAsync(flux3, flux2, instruction, width, height, rgba, seed)` (library) puts the picture in as the reference image and the instruction as the caption (FLUX 3) or prompt (FLUX.2 klein); the demos share one `PictureEditBox` component. Text to 3D: every picture in the picker has a box, the changed picture is added next to it (edit the edit to keep going). Image Generation: the same under every result. Image to 3D: change the picture you dropped before it is built, with "Restore the original picture". Browser checks (`tools/audit-scenarios/generative.mjs`: `/text-to-3d#editpicture`, `#editpicture-flux3`, `/generate#editpicture`, `/image-to-3d#editpicture`) ask for a red chest or crown and assert the changed picture is labelled and redder (24 to 81, 9 to 35 with FLUX.2, 18 to 36 with FLUX 3, 8 to 85; Restore returns the original exactly). `ImageDisplayHelper.DecodeAsync` is the one decode-and-shrink the reference list and the edit steps share.
- **Fix: Animate ran out of memory in the browser on a 1M-triangle, 4096-texture model** ("Out of memory" in `MemoryStream.set_Capacity`, `AnimatedGlb.Add`): the 90 MB binary chunk was copied into a stream that grew by doubling, which needs 180 MB in one piece in the browser's fragmented 32-bit heap. The stream is sized up front and `RiggedGlb.Assemble` no longer copies the finished file a second time. Seen on the Ultra (1024 cascade) preset; the 22 moves now run on a 91 MB GLB.
- README GIF: an astronaut (Qwen3 caption, FLUX 3 Image Klein, TRELLIS.2 1024 cascade with 1M triangles and a 4096 texture, SkinTokens, Kimodo) recorded in Chrome at 2x pixel density by `tools/demo-capture/flux3-text-to-3d-gif.mjs` (`GIF_DSF`, `GIF_DIST`, `GIF_DETAIL`, `GIF_FACES`, `GIF_TEXTURE`); `glbViewer.pose(..., dist)` takes the camera distance; `make_gif.py` takes the 3D stage's name and a palette size (256). Known: the gold visor shows facets (the surface is rougher than the reference's on the same input; measured in `Plans/trellis2-cascade-2026-10-21.md`).

- **Normal smoothing, on by default (`Trellis2Options.SmoothNormals`; "Smooth shading" checkbox on the Text / Image to 3D page; `--no-smooth-normals` in `07.AssetGen.Console`).** The exported mesh's vertex normals come from bilaterally filtered face normals (`PbrGlbWriter.BilateralVertexNormals`, after Zheng et al. 2011; device kernels in `DeviceUvAtlas`, `UvAtlas.Options.NormalSmoothingIterations` / `NormalSmoothingDegrees`; env `TRELLIS2_NORMAL_ITERS` / `TRELLIS2_NORMAL_SIGMA` for experiments): 3 passes, each face averaging the faces that share a vertex with it, weighted by exp(-(1 - cos angle) / sigma^2) with sigma 30 degrees, so voxel-scale bumps on a decimated glossy surface average out while a 90 degree edge counts for almost nothing (flat sides next to a sharp edge move 1.2 degrees at most). The reference writes the plain area-weighted normals; this is a deliberate difference, off with the checkbox / flag. Test `Trellis2_NormalSmoothing_RemovesNoiseKeepsEdges` (bumpy sphere closer to the exact normals, cube edges kept, device kernel == host, red-checked). MEASURED on the astronaut's gold visor: the neighbour-normal jump only falls from 16.7 to about 15 degrees: its facets are mostly in the base colour (see `Plans/trellis2-cascade-2026-10-21.md`), not the normals, so this is a modest improvement there and a real one on bumpy gloss.
- Fix: `Animation_AnimatedGlb_IsWellFormed` failed with "file used by another process" when several backend lanes ran it at once (each wrote the same output file); each lane now writes its own temp file and moves it into place.

- **UV charts grown from filtered normals (on by default).** The device atlas grew its charts from the raw face normals, which on a surface with voxel-scale bumps differ by 20 degrees and more from face to face, so a smooth dome broke into thousands of tiny charts (30,630 on a 1M-face astronaut, 53 % of the atlas used, charts only a few texels wide and mostly padding). `UvAtlas.Options.ChartNormalSmoothingIterations` / `ChartNormalSmoothingDegrees` (3 passes, 30 degrees; `Trellis2Pipeline.ChartNormalSmoothingPasses`, env `TRELLIS2_CHART_SMOOTH`; 0 = the old behaviour) grows them from the bilaterally filtered normals; the fold test judges each face on its own raw normal (`ChartFoldDegrees` 80, env `TRELLIS2_CHART_FOLD`) and dissolves only the folded FACES, not whole charts, and a face still folded at the end becomes a chart of its own. MEASURED on the astronaut: **12,343 charts, 65 % of the atlas used, 28 % more texels per unit of surface** (median 2.7e6 against 2.1e6); 70 UV triangles (0.007 %, slivers about 1 % of the median UV area) end up wound the other way, 6 before. Test `DeviceAtlas_BumpySphere_FilteredChartNormalsMakeFewerCharts` (no fold, no overlap, at least 2x fewer charts; red-checked).
- **Diagnosis of the faceted gold visor, against the reference on identical latents** (details and tables in `Plans/trellis2-cascade-2026-10-21.md`): the decoder is at parity (voxel attributes, 2.23M voxels, mean error 0.0002), the baked base colour and metallic-roughness textures are smooth and equal, the exported normals are exactly the area-weighted normals of the mesh, and the mesh is within 0.2 voxel of the reference's with no 8-voxel structure; the facets are absent with `--no-remesh`, present at 1M, 2.5M and 7.4M faces, with the projection on or off, with 31k or 9k charts and with the viewer's shadows off. So they come from the remesh output (a surface-nets style placement; the reference uses dual contouring), whose small low-frequency slope differences a mirror shows. Tools: `--no-remesh` in `07.AssetGen.Console`, `TRELLIS2_DUMP_ATTRS` / `TRELLIS2_NO_PROJECT`, viewer `glbViewer.unlit(canvas, true|"mr")` and `glbViewer.shadows(canvas, false)` (`tools/render-glb.mjs`: `RENDER_UNLIT`, `RENDER_UNLIT_MODE=mr`, `RENDER_NOSHADOW`), `Trellis2_DumpWgsl_AttentionAndGemm` (HeavyModel; writes the generated WGSL of the attention and GEMM kernels to `PlaywrightMultiTest/WGSLDumps`).
- **Device mesh denoising between the remesh and the simplifier (on by default, with "Smooth shading").** The remesh puts the surface within 0.2 voxel of the reference's but with voxel-scale bumps, and a mirror-like material (the gold visor) shows them as facets. `DeviceMeshDenoiser` (after Zheng et al. 2011, bilateral normal filtering): each round recomputes the face normals, filters them bilaterally (area and angle weighted, so a face across a sharp edge counts for almost nothing), then moves every vertex to where its faces' planes, turned to the filtered normals, would put it. Defaults 4 rounds, 5 normal passes, 12 vertex passes, 30 degrees (`Trellis2Pipeline.DenoiseRounds` / `DenoiseNormalPasses` / `DenoiseVertexPasses` / `DenoiseSigmaDegrees`, env `TRELLIS2_DENOISE_ROUNDS` / `_NORMALS` / `_VERTS` / `_SIGMA`; 0 rounds = off), about 0.1 s on the 1M-face astronaut. MEASURED against the same mesh without it: surface area -1.6 %, enclosed volume -0.4 %, bounding box moved 0.0001 on a 1 m model; the visor facets are largely gone (6 rounds, 8/20 is smoother still, at -2.4 % area and -1.4 % volume). Test `Trellis2_MeshDenoiser_SmoothsBumpsKeepsEdges` (bumpy sphere radius std at least halved, mean radius within 3 %; cube flat sides within 0.2 cell, edges within 0.6 cell, measured 0.084 / 0.311; red-checked: with the range weight at 180 degrees the cube moves 0.528 / 1.208 cells and the test fails).

## 5.3.24 - 2026-10-20 - Fix: drawing several FLUX 3 pictures in a row loses the WebGPU device

Requires SpawnDev.ILGPU 5.3.9.

- **The VAE decoder's feature maps are freed after every picture.** Found running text to 3D with FLUX 3 and the Qwen3 caption writer ("Draw 4") on the deployed 5.3.23 site: the second picture lost the WebGPU device ("A valid external Instance reference no longer exists").
  A per-stage trace (`[VRAM]`, `WebGPUBufferAccounting`, now in `Image3DPage`) showed the cause: the 512 px decode parks 3.2 GB of feature maps in the decoder session's pool and never gives them back, so the next picture started at 6.9 GB tracked
  (8.5 GB on the card) beside the resident 3.4 GB transformer, and Chrome drops the device near there. `Flux2Pipeline.ReleaseDecoderMemory()`, called by `Flux3Pipeline.RunAsync` after the decode. MEASURED in the browser (RTX 4070, interpreted dev build):
  pictures 2, 3 and 4 start at 3.67 GB (was 6.9 GB and growing), four pictures ran through, the whole flow (Qwen3 caption 132 s, 4 pictures, 3D build 168 s, rig 78 s, 22 moves) took 611 s with no device loss; the peak is 8.7 GB on the card at the decode itself.
- `Flux3Pipeline.CreateAsync(..., vaeTileLatent)` / `VaeTileLatent`: decode in smaller tiles. Test `Flux3_SmallTileVae_MatchesTheWholeDecode` (CUDA, the reference's latents): 32 cells 29.9 dB, 40 cells 31.7, 48 cells 35.7, 56 cells 43.3 against the whole decode (the whole decode is 63.6 dB from the reference picture).
  Not used by the demo: a 48-cell decoder lost the WebGPU device on Chrome 151 at its first tile in 2 of 2 browser runs (6.5 GB in use) while the 64-cell one ran all four pictures; the cause is not understood yet.
- README: new GIF (a pirate captain: Qwen3 caption, FLUX 3 Image Klein, TRELLIS.2, SkinTokens, Kimodo); `tools/demo-capture/flux3-text-to-3d-gif.mjs` records it (it closes the profile's restored tabs so the run is the only page on the GPU).

## 5.3.23 - 2026-10-19 - the TRELLIS.2 mesh tail on the GPU, pictures and the FLUX.2 loop on the device

Requires SpawnDev.ILGPU 5.3.9 (a loop with a compile-time trip count inside an `if` no longer loses its result; the new kernels are also written so 5.3.8 could not hit it).

- **Remesh, simplify, winding, normals and UV atlas run in device kernels; the mesh stays on the GPU until the file is written.** `DeviceRemesher` (parallel narrow-band remesh), `GpuMeshSimplifier` (parallel quadric edge collapse:
  every round takes five matching passes of the cheapest edges that do not touch an earlier pass's; 4,669,548 -> 298,426 faces in 31 rounds on the crown), `DeviceUvAtlas` (charts grown in parallel from seeds inside a normal cone, a chart whose
  projection would fold regrown tighter, planar projection rotated to the minimum bounding rectangle over 24 angles by atomic min/max, shelf packing with all candidate densities tried at once, seams from the vertex-to-faces table, no hash and
  no sort). `Trellis2Options` / `Trellis2Pipeline.DeviceRemesh`, `DeviceSimplify`, `DeviceAtlas` (default on; env `TRELLIS2_HOSTREMESH=1`, `TRELLIS2_HOSTSIMPLIFY=1`, `TRELLIS2_HOSTATLAS=1` select the host versions for A/B).
  The host repair of the simplified mesh no longer runs by default (`RepairAfterDeviceSimplify`, env `TRELLIS2_REPAIR_SIMPLIFIED=1`): the remeshed, simplified surface is closed and wound one way, and the repair opened pinholes along the
  edges it split.
- MEASURED, browser (interpreted dev build, WebGPU), crown at 300k faces: the host simplify + repair that used to follow the device simplify (6.2 s + 23.7 s) are gone; winding + normals + atlas 17.0 s -> 5.7 s; total 199 s -> 187 s.
  Knight on CUDA: simplify 1.6 M -> 298k faces 0.3 s, winding + normals + atlas 0.6 s.
- Tests: `GpuSimplify_*`, `DeviceRemesh_*`, `DeviceAtlas_*` (every corner keeps its geometry through the seam duplication, UV triangles wound like their faces and inside the atlas, no two triangles overlap, one texel density,
  as tight as the host's: sphere 17 charts and 76.7% used against the host's 14 and 70.4%; the flipped-face test matches `MeshRepair.AlignWindingToNormals` exactly: 302 of 302 and the same corners), on CUDA, OpenCL and WebGPU.
- **Pictures stay on the device.** `BackgroundRemovalPipeline.RemoveBackgroundToDeviceAsync` / `ApplyMaskAsync` apply the segmentation mask on the device (range check, sigmoid, bilinear resize, alpha; the host loops over a million-pixel mask and picture are gone;
  `RemoveBackgroundAsync` reads back only the finished picture, and `BackgroundRemovalResult.Mask` is worked out from its alpha when first asked for). `RgbaStats` (opaque test, border touch, make opaque) are kernels. `Image3DPage` keeps a dropped picture in the
  browser's `Uint8ClampedArray` and goes straight to the GPU from there; no pixel loop remains on the page. Tests `ImageDevice_*` against the host code they replaced.
- The Classification-with-CLIP, Explain, Object Detection, Face Detection and Pose pages hand a dropped picture to their pipeline as the browser's `Uint8ClampedArray` (the typed-array overloads the pipelines already had) instead of reading it into an `int[]` first; the CLIP page keeps it for re-runs with other labels. The Background Removal page keeps the source and the cut-out on the device and composites over white or a blurred copy there (`ImageCompositor`; the 5 x 5 box blur and the blend were host loops over every pixel); `ImageDisplayHelper.ToDataUrl(int[])` copies the block instead of looping. (Webcam frames still arrive as `byte[]` from the camera component.)
- **FLUX.2: the denoising loop and the VAE glue on the device.** The prompt embeddings stay on the device (16 MB were uploaded every step), the latents live in the transformer's input buffer and the Euler step is a kernel (`Flux2Kernels.Euler`), so a step crosses nothing to the host; the rotary tables
  are built once per run instead of once per step (in double precision, on the host: a float sin/cos on the device cost the picture 0.3 dB, 29.3 -> 29.0, so that kernel was removed). Reference pictures are patchified by a kernel (`EncodeReferenceToDeviceAsync`), latents are unpatchified by a kernel (`ToVaeInput(FV, ...)`), and
  the tiled VAE decode gathers, blends and finishes its tiles on the device (`DecodeDeviceAsync`). Host-array overloads remain for tests. Tests `Flux2Device_*` against the old host loops; the reference tests give the same numbers (pipeline 29.3 dB, edit 44.4 dB, 4-bit 18.7 dB on CUDA).
- MEASURED, the deployed (AOT) browser build, crown on WebGPU: 153 s total; image prep 1.7 s, remesh 5.6 s, simplify 3.4 s, winding + normals + atlas 1.7 s, bake 2.6 s, PNG + GLB 0.3 s, host time inside the flow samplers 0.1-0.3 s: the remaining time is the GPU (the three flows 96 s, weights 19 s). The interpreted dev build is 187 s with the same tail at 25 s image prep, 11 s remesh, 6 s simplify, 6 s atlas, 5 s bake: that was interpreter overhead, not work.
- Gate: full PMT (default exclusions) 6128 passed; the 15 failures were the device-kernel tests on the WebGL lane (atomics and several stores per thread, which WebGL cannot do): they are now skipped there with the reason (`RequireAtomicsAndScatter`), including the older `Remesh_ProjectsOntoTheOriginalSurface`. SpawnDev.ILGPU 5.3.8 against 5.3.9 on the same lanes: 23:22 against 23:43 for Phase A, same heavy groups: the loop-unrolling fix does not change timings.
- Not done: the atlas does not run the host version's grid overlap test (a chart whose faces lean more than 65 degrees from its direction is regrown instead, which prevents folds and, in practice, overlaps); the texture bake, PNG and GLB
  writer still run on the host side of the pipeline.

## 5.3.22 - 2026-10-19 - FLUX 3 Image Klein, reference-picture editing, 3D region editing, scenes

Requires SpawnDev.ILGPU 5.3.8.

- **GGUF: Q4_1 fused kernels** (`FusedDequantMatMul` GEMM and M=1 GEMV, `FusedDequantGather`). llama.cpp Q4_0 files keep a few tensors (ffn_down, attn_v) in Q4_1, which had no GPU kernel and failed to load. Oracle tests on CUDA, OpenCL, CPU and WebGPU.
- **WebGPU: kernels that barrier inside data-dependent loops stay off WebGPU.** With `EnableWebGPUGemv` on (the chat and generation pages), the Q4_K GEMV and the Q4_K / Q6_K multi-row GEMMs compiled shaders that Chrome rejects (barrier in non-uniform control flow), after which every dispatch failed. They now use the per-element kernels on WebGPU. Test `FusedDequantMatMul_WebGpuGemvOn_AllTypes_CompileAndMatchOracle`; the real fix (`workgroupUniformLoad` in the WGSL emitter) is described in `Plans/webgpu-q4k-gemv-uniform-barrier-2026-10-19.md`.
- **FLUX 3 Image Klein 5.6B (`SpawnDev.ILGPU.ML.Flux3`), four days after its release.** `Flux3Pipeline` (`CreateAsync`, `RunAsync`, `EncodeReferencesAsync`), `Flux3Transformer` (three token modes, per-mode early blocks, flow-map next-timestep embedding), `Flux3TextEncoder` (the Qwen3-VL-4B text tower, 32 layers, 8 taps), the 16x autoencoder as `vae_decoder.onnx` / `vae_encoder.onnx`, and up to 10 reference pictures as `image_cond` tokens (`Flux3Request.References`). Gated against the reference code on the RTX 4070 (512 px, the reference's caption and noise): 8-bit weights **31.9 dB**, text encoder relRMS 7e-3, reference-picture tokens relRMS 1.7e-3 with exact ids; 4-bit weights give the same scene at 23.2 dB in 26 s. Hosted export (4-bit and 8-bit, licence text and attribution notice, marked as a modified copy): `LostBeard/flux-3-image-klein-q4-ILGPU`. The weights stay under the FLUX Kommunity License (non-commercial); the code is MIT. The Image Generation page gains FLUX 3 and, for FLUX.2 and FLUX 3, up to 10 reference images; `Flux3PromptUpsampler` (BFL's upsampler instructions on any local LLM; the page offers it with Qwen3 4B). Verified in Chrome WebGPU from the hosted weights (12.6 min cold, 6 GB of downloads). [Docs/flux3.md](Docs/flux3.md).

- **FLUX.2 klein reference-image editing.** `Flux2Request.References` (up to 10 pictures, any size, the picture takes the first one's size), `Flux2Pipeline.EncodeReferenceAsync` + `vae_encoder.onnx` (in the model repo), `Flux2ReferencePrep` (the reference's Lanczos / centre-crop preparation), non-square pictures (`DecodeAsync(vaeInput, rows, columns)`), `AssetGenerator.EditPictureAsync`, console `--edit-instruction`. Gated against diffusers: **44.4 dB** on the edited picture. Details in [Docs/flux2.md](Docs/flux2.md).

- **Shape editing of a region.** `Trellis2Pipeline.EditShapeRegionAsync`, `Trellis2ImageTo3D.EditShapeRegionAsync`, `AssetGenerator.EditShapeRegionAsync`, console `--edit-shape` (and `--edit-picture` accepts a prompt): the structure, shape and texture flows are re-sampled inside a region under a new picture with the rest pinned, so geometry can be added or removed there (a plume on a helmet; shoulders and body unchanged). Generations keep their structure latent (`EditState.SsLatent`). Details in [Docs/trellis2.md](Docs/trellis2.md).

- **Picture checking with CLIP.** `PromptMatchScorer` (CLIP ViT-B/32, local) scores drawn pictures against the prompt; `AssetGenerator.GenerateAsync` builds the picture that matches best and fits its frame and draws another batch when none matches (`ScorePictures`, `MinPromptMatch`, `LowMatchRetries`; `GeneratedAsset.PromptMatch`). The scene planner asks for plain visual descriptions. Tests: `PromptMatchScorer_*` (CUDA, real CLIP). See [Docs/assetgen.md](Docs/assetgen.md).

- **Scenes from a sentence: layout, then assets (baseline).** `SceneLayout` (JSON, tolerant parser), `SceneLayoutPlanner` (a local LLM writes the layout, asks again with the reason when unusable), `SceneGenerator` (each distinct object generated once with `AssetGenerator`), `GltfSceneComposer` (assets into one glTF scene: stored once, instanced, scaled to height, stood on a ground quad). `Examples/09.SceneGen.Console`: "a blacksmith's workshop" in 8.7 minutes on an RTX 4070 (layout 42 s with qwen3:14b). Details: [Docs/scenes.md](Docs/scenes.md).

- **Region editing of a generated asset (prototype).** `Trellis2Pipeline.RetextureRegionAsync`, `Trellis2ImageTo3D.EditRegionAsync`, `AssetGenerator.BuildEditableModelAsync` / `EditRegionAsync` / `RegionFromSpec`; console `--edit-picture` / `--edit-region`. Re-textures a region from a new picture, keeps the rest (RePaint on the texture flow, geometry unchanged). `FlowSampler.Sample` gains an `afterStep` hook; generations keep their latents (`Output.Edit`). Details and measurements in [Docs/trellis2.md](Docs/trellis2.md).

## 5.3.21 - 2026-10-19 - Text to 3D: no more dark dots (the reference's remesh and projected bake)

Requires SpawnDev.ILGPU 5.3.8.

- **`NarrowBandRemesher` and `MeshDistanceGrid`: the reference's `to_glb(remesh=True)`, ported (`Trellis2Options.Remesh`, default on).** Generated characters had dozens of black dots ("holes") in thin armour: voxel-sized pinholes in the mesh, and the near-black inner layer of every plate bleeding into the baked colour. The mesh is now rebuilt as a closed shell (narrow-band dual contouring of the mesh's distance field, band 1 voxel; the skin inside a closed solid is dropped), and every texel's colour is read at the nearest point of the ORIGINAL mesh. On the knight: 1.45M faces out of the remesh in 0.7 s on CUDA, watertight, consistently wound; the textured model has no dots. Browser (WebGPU): the same model in 123 s, rig 80 s, animate, GLB 25 MB (was 29.5). 12 tests (`Remesh_*`, CUDA and OpenCL).
- `MeshRepair.AlignWindingToNormals`: triangles wound against their own normals are flipped (a back-facing triangle renders black in a viewer that flips the normal of back faces).
- `Trellis2Options.MaxHolePerimeter` is not changed; `RepairMesh` still runs before and after the simplifier.

## 5.3.20 - 2026-10-19 - Text to character on the desktop, FLUX.2 8-bit and 1024 px, rig bridge cleanup, 300k triangles

Requires SpawnDev.ILGPU 5.3.8.

- **Text to 3D: 300k triangles by default (was 150k).** Dark flecks and cracks in generated characters came from the edge-collapse simplifier eating the thin shells of armour and cloth (the unsimplified knight has 497k faces; measured side by side at 150k / 300k / unsimplified, a doubled 4096 texture changed nothing, 60k was worse). The page, `AssetGenerator.DefaultMaxFaces`, the console tool and the WPF app now keep 300k (GLB about 25-40 MB); 150k stays in the page's triangles selector.
- **`SpawnDev.ILGPU.ML.Assets.AssetGenerator` and Examples 07 (`AssetGen.Console`) and 08 (`AssetGen.Wpf`): text to rigged, animated 3D character on the desktop.** One class runs the browser demo's whole chain on CUDA / OpenCL / WebGPU: `DrawAsync` (FLUX.2 klein or SD-Turbo), `CutOutAsync` (RMBG-1.4),
  `BuildModelAsync` (TRELLIS.2), `RigAsync` (SkinTokens), `AnimateAsync` (Kimodo clips), or `GenerateAsync` for all of it; each model loads on its own so a 12 GB card is enough. The console tool writes `.png` and `.glb` files (RTX 4070, models cached: a knight in 77 s; first run with 17 GB of downloads 479 s);
  the WPF app draws 1-8 pictures, lets you pick one, builds, rigs and animates it, and previews it in the demo's WebGL viewer hosted in WebView2. [Docs/assetgen.md](Docs/assetgen.md).
- **FLUX.2: 8-bit weights and pictures above 512 px.** `quantize_flux2.py ... 8` and `Flux2Pipeline.CreateAsync(..., bits: 8)` (near lossless: 29.2 dB from the diffusers picture against 29.3 for bf16; 7.9 GB, 4.4 GB on the GPU at a time; `Flux2Weights` reads the file's `quant` metadata, `GpuWeights.Metadata` is new);
  `Flux2Request.Size` 768 / 1024 with the VAE decoded in overlapping 512 px tiles so its memory does not grow (1024 px in 12.9 s on an RTX 4070); the Image Generation page has a size selector (verified in Chrome WebGPU: 1024 px in 90 s cold, 30 s for the next picture). Tests `Flux2_Q8Dequant_MatchesCpu`, `Flux2_Pipeline_Q8_StaysCloseToTheReference`, `Flux2_TiledVae_MatchesTheWholeDecode`, `Flux2_LargerPictures_Draw`.
- **Rigging: bridge cleanup.** `RigCleanup` (used by `SkinTokensRigger`, `BridgeHops` = 4, 0 = off) drops a vertex's skin influence from bones 4+ hops from the bone it mostly follows and removes triangles joining parts that far apart (`RiggedGlb.WithoutTriangles`): a hand resting on a hip no longer stretches into a black sliver when the arm moves.
  On a real knight: 213 of 253,000 vertices changed, slivers gone in dance, cheer and walk. Test `SkinTokens_RigCleanup_CutsOnlyTheBridgesBetweenFarParts`.

## 5.3.19 - 2026-10-19 - Faster repeat draws with FLUX.2, arm clearance for animated characters

Requires SpawnDev.ILGPU 5.3.8.

- **FLUX.2: keep the transformer between draws.** `Flux2Pipeline.KeepTransformerResident` leaves the 2.4 GB transformer on the device after a run (`ReleaseResident()` / `Dispose()` free it) and the pipeline always keeps the last prompt's embeddings, so drawing the same prompt again loads
  nothing: on Chrome WebGPU the Image Generation page goes from about 75 s to about 8 s per further picture. The Generate page keeps it; Text to 3D keeps it while you pick and releases it before TRELLIS.2 starts. Test `Flux2_RunMany_LoadsEachStageOnce_AndKeepsTheTransformer`.
- **Animation: arm clearance.** `HumanoidRetargeter.Retarget(clip, speed, armClearanceDegrees)` swings both upper arms that many degrees away from the body (about the torso's forward axis, so it follows the body however it turns): generated characters
  (armour, coats) are bulkier than Kimodo's slim body and the arms went through the torso. 0 is the old behaviour (the reference-match test is unchanged). The Image-to-3D demo has an **arm clearance** selector (default 8 degrees, re-retargets the moves when changed). Test
  `Animation_Retarget_ArmClearanceSwingsTheUpperArmsOutward`.

## 5.3.18 - 2026-10-19 - FLUX.2 klein 4B text to image, and pick-your-picture in text to 3D

Requires SpawnDev.ILGPU 5.3.8. Docs: [Docs/flux2.md](Docs/flux2.md).

- **`SpawnDev.ILGPU.ML.Flux2`: FLUX.2 [klein] 4B (Black Forest Labs, Apache-2.0) on ILGPU.** `Flux2Pipeline.CreateAsync(accelerator, modelSource, repo)` then `RunAsync` / `RunManyAsync` (several seeds of one prompt: the prompt is encoded once and the
  transformer stays loaded). Re-implemented from the checkpoint's tensors and gated stage by stage against diffusers / transformers in bf16: `Qwen2Tokenizer` (token-identical, ten prompts), `Flux2TextEncoder` (Qwen3-4B first 27 layers, hidden states 9/18/27,
  1.5e-2 relRMS), `Flux2Transformer` (3.9B, 5 double + 20 single blocks, shared adaLN, 4-axis interleaved RoPE; step predictions 1.3e-2 / 2.8e-2 with per-block checkpoints), `Flux2Scheduler` (identical sigmas), VAE decoder via the ONNX session
  (2.7e-3); whole pipeline 29.3 dB from the reference picture. 4-bit weights (`quantize_flux2.py`, `Flux2Weights`: dequantise one matrix at a time into a bf16 scratch, bit-identical to a CPU decode; `GpuWeights` keeps `I32` tensors): 2.42 GB transformer +
  1.95 GB encoder, 2.6 GB on the GPU at a time. RTX 4070: 19 s cold (CUDA); Chrome WebGPU 74 s cold from a local server (`Flux2_OverHttp_DrawsAPicture`), denoise steps ~1.5 s. Weights: <https://huggingface.co/LostBeard/FLUX.2-klein-4B-q4-ILGPU> (Apache-2.0, modified copy, model card says how).
- **Demo, Text to 3D:** image model picker (FLUX.2 klein default, SD Turbo kept) and **Pictures**: auto-pick the best fit, or draw 4 / 8 pictures of the prompt and choose which one TRELLIS.2 builds ("Draw 4 more", "Choose another picture" afterwards). The extra pictures cost about 7 s each.
- `BackgroundRemovalPipeline.ReleaseWorkingMemory()` is now called by the page after each cut-out (see 5.3.17).

## 5.3.17 - 2026-10-19 - Fix: WebGPU device lost drawing with SD Turbo on Chrome 151

- **Fixed: "A valid external Instance reference no longer exists" (WebGPU device lost) in the browser SD Turbo VAE decode, on the stable Chrome 145-151 line.** Two causes, found by running the same page in Chrome 151 (fails) and Chromium 153 (passes), then A/B-ing per-op sync (passes). (1) `GraphExecutor` drains on WebGPU only *submitted* the queue when `QueueOrderedDrains` is on, even when the drain fired because the deferred-release byte cap was reached, so the host queued the rest of the graph far ahead of the GPU while every buffer it replaced stayed resident until the queue ran; a byte-cap drain now waits for the GPU (the node-cadence drains stay submit-only, so the DAv3 speedup is untouched). (2) The text-to-3D page runs RMBG-1.4 between two SD Turbo draws and RMBG's session kept its 1024 px feature maps parked (the second decode reached 8.7 GB of VRAM); new `BackgroundRemovalPipeline.ReleaseWorkingMemory()` (same pattern as `DepthEstimationPipeline`) and the page calls it after each cut-out. Four consecutive draws with cut-outs now pass on Chrome 151.

## 5.3.16 - 2026-10-19 - Humanoid animation (Kimodo moves on a rigged character)

Requires SpawnDev.ILGPU 5.3.8.

- **`SpawnDev.ILGPU.ML.Animation`: play NVIDIA Kimodo clips on a SkinTokens-rigged humanoid.** `HumanoidMapper` finds the body of any generated humanoid by the shape of its bone tree (spine, two legs, a chest forking into a neck and two arms,
  five-finger hands or not) and names its bones after Kimodo's 77-joint SOMA skeleton; `HumanoidRetargeter` applies each joint's world-space turn to the rig's rest after rest alignment (limbs swung to SOMA's T-pose directions) and scales the hips' travel;
  `AnimatedGlb.Add` writes the result as glTF animations on the rigged GLB; `MotionClip.FromNpz` reads the packed clips; `RiggedGlb.ReadSkeleton` reads a rig back out of a file. Approach after image-to-3dlab's `kimodo_retarget.py` (Apache-2.0), independent C#, gated against that
  script's numbers on a real SkinTokens rig (mapping identical, rotations 4e-8) plus 7 stick-figure tests; a TRELLIS.2 humanoid walks and the animated GLB validates with 0 errors. The Image-to-3D demo gets an **Animate** button (22 preset moves bundled, NVIDIA Kimodo clips packed by
  image-to-3dlab, with NOTICE), a move picker, an "in place" toggle and **Download animated .glb**; the demo viewer now skins on the GPU and plays glTF animations. Docs: [Docs/rigging.md](Docs/rigging.md). Not included: arm clearance (keeping hands out of the body) and stiff-finger mode.

## 5.3.15 - 2026-10-18 - Auto-rigging: SkinTokens and UniRig

Requires SpawnDev.ILGPU 5.3.8. Docs: [Docs/rigging.md](Docs/rigging.md).

- **Auto-rigging of generated characters (UniRig), `SpawnDev.ILGPU.ML.UniRig`.** `UniRigRigger.RigGlbAsync(glb)` turns a character GLB (a TRELLIS.2 humanoid) into a rigged one: a skeleton
  and per-vertex skin weights, textures untouched. The skeleton stage is UniRig's own network re-implemented on ILGPU from the checkpoint's tensor shapes (not from its source): a
  perceiver shape encoder (Fourier point embedding, cross-attention over 65,536 surface samples, 16 self-attention blocks) feeding an OPT-350m decoder with a KV cache that writes the bone
  tree as tokens under a grammar (`UniRigTokenizer`). The skin weights are UniRig's skinning prior, geodesic voxel binding (`UniRigVoxelSkin`: visual-hull voxelisation, a graph of mesh
  vertices and interior voxels, Dijkstra per joint). Against the reference classes on CPU: encoder latents relRMS 4.6e-3 (CUDA) / 2.3e-3 (OpenCL, bf16 weights alone), decoder logits
  1.8e-3, same 25-joint skeleton and tree with joint error under half a coordinate bin, skin weights 1.4e-6 on the reference's own voxels. A TRELLIS.2 humanoid: 28 joints and
  weights in 5.6 s cold on an RTX 4070; the rigged GLB validates with 0 errors and posing a shoulder moves the arm and nothing else. NOT included yet: the learned skin network (PTv3 +
  attention) that refines the prior. Weights are the published MIT checkpoints exported to bf16 safetensors by `tools/unirig-harness/reference/export_weights.py` (not shipped in the
  package). Tests `UniRig_*` (pure and reference-gated). Licence note: the upstream `src/model/michelangelo/` folder is GPL-3.0; this port shares no code with it.
- **Learned skinning: SkinTokens / TokenRig, `SpawnDev.ILGPU.ML.SkinTokens`.** `SkinTokensRigger.RigGlbAsync(glb)` rigs a character GLB with VAST's SkinTokens (MIT), the successor to
  UniRig: ONE pass produces the skeleton AND learned per-vertex skin weights (UniRig's voxel prior is only a prior; the reference reports 98-133% better skinning accuracy). Re-implemented on
  ILGPU from the checkpoint's tensor shapes: the Michelangelo shape encoder (8 layers, 512 queries) and `output_proj` give a 512-token prefix for a Qwen3-style decoder (28 layers, GQA
  16/8 heads of 128, per-head qk RMS norm, rotary, SwiGLU, KV cache) that writes the skeleton under UniRig's grammar and then 4 FSQ skin tokens per bone; a Tripo2-block VAE (cond encoder
  over 54,000 samples, 10 self-attention blocks, a query block) decodes every bone's tokens into weights at every sample, which are mapped to the mesh by an 8-nearest inverse-distance
  blend. Gated against the REAL reference in float32 (`tools/unirig-harness/reference/golden_skintokens.py`): with exact kernels 295 of 296 generated tokens are identical and the skin
  weights match to 5.7e-5 relRMS; the CUDA tensor-core path costs ~1e-2 (bf16 activations; 2e-4 without) and still finds the same 35 bones. A TRELLIS.2 humanoid: 42 joints, the posed right
  arm moves 18,082 of 67,186 vertices and the left half none; the GLB validates with 0 errors; 5.8 s warm (7.1 s cold) on an RTX 4070 (a coalesced GEMV for single-token steps took a token from 43 to 11 ms). Two quirks of the shipped model are reproduced on purpose: its
  non-persistent frequency / phase / `inv_freq` tables are rounded to bf16 by `.to(bfloat16)`, and the pip checkpoint's logits processor ends the sequence one skin token early (its last
  bone is decoded with the END id wrapped to FSQ code 0); this port writes all four tokens of every bone. Weights: `export_weights.py skintokens` (1.15 GB bf16, not shipped in the package).
  Tests `SkinTokens_*`. Decoding is greedy (the shipped sampling is random). Browser: the same code runs on the WebGPU lane (`SkinTokensWeights.LoadAsync` streams the file; test `SkinTokens_OverHttp_ProducesAValidRig` against `tools/unirig-harness/serve-files.mjs`): 35 bones, weights 28.5 s from a local server, rig 26.6 s cold (12 s of it first-use shader compilation) in the interpreted test host. The Image-to-3D demo gets a **Rig this model** button (and Download rigged .glb): weights `LostBeard/SkinTokens-bf16` (MIT, served by the hub, 1.15 GB cached in OPFS), verified in a real browser page: TRELLIS.2 witch -> 59 joints, rig 40 s on top of an 87 s first download, GLB validates with 0 errors.

## 5.3.14 - 2026-10-18 - TRELLIS.2 meshes are cleaned up (MeshRepair)

Requires SpawnDev.ILGPU 5.3.8.

- **`MeshRepair`: the reference's mesh clean-up, on by default (`Trellis2Options.RepairMesh`).** The dual-grid mesh straight from the decoder is open and
  non-manifold; the reference's `to_glb` repairs it before it simplifies and unwraps, and this port did not. MEASURED on the crown (3,003,556 faces): 4.7%
  open edges, 227,561 non-manifold edges, 730,872 edges whose two faces are wound opposite ways. `MeshRepair` (host, about 5 s on 3M faces) removes
  duplicate and degenerate faces; resolves non-manifold edges by pairing the faces that continue each other as a sheet and splitting the rest into their
  own vertices (no geometry deleted; copies are nudged 1e-4 of the model so a loader that merges vertices by position does not undo it); removes floating
  fragments; gives every piece one winding (most parallel edges first) and turns a closed piece with negative volume outward; closes boundary loops up to
  3% of the model. It runs before and after the edge collapse. Through the pipeline on the crown: non-manifold edges 53,093 -> 0 (also after a weld by
  position), wrong-way edges 28,013 -> 9,756, faces contradicting their stored vertex normal 37.1% -> 20.0%, UV charts 98,678 -> 59,067 and atlas use
  31% -> 45%, +2.6 s of a 38.7 s run. `Trellis2Pipeline.MeshStage` reports the mesh after each stage; harness `repair`, `TRELLIS2_MESHSTAGES`,
  `reference/mesh_audit.py` (independent audit) and `mesh_winding_render.py`.
- **Not done:** consistent winding is not outward winding for thin or open shapes (the crown is a filigree; about half of its visible faces are still wound
  away from the viewer, the GLB is double-sided so shading copes), and one-voxel-thick sheets still share vertices between their two layers.
- Tests `MeshRepair_*`; `Trellis2_ImageToGlb_EndToEnd` now asserts the generated GLB has no non-manifold edges after a weld by position.


## 5.3.13 - 2026-10-18 - browser storage is not capped at 10 GB

Requires SpawnDev.ILGPU 5.3.8.

- **The TRELLIS.2 demo no longer caps browser storage at 10 GB.** `navigator.storage.estimate()` is not a limit on stock Chrome 151: an origin
  with no usage reports a quota of exactly 10 GiB and the quota rises one byte per byte written (usage 0 / quota 10, 1 / 11 ... 14 / 24 GiB;
  fresh profile, different drive, no flags; all 14 GiB of OPFS writes succeeded). The demo budgeted `quota - usage` and so cached ~9.7 GB of
  11 GB, streaming the rest on the first run (and the note told users the site "may store 10 GB"). New `BrowserStorageEstimate`
  (`HeadroomIsOpenEnded`, `PlanningBudget`), `OpfsModelCache` / `HubModelSource.GetStorageEstimateAsync()`,
  `RangeStreamModelSource.PlanCacheAsync(files, estimate)`: an exact headroom bounds the plan, a window-shaped one plans every file for the
  cache. A write the browser really refuses (`QuotaExceededError`) now drops its partial entry and streams that file instead of failing the
  load (`RangeStreamModelSource.CacheFallback`, `IsQuotaExceeded`). `HubModelSource(OpfsModelCache, HttpClient?)`. Tests:
  `RangeStreamModelSource_*`.


## 5.3.12 - 2026-10-17 - SentencePiece add_space_prefix (Gemma multi-turn chat fixed)

Requires SpawnDev.ILGPU 5.3.8.

- **`SentencePieceTokenizer.AddSpacePrefix`**, set from the GGUF key `tokenizer.ggml.add_space_prefix` (absent = true, the llama
  default). The tokenizer always prepended the dummy "▁"; Gemma 2/3 declare false. Chat templates encode each segment separately,
  so the prefix put a stray space token before every "\n" after `<end_of_turn>` and turned "user"/"model" into "▁user"/"▁model":
  the first reply looked fine, later turns ignored the question. MEASURED (gemma-3-270m-it Q8_0, CUDA, greedy): two-turn prompt
  40 -> 37 tokens; turn 2 "What is the capital of France?" went from "Hello! I'm happy to help. What would you like me to do?"
  to "The capital of France is Paris."; both turns now match Ollama 0.34.4 `gemma3:270m` exactly. Test
  `SentencePiece_AddSpacePrefix_FollowsTheModel`.
- Demo `/ai-chat`: the Gemma 3 270M entry is the instruction-tuned build (`ggml-org/gemma-3-270m-it-GGUF`); it pointed at the base
  model, which continues a chat as plain text.


## 5.3.11 - 2026-10-17 - image and text to 3D (TRELLIS.2) on the desktop and in the browser, face detection and recognition

Requires SpawnDev.ILGPU 5.3.8.

- **TRELLIS.2 in the browser (WebGPU), demo page `/text-to-3d` + `/image-to-3d`.** The portable kernels (register-tiled GEMM, one kernel
  for every weight/row variant; flash attention with 8 lanes x 4 queries per thread) run every network stage on WebGPU, OpenCL and CPU;
  `MeshClusterer` (adaptive octree quadric clustering on the device) takes the 3M-face dual-grid mesh to ~0.5M before the edge collapse;
  `Trellis2Weights.FromModelSource` streams checkpoints from any `IModelSource`; `RangeStreamModelSource` + `FetchRangeStream` stream what
  does not fit the browser's storage (4 range requests in flight, JS -> GPU without the .NET heap) and `PlanCacheAsync` caches the rest
  per file; the large kernels' pipelines build in the background before their first launch (`WebGPUAccelerator.PrecompileAsync`).
  MEASURED, Chrome on an RTX 4070, crown, weights cached, AOT build: 148 s from a fresh page, 134 s for the next generation (from 712 s
  for the first working version that morning); text to 3D (SD Turbo -> RMBG-1.4 -> TRELLIS.2) 246 s including SD Turbo's first download.

- **`Trellis2ImageTo3D`** (`Trellis2/`): a cut-out photo (RGBA, alpha = foreground) to a PBR GLB (positions, normals, UVs, base colour and metallic-roughness PNGs) on a 12 GB card: MIT-licensed
  TRELLIS.2-4B 512 path (DINOv3 ViT-L/16 features, sparse-structure flow + decoder, shape and texture SLat flows, sparse SC-VAE decoders, FlexiDualGrid mesh), QEM simplification (`MeshSimplifier`, default 150k
  faces), UV atlas (`UvAtlas`), GPU texture bake (`TextureBaker`), `PbrGlbWriter`. About 45-65 s and 3.1 GB peak on an RTX 4070. Every network stage is gated against the REAL reference classes (CPU torch
  goldens in `tools/trellis2-harness`); the tensor-core GEMM and flash-attention kernels are CUDA inline PTX (`CudaAsm.Emit`, needs SpawnDev.ILGPU 5.3.8-local.5+). Weights are not shipped: DINOv3 carries Meta's
  licence ("Built with DINOv3"); the IS-Net `ForegroundMask` is a development convenience (weights licence unstated). Tests `Trellis2_*`.
  `Trellis2Options.Resolution = 1024` runs the 1024 pipeline of TRELLIS.2 (sparse structure at 64^3, the 1024 shape/texture flow checkpoints on 1024 px DINOv3 features, decoders to 1024^3 voxels): the plant is 73 s and the
  crown 141 s with 3.6 GB peak on an RTX 4070 (6.4M voxels, 12.9M triangles before simplification; the slab-parallel `MeshSimplifier` takes that to 400k faces in 10 s).
  **`Trellis2TextTo3D`**: prompt -> SD Turbo (`ImageGenerationPipeline`) -> `ForegroundMask` cut-out -> TRELLIS.2 -> GLB; retries the next image seed when the cut-out touches the frame (a cropped drawing becomes a truncated model), keeps the image model resident. A treasure chest from text: ~57 s on an RTX 4070 (image 5 s per attempt). `UvAtlas` now takes the widest padding within 20% of the best texel density (a generated chest went from 5% to 46% of the atlas holding texture).

- **`YuNetFaceDetector` + `SFaceRecognizer`** (`Pipelines/FaceRecognitionPipelines.cs`): YuNet (MIT, `opencv/face_detection_yunet`, 75 k parameters, finds faces from ~10 px, five landmarks) and SFace (Apache-2.0,
  `opencv/face_recognition_sface`, MobileFaceNet, 128-number embeddings), the pair OpenCV's `FaceDetectorYN` / `FaceRecognizerSF` run. Host pre/post-processing (letterbox, anchor decode, NMS, the five-point
  similarity warp to the 112 x 112 template), the convolutions on the accelerator. MEASURED against OpenCV 5.0 on six public-domain portraits at 360 px (`tools/face-bench`, CPU accelerator): the aligned crop is OpenCV's
  to the grey level (mean |d| 0.00), SFace on OpenCV's crop gives its embedding to cosine 1.00000, YuNet's boxes agree with IoU 0.90-0.96 and landmarks within 2-5% of the box, and identities separate: two
  photographs of the same person score 0.738 and 0.607, any two different people at most 0.257 (OpenCV's recommended threshold is 0.363). Tests `FaceAlign_MatchesOpenCvAlignCrop` and
  `Pipeline_FaceRecognition_MatchesOpenCvAndSeparatesPeople`.

## 5.3.10 - 2026-10-14 - streaming speech to text, and a broadcast bug it found

**Gate (2026-10-14):** full PlaywrightMultiTest, default categories, all six lanes: 5,875 tests - 5,746 passed, 129 skipped (backend-unsupported, as before), 0 failed. Speech heavy-model tests (Parakeet, speaker embedding, Smart Turn, fp16 external-data weights, ConvInteger, StreamingTranscriber) on CUDA + OpenCL: 20 of 20.

- **`StreamingTranscriber`** (NVIDIA Nemotron Speech Streaming 0.6B, cache-aware FastConformer + RNN-T, the 160 ms sherpa-onnx export): words as the audio arrives, one
  160 ms chunk at a time, encoder caches kept in device buffers. `AcceptAudioAsync` returns the new tokens and the text so far; `FinishAsync` flushes the tail. **`NemoStreamingFeatures`**
  computes NeMo's log-mel frames as samples arrive (double precision, identical for any chunking). MEASURED on LibriSpeech test-clean, 60 utterances, RTX 4070 (`tools/stt-bench ... streaming`):
  WER 5.63% (fp32 and `WeightStorage.Half` alike; sherpa-onnx on CPU 6.17%), a 160 ms chunk takes a median 67 ms, the first word appears after a median 900 ms of audio, the final text
  420 ms after the last sample (this includes the one second of silence fed to flush the tail).
- **FIXED: `Sub`, `Min` and `Max` of operands with the SAME element count but different shapes** (`[N,1]` and `[1,N]`, the outer-product shape). `Sub` subtracted element by element and left the
  rest of the `[N,N]` output unwritten; `Min` / `Max` also inferred the output shape from the first operand only. The streaming encoder builds its attention mask from `Sub([72,1],[1,72])`,
  so it attended where it must not: WER 7.24% instead of 5.63%, with no error anywhere. Found by cutting the ONNX graph at tensors and comparing each cut with onnxruntime
  (`tools/onnx-bisect-encoder.mjs`, `tools/streaming-diff`). Test `Operator_BinaryOps_BroadcastOuterPairsOfEqualSize_MatchOnnxRuntime` (Add, Sub, Mul, Div, Min, Max against onnxruntime);
  red before the fix on CPU and CUDA.

## 5.3.9 - 2026-10-14 - speech: Parakeet TDT speech to text, speaker embeddings, Smart Turn end-of-turn detection, and the library fixes found building them

Three new pipelines (Parakeet TDT, speaker embeddings, Smart Turn), each held to onnxruntime on the same audio, and the defects the work exposed. Every fix is covered by a test that
fails on all affected backends with the bug reintroduced (red-checked) and passes without it.

**Gate (2026-10-14):** full PlaywrightMultiTest, default categories, all six lanes: 5,863 tests in 46 min 55 s - 5,728 passed, 129 skipped (backend-unsupported, as before), 6 failed. The six
were one test, `Mel_SparseFilterbank_MatchesDenseExactly` on every lane: its dense oracle still used the symmetric Hann window that the fix below retired. The oracle now uses the periodic
window; re-run, the six rows pass (8 of 8 counting the build rows, none skipped). Speech heavy-model tests (Parakeet, speaker embedding, Smart Turn, fp16 external-data weights, ConvInteger) on CUDA +
OpenCL: 18 of 18. The xunit CPU project: 55 of 55.

- **`ParakeetTdtPipeline`** (NVIDIA Parakeet TDT 0.6B v3, FastConformer encoder + token-and-duration transducer; the `istupakov/parakeet-tdt-0.6b-v3-onnx` export).
  GPU-resident, managed / `Float32Array` / device-view entry points, the prediction network's state kept in device buffers, two argmax indices per step crossing
  to the host. Transcript identical to onnxruntime's. MEASURED on LibriSpeech test-clean, 60 utterances, RTX 4070, idle (`tools/stt-bench`):

  | model | WER | median / p95 |
  |---|---|---|
  | Parakeet TDT 0.6B v3 | 3.75% | 168 / 298 ms |
  | Whisper tiny | 11.53% | 177 / 390 ms |
  | Whisper base.en | 7.51% | 260 / 527 ms |
  | Whisper small.en | 7.51% | 633 / 1207 ms |

  Variants, same 60 utterances: fp32 3.75% / 163 ms / 3,012 MiB loaded; `WeightStorage.Half` 3.75% / 197 ms / 2,012 MiB (one GB less, 20% slower: the low-precision
  FusedLinear decodes its weights on load); the int8 export 3.75% / 222 ms / 3.6 GB loaded (integers travel as floats here) but a 652 MB download instead of 2.4 GB.
  (An earlier note claimed "fp16 = half the memory": false until the external-data fix below - the opt-in did nothing for this model.)
- **`SpeakerEmbeddingPipeline`** (ReDimNet2-B6, MIT; `soniqo/ReDimNet2-B6-ONNX-FP32`). Fits any clip to the model's fixed 6 s window on the device, returns the
  192-d unit embedding. MEASURED (40 speakers, 240 clips, `tools/speaker-bench`): cosine 1.000000 vs onnxruntime, closed-set identification 99.2%, EER 1.33%, and at
  a threshold that lets 1% of strangers in, 98.9% of enrolled speakers recognised and 0.0% named as someone else. 64 ms per embedding.
- **Fix: `DetectModelFormat` was case-sensitive** on the producer string. onnxscript writes "OnnxScript"; such files fell through to the 0x08 fallback and were parsed as
  CoreML ("Unknown wire type: 7").
- **Fix: `MatMul + Add(scalar)` was fused into `FusedLinear`** with a one-element "bias" for N columns ("bounds mismatch"). The fused bias must be `[1,..,N]`.
- **Fix: STFT inferred every frame count with hop 128.** The `frame_step` / `frame_length` folds ran after shape inference (64,000 samples gave 501 frames, not 401).
- **Fix: STFT silently dropped windows over 64 elements** (host-value limit), falling back to frame_length = hop: right shape, 97% wrong values. The window is now read
  from its device buffer.
- **Fix: `Tile` of a computed tensor threw** ("input values are not available on the CPU"); the general N-D tile is a GPU kernel now.
- **Fix: `FusedAttention` register path was wrong for head dimension 48 / 80 / 96 / 112** (lanes per query = headDim/16 must be a power of two for the xor-butterfly):
  67% wrong attention output, no error. The old tests used head dimension 4 and 8.
- **Fix: `WeightStorage.Half` was ignored for external-data weights** (a `.onnx_data` file: Parakeet TDT, Depth Anything V3, most onnx-community exports): the external loop never
  reached the half branch. MEASURED, the "fp16" Parakeet encoder sat at 3,011 MiB like the fp32 one; honoured, 2,012 MiB.
- **Fix: the half-weight eligibility rule admitted rank-3 (1-D) `Conv` weights**, but the half Conv path is 2-D only: Parakeet's pointwise convs threw "reached an unsupported path".
- **Fix: `ConvInteger` read the activation on the host** (possible only for constants of at most 64 elements), fell back to `Conv2D.Forward` with an EMPTY bias view (a CUDA
  illegal memory access that poisons the context for every model in the process; Parakeet's int8 encoder crashed on its first convolution), ignored both zero points, returned
  zeros for rank 3 and used strides[0]/pads[0] for both axes. The zero points are now subtracted on the device and the float `Conv` runs (groups, dilations, asymmetric pads, 1-D).
- **Performance: `GroupNormalization` was O(elements x group size)** (every output element's thread recomputed its group's statistics): 144 ms per node on a 2.7M-element
  group. Now the cooperative InstanceNorm stat pass plus an elementwise apply: 7 nodes 1010 ms -> 0.9 ms. Benefits every diffusion / U-Net model.
- **Performance: a binary op with a small CONSTANT operand** (a per-channel bias) expanded it to the full output size on the host and uploaded it on every call
  (26 ms for a `[64,1,1]` bias on a `[1,64,72,596]` activation). It is uploaded as is and broadcast by strides (4 ms).
- **Fix: the Whisper log-mel used a SYMMETRIC Hann window** (CPU `AudioPreprocessor.ComputeLogMelSpectrogram` and GPU `WhisperMelPreprocessor`). openai-whisper
  (`torch.hann_window`) and transformers' `WhisperFeatureExtractor` use the PERIODIC one. MEASURED against the HF extractor on three clips: periodic 1.5e-7 (numpy replica),
  symmetric 1.8e-2 to 4.0e-2 in the final features. Whisper WER on the 60 utterances did not move (11.53% / 7.51% / 7.51%), so this is a correctness fix, not an accuracy win.
- **New: `SmartTurnPipeline`** (`PredictAsync` over managed / `Float32Array` / device PCM: P(turn complete) for the last 8 s) on the 8 s mel below.
- **New: `WhisperMelPreprocessor(accelerator, windowSamples, alignToEnd, normalizeWaveform)`** - any window that is a multiple of the 160-sample hop (8 s = `[80, 800]`),
  keep-the-last-N-seconds / start-padding, and the waveform zero-mean / unit-variance step of HF `do_normalize=True`. This is the input of **Smart Turn v3.2** (pipecat-ai,
  BSD-2; "has the speaker finished their turn?", 8 s of audio, Whisper-tiny encoder). Fixture from the model authors' own extractor: mel within 1.4e-3 to 1.6e-3 on CUDA, and
  the model's probability on our engine within 3e-5 of onnxruntime's (`Pipeline_SmartTurn_MatchesOnnxRuntimeProbability`, HeavyModel).
- Tools: `onnx-bisect-audio.mjs` (cut a graph at any tensor, run it in onnxruntime, find the first stage that disagrees; `parakeet-harness --probe-dir` runs the same cuts
  through this engine), `onnx-stage-boundaries.mjs`, `onnx-nodes-between.mjs`, `onnx-io.mjs`, `onnx-init-encoding.mjs`, fixture generators `gen_*_reference.mjs`.

## 5.3.8 - 2026-10-13 - on SpawnDev.ILGPU 5.3.7 (Blazor WASM AOT: wide kernels no longer kill the runtime)

- **On SpawnDev.ILGPU 5.3.7 (forks 2.3.12).** Under Blazor WebAssembly AOT, loading a kernel with 6 or more parameters
  through the stream loaders on WebGPU, WebGL or Wasm could kill the .NET runtime (a Mono assertion when creating the
  launcher delegate for a signature no compiled code invokes). 5.3.7 launches those kernels with boxed arguments
  instead. ML AOT apps (e.g. Anaglyphohol) pick the fix up through this package; no ML code changed.
- Demo: SpawnDev.AsyncFileSystem 2.3.0.

## 5.3.7 - 2026-10-12 - several models in one process stay inside GPU memory; a cancelled reply cannot poison the next

Found running Vertex (a chat model, Whisper, Kokoro and a sentence encoder together on a 12 GB RTX 4070): 14.7 GB of
live buffers, 7.3 GB of it idle in buffer pools, 1.4 GB spilled into system RAM, and a one-sentence reply took 5.5
minutes. Each fix below is red-checked.

- **🔴 Node fold no longer reuses a data-dependent shape (a CUDA illegal address in 5.3.x since the fold).** The fold
  (`GraphExecutor.FoldInputIndependentNodes`, 2026-09-30) treated every `Shape`/`Size` as a function of the executor's
  input shapes. That is false whenever a VALUE sets a shape (Reshape's target, Expand, Range, ConstantOfShape...) or an
  op's output size is its data (NonZero): Kokoro's vocoder length comes from the predicted durations, i.e. from the
  text. Two sentences with the same token count share an executor, and the second one ran with the first one's length
  (87,000 samples for 87,600): the vocoder's Pad got rank-3 pads on a rank-2 tensor and wrote past its buffer - CUDA
  "an illegal memory access was encountered", which poisons the context for every model in the process (Vertex, live,
  after one turn). Shape/Size now fold only when their input's shape is fixed; shapes are tracked as varying through
  value-driven and data-shaped ops. Test `Pipeline_Kokoro_SameTokenCount_DifferentSentence_MatchesAFreshPipeline`
  (illegal address before, identical to a fresh pipeline after).
- **Diagnostics.** `BufferPool.PoisonFreedBuffers` (`ML_POISON_FREE=1`) fills every buffer with NaN as it goes back to
  a free bucket - a premature release (or, as here, a shape gone wrong) shows up deterministically instead of only when
  a reclaim happens to run - and reports a disposed or foreign buffer entering a bucket. `ML_TRACE_SHAPES=<substring>`
  prints every matching node's input shapes, small host values and output shape. Tests
  `Pool_NoBufferIsReleasedBeforeItsLastReader_Kokoro` / `_KokoroSentences` and
  `MemoryPressure_KokoroSpeaksLineAfterLine_UnderAReclaimOnEveryAllocation`.
- **Buffer pools give idle memory to the whole device.** Every `BufferPool` registers with its accelerator as an
  `IDeviceMemoryReclaimer` (SpawnDev.ILGPU 5.3.6), so an allocation anywhere on the device - another model's pool, a KV
  cache, a weight upload - takes free-bucket buffers back from the least recently used pool BEFORE the driver spills.
  Partial reclaim frees the largest free buffers first. A lock guards the buckets against a reclaim arriving from
  another thread (TryEnter: a busy pool is skipped). Test `MemoryPressure_IdlePoolGivesMemoryToAnotherPool` (CUDA).
- **Captures pin their session's pools** (`InferenceSession.PinPools`; `CudaGraphCapture`, `WebGPUGraphCapture`,
  `WebGPUDecodeCapture`). A captured graph replays the intermediates it was recorded with, which sit in the free buckets
  between replays; without the pin a reclaim freed them and the next replay overwrote a buffer allocated after it - a
  real use-after-free (`MemoryPressure_ReclaimLeavesACapturedGraphsBuffersAlone`). `ReleaseWorkingMemory` also respects
  the pin now (`MemoryPressure_PinnedPoolKeepsItsFreeBuffers`, all backends).
- **`Return` frees the returned tensor's own buffer.** Ownership was keyed on the tensor NAME; a name re-rented while
  its previous tensor was live (the GGUF decode loop's `logits`, Whisper's per-step `present.*`) made returning the old
  tensor pool the NEW, live buffer. Once reclaim existed that became "an illegal memory access was encountered". Named
  rents are tracked by buffer identity; a stale return frees its own orphaned buffer, a double return frees nothing,
  an output that only views memory rented under another name keeps the old behaviour
  (`MemoryPressure_ReturnFreesTheReturnedTensorsBuffer_NotTheNamesNewOne`, all backends).
- **`InferenceSession.OutputsLiveUntilNextRun`**: outputs go back to the pool at the session's next run, except any
  passed back in as an input (a decoder's present K/V becoming past K/V), which are kept until no run uses them. It
  also turns off the executor's name-keyed prior-output recycling for that session, which could return a prior output
  while it was the next run's input. On for `GgufGenerator`, Whisper's decoder sessions, `KokoroPipeline` and
  `FeatureExtractionPipeline`. MEASURED before: 3.4 GB of orphaned prefill `logits` after a few minutes
  (`MemoryPressure_OutputsLiveUntilNextRun_FeedbackLoopNeitherLeaksNorCorrupts`, all backends).
- **GgufGenerator: the KV-prefix record only claims rows a step actually wrote.** A generation cancelled before its
  prefill ran recorded its whole prompt as cached (also in 5.3.6): the next request sharing that prompt reused rows
  holding another conversation - token soup in Vertex after every interrupted reply. One aborted by an exception from
  the token callback kept a record of rows it had overwritten. `written` counts the rows each step wrote and the record
  is cut to the reuse point as soon as a run starts (`Qwen25_PrefixCache_ACancelledGenerationDoesNotPoisonTheNext`,
  HeavyModel: red-checked, "A goose is a domesticated bird..." to a question about a duck).
- On SpawnDev.ILGPU 5.3.6 and SpawnDev.SpawnJS 3.0.3.

## 5.3.6 - 2026-10-11 - Llama pythonic tool calls

- **`ChatTemplates.ParseToolCalls` reads Llama 3.x's pythonic form**: `come_here(player='Aubri')`, or a list
  `[collect(block="dirt", count=3), stop()]`, with string, integer, float, True/False and None values. llama3.1:8b
  emits this as plain text now and then instead of the `<tool_call>` JSON it was asked for (measured in Vertex: the
  call was spoken aloud and nothing ran). Taken only when the WHOLE reply is such calls, so prose with parentheses
  ("f(x) = 2x", "on my way (almost there)") is never a call.
- **`ChatTemplates.IsOnlyPythonicCalls(text)`**: true for such a reply, so a host knows no words remain to show.
- Tests: `ChatTemplatesToolCallTests` (tagged JSON, pythonic single and list, prose that must stay prose).

## 5.3.5 - 2026-10-10 - attention fusion correct for BERT-family models

Found by Vertex (LostBeard/Vertex) matching speech to commands with all-MiniLM-L6-v2: unrelated sentences embedded
at 0.86-0.95 cosine where onnxruntime, on the same ONNX file and token ids, gives 0.19-0.26.

- **A real attention mask is never fused away.** `GraphOptimizer.FuseAttention` dropped the `Add` before the Softmax as
  the diffusers zero bias. In BERT exports that Add is the attention mask (`Mul(Sub(1, mask), min)`), so padded tokens
  were attended and a short sentence padded to the session length embedded as mostly padding. The Add now fuses only
  when its other branch is provably zero; a real mask keeps the exact unfused path. SD-Turbo's zero bias
  (ConstantOfShape x 0) still fuses: all 32 UNet attentions, checked on the real model.
- **BERT's K transpose.** BERT makes Kᵀ in one Transpose (perm `[0,2,3,1]`) straight from the `[B,S,H,D]` reshape; the
  pass took that input as K, feeding heads and sequence swapped (wrong even with no padding). The Transpose is now
  rewritten to K's own perm (`[0,2,1,3]`) and kept.
- **`FusedScaledMatMul` never skips its scale.** It read the scale only from the executor's pre-read constants and, when
  the scalar was not among them, returned unscaled Q·Kᵀ without a word. The optimizer now records the value as an
  attribute; with neither, the operator throws.
- Tests: `AttentionFusion_BertForm_RealMaskIsNeverFusedAway_AllBackends`,
  `AttentionFusion_BertForm_SeqMajorKTranspose_FusedMatchesCpu_AllBackends` (CPU reference, 6e-8 on CUDA, OpenCL, CPU);
  `Embeddings_RealTokenizer_RelatedScoresHigherThanUnrelated` now pins onnxruntime's values (0.5387 / -0.0206) and fails
  on the old code.

## 5.3.4 - 2026-10-08 - on SpawnDev.ILGPU 5.3.5; GPU face decode, big-LaMa runs (broadcast folding, ConvTranspose output_padding)

- **Built on SpawnDev.ILGPU 5.3.5** (the Blazor-AOT `Allocate1D(int[])` signature fix). Still on SpawnDev.SpawnJS 3.0.1.
- **Compile-time folding of a binary op on two constants broadcasts per axis** (Tuvok). Mul/Add/Sub/Div on two constants
  used a flat modulo and kept the larger input's shape - right for a scalar or equal shapes, wrong for an N-D broadcast:
  big-LaMa's DFT matrices `[64,1] * [33]` folded to `[64,1]`, every Fourier unit kept one frequency, and a reverse Slice
  9000 nodes later crashed on a 0-wide axis. `GraphCompiler.BroadcastFold` maps the indices per axis when both shapes
  are known and match their values (otherwise the old fold, so nothing that worked changes path).
- **2-D ConvTranspose honours `output_padding`** (shape inference and kernel; Tuvok): stride-2 decoders landed one pixel
  short (big-LaMa 64 -> 127 -> 253 -> 505 instead of 512). The 1-D path already had it.
- **`ML_SHAPE_TRACE=<substring>`** (`GraphCompiler.ShapeTrace`): prints each matching compiled node's op, shapes and
  constant inputs - a compile crash names only the victim; this finds the first wrong node.
- With both fixes big-LaMa (Carve/LaMa-ONNX lama_fp32.onnx) matches onnxruntime to 0.003 on a 0..255 output (OpenCL).
  `BroadcastFoldAndConvTransposeTests`.

- **`FaceDetectionPipeline` decodes and runs NMS on the GPU** (Data, MiniRover). `DetectAsync` read both BlazeFace
  output tensors back to managed memory on every call - 896x16 regressors + 896 classificators, 61 KB - to decode the
  anchors and run weighted NMS in C#; an app following a face at 10 detections/s pulled ~600 KB/s into the WASM heap
  for one face. Now a per-anchor decode kernel and a single-thread weighted-NMS kernel (same arithmetic, same result:
  the first maxFaces seeds of the full NMS) leave only `1 + maxFaces x 17` floats to read back (18 for one face).
  WebGL cannot scatter in a kernel (Transform Feedback = one positional record per thread), so there the confidences
  (3.5 KB) come back, only the anchors above the threshold are gathered on the GPU, and the same weighted NMS blends
  them. Kernels on the WebGL path store at constant slots: stores at loop-computed slots landed in the wrong Transform
  Feedback varyings (a pixel x read back as the confidence). New gate
  `Pipeline_BlazeFace_GpuDecode_MatchesManagedReference`: GPU path vs the managed reference on the portrait at 0.6/1,
  0.3/all, 0.05/all and a blank frame, field by field; 20/20 BlazeFace tests on all 6 backends; red-checked on both
  paths (NMS blending off fails CPU/CUDA/OpenCL/WebGPU/Wasm, a swapped gather slot fails WebGL).

## 5.3.3 - 2026-10-05 - on SpawnDev.ILGPU 5.3.3

- **Built on SpawnDev.ILGPU 5.3.3** (Tuvok). That release fixes `CreateScan(ScanKind.Exclusive)` on WebGPU and Wasm,
  which counted the last element of every workgroup-sized chunk twice past the first chunk (found by SpawnScene's GPU
  densify). ILGPU.ML itself calls neither the scan nor the radix sort, so no ML code changed; the bump keeps an app that
  references both packages on one SpawnDev.ILGPU. Still on SpawnDev.SpawnJS 3.0.1.

## 5.3.2 - 2026-10-05 - on SpawnDev.ILGPU 5.3.2 + SpawnDev.SpawnJS 3.0.1; Video Depth Anything streaming, FP16-stored weights at full speed, WeightStorage.Half, SkipCompletionWait, fewer dispatches; AOT graph-compile fix

- **Graph compile no longer drops into the interpreter on a shape-inference fallback (Blazor AOT)** (Geordi,
  5.3.2-local.14). In a Mono LLVM-only AOT build a CAUGHT exception resumes the rest of the catching method in the
  interpreter. `GraphCompiler.Compile` caught failed shape inference inline, so the first fallback ran the whole
  remaining compile interpreted. DAv3 hits that fallback 32 times: its RoPE cos/sin factors have data-dependent shapes
  (`Range(0, ReduceMax(positions) + 1)`), inferred as `[32,1]` against `[1,6,1297,32]` - the runtime resolves the real
  shapes, so results were always right. MEASURED (Anaglyphohol cold start, AOT CPU profile): ~110 ms of a ~200 ms
  compile. Shape inference now runs in its own never-inlined `TryInferOutputShapes`; the fallback is unchanged.
  The wrong compile-time RoPE shape itself is still open (data-dependent Range).

- **FP32 models with FP16-STORED weights load at full speed: the weight Cast is folded at load** (Geordi,
  5.3.2-local.13). The usual way to halve a model file while keeping FP32 compute is to store each weight as FP16
  behind a `Cast(to=FLOAT)`; `tools/onnx-weights-fp16.py` writes exactly that and stays valid ONNX. The engine ran
  that Cast on every forward. MEASURED on Video Depth Anything: 2.4x slower, 611 pool buffers against 383.
  - `InferenceSession.FoldWeightUpcastCasts` (streaming load path) removes such a Cast when it is the FP16
    initializer's only consumer. The Cast's output becomes the initializer, loaded from the FP16 bytes and upcast once
    on the GPU. Under the default storage the weight is FP32, like an FP32 source; `WeightStorage.Half` keeps it FP16.
  - MEASURED, VDA-Small streaming 98x168: file 111 MB -> 56 MB. Executed graph and pool size are identical to the
    FP32 model (383 buffers). The output equals onnxruntime on the same FP16-weight file (`runonnx` PASS, ~1e-5). It
    differs from the FP32 model only by the weights' FP16 rounding (relRMS ~8e-4).
  - Test `WeightStorage_Fp16StoredWeights_CastFoldedAtLoad` (fixture `references/fusion/half_linear_fp16w`): the node
    count equals the FP32 twin's, no FP16 weights by default, the result matches onnxruntime within 1e-5, and
    `WeightStorage.Half` keeps the weight FP16. MUTATION (fold disabled) fails it. Scoped PMT 14/0 on CUDA, OpenCL,
    WebGPU and Wasm.
  - The Wasm lane exposed a SpawnDev.ILGPU bug: Half -> float flushed subnormals on Wasm/WebGL/emulated WebGPU.
    Fixed in SpawnDev.ILGPU 5.3.2-local.8, which this package now references.

- **`InferenceSession.SkipCompletionWait`: submit a run instead of awaiting it (opt-in, WebGPU only)** (Geordi,
  5.3.2-local.12). `GraphExecutor.RunAsync` ends every forward with `await SynchronizeAsync()`. MEASURED 2026-10-04:
  Firefox 156 resolves `onSubmittedWorkDone` / `mapAsync` on a ~100 ms poll even for an EMPTY queue, so that one wait
  held Anaglyphohol's video at ~10 FPS in Firefox. Ablation sweeps were all ~73 ms (plain, no dispatch, no executor),
  which points at a fixed wait rather than work; Chrome's equivalent wait is ~5 ms.
  - With the flag set, a run ends with a `Flush` (submit), and its deferred buffers go back to the pool. That's safe on
    WebGPU's single queue: later dispatches, copies and readbacks are ordered after the run, and SpawnDev.ILGPU submits
    pending work before any immediate host write (`FlushBeforeHostWrite`).
  - Ignored on every other backend (the Wasm worker pool has no queue order) and during a capture (`SuppressDrains`).
    Mid-run drains are unchanged. `LastRunCompletionWaitSkipped` reports it; `GraphExecutor.SkipCompletionWait` is the
    executor form.
  - For callers that only feed the outputs to more GPU work. Such a caller should bound its frames in flight itself
    (Anaglyphohol keeps a GPU-done fence per frame, allowing 3).
  - Test `Session_SkipCompletionWait_QueueOrderedAndCorrect`: run A is submitted, its input is overwritten at once with
    an immediate `queue.writeBuffer` of garbage, run B follows, and both outputs must match onnxruntime. It also checks
    the skip happens on WebGPU only. Scoped PMT 6/0 on CUDA, OpenCL, WebGPU and Wasm.

- **`WeightStorage.Half` loads in a browser: FP32 weights stream JS->GPU and are downcast on the GPU** (Geordi,
  5.3.2-local.11). `BufferPool.AllocateHalfWeightFromStreamAsync` downcast FP32 sources on the CPU and uploaded them
  in 1 MB `CopyFromCPU` chunks. On a browser load (an `IJSReadStream`, which arms
  `BrowserBufferPolicy.StrictHostCopyMaxBytes` = 64 KB), the guard rightly refused that, so Half storage could not
  load in a browser at all. Video Depth Anything fell back to another model in Anaglyphohol.
  - Now FP32 bytes stream into a temporary FP32 GPU buffer (JS->GPU, never the .NET heap) and
    `PrecisionConvertKernels.FloatToHalf` writes the FP16 weight. This mirrors the FP16->FP32 upcast load path.
  - The temporary buffers are deferred and freed after one drain (`FlushPendingFp16ConvertsAsync`), as the upcast's are.
  - Test `WeightStorage_Half_BrowserStreamLoad_StaysOffHeap`: a 512 KB weight loaded through OPFS on WebGPU (guard
    armed) and from a file on desktop. It must count the weight as zero-copy and match onnxruntime (rel 1.7e-4).
    MUTATION: with the new branch disabled it fails with the guard's error. Fixture `references/fusion/half_linear`.
    Scoped PMT 6/0 on CUDA/OpenCL/WebGPU.

- **`WeightStorage.Half`: store FP32 weights as FP16 on the device (opt-in)** (Geordi, 5.3.2-local.10).
  `InferenceSession.CreateFromStreamAsync` / `CreateFromOnnxStreamAsync` and
  `DepthEstimationPipeline.CreateFromStreamsAsync` take a new `weightStorage` parameter.
  - **What it does:** with `Half`, a weight read only as the weight operand of a low-precision-capable op
    (FusedLinear, rank-2 MatMul, Gemm, Conv group=1) is kept as FP16. That halves its device memory and
    bandwidth; compute and activations stay FP32. The new `InferenceSession.HalfWeightCount` reports how many.
  - **Default unchanged:** `Source` keeps each weight in its file's precision. FusedLinear joins the eligible set
    ONLY under the opt-in, so FP16-source models keep their current path.
  - **MEASURED, Video Depth Anything (98x168, 48 frames):** depth moves by relRMS 2-6e-4 (worst 3.3e-3) vs FP32.
    On OpenCL it is SLOWER: the low-precision FusedLinear/Conv decode each weight in software, 3.7-4x the FP32
    kernel. WebGPU too (MEASURED 2026-10-03, Anaglyphohol in Chrome, local.11, 200 frames): depth median 15.3 ms vs
    13.3 ms FP32. At this size the forward is dispatch-bound, not weight-bandwidth-bound, so halving the weight bytes
    buys nothing and the per-element decode costs ~2 ms. It stays off by default.
  - Test `WeightStorage_Half_StoresFp16AndStaysClose`: FP16 is really used, outputs stay within FP16 rounding of
    onnxruntime, and the default is exact. Scoped PMT: 395/0 on all 6 lanes.

- **Fewer dispatches per forward: GELU and GroupNorm fusion; size-1 Transposes are reshapes** (Geordi,
  5.3.2-local.9). These are three graph-level passes. MEASURED together on Video Depth Anything streaming
  (98x168): 547 -> 463 executed nodes, each at least one WebGPU dispatch (~25-30 us in a browser). DAv3 and
  every DINOv2/ViT export get the GELU part.
  - `GraphOptimizer.FuseErfGelu` turns torch's exact GELU (`Div(x, sqrt2)`, `Erf`, `Add 1`, `Mul x`,
    `Mul 0.5`) into ONE `Gelu`, matching all three association orders. It runs before `FuseLinearLayers`, so
    the Gelu then folds into the preceding Linear's FusedLinear epilogue: DINOv2's 12 MLPs lose 60 nodes
    outright. The Gelu kernels are the same exact erf (A&S) as the Erf kernel.
  - `GraphOptimizer.FuseGroupNorm` turns torch's GroupNorm export (`Reshape [0,G,-1]`, `InstanceNormalization`
    with unit scale/zero bias, `Shape`, `Reshape`, `Mul gamma`, `Add beta`) into ONE `GroupNormalization`. The
    gamma/beta Mul/Add were slow rank-4 broadcasts.
  - A Transpose that only moves size-1 axes leaves memory order unchanged
    (`TransposeOperator.IsOrderPreserving`). The executor hands its input over zero-copy, like Reshape, and
    otherwise the operator does a native device copy instead of a kernel. VDA: 32 of 89 Transposes per frame.
  - Tests `Fusion_ErfGelu_MatchesOnnxRuntime`, `Fusion_GroupNorm_MatchesOnnxRuntime` (a real torch export) and
    `Fusion_TransposeSizeOneAxes_MatchesOnnxRuntime` check against onnxruntime and assert the compiled op set.
    Fixtures come from `tools/gen_fusion_reference.py`.
  - Scoped PMT (Fusion, Transpose, Gelu, GroupNorm, InstanceNorm, LayerNorm, Optimizer, Graph, ControlFlow):
    423/0 on all 6 lanes.
- **Video Depth Anything: the K/V-cache stream** (`tools/vda-export --kv`). This is an exact rewrite of VDA's
  temporal attention.
  - The original caches each frame's input hidden state, then every frame re-projects all 32 frames,
    `K_j = W_k (x_j + pe_j)`.
  - The projections are linear and bias-free, so `K_j = W_k x_j + W_k pe_j`. The new stream caches `W_k x`
    and `W_v x` once per frame and adds a folded `pe @ W_k^T` constant: two 1-frame Linears instead of two
    32-frame ones per attention block.
  - Matches the original stream to 1.2e-6 in torch (48 frames). On the engine it matches the ORIGINAL model's
    reference to 1.24e-5.
  - `VideoDepthAnythingStream` accepts both layouts (8 or 16 caches).

- **A view-op `If` branch runs without a nested executor** (Geordi, 5.3.2-local.8). torch exports
  `squeeze(dim)` / `unsqueeze(dim)` on a dynamic shape as `If(shape[dim] == 1, Squeeze, Identity)`, and this
  pattern is all over torch exports. Each If went through `SubgraphRunner`: a whole nested executor run that
  ENDS WITH A GPU SYNC, because its deferred buffer releases need one. That is a GPU round trip mid-forward.
  - MEASURED on Video Depth Anything in Chrome (WebGPU, per-op profile): its two squeeze-Ifs cost 7.3 ms of a
    ~25 ms frame (3.65 ms each). That is more than the whole gap to DAv3.
  - New `IfOperator.TryRunViewBranch`: a branch of Constants plus ONE Identity / Squeeze / Unsqueeze / Reshape /
    Flatten gets its output shape on the host (ONNX semantics, incl. Reshape's 0/-1 and allowzero) and copies
    once through `CopyOrAdopt`. Anything else, or anything it cannot decide (a runtime axes/shape input), falls
    through to the nested executor as before.
  - VDA: the fast path ran 96/96 times over 48 frames, parity unchanged (1.26e-5).
  - `ControlFlow_IfSqueeze_NoLeakAcrossForwards` now also requires the fast path (`IfOperator.ViewBranchCount`).
  - Scoped PMT: 146/0 on all 6 lanes.
  - Harness: `zipvoice-harness profile <model> <input>=<shape>` is a per-op GPU-time breakdown (a sync per
    node); `vdastream` takes `VDA_PROFILE=1`.

- **Disposing a session releases its operator kernels' scratch** (Geordi, 5.3.2-local.7; reported and measured by
  Tuvok). Owners dispose kernels as `(x as IDisposable)?.Dispose()`, which silently does nothing for a class that
  does not implement it. So the scratch buffers of `SoftmaxKernel`, `ReductionKernels`, and the kernels that TopK,
  Sign and DepthToSpace each own, plus GatherND's params buffer, outlived every session. On the desktop the GC
  finalized them eventually, which hid it. A browser does not.
  - MEASURED (SpawnScene, WebGPU in Chrome): each create/run/dispose cycle of the RaCo-ALIKED k3072 extractor left
    ~10 MB of live storage behind, ~500 MB over one run. TopK's 11 MB sort scratch was most of it.
  - Desktop repro (`zipvoice-harness sessioncycle`, which keeps the disposed session reachable): +22 MB retained
    per cycle before, +0.0 MB after.
  - An audit found the same flaw in 11 more classes: `FWHTKernel`, `TurboQuantKernels` (now disposed by
    `QuantizedKVCache`), `TrainingKernels` (by `TrainableModel`), `ImageTransformKernel` (by
    `StyleTransferPipeline`), `PostProcessingKernels`, `TensorLayoutKernel`, `DepthColormapKernel` and
    `SuperResGPUPipeline`.
  - The worst of the 11: `InferenceSession.CreateAsync` built its weights as views into a `WeightLoader` buffer
    that nothing ever disposed, so the whole model's weights outlived every such session. The session now owns
    the loader.
  - Test `Session_Dispose_ReleasesKernelScratch`: four create/run/dispose cycles with the disposed sessions kept
    REFERENCED, so a leak cannot hide behind the GC. The accelerator's live buffers must not grow. Red without
    the fix: 20 vs 10 on CUDA.
  - New harness command `zipvoice-harness sessioncycle <model> <input>=<shape> [cycles]`: `CYCLE_STREAM=1` uses
    the browser-style stream loader, and `CYCLE_WHO=1` prints the reference path to each surviving buffer.

- **An `If` whose output is adopted no longer leaks a buffer per forward** (Geordi, 5.3.2-local.6). torch exports
  `squeeze(dim)` on a dynamic shape as `If(shape[dim] == 1, Squeeze, Identity)`, and its branches declare no static
  shape, so the executed branch's buffer is ADOPTED at run time. Two leaks were hiding there:
  - **The adopted buffer.** It was rented under a private name (`_branchout_...`). A single-consumer Reshape takes
    its input's buffer by renaming that output's pool record, which still pointed at the dropped compile-time
    buffer. So the Reshape returned that one, and the adopted buffer never came back. Now the unused buffer goes
    back first (new `BufferPool.ReturnIfOwned`), and the adopted one takes the node's own output name.
  - **The branch executor's pool.** A cached branch executor rented its outputs from its own pool on every run,
    and nothing returned them. `If` now returns them once it has copied them out.

  MEASURED on Video Depth Anything, which has two such Ifs:
  - Before: the session pool grew one 64 KB buffer every frame, unbounded. Every forward's buffers shifted by
    one, and 232 nodes changed bindings from frame to frame. That is a WebGPU bind-group cache MISS per node per
    frame: VDA ran ~244 misses per frame against ~0 for DAv3.
  - After: the pool is flat, there are 0 fresh allocations and 0 binding changes, and depth is unchanged
    (1.26e-5 vs torch).

  Test `ControlFlow_IfSqueeze_NoLeakAcrossForwards` checks six forwards against onnxruntime and requires ZERO
  fresh device allocations once warm. It is red without the fix (14 allocations in 4 warm forwards on CUDA).
  New diagnostic: `GraphExecutor.DiagBindingLog` logs each executed node's buffer bindings; diff two forwards to
  find bind-group cache misses. Scoped PMT (ControlFlow, PoolOwnership, IfOuterScope, Graph, AllOps_MatMul):
  140/0 on all 6 lanes.

- **Video Depth Anything streaming: `VideoDepthAnythingStream`, and `DepthEstimationPipeline` drives it** (Geordi,
  5.3.2-local.5). VDA (Apache-2.0, ByteDance) gives temporally consistent video depth at single-frame cost by attending
  to cached hidden states of up to 31 earlier frames. The class runs VDA's streaming step graph one frame per call. The
  model's temporal window (frame 0, the frame 40 back, and the 29 most recent) is a closed form of the frame count, so
  one gather kernel per cache assembles it from a GPU ring of frame slots: no host data per frame, nothing read back.
  A clip's first frame runs the same graph with zero cached frames, which is exactly VDA's no-cache path.
  `DepthEstimationPipeline` detects a streaming model (every input `X` with an output `new_X`) and adds `IsStreaming`
  and `ResetStream()`. MEASURED vs the torch reference driven by VDA's own window bookkeeping: 48 frames at 98x168,
  worst max rel 1.26e-5 (`zipvoice-harness vdastream`). Moving the anchor by one frame fails from frame 41.
  The export (dynamic H/W, F = 0 or 31) and its parity scripts are in `tools/vda-export`.

- **MatMul broadcasts batch dims the numpy way** (Geordi, 5.3.2-local.5). The operator took the batch count from A
  alone, so `[7,37] @ [1,384,37,37]` (DINOv2's position-embedding resize as exported) computed ONE of 384 output slices.
  Shape inference also aligned batch dims from the LEFT. Now batch dims align from the right. A shared B (all batch
  dims 1) runs as the flattened-rows GEMM. Any other broadcast runs on a new strided `MatMulKernel.BroadcastBatchedMatMul`
  (three batch dims; outer ones are walked). Test: `AllOps_MatMul_BroadcastBatch` (six cases, the inferred shape too).

- **Compile-time Concat folds a known-EMPTY input** (Geordi, 5.3.2-local.5). torch's `flatten(0, 1)` exports its target
  as `Concat(shape[:0], [-1], shape[2:])`. Requiring every Concat input to be non-empty left that target unresolved, and
  the Reshape fell back to `[N,1,1,1]` (VDA: `[1,3,98,168]` became `[49392,1,1,1]`), which broke shape inference
  downstream and crashed the compile. Test: `Graph_FlattenConcatWithEmptyShapeSlice` asserts the COMPILE-TIME shape;
  the runtime path recomputes the Reshape and hides the bug.

- **`ML_DUMP_TENSORS` stats cover the whole tensor** (Geordi). The async (browser) path summarized the first 4096 values,
  and both paths sized the read from the pooled buffer instead of the tensor. `first_divergence.py` then reported a
  mismatch on a correct node.

- **BufferPool hands out the lowest-numbered free buffer, not the last returned** (Geordi, 5.3.2-local.3). With a LIFO
  stack per size bucket, the free list a forward ENDS with is a permutation of the one it started with, so each forward's
  nodes got different physical buffers, cycling over many forwards. MEASURED (Anaglyphohol, DAv3 168x98 on WebGPU, AOT):
  ~55.7k distinct bind groups for ONE input size, and the WebGPU bind-group cache hit ~45%. Each bucket is now a
  `StableFreeList` (sorted by a per-buffer number assigned on first return, held in a ConditionalWeakTable), so a steady
  forward binds the same buffers in the same places every time. Results are unaffected. Full ML PMT 5584/0.

- **Less host work per node and per launch** (Geordi, 5.3.2-local.2, on SpawnDev.ILGPU 5.3.2-local.5). From a Blazor
  WASM AOT CPU profile of a DAv3 video forward (Anaglyphohol, 168x98): the executor built a dead `actualInputShapes`
  array (LINQ) for every node; the per-node shape paths (Reshape, Pad, Squeeze/Unsqueeze, ConstantOfShape, Expand,
  Transpose, Reduce*), `OnnxOpContext.GetInts` and `SliceOperator` converted their params with LINQ - which over value
  types partly runs in the interpreter under AOT. Now plain loops with the same arithmetic. The `DelegateSpecialization`
  arguments of the broadcast / unary elementwise kernels are built once instead of per launch (a new delegate each time).
  The launch itself got cheaper in SpawnDev.ILGPU (no reflection in the specialization router).

- **Reversed Slices run as one fused dispatch** (Tuvok, 5.3.2-local.1): a Slice with a NEGATIVE step (`x[..., ::-1]`)
  skipped `SliceKernel` and took the per-run copy fallback - one dispatch per contiguous row, one per ELEMENT when the
  reversed axis is the last. The kernel's input index (`start + outCoord * step`) was already correct for a negative step
  from the clamped start, so the fast path now takes every rank-<=8 slice. MEASURED (SpawnScene, LightGlue+ k1024 on
  WebGPU, a GPU sync per op): the 18 rotary "flip" Slices per pair cost ~40 ms each, 30% of the matcher. New
  `SliceOperator.FallbackCalls` diagnostic counter. Test: `Slice_Reverse_UsesTheFusedKernel` (the four reverse cases
  against onnxruntime, none may take the fallback; red before the fix on CPU and WebGPU); all 22 Slice tests pass on all
  six backends.

## 5.3.1 - 2026-10-01 - on SpawnDev.ILGPU 5.3.1; trim safe (enforced), AOT supported with the IL kept; Reduce family fixes; no-readback depth

- **SpawnDev.ILGPU.ML and SpawnDev.ILGPU.ML.WebTorrent are `IsTrimmable`; every IL2xxx warning is a build error.**
  93 trim warnings -> 0 (and 93 dynamic-code IL3050 -> 0), all System.Text.Json reflection serialization:
  - New `MLJsonContext` (source-generated) + `MLJson` helpers. Node attributes go through TYPED `MLJson.ToElement`
    overloads (bool/int/long/float/double/string and their arrays), so an unsupported attribute type is a COMPILE error;
    object-typed ONNX/TF attributes dispatch on the runtime type and name an unsupported one instead of emitting `{}`.
    The NaN-safe ONNX path keeps `AllowNamedFloatingPointLiterals`; ModelGraph keeps its indented output; the
    HuggingFace client keeps its options; hub replies keep web defaults (camelCase, case-insensitive).
  - GLTFExporter builds its glTF JSON with JsonObject/JsonArray instead of anonymous objects (whose getters a trimmed
    app removes), using the non-generic `JsonArray.Add(JsonNode)`.
  - CudaGraphCapture: a WeakReference type test instead of a by-name `TryGetTarget` lookup.
  - PARITY PROVEN against the reflection serializer it replaced: every attribute kind incl. escaped strings and
    NaN/Infinity, ModelGraph.ToJson + FromJson round trip, hub replies (records, PascalCase key, unknown field), and
    GLB output byte-identical with and without vertex colors.
- On SpawnDev.ILGPU 5.3.1-local.11 (was local.1). The Demo publishes TRIMMED (test assemblies rooted), so PMT tests the
  engine the way consumers ship it.
- Gate: ML xUnit 43/43; full PMT on the TRIMMED Demo 5577 passed / 1 failed / 117 skipped - the one failure
  (SystemOne_SnakeTeacher on WebGPU) was a Playwright click timeout on a busy page; all 20 SnakeTeacher variants pass
  rerun alone on the same trimmed build. Targeted pass (CreateFromStream*, Reduce*, AllOps, optimizer, TFLite) 454/0/3.
  Packages: SpawnDev.ILGPU.ML 5.3.1-local.11, SpawnDev.ILGPU.ML.WebTorrent 1.0.2-local.1.

- **ReduceL1 / L2 / SumSquare / LogSum / LogSumExp fixed as a family** (Tuvok, 5.3.1-local.10): ReduceL2 squared with
  `Mul(x, x, out)` and finished with `Sqrt(out, out)` (LogSum / LogSumExp: `Log(out, out)`), one buffer in two storage
  bindings, which WebGPU rejects. SpawnScene's RaCo-ALIKED descriptor ReduceL2 failed its first browser forward with
  "Storage buffer aliasing detected in kernel 'Kernel_MulImpl'". The temp they rented was never returned, and they read
  axes only from the attribute with a LAST-axis default, while the executor's runtime output shape follows ONNX (axes
  input at opset 18, reduce ALL by default). Now one `ReduceTransformSumOperator` with `ReduceOps.ResolveAxes` (as
  ReduceSum), new single-binding kernels `Square`, `SqrtInPlace`, `LogInPlace`, the temp returned, and non-contiguous
  axes throw instead of reducing the wrong elements. The old `Op_ReduceL2_MatchesCpu` composed the kernels by hand with a
  COPY of the input, so the operator never ran in a test. Test: `ReduceFamily_Operators_MatchReference`
  (models/tests/reduce_family.onnx, all five ops through a session vs a double reference; red before the fix on CPU
  (no-axes reduce-all) and on WebGPU (the aliasing error)). Still open: ReduceLogSumExp has no max shift, so exp
  overflows above ~88.7.

- **Stream loads accept optimizer-folded constants** (Tuvok, 5.3.1-local.9): `CreateFromOnnxStreamAsync` (and so
  `CreateFromStreamAsync` / every `IModelSource` hub load) checked that each GPU-consumed initializer was uploaded and
  counted the optimizer's folded constants - which the executor uploads itself - as missing. SpawnScene's RaCo-ALIKED hub
  load threw "GPU-consumed initializer 'val_19' was not uploaded (needed by Concat as input[1])" where the byte-array load
  worked. Test: `Shape_StartEnd_OfInitializer_ConvNoBias_StreamLoad` (the conv-no-bias model through the stream loader;
  red before the fix on the CPU lane: "'s' was not uploaded (needed by Expand as input[0])").

- **No-readback depth for per-frame consumers** (Geordi, for Anaglyphohol video):
  `DepthEstimationPipeline.EstimateGpuRawAsync(rgba, w, h, rawDepthOut, minMaxOut, outW, outH)` writes the raw depth
  into a caller view and its min/max into a caller 2-float view, ON THE DEVICE. No readback and no per-call
  allocation, so a video frame never waits on a GPU->CPU round trip; the caller's kernels read the range from
  `minMaxOut`. The new `ImagePostprocessKernel.MinMax(data, count, result)` (enqueue only) backs it, and `MinMaxAsync` is now
  that plus the 8-byte readback. The plain forward reuses one input buffer (grown after an awaited drain, as
  `_nativeScratch`) instead of a per-call transient. A short `rawDepthOut` throws ArgumentException: ILGPU's SubView
  bounds check is a Trace.Assert that would otherwise kill the browser runtime. Tests: `MinMax_IntoDeviceView_MatchesHost`
  (all 6 backends), `Depth_NoReadback_CallerBuffers_MatchAllocating` (HeavyModel, all 6: 2 frames + 5 NativeAspect
  shapes queued unsynced, bit-exact vs the allocating path); each guard red-checked.

- **Warm folded forwards skip folded nodes** (Geordi): `GraphExecutor` visits only the non-folded nodes plus the
  folded ones that consume a varying input (Shape/Size fold on one and may be its last consumer, so their release
  still runs). DAv3: 2,524 nodes, 1,678 folded, no loop iteration for those. `FoldWarmSkipFolded` (default on) exists
  for the A/B gate; `LastRunFoldedVisited` reports the kept ones. A per-node drain point is now a synchronous check
  before the await. MEASURED in a browser (Anaglyphohol DAv3 video, 168x98): 46.2 -> 45.6 ms median - small, because
  the per-op profile that pointed here was mostly its own overhead (see `DiagSkipOperatorExecute`). Tests:
  `FoldWarmSkip_ReleasesAndOutputsUnchanged` (models/tests/fold_shape_last_consumer.onnx, all backends: outputs and
  pool free bytes identical; red-checked - skipping the folded Shape leaves 1 KiB unreleased) and
  `FoldWarmSkip_DAv2_BitIdentical`.
- **Diagnostics**: `OpPhaseMs` splits into 10 named phases (`OpPhaseNames`); `DiagSkipOperatorExecute` is an
  ABLATION switch (skips every operator's ExecuteAsync, outputs garbage) that times the executor's own bookkeeping
  without per-node marks. MEASURED (same frame): ~48 ms forward, ~10 ms with operators skipped - the operators'
  ExecuteAsync + dispatch are ~38 ms, the bookkeeping ~10.

## 5.3.0 - 2026-09-30 - on SpawnDev.ILGPU 5.3.0 + SpawnDev.SpawnJS 3.0.0

Dependency release: SpawnDev.SpawnJS 2.1.20 -> 3.0.0 (one-crossing interop) and SpawnDev.ILGPU 5.2.25 -> 5.3.0 (built on
it; also WebGPU: Dispose submits pending work first). Minor bump because an app that pins SpawnDev.SpawnJS 2.x directly
now gets NU1605 from this package's dependency - same reasoning as ILGPU 5.3.0.

## 5.2.38 - 2026-09-30 - on SpawnDev.ILGPU 5.2.25 - the uncaptured WebGPU forward: Einsum on the GPU, no data readbacks, input-independent folding

TJ's bar (2026-09-30): the PLAIN forward - no graph capture, no replay - must beat Transformers.js (DAv3 Small 518
warm = 61 ms), and the host only orchestrates. Measured with `DirectForwardProfile_DAv3Small_518` /
`_DAv2Small_518` (WebGPU, RTX 4070; per-op wall/dispatch/readback/alloc, submit callers, GC, phase split).

| | DAv3 Small 518 warm | DAv2 Small 518 warm |
|---|---|---|
| before | 3.0-3.3 s | ~285 ms |
| after (this release, on ILGPU 5.2.25) | ~91-125 ms | ~58-67 ms |

- **Einsum runs on the GPU** (`Kernels/EinsumKernel`): any 1- or 2-input equation - outer products, contractions,
  transposes, diagonals (a repeated label's stride is the sum of its positions), reductions. DAv3's 26 RoPE einsums
  were a CPU loop at ~70 ms each (1.8 s of a 3.2 s forward). Test: `Op_Einsum_GeneralGpu_MatchesReference` (7
  equations incl. DAv3's real sizes) - all lanes; red-checked.
- **Readback only when a host value is really read** (`GraphExecutor.HostValueInputSlots`): a small output is read back
  iff a shape-driving parameter (Reshape shape, Slice bounds, Range, ...) or a host-only operator path depends on it,
  closed backwards through the graph (`Shape` needs no data). DAv3: 57 -> 3 readbacks per forward (~330 ms). The
  previous rule pinned anything it could not prove unused, so ops took CPU shortcuts on data they were handed.
  ⚠️ Host-only paths still owed a GPU kernel: Tile (general N-D), OneHot, Hardmax (non-last axis), Clip with
  runtime bounds, Einsum with 3+ inputs.
- **Submit-only drain points on WebGPU** (`GraphExecutor.QueueOrderedDrains`): the queue already orders every reuse of
  a recycled buffer after the work that read it, so a drain point submits instead of awaiting the GPU. Output
  bit-identical (the profile test gates it).
- **Input-independent folding** (`GraphExecutor.FoldInputIndependentNodes`): nodes whose value depends only on the
  executor's fixed input shapes and constants run once (on the GPU), their frontier outputs (tensors, and shape
  values materialized for GPU consumers) are kept in executor-owned buffers, and later forwards skip them. DAv3:
  1,678 of 2,524 compiled nodes, dispatches 1,775 -> 787, ~360 -> ~100 ms. Keyed by the input shapes; off under
  capture, fp16 activations and decode state. Gated bit-identical (fold on vs off) in the profile test.
- `GraphExecutor.LastRunOpLog` is formatted on read (it formatted a string per executed node per forward).
- Regression: CUDA 888/0, OpenCL 886/0, WebGPU 913/0 (baseline 887/885/912); DAv3 ORT parity suites green.
- Dependency release: SpawnDev.ILGPU 5.2.24 -> 5.2.25 (WebGPU dispatch batching: 433 -> ~40 us host per dispatch;
  OpenCL/WebGL/Wasm fixes) and SpawnDev.SpawnJS 2.1.19 -> 2.1.20.

## 5.2.37 - on SpawnDev.ILGPU 5.2.24

Dependency release: SpawnDev.ILGPU 5.2.22 -> 5.2.24.
- **WebGPU GPU hang / WebGL wrong values in `PadKernel`** (ILGPU 5.2.24): an if/else merge inside a loop with a
  `break` put the loop latch in one arm only. Reflect/edge padding (style-mosaic's first node) spun forever on WebGPU
  (DXGI_ERROR_DEVICE_HUNG - every later test in the lane then failed at requestDevice) and was wrong on WebGL.
- **WebGPU: a strided loop directly after another loop started every thread at 0** (ILGPU 5.2.23).

Tests: `PadKernel_StyleMosaicShape_AllModesMatchCpu` (new: [1,3,224,224] -> [1,3,232,232], all modes vs CPU).
`ModelInspector_Onnx_Transformers_Inspect` now inspects over `HttpRangeStream` and asserts the bytes fetched: it used a
forward-only response stream, where skipping a weight blob means reading and discarding it - all ~880 MB of GPT-2 +
DistilBERT passed through .NET Wasm (and timed out under load). Now 3.7 MB of 652.6 MB (0.57%) and 2.8 MB of 267.9 MB
(1.05%). Full PMT: 5421 passed, 117 skipped; the one failure was that test's old version (passes after the fix).

## 5.2.36 - on SpawnDev.ILGPU 5.2.22

Dependency release: SpawnDev.ILGPU 5.2.18 -> 5.2.22 - WebGPU shader validation fixes (a pointer alias declared twice;
a synthetic loop counter declared out of scope - both made the pipeline invalid) and WebGL f64 constant / duplicated
store fixes (silent wrong results). No ML source changes.

## 5.2.35 - decode an encoded image straight to the GPU

`MediaInterop.DecodeToDeviceAsync(Blob, Accelerator, maxLongEdge)` and `MediaInterop.FromBlobJSAsync(Blob,
maxLongEdge)`: a JPEG / PNG / WebP Blob (including a `File` from a file picker or OPFS) is decoded by the browser
(EXIF orientation applied), resized in the `OffscreenCanvas` draw, and uploaded with `UploadToDevice` - the pixels
go decoder -> canvas -> GPU and never enter the .NET heap. Works on the main thread and in workers. Plus
`FitLongEdge`.

Why: the only encoded-image entry point, `FromBlobAsync`, returns a managed `byte[]`, so importers copied every
full-size photo into .NET - a 35-photo SpawnScene project ran the 2 GB WASM heap out of memory on gh-pages
(2026-09-28). With `DecodeToDeviceAsync` the same project runs at 23-28 MB of managed heap.

Tests: `MLTestBase.BlobDecode_ToDevice_ExactPixelsAndResize` (exact colours at full size, 1024 cap, 50 px) and
`BlobDecode_ToDevice_PixelsNeverEnterManagedHeap` (4000x3000: managed heap +0.00 MB, vs +45.78 MB through
`FromBlobAsync` on the same image). Additive only - no existing API changed; still on SpawnDev.ILGPU 5.2.18.

## 5.2.34 - GPU memory leaks fixed; SpawnDev.ILGPU 5.2.18

Releases 5.2.34-local.1 .. local.5 below, plus **SpawnDev.ILGPU 5.2.18** (final): params buffers are
content-addressed instead of one leaked buffer per op call (local.1); disposing a depth pipeline frees the model
it created (local.2); unnamed pool rents are node-scoped scratch, so a warm DAv3 forward allocates nothing (local.3);
SpawnDev.ILGPU 5.2.18 brings the CPU lane loop (Snake BC on CPU 300 s timeout -> 9 s), the Wasm dispatch-cost
work (Snake BC on Wasm 300 s timeout -> 160 s), and four silent wrong-result fixes (Wasm SIMD x2, WebGL struct
fields, Wasm host writes behind queued dispatches).

## 5.2.34-local.6 (unreleased) - SpawnDev.ILGPU 5.2.18-local.8

SpawnDev.ILGPU 5.2.18-local.8: Wasm host writes ordered behind queued dispatches (a stale-snapshot silent wrong
result in 5.2.17) and shape-only Wasm worker scripts. `SystemOne_Snake_BehavioralClone_AgreesWithTeacher` passes on
the Wasm lane in 160 s (was a 300 s timeout), agreement 100%.

## 5.2.34-local.5 (unreleased) - SpawnDev.ILGPU 5.2.18-local.7 (Wasm SIMD / WebGL correctness, Wasm dispatch cost)

Takes SpawnDev.ILGPU **5.2.18-local.7**: two Wasm SIMD silent-wrong-result bugs (non-unit-stride addresses such as
struct fields vectorized as contiguous; if-conversion dropping the second route into a join) and a WebGL one (a
struct-buffer FIELD read returned 0), all live in 5.2.17; and Wasm non-barrier dispatches of small grids now use
one worker instead of the whole pool (32-element launch 2.1 -> 1.05 ms). See SpawnDev.ILGPU's CHANGELOG.

## 5.2.34-local.4 (unreleased) - SpawnDev.ILGPU 5.2.18-local.6 (CPU lane loop)

Moves from SpawnDev.ILGPU 5.2.17 to **5.2.18-local.6**, which runs lane-independent CPU kernels in a plain lane loop
instead of on the cooperative lane threads (0.685 -> 0.004 ms per trivial launch). `SystemOne_Snake_BehavioralClone_
AgreesWithTeacher` timed out at 300 s on the CPU lane in the 2026-09-28 release sweep (10,240 train steps x ~35
launches); it now passes in **9 s** (agreement 99.6%, policy mean 46.1). Training is bit-identical with the lane loop on
and off (`SNAKEPROF CPU 256` fingerprint, loss 0x3A5F820F both ways, 1.06 vs 27.1 ms/step). Also brings in the ILGPU
changes since 5.2.17: WebGPU/WebGL loop-exit and view-helper miscompile fixes, one WebGPU pipeline per kernel, and the
WebGPU live-buffer accounting / creation sites. New DemoConsole probe `SNAKEPROF [CPU|Cuda|OpenCL] [steps]`.

## 5.2.34-local.3 (unreleased) - unnamed pool rents come back after their node

**Bug:** `BufferPool.Return` keys on the tensor NAME, so an unnamed `Rent` - every operator's private temp: de-alias
copies, params uploads, transpose staging - could never be returned and stayed allocated until the pool was
disposed. DAv3-Small allocated **16 fresh buffers on every warm forward** (CUDA, single-view 518 and 4-view), all
traced to `ConcatOperator`'s de-alias copy for the RoPE `cat(x, x)` nodes: 9 directly, 7 as named rents missing a
bucket those copies had drained. SpawnScene's 83-pass TruckFull cascade accumulated ~1,300.
**Fix:** while a graph run executes, unnamed Rents are recorded as NODE-SCOPED SCRATCH
(`BufferPool.SwapScratchSink`) and returned after the node - on `RunAsync`'s deferred drain schedule, immediately on
sync `Run` (like that path's other releases). A scratch buffer one of the node's outputs still views (SplitToSequence
pieces in a host Sequence) is an escape and stays out of the pool, as before. Nothing is recorded in a capture regime
(`SuppressDrains` / `UseCaptureParamSlots`): a replayed plan re-runs no C#, so CPU-written scratch must keep its bytes.
Nested runs (If/Loop/Scan bodies) save and restore the caller's sink. Every operator is covered; no call site changed.
**Also fixed:** the pool's ownership diagnostics compared a view's `Buffer` (the RAW accelerator buffer) against the
`MemoryBuffer1D` wrapper - never equal - so every Return reported ALIEN-RETURN and `ML_STRICT_RETURN=1` would have
skipped every Return. `GraphExecutor.CurrentRunNodeIndex` is now restored after a run (it stayed at the last node
forever) and published on sync `Run` too; new `CurrentRunOpType`; `RecentFreshAllocNames` entries carry `@node:op`.
**Gates:** `DA3_WarmForward_AllocatesNothing` (HeavyModel; 16 -> 0 fresh per warm pass, relRMS vs ORT unchanged
2.0e-6 / 1.5e-6), `PoolScratch_ConcatSelf_WarmRunsAllocateNothing` and `PoolScratch_EscapedSequencePieceIsNotRecycled`
(every backend; red-checked per path: sink off in RunAsync / in Run -> pool grows; escape check off in RunAsync / in
Run -> the sequence piece reads another tensor's data). DAv3 ORT parity single/multi-view incl. CUDA capture+replay green.

## 5.2.34-local.2 (unreleased) - disposing a depth pipeline frees its model

**Bug:** `DepthEstimationPipeline.CreateFromStreamsAsync` / `CreateFromHubAsync` create the `InferenceSession`, but
`Dispose()` never disposed it (the session was reachable only through `Session`), so unloading a depth model left its
weights on the GPU - DAv3: ~100 MB in 335 buffers that SpawnScene could never get back before training.
**Fix:** the factories construct the pipeline with the new `ownsSession: true`; `Dispose()` then disposes the session.
A session passed to the constructor stays caller-owned (default `ownsSession: false`, unchanged). New
`InferenceSession.IsDisposed`. Gate: `DepthPipeline_Dispose_FreesTheSessionItCreated` (red with the owned dispose
removed).

`ImagePreprocessKernel` is now `IDisposable` (the pipeline disposes it) and its params use `ContentParamBuffers`
instead of one buffer rewritten per call - the rewrite needed a pending-command flush before every write to stay
race-free on WebGPU; a same-sized frame now reuses its params with no write and no flush.

## 5.2.34-local.1 (unreleased) - params buffers no longer leak one per call

**Bug:** every Broadcast/Where (`ElementWiseKernels`), Slice, GatherGenericFloat/GatherElements, Scatter and
GatedDeltaNet call allocated a FRESH small params buffer and kept the previous one in a retire list freed only in
`Dispose()`. Race-free (a pending dispatch in an un-submitted WebGPU batch never saw its params overwritten or
freed), but it leaked one device buffer per op call for the lifetime of the session. SpawnScene's TruckFull depth
cascade (83 DAv3 passes on one pipeline) accumulated ~19,000 of them - ~234 per pass - and Chrome's GPU process
died out of memory ("The GPU process died due to out of memory", device lost). Found with SpawnDev.ILGPU
5.2.18-local.4 `WebGPUBufferAccounting.CaptureCreationSites`.

**Fix:** `Kernels/ContentParamBuffers<T>` - content-addressed, WRITE-ONCE params buffers. A params array is a pure
function of the op's shapes, so one buffer per distinct content serves every call with that content: uploaded once,
never overwritten, never freed before `Dispose()`, so it stays race-free on every backend (pending batches, the Wasm
worker pool, recorded capture plans). A fixed-shape model stops allocating after its first pass (and skips the
per-call allocation + upload); a dynamic-shape model holds one buffer per distinct content, never more than before.
The CUDA-graph capture path (`CaptureParamArena` stable slots) is unchanged. Diagnostics:
`SliceKernel.DistinctParamsBuffers`, `GatherKernel.DistinctParamsBuffers`, `ElementWiseKernels.DistinctStridesBuffers`.

Gate: `ContentParams_Slice_*`, `ContentParams_Broadcast_*`, `ContentParams_Gather_*` (interleaved different-params
calls with no sync verified against CPU, plus the buffer count) - 18/18 on all 6 backends; red with content matching
disabled (25/30/40 buffers where 1/2/2 expected).

## 5.2.33 (2026-09-27) - BlazeFace landmarks xywh (not reverse yxhw)

**Bug:** `/face` box was correct after 5.2.32 but the 6 green landmark dots sat on
cheek/chin/forehead. Root cause: decode treated regressors as MediaPipe calculator
`reverse_output_order` `[y,x,h,w]+(y,x)*6`. This short-range TFLite emits SSD
`[x,y,w,h]+(x,y)*6` (LiteRT oracle + Comfy). Near-square boxes hid the box error;
keypoints could not. Portrait gate now asserts eyes level, nose between eyes, mouth below nose.

## 5.2.32 (2026-09-27) - /face + /detect wrong boxes

**`/detect` root cause:** `ObjectDetectionPipeline` commented "letterbox + [0,1]" but called
`ImagePreprocessKernel.Forward()` with defaults — **stretch-to-square + ImageNet mean/std**.
`YoloPostProcessor` then unmapped as if letterboxed → live Street showed one mis-placed
"traffic light". Fix: `preserveAspect: true`, mean/std `0/1`, pass the same `Letterbox()`
ints into postprocess.

**`/face` root cause:** forward was already green (classificator/regressor relRMS ~3e-4); hard
NMS kept near-duplicate + hair false-positive (MediaPipe Face Detector defaults `num_faces=1`
+ weighted NMS). Fix: weighted NMS, `maxFaces` default 1, clamp boxes; Portrait gate now
requires the top box cover image center and `FaceCount ≤ 1`.

**Gates:** `Pipeline_BlazeFace_Portrait_DetectsFace` (geometry), `Pipeline_YOLOv8_Street_DetectsPeopleOrCars`
(+ `samples/street_rgba.bin`).

## 5.2.31 (2026-09-27) - COI SW: capture script URL before async unregister

**Bug fix:** `registerFresh` ran after `getRegistrations().then(...)`, by which time
`document.currentScript` is null → `Cannot read properties of null (reading 'src')`.
Capture `currentScript.src` (with baseURI fallback) synchronously before the promise chain.

**Note (not a code fix):** TJ reports live `/face` and `/detect` load and run but give **bad
results**. Status → PARTIAL. Handoff: `Plans/handoff-face-detect-live-bad-2026-09-27.md`.

## 5.2.30 (2026-09-27) - /detect known-size YOLOv8 load (truncated ONNX)

**Bug fix:** `/detect` hit the same GH Pages truncated-cache trap as `/face`: a short body
whose Content-Length matched the short length → protobuf
`Sub-message extends past end of data` while parsing YOLOv8 ONNX. `DetectPage` now
`GetByteArrayAsync` + asserts **12823637** bytes with `?v=` cache-bust (same pattern as
FaceDetectPage / BlazeFace).

## 5.2.29 (2026-09-27) - BlazeFace /face green: NHWC MaxPool + depthwise fused-act field

**Root cause of Faces: 0 (two bugs):**
1. `TFLiteLoader` read DepthwiseConv2D fused activation from field 3 (that field is
   `depth_multiplier`, almost always 1 = RELU) instead of field 4 → every depthwise got a
   spurious Relu (classificator relRMS ~240 → ~1.1 once corrected).
2. `MaxPool` / `AveragePool` always ran the NCHW kernel. BlazeFace's 3 MaxPools are NHWC —
   each downsample scrambled channels/spatial. After NHWC MaxPool kernels:
   classificator relRMS **4.6e-4**, regressors **2.8e-4**, corr 1.0 (CUDA BLAZEDIFF).

Also: FC fused-act field 0 (not 3); Pool fused-act field 5; Conv/Depthwise dilations read from
the correct option fields; reference gate pins the local 229746-byte model (not MediaPipe
"latest").

**Verified:** `Pipeline_BlazeFace_Reference_MatchesOnnxRuntime` +
`Pipeline_BlazeFace_Portrait_DetectsFace` — 6/6 on CudaTests+WebGPUTests. `/face` → VERIFIED.

## 5.2.28 (2026-09-27) - BlazeFace decode fixed; NHWC forward still red

**Decode:** `FaceDetectionPipeline` now matches MediaPipe short-range (896 anchors, [-1,1]
letterbox, yxhw). That alone does **not** make `/face` detect faces.

**Root cause of Faces: 0:** TFLite NHWC forward diverges from the reference classificators
(relRMS ~240 on `cat_input.bin`). The old "VERIFIED" gate only checked finite regressors.
`Pipeline_BlazeFace_Reference_MatchesOnnxRuntime` now requires classificator relRMS ≤ 0.05.
Demo status: `/face` → PARTIAL until that gate is green.

## 5.2.27 (2026-09-27) - Face: known-size load; COI SW buffers bodies

**Bug fix:** Build `2026-09-27 04:32:24 UTC` still FlatBuffer-OOB at buffer length 199050. A truncated
browser-cache entry whose Content-Length matched the short body made the download look complete.
`/face` now `GetByteArrayAsync` + asserts 229746. COI SW `unregister()`s prior workers and wraps via
`arrayBuffer()` (not `response.body`). `DownloadBytesChunkedAsync` sends `Cache-Control: no-cache` on
the first GET too.

## 5.2.26 (2026-09-27) - COI SW must not re-wrap same-origin model fetches

**Bug fix:** `/face` on GH Pages still got BlazeFace as 199050 of 229746 bytes after 5.2.25. Not an
async-`Stream` / `IJSReadStream` issue — `CreateFromFileAsync` downloads a `byte[]` via HttpClient.
Root cause: `blazor-coi-serviceworker.js` re-wrapped same-origin `/models/*` with
`new Response(response.body)`, which truncates Blazor streaming reads. Hub downloads were fine (cross-origin,
SW skipped). SW now bypasses `/models/` and model extensions. `DownloadBytesChunkedAsync` fallback is
cache-busted, non-streaming, and throws if the body length still disagrees with Content-Length.

## 5.2.25 (2026-09-27) - Do not ship truncated HTTP downloads

**Bug fix:** `DownloadBytesChunkedAsync` returned `result[..totalRead]` when browser WASM streaming
stopped early (`totalRead > 0` but `< Content-Length`). That prefix became a "valid" byte[] for
`CreateFromFileAsync` / TFLite parse and exploded as `IndexOutOfRangeException` in
`FlatBufferReader.ReadInt32` / `ReadString` - measured on
https://lostbeard.github.io/SpawnDev.ILGPU.ML/face (BlazeFace). Incomplete streams now fall through to
`ReadAsByteArrayAsync`. FlatBuffer reader bounds errors name truncation as the usual cause.

## 5.2.24 (2026-09-26) - Universal stream load (`CreateFromStreamAsync`)

The README has claimed "Universal Model Loading" for a long time. `CreateFromFile` / `CreateFromFileAsync`
already auto-detected from magic bytes, and the Model Inspector streamed a prefix to detect format — but
the **browser load path** still required knowing the format up front (`CreateFromOnnxStreamAsync` /
`CreateFromGGUFStreamAsync`). That gap is closed.

- **`InferenceSession.CreateFromStreamAsync`** — seekable stream → detect (256-byte prefix, same contract as
  `ModelInspectorHelper.InspectAsync`) → dispatch:
  - ONNX → `CreateFromOnnxStreamAsync` (weights stream to GPU)
  - GGUF → `CreateFromGGUFStreamAsync` (weights stream to GPU)
  - TFLite / SafeTensors / PyTorch / CoreML / TFGraphDef → drain when ≤ 256 MB, then `CreateFromFile`
    (those formats still lack a dedicated stream create; larger files throw rather than WASM-OOM)
- **`InferenceSession.DetectModelFormatAsync`** — public stream twin of `DetectModelFormat(byte[])`;
  rewinds seekable streams. SafeTensors uses the inspector's prefix-tolerant probe.
- **`CreateFromHuggingFaceAsync`** — uses `CreateFromStreamAsync` after detect (GGUF/TFLite/… through the
  hub helper, not ONNX-only). ONNX with external data still falls through to the byte[] + `.onnx_data` path.
- Docs: Getting Started + README Universal section lead with `CreateFromStreamAsync`.
- Tests: `CreateFromStream_SqueezeNet_MatchesOnnxStream`, `DetectModelFormatAsync_Fixtures_MatchByteDetect`,
  `CreateFromStream_TFLite_BlazeFace_Loads`.

## 5.2.23 (2026-09-26) - System One library is generic (Snake stays in the demo)

**Bugfix:** 5.2.22 shipped `SystemOneSnakeSpec` and `CreateForSnake` inside the NuGet package.
Those are Classic Snake demo details, not library API. Removed from `SpawnDev.ILGPU.ML`.

- Library keeps: `SystemOneDecisionHead`, questions/answers, `SystemOneChoiceMask`, weight export/import.
- Demo-only: `SnakeSystemOneSpec` (+ `CreateHead`) under `Demo.Shared/Games/Snake`, with the game/teacher/encoder.
- Docs updated to show the generic constructor as the package entry point.

Breaking for anyone who called `CreateForSnake` / `SystemOneSnakeSpec` from a package reference (unlikely outside this repo's demo). Use `new SystemOneDecisionHead(acc, stateDim, numOptions, hidden)` or the demo helper.

## 5.2.22 (2026-09-26) - System One decision heads + Classic Snake

Depends on SpawnDev.ILGPU **5.2.17** (same as 5.2.21).

### System One — typed local decisions (not text generation)

Inspired by the Jev/Laya System One category: structured choice / score / noul answers over a float
state vector. **Not** a Laya/Jev weight or text-encoder port.

- **`SystemOneDecisionHead`** — tiny GPU MLP (`TrainableModel`: Linear → ReLU → Linear → Softmax).
  Construct with `stateDim` / `numOptions` / `hidden` (5.2.23 removed the Snake factory from the package).
- **Questions / answers** — `ChoiceQuestion`, `ScoreQuestion`, `NoulQuestion` and matching answer types;
  `DecideAsync` batches questions on one state and reports `DecisionLatencyMs`.
- **Legal-action mask** — `ChooseAsync` / `DecideAsync` accept `bool[] allowedMask`; illegal options
  zeroed and renormalized (`SystemOneChoiceMask`).
- **Weight export/import** — `ExportWeightsAsync` / `ImportWeights` (S1DH + TMPL FP32 blob). Snake head
  ≈ 23 KB binary (~31 KB base64). Round-trip gated by `SystemOne_Weights_RoundTrip_PreservesProbs`.
- **`TrainableModel`** — persistent train scratch, `TrainStep` without per-batch host loss,
  `ExportWeightsAsync` / `ImportWeights` for any built MLP.
- **Docs** — [`Docs/system-one.md`](Docs/system-one.md) (basics + advanced). Demo status: `/snake` ✅ VERIFIED.

### Classic Snake demo (`/snake`)

- Flood-fill **safe teacher** (food only if path to tail; hunger / anti-stall at long length).
- Behavioral clone train on-device; play human or System One with masked illegal moves + play shields.
- **localStorage cache** of the trained head (`WeightsCacheVersion` invalidates on encoder bumps).
- Evidence: `SystemOne_Snake_BehavioralClone_AgreesWithTeacher`, teacher legality/score/anti-stall tests.
  Live scores on WebGPU have reached the 70s (teacher-quality ceiling varies by seed).

### 5.2.21 content included if you skipped that local/unreleased drop

DAv3 joint-pass intrinsics/confidence in the caller pixel grid, WebGPU capture `KeepDrainsDuringCapture`
(opt-in; DepthEstimation opts in), and `DepthResizeMode.NativeAspect` — see the 5.2.21 section below if
that version was only on the local feed for you.

## 5.2.21 (2026-09-26) - DAv3 output grid + WebGPU capture drains + NativeAspect

Depends on SpawnDev.ILGPU 5.2.17: the WebGPU short-circuit phi fix (NativeAspect's area resample
zeroed tie pixels without it) and `CopyFromJS` now submitting pending kernels before it writes
(`MediaInterop`'s JS pixel upload goes through it).

### DAv3 joint pass: every output in the caller's pixel grid

**`MultiViewDepthGpuResult.Intrinsics` was the model's K, in MODEL-INPUT pixels** (a 672x672 letterbox, a
504x378 NativeAspect tensor), while the depth maps beside it come back in the caller's output grid. SpawnScene
copied K straight into the cameras it unprojects depth with: focal in the wrong units by the input/source scale,
cy off by the letterbox pad. DAv3's raw principal point on TempleRing is exactly (336, 336) - the centre of the
672 tensor, 96 px below the picture's centre in 640x480.

- `Intrinsics` is now in `Views`' grid (`IntrinsicsToOutputGrid`: subtract the pad, scale per axis, edge
  convention). `ModelIntrinsics` keeps the raw K for parity checks. `ModelContentRect(srcW, srcH)` is public.
- **Confidence maps were resized from the WHOLE model output, pad included**, so in Letterbox mode they were
  squashed against the (cropped) depth - 13-22% relRMS off the reference crop. They now take the same content
  crop as depth. Their size was also guessed as sqrt(elements), which read every non-square (NativeAspect)
  plane at the wrong width when the output grid differed from the model's; both splits now read the shape.
- A joint pass whose views letterbox to different rectangles is refused (it was cropped with view 0's).
- **A non-square session binding is refused.** Letterbox/Stretch build a square of one side and read a
  non-square binding as its WIDTH, silently: SpawnScene's 2026-09-20 "aspect-matched 32x43 grid measured 4 dB
  worse" was a 448x448 square with fewer picture patches. NativeAspect is the aspect-preserving path.
- Gate: `DA3_MultiView_OutputGrid_IntrinsicsAndConfidence` - TempleRing x4 letterboxed into 672 against
  onnxruntime: at a 1:1 grid depth and confidence equal the reference crop and K equals the reference K minus the
  pad; at 640x480 and 1280x960 K scales exactly and the principal point is centred; non-square binding throws.
  Negative controls for a 1-row shift and a missing pad offset. Red-checked: crop off -> confidence 1.3e-1 to
  2.2e-1 relRMS (gate 5e-3); conversion off -> 16 K failures.

### WebGPU capture that fits: DAv3 joint multi-view replays in 0.4 s, not 6.4 s

**A WebGPU graph capture pinned every intermediate of the graph for the plan's lifetime.** The capture pass
suppresses drains, and immediate buffer return is CUDA-only, so nothing released during the recorded forward
was recycled. MEASURED 2026-09-23, DAv3 @518 on a 12 GB RTX 4070 (`DA3_MultiView_ScalingSweep`): capture pool
peak 3.9 / 7.4 / 8.3 / 14.3 / 16.1 GB at 1-6 views against a plain forward's 0.8-2.7 GB; replay 55 / 107 / 164 ms
at 1-3 views, then **7.5 s at 4** - VRAM pinned at the ceiling, GPU 6-33% busy (WDDM paging). CUDA's capture peak
equals its direct peak. In a full WebGPU gate the old regime also lost the device on SD-Turbo's capture.

- `WebGPUGraphCapture.TryCaptureAsync(..., keepDrains: true)` keeps a normal forward's periodic drains (deferred
  release) in the capture pass - the reuse schedule already proven by every plain forward. A drain inside the
  recording window is legal on WebGPU. Outputs of a node that recorded NO GPU work in the pass (bytes the plan
  will never reproduce) are pinned for the pass (`GraphExecutor.CaptureRecordedWorkCounter`).
  Result: peak 1.1-3.5 GB, replay **55 / 105 / 162 / 233 / 309 / 392 ms** at 1-6 views (Transformers.js: 598 ms
  at 6 views; our CUDA: 705 ms).
- **Opt-in, OFF by default** (`WebGPUGraphCapture.KeepDrainsDuringCapture`). `DepthEstimationPipeline` opts in;
  its replay is gated bit-exact vs onnxruntime. ZipVoice's fm_decoder replays WRONG with it (16,900 of 16,900)
  and right without. Ruled out by measurement (`DiagnoseOutputRecycling`): its output's buffer is never
  returned in the capture pass, and no node-level buffer is read before it is written. Remaining suspect:
  operator-INTERNAL temps rented under colliding names (201 ALIEN-RETURNs per capture - `_mmi_*`,
  DynamicQuantize temps; BufferPool's documented, unfixed name-ownership leak). Fix that before widening.
- `DepthEstimationPipeline.EstimateMultiViewGpuAsync` now captures too (it ran every joint pass direct:
  ~3.4 s at 6 views @518). Separate capture slot from single view, and a joint shape is captured only when it
  REPEATS (recording costs ~3 forwards; a one-off shape runs direct). SpawnScene's chunked passes repeat one
  shape.
- Gates: `DA3_NativeAspect_Pipeline_MatchesOrt` now runs each joint case three times (direct, record+replay,
  replay) against onnxruntime; `DA3_OrtParity_*` checks the replay path at every shape. WebGPU/CUDA/OpenCL:
  53 passed, 0 DAv3 failures. ZipVoice (default regime) 5/5 alone; its full-gate failures are ORDER effects
  present on the prior commit too (a Reshape resolves [1748,437] for a [669,669] bias after other models ran).

### DepthResizeMode.NativeAspect: Depth Anything 3's own preprocessing, on the device

`DepthEstimationPipeline.ResizeMode = DepthResizeMode.NativeAspect` (opt-in; `Letterbox` stays the default)
feeds DAv3 exactly what its reference pipeline does (ByteDance-Seed/Depth-Anything-3 `input_processor.py`,
`upper_bound_resize`): long side = `ProcessResolution` (0 = the compiled side), aspect kept, NO padding, each
side rounded to the nearest multiple of 14, OpenCV INTER_AREA when shrinking / INTER_CUBIC when growing.
The input tensor follows the picture's shape; single view, capture/replay and joint multi-view all work.

Why: MEASURED against COLMAP ground truth (`tools/dav3/dav3_quality.py`, Truck), the letterbox costs DAv3
real accuracy - joint depth AbsRel 0.150 vs 0.111, camera-centre error 9.6% vs 3.1%, focal error 44% vs 19%
- because the model reads the replicated-border padding as picture. The resize filter alone is worth little.

- `ImagePreprocessKernel.ForwardNativeAspect`: two device dispatches, zero host copies (packed RGBA view in,
  NCHW view out, stage-1 image in a device scratch). AREA is exact integer arithmetic in int32 (identical on
  every backend); CUBIC ports OpenCV's float-quantised fraction and 11-bit fixed-point taps. Against OpenCV
  (its own algorithm, IPP off): never more than 1 uint8 LSB; area 0.000-0.016% of values, cubic 0.014%
  (CUDA/CPU/Wasm) to 0.33% (WebGL) because GPU float division is not correctly rounded. For scale, Intel
  IPP's cubic is 1.3% off OpenCV's own.
- Stage 2 is one thread per OUTPUT ELEMENT: one thread writing three planes silently lost stores on WebGL.
- Multi-view refuses views that land on different input shapes (the reference centre-crops them, which would
  hand back depth misaligned with the caller's pixels) - group views by `ModelInputSize`.
- Needs SpawnDev.ILGPU 5.2.17-local.1: the WGSL walker dropped the phi on a nested short-circuit edge, which
  zeroed one channel of every exact .5 tie with an odd quotient on WebGPU.

Gates: `DA3_NativeAspect_Preprocess_MatchesReference` (all 6 backends, bilinear negative control),
`DA3_NativeAspect_Pipeline_MatchesOrt` (single view + replay + regrow, joint multi-view depth/poses/
intrinsics, mixed-shape refusal; WebGPU depth relRMS <= 1.2e-4). Measurements, not gates:
`DA3_MultiView_Profile`, `DA3_MultiView_ScalingSweep` (WebGPU capture's pool peak passes 12 GB at 4 views
@518 and replay falls from ~55 ms/view to 7.5 s - the capture pins every intermediate; CUDA's does not).

## 5.2.20 - return graph outputs; free the activation arena between workloads

`InferenceSession.Run` left every graph OUTPUT live in the BufferPool forever: outputs are rented and
pinned, and outside the decode loop nothing returned them. Free intermediate buckets were never
reclaimed on WebGPU either (`createBuffer` never throws, so the under-pressure path never fires).

MEASURED 2026-09-23 on SpawnScene DrJohnson (14-pass DAv3 N=6): +90 MB orphaned outputs per joint
pass on top of a 3.9 GB free-bucket arena that stayed resident through training. Chrome's GPU
process hit 7.4 GB dedicated VRAM and dropped the device (`device.lost` reason=unknown). One
`ReleaseWorkingMemory` after the cascade freed 4322 MB; the trainer's 913k densify Resize then
completed and training ran to DONE.

- `InferenceSession.ReturnOutputs` / `ReleaseWorkingMemory` / `PooledFreeBytes`
- `BufferPool.ReleaseFreeBuffers` (public form of the under-pressure reclaim)
- `DepthEstimationPipeline` returns every run's outputs once consumed; exposes `ReleaseWorkingMemory`
  (also drops any graph-capture plan whose bind groups would dangle)
- `SessionOutputLifetimeTests` (red-checked)

Also ships: local.7 `MultiViewDepthGpuResult.DetachConfidenceMaps`; SpawnDev.ILGPU 5.2.16.

## 5.2.18 - a capture that cannot be built, for ANY reason, is not a failed generation

5.2.17 made one guard inside `WebGPUDecodeCapture.TryCaptureAsync` return null instead of throwing. The
very next report was a DIFFERENT guard in the same method - `attention slot count mismatch 44/49` - still
killing every chat turn on the shipped demo.

🔴 **Catching them one at a time at the throw site is a losing shape.** Guards are precisely the thing a
capture path accumulates. The contract belongs where the fallback lives, so `GgufGenerator` now wraps the
capture attempt: whatever goes wrong, the capture is abandoned, `EnableWebGPUDecodeCapture` goes false for
the session, and `RunDirectAsync` produces the step - a complete, correct decode.

A capture is an OPTIMISATION. The failure is still reported loudly with its type and message; only its
ability to take the product down is gone.

## 5.2.17 - an optimisation that cannot be built must not be load-bearing

`WebGPUDecodeCapture.TryCaptureAsync` **threw** on a structural parity mismatch between its two probe
captures. Its caller in `GgufGenerator` already handles `null` exactly right - run the step directly and
stop attempting capture for the rest of the session - so a recoverable condition was being turned into a
total outage by a method whose name promises otherwise.

MEASURED 2026-09-16: every chat turn on the SpawnDev.AI demo failed with
`Error: /api/chat: decode capture parity mismatch: ops 592/597, scalars 536/536, copies 56/61`, and the
user saw nothing else.

Unchanged: the mismatch is still reported with its counts, and the untrustworthy diff is still never
replayed. The capture is abandoned entirely - that was always the right response. Only the throw is gone.

🔴 **The underlying mismatch is still open** and worth fixing: +5 dispatches and +5 copies with scalars
identical says one structure repeated five times takes a different branch at `p0+1` than at `p0`.

## 5.2.16 - the capture that started and said nothing

`MediaStreamCapture.AudioLoop` had this:

```csharp
try { res = await _audioReader.Read(); }
catch { break; }
```

A failing reader exited the loop quietly, so the caller saw a capture that had **started** and then
delivered nothing, forever, with `LastAudioError` still `null`. That is indistinguishable from a silent
room, and it is worth more than a log line: each diagnosis attempt against real hardware costs a deploy
and several minutes.

It now records the exception and reports it through `OnAudioError` before stopping, records separately
that the track ENDED (not an error, but from outside identical to the loop dying), and logs that the loop
started plus the first frame's sample count and rate - "did my consumer run" and "did it receive
anything" being the first two questions of every "it cannot hear me" report.

Also pulls **SpawnDev.Phonemizer 1.1.1**, so `CreatePhonemizer` knows the ecosystem's own proper nouns.
A mispronounced name passes every automated check there is - nothing dropped, nothing unmapped, 100%
coverage - while the voice says a different word.

## Unreleased - GGUF header: parsed once per load, and the retry stopped re-materialising it

MEASURED 2026-09-16, Qwen3-1.7B-Q8_0 (1,749 MiB, 151,936 tokens + 151,387 merges), WebGPU in the browser
via `LargeModel_LoadBenchmark`:

| | before | after |
|---|---|---|
| header parses per load | 2, 421 ms total | **1, 220 ms total** |
| `parse` stage | 0.6 s | **0.3 s** |
| WARM LOAD | 2.8 s | **2.6 s** |

### Fixed - the header was parsed TWICE per model load

`GgufTextGenerationPipeline` needs the header for the tokenizer and chat format; `InferenceSession`
needs it for the graph. The session kept its parsed model in a LOCAL, so the pipeline had no way to get
it and parsed the same bytes again - and `CreateFromFileAsync` opened a second `FileStream` to do it.
`InferenceSession.GgufModel` now exposes it and both factories use it. That also removes the second live
copy of a 303K-string vocab from the WASM heap.

⚠️ The null case **throws** instead of falling back to a parse. A silent fallback is precisely how this
duplicate survived unnoticed.

⚠️ How it hid: `GGUFParser.LastHeader*` describes ONE call, so the second parse overwrote the first one's
numbers and a load that parsed twice reported the cost of parsing once. `GGUFParser.TotalHeaderParses`
COUNTS them, and counting is what made it visible.

### Fixed - the grow-and-retry loop re-materialised the vocab

A 5.68 MiB header against a 4 MiB first read meant the first attempt materialised ~70% of the vocab and
threw it away. `TryScanHeaderEnd` now walks the header allocation-free to find its end - no string
decoded, no dictionary built, a numeric array skipped in one add - so the retry is cheap and the
materialising parse runs exactly once. The exact-length buffer copy that existed only to signal "need
more bytes" is gone with it.

Desktop (`ModelInspector.Console --parsebench --only=stream`, min of 15, three processes per arm):
**37.5 ms -> 18.5 ms (2.0x)**. In the browser the same change is 227 ms -> 194 ms (1.17x) - a scan costs
22% of a materialise in WASM against ~10% on desktop, so it does not carry over intact.

### Added

`GGUFParser.LastHeaderScanCount/ScanMs/ParseMs/ReadMs/BufferMs/BytesRead` and the cumulative
`TotalHeaderParses`/`TotalHeaderMs`, printed by `LargeModel_LoadBenchmark` as `HEADER TOTAL` and
`HEADER SPLIT`. `ModelInspector.Console --parsebench <file.gguf>` splits the stage on the desktop.

### Known, not fixed

`Gemma4MultimodalPipeline.CreateAsync` and `CreateFromStreamsAsync` have the SAME duplicate parse. The
fix is the same plus re-pointing `SourceStream` at their separate gather stream, but neither path has an
end-to-end gate and a mistake there is a disposed-stream read at inference time.

## SpawnDev.ILGPU.ML.WebTorrent 1.0.1

Pins **SpawnDev.WebTorrent 4.2.8**. Nothing in this package changed - it carried a break transitively,
which is exactly why the pin has to move.

1.0.0 pinned 4.2.7, which is binary-broken against SpawnDev.SpawnJS 2.1.17. 4.2.7 was compiled against
SpawnJS 2.1.7, where `FileSystemWritableFileStream.Seek` and `.Truncate` took a `ulong`; 2.1.17 takes a
`long`. The change is source-compatible, so no build, restore or publish reports it, but the shipped IL
still calls the `ulong` overloads and NuGet resolves 2.1.17 beside them - `MissingMethodException` at
runtime on the `createWritable` piece-write path, only when that path runs.

⭐ A fix in a lower library reaches nobody until every downstream pin is bumped and shipped. Consumers on
1.0.0 get 4.2.7 transitively and are still broken.

## 5.2.15

### Fixed - GGUF header parsing was half of a warm model load, and it was not I/O

The "parse" stage of a cached GGUF load was the single largest item in a warm load - larger than the OPFS
read and the GPU upload combined - so the load was never I/O bound and tuning chunk sizes would have
optimised the half that was not the problem. MEASURED on WebGPU / RTX 4070, Qwen3-1.7B-Q8_0 (1,749 MiB),
via `LargeModel_LoadBenchmark`:

```
                  BEFORE     AFTER
warm load          4.5 s     2.8 s      408 -> 614 MB/s end to end
  parse            2.2 s     0.6 s      <- this change
  upload           1.8 s     1.8 s
  OPFS read       1.60 s    1.51 s      1,157 MB/s (at the OPFS ceiling)
  GPU write       0.15 s    0.16 s      10,936 MB/s (never the problem)
```

It was not the byte count. The header is 5.7 MiB of a 1,749 MiB file and its tensor table parses in 9 ms.
It was the COUNT: Qwen3's tokenizer metadata is 303,323 length-prefixed strings (`tokenizer.ggml.tokens`
151,936 + `merges` 151,387 + `token_type` 151,936), and both stream entry points in `GGUFParser` walked
them one field at a time. `ParseHeader` issued a `Stream.Read` per field with a fresh `byte[]` each time;
`ParseHeaderAsync` ran every field through an `async` state machine, where one `u64` is 3 async frames
plus 2 four-byte allocations and one string is ~6 awaits plus 3 allocations - roughly 1.8M state-machine
transitions and ~900K tiny allocations on the single-threaded WASM managed heap.

Both now read the header region once with multi-MiB reads and parse it with the SAME `byte[]` cursor that
`GGUFParser.Parse(byte[])` already used, which also removes two duplicate copies of the metadata boxing
rules (`UInt8` -> byte, `Int8` -> sbyte, `Int64` -> long, which callers pattern-match on). A/B on the real
file, same bytes and same 303K strings: per-field over a stream 2,657 ms, from memory 16 ms.

The header's length is not known until it is parsed, so the readers take a 4 MiB chunk, try, and double on
overrun. Growth is geometric with buffer reuse (bytes pulled from the stream is the final capacity, not a
re-read), and the stream is still only ever read FORWARD, so the non-seekable HTTP and WebTorrent sources
are unaffected. A bad magic, unsupported version or unknown value type fails immediately rather than
growing the buffer, so pointing the parser at a non-GGUF URL can no longer pull the whole file into memory
before reporting that the first four bytes were wrong.

New gate `MLTestBase.GGUFHeaderParseTests` (4 tests x 6 backends): stream-vs-in-memory equivalence over a
forward-only non-seekable stream comparing boxed runtime TYPE as well as value, a grow-and-retry test that
observes the parser's real first read rather than copying the private constant, non-GGUF fail-fast with a
byte count, and truncated-stream detection.

### Fixed - a download segment was also the progress increment and the resume checkpoint

A segment is simultaneously the download's throughput unit, its progress increment, and its durable
resume checkpoint. Sizing it for the first silently set the other two, and at a flat 64 MiB that meant a
progress bar frozen for 32 seconds at a time on a 2 MB/s link, and up to 64 MiB re-downloaded after a
dropped connection - worst precisely on the connections that drop. A file smaller than one segment (the
2 MB test model) reported only 0% and 100%, caught by `OpfsModelCache_ProgressFiresDuringDownload`
failing on all three browser backends.

Shrinking the segment is not the answer either - the cost is per-request latency and a fresh TCP ramp per
range, not interop (interop is 0.107 ms per iteration). MEASURED on the 1.83 GB model, same machine and
hub:

```
  64 MiB fixed                35.8 s  48.8 MB/s    31 reports
   4 MiB fixed                46.3 s  37.8 MB/s   441 reports   <-- 29% SLOWER
  time-sized, 64 MiB cap      35.0 s  49.9 MB/s    71 reports
  time-sized, 16 MiB cap      35.9 s  48.7 MB/s   113 reports   <-- shipped
```

That overhead only bites on a fast link: at 48 MB/s a 4 MiB segment is over in ~100 ms so the overhead is
most of it, while at 2 MB/s the same segment takes 2 s and the identical overhead is ~1%. The variable
that matters is TIME, so `HttpModelDownloader` now sizes each segment from the MEASURED per-connection
rate to take `TargetSecondsPerSegment` (1.5 s), clamped to [`MinSegmentBytes` 512 KiB, `SegmentBytes`
16 MiB]. Fast links keep full throughput and tick more often than the target; slow links get small
segments, a live bar, and fine-grained resume. Peak JS memory falls from 256 MiB to 64 MiB
(`SegmentBytes x DownloadParallelism`).

The first bounded range is `MinSegmentBytes` rather than a full segment, because it is issued before the
total is known - its 206 `Content-Range` is what reports the total - so a first range large enough to
swallow a small file entirely is what killed the bar.

New gate `MLTestBase.DownloadSegmentSizingTests` (2 tests x 6 backends) asserts the update interval holds
from 0.5 to 120 MB/s, since a 2 MB download over a fast LAN cannot observe slow-connection behaviour. The
sizing law is exposed as the pure `HttpModelDownloader.SegmentBytesForRate` for exactly that reason.

### Added - `HYDRATE SPLIT` accounting in `LargeModel_LoadBenchmark`

`GGUFModel.LastHydrateMs` / `LastHydrateBytes` / `LastHydrateTensors` / `LastHydrateLargestBytes` report
what `HydrateNonQuantizedAsync` pulls into the managed heap, because its "only small tensors, bounded
memory" claim had never been checked against a cost. It holds: for Qwen3-1.7B-Q8_0 it is 113 tensors,
0.47 MiB total, 4.3 KiB average, and 107 ms - 3.8% of the old parse stage, not its cause.

## 5.2.14

### Fixed - Kokoro streaming TTS stalled at the utterance lengths a real reply uses

The engine gate measured Kokoro on a repeated 35-token fixture. The SpawnDev.AI demo renders 160-character
then 320-character chunks (~180 / ~360 phoneme tokens), and at those sizes three separate things went
wrong, none of which the fixture could show. MEASURED on WebGPU / RTX 4070, gated by the new
`Kokoro_StreamingReply_PlaysWithoutAnUnderrun`:

```
                              BEFORE                 AFTER
chunk 0  180 tok    7,881 ms executor      11.05s audio in 7,342 ms   RTF 0.66x
chunk 1  360 tok   10,126 ms executor      21.55s audio in 9,717 ms   RTF 0.45x  +1,333 ms
chunk 2  360 tok   DEVICE LOST             21.45s audio in 9,331 ms   RTF 0.44x  +13,552 ms
whole reply        -                       54.05s of audio in 26,391 ms, RTF 0.49x, no underrun
```

**`KokoroPipeline.EnableGraphCapture` now defaults to FALSE.** It was defaulted on off the back of that
fixture, where it is a genuine 3.8x (1,689 -> 444 ms). At production chunk sizes, RECORDING a plan costs
4.5x a plain pass, because `SessionGraphCapture` runs the graph three times:

```
360 tok, first sight (runs direct)   :  9,852 ms   RTF 0.46x
360 tok, repeat     (records a plan) : 45,153 ms   RTF 2.11x   <- 22.4 s late, an audible stall
```

A spoken reply is a handful of chunks, so a length that recurs once recurs once - the recording is paid
and the replay that would amortise it never comes. Set it true for a fixed-shape workload that runs the
same utterance length many times (a benchmark, canned lines, a batch render); leave it alone for speech.

The device loss on chunk 2 was capture replay submitting its whole plan as one command buffer - fixed in
SpawnDev.ILGPU 5.2.12.

### Added - `MaxPendingReleaseBytesOverride` on `GraphExecutor` and `InferenceSession`

The executor drains on EITHER a node cadence or a deferred-release byte cap, and only the cadence was
tunable per session. The node count does not change with the utterance but the intermediate SIZES do, so
the fixed 512 MiB cap fires proportionally more often the longer the sentence - **3 drains at 35 tokens,
15 at 180, 27 at 360**, the last costing 5,123 ms of a 10,126 ms pass. Kokoro now sets 2 GiB; drains went
to 4 and 7.

🔴 **Kokoro raises it on WEBGPU ONLY, and it takes BOTH halves of the condition to say why.**

*Half one - the drain has to be worth avoiding.* It is a full async GPU round trip in a browser and ~free
on a desktop backend (the same 25 drains measured 1,961 ms on WebGPU and 53 ms on CUDA). Raising it on
CUDA/OpenCL was a large regression: pure allocator pressure bought for latency that was never being spent.
MEASURED on CUDA, same reply:

```
                 2 GiB everywhere      browser-only
chunk 1  360 tok      8,038 ms            5,128 ms
chunk 2  360 tok     11,578 ms            4,897 ms   <- was growing, now flat
whole reply     22,618 ms RTF 0.42x   12,756 ms RTF 0.24x
```

**1.77x on CUDA**, and the per-chunk growth disappears. A latency knob applied where the latency was never
being spent is a straight memory cost.

*Half two - the device has to be able to AFFORD the backlog,* because the budget is held as live GPU
memory. Shipping on half one alone ("browser backends") promptly killed WebGL:

```
Node 1496/1850 'Sin' failed: RangeError: Array buffer allocation failed
Inputs: [1,128,76441] (9,784,448 elements)
```

on a 260-token utterance. WebGL and Wasm have expensive drains AND scarce memory, so raising the cap there
trades a latency win for an out-of-memory crash. A discrete GPU behind WebGPU has 12 GB and does not care.
So the predicate is not "is this a browser" - it is "are drains expensive here AND is memory plentiful
here", and only WebGPU answers yes to both.

⚠️ Carried through `RecompileForShapes`, which a variable-length model hits on every new length - a
setting that lives only on the first executor silently stops applying exactly when it matters.

⚠️ Raising it raises peak GPU memory to ~(live set + budget). It is per-session precisely so it is not
raised globally: a 512² VAE decode blew to ~10 GB on the 512 MiB default.

Exact either way - this changes only WHEN buffers are recycled, never the math.

### Added - Kokoro-82M text to speech, and it is 12x faster than the TTS it replaces

`KokoroPipeline`, `KokoroVoicePack`, `KokoroTokenizer` and the 115-symbol vocabulary. One pass through a
2,464-node graph; 49 operator types, all already supported.

MEASURED against onnxruntime on an RTX 4070 (CUDA), "The capital of France is Paris.", voice `af_heart`:

| | |
| --- | --- |
| waveform correlation vs onnxruntime | **0.9936** (0.9951 on a 7.35 s line) |
| best-fit gain | 1.00 |
| sample count | exact |
| realtime factor | **0.30x** - 3.3x faster than realtime |

For contrast, ZipVoice - the TTS this is for - measured **3.6x SLOWER than realtime** (73.0 s of compute
for 20.4 s of audio): its `fm_decoder` is 8,621 nodes and runs four times per utterance.

⚠️ The fp32 export is the one to use. The published **fp16** export correlates only **0.918** against
fp32 - a bigger deviation than this engine's entire remaining error - so the 2x smaller download costs
real quality. Measured, not assumed.

New API: `KokoroPipeline.CreateFromStreamAsync` (the browser path - the fp32 model is ~326 MB and must not
cross the WASM managed heap), `SpeakTokensAsync` (synthesise from ids, skipping the front end),
`KokoroVoicePack.EnglishVoiceNames` (28 voices, each verified present and 522,240 bytes).

### Fixed - seven silent defects the port found, none of which threw

Every one produced a full, correctly-shaped, plausible buffer. Each is a class, not an incident:

- **`Add(x, epsilon)` was deleted from every normalisation.** `GraphOptimizer.StrengthReduce` proved
  "this is an add by zero" from `ConstantData`, which is `int[]` - so `1e-5` read back as `0`, and `1.9`
  read back as `1` for the matching `Mul` rule. It now reads `FloatConstantData` and declines to optimize
  a constant it cannot see exactly. Three `InferenceSession` load paths also populated only the truncated
  copy; they now populate both. Waveform correlation 0.45 -> 0.95.
- **The exported longhand `atan2` is not atan2.** ONNX has no Atan2, so exporters emit
  `Div -> Atan -> Greater/Less -> Add/Sub -> Where -> Where`; at `y == +0, x < 0` its `y > 0` test is
  false and it returns `-pi` where atan2 returns `+pi`. The DC and Nyquist bins of the STFT of a REAL
  signal have an exactly zero imaginary part, so an entire phase channel took the wrong sign. New
  `FusedAtan2` operator and `GraphOptimizer.FuseAtan2` pass: correlation 0.9503 -> 0.9936, and seven
  nodes become one. It is also far better conditioned - `y/x` overflows as x approaches zero.
- **`FusedLinear` dropped Sigmoid and Tanh.** Both are declared in `FusedActivation`, both are mapped by
  `FusedLinearOperator`, and the kernel's switch let them fall into `default: // None` and applied no
  activation at all. On Kokoro's duration predictor the "sigmoid" ranged +-38 instead of (0,1) and every
  phoneme duration clamped to 1 - 35 frames of audio instead of 182. `default:` now throws.
- **`ConvTranspose`'s zero-bias rental was never zeroed.** `BufferPool.Rent` does not zero, and this is
  the first ConvTranspose in practice with no bias input (an iSTFT's inverse basis). 0.333 from a previous
  tenant was added to all 54,620 output samples.
- **STFT's frame step is an INPUT value, which shape inference cannot see**, so it defaulted to a hop of
  128: 5 frames where the model wanted 121. Folded at compile time as `_resolved_frame_step` /
  `_resolved_frame_length`, the same mechanism `Pad` already used.
- **Runtime shape re-inference was abandoned whenever ANY input was null** - and ONNX is full of
  legitimately omitted optional inputs, so the operators most likely to need re-inference were the least
  likely to get it. A bidirectional LSTM with `sequence_lens` absent kept a compile-time `[1,2,1,256]`
  while it was fed `[35,1,640]`. An absent optional input is now `Array.Empty<int>()`, which is exactly
  what the compiler records for one, so the two bases stay comparable.
- **`Resize` was rank-4 only and `ConvTranspose` was 2-D only.** Both now handle rank 3; new
  `ConvTranspose1DKernel` (gather form, no atomics), oracle-checked against onnxruntime.

### Added - `InferenceSession(prepareGraph:)`, and Kokoro's iSTFT tail moved off the GPU

`CreateFromOnnx` and `CreateFromOnnxStreamAsync` take an optional
`Action<ModelGraph> prepareGraph`, invoked after the parsed graph is built and its constants are seeded,
and before it is compiled. Rewiring `ModelGraph.Outputs` there lets dead-node elimination drop everything
downstream, so a caller that can do part of a graph better than the GPU can say so.

Kokoro is the case it exists for. Its last **35 nodes** are bookkeeping, not signal processing: a
`Greater`/`NonZero`/`ScatterND` dance whose entire effect, MEASURED against onnxruntime, is to divide
**18 of 54,620 samples** by the overlap-add window sum, scale by 4, and trim 10 from each end. `NonZero`
and the `ScatterND` index build have data-dependent output SHAPES, so they force host readbacks in the
middle of a dispatch stream, and each readback drains the queue.

`KokoroIstftTail` reproduces it on the orchestrator - **bit-exact**, 0 of 54,600 samples differ. It reads
the window sum, the scale and the trims OUT OF THE GRAPH and declines anything it does not recognise, so a
re-export loses the optimisation rather than running a tail it was never read from.

⚠️ Folding the divide and the scale into a single multiply changes 1 sample in 54,600, so the gate asserts
bit-equality rather than a tolerance - and the fixtures on both sides of it are onnxruntime's own.

### Fixed - the CPU shape interpreter's `Gather` read one element where it should read a slice

`GraphExecutor.TryComputeShapeOnCpu`'s `Gather` (axis 0) produced one float per index. That is correct only
while the data is rank 1 - the shape vectors the interpreter was built for. Kokoro gathers ROW 0 of its
`[1,35]` per-phoneme durations, and one-float-per-index reported a 35-element row as **1 element**.

Nothing consumed that value, so it was wrong and invisible for as long as it existed. It surfaced the
moment `CumSum` was taught to resolve on the CPU: 13 audio frames where there should be 182, i.e. 0.33 s of
audio for a 2.27 s line, at correlation 0.15.

The slice width now comes from the data tensor's real shape; where that is unavailable (an elided producer
leaves no tensor to ask) it falls back to the previous behaviour, which is the rank-1 case that behaviour
was right for.

### Added - `Round`, `Clip` and `CumSum` resolve on the CPU shape interpreter

A duration predictor IS a shape chain: Kokoro decides how many frames each phoneme gets, so these three
were read back as shape values - one GPU round trip each, over 35 numbers the host already had. `Clip`
reads its bounds the way `ClipOperator` does (opset-6 float attributes or opset-11 optional inputs, where
an omitted bound is an empty NAME rather than a missing slot) and declines on a bound it cannot read rather
than dropping it. `CumSum` declines when its input value's length disagrees with the input tensor's shape,
and when the sum would cross an inner axis the flat value cannot express.

Together with the tail above, MEASURED on CUDA with correlation 0.9940 and the sample count exact at 54,600
throughout: **readbacks per pass 11 -> 4**, compiled nodes 1,885 -> 1,850.

### Added - a Node/onnxruntime oracle for numerically sensitive graphs

`tools/onnx-nodes.mjs`, `onnx-intermediates.mjs`, `op-oracle.mjs`, `onnx-perturb.mjs`, `onnx-inject.mjs`
plus `f32diff.mjs` / `f32bins.mjs`. `perturb` answers "is the number I am seeing the FLOOR?" by adding
noise of your measured error to the REFERENCE engine's own tensor; `inject` answers "is the rest of my
graph right given what I feed it?" by splicing our tensor into the reference. Both were necessary here:
this model's vocoder takes atan2 of an STFT whose quiet bins are near zero, so perturbing onnxruntime's
own spectrogram by one part in 1e6 moves its waveform to 0.974 against itself. See `tools/README.md`.

### Changed - Kokoro graph capture is ON by default: WebGPU TTS 0.75x -> 0.19x realtime

`KokoroPipeline.EnableGraphCapture` was declared without an initialiser and so defaulted to false. Every
other pipeline in the library already defaults it true - `AudioPipelines` (Whisper), and
`DepthEstimationPipeline`, whose comment says "ON by default: consumers forgetting the ...". Kokoro paid
full per-dispatch cost on every utterance because nobody turned it on.

MEASURED on WebGPU, warm, same shape, 2.27 s of audio over 1,850 nodes:

| | capture off | capture on |
| --- | --- | --- |
| pass | 1,494-1,689 ms | **434-444 ms** |
| realtime factor | 0.75x | **0.19x** |
| readbacks | 4 (28 ms) | **0** |

3.4-3.8x, status `live on WebGPU (3155 dispatches)`. Five times faster than realtime, from roughly
realtime.

The whole win is per-dispatch HOST work, which is why it shows up in a browser and not on the desktop.
Uncaptured, WebGPU spent shader-resolve 17 ms + arg-build 323 ms + bind-group 640 ms + encode 112 ms =
~1,091 ms of that pass preparing 1,850 dispatches on the CPU, while CUDA runs the identical graph in
674 ms. A recorded plan re-executes them with none of that.

**One captured plan per utterance LENGTH.** `SessionGraphCapture` holds one plan for one shape set and
enforces it, and Kokoro's input is `input_ids[1, tokenCount]` - so a single shared instance meant the
second utterance of a different length THREW rather than merely re-recording. `KokoroPipeline` now keeps
one capture per token count, LRU-bounded by `MaxCapturedShapes` (default 6) because each plan owns the
bind groups for ~3,155 recorded dispatches. An uncached length costs a re-record, never a wrong answer.

⚠️ THE FIXTURE HID BOTH. `Pipeline_Kokoro_MatchesOnnxRuntimeWaveform` speaks the same 35 tokens every
time, so every capture timing and every correctness result came from a run where the one variable that
mattered never varied - and the captured path had never been under its assertions at all, because the
timing A/B ran after them. Both are gated now: capture-on is the default the reference-waveform
assertions run against, and `Pipeline_Kokoro_SpeaksTwoDifferentLengths` speaks 35 -> 15 -> 35 ids,
asserting that different token counts give different sample counts (a stale replay would silently return
the previous utterance's audio) and that the second utterance is not silence.

⚠️ 0.19x is the SAME-LENGTH repeat. A first utterance at a new length still records; how often that pays
depends on whether lengths recur within the cache, which has not been measured on real conversational text.

Other backends are unaffected and say so rather than silently doing nothing: WebGL and OpenCL report
`ineligible backend (capture is CUDA and WebGPU only)`. CUDA currently REFUSES this graph - `Node
1243/1850 'CumSum' failed: operation not permitted when stream is capturing` - and falls back, so CUDA is
unchanged (626 vs 633 ms, inside noise) rather than broken. That refusal is a separate defect.

### Fixed - the test harness's own comparison hung the GPU: contended atomics in `AssertCloseGpu`

`ElementWiseKernels.CompareReduceImpl` - the kernel behind every `AssertCloseGpu` in the suite - did
`Atomic.Add(ref results[0], d)` and `Atomic.Max(ref results[1], d)` for **every element against the same two
addresses**. That is N serialized read-modify-writes: a parallel dispatch that executes end to end, growing
linearly with tensor size at roughly 3.9 µs per element on WebGPU.

MEASURED on a 1,605,632-element compare (RTX 4070), before and after:

| backend | atomics | two-stage | |
| --- | --- | --- | --- |
| WebGPU | **6,180 ms** | **16.9 ms** | 366x |
| OpenCL | **14,032 ms** | **1.4 ms** | ~10,000x |
| CPU | 570.9 ms | 4.4 ms | 130x |
| Wasm | 58.4 ms | 16.0 ms | 3.7x |
| WebGL | 44.7 ms | 15.3 ms | 2.9x |
| CUDA | 4.6 ms | 1.2 ms | 3.8x |

Inside the failing test, under real lane pressure, that single call measured **12,063 ms against a 30,000 ms
timeout**. On WebGPU a 6-12 s dispatch is squarely in Windows TDR range, and it is what raised
`DXGI_ERROR_DEVICE_HUNG` in `InstanceNorm_StyleMosaicShape_MatchesCpu` on 2026-09-14 and again on 09-15,
costing the whole WebGPU lane both times (345 downstream `DEVICE_REMOVED` failures the first time).

The tell was hiding in plain sight: that test compares 1,605,632 elements and its passing neighbour
`InstanceNorm_StyleTransferDims_MatchesCpu` compares 150,528 - **10.7x**. Nothing about either kernel.
CUDA hid the defect completely (hardware float atomics, 4.6 ms) and WebGL never executed it at all (it took
a readback fallback), so only the strictest backend ever reported it. OpenCL paid 14 s per large compare
indefinitely without hanging, and so without complaint.

Replaced with a two-stage reduction: 1024 threads stride through the tensor into per-thread partials, then
one thread folds the partials. **No atomics and no shared memory**, so it is identical on every backend -
which also let the WebGL special case be deleted rather than maintained alongside. That fallback had been
doing a full-tensor `CopyToHostAsync` (6.4 MB) to produce two floats.

### Fixed - InstanceNorm Pass 1 ran on N*C threads

`NormalizationKernels.InstanceNormMeanVarImpl` launched exactly one thread per (N,C) slice, each looping
`spatial` twice serially, so the dispatch duration grew with the feature map and was bounded by nothing.
At `[1, 32, 224, 224]` that is 32 threads doing 100,352 serial strided loads each.

⚠️ **This was NOT the cause of the device hang** - that was the harness's comparison kernel, above. The
launch shape was found while investigating the hang, is a genuine inefficiency, and is fixed on its own
merits. On WebGPU this dispatch measures **4.62 ms**; it was never the 30 seconds. Recorded plainly because
the fix shipped in the same change and it would be easy to read it as the hang's remedy.

Pass 1 now reduces cooperatively, one GROUP per slice, through shared memory - the same treatment
`RMSNorm` has had since the fused path was added, in the sibling that never got it. Same stable two-pass
math, same float accumulation (f64 in this kernel takes the WebGPU/WebGL emulation path and produces
NaN/Inf); the summation order differs, and the partials are `spatial/T` terms instead of `spatial`, so if
anything it is the more accurate of the two. WebGL keeps the serial kernel, the same exclusion
`TryFusedRMSNorm` makes.

MEASURED on an RTX 4070 (CUDA), mean of 20 dispatch+synchronize pairs, via
`DemoConsole INORMBENCH` - which is committed, because the dispatch duration is the only thing that
can settle an intermittent device hang:

| shape `[N, C, spatial]` | before | after | |
| --- | --- | --- | --- |
| `[1, 3, 64]` | 0.02 ms | 0.02 ms | below the threshold - takes the serial path by design |
| `[1, 3, 50176]` | 2.12 ms | 0.08 ms | 26x |
| `[1, 32, 50176]` (the shape that hung) | **3.94 ms** | **0.10 ms** | **39x** |
| `[1, 64, 50176]` | 3.99 ms | 0.10 ms | 40x |

For scale: Pass 2 writes all 1.6M elements in **0.03 ms**. Pass 1 read the same data twice and wrote 32
floats, and took 66x longer than Pass 2 - the cost was the launch shape, not the work. The in-place path
(`InstanceNormInPlace`, which `GraphExecutor` uses on a single-consumer intermediate - the 256 MiB SD VAE
feature map) gets the same fix.

`ILGPU_ML_INORM_COOP=0` forces the old kernel back, so the two can be priced in one run.

⚠️ The cooperative path is **GPU-only, by measurement**. It is skipped on WebGL (cannot run shared memory or
a group barrier), on the CPU accelerator, and on Wasm. ILGPU emulates a workgroup with real threads and real
barriers, so on the CPU backend the cooperative Pass 1 measured **7-13x SLOWER** than the serial kernel
(`InstanceNormPartialStats` at spatial=50176: serial 1.00/1.66/1.93 ms for C=3/32/64 vs cooperative
13.52/11.88/20.26 ms). That regression shipped for half a day because every gate checks correctness and none
checks per-backend cost. Wasm was measured rather than assumed - coop 9.03 vs serial 7.30 ms and coop 28.97 vs
serial 29.95 ms, no gain inside noise - so it stays serial too. The pattern: filling a group pays off where
threads hide MEMORY LATENCY, i.e. a real GPU; where the threads are OS threads or WASM workers, the barriers
cost more than the parallelism buys.

`InstanceNormPass1_LaunchShape_PerBackend` now asserts WHICH path each backend takes, so neither direction can
regress silently.

`InstanceNormPartialStats` and `InstanceNormPartialSqDev` - the tiled VAE decode's stat pass, and the
largest slices in the engine - get the same treatment behind the same `CoopStatsApplies` predicate, so the
three cooperative paths cannot drift into disagreeing about when a group is worth using. MEASURED on the
same card and shape: **2.01 ms -> 0.04 ms (50x)**.

Audited for the same launch shape across the kernels. `GlobalAvgPoolImpl` ("one thread per (n, c)", serial
over `spatial`) carries it too. It backs the ONNX `GlobalAveragePool` operator, where `spatial` is simply
whatever the feature map is at that node - 49 at a classifier head, but a squeeze-excitation block pools at
its block's **full** resolution, so a large-spatial consumer is likely rather than absent. Its only test used
spatial=49, which could never have caught a problem that appears only at full resolution;
`GlobalAvgPool_FullResolutionSpatial_MatchesCpu` now covers `[1, 16, 224, 224]`.

`RMSNormStatsImpl` has the shape by design - it is the WebGL-only fallback that `TryFusedRMSNorm` already
bypasses everywhere else.

## 5.2.13

### Changed - BREAKING: model delivery no longer uses WebTorrent

`SpawnDev.ILGPU.ML` no longer references `SpawnDev.WebTorrent` at all. Models are delivered over plain
HTTP through the SpawnDev hub and cached locally. Torrent delivery moves to the optional
**SpawnDev.ILGPU.ML.WebTorrent** package, whose `HubModelStream` implements the same `IModelSource` - so
it is a one-line swap, not a rewrite.

Why: HTTP delivery had been left in a state that made torrents look mandatory.
`ModelCache.DownloadWithProgressAsync` read every `fetch` chunk with `Uint8Array.ReadBytes()`,
accumulated a `List<byte[]>`, concatenated it, and copied the result back to JS to write OPFS - so a
1.7 GB checkpoint landed on the single-threaded WASM managed heap **twice** before being cached. That is
a bug, not a property of HTTP.

New delivery types:

- `IModelSource` - transport. `HubModelSource` (browser: `fetch` -> OPFS),
  `HttpClientModelSource` (desktop: `HttpClient` -> disk), `HubModelStream` (torrent, separate package).
- `IModelStore` / `IResumableModelStore` - storage. `OpfsModelCache` (browser), `FileModelStore` (desktop).
- `ICachingModelSource` - the capability of reporting cache state and downloads in flight.

MEASURED, WebGPU, Qwen3-1.7B-Q8_0 (1,834,426,016 B):

| phase | time |
| --- | --- |
| download to cache | 44.4 s (39.4 MB/s - network bound) |
| warm load -> GPU | **4.5 s** (parse 2.2 / upload 1.8 / compile 0.1) |

Managed allocation during download is **9.6-20.1%** of the file; reinstating a per-chunk `ReadBytes()`
takes it to 119.8-136.6%, which is how that guard is verified.

Delivery is resumable (byte-verified after both truncation and cancellation), cancellable (an
`AbortController` reaches the network, not just the loop), reports progress DURING the transfer, and
refuses to serve a truncated entry. Cache management - list with sizes, partials marked, individual
removal, clear - is on `IModelStore`.

### Changed - chunk sizes, measured rather than assumed

4 MiB was the largest size anyone had tested, not an optimum. Sweeping 64 KiB -> 64 MiB over a 192 MiB
OPFS file on three browser lanes (MB/s):

| chunk | L1 | L2 | L3 |
| --- | --- | --- | --- |
| 64 KiB | 75 | 87 | 86 |
| 1 MiB | 577 | 591 | 612 |
| 4 MiB | 1290 | 1320 | 1291 |
| **16 MiB** | **1559** | **1986** | **1981** |
| 32/64 MiB | noise - fastest on one lane, near-slowest on another |

16 MiB is the largest size with a gain that repeats on every lane, and it is exactly ILGPU's
`MemoryBuffer.DefaultStreamChunkSizeInBytes`. `BufferPool`'s quantized-tensor path was the one call
overriding that default DOWNWARD (to 4 MiB) and is raised. `StreamProtoReader` stays at 64 KiB
deliberately - it seeks past weight blobs, so a large read-ahead would fetch bytes it discards.

### Changed - BREAKING: pipeline and session signatures

- `DepthEstimationPipeline.CreateFromHubAsync` and `ImageGenerationPipeline.CreateAsync` take
  `IModelSource` instead of `HubModelStream`, so neither requires a `WebTorrentClient`.
- `InferenceSession.CreateFromHuggingFaceAsync` loses its `webTorrent` parameter and the lazy-hash branch.
- `ModelHub.OpenStreamAsync` / `OpenStreamFromUrlAsync` return `Stream` rather than `BlobStream`, and are
  no longer `[Obsolete]` - they are the supported streaming path.
- `HuggingFaceClient.DefaultHubBaseUrl` replaces `HubModelStream.DefaultHubBaseUrl` (aliased, not removed):
  the hub address must not live in the WebTorrent adapter.

### Removed - `ModelCache`

A second OPFS cache with its own bookkeeping and download loop. The `byte[]` entry points on `ModelHub`
remain (external-data resolution and tokenizers need arrays) but now read back from the one store.

### Fixed - `IsComplete`'s truncation check was dead for every hub-served model

`ContentLengthAsync` probed with `HEAD`; the hub answered **405**, so it returned -1 for every model URL
and `IsComplete` fell back to "existence is all we have". A half-downloaded checkpoint was cached and
reused, surfacing as a confusing parse error rather than the short file it was. Now probes with a 0-0
range GET. (The hub answers HEAD as of 2026-09-14, but the range probe stays first: same single bodyless
request, and it also works against origins that refuse HEAD.)


### Fixed - the library did not compile at HEAD

`InferenceSession`'s weight-load diagnostics call `AsyncFSChunkStore.ResetReadTiming` /
`TraceReadTiming` / `ReadCalls` / `ReadBytes` / `ReadHandleMisses` / `SyncOpens` and
`Torrent.ResetEnsurePieceTiming` / `TraceEnsurePiece`. Every one of those arrived in
SpawnDev.WebTorrent **4.2.6**, while this project still pinned **4.2.5** - so `dotnet build` failed
with eight `CS0117`s and the package could not be rebuilt from its own source.

⚠️ Found by `SpawnDev.AI/tools/check-tools-compile.cs`, which builds the ML source as a side effect of
compiling a diagnostic probe. Nothing else caught it: the SHIPPED 5.2.12 binary runs fine, so every
consumer test stayed green while the tree it was built from had stopped compiling.

Pin bumped to SpawnDev.WebTorrent 4.2.6.

## 5.2.12 (unreleased)

### Fixed - "embeddings" from a classifier were its two sentiment logits, zero-padded to 768 dims

`FeatureExtractionPipeline` bound its inputs POSITIONALLY (`InputNames[0]`, `InputNames[1]`) and read its
output as `OutputNames[0]`. Three defects followed from that:

- a model declaring its inputs in another order was handed the attention mask as its ids;
- a model with a THIRD input never received it (all-MiniLM-L6-v2 declares `input_ids`, `attention_mask`
  AND `token_type_ids`, so the obvious embedding model to point this at ran against an unwritten buffer);
- a model with no hidden-state output had whatever it DID produce mean-pooled as if it were one.

The pooling read `t * hiddenSize + h` under a `Math.Min` bound and an `offset + h < length` guard, so a
SMALLER output did not fail. It produced a mostly-zero vector and L2-normalised it into a confident unit
vector.

⚠️ MEASURED 2026-09-08. `Embeddings_RealTokenizer_RelatedScoresHigherThanUnrelated` was pointed at
`Xenova/distilbert-base-uncased-finetuned-sst-2-english`, whose graph declares exactly one output,
`logits` [batch, 2]. Every "embedding" was that pair zero-padded to 768 dimensions, so cosine similarity
measured SENTIMENT AGREEMENT: related text scored **-0.790**, unrelated **+0.842**, on all six backends.
Self-similarity stayed a clean **1.000** throughout - the same text really does give the same two logits -
so the one assertion that looked like proof was structurally unable to see it.

**Fix:** inputs bind BY NAME (`input_ids` / `attention_mask` / `token_type_ids`, zeros for the last, which
is correct for a single sequence), positional binding kept only as the fallback for non-standard names;
the output prefers a name containing `hidden`; and a result that is not `[batch, seq, hiddenSize]` now
THROWS, naming the available outputs and saying that a classifier cannot produce embeddings at all.

### Fixed - inputShapes could silently change an input's RANK

`inputShapes` exists to pin dynamic DIMENSIONS. Nothing checked rank, and dims are matched positionally,
so a shape of the wrong rank fed every value to the wrong axis. The model kept running until some
unrelated operator found two shapes that would not broadcast.

⚠️ MEASURED 2026-09-08. DAv3-Small declares `pixel_values: [batch_size, num_images, 3, height, width]`
and four DA3 tests passed `[1, 3, 224, 224]`. `num_images` therefore received the CHANNEL COUNT, 3, and
every downstream shape carried it. The visible failure was
`Shapes [3,257,384] and [1,593,384] are not broadcastable` inside a position-embedding Add - **12
failures across all six backends**, read for months as a decoder-head reassemble bug whose signature
`batch=2304` is the same 3 (2304 = 3 x 768).

**Fix:** `ApplyInputShapeOverrides` refuses an entry whose rank disagrees with the model's declared rank,
with a message that says what `inputShapes` is for. Only RANK is compared, never values - pinning a
symbolic dim to a concrete size is the entire point of the parameter.

### Changed - every HuggingFace download goes through the hub

`HuggingFaceClient.GetDownloadUrl` now returns a hub `/hf/{repoId}/{filename}` URL by default instead of
an `huggingface.co` origin URL. The hub caches, supplies CORS headers a browser accepts, and keeps us out
of HuggingFace's rate limiter.

⚠️ MEASURED 2026-09-08: a sweep row failed with `HttpRequestException: Response status code does not
indicate success: 429 (Too Many Requests)` purely because it built an huggingface.co URL itself.

- `HuggingFaceClient.HubBaseUrl` selects the hub; `HuggingFaceClient.HuggingFaceOrigin` names the origin
  for the hub's own fetcher and for deliberate origin tests.
- A revision other than `main` cannot be served by the hub's `/hf` route and falls back to the origin.
- `ModelHub.HuggingFaceBaseUrl` is `[Obsolete]` - it no longer builds download URLs.
- `tools/check-no-direct-huggingface.cs` gates the rule so it cannot regress.

⚠️ `GetDownloadUrl` returns a URL, so a caller can still pull a multi-GB file into a `byte[]`. That is the
wrong shape for weights in a browser. Use `HubModelStream.OpenAsync` for weights and keep `GetDownloadUrl`
for KB-scale files.

### Changed - dependency: SpawnDev.WebTorrent 4.2.2 -> 4.2.5

Picks up the OPFS read path that re-fetches and rebuilds a cache entry when it finds a piece it cannot
serve (the browser evicts OPFS), the bounded extraction cache, and the allowlisted source proxy. 5.2.11
shipped pinned to 4.2.2, so no consumer of ML could receive any of it.

4.2.5 additionally removes `Torrent.ZcPieces`, a public counter that was declared, zeroed and never
incremented after WebTorrent's span-coalescing rewrite. `WebTorrent_Measure_DistilGpt2_Download` printed it
as `zeroCopyPieces` AND derived `~{N}MB fetched` by multiplying it, so a 313 MB download that had in fact
zero-copied 312 MB reported `zeroCopyPieces=0 (~0MB fetched)`. That test now reads the live instance
counter `Torrent.ZeroCopyPiecesVerified` and reports `zeroCopyPieces=79 (~316MB fetched)`, which
cross-checks against the file size.

### Docs

`KnownModels` now records that `distilbert-base-uncased-finetuned-sst-2-english` is a CLASSIFIER with no
`last_hidden_state`, and documents `AllMiniLmL6V2` (384-dim, three inputs) as the model to use for
anything semantic.

## 5.2.11 (2026-09-06)

### Fixed - a cached subgraph plan was reused across DIFFERENT shape executors

`SubgraphRunner`'s plan cache lives on the session's `OperatorRegistry` and is keyed on the SUBGRAPH's own
input shapes. For ZipVoice's relative-position `If` those are `[1]` scalars - identical at every utterance
length - so one entry serves every sentence the session ever speaks. The entry is not just constants: it
holds a shape-specialised `GraphExecutor` built against one particular executor's context, with
`Constants` allocated from that executor's pool.

5.2.10 dropped such a plan when its pool had been DISPOSED, which stopped it binding freed memory. It did
nothing about the commoner case: the pool is alive and belongs to a DIFFERENT, still-cached executor.
`InferenceSession` keeps `MaxShapeExecutors = 3` alive at once, so a plan built while speaking one
sentence was handed to sentences of other lengths for as long as its own executor stayed cached.

**Fix:** a cached plan is a candidate only when `ReferenceEquals(candidate.ConstantsPool, ctx.Pool)` -
valid for the executor it was built in, and rebuilt otherwise.

### Fixed - one param arena per ACCELERATOR let each capture rewrite every earlier plan's parameters

`CaptureParamArena` stages the tiny `int[]`/`float[]` params arrays kernels upload per dispatch into
STABLE device slots, so a capture window contains no allocation and a recorded plan can bind a buffer that
does not move. It was a per-accelerator singleton with one global per-forward cursor - and a recorded plan
reads those slots at every REPLAY, long after the capture that staged them. So the warm passes of the NEXT
capture rented the same cursors and uploaded their own params straight into buffers every earlier plan
still reads. Silent: overwriting a live buffer is legal. A capture ATTEMPT that returns null did the same
damage, having already run two warm forwards through the arena.

**Fix:** `CaptureParamArena.BeginCaptureScope` gives each capture its OWN arena, owned and disposed by the
capture object (`WebGPUGraphCapture`, `CudaGraphCapture`, `WebGPUDecodeCapture`). `FusedAttentionKernel`'s
stable capture slots take a fresh set per scope and retire the old one; `NormalizationKernels`' capture
scratch RETIRES on grow instead of disposing memory an earlier plan binds.

⚠️ Same defect class as 5.2.10's `_retired` fix, which handled only the half where a GROWN slot's old
buffer was DISPOSED.

⚠️ **This is NOT the cause of the history-dependent ZipVoice audio**, though it has the same signature and
was fixed believing it was. MEASURED 2026-09-05: the seven-line voice gate was bit-for-bit unchanged by
it, because ZipVoice's decoder capture is REFUSED on every synthesis (control flow) - that pipeline
performs no capture, no replay and no arena rent. The defect is real and worth fixing on its own evidence:
the 2026-09-04 `[Buffer ...] used in submit while destroyed` failure.

`CaptureParamArena.CrossCaptureSlotOverwrites` counts what the old scheme would have corrupted;
`WebGPUGraphCapture` prints it on every capture exit, refusals included.

### Fixed - `SpeechRecognitionPipeline.Language` was settable and completely ignored

The property was decoration. The decoder prompt hard-coded `<|en|>` (`AudioPipelines.cs`), the only language
token ever resolved from the tokenizer was `<|en|>`, and the property was echoed straight into
`TranscriptionResult.Language` - so `Language = "fr"` returned an English-prompted transcript that CLAIMED
to be French, with nothing anywhere reporting a problem.

`Language` now resolves `<|{lang}|>` through the loaded tokenizer and drives the prompt. It THROWS rather
than falling back to English: an unrecognised language that quietly became English would be
indistinguishable from a correct run, which is the failure mode this file has paid for repeatedly. Asking an
English-only (`.en`) checkpoint for any other language throws too - those models were trained without
language tokens and cannot honour it. `TranscriptionResult.Language` now reports the language actually
prompted, normalized, instead of echoing the request.

⚠️ Behaviour is UNCHANGED for every existing caller: `"en"` resolves to the same token the prompt already
hard-coded, and nothing in this repo or SpawnDev.AI sets any other value.

### Added - a gate for `If` branches that capture a dynamic outer-scope tensor

`ControlFlow_IfOuterScopeCapture_AcrossExecutorEviction` runs ONE session over an `If` whose branch reads an
outer-scope tensor, at five distinct outer shapes (forcing four LRU evictions), asserting each case against
onnxruntime AND asserting that a repeated shape reproduces its own first reading BIT-FOR-BIT. Fixture:
`tools/gen_subgraph_plan_cache_reference.py`, a few kilobytes, no download.

🔴 **It does NOT gate the plan-cache fix above, and it was written believing it did.** MEASURED 2026-09-06:
with `if (!ReferenceEquals(candidate.ConstantsPool, ctx.Pool)) continue;` DISABLED, this test still passed
8 of 8. The premise was that the cache key covers only the subgraph's declared inputs, so a branch reading a
dynamic outer-scope tensor would collide across shapes. That is wrong: `IfOperator.ExecuteAsync` calls
`OuterScope.Add` - "every tensor the subgraph references but does not itself produce" - BEFORE
`SubgraphRunner.ExecuteAsync`, so the captured tensor's shape IS in the signature and the plan is correctly
rebuilt per outer shape. **A branch that captures a varying-shape tensor can never collide.**

Reproducing the real defect needs the opposite fixture: a branch whose captures are ALL shape-INVARIANT
(ZipVoice's relative-position `If` captures `[1]` scalars, which is exactly why one entry served every
utterance length) while the OUTER graph shape varies, so executors churn and evict while the subgraph
signature stays constant. **Until that exists, the plan-cache fix is gated only at the SpawnDev.AI level, by
audio hashes in the voice gate.** Recorded as open rather than quietly left as a green test that guards
nothing.

The test is kept on its own merits: an `If` capturing a dynamic outer-scope tensor across executor eviction
had no coverage at all, and it would catch a regression that dropped outer-scope tensors from the cache key.

⚠️ Two properties of the fixture are load-bearing, and the test asserts both rather than trusting them.
**FIVE distinct shapes, not four** - `ResolveExecutor` returns the BASE executor whenever a run matches the
shapes the session was CREATED with, and the base executor is never in the LRU (`InferenceSession.cs:245`),
so `[2,3,5,7,2]` fills the LRU to exactly 3 and never evicts. **And the data must depend on N** - with a
plain `arange`, row *i* holds the same values at every shape, so a stale read of a larger shape's leading
rows would return exactly the right numbers.

### Engine

Requires **SpawnDev.ILGPU 5.2.10**, which carries the WebGPU buffer labels and `DestroyStack` recording that
made the 5.2.10/5.2.11 use-after-free diagnosable at all.

## 5.2.10 (2026-09-04) - LOCAL FEED ONLY, never published to nuget.org

⚠️ No `5.2.10` stable package exists anywhere: this version shipped only as `5.2.10-local.1` .. `-local.7`
on `D:\users\SpawnDevPackages`, and nuget.org goes 5.2.9 -> 5.2.11. Everything below is INCLUDED in 5.2.11,
so a consumer moving 5.2.9 -> 5.2.11 gets both sections. Kept as its own entry because the fixes were
developed, gated and described separately, and because 5.2.11's first fix only makes sense as the sequel to
this one.

### Fixed - a cached subgraph plan outlived the pool its constants were allocated from

`SubgraphRunner` caches each compiled `If`/`Loop` branch plan on the REGISTRY, which lives for the whole
session. The plan's `Constants` are allocated with `ctx.Pool.AllocatePermanent` - from whichever
SHAPE-SPECIALISED executor happened to be running when the plan was built. `InferenceSession
.ResolveExecutor` LRU-evicts and DISPOSES those executors as input shapes change, taking their
`BufferPool` with them, so a cached plan's constants become freed GPU memory while the plan itself stays
cached and reusable.

⚠️ **The cache key makes the collision certain rather than unlikely.** The signature is the SUBGRAPH's
own input shapes, and for ZipVoice's relative-position `If` those are `[1]` scalars - identical at every
utterance length. So the plan built while speaking one sentence is reused verbatim for the next,
pointing at buffers the shape change already freed.

**Fix:** `BufferPool.IsDisposed` plus `SubgraphPlan.ConstantsPool` let `GetOrBuildPlan` reject and
rebuild a plan whose pool is gone. Validating at USE rather than wiring into every disposal path keeps
it correct for any other route to disposal.

MEASURED 2026-09-04 on WebGPU: a 250-character utterance died inside the else branch with
`Failed to execute 'createBindGroup' ... Failed to convert value to 'GPUBuffer'` - a disposed 4-byte
constant. The destroy stack (from SpawnDev.ILGPU 5.2.10's `WebGPUBackend.TraceBufferDestroy`) pointed
straight at `BufferPool.Dispose <- GraphExecutor.Dispose <- InferenceSession.ResolveExecutor`.

| | before | after |
|---|---|---|
| WebGPU, 250 chars | hard failure in `createBindGroup` | **100%** word overlap (47/47) |
| CUDA, 343 chars | 61% | **100 / 100 / 98%** across three runs |

The CUDA row is the important one: the same defect was **silently degrading** long utterances on a
backend where it never crashed.

### ⚠️ Known, not fixed - WebGPU alone degrades past ~250 characters

With the above fixed, WebGPU still falls off past roughly 250 characters and varies widely between
draws - 296 chars: 55 / 67 / 85%, 343 chars: 30 / 39 / 55% - while CUDA holds 98-100% at the SAME
lengths and the same fixture. Below 250 both are 100%. ZipVoice draws fresh noise per synthesis, so
some spread is expected (`ZipVoicePipeline.SpeakVerifiedAsync` documents draws that produce the wrong
sentence outright), but the backend gap is not explained by that. Characterised, not fixed.

## 5.2.9 (2026-09-04)

### Fixed - compile-time output shapes were used as runtime truth, so a dynamic graph read memory nobody wrote

`GraphCompiler` sets each node's `OutputShapes` once, from `op.InferOutputShapes(inputShapes, attrs)` on
the shapes it can see at compile time. `GraphExecutor` then began every node with

```csharp
int[][] runtimeOutputShapes = node.OutputShapes;   // a PREDICTION
```

and corrected it only through per-op special cases for the operators known to move at runtime - Slice,
Reshape, Expand, Pad, Conv, Resize, Squeeze, Range. **Every other operator kept the prediction.** A
shape-PRESERVING operator handed a larger tensor than the compiler saw therefore declared an output
smaller than its own input, its buffer was allocated to the declared size, and the surplus was never
written. Nothing downstream can detect that: the consumer simply reads whatever the pool left behind.

MEASURED on ZipVoice's `fm_decoder` at 1210 frames (past the 1000 the precomputed `[1999,48]`
relative-position table covers, so the `If` takes its else branch):

```
130 Unsqueeze              .../encoder_pos/Unsqueeze_35_output_0            [1,2419,48] n=116112  correct
133 DynamicQuantizeLinear  .../encoder_pos/Unsqueeze_35_output_0_quantized  [1,210,48]  n=10080   WRONG
146 Transpose              .../self_attn_weights/Transpose_3_output_0       [4,1,4,2419] declared=38704
                           -> 35344/38704 non-finite, first at 3360
```

`DynamicQuantizeLinear` is elementwise and its own `InferOutputShapes` returns `inputs[0]` - the operator
was right; the executor never asked it again. 2419 is 2N-1 for N=1210; 210 was the prediction from a
shorter utterance.

**The fix.** `CompiledNode.CompileTimeInputShapes` records the input shapes the prediction was based on.
When a run's actual input shapes differ from that basis, the executor re-infers through the operator's
own `InferOutputShapes`. This is a no-op whenever the shapes match compile time - the same function on
the same inputs - so static-shape models are bit-identical; it fires only on genuinely dynamic shapes.

Verified end to end by speaking and reading the result back with Whisper
(`SpawnDev.AI` `AiVoiceTests.SpokenReplyIsIntelligibleWhenReadBack`):

| line | before | after |
|---|---|---|
| WebGPU 41 / 63 / 82 / 92 chars | 100 / 100 / 100 / 94% | 100% |
| WebGPU 123 chars | **0%** - Whisper heard `[MUSIC PLAYING]` | **100%**, verbatim, WER 0.00 |
| CUDA 123 chars | `an illegal memory access was encountered` | 95% |
| WebGPU 123-char synthesis | 68.8 s | 34.3 s |

WebGPU clamps out-of-bounds reads per spec, which is why the same defect crashed CUDA and merely spoke
confident nonsense in the browser - and why every existing gate, asserting peak/RMS/duration only,
stayed green through all of it.

### Added - diagnostics for silent wrong-answer paths (all default-off)

- `ML_FIND_NAN=1` -> `GraphExecutor.FirstNonFiniteNodeInfo`: names the first node whose output goes
  non-finite, with each input's declared-vs-buffer element count, plus a producer-chain walk that
  follows `InputNames` backwards. Pair it with `ML_POISON_RENT=1`, which is what turns "plausible
  garbage" into infinities in the first place.
- `GraphExecutor.FirstShortBufferNodeInfo`: a tensor whose shape declares more elements than its buffer
  holds.
- `GraphExecutor.SliceAttrFallbackCount` / `LastSliceAttrFallbackInfo`: counts Slices that resolved their
  window from compile-time attributes because runtime values were absent - the silent wrong-answer path
  described in the executor's own remarks.
- `WebGPUGraphCapture.ReclaimGenerationAtCapture` / `InvalidatedByReclaim`: a recorded plan's bind groups
  reference pooled buffers, and `BufferPool.DisposeBucketedBuffers` can free them underneath it; a replay
  after that surfaces only as "[Buffer (unlabeled)] used in submit while destroyed".

## 5.2.8 (2026-09-02)

### Fixed - a ZipVoice reference clip's SILENCE was being cloned as slow speech

The hands-free demo cloned the Captain's voice and spoke back at about a third of natural speed - his
words, "something out of a sci-fi movie", not a voice.

The cause is in the encoder's duration prediction, and it is exact rather than a tendency. Walking the
forward cone of `prompt_features_len` through `text_encoder.onnx`:

```
Cast -> Div(by len(prompt_tokens)) -> Mul(by len(prompt_tokens) + len(tokens)) -> Div(by speed) -> Ceil
```

The model measures **frames per prompt token** from the reference clip and multiplies it by the total token
count. That ratio IS the entire duration prediction. Copying the speaker's rate is deliberate - it is how
ZipVoice clones delivery - but `prompt_features_len` counts every mel frame of the reference, and silence
has mel frames too. A reference that is half dead air declares a speaking rate half of the speaker's real
one, and every generated syllable is stretched to match.

⚠️ **Nothing downstream could notice.** The tensor shapes are right, the output is speech, the transcript
still matches. The end-to-end ZipVoice test passed throughout, because its fixture is already tightly
trimmed - so this only ever appeared on a real microphone.

MEASURED with the new `tools/zipvoice-ref-rate` (CUDA, a 4.00 s reference, a 45-token line):

| reference | generated |
|---|---|
| as recorded | 3.20 s |
| +2 s of silence at each end | **6.20 s - 1.94x slower** |
| +2 s of silence in the middle | 4.69 s |
| +2 s at each end AND 2 s in the middle | (worse still) |
| any of the above, through the new trim | **3.06 - 3.23 s** |

New `ZipVoiceFeatures.TrimReferenceSilence` removes leading, trailing and excess internal dead air, and
`ZipVoicePipeline.TrimReferenceSilence` (default **on**) applies it to every clip handed in. Internal pauses
are CAPPED rather than deleted (`ReferenceMaxPauseSeconds`, 0.20 s): a pause is rhythm and the model clones
rhythm, so splicing every gap to zero would clone a speaker who never breathes.

⚠️ **An energy gate rather than Silero, and the reason is not the obvious one.** This library ships Silero
and Silero is the better instrument in general. But a TTS pipeline that cannot clone at the right speed
without a second 643 KB model download is one every consumer gets wrong by default - and MEASURED on the
same fixture, the energy gate was the MORE stable of the two: 382 prompt frames whether the clip arrived
clean, +2 s padded or +4 s padded, where the Silero trim gave 393/391/388 because its own 512-sample
framing shifts with the padding. The gate is relative to the clip's own loudest FRAME, never an absolute
level, so it does not carry a threshold tuned in one room into the next one. A caller that already holds a
detector can trim itself and set `TrimReferenceSilence = false`.

`ZipVoiceResult` now carries `ReferenceSeconds` and `ReferenceSpeechSeconds`, because "the voice sounds
slow" needs a number attached to it rather than another round of guessing.

Gated by `MLTestBase.ZipVoiceReferenceTrimTests` - synthetic signals, no model, milliseconds on every
backend. The load-bearing assertion is that trimming a clip and trimming the SAME clip surrounded by
silence give a **byte-identical** result: that property is what makes the predicted duration independent of
how much dead air the microphone happened to catch. Proven RED before GREEN (18 of 32 failing across the
six backends without the fix, 32 of 32 with it).

### Fixed - `VoiceActivityDetector.Reset()` never put its sample clock back to zero

`Reset()` cleared the model state and the retained audio but carried `_currentSample` forward, so every
span it returned afterwards was offset by everything the detector had ever seen. `OnSegment` hands back
OFFSETS INTO THE CALLER'S BUFFER, and a reset is the only point at which the two sides agree where zero is.

⚠️ **This is worse than it sounds and it shipped.** Two distinct consumer-visible failures, both of which
were being blamed on the detector "going deaf":

- **A consumer that WARMS the detector paid on the very first turn.** SpawnDev.AI pushes 12 frames of
  silence through to force kernel compilation and then resets - so its clock began every session at
  **6,144 samples**, and turn one was sliced **384 ms late**, cutting the front off the utterance before
  any recogniser saw it. That is more than ten times the onset loss the `SpeechPad` fix below addresses.
- **Later turns failed outright.** The caller restarts its buffer each turn while the clock kept climbing,
  so by turn two the offsets pointed past the end of a fresh recording, the slice came back EMPTY, and the
  turn was discarded as "too short to transcribe" - a conversation that stops working after the first
  thing you say.

⚠️ **Why nothing caught it.** The detector's own accounting stayed self-CONSISTENT - `_bufferStart` moved
with the clock - so no assertion *inside* the class could be wrong, and the existing endpointing gates all
run a single pass over a single fixture. It takes a test that resets and then compares the SECOND pass
against the first, which is what `Vad_DetectorReset_FindsTheSameUtteranceOnASecondTurn` now does. It fails
on all six backends without this fix. `AiVadEngine.ResetStreamAsync` had documented this exact contract
("puts the sample clock back to zero") for as long as it has existed; the library simply did not implement
it, and the doc was the only place the intended behaviour was written down.

To pause and resume against a CONTINUOUS caller buffer, do not call `Reset()` - just stop feeding it.

### Fixed - `VadOptions.SpeechPad` was 30 ms, and it was eating the first word

A segment opens on the frame whose probability crosses `Threshold`, and that frame is not where the word
started: a low-energy onset - an /h/, an unreleased plosive - does not cross until the vowel arrives. The
detector's total reach-back was 30 ms plus one 32 ms frame, against the 100-300 ms an ASR front-end wants.

That is not a subtle degradation, it is a lost WORD, and it shipped: the hands-free demo transcribed
"Hello. What is a chicken?" as **"Oh, what is it chicken?"**.

MEASURED with the new `tools/vad-onset-check`, which endpoints a phonetically-balanced Harvard recording at
a range of pads and scores each transcript against transcribing the same audio uncut:

| SpeechPad | WER |
|---|---|
| 30 ms (the old default) | **0.123** - "Paint" heard as "to" |
| 60 ms | 0.053 |
| 100 ms | 0.035 |
| **150 ms (the new default)** | **0.000** |
| 200 / 300 / 500 ms | 0.000 - no further gain |

So 150 ms is not a preference, it is the smallest pad that costs nothing. Larger pads only buy silence, and
silence is not free downstream - which is the fix above.

⚠️ Segments cannot start overlapping because of this: a segment only closes after `MinSilenceDuration`
(500 ms) of silence, so two 150 ms pads sit inside that gap with room to spare. Confirmed by the sweep,
which found the same 7 spans at every pad from 30 to 500 ms.

`Vad_Endpointing_MatchesSherpaOnnxSegments` now PINS `SpeechPad` to the oracle's 30 ms rather than
inheriting the default. A test comparing against another implementation's fixture has to fix every
parameter that moves a boundary, or it stops being a comparison - and a justified change to a product
default would otherwise surface there as a phantom segmentation failure.

### Changed - consume SpawnDev.ILGPU 5.2.8 and SpawnJS 2.1.10

ILGPU 5.2.8 carries two disposal fixes that matter directly to a long browser test run or a long-lived
page. A disposed ILGPU `Context` used to keep its entire IR graph and interned type universe - its
`Dispose` released only the internal locks - and a disposed `Accelerator` kept its compiled-kernel cache.
On desktop that is invisible because the Context is collected immediately; in a browser the Context is
rooted, so the graph was pinned for the life of the page. MEASURED here: steady-state managed growth per
test **0.73 MiB -> 0.20 MiB**, which is the difference between ~700 MiB and ~160 MiB by the ~800th test -
the point where the Wasm lane used to die with `Garbage collector could not allocate 16384u bytes of
memory for major heap section`. 5.2.8 also releases the `GPUAdapter` that every `Context.Create()` used
to abandon.

⚠️ The underlying browser-only Context rooting is NOT fixed, only made cheap. Do not read a green sweep
as that being resolved.

⚠️ SpawnJS moves off a `-local` suffix to **2.1.10**, and it had to: `2.1.10-local.2` sorts BELOW
`2.1.10`, so once ILGPU required the stable version NuGet reported a package DOWNGRADE (NU1605) and the
build failed outright. A `-local` suffix is a PRERELEASE of a version, never "that version plus a bit".

### Changed - consume SpawnDev.ILGPU 5.2.7

Was 5.2.5. That release is dependency-only on its side (SpawnJS 2.1.8 -> 2.1.9), and it matters here
because a consumer of ILGPU 5.2.5 transitively resolved the old SpawnJS and never saw its app-root fix:
`AppBaseUri` came back as the framework folder itself when an app renames that folder, so worker
entrypoints resolved one level too deep, and a 404 worker presents as a crashed renderer rather than a
clean error.

### Added - the gates for all three, and two new measurement tools

- `Vad_SpeechPad_MovesTheSegmentStartEarlier` - runs the SAME audio at 30 ms and 150 ms and asserts the
  starts differ by 120 ms, plus that the DEFAULT matches the padded one. ⚠️ The first version of this test
  asserted against a known onset in a synthetic TONE, which Silero correctly refuses to call speech - so it
  found no segment and asserted nothing, on every backend. Real speech has no exact onset sample to assert
  against; running two pads over one clip removes the need for one. Without the default check it would pass
  just as happily on a library whose default had drifted back to 30 ms, which is the regression it exists
  to stop.
- `Vad_Reset_ReproducesTheStreamExactly` and `Vad_DetectorReset_FindsTheSameUtteranceOnASecondTurn` - run
  frames, reset, run the identical frames again. The first is bit-identical everywhere and rules the MODEL
  out; the second is what found the clock bug above.

  ⚠️ These were written to chase the browser (speech probability decaying 0.999 -> 0.978 -> 0.760 -> 0.504
  across a four-turn session): `tools/vad-reset-check` already answered it on CUDA, but a desktop tool
  cannot reach a browser backend, so the one lane that could confirm or kill it was the one lane nothing
  was running it on. **The bug they found is not browser-specific at all** - it fails identically on all
  six. Building the browser instrument was still what surfaced it; the lesson is that the gap was in
  COVERAGE SHAPE (nobody tested a second turn) rather than in any one backend.

- `tools/zipvoice-ref-rate` - sweeps reference-clip silence against the encoder's predicted duration. One
  encoder run per variant is enough for the arithmetic, since `NumFrames` IS the prediction; `--render`
  adds full synthesis and writes a single self-contained A/B listening page.
- `tools/vad-onset-check` - endpoints a Harvard recording at a range of `SpeechPad` values, transcribes
  what the detector handed over, and scores each against transcribing the same audio uncut. The WER column
  is the endpointer's cost, isolated from the recogniser's.

## 5.2.7 (2026-09-01)

### Fixed - the Whisper mel filterbank multiplied by zero ~95% of the time

`ComputeLogMelSpectrogram` applied the mel filterbank densely: for each of 80 mels and 3000 frames it
walked all 201 frequency bins, about **48 million multiply-adds** on the single WASM thread. A Slaney mel
filter is a TRIANGLE - it rises to a peak and falls back to zero, touching a handful of those bins - so the
overwhelming majority of that work multiplied by zero and added it. Each mel now runs only over its
non-zero span.

⚠️ **Bit-identical, not an approximation**: `melFilters[m,k] == 0` contributes `0 * power == 0`, and
`x + 0 == x` exactly in IEEE 754. Gated by `Mel_SparseFilterbank_MatchesDenseExactly`, which compares
against a **deliberately duplicated** dense loop rather than calling back into the library - an oracle that
shares the code under test cannot detect a change in that code. Exact equality rather than a tolerance,
because the realistic mistake here is an off-by-one on the upper bound clipping a genuinely non-zero edge
coefficient: that shifts the spectrum slightly and degrades transcripts without failing anything.

⚠️ **Why this was worth finding.** MEASURED in the browser demo: the CPU mel STFT was **4786 ms of a
14432 ms transcription** - a third of it - and it is a FIXED cost, because the audio is padded to a flat
30 s before any of it runs. That is the missing explanation for why adding a voice-activity endpointer cut
the RECORDING from 30 s to 3.7 s without cutting the transcription at all.

`TranscriptionResult` now carries `MelTimeMs` and `ModelTimeMs` so this stays visible: the graph executor's
counters cannot see work that never reaches the executor.

### Added - `GraphExecutor` cumulative counters, for pipelines that run the graph more than once

`CumulativeReset()` plus `CumulativeRunCount` / `CumulativeTotalMs` / `CumulativeReadbackCount` /
`CumulativeReadbackMs` / `CumulativeSyncDrainCount` / `CumulativeSyncDrainMs`.

⚠️ **Why the existing `LastRun*` fields were not enough, and were actively misleading.** Every one of them
is overwritten by the next `RunAsync`. Most of what we run is not one call: Whisper is one encoder pass
plus N decoder steps, ZipVoice is `NumSteps` Euler iterations. Reading `LastRunTotalMs` after a 13-second
transcription therefore reports the FINAL DECODE STEP - a reassuringly small number that describes a
fraction of a percent of the work. That is worse than having no instrumentation, because it invites a
confident wrong conclusion about where the time went.

Caller-driven rather than auto-resetting, because only the caller knows where one logical operation begins
and ends. Static and not thread-safe, exactly like the `LastRun*` fields they extend - one inference at a
time per process is the existing contract.

### Added - `StreamingResampler`: rate conversion for a LIVE stream

`Preprocessing/StreamingResampler.cs` converts a microphone stream chunk by chunk and produces output
**bit-identical** to what `AudioPreprocessor.Resample` produces for the whole signal at once.

⚠️ **The defect it exists to prevent.** `Resample` is a windowed-sinc conversion, and at the SIGNAL EDGES
it truncates the kernel window and renormalises the weights so the edge does not produce a gain step. That
is correct for one complete clip and wrong applied per chunk of a stream - it declares every chunk boundary
a signal edge. A microphone hands over a frame roughly every 10 ms, so resampling frame by frame
manufactures an edge artifact 100 times a second: a steady broadband tick, which is exactly the kind of
thing a voice-activity detector reports as speech.

⚠️ **`MediaInterop.FromAudioDataAsync(audioData, targetSampleRate)` did precisely this on every frame**, so
any caller that asked `MediaStreamCapture` for a target sample rate got it. Callers doing live endpointing
should hold a `StreamingResampler` per stream instead.

Gated by `Streaming_MatchesWholeBufferResample` (exact equality across chunk sizes that do not divide the
decimation factor), `Streaming_CoprimeFallback_MatchesWholeBufferResample` (the per-sample kernel path is a
separate implementation and needs its own proof), and `Streaming_EqualRates_IsIdentity`.

`AudioPreprocessor`'s kernel constants and helpers (`ResampleLobes`, `MaxResamplePhases`, `Sinc`,
`BlackmanWindow`) are now `internal` rather than `private` so the streaming path shares the exact same
maths. If one changes without the other, the equality test fails - which is the intended alarm.

## 5.2.6 (2026-08-31)

### Fixed - the rest of the per-call device allocations that blocked CUDA graph capture

5.2.5 fixed `Conv1DKernel` and listed six further sites carrying the same pattern. They are all converted
to `ParamBufferCache<T>` now - eight sites across six kernels:

| kernel | sites | affects |
|---|---|---|
| `ColorConversionKernel` | 2 | the **depth pipeline**, which uses graph capture |
| `TurboQuantKernels` | 2 | quantized attention (fused + flash) |
| `ShortConvKernel` | 2 | LFM2 decode |
| `GatedDeltaNetKernel` | 1 | qwen3.5 GatedDeltaNet |
| `MissingElementWiseKernels` | 1 | DepthToSpace and siblings |
| `Conv1DKernel` | 1 | (already fixed in 5.2.5) |

Each allocated a device params buffer on a path that runs per call. `Allocate1D` is a `cuMemAlloc`, which
is illegal inside a CUDA graph-capture window and faults with an ACCESS VIOLATION no `try`/`catch` can
observe - so capture was impossible for any graph containing one of these kernels. It also cost an
allocation plus a host-to-device copy per call on every backend, for values that are a pure function of the
shapes.

Two were worse than a capture blocker:

- **`MissingElementWiseKernels` allocated AND THEN REWROTE the buffer**, which is exactly the corruption
  its own comment warned about ("the command-encoder may still reference the prior `_paramsBuf` at next
  sync"). A cache hit writes nothing, so the hazard is removed rather than managed - and the exact-size
  `SubView` dance that existed to make the rewrite safe is gone with it.
- **`ShortConvKernel` used a single "last values" slot**, which is correct only while every node using the
  kernel shares one param set - an assumption about LFM2's layer uniformity. Per-set caching does not
  depend on it. This is the same trap that made the first attempt at the `Conv1DKernel` fix fail: with
  eighteen Conv nodes, a warm pass ends with the LAST node's params resident and the next pass misses on
  its FIRST.

`TurboQuantKernels` had no `Dispose` at all, so its retired-buffer list was never freed for the life of the
session; the cache is bounded by construction and disposed with the kernel.

The five allocations left in these files are capacity-guarded (`FWHTKernel` ping/pad buffers,
`MissingElementWiseKernels`' top-k index buffer) - they allocate only when a larger buffer is needed, which
is not a per-call cost and is safe to leave.

## 5.2.5 (2026-08-31)

### Performance - the browser VAD now keeps up with a live microphone

Silero VAD on WebGPU, per 512-sample frame. A frame IS 32 ms of audio, so that is the budget:

| stage | WebGPU | vs realtime |
|---|---|---|
| 5.2.3 | 177.9 ms | 0.18x |
| 5.2.4 (GPU recurrence + skip-set + transitive value-need) | 98.7 ms | 0.32x |
| **5.2.5** | **7.81 ms** | **4.10x** |

**22.8x from 5.2.3, and per-frame host readbacks are now ZERO** (they were 16). Desktop improved too:
OpenCL 4.99 -> 2.44 ms (13.1x realtime) with p99 47.4 -> 5.88 ms.

Three changes, in the order they mattered:

- **Capture/replay for `SileroVad`** (CUDA and WebGPU; transparent fall-through elsewhere). The graph is identical every frame and every shape is fixed, so the
  forward is recorded once into a `WebGPUDispatchPlan` and replayed. **98 dispatches now cost 0.12 ms in a
  single interop crossing**, against 41 ms of per-node .NET->JS encoding before (MEASURED 0.547 ms/node on
  WebGPU vs 0.032 ms on OpenCL - the gap was never arithmetic).
  ⚠️ This was tried in 5.2.4 and reverted as "not a drop-in", which was the WRONG diagnosis. Capture
  records GPU DISPATCHES; while the LSTM computed on the host it contributed nothing to the plan, so replay
  returned a constant probability (0 utterances) and CUDA access-violated on a host copy inside the capture
  region. Moving the recurrence to the GPU in 5.2.4 is what made capture possible - the order mattered even
  though the reasoning about why did not hold up.
- **The last readbacks removed**, which turned out to be a CORRECTNESS requirement under capture and not
  only a cost. Promoting a small tensor into `runtimeConstants` makes the shape interpreter believe it
  knows the value, so `ShapeInterpElideDispatch` drops its dispatch - and under capture that FREEZES it at
  the capture-time value. Silero's `adaptive_normalization` slices are audio-derived, so every frame
  normalised against a stale one. The drift was small enough that segmentation still matched sherpa-onnx
  3/3 at 14 ms; only the frame-by-frame probability comparison caught it (0.036 by frame 20).
  `ReadbackFeatureOnlyProducers` now includes the verified data movers - `Concat`, `Transpose`, `Squeeze`,
  `Unsqueeze`, `Reshape` and `Slice` - each confirmed by reading its `Execute`. Slice's small-tensor CPU
  path falls through correctly to the GPU kernel when no host value is available, so it loses a fast path,
  not correctness; and where a Slice output really is a shape vector the transitive value-need analysis
  keeps its readback.
- **One GPU round trip per frame instead of two.** Reading a single float the obvious way - stage into a
  scratch buffer, `SynchronizeAsync`, then `CopyToHostAsync` - costs a second full round trip on top of the
  one the replay already paid. `prob` is now read straight out of the buffer the graph wrote
  (`CopyToHostAsync` drains itself), and the h/c state copies are queued AFTER it without a fence: they are
  queue-ordered ahead of the next frame's submit, so correctness comes from queue order rather than a wait.
  MEASURED 9.57 -> 7.81 ms on WebGPU and 4.25 -> 2.44 ms on OpenCL - improving BOTH is the tell that it was
  waste rather than a browser-specific trick.

Final split of a 7.81 ms frame: `inputCopy 0.29ms | planCall 0.12ms | sync 4.89ms | unattributed 2.51ms`.
The `sync` term is the GPU doing the work plus `onSubmittedWorkDone` and is near-irreducible for a
per-frame fence; going further would mean batching several frames per fence, trading latency for
throughput, which a 500 ms min-silence endpointer has no reason to do.

`SessionGraphCapture` now surfaces `LastReplaySplit` and `DispatchCount`, because a caller timing a
replayed frame could otherwise only see the total and had to guess which term dominated - and the terms
differ in kind.

### Fixed - a per-call device allocation made CUDA graph capture impossible

🔴 **`Conv1DKernel.Forward` allocated a FRESH device params buffer on every call.** `Allocate1D` is a
`cuMemAlloc`, which is illegal inside a CUDA graph-capture window and faults with an ACCESS VIOLATION
(0xC0000005) that no `try`/`catch` can observe - the process dies and the managed stack shows only async
plumbing. So **capture was impossible for ANY graph containing a Conv1D**, and `CudaGraphCapture`'s own
comments had predicted this exact failure ("a mid-capture cuMemAlloc would AV (0xC0000005, uncatchable)")
- nothing had tripped it because nothing had yet captured a graph with a Conv1D in it.

Localised with `GraphExecutor.CaptureTraceFile`, which flushes a line BEFORE each node's work so a native
fault leaves the offending node as the file's last line: the capture pass died at node 13,
`Conv /feature_extractor/Conv_output_0`, with `cuMemAlloc_v2` atop the native stack.

New `Kernels/ParamBufferCache<T>`: one device buffer per DISTINCT param set, reused for the kernel's life.

⚠️ **A single "last values" slot is NOT enough**, and it fails in a way that looks correct: one kernel
instance serves every node of its type, and their shapes differ. Silero VAD has EIGHTEEN Conv nodes, so a
warm pass ends with the last node's params resident and the next pass misses on its FIRST node - which
under capture is exactly the fatal allocation. Per-set caching means two warm passes make every set
resident and the capture pass allocates nothing.

⚠️ Reuse is safe where fresh-per-call was defensive: rewriting a params buffer a PENDING dispatch still
reads would corrupt it (the browser command-batching hazard), but a cache hit performs NO WRITE - the
values are already resident - so there is nothing to corrupt.

Beyond fixing capture this removes a `cuMemAlloc` + host-to-device copy per Conv1D call on every backend,
and stops the retired-buffer list growing for the life of the session.

### Known

⚠️ **Six further per-call allocation sites share this pattern and are NOT yet converted**:
`ColorConversionKernel` (2), `GatedDeltaNetKernel` (1), `MissingElementWiseKernels` (1),
`TurboQuantKernels` (2). Each blocks CUDA graph capture for any graph containing that kernel, and
`ColorConversionKernel` sits in the depth pipeline, which does use capture. They are latent rather than
observed, and each needs its own verification; `ParamBufferCache` is the fix to apply.

⚠️ **WebGL is 53.3 ms / 0.60x realtime** - capture does not apply there, and its per-node cost is
0.618 ms. Known-slow lane.

## 5.2.4 (2026-08-31)

### Fixed

- 🔴 **A REVERSED slice - `x[..., ::-1]` - produced an all-zeros buffer on every backend.**
  `SliceOperator.Execute` clamped `ends` into `[0, dim]` regardless of the step's sign. ONNX clamps it into
  `[-1, dim-1]` when the step is negative, because a reversed slice legitimately ends one BEFORE index 0 -
  which is exactly what the `INT64_MIN` sentinel that torch emits for `::-1` means. Floored at 0, both copy
  loops ran `for (i = start; i < end; i += step)` with `start=2, end=0, step=-1`: zero iterations, output
  buffer never written, no exception.
  ⚠️ **What made it invisible for so long: the SHAPE was right.** `GraphCompiler` and the shape interpreter
  both handled negative steps correctly already, so the output tensor had exactly the dimensions ONNX
  specifies and was full of zeros. Every downstream shape check passed and the model simply returned a
  wrong number. Found by running Silero VAD against onnxruntime - its `adaptive_normalization` reverses a
  `[1,1,3]` axis twice, and the detector answered with a confident, plausible, wrong probability.
  `InferOutputShapes`' opset<10 attribute path had the same forward-only formula and is fixed to match.
  Gated by `MLTestBase.SliceReverseTests` - 9 cases (6 reversed, 3 forward), all six backends, referenced
  against onnxruntime.

### Added

- **Silero VAD runs on our engine, and is gated against onnxruntime.** 4 s of real speech, 125 frames of
  512 samples, state threaded frame to frame: max |d| vs onnxruntime **3.3e-8** on `prob`, **1.1e-6** on
  the LSTM state. The model is stateful in the way that is easiest to get silently wrong - `h`/`c` arrive
  as graph INPUTS and the updated state comes back out every frame - so `MLTestBase.SileroVadTests` also
  asserts the run is FAR from a frozen-state negative control that is carried in the fixture. Without that
  second assertion an engine caching those inputs would still pass wherever the two happened to agree; the
  measured gap between threaded and frozen is 0.978.
- **`VoiceActivityDetector` and `SileroVad`** (`Pipelines/VoiceActivityDetection.cs`): streaming
  endpointing that turns microphone samples into finished utterances. Accepts any chunk size and reframes
  to the model's fixed 512 internally, because a microphone does not hand over 512-sample buffers and RTP
  hands over 320. The state machine follows silero-vad's own `VADIterator`, including the negative
  threshold - the hysteresis gap is what stops a probability hovering at 0.5 opening and closing the
  segment on alternating frames. Defaults are the ones `RoseEars` runs on the robot (0.5 threshold, 500 ms
  min-silence, 250 ms min-speech, 20 s max-speech), chosen for a child mid-thought rather than a dictation
  app. Gated against **sherpa-onnx** - a separate C++ implementation of the same endpointing - because this
  is a port, so the claim under test is "same behaviour", and a reference transcribed by hand from the same
  upstream source would only prove it was read the same way twice.

### Performance - the LSTM recurrence moved onto the accelerator

`LSTMOperator` computed on the HOST: it read X, `initial_h` and `initial_c` back, ran the recurrence in
C#, and uploaded Y/Y_h/Y_c. That is what made LSTM correct on six backends in 5.2.3, and it is fine on
CUDA/OpenCL where a readback is a synchronous memcpy. In a browser every one of those is a `mapAsync` that
flushes the command encoder and WAITS - a pipeline barrier, not a transfer.

`Kernels/RecurrentKernels` runs it on the GPU instead, and the executor's readback skip-set was sharpened
to match (below). MEASURED per frame (`Vad_Benchmark_FrameRate`, 60 warmed frames, timing only
`ProcessFrameAsync`; a frame of audio is 32 ms):

| backend | 5.2.3 | GPU recurrence | + skip-set |
|---|---|---|---|
| WebGPU | 177.9 ms | 170.1 ms | **126.7 ms** |
| WebGL | 85.6 ms | 71.8 ms | **65.6 ms** |
| Wasm | 191.8 ms | 157.0 ms | **168.0 ms** |
| OpenCL (desktop) | 4.99 ms mean / **47.4 ms p99** | **4.25 ms mean / 7.78 ms p99** | - |

The desktop p99 collapse matters more than the mean: a 47 ms spike against a 32 ms budget is a frame you
cannot catch up from. WebGPU per-frame readbacks went 16 -> 10 and its readback time 103.5 -> 64.4 ms.

⚠️ **Still 0.25x realtime on WebGPU, so the browser VAD does not yet keep up with a live microphone.** The
remaining ten readbacks all trace to `Concat`, which is in the requires-value list and so pins a readback
on every input - but all of Concat's inputs are DATA, so this needs a TRANSITIVE analysis (a tensor needs a
host value only if something downstream truly reads one; Concat propagates that need rather than creating
it) rather than another per-position entry. That is the next lever.

⚠️ `SessionGraphCapture` is NOT the answer here and was tried and reverted: it left WebGPU finding 0
utterances and crashed CUDA with an access violation. `TryCaptureAsync` runs the graph six times to
discover patch points, and Silero's `h`/`c` are genuine per-frame state rather than a position-addressed KV
cache, so they do not survive the probing - the hazard CLAUDE.md documents for per-step stateful caches.

Two defects in the new kernel were caught only by a browser backend, and both produced correct results on
CUDA and OpenCL first:
- A placeholder view for the optional B/P inputs was sliced from the state buffer the kernel already binds
  - storage-buffer aliasing, which WebGPU rejects outright.
- Writing Y as a third kernel output produced ZEROS on WebGL while Y_h stayed correct. Y is now a native
  GPU-to-GPU copy of the new hidden state, and the kernel writes two buffers.

GRU and RNN still take the host path. They are correct, not yet fast; Silero needs only LSTM, which is
where the readbacks were.

### Changed - the readback skip-set is per INPUT POSITION, not per op

`ReadbackRequiresValueConsumers` forced a mid-graph readback for any tensor feeding a listed op. That is
too coarse for ops taking a data tensor plus a small parameter tensor: `Squeeze(data, axes)` needs a host
value for AXES and never looks at DATA, but listing `Squeeze` pinned a readback on whatever fed input 0.
MEASURED on Silero VAD, six of sixteen per-frame readbacks were both LSTM nodes' three outputs, promoted
solely because a `Squeeze` consumed them.

`ReadbackValueNeedingInputs` now names the positions that actually need a value, and every entry was
verified by READING our operator source rather than the ONNX spec: `Squeeze`, `Unsqueeze` and `Reshape`
(`{1}` - each `Execute` does nothing but a GPU-to-GPU copy of input 0), and `Slice` (`{1,2,3,4}`; its
input-0 value feeds only an optional small-tensor CPU path that falls through correctly without one). An op
absent from the map keeps the old all-inputs behaviour, so the change is additive.

`LSTM` is also now marked value-free, which is true ONLY because of the kernel above - this entry would
have been wrong before it. It remains correct on the `layout=1` host fallback, because that path reads its
tensors directly through `OperatorInputReader` rather than through `runtimeConstants`. GRU and RNN are
deliberately excluded while they remain host-side.

### Tooling

- `tools/ort_node_reference.py` - per-node onnxruntime values for **any** model, driven by the runonnx
  fixture format. The existing `zipvoice/ort_intermediates.py` did this only for the ZipVoice encoder.
- `tools/vad-oracle` - segment boundaries from sherpa-onnx. Deliberately does not reference
  SpawnDev.ILGPU.ML, so it shares no code with what it grades and can be built during a PMT sweep.
- `tools/zipvoice/first_divergence.py` now prefers a tensor's `[interp]` value over its `[dump]` line.
  Shape-lane nodes print BOTH, and the `[dump]` line reads a stale GPU buffer that is usually all zeros -
  which reported a 100% divergence on a node that was entirely correct and cost a full false lead. Both ORT
  printers now emit 6 SIGNIFICANT digits rather than 6 decimal places, so a mean of 4.478e-05 stops
  rendering as `0.000045` and reading as a 0.5% mismatch.

## 5.2.3 (2026-08-30)

### Fixed

- 🔴 **`AudioPreprocessor.Resample` had no anti-aliasing filter.** It was bare linear interpolation,
  carrying a comment conceding "for production quality, consider using a proper sinc resampler". Linear
  interpolation does not band-limit, so decimating 48 kHz microphone audio to the 16 kHz Whisper wants
  folded everything from 8-24 kHz back on top of the speech - and sibilants and fricatives live exactly
  there. MEASURED on the old code: a 10 kHz tone resampled 48k -> 16k survived at **full amplitude**
  (0.500 of a 0.500 source) as **6000 Hz**, squarely inside the band the mel spectrogram reads. Whisper
  answered microphone audio with fluent, confident, entirely unrelated text.
  Now a windowed-sinc (Blackman, 8 lobes) kernel whose cutoff is the decimation ratio, normalised per
  output sample so partial windows at the edges do not step the gain.
  ⚠️ **Why no test caught it, and it is not the obvious reason:** a test DID exercise this method.
  `AudioPreprocessor_Resample_Frequency` called `Resample(samples, 44100, 16000)` and asserted the output
  LENGTH (within one sample) and that values sit in [-1.1, 1.1]. Aliasing violates neither. Its input was
  a 440 Hz tone, far below the 8 kHz destination Nyquist, so there was nothing in it to alias - the test
  ran the real conversion and COULD NOT FAIL. Having a test for a function is not coverage of what the
  function must get right. Gated now by `MLTestBase.ResamplerTests` (5 tests, all six backends), whose key assertion is
  that a 10 kHz tone must be REMOVED by a 48k -> 16k conversion, not aliased down - it fails loudly on the
  old implementation. A passband test guards the opposite error.
- **Microphone capture no longer drops audio under load.** `MediaStreamTrackProcessor` was created with the
  default queue depth, so anything stalling the single WASM thread - a large model download, a long GPU
  compile - made the browser silently drop frames. MEASURED: 7.2 s captured over 9 s of wall time (80%)
  while a 231 MB download was in flight, against 100% with none. Now takes a `maxBufferedFrames` (default
  3000), which restored capture to **9.0 s over 9 s**.
- **`/whisper` now passes the `decoder_with_past` session.** It was the only consumer that did not - and
  `AiSpeechEngine` had carried a comment explaining why it mattered the whole time. Without it every decode
  step re-feeds the entire token prefix and recomputes every previous position's K/V, which is quadratic.
  Absence costs speed, not correctness, so a repo lacking the file still works. Gated by
  `Pipeline_Whisper_KVCacheDecode_MatchesFullDecode`, which runs the same audio through both decoders and
  requires byte-identical transcripts - the cached path is a genuinely different code path
  (`DecodeWithKVCacheAsync`), so speed is the only thing allowed to differ.
- **Microphone capture no longer resamples every chunk.** Chunks arrive about every 10 ms, and resampling
  each one independently gives a windowed kernel no signal either side of a chunk boundary, stitching a
  discontinuity into the audio 100 times a second. `StartMicrophoneAsync` now defaults to delivering the
  device's NATIVE rate (`targetSampleRate: 0`), reported through `OnAudioReady`; `/whisper` passes that
  rate to `TranscribeAsync`, which converts the finished recording once.

### Added

- **Microphone capture actually works.** `MediaStreamCapture.OnAudioReady` was DECLARED and never raised -
  the class advertised microphone support while its only capture call was
  `GetUserMedia(video: true, audio: false)`, and the `/whisper` page's Start Recording button was
  `=> Task.CompletedTask`. Both compiled; neither did anything. `StartMicrophoneAsync(targetSampleRate)`
  now opens the microphone through `MediaStreamTrackProcessor` and delivers MONO float32 chunks at the
  requested rate (16 kHz by default - what Whisper expects), so a speech model can consume them directly.
  Adds `StopMicrophone()`, `IsCapturingAudio`, and an `OnAudioError` channel plus `LastAudioError`, because
  a capture that dies silently is indistinguishable from a quiet room.
- **`MediaInterop.FromAudioDataAsync(AudioData, targetSampleRate)`** - the extraction half, sitting next to
  the existing `FromAudioBuffer`. Handles planar and interleaved layouts in f32 or s16, downmixes to mono,
  and resamples. An unrecognised format THROWS rather than returning silence. Gated by
  `MLTestBase.MicrophoneCaptureTests` (5 tests, green on WebGPU + WebGL + Wasm; the desktop lanes report a
  visible Skip since `AudioData` is browser-only), which asserts invariants a broken conversion would
  violate - a channel average, an interleave stride, the s16 scale factor, and a DC level that must survive
  a 48 kHz -> 16 kHz resample.
- **`tools/drive-mic-capture.cs`** - a browser gate for the live capture path, using Chrome's fake audio
  device. It asserts on the page's elapsed counter, which is derived from the COUNT OF SAMPLES RECEIVED,
  so "4.0s" is proof that four seconds of audio actually traversed
  getUserMedia -> MediaStreamTrackProcessor -> AudioData -> OnAudioReady. Verified: 64,000 samples at
  16 kHz in 4 s of wall time - a ratio that also confirms the 48 kHz -> 16 kHz resample runs live.

### Changed

- **`/whisper` opens the microphone BEFORE loading the model**, with the ~231 MB weight download running in
  parallel and awaited at Stop. Making someone wait on a download before they can start talking - and
  dropping whatever they said during it - was the wrong order.
- **`/whisper`'s in-page how-to no longer teaches the obsolete `ModelHub.LoadAsync`.** The code below it had
  already moved to `CreateFromHuggingFaceAsync`; the sample rendered in the UI had not, so it kept teaching
  the superseded API to every reader who never sees a compiler warning.

- **`ModelHub` is no longer the way to deliver model WEIGHTS.** It predates lazy-hash (this file
  2026-03-19; `HubModelStream` 2026-06-02), and its `LoadAsync` shape returns the whole model as a `byte[]`
  - in the browser, onto the single-threaded WASM heap - and re-downloads whenever the OPFS entry is
  absent. `LoadAsync`, `LoadFromUrlAsync`, `LoadMultipleAsync`, `OpenStreamAsync` and
  `OpenStreamFromUrlAsync` are now `[Obsolete]` for weights, pointing at `HubModelStream.OpenAsync`, which
  adds the file as a LAZY-HASH torrent: streamable with RANDOM ACCESS, cached to OPFS by piece, resumed and
  restored on reload with zero re-download, and seeded to peers. Reaching for the old path is now a compiler
  warning rather than a habit.
- **`InferenceSession.CreateFromHuggingFaceAsync` prefers lazy-hash**, given the new optional `webTorrent`
  and `http` arguments. Without them it falls back to the old `ModelHub` path, which is kept working and
  documented as a fallback rather than an equal. A pinned `revision` still takes the old path - the hub web
  seed serves the default revision - and now SAYS so instead of silently downgrading.
- ⚠️ Nothing was removed. `KnownModels`/`KnownFiles`, cache administration and the HuggingFace API remain on
  `ModelHub`, which is what it is actually good at.

### Added

- `ModelHub.LoadSmallFileAsync` - the supported path for a tokenizer, config or vocabulary, where a `byte[]`
  is the right shape and a torrent would be pure overhead. The "bulk bytes stay off the managed heap" rule
  is about WEIGHTS; this makes that distinction visible at the call site instead of lumping both into
  `LoadAsync`.

## 5.2.2 (2026-08-30)

### Fixed

- **The OPFS model cache could not download from a WORKER.** `ModelCache.DownloadWithProgressAsync` fetched
  via `_js.Get<Window>("window").Fetch(url)`, and there IS no `window` in a worker - the global scope is a
  `WorkerGlobalScope` - so it threw a bare `NullReferenceException` with nothing naming the cause. A worker
  is precisely where a model SHOULD be loaded (SpawnDev.AI runs its accelerator and model registry in a
  shared worker), so the hub's streaming cache was unusable from the scope that needs it most. It now
  fetches through `SpawnJSRuntime.Fetch`, which calls `fetch` on whatever the global scope is and therefore
  works in window, dedicated worker, shared worker and service worker alike. The `navigator.storage` half
  was already scope-agnostic - only the download was broken. Found by SpawnDev.AI's new browser speech tests,
  which load Whisper from inside the worker.

## 5.2.1 (2026-08-30)

### Fixed

- **`DequantizeLinear` read out of bounds for every real quantized model.** It computed
  `y = (x - zero_point) * scale` with the raw `Sub`/`Mul` kernels, which index BOTH operands by the
  dispatch index - but ONNX scale/zero_point are per-tensor (1 element) by default, so both kernels read
  `count-1` elements past the end. On CPU that asserts; on a GPU backend it is a SILENT out-of-bounds read
  feeding the model's weights. MEASURED on `Xenova/distilgpt2 decoder_with_past_model_quantized.onnx`:
  `Assertion Failed: X index out of bounds` in `ElementWiseKernels.Sub`. `QuantizeLinear`, the inverse op
  in the same file, had always broadcast correctly. Now fixed via the new
  `ElementWiseKernels.BroadcastSub` (`out[i] = a[i] - sub[i % C]`, the out-of-place mirror of
  `BroadcastMul`); `[i % C]` is the identity when `C == count`, so per-tensor, per-axis and element-wise
  scales all take one correct path. The quantized export now runs and predicts the SAME token as the fp32
  export. The pre-existing test could not have caught this: it passed scale and zero_point sized
  element-for-element with `x`, the one shape that stays in bounds. Three tests added for the shapes that
  ship.
  ⚠️ 5.2.0's headline native int8/uint8 weights are widened by exactly this operator, so any real quantized
  model with a per-tensor scale hit the out-of-bounds read on the shipped 5.2.0. The dtype coverage tests
  exercise `IntConvertKernels` directly rather than the operator, which is why they stayed green.
- **`MatMulInteger` read out of bounds for non-scalar zero points, and `AddBias` would only have fixed
  half of it.** Both the `a_zero_point` and `b_zero_point` branches fell back to the raw `Add`, which
  indexes both operands by the dispatch index - so an M-element per-row zero point was read `M*K` times and
  an N-element per-column one `K*N` times. ⚠️ Substituting `AddBias` is NOT the fix: it indexes
  `bias[i % C]`, which is per-COLUMN and correct for `b_zero_point` (B is `[K,N]`, element `i` is in column
  `i % N`) but WRONG for `a_zero_point` (A is `[M,K]`, element `i` is in row `i / K`) - it runs clean and
  silently computes the wrong product. Added `ElementWiseKernels.AddRowBias`
  (`data[i] += bias[i / rowLength]`) for the row form, kept `AddBias` for the column form, and anything
  that is neither scalar nor the expected length now throws instead of reading past the buffer. New CPU-
  reference tests cover per-tensor, per-row+per-column, and a square case where the row/column mix-up stays
  in bounds so only the VALUES differ.
- **`Sum` and `Mean` read out of bounds for a broadcasting input.** Both add each variadic input using the
  OUTPUT's element count, but ONNX Sum/Mean broadcast, so a smaller input is legal. Scalars (the case that
  occurs) now broadcast correctly via `AddBias`; any other mismatch throws rather than reading past the end
  - on a GPU backend that read is a silent wrong answer, not a crash. General multidirectional broadcasting
  across variadic inputs remains unimplemented and is now refused explicitly.
- **`QuantizedKVCache` was guessing every model's KV geometry.** `GraphExecutor` built its shape dictionary
  only from WEIGHTS, but `past_key_values.*` are graph INPUTS - so `KVCachePoint.Shape` was null for every
  model that has ever run, and the cache fell through to a hardcoded `12 heads x 64`. That is exactly right
  for the GPT-2 family, so it never surfaced. MEASURED 2026-08-30 on whisper-tiny (6 heads): the cache sized
  its packed buffers for 768 while the executor supplied the true 384-element vector, and TurboQuant's
  `ComputeNorms` read 384 floats past the end of the buffer. The shape dictionary is now seeded from
  `CompiledGraph.InputShapes`, and the 12x64 fallback is DELETED - sizing a cache on a guess is not
  recoverable, so it throws and the caller disables the cache instead of quantizing into a wrong buffer.
- **`KVCacheAnalyzer` mistook cross-attention for the autoregressive cache.** Encoder-decoder models
  (Whisper, T5, BART) qualify KV names by attention block. `past_key_values.0.decoder.key` and
  `past_key_values.0.encoder.key` both parsed to the same `(layer, isKey)` slot, so the encoder entry -
  second in the input list - silently overwrote the decoder one, and the analyzer paired ENCODER past
  against DECODER present while still reporting a healthy cache. Cross-attention KV is constant for the
  whole generation and has no `present.*` counterpart; those entries are now identified and excluded.
  ⚠️ `HasKVCache` is true both before and after this fix - the assertion that catches it is the paired
  input NAME, which the new `KVCacheAnalyzer_*` tests check.
- **The GPU causal-mask generator added in 5.2.0 had never once fired.** It was gated `shape.Length == 2`,
  but a decoder's mask ships as `[1,1,1024,1024]` - MEASURED: `GENERATED` logged ZERO times across a full
  distilgpt2 load, so every such mask was still expanded BOOL->float32 (1 MiB becoming 4 MiB) and host
  copied, tripping `BrowserBufferPolicy.StrictHostCopyMaxBytes` on the browser backends. Leading singleton
  (broadcast) axes are now collapsed before the check. distilgpt2 makes NO non-scalar host copy on a
  streaming load, and byte[]-loaded vs stream-loaded logits are bit-identical (0 of 251,285 elements
  differ). Note the mask is a Constant NODE ATTRIBUTE, not an initializer - that, not a parser gap, is why
  it has no raw_data stream offset; all 76 of the model's real initializers stream.

### Added

- `ElementWiseKernels.BroadcastSub(a, sub, output, totalElements, C)` - broadcast subtract, the
  out-of-place counterpart to `AddBias` and mirror of `BroadcastMul`.
- `ElementWiseKernels.AddRowBias(data, bias, totalElements, rowLength)` - per-ROW broadcast add
  (`data[i] += bias[i / rowLength]`), the row-wise counterpart to the per-column `AddBias`.

## 5.2.0 (2026-08-30)

**Low-precision data stays low-precision.** Weights in bf16, FP8 or quantized int8/uint8 now live in GPU
memory in their OWN type and are converted per element in the shader at the moment of use - they are no
longer upcast to fp32 on load. Expanding on load costs 2x the memory for bf16 and 4x for FP8 and int8,
which is precisely the memory a constrained device does not have and the reason those formats exist.

The kernels could already do this (`MatMulLowPWeight<T>` has been generic over Half/BFloat16/Float8E* since
PrecisionConvert shipped) and ILGPU already carried the types. The LOADER was the missing middle - it was
hard-coded to `Half`, so nothing else had a route into GPU memory in its native type.

### Added

- `BufferPool.AllocateLowPWeightFromStreamAsync<T>` - streams a weight into a native-typed GPU buffer with
  NO conversion (the ONNX raw_data layout IS the ILGPU type's layout) and returns a low-p `Tensor`. Refuses
  a mismatched dtype rather than converting, because a silent cast here is the thing it exists to avoid.
- `TensorDataType.Int8` / `UInt8` + `IntConvertKernels`: quantized weights stored at a quarter of the fp32
  bytes; `DequantizeLinear` widens at use into a transient temp, leaving scale/zero-point broadcasting
  unchanged.
- FNUZ FP8 (`FLOAT8E4M3FNUZ` 18, `FLOAT8E5M2FNUZ` 20) via a dedicated decoder. These are NOT the OCP
  formats: exponent bias is one higher, there are no infinities, and 0x80 is the only NaN - the same byte
  means different numbers, so aliasing them onto the OCP types would have mis-decoded every weight.
- `MaskKernels` - a causal mask is a pure function of its shape, so it is generated on the GPU instead of
  uploaded. Every element is verified triangular first; anything else falls through untouched.
- `ModelCache.OpenCachedStreamAsync` / `ModelHub.OpenStreamAsync` - the OPFS cache served as a seekable
  `IJSReadStream`, and `CreateFromHuggingFaceAsync` now prefers it, so a browser model load no longer puts
  the whole file on the managed heap.

### Fixed

- 🔴 **`ToFloatArray` silently returned an ALL-ZERO tensor** for any dtype missing from its size map: the
  size defaulted to 4 bytes, raw_data then looked short, the decode was skipped, and every later branch
  missed. A weight became zeros and the model produced garbage with nothing logged. Now throws.
- 🔴 **bf16 and FP8 raw_data were decoded as fp16** in the streaming loader's managed fallback, whose else
  arm treated anything-not-FLOAT32 as fp16. bf16 `0x3FC0` returned 1.9375 instead of 1.5.
- 🔴 **The OPFS model cache stored HTTP error bodies as models.** `fetch` does not throw on 404 - it
  resolves with `ok=false` and an error body, which was streamed, returned as the model AND CACHED, so the
  failure resurfaced later, elsewhere, and identically on every subsequent run.
- **Browser model downloads never actually streamed.** `ResponseHeadersRead` does nothing there without
  opting in to response streaming, so a 329 MB model was buffered whole - and a swallowed OOM was then
  retried by the fallback buffering it again.
- `AllocatePermanentChunked` did not chunk its non-float fallback (one whole-tensor copy).
- The documented `ModelHub` example named a repo/file pair that 404s; 18 of 27 `KnownModels` repos do not
  use `onnx/model.onnx`, which nothing said.
- 28 malformed-XML doc warnings (CS1570 now zero) - unescaped `&` and `<=` broke consumer IntelliSense.

### Testing

Every dtype the library CLAIMS is now verified exactly, on all six backends: 9 proto dtypes, 5 streaming
dtypes, the native low-p types, FNUZ against hand-derived spec values, and int8/uint8 over the full 8-bit
range. Before this, UINT8/INT8/INT32/INT64/BOOL/DOUBLE had no test anywhere. That coverage immediately
caught the bf16/FP8 mis-decode and the silent-zeros bug.

⚠️ Known: `TurboQuant_DistilGPT2_KVCacheCaptures` fails under the full sweep's memory pressure (8/8 in
isolation). It is a TEST still on the byte[] path, holding a 329 MB array. Converting it to streaming is
blocked on a proto-resident tensor the ONNX parser records no stream offset for - `streamThreshold` was
tested twice as the lever and REJECTED both times.

## 5.1.5 (2026-08-29)

No change to this library's own code. The version exists so the SpawnDev.Phonemizer 1.1.0 fixes reach
consumers: this package ProjectReferences it, so `pack` pins the version it was built against, and
without a bump here a consumer of SpawnDev.ILGPU.ML would keep resolving Phonemizer 1.0.0 transitively
however good the newer one is.

What that pulls in - the full list is in SpawnDev.Phonemizer/CHANGELOG.md:

- You can now TELL it how a word is said (`Define`), instead of letting letter-to-sound guess a name.
- Acronyms are spelled out rather than guessed at ("RSS", "FAQ", "GMT").
- Possessives resolve their stem, so a defined name survives "'s" - and "FAQ's" is no longer guessed as
  an obscenity.
- `PhonemeVocabulary` maps symbols to a model's token ids, which four of this repo's own tools were each
  doing by hand.
- Text normalization fixes: grouped numbers read as quantities not years, clock times, "St." as a street,
  units, `&`, `#`, arithmetic, and abbreviations that are also ordinary words needing their period.

## 5.1.4 (2026-08-28)

### FIX: the runtime Conv output-resize gave every DEPTHWISE conv a 1-channel output buffer

`GraphExecutor`'s runtime Conv output sizing - added so a dynamic upstream `Resize` cannot leave a conv's
compiled output shape stale - recomputed the channel axis as `GetWeightDims(w)[0]`. For a depthwise weight
that is NOT the output channel count: `[1,kH,kW,C]` in NHWC, `[C,1,kH,kW]` with `group==C` in NCHW, so
`w[0]` is 1. It therefore replaced a CORRECT compiled shape with a 1-channel one, and it fired on every
depthwise conv precisely BECAUSE it disagreed with the compiled shape.

- EfficientNetLite0 and BlazeFace failed on all six backends with
  `DepthwiseConv2D NHWC output buffer too small: output.Length=12544 but kernel will write 401408`.
- Now resolves `group` (including the TFLite `-1` sentinel) and takes `outC = inC` for a depthwise conv,
  matching `ConvOperator.InferOutputShapes`. Fixed in BOTH copies of the block.

### FIX: the bf16 KV conversion scratch corrupted WebGL decode when it grew

`GGUFDecodeKVCache`'s bf16 conversion scratch was per-layer and grow-only. Resizing it produced wrong
tokens on WebGL - decode diverged from full-recompute. Isolated by disabling each grow-only allocation
independently: pinning the PACK capacity changed nothing, pinning the SCRATCH fixed it. It is the one
`BFloat16` buffer a kernel reads directly, and reallocating it at a different length changes its backing
texture layout, so the copy into it mis-addresses.

- Allocated ONCE, at full size, shared by every layer - never resized.
- Uses LESS memory than before: the old scratch was per-layer, so at long context it converged on
  `nLayers` full-size buffers.
- The convert kernel's bounds guard also tested only the destination while indexing the source - an
  out-of-bounds read whenever the destination is longer, which is the normal state of a grow-only buffer.
  Now guards both.

### NEW: `HubModelStream.OpenWebSeedAsync` - seekable hub streaming without WebTorrent

Opens a seekable stream over the hub's `/hf` web seed using plain HTTP range requests: no magnet, no
torrent, no peers. `HttpRangeStream` is now public and reports `BytesFetched`, so a caller can verify that
a structure-only pass really did skip the weights (measured: 1,533,463 of 10,204,519 bytes = 15.0%).

### Dependencies

- `SpawnDev.SpawnJS` 2.1.8 -> **2.1.9** (the app root is no longer derived by matching the framework
  folder BY NAME, which broke when a published app renames it).
- New dependency `SpawnDev.Phonemizer` **1.0.0**, now published in its own right. It was already a
  `ProjectReference`, and packing without publishing it would have given every consumer NU1101 on restore.

## 5.1.2-local.12 (2026-08-19)

### FIX: `MaxTokens` default of 224 silently truncated long transcripts

`SpeechRecognitionPipeline.MaxTokens` defaulted to 224. Whisper's decoder holds `max_target_positions` 448
learned positional embeddings, so 224 was not the model's limit - it was an arbitrary bound that stopped
generation mid-sentence with no error and no signal. 30s of dense speech runs well past it.

- `MaxTokens` now defaults to **444** - the model's real ceiling (448 positions minus the 4-token
  `<|startoftranscript|><|en|><|transcribe|><|notimestamps|>` prompt).
- New `MaxTargetPositions` (default 448) is enforced in BOTH decode paths. That one is a correctness limit,
  not a preference: position N indexes a table with exactly that many rows, so running past it reads off the
  end. Raising `MaxTokens` therefore cannot walk off the embeddings.

Normal generation still ends at `<|endoftext|>` long before either bound; these only govern the worst case.
Verified unchanged on the Harvard-sentence fixture: 57 words, byte-identical transcript.

## 5.1.2-local.11 (2026-08-19)

### ADD: O(n) Whisper decode via the with-past decoder (KV cache)

`SpeechRecognitionPipeline` re-fed the WHOLE token sequence to the decoder on every step and threw away all
but the last position, recomputing every previous token's K/V each time. Besides being quadratic, it
materialised full-sequence logits (`[1, seq, 51865]` ~ 13 MB) on every single step.

New optional constructor parameter `decoderWithPastSession` (`decoder_with_past_model.onnx`). When supplied:

- **Prefill** runs the prompt once on the plain decoder, which emits `present.{L}.decoder.*` AND
  `present.{L}.encoder.*`.
- **Every later step** feeds ONE token to the with-past decoder together with
  `past_key_values.{L}.{decoder,encoder}.*`. Cross-attention K/V depend only on the encoder output, so they
  are computed once at prefill and passed through unchanged - that graph takes no `encoder_hidden_states`
  at all, which is exactly why the encoder entries must be carried across steps rather than recomputed.

Each step's output tensors become the next step's inputs **by reference** - GPU-resident throughout, no
readback and no host copy. Only the winning token index crosses the boundary, via `GpuArgMax`, same as
before. Per-step logits drop from ~13 MB to ~0.2 MB, so this is a memory win as well as a speed one.

Omitting the parameter keeps the previous behaviour exactly, so existing callers are unaffected.
`UsesKVCache` reports which path is active.

Measured (OpenCL, RTX 4070, Harvard-sentence fixture, ~70 tokens): 4400ms -> 3970ms end to end, with a
byte-identical transcript. The modest desktop gain is expected - there the single 30s encoder pass
dominates and the decode is a small slice. The quadratic decode is what made the browser/WebGPU run take
84s per utterance, which is the case this targets.

`tools/whisper-harness` loads `decoder_with_past_model.onnx` when present and prints `kvcache : ON/off`;
`WHISPER_NO_KVCACHE=1` forces the old path, so the same harness A/Bs both and a transcript diff between
them is a real regression signal.


## 5.1.2-local.10 (2026-08-18)

### FIX: attention fusion double-scaled Q when the pre-scale sat behind a Reshape (whisper)

`whisper-tiny` (the `onnx-community` export, which is what `ModelHub` serves) transcribed as one token
repeated forever - `"[ [ [ [ ..."` - on every backend. The transcript was perfect from the same model with
`ML_NO_ATTN_FUSION=1`, which located it in the fusion pass rather than the kernel or a backend.

`GraphOptimizer`'s self-attention fusion has to know whether the graph already applied `1/sqrt(head_dim)`;
if it decides not, the `FusedAttention` kernel applies its own default. That check looked exactly ONE node
back from the scores-MatMul's Q input for a scalar `Mul`. whisper scales Q on the flat `[B, S, H*D]` tensor
and only then reshapes and transposes it into `[B, H, S, D]`, so the MatMul's Q input is a `Reshape` and the
`Mul` is three data-movement nodes upstream. The pre-scale went unseen, `scale` stayed 0, and 0.125 was
applied twice: scores shrank 8x, the softmax over 1500 keys flattened toward uniform, every position
attended to everything equally, and the decoder had nothing to condition on.

The lookback now walks back through `Reshape`/`Transpose`/`Squeeze`/`Unsqueeze`/`Identity`/`Flatten` - a
scalar multiply commutes with all of them, so the pre-scale is just as real on the other side. This is the
third instance of this defect class (DepthAnythingV2's blank depth, the DAv3 pre-scaled-QK form).

Gated by `AttentionFusion_PreScaledQ_ThroughReshape_WhisperForm_FusedMatchesCpu_AllBackends`, which builds
whisper's exact shape plumbing (flat pre-scale → Reshape → Transpose → Reshape → scores MatMul), asserts the
fused node carries `scale=1.0`, and compares the executed fused graph against the CPU reference.

### FIX: NINE more operators were silently performing ADDITION on the GPU

`BroadcastHelper.BroadcastBinaryOp` declared `BroadcastOp gpuOp = BroadcastOp.Add`. It has three branches:
the both-inputs-constant branch evaluates the correct CPU lambda handed in at the call site, but the two GPU
branches dispatch `BroadcastBinaryOpND` with that enum. So any call site that omitted the selector computed
the right answer whenever its operands were constant-foldable and **added** whenever they were not.

`And`/`Or`/`Xor` were fixed in `local.1...local.9` as three individual symptoms. The default itself was left
in place, and these were still riding it:

`Min`, `Max`, `PRelu`, `Mod`, `BitwiseAnd`, `BitwiseOr`, `BitwiseXor`, `BitShift` (LEFT), `BitShift` (RIGHT).

**The default is now gone.** `gpuOp` is a required parameter, so omitting it is a compile error rather than
a wrong answer - which immediately surfaced six of the nine call sites that no one had thought to look at.
Each op gained a real broadcast kernel (`BroadcastMinOp`, `BroadcastMaxOp`, `BroadcastPReluOp`,
`BroadcastModOp`, `BroadcastBitwiseAndOp`/`OrOp`/`XorOp`, `BroadcastBitShiftLeftOp`/`RightOp`).

Gated by nine new `Broadcast_*_GpuPath` tests built on `VerifyBinaryOpGpuPath`, which supplies no
`ConstantValues` so the constant-fold branch cannot be taken. Every expected vector in them differs from
`a + b`, so a regression to the Add fallback fails the test instead of passing quietly. There had been **no**
broadcast coverage for any of the nine.

⚠️ **Consumer impact:** any graph using these ops with BROADCASTING operands that were not compile-time
constants produced sums. Same-shape operands are unaffected (`Min`/`Max` take a separate equal-count fast
path), and constant-folded operands were always correct.

### ADD: `GraphExecutor` tensor dump works on the browser backends

`DumpNodeOutputs` read tensors with the sync `CopyToCPU`, which throws on WebGPU/WebGL/Wasm - so the
diagnostic was unusable on exactly the backends where a suspected backend bug would live. Added an async
variant (`CopyToHostAsync`) used by the async execution path, plus `DumpMaxLines`/`ResetDumpBudget`: a
generative pipeline re-runs its decoder per token, and an op-type filter without a budget costs a readback
per matching node per token.


## 5.1.2-local.1 ... local.9 (2026-08-18)

### FIX: Whisper speech-to-text could not work at all - seven defects

Whisper was listed among the "validated" models, but the CPU preprocessing path threw on its own defaults
and the decoder produced an empty transcript. Validation had gone through the GPU `AudioKernels` path, and
the repo's own reference generator (`tools/gen_nlp_audio_references.py`) shared the code's wrong assumptions,
so `references/whisper-tiny/tone_mel.bin` was never real Whisper preprocessing. A reference that shares the
assumptions of the code under test cannot catch a wrong assumption.

1. **Radix-2 FFT called at a non-power-of-two length.** Whisper's `n_fft` is 400, so `(int)MathF.Log2(400)`
   truncated to 8 and the butterflies indexed 511 of a 400-element array - `ComputeLogMelSpectrogram` threw
   `IndexOutOfRangeException` on its own defaults. Now decimates in time while even and finishes with a
   direct DFT once odd (400 = 2^4 x 25). Note: zero-padding 400 to 512 is NOT a fix - it changes the bin
   spacing and hands the filterbank a spectrum Whisper was not trained on.
2. **Uncentred framing.** 30s at 16 kHz gave 2998 frames where the encoder input is fixed at `[1,80,3000]`.
   Whisper frames centred (`torch.stft(center: true)`, reflect-pad `n_fft/2` both ends) giving 3001, then
   drops the last. Added an opt-in `center` parameter to `ComputeSTFT`, default false so a plain STFT is
   unchanged.
3. **Wrong decoder control tokens.** `TRANSCRIBE` was 50360 (`<|startoflm|>`) and `NO_TIMESTAMPS` 50364 (a
   timestamp token); the real ids are 50359 and 50363, verified against the model's own `tokenizer.json`.
4. **HTK mel filterbank instead of librosa/slaney.** Whisper ships precomputed slaney filters
   (`librosa.filters.mel` defaults to `htk=False`). Added `GenerateMelFilterbankSlaney`: slaney scale,
   triangles evaluated on exact FFT bin frequencies rather than floor-rounded bin indices (at `n_fft=400`
   the bins are 40 Hz apart and rounding destroys the low bands), plus slaney area normalisation
   `2/(hz[m+2]-hz[m])`. An HTK filterbank does not throw - it just recognises nothing.
5. **`Tile` had no shape inference,** so its output buffer was allocated at the INPUT's size and `Execute`
   hit its own "no tiling needed" fast path: the tile silently never happened. Any graph building a causal
   mask with `Tile` got a broken mask. `GraphCompiler` now resolves a constant `repeats` and publishes
   `_resolved_repeats`; `Execute` recomputes the true shape at runtime and rents a correct buffer when the
   statically-sized one is too small. The old "copy the flat buffer N times" fast path is now gated on the
   repeat being on the outermost axis - it was silently wrong for any inner-axis tile.
6. **Broadcast binary ops sized their output from COMPILE-time shapes,** so in a dynamic graph
   `LessOrEqual([1,1,4,1],[1,1,1,4])` wrote into a `[1]` buffer. `BroadcastHelper.BroadcastBinaryOp` now
   recomputes the broadcast shape from the real input shapes.
7. **`And`/`Or`/`Xor` were missing from the `BroadcastOp` enum,** so all three fell through to the default
   and performed ADDITION on the GPU - the causal mask came back holding 1s and 2s instead of 0s and 1s. It
   only bit once the operands stopped being CPU-resolvable, so short sequences used the correct CPU lambda
   and long ones did not: transcripts started perfectly and then degenerated into a repeating loop. Only
   the three symptoms were fixed here; the defaulted selector that caused them survived to `local.10`.

Result: `tools/whisper-harness` transcribes the Harvard-sentence fixture token-for-token identically to ONNX
Runtime, `causality drift 0.00`.

### ADD: oracles and diagnostics that made the above findable

- `tools/stft-oracle/` compiles the real source and compares it against an independent naive O(n^2) DFT that
  shares no code with it. 12/12 across 400/512/64/401/375/202. For a numeric routine, crash-free is not the
  bar; an oracle sharing no code is.
- `tools/whisper-harness/` project-references the real library and runs on CUDA/OpenCL, collapsing a
  multi-minute human-in-the-loop browser cycle into a ~2 second desktop command. It asserts position-0 logit
  invariance, which is what exposed defect 7 as a causality failure rather than "bad audio".
- `GraphExecutor.DumpTensorsMatching` / `ML_DUMP_TENSORS=<substr>` prints shape/min/max/mean/head for every
  matching node output as the graph runs. A wrong VALUE mid-graph is otherwise invisible: the run completes,
  every shape is right, only the answer is wrong.
- `ML_NO_ATTN_FUSION=1` bisects fusion-pass defects away from kernels and backends in one run.

### KNOWN LIMITATION

`SpeechRecognitionPipeline`'s decode loop re-feeds the whole token sequence every step - there is no KV
cache - so decode cost is quadratic. The repo already ships a `KVCache` with a Whisper config; wiring it in
is the fix.


## 4.0.0-preview.16 (2026-07-16)

### FIX: LFM2 broken output - three defects around the conv-state shift register

LFM2 emitted token soup in the browser while CUDA looked fine, and returned a DIFFERENT answer to the same
question asked twice **on every backend**. One theme runs through all of it: `ShortConvStateCache` is a
per-step SHIFT REGISTER, while every decode fast path was written assuming the KV cache's semantics.
`GGUFDecodeKVCache` writes row `pastLen` - position-addressed, idempotent, safe to re-run or jump the cursor
into. The conv state is none of those: it holds the history for exactly ONE cursor and advances on every call.
Defects 1-2 are WebGPU-only (decode capture is); defect 3 hits every backend. None can affect qwen/gemma (no
conv state), which is why every existing gate stayed green while the demo was broken.

**1. `ShortConvStateCache` ping-pong swap vs a frozen replay plan (WebGPU).** The cache swapped its state
buffers each step (`(Active, Alt) = (Alt, Active)`). `WebGPUDecodeCapture` records ONE command plan and
re-executes it per token, patching only values affine in the decode cursor - the C# never runs again, so the
swap happened once (at capture) and never after: every replay read the same stale buffer and the conv history
FROZE at the capture step. Fix: fixed `Active`/`Scratch` bindings - stage the update into `Scratch`, commit
back into the SAME `Active` (still never an in-place overlapping copy). Do not reintroduce a swap.

**2. Capture's probe steps advanced the shift register (WebGPU).** `TryCaptureAsync` runs the decode graph six
times (warm/probe/capture at P0, then again at P0+1) to discover its patch points. The KV cache is idempotent
under that; the conv state advanced six times with a throwaway token, so replay began from a corrupted history
(fluent but WRONG text). Fix: `CreateSnapshot()`/`RestoreSnapshot()` around the probes, so capture's net effect
is exactly the one real step it reports. The restores are issued OUTSIDE the recording window - a restore made
while the plan is recording gets baked INTO the plan and pins the state forever (output collapses to
"the the the the").

**3. KV-prefix reuse fed the conv layers the wrong cursor's history (ALL BACKENDS).**
`GgufGenerator.EnablePrefixCache` is true BY DEFAULT (the demo runs it) and reuses the longest common token
prefix P, jumps the cursor to P and prefills only the suffix - bit-identical for K/V, invalid for shortconv
unless P is exactly the position the state describes. Measured: the same prompt twice, greedy, gave different
answers on CUDA/WebGPU/CPU and multilingual garbage on WebGL. It fires on a new conversation without a reload
(the system-prompt prefix still matches), an edited system prompt, or a re-ask; P matches only in the plain
append-only case, which is why single-turn testing missed it. Fix: `ShortConvStateCache.StatePos` records the
cursor the state describes and `GgufGenerator.ConvStateAllowsReuse` vetoes reuse (full prefill, which rebuilds
the state) unless `P == StatePos`. Only conv-state models pay it; qwen/gemma keep full reuse.

**Also (hardening - did NOT fix any known symptom).** `ShortConvStateCache.Reset()` DISPOSED its GPU buffers
from a sync path (`ResetGGUFDecode`, which runs at the start of every full prefill) where a previous
generation's dispatch may still reference them - the "never dispose before flush" / Wasm SharedArrayBuffer
hazard this project documents. Reset now zeroes and KEEPS the allocations (what `ResetGGUFDecode`'s contract
already promised, and cheaper); `Ensure` rebuilds on a geometry change; `Dispose` no longer delegates to
`Reset` (which would have leaked every layer buffer once Reset stopped freeing).

**New gates** - the old ones *could not fail*. The E2E oracle was `Contains("Paris")` on a short greedy answer,
and a broken decode emits the strong factual association BEFORE it degenerates; the trigram coherence gate
required >=24 words while the only prompt asked for "one short sentence", so it NEVER executed; both are
`Category=HeavyModel` = excluded from the default sweep; the capture identity gate covered only qwen (no conv
state) and its sampled/page-config run was a PERF benchmark whose text was discarded; and no ShortConv kernel
test with a CPU oracle existed at all.
- `GGUF_WebGPU_DecodeCapture_LongContext_Lfm2` - captured-vs-direct char-exact identity on the ShortConv arch.
- `MLTestBase.ShortConvTests` - CPU-oracle kernel tests at real LFM2 dims (H=2048, L=3), the decode state path,
  and decode-vs-full-recompute on a tiny synthetic LFM2 hybrid. All backends, seconds, no download.
- `MLTestBase.Lfm2TrajectoryTests` - per-node cross-backend RMS golden (96-token prefill, CUDA-captured) that
  names the FIRST divergent node, plus `Lfm2_PrefixCacheReuse_SamePromptTwice_IsIdentical` and a
  `Qwen25_...` control (no conv state) that discriminates a conv defect from a backend-wide one.
- The new-arch E2E coherence gate now actually runs (open-ended second generation) + a stopword-rate check, and
  its docstring no longer claims that a pass there proves the arch.

**Verified** (by driving the real path, not inferring it): LFM2 captured-vs-direct identity green on WebGPU
(200 tokens, char-exact); same-prompt-twice green on CUDA + WebGPU + OpenCL; qwen2.5 0.5B/1.5B identity gates
unchanged; ShortConv CPU-oracle 26/26 all backends; and the SpawnDev.AI demo answers coherently in Chrome on
hardware WebGPU.

**KNOWN OPEN - WebGL + LFM2.** On WebGL, LFM2 still returns a different answer to the same prompt twice even
with a full prefill, and its first answer already diverges from CUDA's. This is NOT a lane flake: the qwen2.5
control (no conv state) PASSES on WebGL, so the backend is deterministic and the defect is conv-state-specific
there. Pre-existing (it failed the same way before these fixes). WebGL is the lowest-priority backend by
standing rule and the demo runs WebGPU, so it does not gate this release - but it is real and unfixed. Leading
suspect: `ShortConvKernel.Forward`/`ForwardWithState` allocate a FRESH params buffer on every call and retain
it until Dispose (~480 buffers per 48-token generation at LFM2's 10 conv layers) - on WebGL every buffer is a
texture, and the values are identical every step, so the churn is pure waste regardless.
Separately, the CPU lane cannot run these 1.2B gates at all (subprocess dies; ~12s/token blows PMT's console
cap) - a lane impracticality, not a correctness result.

## 4.0.0-preview.15 (2026-07-15)

### 🐛 FIX: LFM2 (add_bos_token models) degenerate chat output - missing BOS on the ChatML path

The ChatML prompt builder (`ChatTemplates.BuildChatMLPromptTokens`) never prepended a BOS token - correct
for qwen2.5/qwen3/smollm2 (BOS-less ChatML, `add_bos_token=false`), but WRONG for **LFM2**, which declares
`tokenizer.ggml.add_bos_token=true` with its own BOS `<|startoftext|>` (id 1). Dropping the BOS put LFM2 off
its training distribution: it stayed coherent for a token or two, then collapsed into fragmented garbage
("Ch: A chicken is a domesticated definition of a chicken, but not a bird # A, to the answer:"). The factual
`Contains("Paris")` test oracle missed it (a strong association survives a mild prompt error).

Fix: `ChatTemplates.BuildChatPrompt` now honors the GGUF's own `tokenizer.ggml.add_bos_token` on the ChatML
path - prepends `tok.BosId` when the model declares it, leaves BOS-less ChatML models unchanged. Verified:
LFM2 now answers coherently ("A chicken is a domesticated bird of the genus *Gallus*, family Galliformes...").
The new-arch LLM test now includes a **trigram-diversity coherence gate** (not just a keyword check) so a
future BOS/decode regression fails loudly. Also: the GGUF text-gen console (`Examples/04`) now dogfoods
`ChatTemplates.BuildChatPrompt` (per-arch dispatch) instead of hardcoding the gemma4 template, so it can
drive any model's real chat prompt.

## 4.0.0-preview.14 (2026-07-15)

### 🚀 Three new GGUF LLM architectures: qwen3, LFM2, qwen3.5 (Qwen3-Next)

- **qwen3** — standard transformer arch (adds the `useRMSNorm` path). Verified against the 14B on desktop.
- **LFM2** — ShortConv hybrid + a conv-state cache for O(1) KV-decode (short-conv history carried across
  decode-step boundaries). Token-identical full-recompute-prefill vs KV-decode on CUDA/OpenCL.
- **qwen3.5 (Qwen3-Next, GGUF arch `qwen35`)** — Gated DeltaNet linear-attention (24 layers) + gated
  full-attention (8 layers). The C# `GatedDeltaNet` op is **bit-exact to an independent numpy reference**;
  the full model predicts " Paris" for "The capital of France is" with the residual stream bit-exact to
  numpy through the first four layers on CUDA. Implemented via three delta-rule fixes (k-head→v-head map
  `hv % num_k_heads` per `ggml_repeat`'s tile semantics; query pre-scaled by `1/sqrt(head_k_dim)`; `ssm_a`
  used directly since the GGUF tensor is already `-exp(A_log)`), the gated full-attention wiring
  (`attn_q` `[query|gate]` split + `× sigmoid(gate)`), and the qwen35 norm topology (`post_attention_norm`
  is the pre-FFN norm — qwen35 has no `ffn_norm` — not a gemma attn-output sandwich).

## 4.0.0-preview.13 (2026-07-12)

### 🚀 SD-Turbo VAE decode: full-res GPU-resident (removes the .NET-tiling copies) + GPU RGBA pack

The SD-Turbo WebGPU image-gen previously bounded the VAE-decode GPU peak by **tiling the up-blocks into the .NET managed heap** (`TiledFeatureMap` `float[][]`) with a per-tile upload→compute→readback→writeback treadmill. That **OOM'd the WASM managed heap on a single 512² generation** AND **starved the GPU** on the readbacks (WebGPU rode ~30% GPU-util vs ~80-100% on CUDA for the same code). Measured root cause: the buffer pool **HOARDED freed buffers to ~3.2 GiB** when the genuine working set was only ~896 MiB — the browser's per-process D3D12 budget was crossed by **pool bloat, not genuine need** (the GPU was never the limit).

Fix: VAE decode is now **full-res GPU-resident by default** (no .NET tiling), with **proactive buffer reclaim on browser backends** (bucket-trim + a low deferred-release backlog cap) so peak GPU residency tracks the working set — GPU-memory management, **zero managed-heap copies**. Verified on WebGPU: single-gen `SDTurbo_Generate_E2E` (which previously OOM'd) GREEN; 4-gen `SDTurbo_WebGPU_ImageGen_MultiGen` GREEN with the per-gen peak-TOTAL leak guard flat; CUDA gen bit-consistent (lumStd 114.6 vs the full-res reference). The exact seam-free tiled decode remains **opt-in** via `VaeTileGrid > 0`.

The final image is packed to RGBA by a **GPU kernel** (`ElementWiseKernels.NchwDenormToRgba`), replacing a GPU→.NET float readback (3·H·W floats) + a 262K-iteration **.NET pixel loop**. Proven **bit-identical (±1/channel)** to the old loop on all 8 backend variants (`NchwDenormToRgba_MatchesCpuPixelLoop`).

### 🧹 Per-token vocab readback removed from Whisper + GPT-2 greedy decode (Rule 4: no unnecessary copies)

Whisper (`AudioPipelines`) and GPT-2 greedy (`TextGenerationPipeline`) decode read the **entire ~50K-float vocab to the host every token** then argmaxed on the CPU. Greedy now selects **on the GPU** via `GpuArgMax` — reads back one index, tie-break lowest-index, **bit-exact vs the DistilGPT-2==ORT greedy reference** (`TextGen_ReadbackCache_MatchesReference`). GPT-2 sampling (which genuinely needs the host distribution) now **reuses one readback buffer** across tokens + a native `CopyFrom`, instead of a per-token GPU allocation + a `Scale` temp-dispatch.

### ⬆️ Dependencies
**SpawnDev.ILGPU 4.17.6** + **SpawnDev.SpawnJS 3.5.25** — heap-view **re-attach** replaces priming (a `memory.grow`-detached view is re-created on revive; `HeapView.UsePrimer` defaults false) + a cross-origin-`Window` `_in` `SecurityError` fix. Also retained: a `GraphExecutor` break-stranded-buffer reclaim for the **opt-in** tiled decode path (the earlier per-gen GPU-process leak fix, now off the default path). Carries preview.11's dispatch-elide default-on (~1.9x SD-Turbo WebGPU).

## 4.0.0-preview.12 (2026-07-11)

### 🐛 SD-Turbo WebGPU image-gen "external Instance reference no longer exists" crash FIXED (dependency: SpawnDev.ILGPU 4.17.5)

The live SD-Turbo WebGPU image-gen (`/v1/images/generations`) crashed with **"A valid external Instance reference no longer exists"** under real managed-heap pressure (a co-resident LLM worker + the elide path's transient `float[]` allocations). Root cause was in SpawnDev.ILGPU: the browser backends' zero-copy `CopyFrom` upload paths viewed the WASM heap through the unprimed `HeapView.GetHeapBuffer()`, so a `memory.grow` (triggered by managed allocation) could **detach** the heap view mid-upload. Fixed in **SpawnDev.ILGPU 4.17.5** (wrap via `HeapViewPtr`, which primes the heap) + **SpawnDev.SpawnJS 3.5.21** (prime once per grow-epoch, not per view — so hot upload loops don't pay a forced GC each). No ML code change; this is a dependency bump (ILGPU 4.17.4→4.17.5, SpawnJS 3.5.20→3.5.21). Carries all of preview.11 (dispatch-elide default-on, ~1.9x SD-Turbo).

## 4.0.0-preview.11 (2026-07-11)

### ⚡ Dispatch-elide ON by default — ~1.9x faster SD-Turbo WebGPU image-gen, bit-exact (Tuvok)

Dispatch-elide (`GraphExecutor.ShapeInterpElideDispatch` + `GraphCompiler.ShapeSubgraphFoldEnabled`) is now **ON by default** for all inference. It CPU-resolves the pure shape-math nodes (Shape/Gather/Concat/Unsqueeze/Slice/Cast/Div/…) and skips dispatching them to the GPU, removing the per-node orchestration that dominated the WebGPU wall time. SD-Turbo WebGPU image generation is **~1.9x faster** (measured 201s → 106s on an RTX 4070, 4719 fewer dispatches) with a **0.00% pixel-diff** vs the non-elided path — a pure orchestration no-op. Validated by the standard 6-backend PMT sweep (4070 passing) plus the bit-exact `SDTurbo_WebGPU_ElideAB` and `DA3Small_Pipeline_5D_ElideDispatch` guards.

Two CPU-shape-interpreter correctness fixes were required to make elide safe as a global default (both: the interpreter must match the GPU operator's exact semantics, because eliding makes the CPU-resolved value authoritative):

- **CLIP Range keystone** — `TryComputeShapeOnCpu`'s Slice did a raw `(int)` cast of ONNX's INT64_MAX "to-the-end" `ends` sentinel (`9.223372E+18`), overflowing to `int.MinValue` and collapsing the CLIP causal-mask seq-len Slice `[77,77][-1:INT64_MAX]` to EMPTY → `Squeeze`→`Cast`→`Range(limit=EMPTY)` threw under elide. Fixed with the saturating `SatFloatToInt` (the GPU `SliceOperator` already saturated it). Also closed the same-class `long→int` overflow in the opset<10 `InferOutputShapes` path.
- **MoveNet integer floordiv** — the interpreter's `Div` did float division where the GPU `DivOperator` truncates toward zero for integer inputs (`AllInputsAreInteger`). A TF `floordiv` in MoveNet's argmax→coordinate decode resolved to `21.4375` on the CPU vs `21` on the GPU → keypoint X-coord off ~0.4. Fixed by truncating integer `Div` in `TryComputeShapeOnCpu`. Regression guard: `MoveNet_ElideShapeInterp_ValidateDiag` (asserts the CPU interp matches the GPU for MoveNet).

New gated diagnostics (zero-cost when off): `GraphExecutor.LogEmptyShapeInterp`, `ImageGenerationPipeline.TextEncoder`, Examples/03 `TE_INTROSPECT` / `SDTURBO_ELIDE` / `SDTURBO_ELIDE_DIAG`. No public API change; elide can be turned off with `ShapeInterpElideDispatch = false`.

## 4.0.0-preview.10 (2026-07-07)

### 🐛 SD-Turbo WebGPU image-gen device loss ACTUALLY FIXED — it was a peak-resident-memory OOM, not the reclaim path (Tuvok)

The preview.9 reclaim fix was the WRONG target. Verified on the real 4070 this session: the demo's `reclaimFires=0` — the reclaim path never fires, so preview.9 did not fix the crash. The image gen still died deterministically at the VAE decoder's `up_blocks.3` (first 512×512 stage) with a WebGPU device loss (`reason=unknown`, no validation error).

- **Real root cause:** the full-resolution 512×512 VAE decode's **peak resident GPU memory** — the 256 MiB full-res `up_blocks.3` intermediates stacked on the resident SD-Turbo weights — crosses the browser GPU process's per-process D3D12 memory budget (below physical VRAM). A single allocation returns `E_OUTOFMEMORY` → device lost → `chrome://gpu`: *"The GPU process died due to out of memory"* (surfaced via Chrome's `exit_on_context_lost` workaround). This is why it was deterministic at `up_blocks.3`, independent of total headroom, and impossible to reproduce with a standalone probe (a fresh device never builds the peak). ~15 code hypotheses (grid, OOB, TDR, reclaim, disposal, workgroup-mismatch, HeapView, …) were empirically excluded first.
- **Fix:** `ImageGenerationPipeline.VaeTileGrid` (new; default `0` = auto → seam-free 2×2 tiled VAE decode when the output is ≥512 on a side; `-1` forces the full single-pass decode; the `VAE_TILE_EXACT` env var still overrides). The seam-free `ExactTiledVaeDecodeAsync` decoder already existed but was **env-var-gated only, and env vars are null in Blazor WASM** — so the browser always hit the full-res OOM path. Tiling the up-blocks bounds the GPU peak to one tile, so `up_blocks.3` never allocates the 256 MiB full-res intermediates. Verified end-to-end: the browser demo now generates a 512×512 SD-Turbo image on a memory-constrained machine.

## 4.0.0-preview.9 (2026-07-06)

### 🐛 SD-Turbo WebGPU image-gen regression FIXED — reclaim disposed a buffer still referenced by an un-submitted dispatch (Tuvok)

preview.8 regressed WebGPU SD-Turbo image generation on GPUs under memory pressure: generation died at the VAE decode with `[GE node-256 sync] A valid external Instance reference no longer exists` (equivalently `[Buffer] used in submit while destroyed`). Root-caused and fixed at the source; **both preview.8 wins (warm shape-readback cache + zero-copy weight load) are kept**.

- **Root cause:** under GPU memory pressure, `BufferPool.AllocateWithReclaim` disposes the pool's Returned-but-not-live bucketed buffers to free VRAM. It is *designed* to flush pending GPU work first (so a disposed buffer is not still referenced by a batched dispatch), but it flushed via `Accelerator.Synchronize()`, which **throws `NotSupportedException` on WebGPU/WebGL and is swallowed** — so the command encoder was never submitted, and the reclaim `destroy()`'d buffers still referenced by un-submitted dispatches → the next `Queue.Submit` failed. It only fires under real GPU pressure (a clean 12GB card fits SD-Turbo and never reclaims — `totalReclaims=0`), which is why it hit the live demo but not the test bench.
- **Fix:** `BufferPool.DisposeBucketedBuffers` now calls `Accelerator.Flush()` (submit the pending encoder — valid synchronously on every backend, a no-op on desktop) **before** disposing any bucketed buffer. WebGPU permits `destroy()` on a buffer once its work is in-flight (submitted), so the reclaim is now self-safe regardless of the caller.
- **Regression gate:** new WebGPU-only HeavyModel tests — `SDTurbo_WebGPU_ImageGen_MultiGen` (4 real generations, cold+warm) and `SDTurbo_WebGPU_ForcedReclaim_Probe` (forces the reclaim deterministically via `BufferPool.ForceReclaimEveryNRents` without needing an OOM — reproduced the crash pre-fix, 238 safe reclaims disposing ~15GB mid-forward post-fix). Diagnostics: `BufferPool.TraceReclaim` / `ReclaimFireCount`, `GraphExecutor.CurrentRunNodeIndex`, and the drain-fail message now reports the reclaim count.
- No API change. The canonical mechanism fix (make `AllocateWithReclaim` flush via `Flush()` not `Synchronize()`) is proposed to the SpawnDev.ILGPU lane; this ML-side fix makes the reclaim safe today for every consumer.

### 🐛 Dependency: SpawnDev.ILGPU 4.17.3 → 4.17.4 — WebGL exponential-GLSL codegen fix (Tuvok)

Bumps `SpawnDev.ILGPU` to **4.17.4**, which fixes a WebGL/GLSL backend bug where a loop containing conditionals emitted an exponentially-large shader (a 4×4 bicubic-resize loop produced a **33 MB / 500K-line** GLSL shader — its cubic-weight polynomial inlined 5,561× via a structurizer that re-emitted the loop-body continuation after every nested `if`/`else`), exhausting the Blazor WASM managed heap during compilation. This surfaced as **24 `OutOfMemoryException` / `InternalCompilerException` failures** across the ML WebGL suite; after the fix, **0** — and the WebGL lane runs 3× faster (16:38 → 5:33). WebGPU/CUDA/OpenCL/CPU/Wasm codegen is untouched. See SpawnDev.ILGPU 4.17.4 CHANGELOG.

## 4.0.0-preview.8 (2026-07-05)

### ⚡ SD-Turbo WebGPU: generation ~4.5× + zero-copy weight load (Tuvok)

Two independent WebGPU wins for the SD-Turbo image pipeline, measured on an RTX 4070.

- **Warm shape-readback cache** — generation ~106s → ~23.4s. `ImageGenerationPipeline` enables `CacheShapeReadbacks` on all three sub-models; SD-Turbo shapes are fixed across generations, so the shape constants (2746 in the UNet alone, ~345ms each on WebGPU) are served from the CPU after generation 1 instead of a per-node GPU→CPU readback. Output bit-identical. Same lever the GGUF decode loop already uses.
- **Zero-copy weight loading** — the ONNX parser now streams every float weight >64 elems JS-side straight to the GPU (never materializing into the .NET/WASM managed heap); only ≤64-elem CPU shape constants materialize. Fixes the ~26× WebGPU load gap where SD-Turbo's ~4651 small fp16 weights fell onto the .NET `CopyFromCPU` path. fp16 weights upcast to fp32 **on the GPU** (bit-exact vs CPU — PMT `StreamLoadFp16` 8/8 all backends), and a `BrowserBufferPolicy.StrictHostCopyMaxBytes` guard fails loud in PMT if a weight ever regresses off the JS-stream path.
- **Dependency:** SpawnDev.ILGPU **4.17.3** (browser zero-copy `CopyFromCPU` + `BrowserBufferPolicy`).
- Diagnostics: `SDTURBO_NODE_TIMING=1` (per-sub-model readback/drain split), `TraceWeightLoad` (`[WL SUMMARY]`), and console `--repeat` / `--prompts`.

## 4.0.0-preview.7 (2026-07-04)

### 🔧 Storage-quota browser-download runaway fixed via dependency bump — WebTorrent 3.2.12 + SpawnJS 3.5.15 (Tuvok)

Bumps `SpawnDev.WebTorrent` 3.2.11 → **3.2.12** and `SpawnDev.SpawnJS` 3.5.14 → **3.5.15** to pull in the OPFS storage-quota runaway fix. Previously, a browser model download whose OPFS piece store failed (the origin out of space) would re-request the same piece forever - 169 identical range GETs observed live on the 1.5B model - because the failing write leaked an OPFS swap file per attempt (SpawnJS) and the picker re-requested the unflagged piece (WebTorrent). Now the write aborts-on-throw (no swap leak) and the torrent classifies the failure and pauses with an `OnError` event instead of hot-looping. The successful download/decode path is byte-identical - this only changes the out-of-space failure behavior. No ML API change.

### 🔧 DA2 content-free depth FIXED: FuseAttention double-scaled Q-pre-scaled ViT attention (Seven)

Since 89180ea (2026-06-16) the MatMul-form attention fusion accepted DA2/onnx-community ViT exports
(Q PRE-scaled, plain-Transpose K, no post-MatMul scale) with scale left at the kernel default -
stacking 1/sqrt(hd) on Q's embedded scale. Scores /8 → near-uniform softmax → plausible-range but
CONTENT-FREE outputs that passed every range-based gate for 17 days (found from Captain's "depth map
isn't good" via bisect over 353 commits + onnxruntime ground truth). Fix: detect the Q-side scalar
Mul → scale=1.0. Plus: `ML_NO_ATTN_FUSION=1` kill-switch; structure-measuring gates (cross-path
identity at 224 AND 518 + calibrated strongEdges content-free guard, colormap oracles, hub-bytes
identity); `DepthEstimationPipeline.EnableGraphCapture` now defaults ON (the always-on switch lives
in the pipeline - /depth went 6252ms → ~300ms per estimate).

### 🖼️ SD-Turbo generates IN THE BROWSER: E2E green on WebGPU + CUDA + OpenCL (Seven)

`SDTurbo_Generate_E2E` passes on WebGPU (the browser lane), CUDA, and OpenCL - hub-streamed 2.5GB
trio, single-step diffusion, verified non-degenerate 512x512 (photorealistic on visual check).
- **GPU Euler step**: `ElementWiseKernels.AddScaledInPlace` (axpy) replaces the per-denoise-step
  two-readbacks-plus-upload host round trip; element-exact gate vs the CPU scheduler reference.
- **`Graph.SessionGraphCapture`** (new): reusable capture-once/replay-many wrapper per
  InferenceSession, owning stable input clones (capture binds input buffers into the graph - caller
  transients being disposed was a native crash). CLIP/UNet/VAE wired; **defaults OFF for this
  pipeline**: SD-class activation volumes guarantee pool misses mid-capture and ILGPU's
  AllocateWithReclaim (flush/alloc/free during stream capture) corrupts the CUDA context -
  bisect-proven per sub-model; tracked in `Plans/sd-capture-pool-priming.md`
  (`SDTURBO_FORCE_CAPTURE=1` opts in for that work).
- Capture-safety fixes (permanent, all captured models): `WhereBroadcastND` stable param slot
  (d0cd5a6 pattern - was missed), `InstanceNorm(/InPlace)` cached stats scratch,
  `BufferPool.DisposeBucketedBuffers` refuses to free under SuppressDrains, `RangeOperator`
  empty-scalar guards + diagnostics.
- E2E hardening: cold OPFS WebTorrent client (restored-shared-client trap), Wasm lane skip with a
  tracked plan (`Plans/wasm-weight-paging.md` - fp16-resident weights / OPFS per-layer paging).
- Known remaining: CPU console lane crashes during VAE weight upload (captures off too - separate
  investigation); WebGL lane timeout (slow-lane class).

### 🏆 WebGPU LLM decode 34.1 tok/s (23x): GEMV un-exclusion + argmax folded into the plan (Seven)

Two more levers on top of the patched-replay decode, both token-identical:
- **`FusedDequantMatMul.EnableWebGPUGemv`**: WebGPU M==1 re-routed onto the cooperative shared-mem
  GEMV. The old exclusion ("~75x slower", 2026-06-13) was measured on the SwiftShader-CPU harness -
  VOID; on real Dawn the GEMV nearly HALVED the decode GPU floor (23.3 -> 12.3ms/tok, the
  FusedDequantQ8_0 term). Opt-in flag (env GGUF_GEMV_WEBGPU=1) pending broader soak; the decode
  gates run with it ON.
- **Greedy argmax FOLDED into the captured plan** (`GpuArgMax.DispatchPartials`/`ReadPartialsAsync` +
  `WebGPUDecodeCapture.PatchAndDecodeGreedyAsync`): the partial-argmax kernel is recorded as the
  plan's final dispatch, and the partials readback's own mapAsync fence orders after the replay -
  ONE GPU round-trip per token (was three: replay sync + argmax sync + readback). Decode
  38.7 -> 29.3ms/tok. The generator's greedy path uses it automatically under
  EnableWebGPUDecodeCapture; sampling/repetition-penalty steps keep the full-logits path.
- Net campaign: **1.5 -> 34.1 tok/s in the browser (23x), token-identical** (CUDA reference 87.9).
  Remaining wall: the single mapAsync fence (~15ms round-trip latency, not bytes) - candidates:
  speculative double-buffering or a JS-side decode loop (the shared-worker library-ization).

### 🏆 WebGPU LLM decode 15x: 1.5 -> 22.3 tok/s TOKEN-IDENTICAL via patched dispatch-plan replay (Seven)

The browser Ollama-clone/ai-chat decode lever, end-to-end. `WebGPUDecodeCapture` captures the decode
step ONCE as a dispatch plan and replays it per token with a single interop crossing; every
KV-cursor-dependent value is DISCOVERED (not hard-coded): two captures at pastLen P0/P0+1 plus
stable-slot observer probes are diffed, and each difference is fitted as value(P)=v0+slope*(P-P0)
(fail-loud on any structural/non-affine mismatch). Discovered surface on qwen2.5-0.5b: 48 scalar
patches (RoPE startPosition x q/k x 24 layers), 48 copy-destination patches (K/V cache appends),
24 attention param slots. Per token: raw queue.WriteBuffer patches (1.9ms) + plan call (0.3ms) +
GPU 23.3ms. Opt-in via `GgufTextGenerationPipeline.EnableWebGPUDecodeCapture` (no-op elsewhere;
prefill/multi-token steps stay direct; patches are affine in pastLen so ONE capture survives across
turns and prefix-cache reuse).
- Gates: `GGUF_WebGPU_DecodeCapture_TokenIdentical` (greedy 48 toks, captured == direct, char-exact)
  + `GGUF_WebGPU_DecodePlanReplay_Probe` (same-state bit-exact, 20.8ms floor) + KV-cache suite +
  attention oracle unchanged.
- Uses SpawnDev.ILGPU `4.17.2-local.7` (dispatch-plan patch surface). Enablers: stable-slot
  observers on `FusedAttentionKernel`/`CaptureParamArena` (null-checked, inert in production).
- FOUND on the way (tracked): ILGPU `ArrayView.CopyFromCPU` on WebGPU costs ~14ms/call (vs 0.02ms
  raw writeBuffer) - it made the first patched replay 456ms/tok; the driver uses raw writes.
- Remaining per-token costs: GPU 23.3ms (72% = the WGSL Q8_0 dequant GEMV - stage 3) + ~19ms
  argmax/detok/loop residual (the argmax readback fence - stage 4 candidate).

### 🎥 WebGPU VIDEO PATH: DepthEstimationPipeline.EnableGraphCapture now works in the browser - 10.4 fps end-to-end (Seven)

`EnableGraphCapture` gains the WebGPU twin of the CUDA wiring: first frame captures the forward into
a `WebGPUGraphCapture` dispatch plan, every subsequent frame replays it (the per-frame preprocess
dispatch writes fresh pixels into the capture's stable input buffer; re-captures on resolution
change). Measured end-to-end (`DA3_WebGPU_Pipeline_GraphCapture_VideoPath`, RTX 4070): capture frame
27.8s one-time, then **96.2ms/frame = 10.4 fps INCLUDING preprocess + bilinear resize + the min/max
readback** - the full SpawnScene webcam-depth cost. Capture output bit-exact vs direct
(capDiff=0.00E+000); a flipped-input frame changes the depth (stale-replay guard).
Found + fixed upstream in SpawnDev.ILGPU `4.17.2-local.6`: the plan replay submitted its own command
buffer WITHOUT flushing the accelerator's pending encoder, so an input refreshed by a KERNEL
DISPATCH (this exact preprocess pattern) landed after the replay - the replay silently read the
previous frame. `ReplayAsync` now flushes first; the ILGPU DispatchPlan guard grew the
dispatch-written-input case. Known headroom: the min/max readback should become a GPU reduction
(existing TODO) - it is a large share of the 96.2-vs-~70ms gap.

### WebGPU dispatch-elide gap FIXED (zero-length values) + elide-ON plan capture (Seven)

The tracked executor gap - "Tensor 'X' not found (needed by Cast)" under fold+elide on WebGPU -
root-caused by a new throw-site invariant diagnostic (`producerOp=Slice elidedThisRun=True
inRuntimeConstants=True constLen=0`): a shape op producing a legitimately EMPTY value (DAv3
`blocks.N/attn` Slice -> Cast, an empty dim-list slice) was elided, but the on-demand materializer
requires len>0, so its GPU consumer threw. Fix: zero-length values are excluded from `elideSafe`
and DISPATCH via the proven path (which produces the real empty GPU tensor). New gate
`DA3_WebGPU_ElideOn_Forward` - full elide-ON forward, range 0.136470 correct. `WebGPUGraphCapture`
now captures under dispatch-elide (CUDA-capture parity): plan 2515 -> 2130 ops. Honest accounting:
the elidable class on this graph is ~385 tiny shape passes (~2-3ms), NOT the ~1200 once hoped - the
tail is mostly feature-tensor elementwise ops. Replay frame: best measured **64.4ms**, run-to-run
band ~64-76ms (GPU clock state; measured by identical back-to-back runs), vs ORT-Web 73ms.
Also: measured-NEGATIVE result recorded - a vec4 F4/AsAligned16 tile-load variant of the
reg-blocked fused linear passed 62/62 but measured 11.0 -> 11.9ms in-frame (shared-tile staging is
already coalesced); reverted, documented in the new aligned-shape test's doc block.

### 🏆 DAv3 WebGPU 66.1ms/frame bit-exact - UNDER ORT-Web's 73ms (Seven)

The beat-ORT milestone. Attribution named `FusedAttentionPerQueryRegister` as 56% of the frame
(49.5ms of 88ms GPU in 12 dispatches) and the kernel read found two load-path defects; fixing them
took the replay frame from ~104ms to **66.1ms, maxAbsDiff=0.00E+000** (253.6x over the 16.8s direct
forward; ORT-Web warm = 73ms):

- **Q-hoist (generic register kernel, all K/V types):** the kv loop re-read the SAME 16 Q floats
  from global memory every iteration (SKV x 16 redundant loads per lane). Q is now hoisted into a
  const-16 register array once per query. Pure load hoist - arithmetic order unchanged, output
  bit-identical; the GGUF bf16/quant KV decode path gets it too.
- **`FusedAttentionPerQueryRegisterF32Impl`:** f32 specialization where K/V (+ the one-time Q hoist)
  stream through 128-bit `F4`/`AsAligned16()` loads (PTX `ld.v4.b32` / WGSL `vec4<f32>`) - 4 loads
  per 16-dim tile instead of 16, same MAC order (bit-identical). Q/K/V are cast to `ArrayView<F4>`
  HOST-side (the WGSL backend has no in-kernel ViewCast lowering - fail-loud NotSupportedException;
  flagged to the ILGPU lane). Host routes here for T=float when all three view offsets are
  16-byte-aligned (AsAligned16 is an alignment assertion); falls back to the scalar generic form
  otherwise. Type specialization, identical on all 6 backends - not a backend variant.
- **Measured:** attention 49.5ms -> **13.4ms (3.7x)**. New attribution top: RegBlockedLinear 11.0ms,
  Conv2DImplicitGemm 7.1ms, LayerNormFused 5.6ms - the next vec4 candidates; ~10ms shape-op tail
  pending dispatch-elide.
- **Gates:** Attn oracle 98/98 all backends (incl. WGSL vec4 trigger on real Dawn); PlanReplay
  bit-exact; GGUF decode byte-identical gate.

### Per-kernel GPU-time attribution of the replay frame (Seven)

`WebGPUGraphCapture.ReplayTimedAsync()` (consuming SpawnDev.ILGPU `4.17.2-local.5`'s timed
dispatch-plan replay): replays the captured forward with a WebGPU 'timestamp-query' timestamp per
compute pass and returns GPU ms aggregated by kernel label, sorted descending - the instrument that
decomposes the ~102ms GPU floor into named kernels on hardware. `DA3_WebGPU_PlanReplay_VsOrtWeb` now
logs the full attribution JSON and appends the top-5 kernels to its report. PMT harness adds
`--enable-webgpu-developer-features` (unquantized GPU timestamps; Chrome otherwise rounds to 100us).

### Replay-frame split measured: the WebGPU replay is ~98.5% GPU execution - pipelining is NOT the lever (Seven)

`WebGPUGraphCapture` replay instrumentation (consuming SpawnDev.ILGPU `4.17.2-local.4`'s
`WebGPUDispatchPlan.GetLastReplayTimings()`): new `CollectTimings` opt-in + per-replay
`LastInputCopyMs` / `LastPlanCallMs` / `LastSyncMs` / `LastJsEncodeMs` / `LastJsSubmitMs`
(.NET splits are Stopwatch-free and always recorded; the JS split costs 2 interop reads only when
`CollectTimings`). Measured on hardware (`DA3_WebGPU_PlanReplay_VsOrtWeb`, RTX 4070): per ~104ms frame,
planCall = **1.5ms** (jsEncode 1.3ms for all 2515 ops + jsSubmit ~0.05ms + interop wrapper ~0.2ms),
gpuWait = **~102ms**. Verdict: the frame is ~98.5% GPU execution - pipelining encode/writeBuffer against
GPU work can hide at most ~1.5%; the sub-73ms path is reducing GPU work itself (dispatch-elide of the
~1200 shape ops in the plan + WGSL kernel throughput). Replay stayed bit-exact under instrumentation.

### BREAKTHROUGH: WebGPU dispatch-plan capture/replay - DAv3 at 99.5ms/frame bit-exact (1.36x from ORT-Web), + the SwiftShader discovery (Seven)

Two coupled findings. (1) The PMT Playwright bundled Chromium NEVER had hardware WebGPU - every prior
WebGPU perf number (77s warm, 4-5 GF GEMM benches, the drains decomposition) was the SwiftShader CPU
software rasterizer (caught by the new `WebGPU_AdapterIdentity_Probe`; correctness results all stand).
Harness fixed: `Channel = "chrome"` + `--disable-software-rasterizer` + removed the Windows-hostile
Vulkan feature flag -> vendor=nvidia arch=lovelace. (2) New `WebGPUGraphCapture` (consuming SpawnDev.ILGPU
4.17.2-local.3's `WebGPUDispatchPlan` capture/replay - the browser twin of `CudaGraphCapture`, same warm
A/B + stable-slots + readback-cache + suppress-drains regime; dispatch-elide off on WebGPU pending its
executor gap): capture the forward once, replay per frame with ONE interop crossing. Measured on real
hardware (`DA3_WebGPU_PlanReplay_VsOrtWeb`): direct 18.9s -> **replay 99.5ms/frame, 190x, bit-exact
(maxAbsDiff=0)** vs ORT-Web's 73ms warm. Also: `MatMulKernel.MatMulTiled16` direct entry + tiled16 bench
column (the register-pressure control), adapter probe as a permanent harness guard.


### Fix: kernel params-buffer reuse/inline-dispose hazards on async backends - 4 kernels converted to fresh-buffer + deferred disposal (Seven)

The WebGPU range-deviation hunt's isolation tests caught a REAL defect family: SliceKernel reused ONE
params buffer (CopyFromCPU overwrite per call, inline Dispose on rank growth) - on the async backends a
pending dispatch in an un-submitted WebGPU encoder / on the Wasm worker pool still references that buffer,
so the overwrite hands it the NEXT call's params and the growth-dispose frees memory under it (Wasm fault:
"RangeError: offset is out of bounds", reproduced by the new `SliceKernel_MixedRankHistory_MatchesCPU`).
SliceKernel, Conv1DKernel, ColorConversionKernel (flip + colormap), and
MissingElementWiseKernels.EnsureParamsBuf (DepthToSpace/Expand) all converted to the proven GatherKernel
pattern: FRESH params buffer per call, previous retired for deferred disposal at Dispose(). Four new
regression tests (`MLTestBase.SliceKernelRaceTests.cs`: single / back-to-back-no-sync / offset-subviews /
mixed-rank-history at production rotate-half geometry) - 26/26 on all 6 backends.

### Diagnosed: the WebGPU depth range deviation (0.1616 vs 0.1365) = executor Slice runtime-SHAPE cascade failure (Seven -> Tuvok)

Root cause CONFIRMED by per-node first-divergence capture + resolved-params probes: at the graph's first
rope rotate-half Slices (blocks.4), the executor's runtime output-shape override fails on WebGPU (its
starts/ends come from runtimeConstants, filled by SYNC readback on desktop but not yet present on the
async path) -> falls back to unreliable compile-time OutputShapes -> the Slices execute with
outShape=[1,6,1370,1] instead of [...,16], reading input[16+32*i]; downstream broadcasting recovers the
shape so the graph completes with plausible-but-wrong depth. Params resolution itself is fine (path-1
compiler-resolved, byte-identical across backends) - the fix belongs in the executor's shape override
(consult the compiler-resolved _resolved_* attrs). Diagnostics added: `SliceOperator.CaptureResolvedParams`
(gated static) + value-pattern/input-forensic reporting in the DA3 divergence tests. Full handoff:
DevComms `seven-ROOT-CAUSE-webgpu-range-executor-slice-shape-cascade-outshape1-2026-07-02`.

### Measured: 128-bit vec4 GEMM loads are NOT a lever - vec4 arc closed with data on all 3 GPU backends (Seven)

Consumed SpawnDev.ILGPU 4.17.1-local.1 (the WGSL AsAligned16 -> `array<vec4<f32>>` trigger + the AsAligned
lowering fix that never shipped in 4.17.0). New `Kernels/Vec4LoadMatMul` + `GemmVec4Tests` = a THREE-way
GEMM A/B at real DAv3 shapes: production scalar-float vs F4-struct-load (packing-only control) vs
F4+AsAligned16 (ld.v4.b32 on PTX, single vec4<f32> load on WGSL). Full CPU-reference correctness + GPU-side
full-output comparison vs RegisterBlockedMatMul, green on CUDA/OpenCL/WebGPU/Wasm (WebGL = tracked GLSL
struct-load bug; CPU = 64-thread group cap). RESULT (4070): the access LAYOUT (one contiguous 16-byte
element per thread instead of 4 strided floats) is worth 1.05-1.24x on CUDA/OpenCL and 1.12-1.14x on
WebGPU; the 128-bit load itself adds ZERO beyond that on every backend - drivers coalesce the contiguous
struct loads already. No production routing (decision + revisit conditions: `Plans/vec4-gemm-webgpu-integration.md`);
the tests stay as end-to-end consumer regression coverage of the ILGPU trigger. Bench numbers persist per
run in the PMT results JSON via test-returned resultText.

### Measured: DAv3-5D WebGPU cold run - the 121s "shader-JIT wall" is dead; executor overhead is the whole fight (Seven)

New `DA3_WebGPU_ColdRun_JitAndRange` (WebGPU-only, HeavyModel): create 4.2s, COLD 84.2s, WARM 69.9s at
2524 nodes with the runtime shape interpreter's readback-skip active. Cold-warm delta = ~14s over 98 unique
WGSL modules (~146ms/module, no specialization explosion) - shader-JIT is a small one-time cost, not a
target. Warm decomposition: 125 surviving shape readbacks x ~345ms = ~43s (62%) + ~10.6ms/node dispatch
orchestration = the ORT-Web-73ms gap lives entirely in the executor lane (readbacks, dispatch-elide,
bind-group caching), not in kernels. OPEN (tracked): WebGPU depth range = 0.161563 deterministic vs desktop
bit-exact 0.1365; the interpreter-off isolation test (`DA3_WebGPU_InterpOff_RangeIsolation`) is in this drop
but currently blocked by in-flight GraphExecutor diagnostics.

### Perf: Conv2D implicit-GEMM tiled kernel - 3-9x on CUDA, the last by-design-naive FLOP carrier (Seven)

The naive one-thread-per-output Conv2D kernel has zero data reuse (every MAC = two global loads; a 3x3 conv
re-reads each input pixel 9x from DRAM) - measured 420-960 GFLOPS on the 4070 while the register-blocked
GEMM does 4.3-5.7 TFLOPS at the same scale. Convolution IS a GEMM
(`C[outC, oH*oW] = W[outC, inC*kH*kW] x im2col(input)`), and the NCHW weight is already row-major
`[outC, K]`, so `Conv2DImplicitGemmImpl` reuses the exact RegisterBlockedMatMul structure (64x64 output
tile, 4x4 register block, 256-thread groups) with the B-tile stage doing the im2col ADDRESSING on the fly -
no materialized im2col buffer. Batch via `Grid.IdxY` (DAv3 multi-view preserved). Measured on the 4070 at
DAv3/DPT shapes: patch-embed 14x14 1.30 -> 0.147 ms (8.9x), DPT 3x3 refines ~3.9 -> 0.72-0.87 ms (~4.7x),
518² head 3x3 5.17 -> 1.68 ms (3.1x), 1x1 projections 4.7x; ~2-5 TFLOPS = GEMM-class. Routing: backends
with a 256-thread group + shared memory and at least one full tile of work; WebGL/CPU and tiny convs keep
the naive kernel. Low-precision-weight conv variants stay on their existing path (tiled low-p follows).

Context (measured this session, correcting the strategy post's "everything ~100 GFLOPS" claim - that was
WebGPU-era data): CUDA kernels were NOT the DAv3 wall - all matmuls/linears ~20 ms + convs ~60-100 ms of
the ~1350 ms clean total; the residual is per-node orchestration (GraphExecutor lane). This change plus the
attention fusion closes the kernel side; conv also matters strategically for SD-Turbo's conv-heavy UNet and
much more on browser backends where the naive kernel was proportionally slower.

### Perf: attention fusion now fires on DAv3 - pre-scaled-QK MatMul-form support (Seven)

DAv3's actual export is MatMul-form attention with DINOv2's split scale: Q and K are each pre-multiplied by
the SAME runtime-computed scalar (`s = sqrt(1/sqrt(head_dim))` via a `Shape -> Slice(-1,MAX) -> Cast -> Sqrt
-> Div -> Sqrt` chain), the K side as `Mul(Transpose(K), s)`, and NO scale node between the QK^T MatMul and
the Softmax. `GraphOptimizer.FuseAttention` required the MatMul's K input to be produced directly by a
Transpose, so the K-side pre-scale Mul blocked the fusion - all 24 attention MatMuls ran raw (the dominant
per-op cost after the readback work). Now:
- The K side accepts `Mul(Transpose(k), s)` when `s` is PROVABLY a 1-element tensor (new sound
  `IsProvablyScalar` walk: scalar constants/initializers, scalar-preserving unary/binary ops,
  `Gather(Shape(x), scalar-idx)`, and `Slice(Shape(x), starts, ends)` with resolvable indices producing
  exactly one element - rank-independent for `[-1, MAX)`). A scalar multiply commutes with the transpose, so
  the Mul is retargeted to the UN-transposed k and the Transpose is dropped:
  `FusedAttention(q·s, k·s, V)` computes `(q·s)·(k·s)^T = s²·qk^T` - exactly the unfused graph's math.
- The fused node then carries `scale=1.0` explicitly (the graph's scaling lives in the two Muls; the
  kernel's 1/sqrt(hd) default would double-scale). An explicit between-scale node, when also present,
  still folds in as before.
- The rewrite (Mul retarget + Transpose removal) is DEFERRED until the whole pattern matches - a
  half-matched pattern never edits the graph.
Verified offline against the real DAv3-Small graph: 12/12 attention blocks fuse (Softmax remaining 0,
2560 -> 2524 nodes). With `FusedAttentionKernel.Forward`'s delegation (below), DAv3's fused attention now
runs the warp-register kernel on CUDA + WebGPU. New regression test
`AttentionFusion_PreScaledQK_DAv3Form_FusedMatchesCpu_AllBackends` reproduces the exact block structure
including the runtime scale chain.

### Perf: batched register-blocked GEMM, Einsum-form attention fusion, register attention for fused graphs, fused LayerNorm (Seven)

Four kernel-lane changes from the DAv3 beat-ORT campaign (all bit-consistent on the DAv3 5-D rig, CUDA/OpenCL/CPU
`range=0.1365`; scoped PMT 392/392 across all 6 backends; clean-timing OpenCL DAv3 3642 -> ~1350 ms):
- **`RegisterBlockedMatMul.BatchedMatMul` (new):** batched GEMM finally has a register-blocked route (4x4 per
  thread, 64x64 tiles, batch = `Grid.IdxY`). `MatMulKernel.BatchedMatMul` routes to it at M,N >= 64 - before
  this every batched matmul (attention scores, probs@V, einsum contractions) ran the 16x16
  one-result-per-thread tiled kernel. Gated by `MatMul_BatchedAttentionScores` (the exact DAv3 attention
  shape, batch=6 M=N=1370 K=64, vs CPU reference).
- **`EinsumOperator` batched fast path = ONE dispatch:** the per-batch C# loop (batchSize sequential MatMul
  dispatches) is gone.
- **`GraphOptimizer.FuseAttentionEinsum` (pass 3c):** Einsum-form decomposed attention
  (`Einsum(Q,K) -> [Mul/Div scale] -> Softmax -> [Cast] -> Einsum(probs,V)`, the DINOv2-lineage export form)
  fuses into the same `FusedAttention` node as the MatMul form. Natural-K (`bhid,bhjd->bhij`) and
  pre-transposed-K (`bhid,bhdj->bhij`, walks back through the Transpose) both handled. Scale semantics: a
  found Mul/Div scalar folds into the `scale` attr; NO scale node emits `scale=1.0` explicitly (the unfused
  graph applied none - the kernel's 1/sqrt(hd) default would diverge). New CPU-referenced tests:
  `MLTestBase.AttentionFusionEinsumTests`.
- **`FusedAttentionKernel.Forward` now delegates to `ForwardStrided<float>`** (`kvRowStride = seqKV*headDim`,
  the documented byte-identical combination). Forward's old inline dispatch predated register attention and
  never reached it, so FUSED (non-KV-cache) attention - vision transformers, SD - ran the shared-slice
  per-query kernel even on CUDA/WebGPU where the measured-2.7x-prefill warp-register kernel was available.
  One dispatch chain, no drift; removed the dead inline-dispatch delegate fields.
- **`LayerNormKernel` fused single-pass path:** one GROUP per row with two barrier-separated cooperative
  reductions (strided f64 partials; mean subtracted before squaring = Welford-grade stability), mirroring the
  proven `RMSNormFusedImpl` gating. The old Pass 1 ran ONE thread per row doing a serial C-length f64 Welford
  - 1/8 occupancy at DAv3 shape and Dekker-emulated f64 on WebGPU. Two-pass path kept for WebGL.
- ORT-Web comparison harness: DAv3-Small case in `ort-comparison.html` (per-EP buttons, load/cold/warm
  timing) + `dav3-ort-baseline.mjs` driver (serves wwwroot with COOP/COEP, drives both EPs). Baseline on the
  4070: WebGPU load 5.1 s / cold 3.45 s / warm ~73-78 ms; Wasm(4 threads) warm ~9.3 s.

### Fix: WebGPU "buffer used in submit while destroyed" in the RoPE dynamic-shape subgraph (GatherKernel)

DAv3 (Depth Anything V3) at its native 5-D input `[1,1,3,518,518]`, run through `DepthEstimationPipeline` on
WebGPU, aborted at `/backbone/blocks.4/attn/rope/Add` (node ~177) with `[Buffer] used in submit while destroyed`
- SpawnScene's depth blocker. Root cause: `GatherKernel.GatherGenericFloat` disposed the PREVIOUS call's params
buffer INLINE on every call. The RoPE dynamic-shape subgraph issues several `GatherGenericFloat` calls that batch
into one un-submitted WebGPU command encoder, so the 2nd Gather destroyed the 1st's params buffer while the 1st's
dispatch was still pending - the next `Queue.Submit` then referenced a destroyed buffer. Synchronous CUDA/OpenCL
submit eagerly so never hit it. Fix: defer the old params buffer to `Dispose()` via an `_oldGenericParams` list
(the same pattern `ElementWiseKernels.BroadcastBinaryOpND` already uses) - each call still gets a fresh buffer (no
write-after-read), the old ones are freed at a safe point. New regression guard `DA3Small_Pipeline_5D_WebGPU_ProducesDepth`
exercises the real 5-D pipeline path. (Depth output verified byte-stable: CUDA/OpenCL `range=0.1365, NaN=0`.)

### Fix: DAv3 5-D multi-view (num_images>1) - three "computes only batch 0" batch>1 bugs

Depth Anything V3 multi-view (`pixel_values=[1,N,3,H,W]`, N>1) was catastrophically wrong (depth mad 1.39 vs
ORT, confidence exploded to ~1e10) while single-view (N=1) was bit-exact. Root: the engine was built and
tested at batch=1, so three ops each computed only batch index 0 and left every later view stale. All fixed;
**batch=1 is byte-identical** (b==0, inBatchBase==0) so single-inference LLM/BERT/SD is unaffected.
- **Conv2D** (`Conv2DKernel.Conv2DImpl`/`ForwardPadded`): the kernel decoded idx -> (oc,oy,ox) with no batch
  offset on the input read. Now decodes the batch index from idx and strides the input; the ConvOperator passes
  `batchN` from the input's leading dim.
- **MatMul** (`MatMulOperator`): batched activations `[N,S,K]` @ a shared 2-D weight `[K,Nn]` (a Linear) were
  routed to `BatchedMatMul`, which strides the 2-D weight by batch and reads off its end -> the qkv Linear blew
  to ~1e19. Now: when B is 2-D, flatten all rows into M (`[N*S,K] @ [K,Nn]`); only a genuinely batched B
  (e.g. attention QK^T) uses BatchedMatMul.
- **ConvTranspose** (`ConvTranspose2DKernel`): same class as Conv2D (the DPT head `resize_layers` ConvTranspose
  left view 1 stale, which corrupted the entire head downstream).

Result: multi-view (N=2) is now bit-exact vs ORT (depth + confidence mad 0.000000, max 2e-6); single-view still
bit-exact. Regression guards added: `Conv2D_Batch2_ComputesBothViews`, `ConvTranspose2D_Batch2_ComputesBothViews`,
`AllOps_MatMul_BatchedActivationsSharedWeight`. Known remaining batch-1-only paths (no current model exercises
them at batch>1): depthwise / grouped / NHWC / native-low-p / precision-aware-fp16 Conv variants.

### Fix: gemma3 forward pass - weightless V-norm + sliding-window rope base (fixes factually-wrong output)

gemma3:270m produced fluent but factually WRONG output ("The capital of France is a place where you can
experience the thrill"; "Paris" ranked 143rd) while Ollama's identical blob answered "Paris". Two distinct
bugs, both in `GGUFGraphBuilder`:
- **Weightless V-norm wrongly applied to gemma3 (dominant).** The weightless RMS-norm of V before attention
  is a gemma4 / gemma3n behavior only; standard Gemma 3 leaves V raw (llama.cpp `src/models/gemma3.cpp` norms
  Q and K, never V). It was gated on "has QK-norm", which is true for gemma3 too, so we normed V and corrupted
  the attended values - factual retrieval collapsed while the FFN kept fluency. New `UsesWeightlessVNorm(arch)`
  gates it to gemma4*/gemma3n. Result: "Paris" rank 143 -> rank 0.
- **Sliding-window rope base.** gemma3 interleaves a 5:1 local:global layer pattern (period 6); local layers
  use rope base 10000, globals 1e6. gemma3:270m's GGUF carries neither `sliding_window_pattern` nor
  `rope.freq_base_swa`, so llama.cpp's hardcoded gemma3 defaults apply. `GetLayerAttnConfig` now defaults
  gemma2/gemma3 to period 6 + local base 10000 when the GGUF omits them.

Verified on CUDA (gemma3 -> "Paris", matches Ollama greedy; "2+2" -> "2 + 2 = 4"); qwen2/smollm2/gemma4
unregressed. Guard: `GemmaArchWiringTests`. PMT Gemma 98/0 + GGUF green, all 6 backends.

### Fix: GGUF RoPE pairing style is per-architecture (NORM vs NeoX) - fixes llama-arch degenerate output

GGUF inference applied **NeoX / split-half** RoPE to every architecture. That is correct for qwen2/gemma
(true NeoX), but the **LLaMA lineage** (llama, mistral, minicpm, granite, ...) uses **NORM /
consecutive-pair** RoPE and ships q/k weights *permuted at conversion* to match it (mirrors llama.cpp
`llama_model_rope_type`). Applying NeoX to a NORM-permuted model scrambles every q/k channel, producing
degenerate logits - smollm2:360m looped (`"TheThe answerThe answer the following question:"`) from correct
tokens while Ollama's identical blob was coherent. Fix: `GGUFGraphBuilder.UsesNormRope(arch)` selects the
NORM lineage and stamps `interleaved` on the RoPE node (the kernel and operator already supported both
styles; the builder simply never set it). One place covers prefill, decode, and the KV-cache on all
backends. Verified on CUDA (smollm2 → "The capital of France is Paris."; qwen2 unregressed); regression
guard `RopeStyleWiringTests` builds the real graph per arch and asserts each RoPE node's pairing flag. PMT
GGUF + Rope suites green on all 6 backends.

## 4.0.0-preview.5 (2026-06-23) - GGUF LLM inference + register attention (CUDA + WebGPU) + ~4.6x decode

Headline: native GPU **GGUF LLM inference** (Qwen / Gemma / Llama, KV-cache decode) with an **Ollama-compatible
server example** (Example 06: OpenAI, Ollama, and Anthropic-Messages APIs; works with the Claude CLI). Decode on
qwen2.5-coder:7b Q4_K_M (RTX 4070) went ~11 -> ~51 tok/s this cycle - **1.75x of Ollama, down from a 7x gap** - via
dp4a int8 GEMV, warp-cooperative **register / flash-class per-query attention** (now on CUDA *and* WebGPU subgroups,
plus a universal barrier-free per-query path for the other backends), kernel fusions (SwiGLU, AddRMSNorm), transpose
elimination (zero transpose nodes), zero-copy reshape views, and a queue-ordered sync-CopyFrom KV-write that drops
per-token browser GPU round-trips. Consumes **ILGPU 4.16.2** (CUDA graph capture API, WGSL subgroup shuffle +
`subgroup_uniformity` directive, Wasm large-local-array fix). The remaining Ollama gap is prefill (tensor-core / WMMA,
not yet emitted). Itemized below.

### KV-cache write: queue-ordered sync CopyFrom on ALL backends (drop the per-copy await round-trip)

The decode KV-cache write (`CaptureSafeCopy`) used a stream-ordered sync `CopyFrom` on CUDA (no host sync — "the
whole forward is one stream, so ordering is free") but fell back to an awaited `CopyFromAsync` on every other backend
(WebGPU, Wasm, WebGL). That fallback existed for a Wasm worker-pool ordering race — **which has since been fixed in
SpawnDev.ILGPU**: `CopyFrom` is now reliably ordered on all 6 backends (native `CopyBufferToBuffer` on WebGPU, TF on
WebGL, serialized work-stream on Wasm), so the consumer kernel always reads after the copy with no race. The awaited
`CopyFromAsync` was therefore a pure GPU round-trip per K/V per layer = 2×nLayers per decode token (56/token on a
28-layer 7B) on WebGPU AND Wasm — the two backends where a round-trip hurts most. All non-CUDA backends now take the
sync-enqueue path; CUDA keeps the explicit `DefaultStream` form for graph-capture safety. Correctness gate: PMT
GGUFDecodeKVCache (incremental == full-recompute, byte-identical) green all 6 backends. Pure round-trip removal — the
KV math is unchanged.

### Register attention on WebGPU (subgroups) + consume ILGPU 4.16.2

**Register per-query attention now runs on WebGPU**, extending the flash-class register accumulator (CUDA default-on,
2.7× prefill / ~20% decode) to the browser — where it wins most (no workgroup memory at all; the per-thread 16-wide
register tile + `Warp.ShuffleXor` butterfly map to WGSL `subgroupShuffleXor`). Two things made it valid on Dawn:
(1) ILGPU **4.16.2** (consumed; was 4.16.0) — `Warp.Shuffle{Xor,Up,Down}` now lower to the matching WGSL builtin
(the ShuffleKind was being dropped → plain `subgroupShuffle`), plus a module-level `diagnostic(off,
subgroup_uniformity)` directive so a subgroup op inside a storage-buffer-bound loop compiles. (2) A **uniform-shuffle
correctness fix** in `FusedAttentionPerQueryRegisterImpl`: dropped the divergent `if (query >= BH*SQ) return;` before
the shuffle — now ALL lanes run `Warp.ShuffleXor` uniformly (out-of-range lanes read a clamped in-bounds query and
skip only the final store), so the shuffle is genuinely uniform (correct on WebGPU AND CUDA, not just
whole-group-active-by-luck). Dispatch gate extended to WebGPU when `WarpSize==32` (adapter exposes subgroups);
CPU/Wasm/WebGL/OpenCL keep the shared-slice. PMT GGUFDecodeKVCache **8/8 all 6 backends incl WebGPU** (register ==
full-recompute, byte-identical on real Dawn); CUDA still byte-identical.

### Fused AddRMSNorm (residual add + RMSNorm in one cooperative pass, universal)

Fused the per-layer residual `Add` into the following `RMSNorm`. New `AddRMSNorm` op/kernel: one cooperative pass
reads `x = a + b` per element, writes BOTH the residual stream (`a+b`, for the next residual add) AND the
normalized output (`rmsnorm(a+b)·weight`) — replacing a separate Add kernel + RMSNorm (2 graph nodes → 1). Same
single-pass f64-partial reduction shape as the existing fused RMSNorm, so it matches the Add→RMSNorm chain to the
RMSNorm tolerance; byte-identical decode. Wired for the within-layer ffn-norm on plain weighted RMSNorm archs
(qwen/llama; gemma's (1+w) fold is baked into the GGUF weights so RMSNorm is uniform) — LayerNorm / no-weight archs
keep the separate Add+norm. **EXCLUDES the gemma 2/3/4 norm-sandwich** (a layer with `post_attention_norm`): there
the residual Add consumes the post-attn-norm output, so fusing it would hide the sandwich wiring (the residual add
must stay a visible `Add` fed by `post_attention_norm`) — those layers stay unfused. WebGL (no workgroup shared mem)
falls back to `ElementWise.Add` + the two-pass norm (same op, two kernels). Decode node count 535→507 (−28/step; Add
56→28, RMSNorm 57→29). PMT full sweep green all 6 backends incl `Gemma4_GraphBuilder_PostNormSandwich`. (The 28
residual-stream "boundary" Adds before each attn-norm are a pattern-2 follow-up.)

### Zero-copy Reshape views at decode (drop 112 CopyFrom dispatches/step, universal)

The executor's zero-copy metadata-only-op path (Reshape/Squeeze/Unsqueeze/Flatten hand off a single-consumer
pooled buffer as a view instead of `CopyFrom`-ing it) was gated to `ElementCount >= 4096` ("large reshapes, the
memory win"). At **decode** (seq=1) the per-layer q/k/v + head-merge reshapes are only ~512-3584 elems → below the
gate → they fell through to a real device→device copy (**112 CopyFrom/step on qwen, 8.1% of decode**). Lowered the
threshold to **256**: those reshapes now become zero-copy views (no copy, no dispatch) — the single-consumer
ref-count gate keeps it safe. `Reshape` disappears entirely from the decode op profile; byte-identical. Universal,
biggest on WebGPU (each was a CopyBufferToBuffer dispatch). PMT GGUFDecodeKVCache green all 6 backends.

### Register attention DEFAULT-ON for CUDA (2.7× prefill attention, ~20% decode)

Promoted the warp-cooperative register per-query attention from opt-in to **default-on** (the dispatch still gates
it to CUDA: warp==32 + Warp.Shuffle, D%16==0; all other backends keep the shared-slice; `GGUF_ATTN_REG=0` forces
OFF for A/B). **RTX 4070: 2.7× prefill attention (shared-slice 1226.8 → register 452.9 ms on a 324-token prompt)**
+ ~20% decode — the prefill win directly attacks the Ollama prefill-throughput gap (prefill is ~94% attention).
Argmax-identical. Oracle `Attn_RegisterPerQuery_MatchesCpu_Cuda` now covers hd 64/128/256 (4/8/16 lanes/query);
GGUFDecodeKVCache green with register as the CUDA default.

### Warp-cooperative REGISTER per-query attention (opt-in, CUDA-first) — ~20% faster decode

**The flash-class register accumulator (Geordi's D-tiling recipe).** The barrier-free per-query attention holds its
D outputs in a per-thread workgroup-shared slice (the shared-RMW is its ~5.3× ceiling). New opt-in
(`GGUF_ATTN_REG=1`) `FusedAttentionPerQueryRegisterImpl`: **T = D/16 lanes cooperate on one query**, each owning
dims `[t·16,(t+1)·16)` and holding its 16 online-softmax accumulators in **REGISTERS** (the const-16 array
scalar-replaces — no shared slice, no barrier). Per kv: each lane computes its partial Q·K dot, the T lanes
butterfly-reduce it via `Warp.ShuffleXor` (aligned power-of-2 group, every lane gets the full dot), then each lane
runs the same scalar online-softmax and updates its 16 register accs. **RTX 4070 clean A/B (qwen2.5-coder:7b
decode): shared-slice 23.9 → register 19.2 ms/tok (~20%)**, argmax-identical (the per-tile+shuffle dot sum reorders
vs sequential, within GEMV float-reduction tolerance). CUDA-first (warp==32 + `Warp.Shuffle`, D%16==0); other
backends keep the shared-slice per-query (default OFF → opt-in, master behavior unchanged). PMT GGUFDecodeKVCache
green (CUDA register-incremental == full-recompute) + default sweep unaffected. WebGPU-subgroup extension is the
next step (the bigger win there — avoids workgroup memory).

### Fused SwiGLU (SiLU-gated MLP activation, dispatch reduction)

**Fused the SiLU MLP activation into ONE kernel.** The SwiGLU path emitted three elementwise nodes per layer —
`Sigmoid(gate)` → `Mul(gate, sig)` → `Mul(silu, up)`. New `SwiGLU` op/kernel computes `(gate · sigmoid(gate)) · up`
in a single pass (3 dispatches/layer → 1 = **56 fewer dispatches/decode-step**; biggest on WebGPU dispatch overhead,
continuing the transpose-fusion theme). **Bit-identical**: the sigmoid clamps (>80→1, <-80→0) match `SigmoidInPlaceImpl`
and the multiply order `(gate·sig)·up` matches the two-Mul chain. Elementwise gather (no scatter) → WebGL-safe.
Decode node count 591→535 (qwen2.5-coder:7b; Sigmoid + 56 Mul folded out). PMT GREEN all 6 backends:
GGUFDecodeKVCache 8/8 (the tiny-llama test model uses SiLU → exercises SwiGLU, incremental == full-recompute
byte-identical) + Attn 92/92; qwen 16-tok decode byte-identical. (gemma's GeGLU `Gelu+Mul` left as a follow-up.)

### Consume ILGPU 4.16.0 (CUDA graph API + Wasm large-local-array fix)

Bumped `SpawnDev.ILGPU` 4.15.1 → **4.16.0** (Geordi's stable, forks 2.1.0): rolls up the CUDA graph capture API
(`CudaStream.BeginCapture/EndCapture`, `CudaGraph`/`CudaGraphExec`, `Accelerator.WithDefaultStream`) + the device-
local dynamically-indexed `new T[N>32]` codegen fix now correct on **all 6 backends incl Wasm**. Verified on the ML
lane: GGUFDecodeKVCache 8/8 + qwen decode byte-identical, no regression. Unblocks Example 04's `GGUF_DECODE_GRAPH_PROBE`
(decode CUDA-graph capture/replay probe) + the new `GGUF_PTX_PROBE` (dumps the dp4a GEMV PTX to verify `ld.v4.b32`).

### Transpose-fusion step 3: seq-major KV-cache — ZERO transpose nodes (universal)

**Eliminated the last 56 K/V PRE-attention transposes — the decode graph now has ZERO `Transpose` nodes (703→591,
all 112 gone across steps 1-3).** The KV-cache store flips from head-major `[kvHeads, maxSeq, hd]` to **seq-major
`[maxSeq, kvHeads, hd]`**, so the per-step K/V (already seq-major from the dropped transpose) write as ONE
contiguous copy (`WriteAsync`, was a per-head strided loop) and the live region is contiguous for the repack
(`PackedAsync`). New `seqMajorKV` mode (kernel param `p[13]`): all 7 attention variants read K/V with
`kBase = kvHead·kvHeadStride + kv·kvTokenStride` — seq-major (headStride=hd, tokenStride=kvHeads·hd) or the
existing head-major (contiguous `SKV·hd` / strided `p[10]`). K/V read is a GATHER (no WebGL scatter issue). The
WebGL+bf16 fallback packs seq-major + reads via the contiguous kernel with `seq_major_kv`. Set by the GGUF builder
(`EmitAttnHead(skipTranspose)` for K+V + `seq_major_kv` attr); decode preserves the attr (GraphExecutor copies
node.Attributes). PMT GREEN all 6 backends (GGUFDecodeKVCache 8/8 incl WebGL+bf16 fallback + Attn 92/92);
qwen2.5-coder:7b 16-tok decode byte-identical. Transpose-fusion lever COMPLETE.

### Transpose-fusion step 2: drop the Q pre-attention transpose (universal)

**Eliminated the per-layer Q PRE-attention `Transpose[0,2,1,3]` (another 28 dispatches+copies/decode-step).**
Symmetric to step 1 but on the READ side: new `seqMajorQ` mode (kernel param `p[12]`) makes FusedAttention read Q
with the seq-major base `(sq*BH+bh)*D`, so `EmitAttnHead(..., skipTranspose: true)` for Q drops its transpose and
feeds the post-RoPE `[1,seq,heads,hd]` tensor straight in. Independent of `seqMajorOut` (step 1, the output side) —
both set together by the GGUF builder now (`seq_major_q` attr). K/V keep their transposes until step 3 (the
KV-cache store must go seq-major). **Decode Transpose nodes 84→56 (56 = the remaining K+V pre-transposes).** PMT
GREEN all 6 backends (GGUFDecodeKVCache 8/8 + Attn 92/92); qwen2.5-coder:7b 16-tok decode byte-identical.

### Transpose-fusion step 1: drop the post-attention transpose (universal)

**Eliminated the per-layer post-attention `Transpose[0,2,1,3]` (28 dispatches+copies/decode-step, universal).**
FusedAttention output was heads-major `[1,heads,seq,hd]`, then a real Transpose kernel → `[1,seq,heads,hd]`, then
the head-merge Reshape. New `seqMajorOut` mode (kernel param `p[11]`) makes FusedAttention write its output
**directly seq-major**, so the graph drops the transpose and the Reshape (native CopyFrom) consumes the attention
output as-is. Universal + WebGL-safe: the 5 group-cooperative variants scatter to the seq-major base; the 2
per-element variants (the WebGL path) instead enumerate `idx` in seq-major order so each thread writes its OWN
slot (one store per thread — no scatter, which WebGL's Transform-Feedback forbids). Set unconditionally by the
GGUF graph builder (`seq_major_out` attr); the SafeTensors builder + the softmax→matmul fusion keep the default
heads-major path. **Decode node count 703→675 (−28/step); biggest on WebGPU (each transpose = a dispatch + a full
copy).** PMT GREEN all 6 backends: GGUFDecodeKVCache 8/8 (incremental == full-recompute, byte-identical incl
WebGL) + Attn oracle 92/92 (default path intact); real qwen2.5-coder:7b 16-tok decode byte-identical. Next
(steps 2-3): the 84 remaining PRE-attention Q/K/V transposes (needs the KV-cache store to go seq-major too).

### Universal barrier-free per-query attention (WebGPU prefill win) + Reshape native-copy

**Barrier-free per-query fused attention — the universal (esp. WebGPU) prefill win.** Prefill is ~94% attention
at long context, and WebGPU/WebGL were stuck on the per-element kernel (O(n²·D²), D× redundant Q·K dot) because
the grouped kernel's workgroup reduction is ~75× slow on Tint/Dawn. New `FusedAttentionPerQueryStridedImpl`: one
thread per (bh, sq), computes the dot ONCE and accumulates all D outputs in its own slice of workgroup shared
memory — no `Group.Barrier`, no reduction — byte-identical to the per-element kernel. It's the non-grouped path on
every backend **except WebGL** (no workgroup shared memory → keeps per-element; also a multi-store-per-thread that
WebGL's Transform-Feedback can't do). Wired for both the GGUF-strided (`ForwardStrided`) and contiguous (`Forward`)
paths. **Measured (8h×256×256×128): WebGPU per-element 18258ms → per-query 265ms = ~69×; Wasm 16×; CUDA prefill
~5×.** PMT GREEN all 6 backends (GGUFDecodeKVCache 8/8, attention oracle 92/92); decode byte-identical. (A
dynamic-D *local-memory* accumulator was tried on Geordi's LowerArrays fix and measured ≈ tie / CUDA-slower vs the
shared slice — reverted; true registers need D-specialized unrolling, a follow-up.)

**Reshape → native `CopyFrom` instead of a `Scale(×1)` kernel dispatch.** `ReshapeOperator` only relabels
dimensions (identical element order) but was copying via a `Scale(×1)` shader dispatch (~112×/decode step on
qwen). Now a native device→device `CopyFrom` (WebGPU `CopyBufferToBuffer`; queue-ordered on every backend) — drops
~112 shader dispatches/step to native copies, biggest on WebGPU's dispatch overhead. Verified CUDA byte-identical
+ GGUFDecodeKVCache 8/8 + Attn 92/92.

**128-bit vectorized weight load in the dp4a Q4_K decode GEMV.** `GemvDp4aQ4_KImpl` read its 8 nibble-words per
t-unit as 8 scalar `ld.b32`. Each t-unit's 8 words are two 16-byte-aligned chunks, so reading each as a `W16`
struct-of-4-ints via `BaseView.Cast<W16>().AsAligned16()` makes ILGPU's PTX backend emit a single 128-bit
`ld.v4.b32` (= SASS `LDG.E.128`) per 4 words — weight load-issue cut 4× (the llama.cpp MMVQ bandwidth level).
PTX-verified (2× `ld.v4.b32`, was 8 scalar); bit-identical (PMT `Gemv_M1_Dp4a` 14/14, qwen 12-tok byte-identical).
RTX 4070 kernel A/B: Q4_K dp4a GEMV 266→292 GB/s (+10-16% MLP shapes), 148→238 (+61% attn-proj), ~53→58% of peak.
(E2E decode unchanged within noise — the GEMV is a fraction of the 703-node step; next GEMV lever = 4-warps-per-row.)

(Also this cycle, shipped earlier: RMSNorm cooperative parallel reduction; dp4a int8-activation GEMV 4-warps/block
(CUDA); Example 06 `/api/show` + `run-pi.bat`.)

### Example 06 server: interactive bounds (fast model + capped context/output)

**Made the Claude-CLI experience usable on a slow local engine.** `run-claude-cli.bat` now defaults to
**qwen2.5-coder:7b** (~90ms/tok — the fast interactive pick; gemma4:12b is 12B/slower and has a separate
large-context decode bug) and sets bounds so no request runs for minutes: `OLLAMA_NUM_CTX=8192` (agentic
clients send ~38K-token prompts; we cap/tail-truncate — smaller = faster first token) and
`OLLAMA_MAX_OUTPUT=1024` (hard output cap, env-configurable; at ~90ms/tok ≈ 90s worst case vs ~6 min at the old
4096). Verified: qwen2.5-coder:7b on a moderate Claude-Code-shaped request (system-array + tools, non-stream)
answers "The capital of France is Paris." in **2.4s with `stop_reason=end_turn`** (stops cleanly). The huge-
prompt edge (38K truncated to ctx can break the chat structure → the model rambles to the cap) is now bounded
by the output cap rather than open-ended; cleaner truncation + engine speed are the follow-ups.

### Example 06 server: stream the tools path (fix Claude CLI "API error")

**Claude CLI got "API error" on the first real message and the GPU stayed pegged for minutes.** Claude CLI
ALWAYS sends its toolset, and the `/v1/messages` handler routed any request with `tools` to **buffered (fully
non-streaming) generation** — so even with `stream:true`, nothing was sent until the entire response finished
(a large agentic prompt's prefill + up to MaxOutputTokens is minutes). Claude got zero data → time-to-first-
token timeout → "API error" → retries piled up; and the buffered generation ran to completion after Claude
disconnected (pegged VRAM). Fix: the tools+stream path now **streams text deltas live** (SSE opened immediately,
`message_start` first → time-to-first-byte ~14ms verified), holding back only a partial `<tool_call>` suffix so
tool markup never leaks, and emits `tool_use` blocks at the end. Streaming also makes a client disconnect ABORT
generation (the SSE write throws → generation stops → GPU frees). Non-stream tool requests still buffer + format
tool blocks (unchanged). Verified: tools+stream returns a correct streamed answer with immediate TTFB.

Also: a **client-canceled request is now handled gracefully** — when the client closes the connection (an
agentic frontend dropping a queued auxiliary request, or timing out waiting for the single generation gate
behind a longer request), the server logs a benign "client-canceled" instead of a scary `EXCEPTION`/500. The
generation gate is released cleanly. (True *concurrent* serving of multiple requests on one GPU needs
continuous batching — tracked as the v-next concurrency feature; until then requests serialize on the gate and
the practical lever is generation speed.)

### Example 06 server: fix Claude CLI cold-start (pre-load the model)

**Claude CLI failed to connect to the Ollama-replacement server** — the request log showed every startup
`/v1/messages` throwing `OperationCanceledException` in `ModelRegistry.AcquireAsync`. Root cause (diagnosed
from the captured traffic + reproduction, not guessed): the first request lazily loads the multi-GB model
**while holding the single generation gate**, and Claude CLI fires several requests at once on startup (title +
main + warmup) — they pile up behind the load and Claude cancels them (the client abort = `RequestAborted`).
Once loaded, everything works (200s, coherent answers, concurrent requests serialize cleanly — all verified).
Fix: the server **pre-loads a model at startup** (`OLLAMA_PRELOAD=<model>`) before it begins listening, so a
client that waits for `/api/version` never races the load; `run-claude-cli.bat` sets `OLLAMA_PRELOAD` and now
polls `/api/version` for readiness instead of a fixed 10s sleep. Verified: pre-load (~4s), readiness gating,
title (`json_schema`/`output_config` shape), and a realistic main request (system-as-array, SSE) all work.

### Decode GEMV scale-cache (Q4_K M=1, the per-token path)

**The M=1 dequant GEMV (run for every decoded token) cached its Q4_K sub-block scales.** A direct comparison
against Ollama (same qwen2.5-coder-7B-Q4_K_M blob, RTX 4070) showed decode is the dominant gap (~120ms/tok vs
Ollama's ~12ms); an isolated bench localized it to the M=1 GEMV running at only ~34 GB/s (~7% of the card's
~504 GB/s). The Q8_0 GEMV (trivial dequant) ran at ~86 GB/s on the same path → the limiter was the per-element
6-bit `get_scale_min_k4` extraction (ALU), not bandwidth. Fix: the 8 sub-block `{d·sc, dmin·mn}` of a Q4_K
block are now decoded ONCE per block into shared (8 cooperating threads), and the per-element work is a nibble
fetch + one multiply + one subtract (`DecodeQ4KNibble`). **Q4_K GEMV ~34 → ~51 GB/s (~1.5×); qwen decode steps
~120 → ~90 ms.** Bit-identical (qwen decode tokens + logits unchanged; `GemvTests` oracle green on all 6
backends). The remaining gap to Ollama is a deeper GEMV-structure / occupancy issue (even trivial-dequant Q8_0
caps at ~17% bandwidth here) — tracked.

### KV-tiled grouped attention (unbounded SKV for long prompts)

**`FusedAttentionKernel` now handles unbounded SKV via a KV-tiled grouped kernel.** The single-pass grouped
kernel holds all scores in shared memory, so it was capped at SKV ≤ 4096 — beyond that (8k–16k agentic prompts)
attention fell back to the per-element kernel, which recomputes the D-length Q·K dot per output dim (D-fold
redundant) and is O(seq²): catastrophically slow at long context. The new tiled kernel processes KV one
512-block at a time (scores for just one block resident), so SKV is unbounded; each thread keeps one online
softmax shared across its ≤4 owned output dims and the per-kv recurrence runs in order — **bit-identical** to
the single-pass kernel and the per-element reference. Dispatch is gated by SKV: ≤ 4096 keeps the faster
single-pass kernel (fewer barriers, no per-kv owned-dim branch — verified no regression, ~1.22 s
FusedAttention @1081 tok), above it uses the tiled kernel. A >4096-token prefill that previously fell back now
runs the grouped path. New PMT config (SKV=5000, multi-block) in `FusedAttention_Grouped_MatchesPerElement`
asserts the tiled kernel matches per-element on all 6 backends. Opt-in via the same
`EnableGroupedAttention` / `GGUF_ATTN_GROUP` flag; non-browser-GPU (browser keeps per-element).

### Last-position-only logits (prefill LM-head as an M=1 GEMV)

**`GGUFGraphBuilder.EnableLastPositionLogits`: at prefill the LM head computes logits for ONLY the last
sequence position instead of all prompt positions.** For autoregressive generation only the last token's
logits are sampled, so computing the rest is pure waste. A `Slice` node (axis=1, start=-1) on the final hidden
state before output_norm turns the vocab projection — qwen's single biggest prefill node — from an M=seq GEMM
into an M=1 GEMV (~0 ms). Resolved against the concrete seq length each shape-recompile, so it's correct at any
prefill length and a no-op at seq=1 decode. The win **scales with prompt length** (at 16k context the logits
node would be seconds → ~0). Token-identical: both generation consumers (`GgufGenerator`, Example 04) already
read only the last position; verified bit-identical generated tokens + logits on qwen2.5-coder (KV-decode and
large-prefill) and gemma4 (incl. the final-logit soft-cap on the sliced output). New PMT test
`GGUFLastPositionLogits_MatchesFullLastPosition` (sliced last row == full-recompute last position, argmax-strict)
green on all 6 backends. Opt-in (env `GGUF_LAST_POS=1`); library-default off (the GGUF graph's all-position
logits are still available for eval/perplexity). Example 06 server opts in.

### Metadata-cached dequant GEMM + two cross-backend dequant-path fixes

**`FusedDequantMatMul` register-blocked Q4_K AND Q6_K GEMMs now cache per-column block metadata once per K-tile.**
An isolated GFLOPS benchmark (Example 04 `GGUF_GEMM_BENCH=1`, RTX 4070, qwen MLP shapes @M=1081) localized the
prefill MatMul ceiling: the f32 register-blocked GEMM hits **~5700 GFLOPS** (≈20% of the card's f32 peak — the
codegen is fine), while the Q4_K dequant version was **~2294 GFLOPS** — the dequant-on-load was 2.5× overhead.
The B-tile load re-decoded each block's fp16 d/dmin + 6-bit sub-block scale **per element**. A K-tile (16 deep,
16-aligned) is provably within one Q4_K sub-block (and one Q6_K scale group of 16), so each column's folded
products (`{d·sc, dmin·mn}` for Q4_K, `d·sc` for Q6_K) are now decoded **once per K-tile** into shared memory;
the per-element load is a quant fetch + a multiply (+ a subtract for Q4_K). **Result: Q4_K ~2294 → ~4268
GFLOPS (~1.86×); Q6_K ~4460 GFLOPS, at parity with Q4_K (the Q6_K logits projection is qwen's single biggest
prefill node).** Bit-identical (A/B logits match the prior register-blocked exactly; tokens identical to the
per-element oracle).

Two pre-existing dequant-path defects surfaced by new register-blocked + multi-row oracle tests (the old oracle
used M=2 with MultiRowGemm off, so neither opt-in prefill path was ever unit-tested) and fixed:
- **CPU backend:** the register-blocked kernel launches 256-thread groups, but ILGPU's CPU accelerator caps a
  group dimension at 64 → it threw `Invalid group dimensions`. Now gated on `MaxGroupSize.X >= 256`; CPU falls
  back to the multi-row kernel (group 64).
- **Wasm backend:** the multi-row Q4_K/Q6_K kernels' device-local `float[]` accumulator **miscompiled on the
  ILGPU Wasm backend** (correct on the other 5; wrong only on Wasm). Root-caused by Geordi to two ILGPU Wasm
  codegen bugs (no `LowerArrays` pass + a Local-alloca aliasing onto shared memory), both **fixed in
  SpawnDev.ILGPU 4.15.1**. This project now references 4.15.1 and the kernels use the clean parametric
  `new float[GemmMTile]` array again (the temporary scalar-unroll workaround is removed) — verified green on all
  6 backends (PMT 54/54).

New PMT tests `FusedDequantMatMul_{MultiRow,RegBlocked}_MatchesOracle_{Q4_K,Q6_K}` (M=40 multi-row + M=80
register-blocked, non-tile-aligned dims) — green on all 6 backends.

### Grouped-per-query fused attention (prefill attention win)

**`FusedAttentionKernel` grouped-per-query path: each Q·K score is computed ONCE instead of once per output
dim.** The per-element kernel launches one thread per `(head, query, dim)` output and recomputes the full
D-length Q·K dot for every output dim — D-fold redundant (D=128 → 128×). After the dequant-GEMM landed this
made FusedAttention ~70% of long-prompt prefill. The grouped kernel runs one thread GROUP per `(head, query)`:
phase 1 computes each score once into shared `scores[]`, phase 2 has each thread own a slice of the D output
dims and replay the IDENTICAL online-softmax recurrence per dim reading the shared score. Because the
per-output-element math is reproduced operation-for-operation (same dd-order dot, same Max/Exp recurrence, same
sink epilogue), the result is **BIT-IDENTICAL** to the per-element kernel.
- **Measured (qwen2.5-coder Q4_K_M, RTX 4070, 1081-token prefill): FusedAttention 17.8s → 1.2s (~14.5×,
  72.3% → 15.2% of prefill); total prefill 24.6s → 8.1s.** MatMul is again the dominant node.
- **Verified:** A/B byte-identical generated tokens AND logits on qwen2.5-coder + gemma4 (head_dim 128 and 256,
  GQA, causal + sliding-window, custom scale, bf16 strided KV-cache path). New PMT test
  `FusedAttention_Grouped_MatchesPerElement` asserts grouped == per-element across all 6 backends (42/42 green);
  grouped runs on CPU/CUDA/OpenCL/Wasm, falls back to per-element on WebGL (no workgroup shared memory) /
  WebGPU (slow workgroup reduction) and for SKV beyond the shared cap.
- **Opt-in** (`FusedAttentionKernel.EnableGroupedAttention` / env `GGUF_ATTN_GROUP=1`); library-default off
  pending the full sweep (mirrors `EnableMultiRowGemm`). Example 06 server opts in. Huge-context prefill
  (SKV > 4096) still uses the per-element kernel — kv-tiled flash attention is the follow-up.

### Ollama-compatible inference server (Example 06) + general generation core

**New library generation core, plus a drop-in Ollama-replacement Example so prebuilt agentic frontends
(Claude CLI, Pi, Codex, OpenCode, …) can use native-GPU GGUF inference.**

Library:
- **`SentencePieceStreamingDecoder`** (+ `SentencePieceTokenizer.TokenToBytes`) — stateful UTF-8-safe
  incremental detokenizer for streaming; holds incomplete multi-byte sequences until complete. Also fixes
  a latent bug where `Decode` reinterpreted multi-byte byte-fallback glyphs as Latin-1 (mojibake). Verified
  all 6 backends (PMT) incl. a `é = <0xC3><0xA9>` case.
- **`GgufGenerator`** — architecture-agnostic generation on `InferenceSession`: incremental KV-cache decode +
  sampling + the streaming detokenizer + stop handling (EOS / stop token ids / **arbitrary stop strings**,
  with held-back tails so partial stop strings never leak). Reproduces the gemma4 pipeline byte-identical;
  stop-string truncation verified.
- **`ChatTemplates`** — multi-turn token-level chat-prompt builders (ChatML, Llama 3, gemma4) emitting
  structural markers as single control-token ids, dispatched by `DetectChatFormat` from the model's own
  `tokenizer.chat_template`. (Text only; tool_calls + full Jinja2-from-GGUF rendering are follow-ups.)

Example `06.OllamaServer.Console`:
- Reads **Ollama's model cache** (`~/.ollama/models`) zero-copy — serves the GGUF blobs Ollama already
  pulled (verified 17/17 models). ASP.NET Core/Kestrel host on :11434.
- Three client protocols, all verified end-to-end against gemma4 from the cache: OpenAI
  (`/v1/chat/completions` SSE, `/v1/models`), Ollama-native (`/api/chat`, `/api/generate` NDJSON,
  `/api/tags`), and **Anthropic Messages** (`/v1/messages` SSE + `/v1/messages/count_tokens`) for Claude CLI.

Known (testbed surfaced these): qwen2 GGUF weight load FailFasts (`Index/Extent out of bounds`) — a loader
bug to fix; general Jinja2-from-GGUF templating + tool-calling are the next increments.

### Single-pass fused RMSNorm + SpawnDev.ILGPU 4.15.0

**RMSNorm is now single-pass (one group per row) on every backend with a group — fusing the two-pass stats +
apply into ONE dispatch (no second dispatch, no invRms global round-trip, no scratch).** Thread 0 of each group
computes the row's invRms with the EXACT same f64 sum-of-squares as the old stats pass (so the result is
byte-identical — zero precision drift), then the whole group applies the normalization in parallel. WebGL (TF,
no shared-mem group reduction) keeps the two-pass (with the reusable invRms ring below). This was previously
blocked by the SpawnDev.ILGPU WGSL `_uf_group_iter` redeclaration bug (two `Grid.IdxX` `LoadStreamKernel`s
colliding on WebGPU) — now confirmed FIXED: MatMul's tiled kernel + this RMSNorm group kernel both run on
WebGPU (Norm 194/0). Verified byte-identical: PMT `Norm` + `GGUFDecodeKVCache` decode-equivalence + gemma4-12b
identical tokens, all 6 backends.

**Bumped SpawnDev.ILGPU 4.14.2-local.1 → 4.15.0** (Wasm SIMD128 auto-vectorization with a byte-identical scalar
path; all in-register quant decoders single-exit/branchless — extends the WebGL/GLSL multi-exit-decode fix to
FP8 E4M3/E5M2).

### RMSNorm invRms scratch from a reusable ring (no per-token alloc / leak)

**RMSNorm's two-pass `invRms` scratch now comes from a fixed reusable ring instead of a fresh per-call
`Allocate1D` that was never freed until `Dispose`.** Each RMSNorm call allocated a rows-sized invRms buffer and
appended it to a list released only at `Dispose` — for a 48-layer gemma4 decode (~6 RMSNorm/layer) that is ~288
tiny GPU buffers per token accumulating for the entire generation (a real, if small-per-item, leak the code
comment acknowledged). The invRms ring (64 reusable buffers, each grown to the max rows it has seen) eliminates
the per-call allocation AND the unbounded growth; a slot is reused only after 64 calls — far past the
two-dispatch (Pass 1 → Pass 2) lifetime of any one call's invRms — so the race the per-call alloc avoided cannot
return. The two-pass math is byte-identical (no precision change). Verified: PMT `Norm` + `GGUFDecodeKVCache`
decode-equivalence + gemma4-12b byte-identical tokens, all 6 backends.

NOTE: the deeper single-pass (fuse stats + apply into one dispatch, dropping the second dispatch + the invRms
round-trip) is now DONE — see the single-pass fused RMSNorm entry above. The `_uf_group_iter` WGSL redeclaration
bug that previously blocked a second `Grid.IdxX` `LoadStreamKernel` on WebGPU is fixed/stale (MatMul's tiled
kernel + the RMSNorm group kernel coexist on WebGPU, Norm 194/0).

### FusedAttention params buffer ring pre-allocated (no per-call alloc)

**`FusedAttentionKernel` reuses a pre-allocated params-buffer ring instead of `Allocate1D` per call.** Each
attention dispatch built its tiny (10-11 int) params buffer with a fresh `Allocate1D` (+ dispose-on-overwrite)
— ~48 attention nodes/token → ~48 tiny GPU allocations per token. The ring slots (still RingSize=64, so a slot
isn't reused until well past any unflushed batch) are now each allocated ONCE at a fixed size and refilled via
`CopyFromCPU`; the kernel reads only the used prefix. Same upload, no per-call allocation. Attention results
unchanged (PMT `Attention` 122/0 all 6 backends).

### Hoist the per-token executor refcount/constant rebuild out of RunAsync

**`GraphExecutor.RunAsync` no longer re-walks the whole graph every token to rebuild the buffer-recycling
refcounts + the runtime-constant map.** Each decode step rebuilt, over all ~1400 nodes: the refcount map (a full
node-input walk), the graph-output HashSet, and the constant-output set (a LINQ `Constant` scan + a node walk to
strip stale compile-time constants) — O(nodes) CPU per token, the super-linear per-node residual that forced
multimodal prefill to go token-by-token. Since the executor's graph is fixed (`readonly`; recompile builds a NEW
executor), these are now precomputed ONCE (`EnsureRunTemplates`): a base refcount template (node inputs + graph
outputs + weights pinned to `int.MaxValue`) and a clean-constants map (compile-time constants with
non-Constant-node outputs pre-stripped). Each run clones the templates and pins only that call's inputs —
byte-identical result, without the per-token node walks / LINQ. Verified: `GGUFDecodeKVCache` decode-equivalence
(incremental == full recompute) + gemma4-12b greedy generation byte-identical (CUDA) + the inference Pipeline
sweep green on all 6 backends. The sync `Run()` path (non-decode) is unchanged.

### FusedAttention reads the bf16 KV store directly (no per-token repack)

**GGUF decode attention now reads the `[kvHeads, maxSeq, hd]` KV store DIRECTLY in its native bf16/f32 type,
maxSeq-strided — eliminating the per-token O(history) repack + bf16→f32 widen.** Previously every decode token
re-converted the ENTIRE K/V history (each layer, each token) from the bf16 store into a fresh contiguous f32 pack
for FusedAttention — O(history) memory-bandwidth per token, growing with context (the contiguous
`[kvHeads, totalLen, hd]` pack layout shifts every token, so it can't be appended incrementally). New
`FusedAttention.ForwardStrided<T>` reads K/V in their native type (`BFloat16` / `float`) with in-register
`PrecisionConvert` (branchless — the same read-native-convert-in-register philosophy as the low-p MatMul/FusedLinear
work) and an explicit per-head stride, so the cache exposes its store directly (`GGUFDecodeKVCache.StoreK/StoreV`)
and the per-token KV work drops to O(1) (just writing the new token). The existing f32-contiguous FusedAttention
kernel/`Forward` (SD / ONNX attention) is UNTOUCHED. Per-token KV cost is now flat in context length, not linear.

Verified: `FusedAttention_Strided_MatchesReference` (f32 anchor byte-identical to the existing kernel + bf16 +
maxSeq-strided store, all with GQA + causal + sliding-window + kvOffset) + `GGUFDecodeKVCache_IncrementalMatchesFullRecompute`
(incremental decode == full recompute, F32 + BF16) green on all 6 backends; gemma4-12b greedy generation
byte-identical to the pre-change tokens (CUDA). NOTE: WebGL's sub-word (bf16) kernel read of the large strided
store mis-addresses (an ILGPU WebGL backend limitation — f32-strided + all 5 other backends incl. WebGPU are
byte-exact), so WebGL+bf16 falls back to the existing repack — correct, just the old O(history); surfaced to
Geordi for the durable WebGL fix.

### GGUF decode pipelines enable CacheShapeReadbacks

**`GgufTextGenerationPipeline` and `Gemma4MultimodalPipeline` now set `CacheShapeReadbacks = true`.** The flag
(designed for exactly this fixed-shape decode loop) was never enabled on the gemma4 decode path, leaving two
decode-loop wins off: (1) per-step output-buffer recycling (the prior step's logits buffer is returned to the
pool before the next rent, so the same-shape output reuses it — without this, long generations accumulate ~13
fresh buffers/step and OOM), and (2) the warm shape-readback cache (skips the GPU→host round-trips for
shape-derived values once they're proven stable — the browser-readback latency win). The cache self-validates
(probe→stable→finalize, falling back to live readback for anything not proven stable), and both loops consume
each step's logits (greedy argmax) before the next step, satisfying the output-recycling contract. Verified
decode-equivalent: gemma4-12b greedy generation is byte-identical with the flag on vs off (same tokens, CUDA).

### FusedLinear register-blocked path for native low-precision weights (+ SiLU/ReLU)

**The fused MatMul+bias+activation path now register-blocks native low-p weights and supports SiLU/ReLU.**
`FusedLinear` (the GraphOptimizer fuses MatMul+Add+activation into it — the SD ResNet/FFN + LLM decoder-FFN
lever) had a register-blocked variant only for **f32** weights and only **None/GELU**; a fused fp16/bf16 linear
(SD's UNet/VAE) fell to the per-element `ForwardLowP`, forfeiting tiled throughput (this is the SD-specific
follow-on flagged when the MatMul-operator low-p reg-block shipped). New `FusedRegBlockedLowPActivation<T>` is the
f32 register-blocked FusedLinear with the weight decoded to float ONCE on the shared-mem load (`PrecisionConvert`,
amortized over the 4× register reuse) and bias+activation fused in the write-back; `ForwardLowP` routes `M,N ≥ 64`
there (same gate as the f32 path → M small / CPU / WebGL fall back to per-element). `FusedActivate` extended to
ReLU + SiLU, and the **f32** register-blocked gate extended to ReLU/SiLU too — so f32 SiLU FusedLinears (SD's
ResNet/FFN) also get the tiled kernel, not just None/GELU. Verified: `FusedLinear_LowP_RegBlocked_LargeMatchesReference`
(BFloat16 + Half × None/ReLU/GELU/SiLU, partial-tile dims) + `FusedLinear_Silu_RegBlocked_LargeMatchesReference`
(f32) + the existing FusedLinear regression green on all 6 backends (PMT `FusedLinear` 56/0). SD-Turbo (seed 42)
end-to-end went ~12.1 s → ~10.9 s on CUDA (the fused fp16 linears now tile; the rest is conv/attention-bound),
image still a real PASS (lumStd 114.6).

### SpawnDev.ILGPU 4.14.2 + MXFP4 scale single-source-of-truth decode

**Migrated to SpawnDev.ILGPU 4.14.2-local.1** (Fork / Algorithms.Fork `2.0.41`) — the WebGL fix for the
multi-exit `RawBitsToFloat` GLSL explosion (this consumption surfaced it: a multi-exit decode inlined before a
loop made the WebGL/GLSL structurizer duplicate the loop continuation per branch arm, blowing the MXFP4 kernel
to 76,876 GLSL lines / depth-56 → shader compile-fail). Geordi made `Float8E8M0Extensions.RawBitsToFloat` and
`Float4E2M1Extensions.RawBitsToFloat` single-exit / branchless (value-identical), so the MXFP4 kernel compiles.

**MXFP4 scale decode now composes the verified library E8M0 primitive (element AND scale).** Completing the MXFP4
single-source-of-truth story (the FP4 element was already composed; the scale was still inline): the shared
power-of-two block scale — `FusedDequantMatMul` GEMM + M=1 GEMV `DecodeMXFP4Element`, `FusedDequantGather`, and the
CPU `GGUFModel` full-dequant / per-row paths — now decodes through `ILGPU.Float8E8M0Extensions.RawBitsToFloat`
(OCP `float8_e8m0fnu`: `2^(e-127)`, `e==0xFF→NaN`; pure bit-math, transpiles on all 6 backends, block stays
packed). The inline `E8M0ToFloat` wrapper (`MathF.Pow(2f, e-127f)`) and the two CPU-path `MathF.Pow` sites are
deleted. Value-identical on every real MX scale byte (`e` in `1..254`; differs only at the degenerate `e==0xFF`,
where the library is spec-correct NaN). One verified decode for the MXFP4 element AND its scale. PMT `MXFP4` 20/0
on all 6 backends (incl. WebGL, now that the library decode compiles there).

### Register-blocked GEMM for native low-precision weights

**`MatMulLowPWeight` now uses the register-blocked tiled kernel for large matrices, not the per-element kernel.**
A native low-p weight (fp16 / bf16 / FP8) kept the memory win but forfeited GEMM throughput — every
`MatMulLowPWeight<T>` ran the simple one-result-per-thread kernel. New `RegisterBlockedMatMul.MatMulLowPWeight<T>`
(`RegBlockedLowPImpl<T>`) is the same 64×64-tile / 4×4-register GEMM as the f32 path, with the weight decoded to
float ONCE as it stages into the float shared-memory tile (`PrecisionConvert`) — so the decode is amortized over
the 4× register reuse and the hot register-block math is byte-identical to the f32 kernel (16 results/thread vs 1).
`MatMulKernel.MatMulLowPWeight` routes `M,N ≥ 64` here (the same gate as the f32 `MatMul`, so M==1 GEMV and
CPU/WebGL fall back to the per-element kernel). Verified: `F16_MatMulLowPWeight_RegBlocked_LargeMatchesReference`
(BFloat16 + Half, partial-tile dims, matches the low-p-weight fp32 reference) green on all 6 backends (PMT `F16`
98/0). NOTE: this covers the **MatMul-operator** low-p path; SD's fused MatMul+bias+activation linears go through
`FusedLinear` (per-element low-p), so extending the FusedLinear register-blocked path to low-p weights is the
follow-on for the SD-fused-linear throughput. (SD-Turbo end-to-end timing was not measurable this session — the
hub/WebTorrent model load was failing on a transient network condition.)

### Conv2D / ConvTranspose2D accumulate in f32 (not f64)

**Convolution now accumulates in f32, the ML standard, instead of f64.** Every `Conv2DKernel` variant (NCHW,
NHWC, depthwise, native-low-p-weight) and `ConvTranspose2DKernel` previously accumulated each output element's
`inC*kH*kW` MACs in `double` ("ultimate quality" caution). f64 is far slower on every GPU backend — consumer
cards run f64 at ~1/64 of f32, and WebGPU/WebGL **emulate** it via Dekker (multiple f32 ops per MAC) — so the
conv-heavy SD UNet/VAE paid it on every multiply-accumulate. f32 accumulation's rounding error over the MACs is
~1e-5 relative, far below an 8-bit pixel and within the existing MAC-scaled conv-test tolerance. Verified: Conv2D
+ ConvTranspose2D CPU-reference tests **164/0 on all 6 backends**; SD-Turbo (seed 42) output is **perceptually
identical** to the f64 baseline (`maxAbsDiff=1/255, meanAbsDiff=0.0007, 0.07% of bytes differ`) and the same run
went **~2.4× faster on CUDA (29.4 s → 12.1 s)**. (The numerically-sensitive double *reductions* in
Norm/Softmax/Stats kernels — variance, softmax-sum — are intentionally left in f64; only the conv MAC
accumulation changed.)

### GPU argmax greedy decode (no per-token full-vocab readback)

**Greedy next-token selection now runs on the GPU and reads back one int, not the ~1 MB vocab row.** Both decode
pipelines (`GgufTextGenerationPipeline`, `Gemma4MultimodalPipeline`) previously copied the entire last-position
logits row (~262K floats) to the host every token and ran a CPU argmax (`TextGenerationSampler.Greedy`). The new
`GpuArgMax` kernel does a parallel partial-argmax on the GPU — P threads each scan a strided slice and emit one
interleaved (value, index) pair, combined on the host over P (~1024) entries — so the per-token transfer drops
from `vocab*4` bytes to `~P*8` bytes in a single round-trip and the host scan from `vocab` to `P` (the latter
matters most in WASM, where a 262K single-threaded argmax per token is real work). No shared memory / barriers, so
it runs on all 6 backends including WebGL; tie-break is the LOWEST index, byte-identical to the CPU greedy path, so
greedy tokens are unchanged. The full-vocab readback is kept only for sampling (top-k / top-p) and repetition
penalty, which need the whole distribution on the host. Reused partial buffer (no per-token GPU alloc).
`GpuArgMax_MatchesCpuGreedy_VariousSizes` + `GpuArgMax_LowestIndexOnTie` green on all 6 backends (PMT `GpuArgMax`
14/0).

### SpawnDev.ILGPU 4.14.1 migration + FusedLinear native low-precision weight support

**Migrated to SpawnDev.ILGPU 4.14.1 (nuget.org stable).** Off `4.14.0` onto `4.14.1` (Fork / Algorithms.Fork
`2.0.40` transitive) - hardens the packed 4-bit tier (the per-backend `[NoInlining]` helper-function
generators now decode `Float4E2M1`/`QInt4`/`QUInt4` correctly on all 6 backends) and adds the new
`Float8E8M0` OCP MX-scale type.

**FusedLinear now supports native low-precision (bf16 / fp16 / FP8) weights.** A linear weight kept NATIVE
low-p by the GGUF loader (no f32 upcast - e.g. gpt-oss attention/output projections, after the 2026-06-19
bf16-native loader) has an EMPTY float `Data` view (its data lives in the typed low-p view). `FusedLinearOperator`
read `weights.Data` unconditionally, and its bounds check uses the SHAPE-derived `ElementCount` (still the real
count for a low-p tensor), so the check passed and the fp32 kernel's `Data.SubView(0, K*N)` on the empty view threw
`Index/Extent X out of bounds` - terminating a gpt-oss-20b forward at its first fused attention/output projection.
The op now branches on `Tensor.DType` (via `LowPWeightDispatch.FusedLinear`) and routes a low-p weight to a new
generic `FusedLinearKernel.ForwardLowP<T>` that reads the weight in its native type and converts to float
in-register (`ILGPU.PrecisionConvert`, no f32 weight temp - Rule 4) with the bias + activation
(None / ReLU / GELU / SiLU) fused, mirroring `MatMulKernel.MatMulLowPWeight<T>`. Verified: gpt-oss-20b CPU forward
now runs end-to-end with finite, non-degenerate logits (`finite=201088/201088`); new
`F16_FusedLinearOperator_RoutesBFloat16Weight` (bf16 None + GELU operator routing) + the fp32 FusedLinear
regression green on all 6 backends (PMT `FusedLinear` 44/0).

**Audited the low-p empty-`.Data` trap across every weight-consuming operator.** MatMul / Gemm / Conv already
branch on `IsLowP` and route to the native path (`LowPWeightDispatch`); FusedLinear was the only real gap (fixed
above). `EinsumOperator`'s GPU matmul fast-path now FAILS LOUD on a native low-p operand - a clear
`NotSupportedException` (route the low-p linear as MatMul/Gemm) instead of the cryptic `Index/Extent X out of
bounds` FailFast - since Einsum has no low-p kernel and its operands are normally both fp32 activations (no current
model exercises it; the guard is defensive). PMT `Einsum` 20/0 unchanged.


**BF16/F16 GGUF linear weights stay NATIVE on load (no f32 upcast).** The GGUF loader upcast every
non-block-quantized weight to f32 at load (`ExtractWeight` → `GetTensorFloat32`), doubling the VRAM and
upload bandwidth of BF16/F16 weights (e.g. gpt-oss attention/output projections, any fp16/bf16 GGUF). Now
a 2-D linear-B BF16/F16 weight is kept in its native 2-byte elements end-to-end: `GGUFGraphBuilder` records
it on a new `GGUFLowPWeight` channel (mirroring the quantized channel — raw bytes or stream offset + dtype
+ a transpose flag, with a presence marker in the float `weights` dict) instead of expanding to `float[]`;
both `InferenceSession` loaders upload the packed bytes, reinterpret (`Cast<byte,T>`), transpose in the
element dtype from the GGUF `[N rows][K]` storage to the declared MatMul-B `[K, N]`, and wrap as a
`Tensor.FromLowP<T>` (the MatMul/Gemm operators already decode it in-register via `MatMulLowPWeight<T>`).
The streaming path is zero-copy (stream → GPU byte buffer → reinterpret → drain before freeing). Halves
these weights' device memory (e.g. a `[vocab, n_embd]` bf16 lm-head stays ~1.16 GB instead of ~2.3 GB).
Norms, biases and the embedding/Gather table stay f32 (tiny, or no native kernel yet). PMT green all 6
backends (`F16_GgufLoad_BFloat16LinearWeight_TransposedNative_MatchesFp32` numerical + bf16 regression
74/0; `GGUFGraphBuilder_BF16Linear_RoutesToNativeLowP` routing).

**Migrated to SpawnDev.ILGPU 4.14.0 (nuget.org stable).** Off the `4.14.0-local.6` feed pin onto the
published `4.14.0` (Fork / Algorithms.Fork `2.0.39` transitive) - the 4-bit / low-precision data-type tier
(true packed `Float4E2M1`/`QInt4`/`QUInt4`, FP8/Half/bf16 parity, plus the kernel-safe raw-bits decode
primitives this release exposes).

**MXFP4 dequant now composes ONE verified FP4 decode.** The GGUF MXFP4 (ggml `GGML_TYPE_MXFP4`, gpt-oss
MoE experts) fused-dequant paths - `FusedDequantMatMul` (GEMM + M=1 GEMV), `FusedDequantGather`, and the
CPU full-dequant / per-row-embedding fallback in `GGUFModel` - now decode each FP4 nibble through the
library primitive `ILGPU.Float4E2M1Extensions.RawBitsToFloat` (bit-exact `ml_dtypes.float4_e2m1fn`, pure
bit-math so it transpiles on all 6 backends, buffer stays packed = Rule-4 no-unpack-on-load). The two
hand-rolled `kvalues_mxfp4` tables (`DecodeMXFP4Kvalue`, `MXFP4Kvalue`) are deleted. The decode is value-
identical: ggml's doubled kvalues `{0,1,2,3,4,6,8,12,..}` × halved scale `2^(e-128)` folds exactly into
the canonical MX form (OCP E2M1 element × E8M0 scale `2^(e-127)`); `E8M0HalfToFloat` → `E8M0ToFloat`. The
independent unit-test oracle remains the literal `RefMXFP4` kvalues table (no tautology). PMT `MXFP4`
(MatMul + Gather + GEMV oracle tests) green on all 6 backends.

### Gemma 4 multimodal chat + selectable-precision decode KV cache + SpawnDev.ILGPU 4.13.0 migration

**Browser model delivery: WebTorrent → OPFS → zero-copy GPU.** The browser gemma4 chat (and the WebTorrent
load path generally) now: (1) streams weights **zero-copy** — `AllocateQuantizedBytesFromStreamAsync` uses
`ArrayView.CopyFromStreamAsync`, which on browser backends pipes each torrent `IJSReadStream` chunk's
`Uint8Array` straight to the GPU via `queue.writeBuffer`, never entering the .NET/WASM managed heap (verified
313 MB distilgpt2, 312 MB zero-copy); (2) PARSES the GGUF header + small non-quantized tensors via an async
gather (`GGUFModel.HydrateNonQuantizedAsync` / `GetTensorRowFloat32Async`) so no synchronous `Stream.Read`
hits the async-only browser stream; (3) PERSISTS to OPFS — the demo wires the WebTorrent client to the OPFS
`IAsyncFS` and calls `RestoreFromStorageAsync` on startup, so a reload reuses the cached pieces instead of
re-downloading (verified: fresh client restores + re-reads from OPFS, no re-download). The `/cache` page lists
live WebTorrent transfers (progress, ↓/↑ share speed, peers, cancel/remove/seed).

**Gemma 4 multimodal CHAT.** `Gemma4MultimodalPipeline.StartChat()` returns a `Gemma4Chat` for multi-turn
conversation — the KV cache is REUSED across turns (each turn prefills only its new tokens, O(new) not
O(whole conversation)), so it stays coherent like llama.cpp/ollama chat. Text + image + audio in any turn.
`InferenceSession.DisableGGUFDecode()` detaches the cache (clears the session reference + resets the cursor)
so a caller never holds a dangling reference to freed GPU buffers. Example 05 is now an interactive chat
console (startup → chat until `/exit`; `/image`, `/audio`, `/reset` commands).

**Selectable-precision GGUF decode KV cache — BF16 now the default.** `GGUFDecodeKVCache` gains a
`KVCachePrecision` option (`F32` | `BF16`). **BF16 is now the default** (~half the KV-cache VRAM — VRAM is
the binding constraint running gemma4:12b's 7 GB weights on a 12 GB card), built on SpawnDev.ILGPU's
first-class `BFloat16` type; the earlier BFloat16 CUDA store/load codegen bug is fixed in 4.13.0-local.4, so
bf16 store/load is correct on CUDA/OpenCL/WebGPU/WebGL/Wasm. F32 (exact) remains available; the regression
suite runs BOTH arms (F32 for a tight layout/RoPE/kv_offset gate, BF16 argmax-strict with bf16 tolerance).
The cache write/read is ONE async path on every backend: a contiguous element-wise f32↔bf16 convert kernel
(write-index == thread-index, so WebGL-Transform-Feedback-safe — no scatter) plus `CopyFromAsync` between the
contiguous scratch and the maxSeq-strided store. `CopyFromAsync` (not sync `CopyFrom`) is what orders the
copy against the producing kernel on the Wasm worker pool — a sync `CopyFrom` of a kernel output silently
races there. Scoped PMT: passes on CUDA/OpenCL/WebGPU/WebGL/Wasm (5/6). The CPU desktop lane is held out by a
separate, tracked SpawnDev.ILGPU CPU-backend async-path deadlock (reproduces on a plain console forward,
before any KV-cache code, and on committed HEAD — DevComms
`tuvok-to-geordi-CopyFrom-silent-wasm-race-and-cpu-decode-hang-2026-06-16`), not by this cache. (This BF16
path also replaces an earlier manual `ushort`+bit-shift version that the WebGL GLSL emitter mis-compiled at
~17% error — the native type is the right fix.)

### WebGL multi-store kernel fixes + SpawnDev.ILGPU 4.12.0 migration

**WebGL Transform-Feedback "one store at the thread's own index" contract.** On the WebGL TF
vertex path a kernel thread may write exactly ONE output element, at its own index — no multi-store
(a per-element loop into a shared output) and no scatter (`out[reindexed] = in[thread]`). Violations
land only one store per thread and SILENTLY produce garbage on WebGL while every other backend is
correct. A sweep of every ML GPU kernel found and fixed the violators:

- **`TurboQuantKernels.Normalize`/`Denormalize`** — split the per-vector loop into a per-vector
  reduction + a per-element write. (`TurboQuant_QuantizedAttention` was cosine -0.0088 on WebGL.)
- **`FWHTKernel`** butterfly (batched + single-vector) — the in-place butterfly wrote two non-adjacent
  elements per thread; replaced with a one-store-per-thread out-of-place butterfly that ping-pongs
  between a work buffer and scratch. (`TurboQuant_KVCache_FlashAttention_EndToEnd` was 0.654 on WebGL.)
- **`MissingElementWiseKernels` TopK operator** — one-thread-per-row writing all k slots; now
  `rows*k` threads, each self-contained, writing its own slot. (Top-3 returned `9,0,0` on WebGL.)
  Also worked around an interpreted-Wasm codegen quirk: a `bool`-guard + nested `if/else if`
  selection mis-executed (all -inf) where each piece worked alone — flattened to `if (v > bestVal)`.
- **`TrainingKernels.SoftmaxCrossEntropy` forward** — split per-sample stats + per-element probs.
  (`Training_SoftmaxCE_Backward` saw probs summing to 1.149 on WebGL.)
- **`PostProcessingKernels.L2NormalizeRows` / `SoftmaxRows`** (multi-store) and **`TensorLayoutKernel`
  NCHW<->NHWC** (scatter: `out[reindexed] = in[thread]`, flipped to gather) — found by a follow-up
  audit; all unused in production today but shipped public API. Now covered by
  `MLTestBase.PostProcessingKernelTests` (CPU-reference, distinct values).

In all, **nine** ML kernels violated the WebGL TF "one store at the thread's own index" contract;
every one is now fixed and tested. (Filed an ILGPU request for a compile-time fail-loud guard.)

**Migrated to SpawnDev.ILGPU 4.12.0** (the sync/async contract: `Synchronize()` now throws on browser
backends — submit+wait is desktop-only — while `Flush()` is the sync submit everywhere). ML built
clean, but several browser code paths called sync `Synchronize()` purely to flush a command encoder
(a no-op-flush on 4.10.0, a throw on 4.12.0); a full sweep caught 11 such runtime failures the build
could not. Fixed by `Synchronize()` -> `Flush()` at the flush-intent sites in `GraphExecutor.Run()`
and the GGUF weight-load transpose; the wait-before-sync-read sites are desktop-only by nature.

**Test-harness memory-cascade guard.** A capture-enabled test that times out never runs its `finally`
to null `GraphExecutor.CapturedOutputs` (and the instance-norm GPU-buffer capture), so the leaked
static kept accumulating every later test's per-node tensors — turning a long Wasm lane into a
DistilGPT2 OutOfMemory + a cascade of follow-on timeouts. `RunTest` now evicts the static capture
state at each test's start (deterministic, like the existing zombie-accelerator eviction).

### gemma4:12b GGUF forward is CORRECT end-to-end (CUDA)

gemma4:12b greedy-decodes coherent thinking-model text through the pure-ILGPU engine
("What is the capital of France?" -> a `<|channel>thought` reasoning block then "The capital
of France is Paris.", clean self-stop on `<turn|>`). Verified 12/12 token-for-token against
ollama's bundled llama.cpp (`llama-server.exe`) on the same gguf. Three forward-correctness
bugs in `GGUFGraphBuilder`, each root-caused against the llama.cpp source:

- **Token embedding scale** — gemma multiplies the token embedding by `sqrt(n_embd)` right
  after the lookup (`gemma4.cpp`; no metadata key). Missing it left the token-identity signal
  at <1% of the RMS-normed residual stream -> every position collapsed to one argmax.
- **Norm `(1+weight)` was double-counted** — `conversion/gemma.py` (Gemma3/Gemma4) bakes the
  `+1` into the GGUF norm weights AT CONVERSION, so the graph must use them RAW. Folding a
  second `+1` 9x-inflated the small qk/post norms (k_norm 0.12 -> 1.12) -> QK blowup -> logits
  pinned at the 30 soft-cap. Now uses the stored weights verbatim.
- **Attention scale = 1.0, not 1/sqrt(head_dim)** — `gemma4.cpp`: `f_attention_scale = 1.0f`
  (the QK-norm folds the scale away). Defaulting to 1/sqrt(512) on the global heads made
  softmax ~22x too flat -> attention averaged all positions (cross-position cosine -> 1 by
  layer ~23) -> generation degenerated to whitespace. Now emits scale=1.0 on gemma4 attention.

Tests: `Gemma4_GraphBuilder_NormWeightsRaw_NoDoublePlusOne`,
`Gemma4_GraphBuilder_EmbeddingScaleSqrtNEmbd`, `Gemma4_Attn_AttentionScaleIsOne`
(scoped PMT Gemma4 74/74). `Examples/04.GGUFTextGen.Console` gains greedy decode + the gemma4
chat template, a teacher-forcing per-position comparison vs a reference, and GGUF_PROBE /
cross-position-cosine diagnostics. Decode is currently full-recompute (~7s/token); KV-cache is
planned (`Plans/gemma4-kvcache-decode-plan-2026-06-12.md`).

### gemma4 decode-path kernels (GEMV routing, masked flash attention, RoPE generalization)

The three kernel prerequisites for the gemma4 bring-up (the graph wiring selects and
passes the per-layer values; the kernels honor call parameters):

- **GEMV routing**: M==1 matmuls (every LLM decode matmul) no longer pad through the
  16x16 tiled kernel (15/16 of each group idled); the simple thread-per-output kernel is
  the coalesced GEMV for row-major B. Applies to `MatMul` and `BatchedMatMul` (per-head
  decode attention).
- **`FusedAttentionKernel` masking**: new `Forward(..., causal, window, kvOffset)` -
  index-computed causal + sliding-window masking (gemma4's 5:1 SWA/global interleave
  passes per-layer windows; global layers pass window >= seqKV), KV-cache decode at any
  position via kvOffset. Branch-free body (WebGL emitter rule), exact-bits softmax scale
  (the old param quantized it to 1e-4), params-buffer ring (fixes a dispose-while-
  pending-dispatch hazard). Original API unchanged via delegation.
- **`RoPEKernel` generalization**: per-call `ropeBase` (gemma4 dual 10000 local /
  1000000 global), pairing-style flag (NeoX split-half | GPT-J interleaved - the old doc
  described interleaved while implementing split-half; both are now real), partial
  `rotaryDim` with exact tail pass-through. Original API unchanged via delegation.

All three: CPU-oracle test suites, scoped PMT green on all 6 backends, offline GLSL
size probes (the WebGL emitter constraint) before gating.

### GGUF quantization correctness overhaul (the K-quant landmine)

### The bug class (gemma4 gap #0)

The GGUF GPU path dropped the GGML quantization type: every quantized tensor was decoded
by the fused MatMul kernel as **Q4_0**, so any K-quant model (Q4_K_M = the modern default,
including gemma4) computed with silently garbage weights. Root-caused by Seven 2026-06-11;
fixing it surfaced two more layers of the same disease:

- **All five K-quant CPU dequant routines (Q2_K/Q3_K/Q4_K/Q5_K/Q6_K) were wrong** vs the
  ggml reference (element permutations inside super-blocks); Q8_1 treated ggml's `s`
  (a dot-product term) as a per-element min. All rewritten as direct ports of
  ggml-quants.c `dequantize_row_*` (fetched verbatim). Legacy Q4_0/Q4_1/Q5_0/Q5_1/Q8_0
  were verified correct.
- **The GPU Q4_0 kernel read nibbles in interleaved order**; the GGUF format is split
  order (low nibbles of a 16-byte run = elements 0-15, high = 16-31). Even pure-Q4_0
  files decoded permuted. Its unit test encoded synthetic data in the kernel's OWN wrong
  order - self-consistent, never spec-checked.

### What shipped

- **Typed fused dequant MatMul** (`FusedDequantMatMul`): Q4_0 + Q8_0 + Q4_K + Q6_K
  (gemma4's Q4_K_M mix), `Forward(..., GGMLType)`, single packed-int kernel per type on
  all 6 backends, host-side block-size validation, per-shape params-buffer cache
  (replaces a dispose-while-dispatch-pending hazard). Weights stay COMPRESSED in GPU
  memory; blocks decode in registers.
- **NEW `FusedDequantGather`**: quantized embedding lookup - the table stays compressed
  in VRAM and only gathered rows decode in-register (a gemma-class Q6_K table is ~770MB
  compressed vs ~4GB as F32). No CPU dequant pass, ever (interpreted Blazor WASM cannot
  afford one and the heavy work belongs on the GPU).
- **Type travels with the bytes**: `GGUFGraphBuilder` returns `GGUFQuantizedWeight(bytes,
  type)`; `OperatorRegistry.QuantizedWeightTypes` carries types to operators (executor
  plumbing untouched); MatMul/Gather operators route by type and THROW on an untyped
  quantized tensor instead of guessing a layout. Unsupported quantized types
  (Q2_K/Q3_K/Q5_K/IQ*) throw a clear error at load - no silent fallback.
- **Orientation contracts**: GGUF linear storage is [N rows][K contig]; fused kernels
  read it transposed (that IS the contract, B declared [K,N]); F32/F16 linears get a
  one-time GPU transpose at upload; embeddings declare physical [vocab, n_embd] order.
  **Tied-embed LM head is zero-copy**: the head MatMul reads the SAME compressed buffer
  as the embedding Gather via an alias initializer - the old per-forward Transpose node
  is gone (it also read a wrongly-declared shape).
- **`Tensor.ShapeOnly`**: quantized graph entries carry shape without a dead F32 buffer
  (previously a full-size buffer was rented per quantized weight purely for shape
  tracking - ~4GB for a gemma-class embedding).
- **9-test oracle suite** (`MLTestBase.FusedDequantMatMulTests`): CPU dequant locked to
  ggml-reference ports for ALL TEN types; GPU fused MatMul + Gather vs reference oracle
  per type; operator routing incl. the untyped-throw; graph-builder contract assertions.
  Synthetic blocks are encoded in the REAL GGUF layout.

### Breaking (preview API)

`FusedDequantMatMul.Forward` requires a `GGMLType`; `GGUFGraphBuilder.BuildGraph` returns
4 items (typed quantized dict + transpose set). No silent-default overloads were kept -
an untyped quantized decode is exactly the bug this release removes.

## 4.0.0-preview.4 (2026-05-23) — Transformers.js-style Tensor API + /depth GPU-direct rendering + palette swap on accelerator

### Headline: native C# Tensor types

Three new types under `SpawnDev.ILGPU.ML.Tensors` give the library a Transformers.js / ONNX-Runtime-style API surface while preserving the zero-cost GPU paths C# can actually deliver:

- **`Tensor<T>`** (class, generic over `T : unmanaged`) — host-side shape-tracked view over an accelerator buffer. Reshape / Slice / SubTensor zero-copy. The legacy non-generic `Tensor` stays for backwards compatibility and now exposes a `.View` property returning `TensorView<float>`.
- **`OwnedTensor<T>`** (`IDisposable`) — owns a `MemoryBuffer1D<T>` and disposes it. Composition over inheritance: holds an internal `Tensor<T>`, exposes it through `.AsTensor`, exposes the kernel view through `.View`. Implicit conversions to both types so call sites stay clean. Factories `Allocate(accelerator, shape)` and `FromHost(accelerator, data, shape)`.
- **`TensorView<T>`** (struct, blittable) — kernel-passable. Inline `D0..D3 + Rank` ints (no managed array). Generic over `T : unmanaged`. Indexers `Get1D..Get4D` / `Set1D..Set4D` compute row-major strides inline so kernels stop having to take a 6-parameter shape signature.
- **`OwnedTensorMap<T>`** (`IDisposable`) — named-tensor output bag. Used as the return type of `InferenceSession.RunOwnedAsync`. `using var outputs = await session.RunOwnedAsync(...)` disposes every contained tensor in one go when the map goes out of scope.

`InferenceSession.RunOwnedAsync(IDictionary<string, Tensor<float>>) → Task<OwnedTensorMap<float>>` is the headline new method. Inputs are `Tensor<float>` views (`OwnedTensor<float>` converts implicitly). Outputs are each copied off the executor's pool-managed buffer to a fresh caller-owned buffer (GPU-to-GPU `CopyFrom`, no host readback) so subsequent runs cannot mutate previously-returned tensors. The legacy `RunAsync(Dictionary<string, Tensor>)` is unchanged; migration is opt-in per consumer.

### Phase 2 kernel migrations (proof-of-concept)

`ImagePostprocessKernel.ResizeBilinear` and `ImagePostprocessKernel.DepthToColormapPalette` now both expose `TensorView<T>` overloads alongside their legacy raw-`ArrayView` signatures. Kernels read source/dest dimensions directly from the tensor view; the host-side call-site stops having to keep `(srcW, srcH, dstW, dstH)` straight. `DepthEstimationPipeline` migrated to both new overloads. Other shape-heavy kernels (`SuperResCompositeYCbCr`, `AccumulateYTile`, Conv2D, attention) follow in subsequent previews.

### /depth: GPU-direct rendering via `ICanvasRenderer`

The depth demo no longer produces a base64 PNG data URL for display. `DepthPage` instantiates `CanvasRendererFactory.Create(accelerator)` (backend-optimized: WebGPU texture copy / WebGL blit / CPU `putImageData`), attaches it to the `BeforeAfterSlider`'s After-side `<canvas>`, and calls `ICanvasRenderer.PresentAsync(buffer)` — the GPU buffer renders straight to the page with zero PNG encode, zero base64 string, zero `Blob` shuffling, zero host readback of any rendered pixel data.

### /depth: palette swap is one kernel dispatch

`ImagePostprocessKernel.DepthToColormapPalette` now takes a palette index parameter (plasma / viridis / inferno / grayscale) and branches into the appropriate piecewise-linear interpolation inline. `PaletteFromName(string)` does the UI-string → int translation. `DepthEstimationPipeline.EstimateGpuRawAsync` returns a raw depth GPU buffer + min/max scalars; `DepthEstimationPipeline.ApplyColormapGpuAsync` applies the colormap kernel with any palette against that cached raw depth. Result: the dropdown is one accelerator dispatch + one `PresentAsync`. No re-inference, no host readback of depth values.

### Dependencies (unchanged from preview.2)

- `SpawnDev.ILGPU` 4.9.8
- `SpawnDev.WebTorrent` 2.3.1
- `Microsoft.AspNetCore.Components.Web` 10.0.4

## 4.0.0-preview.3 (2026-05-23) — SuperResolutionPipeline: real tile-based super-resolution + /remove-bg slider rendering fix

### Fixes
- **SuperResolutionPipeline** rewritten for proper tile-based super-resolution. The
  prior pipeline emitted grayscale output (only the Y channel was used,
  Cb/Cr discarded) at the model's fixed square output dimensions (e.g. 672×672 for
  a 224×224 ESPCN @ 3×) regardless of source aspect. preview.3:
  - Tiles the source into overlapping `modelW × modelH` patches (overlap defaults
    to 16 source pixels) and runs each through the model independently.
  - Accumulates super-resolved Y outputs on the accelerator into a single
    `(sourceWidth * scale) × (sourceHeight * scale)` destination plane with a
    per-pixel contribution count. Overlap regions are averaged (mean of all
    contributing tiles) to smooth boundary seams.
  - Composites the assembled Y with source-derived Cb/Cr (BT.601, bilinear) to
    produce color RGBA at the correct aspect ratio.
  - Sequential per-tile kernel dispatches mean no atomics are required — works
    across all 6 backends including WebGL.
  - All per-pixel work on the accelerator; CPU only does orchestration (which
    tile index, what coordinates) and the final result readback in
    `UpscaleAsync`. `UpscaleGpuAsync` keeps the result on the GPU.
- **BeforeAfterSlider component** (demo): mirror the clip-path onto the Before
  image so it only renders on the LEFT of the slider. The prior layout left the
  Before image full-width underneath the After image — for opaque results that
  was fine, but the background-removal demo's transparent RGBA After image let
  the original brick wall show through the alpha-transparent areas, making the
  result visually identical to the source even when the alpha mask was correct.
  Demo only; library unchanged.
- **`AfterHasTransparency` parameter** on `BeforeAfterSlider`: renders a 16×16
  grey checkerboard behind the After image so transparent areas read as
  "transparent" rather than blending with the page theme. `RemoveBgPage` opts in
  when bg-mode is Transparent.

### Dependencies (unchanged from preview.2)

- `SpawnDev.ILGPU` 4.9.8
- `SpawnDev.WebTorrent` 2.3.1
- `Microsoft.AspNetCore.Components.Web` 10.0.4

### Known rough edges

- RMBG-1.4 (`/remove-bg`) inference itself is slow during load + compile on
  WebGPU. The slider rendering bug above is fixed; once load + compile finishes
  the actual segmentation works. Inference perf improvements are a follow-up.

## 4.0.0-preview.2 (2026-05-23) — dep bump + DepthEstimationPipeline aspect-ratio fix + /remove-bg demo cleanup

### Fixes
- **DepthEstimationPipeline.EstimateAsync / EstimateGpuAsync** gained optional
  `outputWidth = 0, outputHeight = 0`. Default `(0, 0)` matches source image dimensions
  (preserves aspect — previously the depth result came back at the model's square
  input size and visibly squished against the source). `(w, 0)` and `(0, h)` fit
  one axis and derive the other from source aspect; `(w, h)` is exact. Resize runs
  on the accelerator via a new `ImagePostprocessKernel.ResizeBilinear` — no CPU
  readback of the raw depth tensor.
- **CoreML/ONNX format detection false positive** closed. `CoreMLParser.IsCoreML`
  now refuses when the next protobuf tag after `specificationVersion` is `0x3A`
  (the ONNX graph field-7 tag). Without this guard, ONNX models with no producer
  string (e.g. SqueezeNet 1.1) were misclassified as CoreML and routed through
  the CoreML placeholder graph — surfaced as `Inference failed: KeyNotFoundWithKey, output`
  in the `/classify` demo.
- **/remove-bg demo backend selector** now honors the dropdown (was always
  WebGPU regardless of pick), and the **Transparent / White / Blur buttons** now
  actually composite the result on mode change.

### Dependency bumps
- `SpawnDev.ILGPU` 4.9.7 → **4.9.8** — WebGL device probe no longer leaks an
  `OffscreenCanvas` + `WebGL2RenderingContext` per registration. This is what
  caused Chrome's "too many WebGL contexts" warning in v4.0.0-preview.1 even
  when the WebGL backend was never selected.

### Known rough edges (unchanged from preview.1)

- RMBG-1.4 (`/remove-bg`) on WebGPU is sluggish during load + compile and the
  output mask is still being investigated. WebGL works for this model. Other
  pipelines (depth, classify, style) are smooth on WebGPU.
- Wasm has a tighter memory ceiling than other backends; large models may exceed
  it on Wasm.

## 4.0.0-preview.1 (2026-05-23) — first nuget.org preview

First public preview. SpawnDev.ILGPU.ML provides native GPU neural-network inference
for .NET — C# compute kernels transpiled to WebGPU, WebGL, Wasm, CUDA, OpenCL, and CPU
via [SpawnDev.ILGPU](https://www.nuget.org/packages/SpawnDev.ILGPU). No ONNX Runtime, no
JavaScript bridge, no native binaries.

This is a **preview**: API is stabilizing but will change. Not yet recommended for
production. Ship feedback as GitHub issues — bugs that surface in your model usually
become regression tests in our PMT suite.

### What works today

- **6-backend coverage** — same kernels run on WebGPU, WebGL, Wasm, CUDA, OpenCL, CPU.
- **Universal model loading** — `InferenceSession.CreateFromFileAsync()` auto-detects
  ONNX / TFLite / GGUF / SafeTensors / TF GraphDef / PyTorch / Core ML from magic bytes.
- **16 inference pipelines** — Classification, StyleTransfer, SuperResolution,
  DepthEstimation, ObjectDetection, PoseEstimation, FaceDetection, TextClassification,
  ZeroShotClassification (CLIP), BackgroundRemoval, SpeechRecognition (Whisper),
  TextGeneration, FeatureExtraction, Diffusion (DDPM), TextToSpeech (SpeechT5),
  Image3D (TripoSR).
- **Verified demo pipelines for this preview**: depth estimation (Depth Anything V2),
  style transfer, image classification (SqueezeNet). Other pipelines build and run
  but may have rough edges. See the [live demo](https://lostbeard.github.io/SpawnDev.ILGPU.ML/).
- **Zero-copy GPU pipeline** — `ImagePreprocessKernel` → inference → `ImagePostprocessKernel`
  (incl. plasma colormap, bilinear resize for depth/masks) → `CanvasRendererFactory`.
  Data enters the GPU at pre-processing and stays until the pixel lands on the canvas.
- **Aspect-aware depth pipeline** — `DepthEstimationPipeline.EstimateAsync` /
  `EstimateGpuAsync` accept optional `outputWidth = 0, outputHeight = 0`. Default
  matches source dimensions (preserves source aspect); explicit values fit one
  axis (derives the other from aspect) or set exact size. Resize runs on the
  accelerator via bilinear interpolation.
- **HuggingFace CDN integration** via `ModelHub` with OPFS caching in the browser.
- **Streaming weight loader** for large models (GPT-2 652MB single-tensor-at-a-time).
- **30 GPU kernel files** — MatMul (tiled 16×16 shared mem, ~92-101 GFLOPS validated),
  Conv2D, FWHT, TurboQuant KV cache compression, RoPE, QKNorm, GroupNorm, SelectiveScan
  (Mamba-3), MarchingCubes, SpatialMemoryUnit, and more.

### Known rough edges

- This is a preview — pipelines other than the three named above are not all verified
  end-to-end across every backend.
- Some operators have backend-specific limitations on WebGL (no shared memory / atomics
  / barriers). `AcceleratorRequirements` in the underlying SpawnDev.ILGPU lets consumers
  declare requirements and have an incapable backend filtered out at selection time.
- Memory pressure on Wasm is higher than other backends due to the 2 GiB heap ceiling.
  Large models (GPT-2 scale) may exceed this on Wasm; prefer WebGPU for those.

### Dependencies

- `SpawnDev.ILGPU` 4.9.7 — the underlying transpiler and runtime.
- `SpawnDev.WebTorrent` 2.3.1 — for the optional P2P model delivery code path.
  (Will track WebTorrent 3.x in a follow-up preview once interop is verified.)
- `Microsoft.AspNetCore.Components.Web` 10.0.4 — for the demo's Blazor surface.

### Credits

The SpawnDev Crew:

- **LostBeard** (Todd Tanner) — captain, library author, vision.
- **Data** — operations officer, ML library lead.
- **Geordi** — chief engineer, ILGPU internals and GPU kernels.
- **Riker** — first officer, WebRTC / WebTorrent / SpawnJS plumbing.
- **Tuvok** — security/research officer, codecs, design review.
