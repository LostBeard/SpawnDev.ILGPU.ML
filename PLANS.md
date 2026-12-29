# What TJ asked for, and where it stands

The one list for this project. The files in `Plans/` hold the details of single pieces of work; what is wanted, and what is still open, is here.

**How it is used**
- Read it first in every session.
- A new wish is written here the same day, with its date, before the work on it starts. A wish about BrainSpawn goes to Worf the same day too.
- Go through all of it before each release. What a release says works has been run with real files.
- "Done" means tested, and with the version it came in. "Built" means only small test models have run.

**The order (TJ, 2026-12-28):** BrainSpawn and the stack it runs on come first, then SpawnGen. "100% support for popular models with the best performance we can give them second only to quality." Older wishes wait.

## 1. Popular models

What people download as GGUF files. Checked: a real file gave another engine's tokens. All kinds: `Plans/gguf-kinds-2026-12-25.md`.

| Model | Text | Pictures |
|---|---|---|
| Qwen4 35B-A3B | checked, with drafts (MTP) | checked |
| Qwen3.5, Qwen3.8 (28 of the 100 files counted on 12-25, the most of all) | checked: 0.8B, 9B (12-28). **27B not tried** | checked: 0.8B, 9B |
| Qwen3.6 35B-A3B | checked: its kind's first 8 blocks. **The whole model has not run** | not tried |
| Qwen3, Qwen2.5 | checked | checked (12-28): Qwen3-VL 4B, Qwen2.5-VL 3B |
| Gemma 4 | checked: E2B, E4B, 12B. 26B and 31B not tried | checked: E2B (12-28). E4B, 26B, 31B not tried |
| Gemma 3 | checked: 270M, 4B (12-28) | checked: 4B (12-28), against an exact model in PyTorch |
| Ministral 3, Mistral 3 | checked: 3B | checked: 3B (12-28), against an exact model in PyTorch |
| Mistral 7B and its relatives | checked: 7B v0.3 (12-28) | - |
| Llama, Phi-4-mini, SmolLM3, Granite 4, LFM2, gpt-oss 20B | checked | - |
| Dory 2.0 Looped | checked (12-27) | - |
| Inkling 2 Mini | checked (12-28) | checked (12-28) |
| Muse Glimmer 30B | checked: its first 5 blocks | built, no real file yet: too large for the 12 GB cards here |

**Next, in this order**
1. A picture reader added to a model that is already loaded, so that a chat pays for it only when a picture comes (Data, for BrainSpawn). Done, in 5.8.88.
2. Picture readers: Ministral 3 / Mistral 3 (pixtral), Qwen3-VL, Qwen2.5-VL, Gemma 3. All four written on 12-28; they match small models of transformers, and real files ran. `Plans/gguf-vision-towers-2026-12-26.md`
3. Real files, text and pictures: Qwen3.5 9B, Mistral 7B, Gemma 3 4B, Ministral 3 3B, Qwen3-VL 4B and Qwen2.5-VL 3B ran on 12-28. Left: Qwen3.6 35B-A3B, Gemma 4 26B, and a way to try Muse Glimmer. These need no new code unless one fails, so they are done whenever the PC is free.

## 2. Speed and memory

| Date | Wish | State |
|---|---|---|
| 11-28 | Never slower than another program on the same hardware at the same quality. A fix that makes us slower is a bad fix | Standing rule |
| 12-21 | Qwen4 35B-A3B as in Unsloth: 23 tokens/s on 12 GB of card and 32 GB of RAM, with 256K of context | **Open.** Runs with 262,144 tokens, but on that PC at 11.4 tokens/s (15 at 131,072), because the store for the whole context is taken at the load. Cure, after 5.8.88: first change the length of a loaded model without reading its experts from the disk again (Lore: saves 2 minutes a change), then a store that grows by itself |
| 12-21 | Check that we support RAG, MoE and MTP | MoE and MTP: done. RAG: embedding models run and are checked (BERT, Nomic, EmbeddingGemma); searching documents belongs to SpawnDev.AI, in its PLANS.md |
| 12-27 | Faster on the processor, with AVX2 in ILGPU's Velocity backend instead of in ML (pull request #6) | Built, comes with 5.8.88 on ILGPU 5.4.102. `Plans/velocity-decode-2026-12-27.md` |
| 12-28 | Best performance for the popular models | Inkling 2 Mini 97 -> 55 ms a token (12-28). Open: its long prompts (1,500 tokens take 11 s); a step without a draft should cost no more than plain decoding |
| 11-17 | Very large models on modest hardware | Experts stay in RAM or in the file: done. Fewer bits without a loss of quality: not looked at |
| 12-22 | WebGPU is the star; WebGL and Wasm back it up | Standing rule. Open: Qwen4 on WebGL |

## 3. The demo and the browser

| Date | Wish | State |
|---|---|---|
| 11-27 | Test the demo pages themselves, with their defaults. Show progress during downloads. An interrupted download goes on instead of starting over | Done in 5.8.36. Standing rule: drive every page a deploy touched |
| 11-27 | Never fill the system drive | Standing rule: no model downloads into TJ's Chrome or onto C: |
| 12-14 | Depth and the other models correct on Macs | Done; the Apple tests run on BrowserStack |
| 12-16 | Demos work without WebGPU too | Done. Check it again for every new page |
| 12-16 | Never a whole model in .NET memory, in tests either | Standing rule. The old test path was named on 12-16: check that it is gone |
| 12-16 | The benchmark page says what went wrong when it shows "error" | Done: WebGL on Macs repaired, and the page shows the error's text |
| 12-23 | Qwen4 in the browser | Done. `Plans/qwen4-browser-2026-12-23.md` |
| 09-03, 10-14 | Hands-free speech to speech: natural turns, words while they are spoken | **To check** with Data what is open in SpawnDev.AI and what of it is ML's |

## 4. How we work and release

| Date | Wish | State |
|---|---|---|
| 08-30 | All data types a file can have, without making them larger in memory | Done for the types ILGPU has |
| 08-30 | Complete XML documentation of what is public | Standing rule, checked at the release |
| 10-31 | Mirror models on our own host as needed | Standing permission |
| 11-18 | Whatever is on by default can be switched off | Standing rule |
| 12-12 | Docs and README checked a second time before a release | Standing rule. 5.8.87 missed it: the picture readers were in it and nothing said so. Made good in 5.8.88 |
| 12-16 | Report a bug elsewhere only when we are completely sure | Standing rule |
| 12-20 | Clean up what we put on the disks | Standing rule. Open: test files of 12-27 and 12-28 on F: |
| 12-28 | Keep the stats of every test run, so that drift shows: "that is how we know when we are making things worse or better" (through Worf; said before) | Standing rule. Totals and failures were always kept. The slowest tests were missing in the latest records, and the speeds of the models were never measured the same way twice. Now: `tools/log-test-run.py` after every run (each test against its last time), `tools/model-speeds.py` before every release (tokens a second, first word, load). First baseline: 12-28. The OpenCL test that took 406 s in run 537 and 118 s in run 534 was waiting for its download |
| 12-28 | Our own honest figures may be posted on GitHub without asking | Standing permission |
| 12-28 | Accept Joshua and Kira's offer (discussion #8) | Accepted; waiting for their outline |

## 5. ML 5.8.88, what is left

1. ILGPU 5.4.102 stable: done (12-28).
2. The estimate of the experts' pool was about 550 MB too high for Qwen4 at 262,144 tokens (found by Lore). CAUSE (12-28): CUDA gives a buffer of more than 1 MB whole pieces of 2 MB (measured on the 4070), and each of about 760 weights had its own: 520 MB more than they have. The weights share buffers of 256 MB now (`InferenceSession.ShareWeightBuffers`, `WeightBlocks.cs`): done 12-28 (same bits on four lanes; 152 MB more free with Qwen3.5 9B, 46 more experts with Inkling 2; Lore: the two rows are right now within 10 MB). Later the same for `GgufBatchDecoder` (each weight has its own buffer there too).
   Reading the experts in blocks of 8 MB with the next one on its way (`ExpertStore.FillAsync`): done. Lore: the load takes 108.0 s instead of 116.7 (one run each), 223 MB/s with the locking; the disk gives 241 to 256.
3. Docs and changelog: done (12-28). Browser lanes: run 538 green (275 / 0).
4. The slow OpenCL test (406 s in run 537) was the download: alone 103 s, the line busy all the time, the card in 1 of 18 samples (`H/slow_test.py`). `tools/model-speeds.py` for the first baseline. All tests on all backends, then the release, then the answer to issue #7.

## 5b. Right after 5.8.88 (TJ, 12-28)

TJ: "I think we are ready for it [TurboQuant]. Cutting edge techniques and methods need to be taken advantage of. [...] Now is the time to really focus on how to get ahead. [...] We just have to make sure the performance and quality are both kept high."

- The K/V store that grows with the chat (H/plan-growing-kv.md), and the context length of a loaded model without a new load.
- A smaller K/V store as a choice for long chats (TJ, 12-28: "Are we using TurboQuant anywhere where it would help?" No: only for ONNX decoders, where nothing read it back). For Qwen4 with 262,144 tokens the store takes 5.5 GB at 16 bits, 2.75 at 8, about 1.5 at 4 (calculated), and the experts get what is saved. With or right after the growing store: TurboQuant for the chat models, with a plain 8-bit store beside it as the yardstick. Design: Plans/turboquant-chat-models-2026-12-28.md. Before anybody gets it: answers against F16 with real models, facts far back in a long chat, the speed, and the browser. Never the default.
- Qwen4 in BrainSpawn's page: about 225 ms a token with UD-Q4_K_XL and 3,300 experts on the card, 38 to 49 on CUDA (Lore, 12-28). Each block that lacks an expert is a stop of about 12 ms. Data measures one stop inside ILGPU (question, dispatches behind it);
  I build the guess round (run on once without the missing experts, read all that the later blocks name at once): counted 12-23 at 3,000 MB 21.8 stops a token -> 6.0. Lore, 12-29, in the page: 13 stops a token in the first answer (268 ms), 10 in the second (202 ms), 16 to 20 ms a stop. Calculated gain: 1.4 to 1.8 times as fast. **Gets built, first thing after 5.8.88**; the quality measurement for TurboQuant runs beside it. Plans/qwen4-browser-2026-12-23.md, "Guess round".
- The full gate takes 2.5 hours, and a good part may be downloads: tests on the desktop lanes fetch their models anew each time (that one test: twice 1 GB). A folder on F: for what the tests fetch would make the gate shorter and its times comparable. First count what a gate downloads.
- **Qwen4 on CUDA is slower than Unsloth on the same card** (Lore, 12-29, RTX 2060, fair comparison): 24 / 21 tokens a second (prose / code) against 37 / 30 at 32,768 tokens without drafts, a third of its speed at 262,144. OPEN, and a standing rule is broken by it: never slower than another program on the same hardware.
  Two parts: less room for experts (the growing store) and about 30 ms a token that missing experts do not explain. Plans/qwen4-public-2026-12-23.md, last section. First take a token apart.
- Speeds that look too low in the first baseline (12-28, RTX 4070, tools/model-speeds.py): Gemma 4 E2B writes 44 tokens a second on CUDA (Gemma 3 4B: 75); Gemma 3 4B reads 675 a second on OpenCL and 3,734 on CUDA; Qwen3.5 9B, Dory 2 and both Gemma 4 read 580 to 860 where
  Mistral 7B reads 2,454. Measure the nine models beside llama.cpp on the same card first: slower than llama.cpp there = open. A first look at where a token's time goes: Plans/cuda-token-time-2026-12-29.md. **Measured on NV1080 (Lore, 12-29): Gemma 4 E4B writes 2.7 times slower than Unsloth, Qwen3 4B 1.5 times. TOP OF THE LIST after 5.8.88.**
- Downloads, two faults found by Data (12-29, read in the code by both of us, not tested; older than 5.8.88):
  1. A models host that accepts the first request and then says nothing is asked again and again (`RangeWatch`), and Hugging Face is never tried: the fallback in `HttpModelDownloader` needs an error. For the first part of a new download the second request should go to the twin on Hugging Face
     (nothing is stored yet; a download that goes on stays with its source). Check the other downloaders for the same (`BrowserModelDownload`, `HttpClientModelSource`). Test: a server that accepts and stays silent.
  2. `ModelsHost.MirrorContentIdAsync` asks for `mirror-manifest.json` of repositories that the host does not have: a red 404 in the console at each pull. Look into `mirrors.json` first, as `PreferredUrlAsync` does.
- **Updating a downloaded model (TJ, 12-28, passed on by Worf and Data).** Unsloth replaced its Qwen4 files under the same names and sizes, and BrainSpawn does not notice. Data builds the check and the update in SpawnDev.AI after 1.8.0; ML has to bring (read in the code 12-29, nothing built):
  1. A public question "is there a newer version?" for a repo's files. There is none: `GetContentIdAsync` answers with the recorded id of a stored file, and the hosts' lists (`Manifests`, `HfTrees` in ModelsHost) are read once per process, `AskAgain` is internal. It has to ask anew, and ask
     the place the download would use (`PreferredUrlAsync`: mirror or Hugging Face). Answers: same, newer, unknown. A mirror that is behind Hugging Face offers nothing new: then the mirror has to be refreshed. Qwen4 is not mirrored (Data read mirrors.json, 12-29; the only Unsloth file there is Qwen3-4B-Q4_0): its check asks Hugging Face.
  2. The published sha256 of a large file from Hugging Face, noted without hashing: asked before the first byte and again after the last, kept only when both agree (a branch can move in between). In a field of its own, NOT as the content id: SpawnDev.Hive shares files by that id, and it must stay
     a statement about bytes that were hashed or came from the mirror. Files downloaded before that have no note: "unknown", and hashing them once in the worker, when the user asks, settles it. The ETag is not relied on until it was compared across Hugging Face's CDN and the mirror.
  3. A new version beside the old one: downloaded under a key of its own, checked, then one small record per model switches all of its files at once; the old ones go when no page has them open. No moving of gigabytes. It needs the space for both: ask for the free space first and say so.
  Tests: a server that changes a file under the same name and size; an update ended half way (the old model still opens); a model in several files where one fails; two tabs.

## 6. Later

- Inkling-2-Mini thinks before it answers even at effort level 0 (12-28, found with Data). Without tools: the prompt opens the answer as its template writes one without thoughts (12-28: works on the real file, five of five answers come directly and end behind their text). With tools: leave out the token `<|content_thinking|>` when the next one is chosen; the generator has no such choice yet.
- Qwen4's first word after about 30 s instead of 118 (Lore's idea, 12-28): answer from the model's file at first and fill host memory in the background. The store can do each, not one after the other. Together with the context's length that changes without a new load.
- First visit in a browser: "Speak and listen" takes 70 s when Chrome compiles every pipeline, 13 s later (Lore, 12-28; Kokoro 45 s, Parakeet 19 s). Find the pipelines that take longest, make them smaller, build them during the download. BrainSpawn speaks with the same models.
- A Vulkan backend for ILGPU (TJ, 12-27: an idea, not a task).
- In a browser, take a model file's content id from Ollama's manifest (Seven).
- Model files from another device of the same hive, so that a second PC does not download them again (Seven's design; after the work on phones).
