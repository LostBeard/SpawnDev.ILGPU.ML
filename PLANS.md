# What TJ asked for, and where it stands

The one list for this project. The files in `Plans/` hold the details of single pieces of work; what is wanted, and what is still open, is here.

**How it is used**
- Read it first in every session.
- A new wish is written here the same day, with its date, before the work on it starts. A wish about BrainSpawn goes to Worf the same day too.
- Go through all of it before each release. What a release says works has been run with real files.
- "Done" means tested, and with the version it came in. "Built" means only small test models have run.

**NO RELEASES (TJ, 2026-12-29, about 09:55):** "I don't want anyone releasing anymore nuget.org packages until we have everything ready for BrainSpawn to run with FAST engines on our supported models. Not even BrainSpawn gets another release until we have a LOT more of the work actually in there. We have been releasing too much too fast without
actually putting in everything we have planned and it is slowing us down." So: fast engines for BrainSpawn's supported models first (Plans/cuda-token-time-2026-12-29.md, and the browser), then the other planned work. The local feed stays in use. TJ says when it is over. **The bar (TJ, through Data): Unsloth Desktop, or Ollama, on the same card. The table: Plans/fast-enough-2026-12-29.md.**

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
| 12-29 | Look at new techniques from research now and then, to stay in front (TJ's list of eight) | Read and sorted: `Plans/new-techniques-2026-12-29.md`. To build: drafts from the text itself without a second model (counting first), after the kernels; the next step without waiting for the token (Data); AATC, kvtc and RDKV into the TurboQuant comparison. Look again each month |
| 12-29 | A second, deeper list of techniques (TJ, "I hope this is not annoying") | Sorted in the same plan. **To build first: Google's draft models for Gemma 4** (E2B 1.97, E4B 2.33 times on an H100 in their paper; file kind `gemma4-assistant`), after measuring what a check of 4 to 5 tokens costs here. Then: output that must fit a form (JSON, tool calls), a limit for thinking. Not taken: 8-bit inputs by default |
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
| 01-01 | The website uses models that are already on the computer (Ollama, Unsloth, Downloads): the user chooses the folder, nothing is downloaded or copied | ML's part (Data, 01-02): `OpfsModelCache.LinkAsync` makes a file of the user an entry of the cache, for pages and workers, without a copy. **Written on `data/linked-files`, not built, not tested.** Open: a real file from the browser's dialog, with its question for permission, and a mixture of experts read from it (such files have no sync handles: 84 MB/s from the disk, 707 once read, Worf 01-02). Choosing and naming the files is the page's part (SpawnDev.AI's PLANS, row 25) |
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
| 12-28 | Accept Joshua and Kira's offer (discussion #8) | Accepted. Their outline came the same day, and on 12-29 Qwen3-TTS CustomVoice ran on ML's kernels on seven lanes and in Chrome (theirs, not pushed yet; 59 ms a frame of 80 on an RTX 2060, 820 in the browser). Answered 12-29: first a pull request for embeddings as the input of WebGPUDecodeCapture, then the pipeline, then the demo page. Review them soon after they come |

## 5. ML 5.8.88, what is left

1. ILGPU 5.4.102 stable: done (12-28).
2. The estimate of the experts' pool was about 550 MB too high for Qwen4 at 262,144 tokens (found by Lore). CAUSE (12-28): CUDA gives a buffer of more than 1 MB whole pieces of 2 MB (measured on the 4070), and each of about 760 weights had its own: 520 MB more than they have. The weights share buffers of 256 MB now (`InferenceSession.ShareWeightBuffers`, `WeightBlocks.cs`): done 12-28 (same bits on four lanes; 152 MB more free with Qwen3.5 9B, 46 more experts with Inkling 2; Lore: the two rows are right now within 10 MB). Later the same for `GgufBatchDecoder` (each weight has its own buffer there too).
   Reading the experts in blocks of 8 MB with the next one on its way (`ExpertStore.FillAsync`): done. Lore: the load takes 108.0 s instead of 116.7 (one run each), 223 MB/s with the locking; the disk gives 241 to 256.
3. Docs and changelog: done (12-28). Browser lanes: run 538 green (275 / 0).
4. The slow OpenCL test (406 s in run 537) was the download: alone 103 s, the line busy all the time, the card in 1 of 18 samples (`H/slow_test.py`). `tools/model-speeds.py` for the first baseline. All tests on all backends, then the release, then the answer to issue #7.

## 5b. Right after 5.8.88 (TJ, 12-28)

TJ: "I think we are ready for it [TurboQuant]. Cutting edge techniques and methods need to be taken advantage of. [...] Now is the time to really focus on how to get ahead. [...] We just have to make sure the performance and quality are both kept high."

- The K/V store that grows with the chat (H/plan-growing-kv.md), and the context length of a loaded model without a new load.
- **After the joint release (TJ, 2027-01-01, 18:28: "the release will not wait for that Qwen4 work. Let's get this release solid and out"):** match or beat llama.cpp across the board, and WebGPU as high as possible, TJ hopes for 75 to 80 % of our desktop speed.
- **Dory 2.0 (TJ, 2027-01-01: "should be the most capable model for its size, which is good for browser"):** the number of passes for each question without a new load (**TJ decided 01-02, through Worf: chosen FOR EACH CHAT, 1 to 4.** Two chats with different numbers may follow each other, so the number comes with the request, not only at the load (`Passes` of the load stays as the default); one store for the largest number, a graph each, the weights stay; a chat is read again once after a change; the name to be agreed with Data for SpawnDev.AI, then Worf builds the choice; after Qwen 4's speed); its speed in Chrome now; llama.cpp from the open pull request #32766 built with CUDA as a bar; what fewer passes cost in quality.
- **K/V memory that grows with the chat (CUDA; Data's probe of 2027-01-01, tools/llm-bench/growing_memory_probe.cs):** addresses for the full length once, memory behind them in pieces of 2 MB, no copy and no new recording. Data: the buffer type in ILGPU and the experts' pool that gives pieces back; Tuvok: `GGUFDecodeKVCache`, together with the 8 bits. Expected, not measured: a short chat with 262,144 tokens set writes like one with 32,768.
- **K/V of 8 bits: DONE 2027-01-02 for the session engine (`KVCachePrecision.Q8`, llama.cpp's q8_0, never the default).** Qwen4 UD-Q4_K_XL on an RTX 2060 with drafts, 16 -> 8 bits: behind 41,000 tokens 27.7 -> 27.1 and 29.0 -> 27.9 ms a token, behind 118,000 41.6 -> 35.1 and 40.0 -> 33.9 (one run each). Open: Qwen4's own quality with it (asked of Data, GGUFCUTS), the batch engine (Qwen3, Llama, Mistral keep 16 bits), a browser's prompts from it (PromptAttention reads 16 bits), facts far back in a long chat, the finer form with a rotation (`t8b32`, nearer to fp32 than q8_0 on 12 of 12 texts). What was asked:
- K/V of 8 bits for Qwen4 (TJ, 2027-01-01, on Worf's comparison: "Did Qwen4 not see that yet?"). Unsloth starts Qwen4 with 8 bits, we have 16: at 262,144 tokens 2.8 GB more would go to the experts (calculated). NEXT after the release packages: quality against llama.cpp's own 8 bits first, then kernels (Tuvok). Writing at 32k, 27 against 37 tokens a second, is a matter of fetching experts (offered to Data). **QUALITY MEASURED 2027-01-02 (Data, RTX 2060, UD-Q4_K_XL against 32-bit floats, 1,000 tokens read, 3,001 scored in each of two texts): llama.cpp's q8_0 KL 1.27E-2 and 1.02E-2, ours 1.31E-2 and 1.02E-2; another token first 259 and 279 of 6,002, within chance. So it keeps llama.cpp's quality there. 16 bits were nearer in a shorter run (8.9E-3 and 7.7E-3 against 1.35E-2 and 1.39E-2) and stay as the more exact choice. Only Qwen4, only behind up to 4,000 tokens.**
- A smaller K/V store as a choice for long chats (TJ, 12-28: "Are we using TurboQuant anywhere where it would help?" No: only for ONNX decoders, where nothing read it back). For Qwen4 with 262,144 tokens the store takes 5.5 GB at 16 bits, 2.75 at 8, about 1.5 at 4 (calculated), and the experts get what is saved. With or right after the growing store: TurboQuant for the chat models, with a plain 8-bit store beside it as the yardstick. Design: Plans/turboquant-chat-models-2026-12-28.md. Before anybody gets it: answers against F16 with real models, facts far back in a long chat, the speed, and the browser. Never the default.
- Qwen4 in BrainSpawn's page: about 225 ms a token with UD-Q4_K_XL and 3,300 experts on the card, 38 to 49 on CUDA (Lore, 12-28). Each block that lacks an expert is a stop of about 12 ms. Data measures one stop inside ILGPU (question, dispatches behind it);
  I build the guess round (run on once without the missing experts, read all that the later blocks name at once): counted 12-23 at 3,000 MB 21.8 stops a token -> 6.0. Lore, 12-29, in the page: 13 stops a token in the first answer (268 ms), 10 in the second (202 ms), 16 to 20 ms a stop. Calculated gain: 1.4 to 1.8 times as fast. **Gets built, first thing after 5.8.88**; the quality measurement for TurboQuant runs beside it. Plans/qwen4-browser-2026-12-23.md, "Guess round".
- **When the storage for models is full** (TJ, 12-29, through Data: AGREED by all, TJ's yes to the two open points passed on by Data at about 09:35; to be built after what is on the table; first the shapes to Data: the exception with its list, the permission in the next request (names and the last use shown), the group in the request, one call for all files of a load; SpawnGen makes room or streams without questions, BrainSpawn asks by default with a setting "delete the longest unused" / "always ask"). The plan: SpawnDev.AI, branch data/ai-171, `Plans/when-storage-is-full.md`.
  ML's part would be one setting (make room = today's way and the default, ask the app, never remove), groups of files, a report of what went. Found in the code for it: `RangeStreamModelSource` turns every full store into streaming and deletes the part; `MaxCacheBytes` removes without sparing this session's models; the need is counted for
  one file, not for the model; Safari's full disk is no quota error (`ModelStoreWriteException`).
  "Ask" WAITS FOR NOBODY in ML (Data, 12-29, after Seven: a phone loses its connection about 5 s after its page is hidden): the download ends with `ModelStoreFullException`, which says what is missing for the whole model and lists what could go (size, last use, unfinished ones marked); the part stays; the app starts the same request
  again and names what may go. Only that goes, and only if it is enough and not in use; otherwise the exception comes again with a fresh list. `RangeStreamModelSource` passes it on unless the request says "without storing it".
  Groups (Lore, 12-29): the request gives a group name, kept in the entry's sidecar and added at every open; a file with several groups goes with the last; no group of which a file is in use goes by halves; ML names them for pipelines that open their files themselves.
  What is protected (Lore: SpawnGen's page stays open for days, then "used since the page was opened" protects everything): what is read, downloaded, or held by the app as needed (my proposal: a shared page lock on the group, seen by all tabs and workers); an app that names nothing keeps today's rule. Replaces TJ's decision of 12-15 for SpawnGen: needs
  TJ's yes (given, through Data). The report of what went is plain data (SpawnGen's engine moves into a worker). SpawnGen protects the running and the next run only (Lore): the locks are taken and given back at any time, from a worker too.
  DESKTOP too (Data, 12-29): `FileModelStore` records the last use and the groups and gives the same list with the exception; only "ask" and "never remove", nothing goes by itself. To mind: recording a use must never fail an open (the disk IS full then); there are no page locks between programs, and `FileModelStore.Default()` is one folder for
  all programs, so "in use" needs a lock file; entries of today have no last use.
  Asking before the first byte: Worf's `Room.FitsAsync` (BrainSpawn, origin/warm, src/BrainSpawn.Web/Brain/Room.cs) truncates a new file to the size and aborts, which Chrome refuses when there is no room. Asked Worf whether ML may have it. To test first: Firefox, Safari, a really full disk, file systems with sparse files (is a "yes" true?),
  a page closed in between (does the file stay?), a download at the same moment; and "no room" apart from "could not find out".
  Worf (12-29): yes, take it, BrainSpawn calls ours then. Known: no test of it in Firefox or on Safari 26; Safari before 26 cannot write such files at all, its private windows give no files; a really full disk UNTESTED (tests set Chrome's quota with `Storage.overrideQuotaForOrigin`). Wanted: three answers (fits, no room, unknown: BrainSpawn lets
  the download try then); count what running downloads still need; clean up old `room-*` entries; Chrome's private windows refuse FILES above 2 GB, so a model in several files must not be asked for as one. The test wanted most: a small virtual disk that is really full with the browser's profile on it, Chrome and Firefox.
  Independent of the plan, repaired in ../wt-tq (NOT built, NOT tested): on the DESKTOP a full disk counted as a network error (`ModelDownloadRetry.IsTransient`: any IOException) and was tried again; now `ModelStoreFullException` at once, the part stays. Test: `HttpClientModelSource_AFullDiskIsSaidAtOnce`.
- **TRELLIS.2 can reset the graphics driver on slower cards** (Lore, 12-29: one reset on the RTX 2060, near the end of a run; no difference between ML 5.8.86 and 5.8.88 in 36,119 timed dispatches). One dispatch of `UdfCornersImpl` (remesh on the device) took 1.25 s, six in a row; Windows allows about 2 s.
  The pieces are an eighth as large now in ../wt-tq (`MeshDistanceGrid.MaxSearchThreadsPerSubmit` 2^15; same bits on CUDA, OpenCL, Velocity, CPU with the smallest pieces); in 5.8.88 an app can set it itself, and SpawnGen does from its next version on.
  Measured by Lore with 5.8.88 and the switch (Chrome, RTX 2060, 512, 150,000 faces, texture 2048, one picture): longest dispatch 1,246 / 1,202 ms -> 156.9 ms (one run); whole run 162, 161, 162 s -> 163, 162, 163 s; of these remesh 7.4-7.6 -> 8.0-8.2 s, texture bake 0.7 -> 1.0 s. It stays the default. Open: the time on CUDA here.
- **Gemma 3 from Ollama could not be shown pictures** (Data, 12-29): its file has the picture marks as ordinary text, so the mark of its own template became letters, and the built-in form left the pictures out in silence. Repaired in ../wt-tq (NOT built, NOT tested): marks that a template
  wrote are one token whatever the file calls them, the built-in Gemma form writes pictures, a form that cannot refuses them. Test: `ChatTemplate_PictureMarksThatAreOrdinaryText`. Then SpawnDev.AI 1.8.0's stopgap (it changes the type in the header) can go: tell Data.
- **Qwen4 in the browser with a picture in the chat wrote 1.6 to 1.8 tokens a second instead of about 3.8** (Lore through Data, 12-29, NV1080, 5.8.88): no step was recorded with a picture in the context. And by the code recording then stayed off for good, for later chats without
  a picture too (found by Tuvok; not yet seen in a run). Repaired in ../wt-tq (12-29, NOT built, NOT tested): recording starts a few tokens behind the picture, and is never given up because of one. Tests: `Qwen4Pictures_StepsBehindAPicture_AreRecorded` (WebGPU), `Qwen4Pictures_InTheContext_MatchReference` (all).
- **Qwen-Image Edit 2509's text encoder gives rows that depend on the padding behind them (found 2027-01-02 by `QwenEdit_TextEncoderWithPictures_MatchesComfyUi` on CUDA: 5.3E-3 at most, allowed 1E-5; older than 5.8.90, last seen passing in November 2026).** Probably a kernel
  that is chosen by the number of rows; whether the picture suffers is not known. To be found with a build in between, then mended or the limit explained.
- The full gate takes 2.5 hours, and a good part may be downloads: tests on the desktop lanes fetch their models anew each time (that one test: twice 1 GB). A folder on F: for what the tests fetch would make the gate shorter and its times comparable. First count what a gate downloads.
- **Qwen4 on CUDA is slower than Unsloth on the same card** (Lore, 12-29, RTX 2060, fair comparison): 24 / 21 tokens a second (prose / code) against 37 / 30 at 32,768 tokens without drafts, a third of its speed at 262,144. OPEN, and a standing rule is broken by it: never slower than another program on the same hardware.
  Two parts: less room for experts (the growing store) and about 30 ms a token that missing experts do not explain. Plans/qwen4-public-2026-12-23.md, last section. First take a token apart.
- Speeds that look too low in the first baseline (12-28, RTX 4070, tools/model-speeds.py): Gemma 4 E2B writes 44 tokens a second on CUDA (Gemma 3 4B: 75); Gemma 3 4B reads 675 a second on OpenCL and 3,734 on CUDA; Qwen3.5 9B, Dory 2 and both Gemma 4 read 580 to 860 where
  Mistral 7B reads 2,454. Measure the nine models beside llama.cpp on the same card first: slower than llama.cpp there = open. A first look at where a token's time goes: Plans/cuda-token-time-2026-12-29.md. **Measured on NV1080 (Lore, 12-29): Gemma 4 E4B writes 2.7 times slower than Unsloth, Qwen3 4B 1.5 times. TOP OF THE LIST after 5.8.88.**
- **A long prompt of Qwen4 can end with a NullReferenceException (Lore, 12-29, seen once in five runs; in 5.8.86, 87 and 88, desktop only).** TJ 12-29: no release of its own, it goes out with the fast engines. A race between a paused part of the prompt and the loop that lets it go on. Repaired in ../wt-tq (`Graph/TurnTaking.cs`, NOT built, NOT tested), with a test that
  repeats the hand-over 300,000 times. Red-check: the same test with the old order.
- Downloads, two faults found by Data (12-29, read in the code by both of us, not tested; older than 5.8.88):
  1. A models host that accepts the first request and then says nothing is asked again and again (`RangeWatch`), and Hugging Face is never tried: the fallback in `HttpModelDownloader` needs an error. For the first part of a new download the second request should go to the twin on Hugging Face
     (nothing is stored yet; a download that goes on stays with its source). Check the other downloaders for the same (`BrowserModelDownload`, `HttpClientModelSource`). Test: a server that accepts and stays silent.
  2. `ModelsHost.MirrorContentIdAsync` asks for `mirror-manifest.json` of repositories that the host does not have: a red 404 in the console at each pull. Look into `mirrors.json` first, as `PreferredUrlAsync` does.
- **Updating a downloaded model (TJ, 12-28, passed on by Worf and Data).** Unsloth replaced its Qwen4 files under the same names and sizes, and BrainSpawn does not notice. Data builds the check and the update in SpawnDev.AI after 1.8.0; ML has to bring (read in the code 12-29, nothing built):
  1. A public question "is there a newer version?" for a repo's files. There is none: `GetContentIdAsync` answers with the recorded id of a stored file, and the hosts' lists (`Manifests`, `HfTrees` in ModelsHost) are read once per process, `AskAgain` is internal. It has to ask anew, and ask
     the place the download would use (`PreferredUrlAsync`: mirror or Hugging Face). Answers: same, newer, unknown. A mirror that is behind Hugging Face offers nothing new: then the mirror has to be refreshed. Qwen4 is not mirrored (Data read mirrors.json, 12-29; the only Unsloth file there is Qwen3-4B-Q4_0): its check asks Hugging Face.
     **WRITTEN 12-29 (NOT built, NOT tested): `IModelSource.CheckForUpdatesAsync(repo, files)`**, test `ModelUpdates_AReplacedFile_IsNoticed`. "Newer" from a mirrored repo only when the mirror's copy is Hugging Face's current one; otherwise "unknown" with the reason. It gives the new size too.
     For files stored without a record (Data's question, 12-29): **`IModelSource.HashStoredAsync(repo, file, progress)`** reads the file once, records its sha256 and gives it back (written, NOT built, NOT tested; test `ModelUpdates_AStoredFile_IsHashedOnRequest`).
     Read on the way: on the desktop every download is hashed and recorded already, so part 2 concerns browsers only, and there only without `HttpModelDownloader.CheckDownloads` (off by default; BrainSpawn and SpawnDev.AI do not set it).
     **So part 2 is not built: the switch does it better** (it hashes the bytes that arrived, and finds damage). Its cost could not be measured on a 60 MB/s line, phones hash 175 to 383 MB/s (Plans/download-sha256-2026-12-26.md). Missing before it is the default: one whole download with it on a real
     iPhone, which needs a public page: right after the next Pages deploy (Lore's command is in that plan).
  2. The published sha256 of a large file from Hugging Face, noted without hashing: asked before the first byte and again after the last, kept only when both agree (a branch can move in between). In a field of its own, NOT as the content id: SpawnDev.Hive shares files by that id, and it must stay
     a statement about bytes that were hashed or came from the mirror. Files downloaded before that have no note: "unknown", and hashing them once in the worker, when the user asks, settles it. The ETag is not relied on until it was compared across Hugging Face's CDN and the mirror.
  3. A new version beside the old one: downloaded under a key of its own, checked, then one small record per model switches all of its files at once; the old ones go when no page has them open. No moving of gigabytes. It needs the space for both: ask for the free space first and say so.
     Design (12-29, for Data's Plans/updating-models.md in SpawnDev.AI, branch data/ai-171; NOT built):
     - ONE switch for a list of files. One small record per store says which entry stands for which file; it is replaced whole (OPFS: at the writer's close; desktop: written beside and moved over), under a lock that all tabs and programs share. Ended before it: all old. After it: all new. Before the switch every new
       entry has to be complete and hashed, or the call refuses.
     - ONE VERSION for a whole load. A split model is opened file by file, and the part that sees after it: a switch in between would mix them. So the record is read once for a load, and all its files are opened by that reading. Needs a call that takes the whole list (or an object that holds the reading).
       Agreed with Data (12-29): send them the shape before writing it; a file of the list may be missing without an error (the part that sees: the model then answers text only). One switch can hold the files of several models: those that share a changed file are updated together or not at all.
     - A READER KEEPS ITS FILE. The old entries are only marked as replaced at the switch. ML removes them when their last reader closes. Readers in other tabs count too: today only range readers hold the page lock, for this every reader of an entry has to. What is left when a program ends goes at the next start,
       unless somebody reads it. Until then it counts as used space.
     - A stopped or failed update leaves a partial of the new entry, and that STAYS (Worf and Data, 12-29: with Qwen4 up to 36 GB): it notes the published sha256 it was begun with, and a second try goes on only while that is still the published one; otherwise it begins anew. Never one file of two versions.
       The clean-up at a start must not take it: only entries whose switch has happened.
     - MAKING ROOM in a full store (Data, 12-29). An update evicts no complete entry: no other model, and not the old version of its own (today's rule would, when it was not used since the page was opened: only the key being written is excluded). Full: it ends with `ModelStoreFullException`, the part and the old
       version stay, nothing is streamed past the store. For another download: partial downloads go first, an update's part last among them, then complete models as today; the old version of a RUNNING update never. (Once its part is gone there is no update any more, and the old version is a model like any other.)
       Whether a normal download may evict other complete models at all: Data asks TJ (today's rule is TJ's of 12-15); unchanged until then.
       Tests: a full store with an unused old version; another download beside a running update, and beside a stopped one.
     - A question without a request: how much of the new version is here, per file. And a call that throws away only the new version's part.
  Tests: a switch while a split model is being opened; a reader over the switch, in this tab and in another; ended before, in and after the switch; a server that changes a file under the same name and size; an update ended half way (the old model still opens); a model in several files where one fails; two tabs.

## 6. Later

- Inkling-2-Mini thinks before it answers even at effort level 0 (12-28, found with Data). Without tools: the prompt opens the answer as its template writes one without thoughts (12-28: works on the real file, five of five answers come directly and end behind their text). With tools: leave out the token `<|content_thinking|>` when the next one is chosen; the generator has no such choice yet.
- Qwen4's first word after about 30 s instead of 118 (Lore's idea, 12-28): answer from the model's file at first and fill host memory in the background. The store can do each, not one after the other. Together with the context's length that changes without a new load.
- First visit in a browser: "Speak and listen" takes 70 s when Chrome compiles every pipeline, 13 s later (Lore, 12-28; Kokoro 45 s, Parakeet 19 s). Find the pipelines that take longest, make them smaller, build them during the download. BrainSpawn speaks with the same models.
- A Vulkan backend for ILGPU (TJ, 12-27: an idea, not a task).
- In a browser, take a model file's content id from Ollama's manifest (Seven).
- Model files from another device of the same hive, so that a second PC does not download them again (Seven's design; after the work on phones).
