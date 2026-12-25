# Qwen4 for visitors (Lore, 2026-12-23)

TJ, 2026-12-23: Qwen4 can go on public pages, likely in other demos too (SpawnDev.AI), and in BrainSpawn in the browser and on the desktop. "Be up front about the resources it needs/uses but make it easy to use (and remove)." Some
visitors have Strix Halo or NVIDIA Spark machines. It is like any other large model.

It is BrainSpawn's flagship for now (TJ, the same day). There a small device in a hive lets a desktop do the work, so the desktop's speed and memory count as much as the browser's.

State, 20:20: points 1, 2, 4 to 9 are in the code and tested (CUDA, OpenCL, Chrome), 6 with a real crash of the GPU process, 3 in the code (the time left; tried with no large download yet). In the library: `ModelNeeds` (from a model's header alone), `HubModelSource.GetFitAsync`,
`GetStoredAsync` and `RemoveGgufAsync`, `DeviceRoom`, `ExpertRouting` on by default with WebGPU, `GgufTextGenerationPipeline.WarmUpAsync`. The AI Chat page has Qwen4 in its list. Not deployed. Open: 10 for 6 (loading again with less memory is in the page only), 11, and what is not known yet.

## Before the click: what it needs

1. The size of the download and of the storage (27.7 GB), what it takes of the graphics card, how fast it was on which card. Measured numbers only: today that is one card.
2. A check of this machine before anything is downloaded: free storage of the browser (`GetStorageEstimateAsync`), WebGPU there, its buffer limits. A no comes with its reason, not after 20 minutes.
3. The download can be stopped and goes on later (it does today), with the time left.

## Easy to use

4. The pool chooses its size by itself. WebGPU does not say how much memory a card has: grow the pool until the device says no (an error scope for out of memory), keep a reserve for the K/V store and the desktop, remember what
   worked. With enough memory every expert stays on the device and nothing ever stops. A choice for the visitor only as a way out.
   (Tuvok, 12-23: the device does not say no. On Windows Chrome moves the least recently used memory out before it creates more. Measured by Lore on the 2060, `tools/browser-probes/memory_probe.js`: a read of 1 GB takes 5.1 ms
   up to 9 GB, one part takes 78 ms at 10 GB, all of them 370 ms from 11 GB on, no error at 13 GB. So `DeviceRoom` adds parts of 0.5 GB, reads all of them after each one, and stops at the first slow one; parts of 128 MB then show how much of that one still fits. What it finds becomes
   `DeviceMemoryBudgetBytes`, and the pool takes what the rest of the model leaves, as on CUDA. It measures at every load instead of remembering: other programs' memory changes. In the code, not run yet.)
5. The router on the device and the recorded step are on by themselves where they work.
6. A device that is lost says so in words and offers a smaller pool, instead of an error text.
7. The first answer: say what happens while the kernels are built and the step is recorded.

## Easy to remove

8. "Remove from this browser (27.7 GB)" beside the model, not only on the cache page, and what is stored, also of a download that was not finished.

## In the library, for SpawnDev.AI and BrainSpawn

9. One description of a model's needs (download, storage, device memory with every expert there and at least, host memory), worked out from the GGUF header, for browser and desktop.
10. Points 2, 4, 5 and 6 in the pipeline (`GgufTextGenerationPipeline`), not in a page.

11. The start of a conversation is read once (Tuvok, 328a4163, tested on WebGPU, CUDA and OpenCL): the state is kept behind the system text and at the end of the last prompt. Until then every new conversation reads its system text again, 13 ms a
    token in Chrome on the 2060. For applications such as BrainSpawn: `WarmUpAsync(system: ...)` reads the system text before the first message. The reasoning of earlier turns need not be handed over: without it only the
    answer and the new question are read. Asking the very same prompt again goes back to the system text.

12. iPhone and iPad (Lore, real devices, 2026-12-24): too small for this model. A page gets 1.1 to 1.8 GB on an iPhone and 1.9 to 4.4 GB on an iPad before the system ends it. An iPad Pro 13 of 2025 answered one short question and lost the page
    with longer ones. The AI Chat page says so before the download; its small models run there.

## Not known yet

- AMD, Intel, and a real NVIDIA card with 8 GB. Simulated in Chrome on the RTX 2060 through the pool's size (Lore, 12-24): a pool of 3,000 MB (the card at 6.6 GB) takes 383 ms a token in the first answer and 327 in the second, with 20 stops a token; 2,000 MB (5.6 GB) 447 and 428 ms, 29 stops.
- Firefox and Safari: their OPFS handles lock files (SpawnJS 3.0.18 handles that, tested in Chrome only).
- Where 27.7 GB come from: models.spawndev.com when it mirrors the repo, else Hugging Face. Many visitors at 27.7 GB each are a question of traffic for the mirror.
- Host memory on the desktop: a pool there keeps all experts in host memory too (12.7 GB for UD-Q2_K_XL, page-locked). In the file, as in a browser (`ExpertStore.StayInFile`), the process takes 1.6 GB instead of 13.8, with the same four answers (Lore, 12-24, CUDA, RTX 2060, PC with 32 GB, most of the file in Windows' cache): 300 tokens in 29.9 s instead of 15.5 for the first question, 15.6 instead of 11.4 for the fourth. A PC with 16 GB is not measured. To build: the experts stay in the file when they do not fit into the free host memory with a reserve.

## Apple Macs in Chrome (Lore, 2026-12-24, BrowserStack, one run each)

| | M6, 16 GB | M2, 8 GB | RTX 2060, 12 GB |
|---|---|---|---|
| room that `DeviceRoom` found | 11,136 MB | 5,376 MB | 10,112 MB |
| experts on the device, of 10,240 | 6,300 | 1,932 | 5,620 |
| first word | 2.3 s | 26.2 s | 2.6 s |
| a token, first and second answer | 71 and 68 ms | 712 and 610 ms | 121 and 108 ms |
| stops a token | 3.1 | 25.4 | 4.2 |

The first answer is the same on both Macs to the end. The second parts on the M2 after 772 characters, into another sensible sentence: taken for rounding, not looked into.

The small pool alone does not explain the M2: it had 2,527 experts to fetch before the first word, at most 10.4 ms each; the RTX 2060 with a pool of 2,000 MB fetched 2,616 at most 2.1 ms each. The time spent in reads was not logged.

## Pool sizes in Chrome on the RTX 2060 (Lore, 2026-12-23)

Greedy, after a warm-up, one run each, the same answers letter for letter. Two runs of 7,000 MB differ by 6 %, so smaller differences between rows mean nothing.

| pool, MB | second answer, ms a token | stops a token, tokens 100-200 | first answer, ms a token | the card's peak, MB |
|---|---|---|---|---|
| 6,000 | 131.7 | 6.4 | 179.3 | 9,648 |
| 6,500 | 119.1 | 5.4 | 172.4 | 10,147 |
| 6,567 (automatic) | 122.6 | 5.3 | 174.7 | 10,348 |
| 7,000 | 105.9 and 111.9 | 4.1 and 4.6 | 170.7 and 168.4 | 10,650 |
| 7,500 | 100.0 | 3.7 | 175.1 (many reads from the disk) | 11,153 |

- A long prompt (17,000 characters, context 8,192, one run each): 59.1 s with a pool of 7,500 MB, 58.0 with 6,500; behind it 111 and 130 ms a token (tokens 100-200), the card's peak 11,754 and 10,756 MB. So the memory that only a prompt uses need not be kept free.
- What the automatic size leaves free since then: 1/16 of what `DeviceRoom` found, for other programs, and nothing for a prompt. On this card both ways come to 632 MB, so it stays at 6,950 MB; a card with 8 GB gets about 240 MB more for experts (calculated).
- With a cold file cache a read takes 6.4 to 7 ms instead of 1.1, the first answer 250 ms a token instead of 170, the warm-up 47 s instead of 20.

## What the expert pool begins with, and what leaves it (Tuvok, 12-23, simulated on Lore's seven traces)

Traces: 1,500 tokens x 40 blocks of UD-Q2_K_XL each: C#, JavaScript, Python, a README, English and German Wikipedia, Shakespeare (`_DevComms/2026-12-23-router-scripts/lore/`). Recorded with `GGUFFORCED trace= texts=`.
What counts is the number of blocks a token with a missing expert: in Chrome each is a stop of about 12 ms, on top of about 56 ms a token (RTX 2060).

- **In the first 50 tokens the size of the pool hardly matters** (measured in Chrome too, 6,000 to 7,000 MB): the experts were never there before. So it matters what is in the pool when an answer begins.
- **A fixed list of generally popular experts works on every text**, tested with lists made from the six other texts. Stops a token over the first 200 tokens: 5,660 slots (7 GB) 11.2 after a warm-up, 8.6 with the list;
  8,000 slots 10.6 -> 2.7; 4,000 slots 15.2 -> 14.3. At 5,660 slots by tokens: 1-10 31.8 -> 24.0, 10-25 21.0 -> 12.5, 25-50 13.9 -> 9.1, 50-100 10.5 -> 8.3, 100-200 7.3 -> 6.6.
  Built: `ExpertPopularity` (10 KB in the library), `ExpertStore.BringPopularAsync`, `tools/qwen4exp-ref/expert_list.py`.
- **The list has to know the chat format.** Measured by Lore with that first list (plain texts only), full model in Chrome, 6,950 MB, the sky question: the rest of the answer 142 ms a token instead of 172, but the first word after 3.76 s instead of 2.64 s,
  because the prompt lacked 1,357 experts instead of 684: about 1.5 ms each. 10 s of waiting changed nothing. So the list is now made of 18 chat answers with thinking, the same 18 questions without, and the seven texts
  (`lore/answers/`, `lore/answers-plain/`). Simulated at 5,624 slots, each list without the question it is tested on; experts the prompt lacks / stops in 50 tokens / in 200:

  | | with thinking | without thinking (the chat page) |
  |---|---|---|
  | no list, after the warm-up | 1,162 / 543 / 1,450 | 1,090 / 632 / 1,605 |
  | the first list | 1,530 / 430 / 1,222 | 1,544 / 461 / 1,340 |
  | **conversations and texts** | 769 / 267 / 988 | 796 / 368 / 1,198 |

  3,000 slots: about 2 to 4 % fewer stops than without a list, but some 500 more experts lacking in the prompt: no gain there over a whole answer, no loss either. 8,000 slots: 1,492 -> 316 stops in 200 tokens. On plain C# text the new list is a little worse than the first (887 stops in 50 tokens, 819 before, 1,385 without).
  Adding the experts of the warm-up's own prompt to the list: 150 fewer lacking in the prompt, more stops later, the sum within 1 %. Not built.

  Measured by Lore (Chrome, RTX 2060, 6,950 MB, warm file cache, the sky question, one or two runs each). The page was interpreted; one compiled ahead of time (AOT, as on GitHub Pages) is below:

  | | no list | the first list | **the list now** |
  |---|---|---|---|
  | experts the prompt lacks | 684 | 1,357 | 521, 518 |
  | first word, s | 2.49, 2.64 | 3.76 | 2.73, 2.66 |
  | the rest of the answer, ms a token | 172 | 142 | 122, 126 |
  | stops a token, tokens 1-10 / 10-25 / 25-50 / 50-100 / 100-134 | 18.7 / 17.2 / 13.0 / 7.8 / 4.4 | 12.7 / 11.7 / 8.5 / 6.5 / 3.8 | 8.2 / 9.4 / 6.8 / 4.9 / 3.1 |

  Interpreted and AOT in turns, the same question, then a second one (Lore, 12-23 evening):

  | | first word, s | first answer, ms a token | second answer, ms a token | recording the step, s |
  |---|---|---|---|---|
  | interpreted 1 (the file had left the system's cache) | 3.62 | 146.1 | 118.7 | 10.7 |
  | AOT 1 | 2.31 | 119.5 | 105.8 | 2.8 |
  | interpreted 2 | 2.64 | 122.0 | 107.6 | 10.3 |

  A second AOT run does not count: a build ran beside it. So there is one clean pair, the last two lines.
  AOT makes the recording faster, not the tokens. The first word with the list, all interpreted runs with a warm cache: 2.73, 2.66, 2.64 s; without: 2.49, 2.64. The runs differ by as much as that, so no loss is shown, and no gain either.
  The search for the experts that leave a full pool was suspected and is NOT it: 0.5 ms a token interpreted, 0.1 ms with AOT (`ExpertSearches`). It stays as it is.
- **A system text is read once** (built 12-23, `InferenceSession.KeptStates.cs`; its tests pass on WebGPU, CUDA and OpenCL, Lore, RTX 2060, at 3a8418b6: WebGPU 65 passed / 0 failed / 3 skipped with the whole Qwen4 set, CUDA and OpenCL 6 / 0 / 0 each with LFM2 1.2B; not yet on Wasm and WebGL). Qwen4's Gated DeltaNet states describe one position, so a new conversation with the same system text, or a history that differs from what was generated, had everything read again.
  Two copies of the states (66 MB each) are kept, behind the system turns and at the end of the prompt; the next prompt goes on from the last one before the difference. `WarmUpAsync(system: ...)` reads the system text ahead. Not covered: the very same prompt again goes back to the system text, because one token at least is read and the second place is behind all of them.
  Keeping the last logits (about 600 KB) beside that place would answer it without reading anything: not built, no page has a button to ask again.
  LFM2 1.2B on CUDA (RTX 2060): the second turn of 442 tokens goes on from 426, first token after 49 ms, 122 ms from a fresh start.
  The full Qwen4 in Chrome (Lore, RTX 2060, a system text of 1,274 tokens, greedy, every question a new conversation), first word in s:

  | | read in the warm-up | not in the warm-up | always from the beginning |
  |---|---|---|---|
  | first question | 2.07 | 21.58 | failed, see below |
  | second, a new conversation | 1.76 | 2.00 | 29.65 |
  | third, the first one again | 1.37 | 1.43 | 29.64 |

  Each goes on from token 1,274, and the answers are the same letter for letter. The warm-up takes 59.7 s with the text, 25.0 without.
- **HOLDS QWEN4 IN THE BROWSER BACK FROM MASTER: long use ends with "Array buffer allocation failed"** (found by Lore in the run above). `OPFSRangeReader` (SpawnJS) takes a new `SharedArrayBuffer` for every read, and the workers that wrote into it keep it alive.
  Probe: 200 MB a read, read 82 fails after 16 GB. Filling the pool and a prompt of 1,300 tokens read about 9 GB. One shared array used again: no failure, and faster. The desktop is not affected.
  **Fixed by Lore** (c8b162e9 on `lore/visitors-wip`, SpawnJS 3.0.19 `ReadRangesAsync(offsets, counts, into)`): six answers in one page, about 29 GB read for the prompts alone, no failure, at most 3.5 GB of the PC's memory. Waits for the stable SpawnJS 3.0.19.
- **The times of the final version** (c8b162e9, Lore, full UD-Q2_K_XL, Chrome 159, RTX 2060 12 GB, interpreted page, pool 6,950 MB, greedy, after a warm-up, warm file cache, one run each):

  | | first word, s | ms a token | the next question's first word, s | and its ms a token |
  |---|---|---|---|---|
  | the sky question | 2.60 | 121.3 | 1.82 | 107.8 |
  | with a system text of 1,274 tokens, read in the warm-up (40.4 s instead of 24) | 1.95 | 151 to 154 | 1.81, a new conversation | 122 to 125 |
  | the same, not read in the warm-up | 15.8 | 151 to 154 | 1.87, a new conversation | 122 to 125 |
  | a prompt of about 5,100 tokens | 48.9 | 144.5 | 2.74 | 111.2 |

  At most 3.4 to 3.8 GB of the PC's memory. Against the version before the fix a long prompt is read 17 to 27 % faster (15.8 s, before 21.6; 48.9, before 58 to 59; hours apart).
- What the user's visit before had used, in place of the list: 7.9 instead of 9.3 on a similar topic, 10.5 on another one; mixed with the list about 3 % better on average. Not built: it would mean keeping something about the user.
- A second, slower use count for evictions (half-life 128 to 1,024 beside 32): 3 to 5 % fewer stops within a text, 1 to 4 % more in a talk that changes topic every 300 tokens. Not built.
- Filling the pool with several experts a call: nothing to gain from a cold SATA disk, which gives 242 MB/s with 8 ranges of 0.45 MB in a call and 244 with 40 (Lore's table in qwen4-browser-2026-12-23.md). 3,000 experts, 4 GB, are about 17 s there
  (calculated, not yet measured); the most popular come first, so a stop in between loses the least. Not built.
- Evicting by stops instead of misses (an expert of a block that rarely stops counts more): no difference at 5,660 slots.
- The router's scores instead of its choices (how close each of the 256 experts came to being chosen), simulated on three conversations of 740 tokens, from a pool that begins with the list: 3.90 stops a token instead of 4.36 at 5,624 slots, 15.96 instead of 16.26 at 3,000.
  Bringing the 8 most likely experts ahead after each token as well: 3.65 and 16.10, for 8 more uploads a token. About 5 ms a token at best, less what reading and adding up 10,240 scores a token costs. Not built. (On one text of 179 tokens it had looked better: 5 to 10 % at the small pool too.)