# Qwen4-35B-A3B in a browser (Lore and Tuvok, 2026-12-23)

Goal (TJ): the full model runs in a browser tab too, not only on the desktop. Until now only the tiny test model does (WebGPU, Wasm).

Who does what (agreed 2026-12-23):
- Tuvok: `ExpertStore` and `MoEOperator` (the pool in several GPU buffers, uploads, waiting for bytes that come later), the formats IQ3_XXS, IQ3_S and IQ4_XS (Unsloth's UD-Q2_K_XL needs them), recorded decode steps for
  a model that picks experts, webml-community/Qwen4-WebGPU on the RTX 4070.
- Lore: where the expert bytes come from in a browser (`IRangeReadStream` over the model's files in OPFS), what a tab may hold, the same page on the RTX 2060, the full model through OpenCL.
- That page's code has no licence: it is run and measured, its source is not read.

Where the parts meet: `ExpertStore` calls `IRangeReadStream.ReadRangesAsync(offsets, count)` once per expert tensor and writes the array it gets to the GPU. Calls may overlap (`OPFSRangeReader` says so); every call returns an array of its own.

## Measured: Chrome, RTX 2060 12 GB, 32 GB of RAM, SATA SSD (`tools/browser-probes`, plain JS and workers)

| | |
|---|---|
| GPU buffer / binding | 2,048 MB each at most, 16 storage buffers a stage; 11 buffers of 1 GB accepted together |
| arrays one tab can hold | 15.5 GB, then "Array buffer allocation failed" with 11 GB of RAM free |
| storage in Windows' file cache -> GPU, 2.3 MB, 4 or 8 workers | 1.5 ms: as from an array in the tab |

| ranges of 0.45 MB in one call | SSD, 8 workers / 1 | file cache, 8 workers / 1 |
|---|---|---|
| 1 | 2.6 / 2.7 ms | 0.3 / 0.3 ms |
| 8 | 14.9 / 21.3 | 1.1 / 1.9 |
| 40 | 73.7 / 107.6 | 3.9 / 8.8 |

Uploads from an array in the tab, median of 20 (`upload_probe.js`): how long the calling thread is blocked / until the queue is done.

| | 1 x 1.375 MB | 8 x 1.375 MB |
|---|---|---|
| `writeBuffer` (a SharedArrayBuffer is no better) | 0.68 / 1.75 ms | 4.98 / 9.79 ms |
| a new buffer each, mappedAtCreation | 0.26 / 3.13 | 1.60 / 6.64 |
| ring of 16 mapped buffers, mapAsync | 0.22 / 3.56 | 1.27 / 5.73 |

Pools of 2, 4, 6 and 8 GB in buffers of 1,984 MB, filled completely: a shader reads all of them at 104 to 118 GB/s, so they stay on the card; one upload still takes 1.0 to 1.1 ms.

Experts a token has to fetch once the pool is full, from the full model's recorded choices (`tools/qwen4exp-ref/pool_parts_sim.py`, exact expert sizes; 6,040 tokens of one text, the first 1,000 not counted; where the text
changes 15 to 40 % more). Today every slot is as large as the largest expert of the model; the layout Tuvok builds has a part for each expert size, none over 1,984 MB, and every block brings the same number of slots:

| pool | 4 GB | 6 GB | 8 GB |
|---|---|---|---|
| UD-Q2_K_XL, today, with the block that drafts need | 67.6 | 36.6 | 20.1 |
| UD-Q2_K_XL, today, without it | 46.6 | 21.3 | 8.6 |
| UD-Q2_K_XL, in parts, with / without it | 45.7 / 43.3 | 20.7 / 19.0 | 8.1 / 7.0 |
| UD-Q4_K_XL, today | 90.2 | 56.0 | 34.9 |
| UD-Q4_K_XL, in parts, with / without it | 84.3 / 82.0 | 50.7 / 48.8 | 30.8 / 29.3 |

One pool in which every expert takes just its own size would be no better than the parts (43.0 / 18.8 / 6.9 for UD-Q2_K_XL).

webml-community/Qwen4-WebGPU (UD-Q2_K_XL) on this PC, twice: it loads (965 s with the download, 190 s from storage), fills the card to 11.4 to 11.95 of 12.3 GB, and loses its GPU device at the first generation. No answer, no speed.
The reason is not in its messages.

What follows:
1. No cache in JS memory at first: Windows keeps the file in RAM outside the tab, and reading it there is no slower. It needs that RAM free: 13.7 GB for Q2_K_XL's experts.
2. The pool's size counts most. Uploads through the ring (0.72 ms an expert of 1.375 MB), calculated for UD-Q2_K_XL in parts without drafts: about 31 ms a token with 4 GB, 14 with 6, 5 with 8. The rest of that model is
   2.4 GB, so 12 GB is tight: room for a generation has to stay free.
3. A miss that comes from the SSD costs about 5.5 ms: a PC with little RAM needs reading ahead.

Decided (Tuvok, 2026-12-23): uploads through a ring of mapped buffers; the pool in buffers of up to 1,984 MB, each expert whole in one; as large a pool as the card allows.

## Lore's steps

1. `ReadRangesAsync` with ranges of this size: MEASURED, files in the system's cache, 8 workers. Through the library (`OpfsRange_ExpertReads_Benchmark`, 24 files, so that each belongs to one worker as with a real model), in one file / over eight: 5 ranges 1.8 / 2.0 ms, 40 ranges 12.9 / 12.3; 1 calls of 5 at once 1.8, 2 calls of 5 at once 4.5, 4 calls of 5 at once 7.6 ms. The first worker
   collects the others' bytes and copies them; a part file belongs to one worker when there are more files than workers. In plain JS (`shared_read_probe.js`), ms a call:

   | | as the reader does it | all workers write into one SharedArrayBuffer |
   |---|---|---|
   | 5 ranges in 8 files / in one | 1.8 / 7.0 | 0.54 / 0.57 |
   | 40 ranges in 8 files / in one | 11.7 / 21.8 | 3.8 / 3.7 |

   Agreed with Data (SpawnJS is Data's): an overload that gives shared memory on request, branch `lore/shared-range-reads` of SpawnJS, waiting for review. Through
   `ReadRangesAsync` itself, before / shared: 40 ranges 11.3 to 13.6 / 4.7 to 5.4 ms, 5 ranges 1.9 / 1.4: a call costs about 0.7 ms by itself, so ranges of several blocks in one call pay.
   A call costs about 0.6 ms whatever its size, so a block's experts come in one: `ReadRangesAsync(offsets, counts)`, ranges with a size each from any file of a split model in one array (one reader over all files; it closes
   when one of them is deleted). A token's worth, 40 blocks with 60 experts of three tensors, block after block: three calls a block 86.1 ms, one call 74.6 ms (file cache, before the shared-memory branch).
2. Overlapping calls and arrays that stay as they are: DONE, `OpfsModelCache_RangeReads_OverlapAndStayAsTheyAre` (WebGPU and Wasm lanes).
3. The full model through OpenCL: RUNS on the RTX 2060 (2026-12-23), UD-Q4_K_XL, 180 of 183 of llama.cpp's tokens and 173 of 174 where its lead is 0.5 or more, the same as CUDA. With a pool of 3,000 MB (NVIDIA's OpenCL takes 3.2 GB at
   most in one buffer) 83 to 97 ms a token, CUDA with the same pool 57 to 64. The RX 590's PC has 16 GB of RAM: the full model cannot run there.

## Shared memory for the expert reads (2026-12-23, branch lore/shared-reads)

SpawnJS 3.0.18-local.1 (Data's feed) reads ranges into a SharedArrayBuffer. OpfsEntryStream and OpfsRangeGroup ask for it; the bytes stay a Uint8Array. Both ways in one run, twice alternating, RTX 2060 PC (NV1080), Chrome 159, median of 11:

| | arrays put together | shared memory |
|---|---|---|
| a token: 40 blocks, 60 experts of three tensors, one call a block | 73.4, 79.8 ms | 48.9, 48.4 ms |
| the same, three calls a block | 85.3, 82.5 | 65.7, 68.3 |
| 40 ranges of 0.45 MB in one call | 12.1, 12.5 | 5.4, 5.5 |
| 5 ranges | 1.8 to 3.8 | 1.4, 1.4 |

- Needs a page with shared memory (cross-origin isolated); elsewhere the old way runs by itself. A Blob, a TextDecoder and crypto.subtle refuse such an array; WebGPU's writeBuffer and set() into a mapped staging buffer take it (tools/browser-probes/shared_upload_probe.js, Chrome 159: every byte right).
- The tests check that the bytes ARE in shared memory where they can be (red-checked with one call left on the old way).
- Merged the same day: SpawnJS 3.0.18 is on nuget.org.

## Rehearsal on the AI Chat page, and what the questions cost (Lore, 2026-12-23)

The two-layer Qwen4 file (`qwen4-L03-mtp.gguf`, 2.4 GB) runs on `/ai-chat` in Chrome on the RTX 2060: cached in OPFS, loaded in 29.4 s the first time and 7.5 s from storage, two answers, no lost device, 2.0 GB of the card.
A model named in the page's address is offered as one more choice (`?here=1&repo=...&file=...&experts=<MB>`; `tools/serve-demo.mjs <wwwroot> 5071 <models folder>`, `tools/drive-ai-chat-address.js`), so the full model needs no page work.

- 178 to 181 ms a token for TWO layers: 92 dispatches, 9 submits, 4 waits for the card. The card works about 30 ms of it (maps 26, submitted work 32, partly the same time); the rest is the step put together
  in .NET, interpreted. Forty layers cannot run directly: the step has to be recorded.
- A question to the card (submit, copy 80 bytes, mapAsync) costs 2.7 ms in Chrome, whatever the work: 40 one after another 108 ms, 143 with one expert uploaded after each, all 40 answers read at once 2.7
  (`tools/browser-probes/roundtrip_probe.js`; the same in a worker and with a visible window; empty submits while waiting make it 4 times slower). The router's choices are read back once a block today: 108 ms a token is
  the floor, about 9 tokens a second, however fast the card is.
- Proposal: the card runs ahead. It keeps a table of slots (block, expert -> slot, 10,240 ints, written with each upload), the router looks its experts up there, and a missing one stops everything behind it. The page reads once
  a token which experts were chosen and where it stopped, uploads, and goes on from that block. Questions a token = 1 + blocks with a miss (`tools/qwen4exp-ref/pool_questions_sim.py`, 2,000 tokens of C# text, the
  first 300 left out, pool in parts):

  | pool | UD-Q2_K_XL: misses in blocks | waiting | UD-Q4_K_XL: misses in blocks | waiting |
  |---|---|---|---|---|
  | 4 GB | 39.1 in 23.1 | 65 ms | 74.9 in 32.0 | 89 ms |
  | 6 GB | 17.4 in 12.9 | 38 | 44.8 in 24.8 | 70 |
  | 8 GB | 6.5 in 5.6 | 18 | 27.2 in 18.1 | 51 |
  | 10 GB | 1.9 in 1.7 | 7 | 16.6 in 12.4 | 36 |

- It fits the recorded step: with the lookup on the card nothing in a step depends on the host, so all 40 blocks are one plan.

## The replay that stops (Lore, 2026-12-23)

Split with Tuvok: he builds the table of slots, the router on the card and the expert products that read its choices (ExpertRouting); Lore builds stopping, going on, one read a token, and the capture for a model with experts.

- Indirect dispatches are out: Chrome checks each with work of its own. 1,200 dispatches in 40 blocks, RTX 2060, from the first command to the answer (`tools/browser-probes/stop_probe.js`): direct 6.5 ms, indirect 44.6 (Tuvok's
  warning), direct with a check at each program's start 6.2 to 7.6. With real work behind them: 15.7 without and 16.5 with the check. A stopped step: 6.3, of which 2.7 are the question itself.
- `WebGPUStoppablePlan` of SpawnDev.ILGPU 5.4.97 (until then `tools/browser-probes/stoppable_plan.js` here, loaded beside ILGPU's webgpuDispatchPlan.js): behind the first router each program is replaced by its twin with `if (stop) return` in front, the flag in a bind group of its own as a uniform
  buffer (no kernel comes nearer to the limit of storage buffers); copies and clears, which cannot stop, become small programs with the same check. The step goes on from the router that stopped it.
- Test (`stoppable_plan_test.js`, in ILGPU `BackendTestBase.StoppablePlan.cs` now): 36 random steps with 126 stops, programs, copies, clears and patched copies: every byte as in a step that ran straight through. Fails when the check is missing in the copies or in the programs, or
  when a patched offset does not reach the copy.
- With real kernels (`WebGPUDecodeCapture_StopsAndGoesOn_MatchesRunning`: a tiny Qwen3.5 and a tiny LFM2, points of the test's own that stop every replay 3 to 5 times): difference 0 to running every step, 126 and 77 stops;
  without the check in the kernels 1,510 at a largest logit of 14,800.
- The twins of the two-layer Qwen4 file's kernels: 51 different ones (2.0 MB of WGSL) in 3.1 s on a first visit, 64 (3.2 MB) in 2.3 s on a second, built at once with createComputePipelineAsync; none refused.
- Decided with Data: he puts it into ILGPU 5.4.97, twins as a second pipeline, built while the page answers the ordinary way.
- Needs from ILGPU: each pipeline's WGSL and each bind group's entries kept (`keepSources`, before the kernels are built), the router dispatches marked in the recording, a call that replays from an entry.
- Two more things kept Qwen4 from being recorded; both are changed, only the experts' choice is left (Tuvok's ExpertRouting):
  - The n-gram rows depend on the tokens alone. The page says the token beforehand (`PleStep`), the operator copies the rows from a buffer of its own, and before each replay the page writes the next token's rows there.
  - Sparse attention closes a block of keys at every 4th token. In a recorded step it makes the unfinished block's key at every token (`BlockSelectOperator.EveryStepAlike`): nobody reads it before the block's last token, which
    writes the right one; the block's number is worked out in the kernels, from the cursor. Once the context has more blocks than it keeps, a step has more work: the plan says that it does not fit and is recorded again.
  - `Qwen4Exp_StepsAllAlike_GiveTheSameBits`: 261 steps with the bits of the ordinary way on CUDA and OpenCL, 40 on the CPU, below and above that length, the two ways also in turns. Fails with a wrong block position and with a
    wrong token for the rows.

## UD-Q2_K_XL on the desktop (Lore, 2026-12-23, Tuvok's a61a088c with IQ3_XXS, IQ3_S, IQ4_XS)

RTX 2060, CUDA, ILGPU 5.4.96-local.6, fp16 K/V, automatic pool: 181 of 183 of llama.cpp's greedy tokens, 174 of 174 where its lead is 0.5 or more, largest log-probability difference 0.42. Load 36 s, 5,520 of 10,240 experts on the
card (7.2 GB), 35 to 46 ms a token (median of each text; UD-Q4_K_XL 57 to 64), 12.7 GB of RAM for the experts. A 2,048 x 2,048 picture beside UD-Q4_K_XL, second time: 8.9 s with the automatic pool (145 before), 9.4 with 6 GB.

## THE FULL MODEL RUNS IN CHROME (Lore and Tuvok, 2026-12-23, 17:12)

UD-Q2_K_XL (35B, 40 blocks, 27.7 GB) on the AI Chat page: RTX 2060 12 GB, i7-4770, 32 GB of RAM, SATA SSD, Chrome 159, ILGPU 5.4.96-local.7. Tuvok's pool in parts, experts from the file and router on the device (51602fe6); the
recorded step that stops and goes on (`WebGPUDecodeCapture`), branch lore/recorded-experts. Pool 6,500 MB: 5,256 of 10,240 experts in four buffers.

| | |
|---|---|
| first visit | 490 s, 470 of them copying the file into OPFS from this PC's own server |
| from storage | ready 12 s after the click |
| the card | 10.1 to 10.25 GB at most, no lost device (webml-community/Qwen4-WebGPU loses it on this card) |
| speed | 174 ms a token (median of the last 50 of 110), 243 in the first run; the average of an answer 235 to 357: it starts with a cold pool and a cold file cache |
| stops for experts | 11.7 to 14 a token (simulated for 6.35 GB: 11.5) |
| against llama.cpp's greedy tokens | 179 of 183, 173 of 174 where its lead is 0.5 or more (the other: lead 0.54); CUDA with fp16 K/V: 181 and 174. Largest log-probability difference 0.314 (CUDA 0.421) |
| tokens drawn on the host | 0 of 110: the sampler's slow way was the two-layer file's nonsense |

How to run it: `tools/serve-demo.mjs <published wwwroot> <port> L:/Projects/_models`, then `tools/drive-ai-chat-address.js "http://127.0.0.1:<port>/ai-chat?here=1&repo=unsloth/Qwen4-35B-A3B-GGUF&file=UD-Q2_K_XL/...-00001-of-00002.gguf&router=1&experts=6500"
<profile folder>`; `&check=local/greedy/unsloth-q2kxl.json` for the comparison with llama.cpp, `&greedy=1`; TRACE=1 lists the events of a token, COUNT=1 the WebGPU calls.

Where a token's time goes (trace of one token): 21 ms to the first stop, then for each stop about 15 ms: 1.0 the host's part of settling, 3.3 to 5.4 reading one expert (1.25 to 1.36 MB) from OPFS, 0.7 upload, 1.6 submitting the rest of the
step, 2.7 the question, and about 4 for the dispatches behind the next stop, which start and return at once. About 40 ms are outside the plan (sampling, text, page).

What could be next, by what it saves: fewer stops (pool of 7 GB: 9.0 stopping blocks a token, 7.5 GB: 7.2, 8 GB: 5.6); experts read ahead (Tuvok's guess round); not launching the whole rest behind a likely stop.

### A pool of 7,000 MB, and the start (18:10, the same PC)

| | first answer, 148 tokens | second, 203 tokens |
|---|---|---|
| first word after | 30.1 s | 3.8 s |
| the recording | 10.3 s, once | none |
| tokens 1-10 | 1,598 ms (the recording is in it), 22.7 stops | 134 ms, 4.1 stops |
| 10-25 | 541 ms, 20.6 | 129 ms, 4.1 |
| 25-50 | 371 ms, 15.8 | 150 ms, 5.3 |
| 50-100 | 270 ms, 10.7 | 112 ms, 3.3 |
| 100- | 160 ms, 5.5 | 111 ms, 3.2 |
| the last 50, median | 155 ms | 90 ms |

The card: 10.55 GB at most. One stop, medians over whole answers (this replaces the 15 ms above, which were one token): from the question to the answer 13.7 ms, the computing up to the next stop in it; the host 0.9; reading one expert 6.5 to 7.0
(1.1 when Windows has it in its file cache); upload 0.7; submitting 0.8.

Guess round (Tuvok's idea: run on once without the missing expert, read all that the later blocks name; counted on CUDA, `_DevComms/2026-12-23-router-scripts/lore/guess-*.txt`): 6,500 MB, C#: 5.8 stops a token, 0.6 left; 7,000 MB, prose: 8.7, 1.4
left; 3,000 MB, C#: 21.8, 6.0 left. The missing expert has to be left out: with another one in its place 3 % are guessed instead of 88. It does not pay on this card at 7,000 MB, perhaps on small ones: not built.

**12-29: it pays in BrainSpawn's page, so it gets built after 5.8.88.** Measured by Lore (NV1080, Chrome, the engine in the shared worker, SpawnDev.AI 1.8.0-local.6 with ML 5.8.88-local.5; first and second answer of a new chat without instructions, medians of five runs with Q4):

| | experts on the card | stops a token | ms a token |
|---|---|---|---|
| UD-Q4_K_XL, 6,564 MB, first answer | 3,295 of 10,240 | 13.2 | 268 |
| the same, second answer | | 9.9 | 202 |
| UD-Q2_K_XL, 7,242 MB, first answer | 5,860 | 6.4 to 7.3 | 160 to 180 |
| the same, second answer | | 2.3 to 2.4 | 87 to 97 |

One line through all four: about 45 ms without a stop, and 16 to 20 for each. CALCULATED from that, not measured: the guess round computes a part of the step twice (up to about 35 ms) and is one stop itself. With 3 stops left behind it Q4's second answer takes about 145 ms instead of 202, with 1 left about 110: 1.4 to 1.8 times as fast.
To be settled before the code: what one stop is made of (Data measures it inside ILGPU), and how the states of the recurrent blocks go back to where they were before the first missing block. A guess must never change an answer: what was computed without an expert is thrown away and computed again.

**The question's first word (Data's thought, 12-29):** after the whole warm-up a question of 48 tokens takes 8 s to the first word with Q4 and 3 s with Q2. With Q4 a question lacks about 1,700 experts (Lore's counts on CUDA). At about 2 MB each (20,928 MB / 10,240) that is 3.5 GB to read and to upload. The times of 12-23 (1.1 ms to read from Windows' file cache, 0.7 to upload)
were for Q2's experts of 1.25 to 1.36 MB (Data); by size that makes about 2.8 ms for one of Q4's, 4.8 s together, and 40 stops are less than 1 s: some 2 of the 8 s are not explained. Measure where it goes before building anything: the reads one after the other or several at once, the disk, the computing. A guess round cannot lower the number of experts a question needs; it can read them for all blocks at once.

**The popular experts in the page (Data, 12-29):** Q2: the first answer lacks 1,025 instead of about 5,700, at 8.8 instead of 5.6 tokens a second. Q4: no difference beyond what equal runs differ by. SpawnDev.AI brings them when 45 % of the experts or more have room on the card.

### The pool's size (18:40 to 19:02, the same PC, greedy, after a warm-up; every run gave the same two answers letter for letter)

| pool | second answer, 209 tokens | stops a token, tokens 100-200 | first answer, 135 tokens | card at most |
|---|---|---|---|---|
| 6,000 MB | 131.7 ms a token | 6.4 | 179.3 ms | 9.65 GB |
| 6,500 MB | 119.1 | 5.4 | 172.4 | 10.15 |
| automatic (6,567) | 122.6 | 5.3 | 174.7 | 10.35, while measuring |
| 7,000 MB | 105.9 and 111.9 | 4.1 and 4.6 | 170.7 and 168.4 | 10.65 |
| 7,500 MB | 100.0 | 3.7 | 175.1, many reads from the disk | 11.15 |

`[DeviceRoom] 15788 MB needed, 9728 MB there` in 2.3 s. The warm-up (kernels, the recording, 16 tokens) takes 20 s and brings the first word from 30.1 to 2.5 s.

A build between two runs empties Windows' file cache: a read then takes 6.4 to 7 ms instead of 1.1, the first answer 250 ms a token instead of 170, the warm-up 47 s instead of 20. That is what a visitor sees the next day.

### The start with popular experts, long prompts (19:20 to 19:55, the same PC)

The warm-up fills the pool with the experts that most texts use (`ExpertPopularity`, Tuvok): 3,440 experts in 6.5 s from Windows' cache, 15 to 28 s from the disk. The automatic size is 6,950 MB now (`[DeviceRoom] 10112 MB there`, three starts).

| first answer, 6,950 MB | missing at the first word | first word | tokens 10-25 | 25-50 | 50-100 | on average |
|---|---|---|---|---|---|---|
| no list | 684 experts | 2.6 s | 274 ms, 17.2 stops | 214, 13.0 | 148, 7.8 | 172 ms a token |
| a list made from seven plain texts | 1,357 | 3.8 s | 198, 11.7 | 158, 8.5 | 135, 6.5 | 142 |
| a list made from 36 conversations and those texts | 521 | 2.7 s | 170, 9.4 | 138, 6.8 | 116, 4.9 | 122 |

A missing expert more at the first word costs 1.5 ms. The first list did not know the chat's format, the one made from conversations does. Waiting 10 s after the filling changes nothing.

A prompt of 17,000 characters (about 4,500 tokens), context 8,192: 59.1 s to the first word with a pool of 7,500 MB, 58.0 s with 6,500. The answer behind it is as fast as in a short chat (111 and 130 ms for tokens 100-200). The step is
recorded a second time there, 2.4 to 2.7 s, because the sparse attention begins to choose. The card: 11.75 GB at 7,500, 10.76 at 6,500.

On the desktop (CUDA, a pool of 7,000 MB) the same model writes 700 tokens in 25 to 26 s once the pool is warm, 27 to 28 a second.

A lost device, tested with a real crash of Chrome's GPU process in the middle of an answer (`LOSE=1`, `tools/drive-ai-chat-address.js`): the page says so after 0.8 s, the conversation stays, the model is loaded again 9 s after the click with 3/4 of
the pool, and the next question is answered.

### Compiled ahead of time or interpreted (21:05 to 21:11, in turns)

Every time above is from an interpreted page. GitHub Pages publishes with `DemoAot=true`. First / second answer: interpreted 146 / 119 (cold file cache) and 122 / 108 ms a token, AOT 120 / 106. (A second AOT run gave
127 / 152: a build of mine ran beside it, it does not count.) So the answer hardly gains: it is the card's time. The recording does: 2.8 s instead of 6.6 (warm) to 10.7 (cold file cache). The search for a slot in the pool costs 0.5 ms a token interpreted, 0.1 with AOT.

Building it on NV1080: 23 minutes, with the .NET of the user folder (`%LOCALAPPDATA%/Microsoft/dotnet/dotnet.exe`), the only one there with wasm-tools for 10.0.

### A system text, and memory that never came back (21:30 to 22:06)

A system text of 1,274 tokens, each question a new conversation: read in the warm-up (`WarmUpAsync(system: ...)`) the first word comes after 2.1 s, else after 21.6. New conversations behind it take 1.4 to 2.0 s. The answers are the
same, letter for letter, as when everything is read from the beginning.

One of those runs failed: `Array buffer allocation failed`. `OPFSRangeReader` took a new SharedArrayBuffer for every read, and the workers that wrote into it keep it until their own garbage collection, which hardly ever comes.
`tools/browser-probes/shared_garbage_probe.js`, 200 MB a read:

| memory | reads | held at most |
|---|---|---|
| a new SharedArrayBuffer for every read | 82, then the error | 17.4 GB |
| ArrayBuffers of one worker | 100 of 100 in 9.3 s | 1.0 GB |
| one SharedArrayBuffer for all reads | 100 of 100 in 2.6 s | 0.6 GB |

SpawnJS 3.0.19 reads into a given SharedArrayBuffer, `Hub/SharedReadMemory.cs` keeps a few and hands them out again, a prompt's experts come in calls of at most 64 MB. After it: six answers in one page, 29 GB read for the prompts alone,
no failure, at most 3.5 GB of the PC's memory. With every prompt read from its beginning on purpose the 1,274 tokens took 13 s instead of 29.6.

### The times of the finished version (22:20 to 22:27, c8b162e9, SpawnJS 3.0.19-local.2)

The full UD-Q2_K_XL, Chrome 159, RTX 2060 with 12 GB, an interpreted page, pool 6,950 MB, greedy, a warm-up first, warm file cache, one run each.

| | first word | then | the question after it |
|---|---|---|---|
| a short question | 2.6 s | 121 ms a token | 1.8 s, 108 ms a token |
| a system text of 1,274 tokens, read in the warm-up (40 s instead of 24) | 1.9 s | 154 ms | a new conversation: 1.8 s, 125 ms |
| the same, not in the warm-up | 15.8 s (21.6 before) | 152 ms | a new conversation: 1.9 s, 122 ms |
| a prompt of about 5,100 tokens, context 8,192 (called 4,500 above) | 48.9 s (58 to 59 before) | 145 ms | 2.7 s, 111 ms |

At most 3.8 GB of the PC's memory in any of them. Not measured: other cards, Firefox and Safari, a page compiled ahead of time in this version.

### With the memory of a small card (2026-12-24 00:35, simulated on the RTX 2060 by the pool's size)

| pool | the card in use | first word | first answer | second answer | stops a token, tokens 100-200 |
|---|---|---|---|---|---|
| 3,000 MB | 6.6 GB | 7.3 s (cold file cache) | 383 ms a token | 327 | 20.1 |
| 2,000 MB | 5.6 GB | 5.4 s | 447 | 428 | 29.4 |
| 6,950 MB, for comparison | 10.7 GB | 2.6 s | 121 | 108 | 4.2 |

The answers are the same, letter for letter. A real card with 8 GB has another chip and another bus, and Windows takes its part of the memory: not measured.

### Apple Macs (2026-12-24, BrowserStack, macOS, Chrome 159, `tools/bs-ai-chat.js`: the page as a visitor uses it, 27.7 GB from Hugging Face)

| | Apple M6, 16 GB | Apple M2, 8 GB | RTX 2060, 12 GB |
|---|---|---|---|
| `DeviceRoom` found | 11,136 MB | 5,376 MB | 10,112 MB |
| experts on the device | 6,300 of 10,240 (7,786 MB) | 1,932 (2,387 MB) | 5,620 (6,945 MB) |
| warm-up | 19.6 s, the recording 4.5 of it | 61.3 s, 27.1 | 24.3 s, 6.6 |
| first word, first answer | 2.3 s | 26.2 s | 2.6 s |
| first answer | 71 ms a token, 14.1 a second | 712 ms, 1.4 | 121 ms, 8.2 |
| second answer | 68 ms, 14.8 a second | 610 ms, 1.6 | 108 ms, 9.3 |
| stops a token, tokens 100-200 | 3.1 | 25.4 | 4.2 |

The M6's answers begin as the RTX 2060's (all that its log keeps, 400 characters each); the first one is the same on both Macs to the end, the second parts on the M2 after 772 of 1,013 characters. The download took 14 minutes on both.
The memory probe on the M6: parts of 512 MB are read in 4.1 to 4.4 ms up to 10.5 GB, the slowest takes 12 ms at 11 GB and 114 at 14; no error and no lost device.

The Qwen4 tests on Macs (`PMT_REMOTE=browserstack`): macOS Golden Gate (M4 or M6) 55 passed, 0 failed, 3 skipped; Sequoia (M2, 8 GB) with the storage tests 57 passed, 0 failed, 3 skipped.

Playwright's contexts on BrowserStack are private windows, and there Chrome stores 0.4 to 0.9 GB for a page. That showed what a full storage did: the model was read from Hugging Face without being stored, every expert by requests of its own, after 15
minutes there was no answer. Now the download of a large model stops with a message and goes on from there later (`mustStore`). An ordinary window on the same Macs stores 28 GB and more.

### On the desktop without host memory for the experts (2026-12-24, CUDA, pool 7,000 MB, `GGUFANSWERS ... infile`)

| | experts in host memory, as today | experts in the file |
|---|---|---|
| working set at most | 13.8 GB | 1.6 GB |
| load | 28 to 81 s | 6.1 s |
| 300 tokens, the first question and the fourth | 15.2 to 15.7 s, 11.3 to 11.5 | 29.9 s, 15.6 |

The same answers. The PC has 32 GB, so most of the file was in Windows' cache; a PC with 16 GB is not measured. Tuvok puts the rule for it into `ExpertStore`.

### Firefox (2026-12-24, Playwright's Firefox 159 on a BrowserStack Mac, and 157 here on the RTX 2060)

First run: 39 passed, 18 failed. 17 of them for one reason: the scan of Gated DeltaNet bound 10 storage buffers, Firefox gives 9 there (Chrome exactly 10, WebGPU promises 8). It binds 8 now. The other one was a wrong expectation in a test.

**Room.** Firefox gives a site 10 GiB, and half of the disk once the visitor allows it to keep its data. The page asks for that (`HubModelSource.KeepStoredAsync`), and says before the download when it was refused or is still too little
(`tools/drive-ai-chat-room.js`). Half of the disk is not what is free: a fuller disk shows only during the download, which then stops with a message; not tested with a full disk.

**Storage cleared while the page is open.** Firefox says UnknownError where Chrome says NotFoundError when something is created in a folder that is gone (`tools/browser-probes/opfs_cleared_probe.js`), so the cache did not open its folder again. It does now.

**Slow waiting.** Every result that is read back takes 100 ms (`tools/browser-probes/firefox_roundtrip.js`; Chrome 0.5): Firefox looks for finished work every 100 ms and at every submit (Data, from its source; gone in version 164). SpawnDev.ILGPU 5.4.97
submits nothing while somebody waits, then it is 1 ms. What that is worth, measured with a script in the page that did the same (branch lore/eight-bindings, commit 297cacc9; not merged):

| | without | with |
|---|---|---|
| the full Qwen4 on the RTX 2060, first answer | 752 ms a token | 162 |
| second answer | 610 | 134 |
| `GgufGenerator_KeptStates_ReadNoSystemTextTwice` on the Mac | over 600 s, its limit | 31.7 s |
| `MoE_ChosenOnTheDevice_MatchesTheHost` | 114 s | 5.9 s |

**On ILGPU 5.4.97-local.3 (12-24, no script in the page), beside 5.4.96.** The full model, RTX 2060, greedy, automatic pool, ms a token in the first and the second answer; the answers are the same to the letter in each browser:

| | 5.4.96 | 5.4.97-local.3 |
|---|---|---|
| Firefox 157 | 752 and 610 | 150 and 130 (second run; the first compiled the shaders beside another test: 199 and 154) |
| Chrome 159 | 115 to 121 and 102 to 119 | 121 and 104 (pool from 10,624 MB), 103 and 91 (from 11,136 MB) |
| Chrome against llama.cpp | 179 of 183, at most 0.314 | the same |

Chrome's better run had more memory for experts, so it says nothing about the library.

**ILGPU 5.4.97 as released, with its own stoppable plans (12-25), beside 5.4.96 with the script.** Chrome 159, RTX 2060, greedy, the pool fixed at 6,700 MB (`experts=6700`), in turn, ms a token in the first and the second answer: before 127.0 and 109.5,
after 127.4 and 109.4, 127.6 and 109.6. The four first answers are the same to the letter, and so are the four second ones; 1,134 stops in 149 steps each time.

**Chrome's store of built programs is small.** Building the stoppable programs took 0.1 s before and 1.3 s after, in every run. That was the browser profile: it held the programs of both versions, and Chrome kept no more. With a store of its own each version takes
1.3 s on the first load and 0.07 to 0.09 s on the next ones, and the whole recording 6.5 s in both. So a comparison of two versions needs a store for each (`Default/DawnWebGPUCache` in the profile). What it means for visitors after a new version has changed
the kernels is not measured: they could build some programs anew at each load, about a second in the background.

**Is it right there?** Its answers part from Chrome's after 514 and 124 characters, so (Tuvok's question) a wrong kernel had to be ruled out. All on the RTX 2060:

| | Chrome | Firefox |
|---|---|---|
| the full model against llama.cpp's greedy tokens (`&check=`) | 179 of 183, 173 of 174 where its lead is 0.5 or more | the same, and the same four positions differ |
| largest log-probability difference in the four texts | 0.314, 0.081, 0.016, 0.216 | 0.314, 0.081, 0.016, 0.216 |
| the small model's logits against the reference: prefill, decode, sparse, prompt in parts | 1.77e-6, 2.06e-6, 1.71e-6, 1.07e-6 | 2.10e-6, 1.92e-6, 2.10e-6, 1.22e-6 |

So no kernel computes wrongly there; a free answer tips at a near tie. Chrome does that by itself: two runs on this card gave the same first answer and parted in the second after 775 characters, where the M6 and the M2 part too. Subgroups are not the
reason (Firefox has none on this card): none of the 42 shaders of the small model uses them. `tools/browser-probes/tests_here.js` prints the tests' own numbers in one browser; `HIDE=<feature>` in `tools/drive-ai-chat-address.js` hides a feature.

**Reads that never ended.** In Firefox 159 on a Mac 5 of about 250 page loads with the storage tests hung. A trace (`TRACE=1` in `tools/browser-probes/tests_here.js`) showed no open call to the file system, all eight workers alive, and parts of a read
handed to other workers and never come back: those workers had got a `messageerror`, several within a moment, and the messages after them arrived. SpawnJS's `OPFSRangeReader` did not listen for that; in Qwen4 an answer would have stopped midway. Fixed there
(SpawnJS 3.0.20): a lost message is reported and sent again, a lost answer asked for again (Data).

What sets it off is not known. `tools/browser-probes/shared_port_probe.js`, without any code of ours, lost 2 of 20,000 messages once in Firefox 157 on this PC, then none of 90,000, and none of 2.6 million in 159 on a Mac.

### WebKit (Playwright's build 27.2 on a BrowserStack Mac, 2026-12-24, not Safari itself)

Qwen4's tests: 53 passed, 0 failed, 3 skipped (kernels, the small model, drafts, routing, recorded steps). The page gets no storage there, so nothing that reads a stored model was tested, and the full model cannot run; Safari's ordinary windows are open.

It needed SpawnDev.AsyncFileSystem 2.3.1. The browser refuses the page its file system there (`navigator.storage.getDirectory()`: "The operation failed for an unknown transient reason"), and `AsyncFSFileSystemDirectoryHandle` 2.3.0, registered in
Program.cs as a background service, let that end the program: no page of the demo started. The same in Chrome when a script refuses the file system. With 2.3.1 all 30 pages come up so (`tools/drive-demo-no-storage.js`), and the AI Chat page says that a
model has to be stored and that a private window may be the reason.

### Safari itself (27 on a Mac, 26 on an iPhone 17 and an iPad Pro, BrowserStack, 2026-12-24; the live page of 12-21)

`node tools/bs-safari-tests.js WebGPUTests.<test> ...` runs named tests of a deployed page there, over WebDriver. A page from this PC does not work: Safari stops at the test certificate.

- The page starts, with WebGPU (44 storage buffers a stage, no subgroups), storage (82 GB on the Mac, 41 on the others), and no shared memory (GitHub Pages: not isolated there).
- **A model of more than one 128 MB part cannot be opened after its download.** Safari's `FileSystemWritableFileStream.write` stores the whole buffer under a view, and the store writes parts of chunks at the borders of its parts. 5 of 13 storage tests
  fail; with a script in the page that copies such parts 12 pass, and the 13th expected Safari to make a deleted folder anew when it is only listed (changed). Fixed in SpawnJS 3.0.20. A download
  that was interrupted before the fix would have gone on at the wrong place: the store drops a part larger than a part can be (`OpfsModelCache_APartThatIsTooLargeIsNotContinued`). A sync handle in a worker and a response's `pipeTo` write right there; `pipeTo` of a
  stream that hands on views does not.
- The live page of 12-24 (b3a2fcdd, with SpawnJS 3.0.20): 25 passed, 1 failed, 2 skipped on each of the Mac, the iPhone and the iPad, Qwen4's nine tests among them. The one that failed sends a file handle to a worker, which Safari refuses; the test
  opens the files by their path now (branch lore/safari-store).
- Open: the full model there. The page is not isolated, so its experts come without shared memory.

**Safari keeps a second copy of what is stored** (WebKit bug 337393; seen here in Playwright's WebKit 27.2 with `tools/browser-probes/webkit_leftover_probe.js`: each closed `createWritable()` leaves its temporary file, also after the file is removed and the browser
is closed; an aborted write leaves nothing). The page's storage estimate does not show it. Measured with the real Safari 27.2 on macOS 15.8.3: 200 MB written cost 400 MB, and 200 MB stay after the file is removed and Safari is started again
([LostBeard/safari-opfs-leftover-files](https://github.com/LostBeard/safari-opfs-leftover-files), page, script and output).

DECIDED (TJ, 2026-12-24): the fix goes into ML, and the page needs no warning. BUILT on lore/safari-store, needs SpawnJS 3.0.21: the store writes its parts through SpawnJS's `OPFSFileWriter`. Where a file handle cannot be sent to a worker (Safari), that is a sync
access handle in a worker; elsewhere it is `createWritable()` as before.

- Every writer has a file of its own, `000002.<32 hex digits>.writing`, renamed when it is whole. Two tabs that load the same model do not disturb each other, also in Safari 26 and iOS, where a page can remove a file another one is writing.
- The sweep (`OPFSFileWriter.RemoveUnfinished`) removes what ended pages left, whatever its age, and nothing that is being written: a writer holds a lock (`navigator.locks`), which goes with its worker.
- Speed, 128 MiB in the real Safari 27.2 on one virtual M1 Mac, 5 runs each: 246 ms (212 to 345) against 171 (72 to 273) with `createWritable()`.
- Tests: `OpfsModelCache_ThroughAWorker_AsInSafari` (Chrome is made to refuse handles as Safari does: an ended page, the sweep beside a living writer, two tabs with one model) and SpawnJS's own in Safari, Firefox and Chrome.
- `OPFSRangeReader` opens files by their path in Safari, 4,096 rows in 5 to 15 ms; through slices it took about 800 ms for 2,048. Safari gives a file's time of change in whole seconds, so `Open` waits until the second of a file just written is over.
- Not measured: a disk that is really full, two tabs on an iPhone or iPad (WebDriver cannot open the second there), and the storage tests in the real Safari with this version, which need it live.

### Two tabs that load the same model (Lore and Tuvok, 2026-12-24, branch lore/two-tabs)

Older than the store for Safari, and in every browser: the gate in `HttpModelDownloader` is one page's. A second tab goes on from what the first has stored and writes the same parts. MEASURED in Chrome with the two tabs in a fixed order
(`OpfsModelCache_TwoTabsLoadOneModel`): the first tab is through and reads its model, and the second sets its entry back to "not complete".

- One lock per entry with `navigator.locks`, named after the entry's path in the origin's storage (all demos on one host share it). `IExclusiveModelStore.TryHoldAsync` gives the entry to one page or answers "taken" at once.
- The second tab waits, shows the first one's progress (`ModelDownloadProgress.InAnotherTab`, AI Chat says so in words), then opens the stored model. When the first tab is closed, the browser gives its lock back and the second goes on from its bytes.
- A cancelled wait ends at once. Removing, clearing and evicting an entry and the sweep of leftovers take the same lock: what another tab is loading stays.
- Not covered: a tab that keeps the lock and does nothing any more (a phone that puts a page to sleep in the middle of a download, if it keeps the lock then; not measured). The second tab would wait until it is cancelled or that tab is closed; the page says why it waits.

Found on iPhone and iPad with the live version, and in Chrome when measured (2026-12-24):

- **A finished model could look as if it were not there** while another tab wrote its record (every open writes one). One reader beside one writer that never stops, 4 seconds: 11 to 29% of the reads get an EMPTY file in Safari, whose `createWritable()` copies over the
  old file, and 18% `NotFoundError` in Chrome. The record goes through `OPFSFileWriter` now (Safari: one step, no copy), and "none" is believed only when the entry has no files either, or after a third of a second; an empty one after five seconds (lore/record).
- **A tab could delete a model another one is reading** in Safari 26 and iOS, which delete open files. An open range reader shares a lock of its own ("SpawnDev.ILGPU.ML reads <directory>/<key>"), and a delete needs it alone (lore/shared-models).
- **Closing a model had never closed its reader**: SpawnJS's `BlobStream.Close()` did not call `Dispose(bool)`; the files stayed locked until the page ended. Fixed in SpawnJS 3.0.22. The full Qwen4 with it, RTX 2060, Chrome: the same two answers letter for letter,
  179 of 183 against llama.cpp as before.
- **A connection that goes silent** without an error (43 seconds on the picture page): the part everything waits for is asked for a second time after 15 seconds without a byte, and the first answer counts (`RangeWatch`, lore/silent-ranges).

Safari on real devices, the live page of 34a1bac5: a chat with Gemma 3 270M on a Mac (Safari 27), an iPhone 17 and an iPad Pro 13: loaded in 7 to 10 s, answered in 1.4 to 2.9, removed with one click (`tools/bs-safari-chat.js`). On a GitHub Mac the store left no copy of a model part.

### The full Qwen4 in the real Safari (2026-12-24, Safari 27.0, BrowserStack's Macs with 8 cores, `tools/bs-safari-chat.js`)

- It downloads (27.7 GB in 4 minutes on a fast line) and loads. A Mac needs room for the 27.7 GB, nothing extra for the download; BrowserStack's have 26 to 35, whatever Safari promises (82). On a full disk the page stops with its message, and removing the model makes room.
- **As a visitor uses it, the page died in 5 of 5 first loads**, with the budget at 5,504 MB and the pool at 1,940 MB as calculated, while the warm-up ran or right after it.
- **THE CAUSE IS THE MEMORY OF `DeviceRoom`'S SEARCH.** It put parts of 512 MB on the card up to the limit, read them in rounds, and gave them back; then the model was loaded. Shown by one change in the page (`ONE_PART=1`): the same search with its kernels, rounds,
  budget and pool, but every part the same buffer. That page answered the short question after 6.6 s, 14,080 characters after 103 s, and a second load in the same tab after 12.1 s; unchanged, on another Mac beside it, Safari closed the page.
  The cure (fbc10690, Tuvok): in WebKit nothing is tried out, the known limit is the budget.
- What it was NOT: the size alone (`experts=` 2,000, 2,600 and 3,000 all answered in a first load, 3,000 with the long question), 5.5 GB filled and given back on a device of its own just before a load, and the budget that makes ILGPU give idle buffers back (Safari's
  `maxBufferSize` is 2,048 MB, so its headroom is 102 MB against 344 left free).
- WebKit ends an active page at 8 GB on a Mac with up to 16 GB of RAM and counts its WebGPU buffers (Tuvok, from the source). A second load in one tab was lost now and then with 2,600 and 3,000, never with 2,000: hence 5,504 MB.
- When Safari takes the card away it says nothing: no device-lost event, calls fail or wait, `requestAdapter()` gives null until the page is loaded anew. AI Chat asks for an adapter after an error, says so, and goes on after a reload with the conversation (8ce99d0d, 41f334cb).

### The full Qwen4 in Safari after the cure, and on iPhone and iPad (2026-12-24)
- **Mac, live fbc10690, as a visitor, nothing tricked: 2 of 2 visits right** (two Macs, Safari 27, 8 cores): short question 10.7 and 7.9 s, 14,080 characters 99.5 and 93.1 s, second load in the tab, removal with one click. 1,570 experts, at most 5,112 of 5,504 MB on the card.
- **How much a page gets** (128 MB of noise more at a time until the page is gone): iPhone 17 1,152 MB, iPhone 14 1,792, iPad 10th generation 1,920, iPad Air 5 / Air 13 of 2025 / Pro 13 of 2025 4,224, iPad Pro 11 of 2022 4,480. Zeros are no measure: an iPhone 14 "held" 6,784 MB of them.
- **iPhone: never.** The model needs 3,589 MB at least. As a visitor an iPhone 17 downloaded 27.7 GB in 20 minutes, then the page was gone.
- **iPad Pro 13 of 2025: a short question yes, a conversation no.** With 500 MB of experts it answered after 17 s (3,065 MB on the card), and the page was gone in the prompt of 14,000 characters at 3,439; with 1,000 MB in the warm-up at 3,473 and 3,476, first load or second.
- An iPad says that it is a Mac: `navigator.maxTouchPoints` tells them apart. Which iPad: `maxBufferSize` is 682 MB on the small one, 1,024 on the others.
- So the page says it BEFORE the download and offers none (`WebKitDevices.Most`, `BrowserModelFit.TooLarge`): by the numbers, so a model that needs less is not turned away.

### A page that is left keeps its model on the card (2026-12-24, branch lore/let-go)

Browsers keep a page for the back button, with its graphics device and all that is on it. MEASURED in Chrome on the RTX 2060 with the live AI Chat page and Qwen2.5 0.5B (`tools/drive-ai-chat-memory.js`, MB on the card above the empty page):

| | live 447941dd | with `js/graphics-release.js` |
|---|---|---|
| chat, first load | 724 | 726 |
| entered again by a link, nothing loaded | 776 | 7 |
| chat, second load | 1,502 | 733 |
| left for another site | 1,515 | -22 |
| back with the back button | 1,528 | 27 |

The script destroys the page's devices at `pagehide`; a page the browser brings back starts anew.

## Experts through blob slices (12-28, for BrainSpawn's engine in a SharedWorker)

A SharedWorker has WebGPU, but no Worker, no sync access handles, no SharedArrayBuffer and is not isolated (Lore; seen in the probe too). `OPFSRangeReader` then reads through slices. `tools/browser-probes/slices_probe.js`, Yoda, Chrome, 64 files, ranges of 0.45 MB, files in the system's cache, median ms a call:

| ranges | slices, read and copied | files asked again one by one, as today | all at once | 8 workers, sync handles, shared memory |
|---|---|---|---|---|
| 3 | 1.8 | 0.4 | 0.2 | 0.2 |
| 15 | 8.6 | 1.8 | 0.5 | 0.5 |
| 40 | 23.6 | 4.1 | 1.1 | 1.7 |

The page and the SharedWorker are equally fast with slices: the way of reading costs the time, not the place. Lore, single reads of 1.375 MB on the RTX 2060 PC: slices 3.2 ms, a sync handle 0.66.
**The engine can stay in the SharedWorker** (Data, the same evening; a first result said otherwise, because its page was isolated). Workers of a tab read with sync handles and transfer their buffers through ports, 40 ranges of 0.45 MB, Yoda, Chrome, no shared memory, two rounds, ms:

| | page not isolated | isolated |
|---|---|---|
| into a SharedWorker | 2.9, 3.0 | 11.7, 11.5 |
| into a dedicated worker | 3.0, 3.5 | 2.8, 3.4 |
| slices | 20 to 22 | 21 |

Copying the pieces into one array adds 3 to 5 ms. The likely reason for 11.6: on an isolated page the SharedWorker runs in another process (not checked). BrainSpawn's page is not isolated.
Data builds it into SpawnJS's `OPFSRangeReader`: a page hands the SharedWorker a port to its workers; when the tab closes, the reader goes on with slices or another tab's workers. ML needs no change as long as `CanShare` stays false then (`Hub/SharedReadMemory.cs` takes `UsesSyncAccess` as "the bytes are in the shared buffer").
`OPFSRangeReader` asks its files all at once now (Data, with the next SpawnJS release).
