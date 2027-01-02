# Fast enough? The table that decides when releases may go on

**TJ, 2026-12-29:** no release to nuget.org by anyone, and none of BrainSpawn, "until we have everything ready for BrainSpawn to run with FAST engines on our supported models". The bar (TJ, through Data): "Unsloth Desktop is what we are using as a bar and it uses llama.cpp. I would also accept ollama as the bar."
**The browser's bar (TJ, through Worf):** "for the browser, the bar is our own desktop speeds. we try to get as close to that as possible. our desktop code gets faster, our browser code should also get faster".
TJ says when it is reached; this table only shows it. The one place for these numbers; whoever measures writes here or sends the line to Tuvok.

## Correction of 2027-01-02: the writing in the table below is too kind to us

`against_the_bar.py` asked llama.cpp with `ignore_eos`, and that costs llama.cpp about 0.15 ms a token (Qwen3.5 0.8B, by turns in one session: 503 to 505 tokens a second with it, 545 without; K/V in 8 or 16 bits makes no difference). The script no longer does. Every WRITING number of this script from before 01-02, 02:41 has that fault, here and in the history below: about 8 % for Qwen3.5 0.8B, 1 to 4 % for models of 2B to 9B. Reading is not affected, nor are the tables of BrainSpawn (`app_against_the_bar.py`).

Behind 260 tokens, measured again on 01-02, 02:41 to 02:51 (build 6062742d, 6 rounds a turn; writing behind 4,000 tokens: NOT MEASURED again yet):

| Model | Reading 260 | Writing behind 260 |
|---|---|---|
| Gemma 3 4B | 7,366.7 / 5,652.6 = **130 %** | 153.8 / 147.2 = **104 %** |
| Gemma 4 E2B | 14,417.0 / 14,759.3 = **98 %** | 225.3 / 222.5 = **101 %** |
| Gemma 4 E4B | 7,829.8 / 6,548.4 = **120 %** | 126.8 / 116.8 = **109 %** |
| Qwen3 4B | 7,019.9 / 6,952.4 = **101 %** | 155.7 / 149.2 = **104 %** |
| Mistral 7B | 4,067.8 / 4,095.6 = **99 %** | 99.7 / 98.8 = **101 %** |
| Ministral 3 3B | 8,518.6 / 8,479.0 = **100 %** | 187.2 / 167.8 = **112 %** |
| Llama 3.2 3B | 9,149.6 / 8,816.1 = **104 %** | 197.2 / 194.8 = **101 %** |
| SmolLM2 1.7B | 14,220.0 / 13,837.6 = **103 %** | 351.5 / 337.4 = **104 %** |
| Qwen3.5 0.8B | 16,639.7 / 13,359.0 = **125 %** | 520.0 / 546.3 = **95 %** |
| Qwen2.5 1.5B | 15,528.2 / 15,533.1 = **100 %** | 350.6 / 349.4 = **100 %** |
| Qwen3.5 9B | 3,263.1 / 2,134.8 = **153 %** | 81.7 / 83.7 = **98 %** |

**Below 100 %, writing:** Qwen3.5 0.8B (95 %), Qwen3.5 9B (98 %). **Reading:** Gemma 4 E2B (98 %), Mistral 7B (99 %).

## Where we stand (2027-01-01, 13:44 to 14:25): replace this table with every new measurement, the history stays below

**RTX 4070, desktop: ours / the bar** (Unsloth's llama.cpp b13729, tokens a second). `tools/llm-bench/against_the_bar.py`: both sides in one session by turns, context 8,192, 128 tokens written, no drafts, K/V in fp16, 8 rounds a turn. Build 941c2c63 (not released), default rounding (ProductRounding.LikeLlamaCpp).

| Model | Reading 256 | Reading 4,000 | Writing behind 256 | Writing behind 4,000 |
|---|---|---|---|---|
| Gemma 3 4B | 8,450 / 5,792 = **146 %** | 8,998 / 7,606 = **118 %** | 154.1 / 144.9 = **106 %** | 144.6 / 136.7 = **106 %** |
| Gemma 4 E2B | 15,440 / 14,355 = **108 %** | 27,667 / 24,266 = **114 %** | 223.1 / 216.7 = **103 %** | 213.1 / 206.3 = **103 %** |
| Gemma 4 E4B | 8,925 / 6,619 = **135 %** | 10,573 / 9,637 = **110 %** | 127.2 / 116.0 = **110 %** | 122.2 / 111.3 = **110 %** |
| Qwen3 4B | 8,035 / 7,504 = **107 %** | 7,424 / 6,966 = **107 %** | 155.8 / 147.4 = **106 %** | 129.2 / 120.1 = **108 %** |
| Mistral 7B | 4,891 / 4,605 = **106 %** | 4,683 / 4,303 = **109 %** | 100.2 / 98.9 = **101 %** | 89.5 / 86.6 = **103 %** |
| Ministral 3 3B | 9,778 / 9,006 = **109 %** | 9,178 / 8,620 = **106 %** | 187.2 / 166.3 = **113 %** | 158.2 / 140.0 = **113 %** |
| Llama 3.2 3B | 10,359 / 9,588 = **108 %** | 9,934 / 8,990 = **110 %** | 197.2 / 191.7 = **103 %** | 164.0 / 159.8 = **103 %** |
| SmolLM2 1.7B | 16,417 / 14,846 = **111 %** | 16,871 / 13,182 = **128 %** | 349.5 / 329.3 = **106 %** | 222.3 / 216.2 = **103 %** |
| Qwen3.5 0.8B | 18,369 / 12,824 = **143 %** | 25,018 / 25,185 = **99 %** | 517.6 / 505.8 = **102 %** | 486.7 / 473.5 = **103 %** |
| Qwen2.5 1.5B | 17,943 / 15,951 = **112 %** | 18,551 / 16,746 = **111 %** | 347.9 / 334.7 = **104 %** | 306.4 / 292.2 = **105 %** |
| Qwen3.5 9B | 3,889 / 2,956 = **132 %** | 4,153 / 4,131 = **101 %** | 81.3 / 82.0 = **99 %** | 79.8 / 80.2 = **99 %** |

**41 of 44 cells are at 100 % or more (rounded); the lowest is 99 %.**

Short prompts, same build and session:

| Reading, tokens | 16 | 24 | 40 | 64 | 100 |
|---|---|---|---|---|---|
| Llama 3.2 3B | 2,452 / 2,174 = **113 %** | 3,581 / 3,131 = **114 %** | 4,852 / 4,333 = **112 %** | 7,045 / 5,849 = **120 %** | 6,936 / 6,739 = **103 %** |
| Mistral 7B | 1,316 / 1,251 = **105 %** | 1,852 / 1,779 = **104 %** | 2,516 / 2,410 = **104 %** | 3,672 / 3,257 = **113 %** | 3,657 / 3,678 = **99 %** |
| Qwen3 4B | 1,958 / 1,758 = **111 %** | 2,760 / 2,492 = **111 %** | 3,870 / 3,371 = **115 %** | 5,462 / 4,495 = **121 %** | 5,424 / 5,149 = **105 %** |
| Ministral 3 3B | 2,400 / 2,157 = **111 %** | 3,362 / 2,985 = **113 %** | 4,715 / 4,052 = **116 %** | 6,659 / 5,447 = **122 %** | 6,838 / 6,423 = **106 %** |
| SmolLM2 1.7B | 4,057 / 3,608 = **112 %** | 5,782 / 4,894 = **118 %** | 7,644 / 6,687 = **114 %** | 11,089 / 9,031 = **123 %** | 10,917 / 10,290 = **106 %** |
| Qwen2.5 1.5B | 3,901 / 3,143 = **124 %** | 5,286 / 4,556 = **116 %** | 6,989 / 6,406 = **109 %** | 9,692 / 8,789 = **110 %** | 10,209 / 10,127 = **101 %** |

**29 of 30 at 100 % or more; the lowest is 99 %.**

**Below 100 %:** qwen35-9b writing at 256 (99 %); qwen35-0.8b reading at 4000 (99 %); qwen35-9b writing at 4000 (99 %); mistral-7b reading 100 (99 %). NOT MEASURED against the bar with this build: prompts of 16 to 100 tokens with the session engine's models (Gemma, Qwen3.5).

**RTX 2060, E4B, 12-30 22:00 (3d42a7aa):** reading 256: 2,980 / 2,412 = **124 %**, 4,000: 3,199 / 2,872 = **111 %**; writing 69.5 / 68.4 = **102 %** and 67.4 / 63.9 = **105 %**.
**RTX 2060, short prompts, reading, 23:03 (1e6d4117):**

| Model | 12 | 16 | 24 | 40 | 64 | 100 |
|---|---|---|---|---|---|---|
| Qwen3 4B | 704 / 613 = **115 %** | 929 / 809 = **115 %** (3d42a7aa: 50) | 930 / 1,063 = 87 % | 1,063 / 1,437 = 74 % (54) | 1,283 / 1,807 = 71 % | 1,673 / 1,880 = 89 % |
| Gemma 4 E4B | 463 / 287 = **161 %** | 591 / 409 = **144 %** (90) | 739 / 586 = **126 %** | 978 / 876 = **112 %** (96) | 1,347 / 1,255 = **107 %** | 1,882 / 1,649 = **114 %** |

**RTX 2060, desktop, tq59 (= ML local.8) / the bar** (Lore, 12-30, context 8,192 on both sides, order llama 59 59 llama, tokens a second):

| Model | Reading 40 | Reading 256 | Reading 4,000 | Writing 128 |
|---|---|---|---|---|
| Gemma 4 E4B | 791 / 838 = 94 % | 2,825 / 2,333 = **121 %** | 2,903 / 2,846 = **102 %** | 66.2 / 67.6 = 98 % |
| Gemma 4 E2B | 1,434 / 1,625 = 88 % | 6,121 / 5,672 = **108 %** | 8,177 / 6,827 = **120 %** | 113.6 / 113.5 = **100 %** |
| Qwen3 4B | 772 / 1,435 = 54 % | 2,367 / 2,403 = **99 %** | 1,996 / 1,949 = **102 %** | 76.9 / 88.7 = 87 % |

**Qwen3 4B there on 12-30, 20:59 (8a088a96, bar b13729, context 8,192, `against_the_bar.py`, by turns):** behind 256 tokens writing 85.0 / 89.1 = 95 %, reading 2,360 / 2,398 = 98 %; behind 4,000 writing 70.7 / 68.9 = **103 %**, reading 2,128 / 1,948 = **109 %**.
A trap: started over ssh, llama-server did not find the CUDA runtime and computed on the processor without a word (39 tokens a second). The script now puts the runtime of Unsloth's app on the PATH and stops when the bar sees no card.

The other models there, older builds: **share of llama.cpp b13729** (Lore, 256 tokens; 4,000 in brackets, those from tq25). Writing: tq45, with * tq25. Reading: tq49, both sides warm; with ° tq55 (12-30), against the same figures of the bar.

| Model | Writing | Reading |
|---|---|---|
| Gemma 3 4B | 95 % (81) | **126 %**° (102) |
| Ministral 3 3B | 98 % (85) | 88 % (100) |
| Qwen3.5 0.8B | 80 % (73) | **114 %** (61) |
| Llama 3.2 3B | 90 % (92) | 91 % (111) |
| Qwen2.5 Coder 1.5B | 95 %* (84) | 98 % (111) |
| Qwen2.5 1.5B | not measured | 95 % |
| SmolLM2 360M | 96 %* (92) | **101 %** (152) |
| Qwen3 1.7B Q8_0 | **103 %*** (108) | 97 %° (100), batch engine |
| Qwen3 0.6B Q8_0 | **109 %*** (115) | **105 %**° (129), batch engine |
| Qwen4 35B Q4 | 55 to 77 % (tq25, real text) | 89 % (new prompts, tq41) |
| Qwen4 35B Q2 | 43 to 54 % (tq25, real text; about 44 tokens a second since on made-up text) | 93 to 103 % |

For Qwen4 the bar is Unsloth with its own flags, for writing the better of with and without its drafts.

**Chrome, RTX 4070: ours in the browser / ours on the desktop** (the bar TJ set for the browser). Data, 2027-01-01, 01:47 to 02:01, both sides from 011e7dcc (ILGPU 5.4.103) in one session, tokens a second. Context 8,192, 128 written, made-up tokens, no drafts,
medians of 8 rounds after 3 (Chrome: `_ChatSpeed_Benchmark`; CUDA: `GGUFSPEED`). llama.cpp was not run beside them; its numbers (Unsloth's b13729) are in the table above.

| Model | Writing behind 256 | Writing behind 4,000 | Reading 256 | Reading 4,000 | First token in Chrome, 256 / 4,000 |
|---|---|---|---|---|---|
| Gemma 3 4B Q4_K_M | 125.9 / 147.4 = **85 %** | 119.6 / 139.3 = **86 %** | 2,373 / 8,133 = **29 %** | 2,411 / 8,826 = **27 %** | 108 / 1,659 ms |
| Gemma 4 E2B Q4_0 | 168.6 / 217.5 = **78 %** | 159.9 / 209.1 = **76 %** | 5,926 / 14,972 = **40 %** | 7,494 / 27,543 = **27 %** | 43 / 534 ms |
| Gemma 4 E4B Q4_K_M | 99.3 / 122.4 = **81 %** | 95.1 / 118.5 = **80 %** | 2,856 / 8,498 = **34 %** | 2,830 / 10,397 = **27 %** | 90 / 1,413 ms |
| Qwen3 4B Q4_K_M | 133.3 / 144.1 = **93 %** | 114.0 / 120.6 = **95 %** | 2,358 / 7,650 = **31 %** | 1,556 / 7,258 = **21 %** | 109 / 2,571 ms |

**Since then, Chrome alone** (Data, 2027-01-01, 15:16, RTX 4070, `data/prompt-bytes` before its commit; the desktop side was not measured again, the shares are against the table above). Attention in pairs of fp16 (04:14), then heads of 512 (Gemma 4's global layers) on the kernels for prompts:

| Model | Reading 4,000: table, 04:14, 15:16 | Share of the desktop | First token, 4,000 | Writing behind 4,000 |
|---|---|---|---|---|
| Gemma 4 E2B Q4_0 | 7,494, 7,624, 9,773; 18:46 with 5.8.90-local.8: **10,132** | **36 %** | 395 ms | 166.0 |
| Gemma 4 E4B Q4_K_M | 2,830, 2,853, **3,208** | **31 %** | 1,247 ms | 96.9 |
| Qwen3 4B Q4_K_M | 1,556, 1,787, not measured since | 25 % (04:14) | | 114.3 (04:14) |

Chrome on an RTX 2060 (NV1080), 4,000 read: E2B 2,618 -> 3,860 (with the large tile for 16-bit weights, which the RTX 4070's numbers do not have yet), Qwen3 4B 681 -> 704 (attention's output in fours). Where the time of Qwen3 4B's 4,000 tokens goes there: products about 61 %, attention 32 %.

On 12-29 (5.8.89-local.2) Chrome read 256 tokens at 1,012 (Gemma 3 4B), 1,303 (E2B), 820 (E4B) and 1,034 (Qwen3 4B) and wrote 54, 66, 40 and 66. What is left is reading: the desktop has tensor cores, the browser has packed dot products of bytes.

**Missing for a clean table:** both sides in one session at a context of 8,192, 256 and 4,000 tokens, on the RTX 4070; Ministral 3 3B's bar there; the bar for the small models on the RTX 4070; Dory 2.0 has none (llama.cpp cannot load it).

## How a number gets in

- **The bar is kept up to date** (TJ through Data, 12-29): Unsloth Desktop first, Ollama too; whoever updates one looks at the board first and writes its version and llama.cpp build beside every new number. On Yoda: Unsloth 0.1.943-beta.

- Same PC and card, same model file, same context length, same settings on both sides (drafts on or off on both, K/V store 16-bit on both), greedy, a fresh start each, nothing else running on the machine.
- Two lengths: 256 tokens read and about 4,000 tokens read; 128 written. Median of at least three rounds, the first one (warm-up) left out.
- For each: tokens a second written, tokens a second read, time to the first word in a new chat, and for a second question in the same chat.
- With it: the version or commit of ours, the version of the other program, the engine that ran (BatchDecoder or Generator), date, who measured.
- The browser (Chrome, WebGPU) stands beside OUR OWN desktop speed: same PC and card, same file, same lengths; the share of the desktop speed is what counts.
- The context length is part of a number: 8,192 for the table (Lore and Data use it), 512 for the first pairs. Ours of 12-29 morning were measured at 328 and are to be repeated.
- An empty cell is not measured. No number is estimated.

## The models, in Worf's order (a proposal, shown to TJ)

| # | Model | File | Where | Engine |
|---|---|---|---|---|
| 1 | Qwen4 35B | UD-Q4_K_XL, 36.6 GB | desktop, then browser | Generator |
| 2 | Gemma 4 E4B | Q4_K_M, 5.0 GB | both | Generator |
| 3 | Qwen4 35B | UD-Q2_K_XL, 27.7 GB | browser | Generator |
| 4 | Qwen3 4B | Q4_K_M, 2.5 GB | both | BatchDecoder |
| 5 | Dory 2.0 4B | Q4_K_M, 2.7 GB | both | Generator |
| 6 | Qwen3.5 0.8B | Q4_K_M, 0.53 GB | browser; the time of a picture counts as much | Generator |
| 7 | Qwen3 0.6B and 1.7B | Q8_0, 0.64 and 1.8 GB | browser; what a new user gets | BatchDecoder |
| 8 | Qwen2.5 1.5B, Qwen2.5 Coder 1.5B, SmolLM2 360M | Q4_K_M, Q4_K_M, Q8_0 | browser | BatchDecoder |

Not offered yet, wanted by TJ: Inkling 2 Mini; then Gemma 4 E2B and 12B, Ministral 3 3B, Phi-4-mini, SmolLM3 3B, LFM2, gpt-oss 20B.

## RTX 2060 12 GB (NV1080, Lore), desktop

| Model | Read / written | Ours, writing | Bar, writing | Ours, reading | Bar, reading | First word, ours / bar | Our version, by, date |
|---|---|---|---|---|---|---|---|
| Gemma 4 E4B Q4_K_M | 256 / 64 | 25.0 | 68.5 (Unsloth) | 830 | 2,300 | | 5.8.88's code, Lore, 12-29 |
| Qwen3 4B Q4_K_M | 256 / 64 | 58.5 | 89.2 (Unsloth) | 1,343 | 2,390 | | 5.8.88's code, Lore, 12-29 |
| Dory 2.0 4B Q4_K_M | 256 / 64 | 22.2 | cannot load it | 280 | - | | 5.8.88's code, Lore, 12-29 |
| Gemma 4 E4B Q4_K_M | 256 / 128 | 37.8 | 67.2 (llama.cpp) | | | | tq17 (0ce4af9f), median of 3, Lore, 12-29 |
| Gemma 4 E4B Q4_K_M | 4,000 / 128 | 37.0 | 62.8 (llama.cpp) | | | | the same |
| Gemma 3 4B | 256 / 128 | 50.2 | 85.5 (llama.cpp) | | | | tq17 (0ce4af9f), median of 3, Lore, 12-29 |
| Gemma 3 4B | 4,000 / 128 | 48.5 | 77.0 (llama.cpp) | | | | the same |
| Ministral 3 3B | 256 / 128 | 63.3 | 94.1 (llama.cpp) | | | | tq17 (0ce4af9f), median of 3, Lore, 12-29 |
| Ministral 3 3B | 4,000 / 128 | 54.3 | 77.0 (llama.cpp) | | | | the same |
| Qwen3.5 0.8B (its step is most likely not recorded) | 256 / 128 | 129.4 | 266.2 (llama.cpp) | | | | tq17 (0ce4af9f), median of 3, Lore, 12-29 |
| Qwen3.5 0.8B (its step is most likely not recorded) | 4,000 / 128 | 129.6 | 242.9 (llama.cpp) | | | | the same |
| Qwen4 35B UD-Q4_K_XL | | | about 23 (Unsloth, 256k context; as Worf gave it) | | | | ours about 9 (Worf), to be measured the way above |

## RTX 4070 12 GB (Yoda), desktop

| Model | Read / written | Ours, writing | Bar, writing | Ours, reading | Bar, reading | First word, ours / bar | Our version, by, date |
|---|---|---|---|---|---|---|---|
| Gemma 4 E2B Q4_0, Generator | 256 / 64 | 159.5, 162.9 (tq14: 134 to 137; tq2: 43) | 214.4 | 4,030 (first run after loading 2,973; 42f7a7be: 790) | 15,755 | / 19 ms | tq22, context 512, all 64 tokens written, Tuvok, 12-29 |
| Mistral 7B, BatchDecoder | 256 / 64 | 78.8, 79.1 (GGUF_ROW16=8: 85.2, 85.7) | 98.2 | 2,462, 2,486 (42f7a7be: 1,816, 1,792) | 4,373 | / 70 ms | tq21, context 512, Tuvok, 12-29 |
| Mistral 7B, Generator (for the comparison) | 256 / 64 | 73 to 74 (not recorded: 67, 68) | | 1,666 to 1,765 | | | tq14, context 512, Tuvok, 12-29 |
| Gemma 3 4B, Generator | 256 / 64 | 102.7, 102.9 (GGUF_ROW16=8: 109.1, 109.0; tq14: 97) | 143.0 | 4,029, 3,887 (tq14: 3,408) | 7,410 | / 60 ms | tq21, context 512, Tuvok, 12-29 |
| Qwen3 4B, BatchDecoder | 256 / 64 | to be measured | 145.5 | | 7,049 | / 50 ms | |
| Gemma 4 E4B Q4_K_M, Generator | 256 / 64 | 73.1, 74.8 (GGUF_ROW16=8: 78.5, 79.7; without the fp32 rows: 58) | 114.9 | 2,823 (first run after loading 2,311) | 7,943 | / 52 ms | tq22, context 512, all 64 tokens written, Tuvok, 12-29 |

**The bar at a context of 8,192, 128 written** (Unsloth's llama-server build 13729, installed 12-29, everything on the card, 16-bit K/V, no drafts, medians of 3; Data, 12-29 10:45; the August build 10472 wrote 4 to 17 % slower and read Gemma 4 at less than half the speed). Ours at 8,192 is to be measured.

| Model | 256 read: writes / reads / first word | 4,000 read: writes / reads / first word |
|---|---|---|
| Qwen3 4B Q4_K_M | 145.7 / 7,175 / 49 ms | 117.4 / 6,729 / 738 ms |
| Gemma 4 E4B Q4_K_M | 114.4 / 7,996 / 40 ms | 110.4 / 9,625 / 448 ms |
| Gemma 4 E2B Q4_0 | 212.1 / 16,214 / 31 ms | 204.4 / 23,880 / 183 ms |
| Gemma 3 4B | 138.9 / 7,256 / 51 ms | 132.5 / 7,303 / 606 ms |
| Mistral 7B | 98.0 / 4,402 / 68 ms | 86.2 / 4,269 / 1,065 ms |
| Dory 2.0 4B | cannot load it | cannot load it |

Lore's Unsloth (RTX 2060) is build 13683, nearly the same.

## Browser (Chrome, WebGPU)

| Model | Card | Read / written | Browser, writing | Our desktop, writing | Share | Browser, reading | Our desktop, reading | Share | First word, browser / desktop | Version, by, date |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3 4B Q4_K_M, BatchDecoder | RTX 4070 | 256 / 128 | 66.4 | to be measured | | 444 | to be measured | | 585 ms / | 5.8.89-local.1 in SpawnDev.AI, context 8,192, medians of 3, Data, 12-29 |
| Qwen3 4B Q4_K_M, BatchDecoder | RTX 4070 | 4,000 / 128 | 61.9 | to be measured | | 400 | to be measured | | 10,069 ms / | 5.8.89-local.1 in SpawnDev.AI, context 8,192, medians of 3, Data, 12-29 |
| Gemma 3 4B Q4_K_M, Generator | RTX 4070 | 256 / 128 | 50.6 | to be measured | | 474 | to be measured | | 554 ms / | 5.8.89-local.1 in SpawnDev.AI, context 8,192, medians of 3, Data, 12-29 |
| Gemma 3 4B Q4_K_M, Generator | RTX 4070 | 4,000 / 128 | 50.5 | to be measured | | 477 | to be measured | | 8,529 ms / | 5.8.89-local.1 in SpawnDev.AI, context 8,192, medians of 3, Data, 12-29 |
| Gemma 4 E2B Q4_0, Generator | RTX 4070 | 256 / 128 | 65.1 | to be measured | | 853 | to be measured | | 315 ms / | 5.8.89-local.1 in SpawnDev.AI, context 8,192, medians of 3, Data, 12-29 |
| Gemma 4 E2B Q4_0, Generator | RTX 4070 | 4,000 / 128 | 65.9 | to be measured | | 924 | to be measured | | 4,488 ms / | 5.8.89-local.1 in SpawnDev.AI, context 8,192, medians of 3, Data, 12-29 |
| Gemma 4 E4B Q4_K_M, Generator | RTX 4070 | 256 / 128 | 30.2 | to be measured | | 394 | to be measured | | 665 ms / | 5.8.89-local.1 in SpawnDev.AI, context 8,192, medians of 3, Data, 12-29 |
| Gemma 4 E4B Q4_K_M, Generator | RTX 4070 | 4,000 / 128 | 30.5 | to be measured | | 405 | to be measured | | 10,037 ms / | 5.8.89-local.1 in SpawnDev.AI, context 8,192, medians of 3, Data, 12-29 |
| Qwen3 0.6B Q8_0, BatchDecoder | RTX 4070 | 256 / 128 | 302.7 | to be measured | | 3,217 | to be measured | | 89 ms / | 5.8.89-local.1 in SpawnDev.AI, context 8,192, medians of 3, Data, 12-29 |
| Qwen3 0.6B Q8_0, BatchDecoder | RTX 4070 | 4,000 / 128 | 249.1 | to be measured | | 2,476 | to be measured | | 1,677 ms / | 5.8.89-local.1 in SpawnDev.AI, context 8,192, medians of 3, Data, 12-29 |
| Qwen3 4B Q4_K_M, BatchDecoder | RTX 4070 | 256 / 128 | 66.1 | to be measured | | 1,034 | to be measured | | 256 ms / | 5.8.89-local.2 and ILGPU 5.4.103-local.2 in SpawnDev.AI, context 8,192, medians of 3, Data, 12-29 |
| Qwen3 4B Q4_K_M, BatchDecoder | RTX 4070 | 4,000 / 128 | 61.5 | to be measured | | 827 | to be measured | | 4,908 ms / | 5.8.89-local.2 and ILGPU 5.4.103-local.2 in SpawnDev.AI, context 8,192, medians of 3, Data, 12-29 |
| Gemma 3 4B Q4_K_M, Generator | RTX 4070 | 256 / 128 | 54.3 | to be measured | | 1,012 | to be measured | | 265 ms / | 5.8.89-local.2 and ILGPU 5.4.103-local.2 in SpawnDev.AI, context 8,192, medians of 3, Data, 12-29 |
| Gemma 3 4B Q4_K_M, Generator | RTX 4070 | 4,000 / 128 | 52.5 | to be measured | | 1,063 | to be measured | | 3,907 ms / | 5.8.89-local.2 and ILGPU 5.4.103-local.2 in SpawnDev.AI, context 8,192, medians of 3, Data, 12-29 |
| Gemma 4 E2B Q4_0, Generator | RTX 4070 | 256 / 128 | 66.1 | to be measured | | 1,303 | to be measured | | 213 ms / | 5.8.89-local.2 and ILGPU 5.4.103-local.2 in SpawnDev.AI, context 8,192, medians of 3, Data, 12-29 |
| Gemma 4 E2B Q4_0, Generator | RTX 4070 | 4,000 / 128 | 67.9 | to be measured | | 1,682 | to be measured | | 2,546 ms / | 5.8.89-local.2 and ILGPU 5.4.103-local.2 in SpawnDev.AI, context 8,192, medians of 3, Data, 12-29 |
| Gemma 4 E4B Q4_K_M, Generator | RTX 4070 | 256 / 128 | 39.9 | to be measured | | 820 | to be measured | | 326 ms / | 5.8.89-local.2 and ILGPU 5.4.103-local.2 in SpawnDev.AI, context 8,192, medians of 3, Data, 12-29 |
| Gemma 4 E4B Q4_K_M, Generator | RTX 4070 | 4,000 / 128 | 37.6 | to be measured | | 921 | to be measured | | 4,500 ms / | 5.8.89-local.2 and ILGPU 5.4.103-local.2 in SpawnDev.AI, context 8,192, medians of 3, Data, 12-29 |
| Qwen3 0.6B Q8_0, BatchDecoder | RTX 4070 | 256 / 128 | 293.3 | to be measured | | 3,196 | to be measured | | 88 ms / | 5.8.89-local.2 and ILGPU 5.4.103-local.2 in SpawnDev.AI, context 8,192, medians of 3, Data, 12-29 |
| Qwen3 0.6B Q8_0, BatchDecoder | RTX 4070 | 4,000 / 128 | 246.3 | to be measured | | 2,494 | to be measured | | 1,675 ms / | 5.8.89-local.2 and ILGPU 5.4.103-local.2 in SpawnDev.AI, context 8,192, medians of 3, Data, 12-29 |

What Data found in these runs (Chrome, RTX 4070, 12-29):
- Gemma 4 E4B: 42 products with a small fp32 matrix take 181 us each, 7.6 of a token's 28.7 ms. The grouped kernel for them is on for WebGPU since 77753391; to be measured (Tuvok).
- The Generator waits for a token before it sends the next step: 3.4 to 4 ms a token (Gemma 3 4B 16.4 of 19.8 ms are the card's, E2B 11.5 of 15.2, E4B 28.8 of 32.8). Data changes it.
- Reading prompts is furthest behind: Qwen3 4B 400 tok/s, Unsloth 6,730 on the same card. Times by kernel to come from Data, then Tuvok.
- Weights are read at 135 to 270 GB/s by the token's products; the card has about 500.

With local.2 (Data, 12-29 afternoon): prompts 1.5 to 2.3 times as fast (E2B 1.5 to 1.8, the others 2.1 to 2.3). E4B writes 32 % faster behind 256 tokens, 23 % behind 4,000.
- **Qwen3 0.6B Q8_0 reads no faster:** the batch decoder keeps Q8_0 regrouped (`Q8_0G`), a layout the new prompt kernel did not know, nor F16 and BF16. Added, not built yet.
- The recorded step takes 16.0 ms (Gemma 3 4B), 11.0 (E2B), 21.4 (E4B), a whole token 18.4, 15.1, 25.1: 2.4 to 4.1 ms of waiting, which Data's steps ahead remove. The page's own work: 0.5 to 1.4 ms.
- **Steps ahead (Data, d16cf026, taken in as 8c4d5f5e; `GgufGenerator.StepsAhead`, on):** the device chooses the token and the next step is queued before the page has read it. RTX 4070, Chrome, context 8,192, 256 read, 128 written, medians of 5, one build, only the switch changed: Gemma 3 4B 54.4 -> 64.6 tok/s (15.5 ms a token, what the
  recorded step alone takes: the rest is kernels), Gemma 4 E2B 71.8 -> 73.5 (only what does not depend on the token is made ready; its step alone takes 10.6 of 13.6 ms, so up to 94 tok/s without a faster kernel). E2B without it read 66.1 an hour earlier with other packages, not explained: compare within one table only.
  Not run on CUDA or OpenCL yet. **Before the release:** a CHANGELOG entry (left to Tuvok), run 552 in Chrome.
- **Gemma 4 E2B and E4B do not run steps ahead** (Data): the page looks the token's rows of the per-layer table up, so it needs the token first. 3.7 to 4.1 ms a token, 1.2 to 1.4 of them the page's own work. Three ways: (1) the whole table on the card, 1.7 to 1.9 GB more, where there is room; (2) the draft models: the guesses are
  known to the page, and the gap is paid once a round; (3) only the rows of likely tokens on the card. Agreed with Data: 2 first (Tuvok), 1 measured against it; Data does not start 1 before those numbers.
- A context of 1,024 in place of 8,192 gives next to nothing: Qwen3 4B 67.3 against 66.1, Gemma 3 4B 54.1 against 54.3.
- **One row of Q4_K reads 172 to 192 GB/s in the large matrices, Q6_K 216 and 268 in the output row.** 2560 -> 9728 149.8 us for two joined (28.0 MB), 9728 -> 2560 73.9, 2560 -> 10240 85.6, 10240 -> 2560 76.9. OPEN: the largest gap in the browser's writing; on the desktop Q4_K reaches 300 to 410.
- 4,000 tokens read, ms of the card: Qwen3 4B 4,846 (PromptTiles 3,060, FlashPrefillGqa 1,694, its last part 19.1 a layer against 9.3), Gemma 3 4B 3,730 (2,706, SplitKeys 890), E2B 2,348 (1,553, 630), E4B 4,263 (3,269, 674).

## Qwen4 35B Q4 on the RTX 2060: where a token's 46 ms go (Lore, 12-29, `card`, 53 to 76 % of Unsloth)

Products 13.4 ms; missing experts, their upload, gate and up 11.3 (22 blocks); uploads and the plan 5.4 (40 x 136 us); the router's result on its way to the host 2.7 (40 x 66 us); gate and up of the experts that are there, down 3.9; hyper-connections 3.4 (326 launches); attention and
GatedDeltaNet 2.9. With real text 61 experts and 127 MB are uploaded a token.

From Unsloth's log: its expert cache has 7,405 MiB (ours 6,593 MB with 1,440 free), it uploads what is missing as we do (`--moe-cache-cpu-share` 0), and "cannot map the host experts ..., the MoE cache uses host lookups for 16 layers". Lore concludes that for the other 24 layers the card looks up and reads
missing experts itself from mapped host memory. Not proven.

**Idea (Lore), after the prompt's attention:** we hold about 15 GB of experts page-locked. Mapped for the card (CU_MEMHOSTREGISTER_DEVICEMAP), a kernel could read a missing expert over PCIe or copy it into the pool, planned on the card, without waiting for the host: up to 8 of 46 ms. 
**Measured (Lore, 12-29 14:10, RTX 2060, `_DevComms/2026-12-29-1410-Lore-TO-Tuvok-hostmap.cs`):** a kernel fetches them as fast as the host copies them. 60 pieces of 2,248 KB: host 14.02 ms, kernel 13.84, only reading 13.75; 4 pieces 1.02 / 1.20 / 1.18; one 0.312 / 0.319 / 0.320. A small kernel and 256 bytes back to the host: 158 us.
- The way over the host costs at most 40 x 158 us = 6.3 ms a token (2.7 ms of it seen as the readback).
- **The transfer is a floor:** 61 missing experts a token (a question about C#) are 14 ms at 10 GB/s, 21 (the text about the sea) 5 ms. A better hit rate counts at least as much: more room, a better choice of what stays, fewer bytes an expert.
- An expert used once could be multiplied straight from the PC's memory, without pushing another out of the pool.
- **More room is the lever, not the choice (Lore, 12-29 14:20, trace of both texts replayed offline; `_DevComms/2026-12-29-1420-Lore-simexperts.py` and the trace beside it; the replay is 2 to 6 % below the engine's own count):** uploads for the text / the code with 3,307 slots (now) 4,610 / 14,724, with 12 % more
  3,724 / 12,356, with 30 % more 2,796 / 9,515; the best possible choice, which knows the future, 2,113 / 6,242. Half-life 8 in place of 32: 4,454 / 13,530, two texts only. Of the missing experts 43 % (text) and 12 % (code) were never asked for before, 1 and 7 % within the last 8 tokens.
  **1,431 MB of the card are free while it writes** (context 8,192); 450 slots more (0.9 GB) would save 25 and 16 % of the uploads. What it is for (`ExpertStore.WorkBytes`, `Spare`): the parts of a
  prompt (402 MB for a run of 1,024 rows, and 126 MB of residuals of the parts that wait between two blocks), 768 MB that stay free for Windows (a sixteenth of the card, which has 12 GB), 64 MB for a written token, the copies of states. A written token uses the last three only. On WebGPU the prompt's part has not been reserved since 12-23.
  **To build, after the prompt's attention:** the pool takes a further buffer when writing begins and gives it back before the next prompt of more than a few tokens. Must stay: about 500 MB free (RTX 2060 12 GB: 45 ms a token with 513 MB free, 161 with 421), and no gain is lost by filling the buffer first: it fills with what is missing anyway.
  So 250 to 300 slots fit without touching the 768 MB, about 12 to 14 % fewer uploads (Lore), not the 16 to 25 % of 450 slots. **To measure:** whether a 12 GB card needs 768 MB, or 550 are enough (100 slots more).
  Eight more texts (Lore, 14:25, `_DevComms/2026-12-29-1425-Lore-*`, up to 400 tokens each, uploads of all): 300 slots more save 14 % (13 to 16 % in every text), 396 save 19 % (17 to 21). **The half-life stays at 32:** 81,844, against 80,194 for the best (24), 81,677 for 8, 85,093 for the least recently used,
  33,261 for the best possible choice. Drafts are right in 78 to 99 % of the cases. Lore's patch for the trace (EXPERT_TRACE, QUESTIONS) lies beside it: to be taken in when the pool is worked on.
- **MEASURED (Data, RTX 4070, card alone, by turns, medians):** uploaded / read by a kernel: one expert of 2 MB 0.093 / 0.096 ms, 16 1.298 / 1.340, 61 4.925 (26.0 GB/s) / 5.091 (25.1); one of 0.7 MB 0.042 / 0.042, 61 1.809 / 1.940. `AllocatePageLocked1D` and its `ArrayView` as an ordinary argument, ILGPU as it is.
  So a kernel that brings its own experts loses nothing on the copy; the gain would be the way to the host and back in every block, which is not in these numbers and is to be measured first. Not measured: beside other work on the card.
- Not tested: memory that is registered, not allocated (our pool registers; `tools/llm-bench/mapped_experts_bench.cs` does that, not built yet), and a kernel that multiplies while it reads.

## Each kernel that made the desktop faster: does the browser have it?

| What | Desktop | Browser |
|---|---|---|
| Q4_0, one row and several, laid out by the matrix's shape | measured on the 4070 12-29: products of a Gemma 4 E2B token 13.45 -> 3.19 ms, two rows 149 -> 6.2 | the same kernel: one row 1.4 to 2.9 times as fast, Q6_K from 16 million values on 1.15 to 1.97, Q4_K, Q5_K and Q8_0 not (run 547). On by default there for Q4_0 and large Q6_K; several rows not measured |
| Prompts of Q4_0 on the tensor cores | 5 to 25 times (16 to 512 rows, prompt_products_bench.cs) | WebGPU has no tensor cores; its general kernel for prompts is the next to look at |
| Prompts of Q8_0 under 512 rows on the tensor cores | 2 to 8 times | as above |
| The per-layer table (Gemma 4 E2B / E4B, Qwen4) sent packed, decoded on the card | written, 10 to 20 % on E2B's reading (timings beside other work, to be repeated) | the same code, recorded steps too; to be measured. A token's 8,960 values are no longer decoded by the interpreter |
| Attention: four loads at once | 1.1 to 1.6 times, the same bits; whole chats: no clear change | the same code; to be measured |
| Small steps of a block joined into one launch (StepFusion: norm, add, factor, norm; Gelu and Mul) | writing: Gemma 4 E2B 64 to 71 -> 84 tok/s, Gemma 3 4B 74 -> 79, Mistral 7B the same | the same code; to be measured |
| A recorded step for the Generator | writing, CudaDecodeCapture on ILGPU 5.4.103-local.1: Gemma 4 E2B 94 to 95 -> 134 to 137 tok/s, Gemma 3 4B 82 -> 97, Mistral 7B 67 to 68 -> 73 to 74. Not for Qwen4 yet (its experts) | has it (WebGPUDecodeCapture) |
| fp32 rows (`DenseRows`) | no gain on the 4070 with E2B, Mistral 7B, Gemma 3 4B (within the runs' spread); Gemma 4 E4B writes 58 -> 74 there | measured in Chrome 12-29 (run 550): 2560 -> 256 451 -> 94 us, 1536 -> 256 282 -> 90, 2048 -> 1 242 -> 65, 256 -> 2560 88 -> 64, 1536 -> 8960 181 -> 142. On by default |
| Prompts without tensor cores (`PromptTiles`: a thread computes 4 x 8 or 8 x 8 outputs) | OpenCL 1.7 to 2.6 times at 256 and 512 rows; CUDA has its tensor cores | made for it. Chrome, T products a second, before -> 8 x 8, the same bits: Q4_K 1.60 -> 3.85 (256 rows) and 1.72 -> 4.45 (512), Q6_K 1.53 -> 3.22 and 1.90 -> 4.02, Q8_0 1.98 -> 2.88 and 2.15 -> 4.44; 64 rows (4 x 8) 1.1 to 1.2 times. Whole chats: to be measured |
| Every weight type and width on the tensor cores (`WrittenOut`) | widths of small models, us, 32 / 128 / 512 rows: Q8_0 960 -> 2560 234/216/605 -> 47/49/84, Q5_0 2560 -> 960 692/500/836 -> 95/99/106 | no tensor cores; `PromptTiles` serves these types and a prompt's experts since fb3bc95b (tests green in Chrome, run 551); its speed for them is not measured |
| Attention of a token in chunks of 16 keys | bf16, 320 keys: Gemma 4 E2B 49.9 -> 26.5 us, Gemma 3 4B 31.9 -> 22.2, Mistral 7B 29.3 -> 24.4, Qwen3.5 47.1 -> 23.8. 1,024 keys: Gemma 3 the same. 4,096 keys: slower (Mistral 68 -> 102), so the limit went from 2,048 to 1,024 | runs there too; not measured |
| Q4_K, one row in 16 bits (`Row16`, default on sm_80 and later since 70f98d33; the RTX 2060 is with Lore) | single products up to 1.24 times as fast; whole chats: Gemma 3 4B 103 -> 109, Mistral 7B 79 -> 85, Gemma 4 E4B 74 -> 79. Against fp32 no other token first in 1,204, four models | needs a kernel of its own |
| Q4_K half bytes by bits | no gain on the 4070 nor on the RTX 2060 (Lore): taken out again | not looked at |

**GGUFSPEED before tq22 stopped at the model's end token**, and made-up prompts are often answered with one: Gemma 4 E4B wrote 1 to 4 tokens a round and showed 51 tokens a second in place of 74. Rounds with fewer tokens than asked for do not
count; whether Lore's E4B rows above hold such rounds is being checked. Since tq22 the tool writes past the end token (`GenerationConfig.IgnoreEos`).

**Before a release, to be explained:** `FusedAttention_SplitKeys_MatchesFloat64` in Chrome took 30, 54, 63 and 114 s in four runs on 12-29. It does twice the work since 77753391. The rest is not explained; it ran as the 42nd test of the page instead of the 19th, with 145 MB live instead of 102: run it alone.

## What the 8-bit rounding of the input would give (not a default: it costs accuracy)

`GGUF_INT8_ACT=1`, RTX 4070, tq14, 12-29: Gemma 3 4B reads 3,406 -> 4,990 and writes 96 -> 108; Mistral 7B reads 1,710 -> 2,625 and writes 73 -> 81. llama.cpp rounds this way always, and still reads faster. Being written:
16-bit inputs in two 8-bit halves on the same tensor cores (`FusedDequantMatMul.Act16`, `GGUF_ACT16=1`), whose rounding is finer than that of today's fp16 inputs.

## One row times a matrix from the card's memory (RTX 4070, 12-29, `Benchmark_OneRow` over 160 MB of copies; before, it measured the 36 MB cache)

Q8_0 about 435 GB/s, Q4_0 shaped 350 to 440, Q4_K 300 to 410 (2560 -> 10240: 51 us, 10240 -> 2560: 42 us). The kernels chosen on CUDA today are the faster ones. Spreading Q4_K over more warps gains nothing on this card, cached or not.

## RTX 2060, tq23 with 16-bit rows (Lore, 12-29 14:00)

Writing as a share of llama.cpp, behind 256 / 4,000 tokens (no drafts): Gemma 4 E4B 68 / 71 %, Gemma 3 4B 71 / 73, Qwen3.5 0.8B 71 / 73 (55 in the morning, its step is recorded now), Ministral 3 3B 77 / 79, Qwen3 4B 78 / 80, Llama 3.2 81 / 86, Coder 1.5B 93 / 83, SmolLM2 96 / 92,
**Qwen3 1.7B 101 / 106, Qwen3 0.6B 107 / 113**. Dory 22 -> 28 tokens a second. The check on 10,227 real tokens: 4,326 of 4,721 and 5,229 of 5,506, no loss.

- **Reading:** SmolLM2 1,897 -> 8,348 at 256 tokens (77 %), 3,701 at 4,000 (36 %). Qwen3.5 0.8B 1,910 -> 3,281. Gemma 4 E4B 1,033 against 2,807. **Ministral 3 3B falls with the length: 1,733 at 512, 726 at 4,000; llama.cpp 2,517. OPEN**, the largest gap in reading.
- **The cause (Lore, `parts`):** attention, 74.8 ms at 512 tokens and 1,697 of 2,063 ms at 4,000 (65 ms a block); the products 212 and 325. The batch engine reads Qwen3 4B at 1,998 tokens a second there, the general one at 469: it has its prompt attention on the tensor cores, for heads of 128.
  Written 12-29, NOT BUILT: `MmaFlashHeads` (heads of 64, 128, 256 and 512, window, any scale), used by both engines (`FusedAttentionKernel.FlashPrompts`, env GGUF_ATTN_FLASH). CUDA only; the browser has no tensor cores.
- 8 bits, tokens a second at 256 / 4,000 (16 bits in brackets): Qwen3 4B 81.6 / 61.2 (69.3 / 54.7), Gemma 3 4B 68.5 / 63.1 (60.7 / 56.3), Gemma 4 E4B 51.4 / 49.4 (45.9 / 44.6), Ministral 85.0 / 69.1 (72.7 / 60.7).
- Q6_K 9728 -> 2560 alone on the card takes 78 us, so the 125 come from where the weights lie in Qwen3 4B, not from the kernel. 0.8 ms a token.
- **16 against 8 bits, Qwen3 4B, us a product:** Q4_K 2560 -> 9728 80.5 / 63.7, 9728 -> 2560 75.2 / 54.5, 2560 -> 4096 44.0 / 38.4, 4096 -> 2560 39.0 / 32.4; Q6_K 9728 -> 2560 124.8 / 121.2, head 1,478 / 1,120; all products 15.25 / 12.94 ms. The gap is Q4_K, half of it in 2560 -> 9728.
- **Idle lanes:** Gemma 3 4B 2560 -> 10240 83.0, 10240 -> 2560 67.3 (23 % more for the same bytes); Qwen3 4B 7 %. For `EvenRows`.
- Not explained: Q6_K 9728 -> 2560 takes 125 us, the larger 10240 -> 2560 only 81.
- **Attention with short steps: 10 to 21 % faster there** (204 us a block in Gemma 4, 236 in Ministral), on the RTX 4070 it was 15 to 60 %.
- Qwen4 Q2, 256 tokens read in `parts`: 2,068 -> 1,086 ms (`gdn_qkvz` 309 -> 42, experts 1,207 -> 537); PLEEmbed still 172. Q4 reads the long text at 416 (381), writes 26.2 / 27.7 / 25.0; Unsloth 50 / 36 / 39.

## Qwen4 35B on the RTX 2060 with real text (Lore, 12-29 11:55)

llama-server 13729 with Unsloth's own command (`--moe-cache-mib auto`, the better of with and without its drafts), the same questions, greedy, context 8,192. Written, tokens a second. These replace the older Qwen4 lines (made-up text, without Unsloth's expert cache).

| | Text | Code | Log book, long | First word, long |
|---|---|---|---|---|
| Q4, Unsloth | 49.8 | 36.4 | 39.0 | 7.5 s |
| Q4, 5.8.88 / tq3 | 24.8 / 26.1 | 25.3 / 26.3 | 23.3 / 25.0 | 13.2 / 13.2 s |
| Q2, Unsloth | 66.9 | 69.9 | 63.1 | 4.7 s |
| Q2, 5.8.88 / tq3 | 25.8 / 27.5 | 35.8 / 37.4 | 27.8 / 29.4 | 25.0 / 25.0 s |

The long text has 5,041 tokens in ours and 3,762 in theirs: read, tokens a second, ours 381 (Q4) and 202 (Q2), Unsloth 503 and 797.
**Open: Q2 reads half as fast as Q4 here.** Not confirmed: experts of 2 and 3 bits take `IqExpertRows` (ordinary cores), those of Q4_K, Q5_K and Q6_K the tensor cores (`ExpertRowsOnTensorCores`). `parts` of a prompt with both files would show it.

## A token's attention: waiting, not data (12-29)

RTX 2060 (Lore, tq3, `card`): 251 us a block in Gemma 4 E4B, 228 in Gemma 3 4B, 230 in Ministral 3 3B, at about 300 keys. RTX 4070 (tq14): 72 in Gemma 3 4B, of which the attention by itself is 34 (`attention_step_bench.cs`); 48 us at 64 keys, 51 at 512 with Gemma 4 E2B's heads.
Written, not yet built or measured: chunks of 16 keys for contexts up to 2,048 (`FusedAttentionKernel.ShortStepKeys`), key and value into the store in one launch in place of four operations (`GGUFDecodeKVCache.StraightToStores`), RoPE of queries and keys in one (`RoPEPair`).
In the browser: the first and the third run there as they are; the store keeps its four operations.

## Who does what

- **Lore:** the RTX 2060 against Unsloth, all models that fit, from 12-29 10:20, with 5.8.88 as the fixed point; checks each new kernel on 10,227 real tokens.
- **Tuvok:** ML's kernels and both engines, CUDA first, then WebGPU.
- **Data:** ILGPU's WebGPU backend: what a stop costs outside of ML's reading, and what the 1,200 dispatches of a token cost in JavaScript. The bar on Yoda (Ollama and Unsloth Desktop are both installed there), when the machine is free.
- **Worf:** the numbers inside of BrainSpawn; PIGEON (GeForce 940MX, Intel HD 620) for the small models and as an example of weak hardware.

## Asked by Data for BrainSpawn (12-29, afternoon), after the speed work under way

- **`GgufGenerator.RemoveVisionAsync`**, the opposite of `AddVisionAsync`: dispose the tower, `ResizeAsync` the expert pool to what is free again, drop the recorded step, keep the conversation. Data calls it when a chat without pictures starts and not all experts are on the card. A hint, no proof (Lore, Qwen4 Q4, Chrome, 12 GB, one run
  each): after a photo two new chats missed 37 and 45 experts a token, 23 to 28 without the tower. **Build it together with the pool that grows while writing: the same resize in both directions.**
- **A CancellationToken for `GgufVisionEncoder.EncodeAsync`**, looked at between two layers: BrainSpawn reads the picture while the user still types.
- **The tower in Chrome on small cards:** Qwen3.5 0.8B, a photo of 1152 x 864 (1,002 tokens), 940MX (Worf, one run): the tower about 34 s in Chrome and 11 on CUDA, the prompt with it 32 and 8, before the prompt tiles. To find out which kernels the tower runs on there.

## tq25 = package 5.8.89-local.3 (c00596b8), measured 12-29, 15:20 to 16:25, RTX 4070

- **Desktop, reading 4,000 tokens** (attention on tensor cores off / on, two rounds of medians of 4): Ministral 3 3B 1,946 / 4,995, Gemma 3 4B 3,031 / 5,126, E4B 2,542 / 3,644, E2B 3,738 / 6,303 tok/s. Quality against an fp32 store as before (GGUFKVDIST, 1,024 + 512 tokens).
- **Desktop, writing 256 / 64, context 512:** Gemma 3 4B 112.0 -> 117.6 (bar 143: 82 %), E4B 87.6 -> 92.1 (bar 114.9: 80 %), E2B 168 (bar 214: 78 %), Mistral 7B 87.2 (bar 98.2: 89 %). By switch: EVEN_ROWS + 5 % at 2,560 values, - 1 % at 1,536 (default from 2,048); PACKED_ROWS no better than that on CUDA (Mistral - 3.5 %); DENSE_PARTS=64 nothing;
  RMS_SHUFFLE (on) 2 to 3 %.
- **Chrome, single kernels by turns:** Q4_K rows with 16-bit inputs on packed dot products 1.2 to 1.5 times as fast for large matrices (default on WebGPU from 6 M weights), subgroup shuffles nothing, even rows in fp32 1.26 times. Whole chats: asked of Data.
- **Test times, explained:** `FusedAttention_SplitKeys_MatchesFloat64` in Chrome 30 -> 61 s: it checks chunks of 16 AND of 64 keys since 77753391. Tests whose reference is computed by the page take twice as long in runs of 100 tests and more (`SplitKeys_Prompts` 22 / 61 s, the same code).
- Red-check of the turn taking: with the old order a NullReferenceException within 0.3 s, 2 of 2.
- **RTX 2060 (Lore, 16:55; llama.cpp build 13729; two rounds of medians of 3).** Reading 4,000 tokens, attention on tensor cores off -> on: Ministral 3 3B 720 -> 2,490 (llama.cpp 2,517: 99 %), Gemma 3 4B 1,190 -> 2,303 (2,266: 102 %), E4B 1,059 -> 1,630 (2,807: 58 %).
  Reading 256: 1,519 / 1,367 / 1,010 against 2,871 / 1,978 / 2,277 (53, 69, 44 %): **short prompts are the larger gap now.** Writing behind 256, even rows off -> on: Ministral 74.7 -> 78.2 (94.1: 83 %), Gemma 3 4B 62.8 -> 67.0 (85.5: 78 %), E4B 48.7 -> 53.1 (67.2: 79 %). Both defaults are right on Turing.
- **Chrome, whole chats by turns (Data, 16:40; RTX 4070, context 8,192, 256 read, 128 written, 5 rounds):** `PackedRows` off -> on: Gemma 3 4B 68.1 -> 82.3, E4B 44.4 -> 54.3 tok/s. With the defaults Qwen3 4B writes 94.6 behind 256 tokens and 85.4 behind 4,000 (local.2: 66.1 / 61.5), Qwen3 0.6B Q8_0 303.7 / 255.5.
  Of Gemma 3 4B's 12.2 ms: packed rows 4.6, the output matrix (Q6_K) 2.0 at 269 GB/s, `GemvQ4_KVec` on the small matrices 2.2. Of E4B's 18.4 ms the card works 15.1: 3.3 ms are the per-layer table that goes through the host.
- **The bar for reading Qwen4 moved (Data, 17:00):** Unsloth v0.1.943-beta (12-28) reads long prompts of Qwen4-35B-A3B 1.4 to 1.6 times as fast on 12 GB RTX 40 cards that also run the desktop (their figures). Numbers from before are out of date. New files "Dynamic v3.5" with another mix of types: Data reads the headers.

## Drafts for Gemma 4 on CUDA (tq26, 4c0015db, 12-29 16:45, 192 tokens, greedy, the same tokens as without drafts in every answer)

| up to 4 drafts, tok/s | without | code | facts | story | German |
|---|---|---|---|---|---|
| E4B Q4_K_M | 92 | 162 | 101 | 81 | 71 |
| E2B Q4_0 | 165 | 173 | 128 | 100 | 92 |

The first draft is right in 84 / 61 / 50 / 35 % of the rounds with E4B, 78 / 59 / 43 / 32 % with E2B. Four drafts take 2.0 ms. The check of 2 to 5 tokens takes 19.7 ms with E4B where one token takes 10.9, with E2B 14.2 and 6.0: Q4_K on the tensor-core kernel for few rows, Q4_0 on the generic one.
`FusedDequantMatMul.TokenRows` (being written): the weights of a unit once in registers, one token after another with 16-bit inputs, each with the bits it has alone.

## Qwen4-35B-A3B, the files of 12-28 ("Dynamic v3.5"), by their headers (Data, 12-29; `_DevComms/data-patches/qwen4-ud35/tensor-types.txt`)

- Every type in every file has a kernel here. UD-Q4_K_XL: experts Q4_K / Q6_K (24 layers) and Q5_K (17), on the tensor cores; nearly all else Q8_0, the output too. UD-Q2_K_XL: experts IQ3_XXS with IQ3_S or IQ4_XS, which run on the ordinary cores (`IqExpertRows`): the open question why Q2 reads half as fast as Q4 stays.
- For the step that checks drafts Q8_0 counts most here (`TokenRows` has it), then Q5_K (has it not yet).

## Steps of several tokens (12-29, evening, tq28, RTX 4070)

What made the step that checks drafts slow was found by timing every operator for 1, 2 and 5 tokens (`GGUFROWS <model> CUDA ops`), not by the benchmark of the matrices:

- E4B's 84 small fp32 matrices took 85 us each for several tokens and 13 for one: `DenseRows` reads them once for up to eight tokens now.
- Q4_0 had no kernel for several tokens, and `Forward` did not send it to the new one.
- `MmvTokens`: tensor cores in whole numbers (inputs rounded to 16 bits as in Row16, each as two signed bytes), for Q4_0, Q5_K, Q6_K, Q8_0 and small Q4_K. Five tokens cost what one costs. `MmvKQuant` keeps the large Q4_K matrices (48 us against 70).

| Greedy, 192 tokens, tokens/s | without | up to 4 drafts | code | facts | prose | German | check step |
|---|---|---|---|---|---|---|---|
| E4B Q4_K_M | 89 | 124 (1.38x) | 212 | 131 | 106 | 94 | 18.2 -> 14.7 ms |
| E2B Q4_0 | 166 | 175 (1.06x) | 262 | 193 | 151 | 138 | 13.9 -> 8.9 ms |

The same tokens in every answer. Where few drafts are right they still cost: E2B's prose and German are slower than without. 

Rounds that weigh (tq29, `MtpRounds.Weighs`, on): unsure drafts are not checked, and drafting pauses where it has not paid, by step times measured on the card. All texts, from the second answer on: E4B 93 -> 124 (1.34x), E2B 172 -> 193 (1.12x); worst single text E2B German 165 against 174 (139 with four drafts always).
The first answer after loading is slower (E4B 87 instead of 110 on the first text): both steps are recorded in it. To do: record them in the warm-up.

Five tokens a step also bear on short prompts' last tokens and on several chats at once. NOT MEASURED: RTX 2060 (the same kernel from `m16n8k16`), cards without tensor cores.

## RTX 2060, tq25, the whole table (Lore, 12-29 evening; share of llama.cpp 13729 in %, in brackets tq23 with GGUF_ROW16=8)

| Model | Writing, 256 | Writing, 4,000 | Reading, 256 | Reading, 4,000 |
|---|---|---|---|---|
| Gemma 4 E4B | 79 (68) | 81 (71) | 44 (40) | 58 (37) |
| Gemma 3 4B | 78 (71) | 81 (73) | 68 (61) | 102 (51) |
| Ministral 3 3B | 84 (77) | 85 (79) | 53 (46) | 100 (28) |
| Qwen3.5 0.8B | 72 (71) | 73 (73) | 69 (65) | 61 (43) |
| Qwen3 4B | 86 (78) | 86 (80) | 56 (55) | 103 (101) |
| Llama 3.2 3B | 89 (81) | 92 (86) | 58 (57) | 111 (111) |
| Coder 1.5B | 95 (93) | 84 (83) | 68 (68) | 111 (110) |
| SmolLM2 360M | 96 (96) | 92 (92) | 92 (77) | 152 (36) |
| Qwen3 1.7B | 103 (101) | 108 (106) | 62 (63) | 100 (100) |
| Qwen3 0.6B | 109 (107) | 115 (113) | 72 (74) | 129 (128) |

- Largest gap: **reading 256 tokens, 44 to 72 % for all but one model**. Next: E4B (58) and Qwen3.5 0.8B (61) reading 4,000, then writing for everything of 3B and more (78 to 92).
- Tokens equal to the 16-bit reference: Qwen3 4B 4,326 of 4,721 and E4B 5,230 of 5,506, as before the change.
- Dory 2.0: writes 30.5 / 29.1, reads 292 / 395. Qwen4 writes 27.5 / 28.1 / 24.4 (Q4: text, code, behind 5,041) and 28.8 / 38.0 / 29.4 (Q2), one run each; ten long runs without a crash.
- A step of several tokens (E4B, "exact", not recorded): 27.7 ms for one, 97.8 for five: 17 to 18 ms for every further token, so drafts would hardly pay before `MmvTokens`. That one is to be measured there next (GGUF_TOKEN_ROWS=1; off by itself on Turing until then).

## Reading prompts: why llama.cpp is ahead (Tuvok, 12-29, 18:20)

Card time of a prompt by operator (`GGUFSPEED <model> CUDA cardprompt`, RTX 4070, tq30; the bar is Unsloth's build 13729):

| Model | 256 tokens | of them matrix products | the rest | 2,048 tokens | bar, 256 / 4,000 |
|---|---|---|---|---|---|
| Ministral 3 3B | 61.0 ms, 4,135 tok/s | 54.0 | RoPE 3.4, attention 1.4 | 5,352 tok/s | not measured |
| Gemma 4 E4B | 96.5 ms, 2,395 tok/s | 69.8 | per-layer table 17.1 | 3,509 tok/s | 7,996 / 9,625 |

The card is never without work, so it is the kernels. What limits them:

- **fp32 sums run at half rate on GeForce.** NVIDIA's Ada whitepaper, appendix A: fp16 products with fp16 / fp32 sums 330 / 165 TFLOPS (RTX 4090), 113.8 / 56.9 (RTX 2080 Ti). Scaled to the RTX 4070 that is 58 / 29 T multiply-adds a second. Every tensor-core kernel of ours sums in fp32; MmaGemm V6 reaches 21 to 23 of 29. llama.cpp's reading speed needs about 28 (its products are int8: 116 at most).
- **int32 -> fp32 costs on Turing:** 16 a clock and core there (64 on RTX 30 / 40); fp16 -> fp32 is 64 on all (CUDA C++ Best Practices Guide 13.4, 12.1.1). So whole-number products are no way out for the RTX 2060.
- **Uneven tiles:** 256 x 9216 -> 3072 is 48 tiles for 46 cores: two cores work twice as long as the rest. Not yet done.
- **E4B's per-layer table: 17 of 96 ms**, 22 for 1,024 tokens, so mostly a fixed part (reading rows from the file). Not yet looked into.

**MEASURED on the RTX 4070 (tq31, 18:24; `mma_rate_bench.cs`, no memory traffic), T multiply-adds a second:** fp16 products with fp32 sums 29.6, with fp16 sums 58.0, fp16 sums over 32 products and then fp32 49.6, int8 products 116; int32 -> fp32 and fp16 -> fp32 6.6 and 7.0 T a second. So the whitepaper's table holds.

Products, us (old: fp32 sums over written-out weights, half: `MmaHalf`, s16: 16-bit rows as two int8 halves, s8: llama.cpp's rounding):

| Q4_K | rows | default before | old | half | s16 | s8 |
|---|---|---|---|---|---|---|
| 3072 -> 9216 | 256 | 398 (s16) | 530 | 473 | 398 | 290 |
| 3072 -> 9216 | 1,024 | 1,380 (old) | 1,377 | 989 | 1,285 | 991 |
| 9216 -> 3072 | 256 | 561 (s16) | 639 | 500 | 428 (split over K) | 402 |
| 9216 -> 3072 | 1,024 | 1,678 (old) | 1,679 | 1,172 | 1,490 | 1,091 |
| 2560 -> 2048 | 1,024 | 331 (old) | 331 | 207 | 279 | 218 |

Rounding on real text (GGUFKVDIST README.md, 1,200 read + 100, KL against plain fp32 kernels): Gemma 3 4B old 4.6E-7, half 1.05E-6; E4B 8.2E-6 and 1.27E-5; no first token changes. `half` is about 1.5 to 2.3 times today's, so it stays off (GGUF_HALF_SUMS=1) while there is a more exact way:
**s16 is 30 times as exact in the products themselves (1E-5 against 3E-4) and has the same ceiling of 58, of which it reaches 18.** Neither the tensor cores nor the conversions limit it (s8, with half the products, is only 1.35 times as fast), so something waits: to be found by leaving parts of the kernel out one at a time.
- **Even tiles (GGUF_EVEN_TILES, on):** s16 9216 -> 3072 561 -> 428 us, 4096 -> 3072 259 -> 219; other shapes unchanged. The model behind it: 2.0 us a tile step.
- Next: s16 also above 512 rows for Q4_K (faster and more exact than today's default at 1,024), s16 for Q6_K, Q5_K, Q8_0.
- **MEASURED (tq32, 19:11 to 19:15, RTX 4070, alone; the seven tests of it pass on CUDA):**
  - `gen_s16_cuts.py`, 128 rows x 3072, two tiles a core, whole kernel 209 us (22.2 T/s); without the group barriers 161, copies 178, weight scales 187, the sum term 170, one of the two products 168, all scaling 149, only products 117 (39.7). So no single part is waited for: each costs about a fifth, and what is left without them is still far from 58. The way on: fewer instructions a value (a larger K step for each barrier; the sum term as a small product of its own).
  - 1,024 rows, us, written out (fp16) / s16: 2560 x 2048 341 / 295, 2048 x 2560 271 / 299, 2560 x 2560 351 / 361, 3072 x 4096 625 / 639, 2560 x 10240 1,194 / 1,183, 10240 x 2560 1,362 / 1,417, 4096 x 14336 2,575 / 2,547: the same speed within 5 % (2048 x 2560 10 % slower), 30 times as exact. `half` 901 where s16 takes 1,183.
  - The per-layer table of E4B: 1,848 MB in 4.9 s behind the load; 1,024 new rows 103 ms before, 14.9 after. In a prompt of 256 tokens PLEEmbed 17 -> 2 ms.
  - Warm-up with a draft model (5.7 s): the first answer 106.9 tok/s instead of 49.6, and without it the later prose stays slower too (96 against 107, facts 109 against 131): the costs of a round noted while steps are being recorded are wrong and stay. To be fixed: do not weigh rounds from recording.
  - A prompt's angles once a position: no gain (Ministral's 52 RoPE nodes are not joined, so they do not take that way: 3.11 / 3.47 ms).
  - E4B, 256 tokens, card 80.2 ms: products 68.1. Of them small matrices that are not quantized: ple_gate 42 x 96 us, ple_proj 42 x 74, the large ple_proj 2.3 ms = 9.4 ms. Q6_K 10240 -> 2560 533 us (Q4_K 336).
  - Read, tok/s, 256 / 2,048 tokens: E4B 2,707 (3,042 in another run) / 3,744, Ministral 3 3B 4,252 / 5,445, Gemma 3 4B 4,256 / 5,224.
- **Qwen4 `cardprompt` (Lore, RTX 2060, one part of 1,024 or 695 rows, mean), Q2 / Q4 ms:** all 1,900 / 2,083; experts 716 / 882, GatedDeltaNet (30) 356 / 354, MatMul (455) 308 / 331, FusedAttention (10) 157 / 157, PLEEmbed 157 / 125, waiting for the router 94 / 96, HC* 61 / 86. Whole output: `_DevComms/2026-12-29-1912-Lore-TO-Tuvok-qwen4-cardprompt.txt`. Corrections by Lore: the "host lookups for 16 layers" are there with pinned memory too (Q4), so writing gains from the faster upload, which we have; of our Q4 experts 15.3 of 20.9 GB are pinned. A small read-back costs 158 us there: about 6 of a token's 38 ms.
- `RemoveVisionAsync` (Data): the experts get about 525 MB less than before the first picture, once (Inkling: 2,821 -> 2,299 MB, then stable). To be looked for: working memory that grows with the first use and was not counted.
- **Qwen4 reads at the same speed with Q2 and Q4 (Lore, RTX 2060, tq30, context 16,384, real text, one run each):** 3,767 tokens 468 / 469 tok/s, 11,375 tokens 451 / 454; `GGUF_MOE_PARTS_TOGETHER=8` 454 / 465, `=12` 459 / 486. Unsloth 966 and 1,167 (Q2), 708 and 933 (Q4). So uploading the experts is not what limits us, the computing is: asked Lore for `cardprompt` of both.
- **Unsloth's two levers on Qwen4 (Lore, RTX 2060, build 13729, context 16,384, drafts on, one run each, up to 11 % apart), tok/s, Q2 reads 3,746 / writes, Q4 reads / writes:** auto (micro-batch 512, file mapped) 710 / 47.7, 444 / 37.0; `-ub 4096` 963 / 46.1, 688 / 34.8; `-ub 8192` 935 / 45.6, 673 / 30.7; pinned (`-lm dio`) 512 771 / 65.5, 469 / 50.1; dio 8192 1,023 / 66.4, 719 / 44.1; `--moe-cache-fit` 1,076 / 67.9, 719 / 47.4.
  READING: with 512 it already takes 4,096 tokens through a block together, so what gains 36 and 55 % is the size of the piece computed at once. We compute 1,024 (about 31 rows an expert, tiles of 32 rows). To measure: `GGUF_MOE_PROMPT_PART=4096 GGUF_MOE_PARTS_TOGETHER=1` (tq32 on); tiles of 128 rows would be the second half of it.
  WRITING: pinned experts gain 35 to 37 %; mapped from the file the log says "host lookups for 16 layers", pinned it does not. Not proven what does it (their lookup on the card, or the faster upload); ours are pinned already.
- **Turing and several tokens (Lore):** the int8 form m16n8k16 needs sm_80 (NVIDIA's ptxas 13.2 says so too, m8n8k16 is what sm_75 has): `MmvTokens.Turing` uses that now, and the test runs Turing's form on every card. E4B on the RTX 2060, 1 / 2 / 5 tokens: 42.9 / 73.6 / 133.0 ms, of the 90 ms more for five the three feed-forward products and the logits are 72. Lore repeats with the next build.
  Whether a PTX line is allowed on a card we do not have: `ptxas.exe --gpu-name sm_75` of the CUDA toolkit on this PC, no card needed.
- 940MX in the browser (Worf): packed rows 5.8 tok/s, as before 6.6, `EvenRows` 7.1: now that chip's default ("maxwell"). HD 620 with `EvenRows`: Worf measures.
- E4B's per-layer table: 2,048 new rows take 191 ms (93 us a row), the same again 54 ms: new rows wait for the disk. The table's pages could be brought into the system's file cache behind the load.
**Expert cache of llama.cpp (`--moe-cache-fit`, read by Data):** it only picks the arguments: the largest batch of 8192 / 4096 / 2048 / 1024 whose buffers take at most half of the memory left. Experts sit in the prompt's memory while writing (their figure: 12 % faster). Order for us: eight parts together above 4,096 tokens (Lore measures GGUF_MOE_PARTS_TOGETHER=8 / 12), experts in the prompt's memory, then the lookup on the card.

## Written while waiting for the PC (12-29 evening): not built, not measured

- **Why written-out weights cost so much in a prompt:** a 3072 -> 9216 product writes 57 MB of fp16 weights first (250 to 300 us) and reads them from card memory again for every 128 rows (453 MB at 1,024 rows). `MmaPacked` (tools/llm-bench/gen_mma_packed.py; Q4_K, Q5_K, Q6_K, Q8_0, Q4_0; sm_80 and sm_75; sums in fp32 or fp16) unpacks each tile inside the core instead: the same fp16 words in the same order, so the same bits are expected. `GGUF_PACKED16` = 0 (default) / 1 / 2.
- `KernelF32x3Linear`: small unquantized matrices as they lie, two launches instead of six (Gemma 4 E4B: 84 products, 9.4 of a prompt's 80 ms). `ML_LINEAR_F32_AS_IT_LIES=0` turns it off.
- `GatedDeltaNetKernel.Blocks`: Qwen4's recurrence for a prompt, 32 tokens a block (`GGUF_DELTA_BLOCKS=0`).
- Angle table in `RoPEKernel.Apply`; costs of rounds with drafts timed in three turns; Turing takes the token kernels from two tokens on.
- Draft models: `WhyDraftModelDoesNotFit`, `TokensToKnowRounds` public, `DeviceBytes` counts them. Gemma 4 26B-A4B and 31B with drafts: not measured.
- Next slot: build tq33, `bash ../_tuvok-handoff/slot3.sh tq33`.

## Qwen4 with parts of 4,096 on the RTX 2060 (Lore, tq32, 12-29 19:42)

Real text, context 16,384, one run each, in turns, tokens/s read: Q2 3,767 tokens 467 -> 524, 11,375 tokens 448 -> 513; Q4 472 -> 552, 451 -> 543 (+12 to +20 %). Writing: Q2 2 % slower, Q4 4 %, behind the long text about 11 % (17 to 18 % fewer experts on the card). Experts per token 46 % cheaper.

- **PLEEmbed 140 -> 334 ms per 1,000 tokens** (1,258 ms for one part): 16 rows a token at random places of 11.5 GB. The table is needed in block 1, so later is no way out. Rows of parts behind the first are read while earlier ones run (`ReadAhead`); a prompt that is one part has nothing to hide behind. 65,000 rows are close to what this SSD gives from the disk (96,000 in 1.55 s, from the file cache 0.24 s). GGUFSPEED's tokens are made up: real text repeats n-grams. To check: the same prompt a second time.
- The attention kernel does skip keys behind a tile's last row already; the +29 % there is not explained.
- **Large parts only while a long prompt is read:** the pool would have to lend their memory and take it back. `ResizeAsync` closes the whole pool and brings the experts back (some GB each time), so it pays for long prompts only; better a pool that lends one of its buffers. First GatedDeltaNet in blocks (21 % of the time) and `MmaPacked`, then this.

## Measured with tq33 (RTX 4070, 12-29 20:07 to 20:41)

- **`MmaPacked` is the default for Q5_K, Q8_0 (from 9 rows), Q4_0 (from 33), Q6_K (33 to 512) on sm_80 and later**, bit for bit the written-out way (300 products, both forms). us a product, 3072 -> 9216, 96 / 256 rows: Q8_0 428 -> 193, 583 -> 384; Q5_K 721 -> 236, 871 -> 452; Q4_0 311 -> 184, 532 -> 370; Q6_K 346 -> 194, 557 -> 417. Q4_K keeps the 16-bit kernel (16 / 48 / 256 rows: 65, 118, 416 against 192, 223, 469).
- A core needs two groups: one waits for its loads half of the time (1.8 us a step alone, 2.0 with two). `PairedSplit` cuts over K for that.
- Models, tok/s read, 48 / 256 / 2,048 tokens, written out -> now: E4B 1,237 -> 1,139 (noisy), 3,027 -> 3,273, 3,746 -> 3,740; E2B 1,657 -> 2,199, 4,158 -> 5,597, 6,598 -> 7,029; Ministral 3 1,996 -> 2,354, 4,409 -> 4,625, 5,483 -> 5,486; Gemma 3 4B 1,495 -> 1,695, 3,991 -> 4,114, 5,245 -> 5,233; Mistral 7B 1,213 -> 1,395, 2,532 -> 2,679, 2,794 -> 2,795; Qwen3.5 9B 590 -> 952, 1,721 -> 2,121, 2,300 -> 2,354; Qwen3 4B 1,987 -> 2,236, 4,301 -> 4,453, 4,643 -> 4,650.
- Sums in fp16 inside the cores (`GGUF_PACKED16=2`), 256 / 2,048 tokens: E4B 3,316 / 4,178, Ministral 5,309 / 6,067, Gemma 3 4,545 / 5,835. TJ's decision, with the KL numbers.
- Gated DeltaNet in blocks: 1,024 tokens 5.18 -> 2.14 ms, 256 1.23 -> 0.55, 32 0.15 -> 0.09.
- E4B's small fp32 products 95 -> 68 and 73 -> 56 us. Ministral's RoPE 3.15 -> 2.85 ms.
- Drafts without a warm-up: only the first answer is slower (56 tok/s), the later ones are those with it (110; before 96).
- The experts' pool around a vision tower (Inkling, context 24,576): 3,837 MB, with the tower 3,173, behind it 3,778 (before: about 500 MB lost). Windows' number for free memory moves by up to 400 MB by itself, so the pool goes by our own count.
- **Next for prompts:** the 16-bit kernel (S16) for Q8_0, Q5_K, Q6_K, with its 32-row tile (Q4_K at 16 rows: 65 us against 159 to 190); the experts' tiles inside the cores.

## 12-29, 21:00 to 21:15 (RTX 4070)

- **Runs 559 (CUDA + Chrome) and 560 (CUDA): green** after one fix: a choice of 8-bit inputs was not respected by the new default for Q6_K.
- **Two engines in one process (Worf, 940MX: `5.8.89-local.4` ends the process):** reproduced on the RTX 4070, fixed. A CUDA recording in Global mode lets no thread of the process allocate, free, write, synchronize, load a kernel or page-lock memory: the driver ends the process, without an error. In ThreadLocal mode all other threads may do all of it, only the recording thread may not (Data's probe, 51 combinations). Test: `RecordedStep_BesideASecondEngine`. Open: two engines on ONE accelerator, needs ILGPU 5.4.103-local.3 (`WithDefaultStream` for its own flow only), then package local.5.
- **The 16-bit kernel (S16) with 16 warps of 32 x 32 instead of 8 of 64 x 32: not faster** (20 to 21 T multiply-adds a second against 22, the same bits; needs a limit of 128 registers, `CudaAccelerator.DefaultMaxRegistersPerThread`). So it does not wait for want of warps. In `_tuvok-handoff/s16-16warps`. Shared memory: 48 KB a kernel is the most ptxas allows, so a stage of 128 values of K does not fit.
- **Where its time goes:** 2.17 us a tile and 64 values of K; WITHOUT the products still 1.61; only the products 1.22 (0.83 at the rate of the tensor cores). Scaling costs 0.6, barriers 0.5, copies 0.3, weight scales 0.2. The conversions are free (hidden). To gain: fewer scalings a value. One way: the minimums' term (0.4 us) as a small fp16 product a super-block, 8 sums in two parts (22 bits) times the 6-bit minimums, one m16n8k16 instead of 64 multiply-adds a thread.
- **RTX 2060, tq33 (Lore):** Gated DeltaNet 12.40 -> 5.25 ms (1,024 tokens), 1.8 to 2.4 times in every size; Qwen4 Q4 reads 445 -> 491 tok/s (3,767 tokens), with `GGUF_PACKED16=1` 497; 256 tokens 167 -> 176. Experts are 74 % of a 256-token prompt (8 rows an expert), 42 % of a long one. Dense models on Turing with packed weights: Lore measures them; then the default for Turing.

## 12-29, 21:20 to 21:40: one accelerator for all engines, packed weights on Turing

- ILGPU 5.4.103-local.3 (Data): forbidden calls on the recording thread throw, what is disposed there goes later, `Accelerator.Synchronize()` on another thread waits stream by stream during a recording, `WatchNewObjects()` counts the objects of one flow.
  Both recordings of ML count with it (no reflection any more).
- `RecordedStep_BesideASecondEngine_OnTheSameAccelerator`: no crash, but wrong logits in 3 of 3 runs. The copies of the state are made on the accelerator's own stream and the recording goes on on its own, which does not wait for it. With a wait
  before it 6 of 6 right, beside 666 to 837 allocations of the other engine.
- A failed recording is tried again in the next answer (`RecordingTries`, three times at most); the draft model's two recordings are caught as the chat's is.
- Turing, Lore's RTX 2060 (tq33, GGUF_PACKED16 off -> on, tokens/s read, mean of two runs of six rounds each; share of llama.cpp 13729 at noon with another script):
  | Model | 48 | 256 | 2,048 | share at 256 |
  |---|---|---|---|---|
  | Qwen3 4B Q4_K_M | 578 -> 735 | 1,338 -> 2,065 | 2,148 -> 2,196 | 56 -> 87 % |
  | Llama 3.2 3B Q4_K_M | 752 -> 891 | 1,731 -> 2,646 | 3,006 -> 2,919 | 58 -> 88 % |
  | Gemma 4 E4B Q4_K_M | 349 -> 409 | 984 -> 1,403 | 1,664 -> 1,698 | 43 -> 62 % |
  | Qwen3 1.7B Q8_0 | 827 -> 844 | 3,612 -> 3,675 | 5,306 -> 5,313 | 63 % |
  Default there now: Q4_K and Q6_K up to 512 rows. 512 / 1,024 tokens (Lore): Qwen3 4B 1,848 -> 2,150 / 2,179 -> 2,221, Llama 3.2 3B 2,585 -> 2,814 / 3,023 -> 2,934, so it stays at 512.
- Qwen4 Q4 there, 256 tokens: the same prompt again 189 tok/s, a new one 171. GGUFSPEED prints the experts uploaded a round from now on, to tell fetching from computing.
- **32-row tiles for the kernels that unpack inside the cores** (`MmaPacked...M32`, `SmallTiles`), default on sm_80 and later for 9 to 64 rows, bit for bit the written-out way. us a product, 3072 -> 9216, 16 / 48 rows: Q5_K 188 -> 91, 232 -> 194;
  Q8_0 163 -> 78, 180 -> 168; Q4_0 114 -> 73, 179 -> 157; Q6_K 154 -> 132 (up to 32 rows only). Q4_K where the 16-bit kernel is not taken (2560 -> 2048, 16 rows: 32 -> 24). Matrices below 4 M values (2 M from 33 rows on) keep the older one-launch tiles.
- Whole models, tok/s read, 16 / 48 tokens, tq35 -> tq36 (mean of two runs of eleven rounds each): E4B 564 -> 587, 1,436 -> 1,443; E2B 989 -> 1,059, 2,222 -> 2,493; Ministral 3 3B 957 -> 1,057, 2,409 -> 2,466; Qwen3.5 9B 356 -> 405, 988 -> 1,019.
- Runs 561 (CUDA + Chrome, 800d4395): 257 passed, 0 failed.
- **The pool that grows while writing (read, 22:40, nothing built): a further buffer does not just extend it.** An expert kernel binds ONE buffer for a block (`ExpertStore._poolParts`, `ExpertSlotPolicy._partOf`), so slots in a second buffer serve only blocks that live there whole. Two ways:
  1. The prompt's memory stays part of the one pool buffer and is lent: before a prompt the last slots are emptied, and the big working buffers of the run are views into that end. Nothing is allocated or moved, but `BufferPool` would have to hand out views of a buffer it does not own.
  2. A few blocks move to the further buffer when writing begins and back before the next prompt. Simple, but it splits the pool, and one pool for all blocks beat an even split. First to replay with Lore's trace (`_DevComms/2026-12-29-1420-Lore-simexperts.py`): 300 slots more as a part of their own for n blocks.
  The gain is 12 to 14 % fewer uploads while writing. Before it: the writing of dense models, and what Qwen4's short prompts wait for (Lore's count).
- **If short Qwen4 prompts wait for uploads:** the processor could multiply the experts that are not on the card where only a few rows ask for them. It reads its own memory faster than the card gets the bytes over PCIe 3 (12 GB/s at most). To be decided on Lore's count, not before.
- **Qwen4 Q4, 256 tokens, what a prompt uploads (Lore, tq36, RTX 2060, context 16,384, new=2):** rounds 1 to 5 read 155 to 179 tok/s = 1.43 to 1.65 s, 3,018 to 3,537 experts when needed, 0 to 256 ahead, 6.5 to 7.4 GB (the two written tokens included). llama.cpp b13729, plain: 173.7 (Q2 291.7; ours with 5.8.88 119).
  Page-locking stopped at 15.3 GB (block 31). All 2,048 rows of a block are ONE batch there: fetched first, computed then. Written, off, not built (`GGUF_MOE_HERE_FIRST=1`, `ExpertStore.HereFirst`): the experts on the device run first, the others in three batches while the next arrives; the rows are added up by expert number at the end, the same bits.
  Next after its numbers: the likely experts of the next block on their way while its attention runs.

## 12-29 from 22:50: where a word's time goes, and two wrong results (tq37 to tq41)

- **Writing, 256 / 128, context 512 (tq37), tok/s:** Gemma 3 4B 117.4, E4B 92.9, E2B 167.6, Ministral 3 3B 145.5, Mistral 7B 87.5, Qwen3.5 9B 72.6. (With uploads that do not wait for the card, tq38: Gemma 3 4B 120.4, E2B 172.1, E4B 95.1.)
- **The recorded step on the card / the whole word, ms (`GGUFSPEED recorded`):** Gemma 3 4B 7.91 / 8.41, E2B 5.33 / 6.01, E4B 10.07 / 10.88. Gemma 3 4B: 68 products 2560 -> 10240 of 39.8 us = 2.70, output matrix 1.20, 17 Q6_K 10240 -> 2560 0.98, 16-bit rows 0.92, 2560 -> 1024 0.37,
  norm-add-norm 0.36, attention 0.41. (`tools/llm-bench/small_kernels_bench.cs`): an empty launch 0.6 us, a norm of 2560 3.3, norm-add-norm 5.4 (sums in fp64, 1/64 of fp32's rate), gate and up as one matrix 71.7 instead of 2 x 39.6.
- **Steps ahead on CUDA (`GGUF_STEPS_AHEAD` 0 -> 1):** 120.4 -> 120.7, E2B 172.1 -> 171.7, E4B 95.1 -> 94.8, Qwen3.5 9B 73.2 -> 72.5: nothing yet. 34 to 42 small parameter buffers a word are copied one by one, about 0.3 ms. Next: one buffer, one copy.
- **fp16 sums for prompts (TJ decides), tok/s default | PACKED16=2 HALF_SUMS=2 | HALF_SUMS=1:** E4B 256: 3,251 / 3,666 / 3,524, 2,048: 3,781 / 4,106 / 4,094; E2B 5,646 / 5,753 / 6,373, 6,976 / 7,765 / 7,817; Gemma 3 4B 4,179 / 4,681 / 4,609, 5,231 / 5,688 / 5,699; Mistral 7B
  2,721 / 2,981 / 2,992, 2,804 / 3,143 / 3,132; Qwen3.5 9B 2,114 / 2,230 / 2,239, 2,360 / 2,596 / 2,591. KL for E4B 1.27E-5 (today's kernels 8.2E-6, llama.cpp's own rounding 2.2E-3).
- **WRONG on CUDA, fixed: an input past fp16's 65,504 became infinity in a prompt's products, then every number after it was none.** Found by the steps-ahead test with a tiny LFM2 of random weights (a product was given 2.4E9). Real models stay far below: 400 tokens of README.md, largest input Qwen3 8B 5,396,
  Qwen3-VL 4B 3,728, Qwen2.5-VL 3B 3,226, Gemma 4 12B 3,136, Ministral 3 3B 2,915, Qwen3 4B 2,225, E2B 1,386, Mistral 7B 1,050, Gemma 3 4B 970, E4B 755, Qwen3.5 9B 273 (`GGUFSPEED ... peaks text=<file>`). Now such a row is divided by a power of two and its outputs multiplied by it (`FusedDequantMatMul.RowRange.cs`);
  the 32-row tiles find it by their own sums and go over the tile again. All other rows keep their bits. Test: `PromptProducts_RowsPastFp16_AreRight` (1,575 products, every kernel; 246 were wrong with the scale left out in one family). Prompts of 16, 48, 256 tokens: the same speed within the scatter (E2B at 48 perhaps 2 % less).
  Still open: `ForwardGateUpSwiGLUDown` (training, from 512 rows), and queries, keys and values, which attention rounds to fp16 as well: measure their largest values.
- **Not wrong: `Lfm2Decode_IncrementalMatchesFullRecompute`** failed since the rows of 2 to 8 tokens are rounded to 16 bits. The kernel's error is what that rounding gives (2.1E-5 of the root of the squared terms, `tools/llm-bench/token_row_errors.cs`); noise of that size on the exact kernels moves these random weights' logits as far or
  further. The test is about the state cache and now pins fp32 rows.
- **Turing:** prompts of up to 16 rows take the 32-row tiles (Lore, RTX 2060: Qwen3 4B 271 -> 328, Llama 3.2 3B 315 -> 406).
- **Qwen4 on the RTX 2060, 256 tokens (Lore, 23:26, tq36 / llama.cpp b13729 with Unsloth's flags):** Q4 the same prompt 187 / 285, new prompts 170 / 207; Q2 380 / 519, 263 / 354 to 392. **That is the bar**, not the plain 174. The split of a Q4 prompt (1,681 ms): uploads 1,092, other layers 329, experts 232, waiting for the routing 28;
  1,495 hits, 4,381 misses, 9.6 GB. Computing under the uploads: about 1.1 s = 235 tok/s; beyond that only fewer bytes help. Q2 sends 1.3 to 1.9 GB a prompt, so its gap is something else: the split is needed.

## 12-30 from 00:00: writing 11 to 16 % faster on CUDA (tq42 to tq45, run 563 green: 310 / 0)

- **Writing, tok/s, tq41 -> tq45, 256 read / 128 written:** Gemma 3 4B 121 -> 140 (**the bar is 143**), E2B 172 -> 199, E4B 95 -> 110, Ministral 3 3B 149 -> 168, Qwen3-VL 4B 118 -> 136, Qwen3.5 9B 73 -> 75.5; on the batch decoder, which had most of it: Mistral 7B 88.5 -> 90, Qwen3 4B 129 -> 132. The same first tokens.
  With 4,000 tokens before it (tq45): 132, 187, 105, 137, 109 (was 95), 73, 81, 112. Reading unchanged.
- **What did it:** (1) one launch for the products of one input (`MatMulGroup` with `one_row`, `FusedDequantMatMul.ForwardJoinedRow`, Q4_K and Q4_0): two of 2560 -> 10240 79 -> 72 us; (2) norms with a thread for every 16 bytes, everything read once and kept, sums in pairs of fp32 (`NormalizationKernels.Wide.cs`): 3.3 -> 1.5 us, norm-add-norm 5.4 -> 2.0;
  (3) the attention's parameters in one block, one copy a word: the word is now as long as the step on the card (7.31 / 7.27 ms), steps ahead cost nothing any more; (4) the attention's second kernel in groups of 32 instead of 1,024 threads (it ran on 2 of 46 processors): 7.4 -> 2.4 us a layer; with that the chunks of 16 keys win at every length:
  both kernels with 4,000 keys 81 -> 52 us, 30,000 641 -> 421 (the step 29.8 -> 23.9 ms).
- **Guessed wrong on the way:** the merge was slow because of its few groups, not because it waited for memory; reading ahead helps only after that is right. Any `LoadAutoGroupedStreamKernel` with few thousand threads has this: ILGPU gives it groups of 1,024.
- **The step of Gemma 3 4B now (7.08 ms):** 34 joined gate and up 2.44, output matrix 1.21, 17 Q6_K 10240 -> 2560 0.98, 16-bit rows 0.93, joined q, k, v 0.62, attention 0.30, Q6_K v 0.14, norms 0.2. The matrices are at 370 to 450 GB/s of 504: what is left is there.
- **Next for long contexts:** the merge reads every chunk's partial results, 32 MB a layer with 30,000 keys: 84 us, as long as the memory needs for them. Groups that merge four chunks among themselves first would write a quarter.
- **E2B and E4B cannot run ahead** (their per-layer row comes from the host): the table on the card when there is room, about 5 % to win.
- **Qwen3 8B on the session engine writes 42 tok/s, 80 on the batch decoder** (which is what it gets): not looked into.
- **Lore, RTX 2060 (tq41):** Qwen4, new prompts of 256: HereFirst off / on Q4 170 / 184, Q2 264 / 290: ON by default. 32-row tiles for 32 rows: Qwen3 4B 528 -> 615: Turing takes them up to 32 rows. Q2's split: experts 332 of 722 ms, other layers 308, uploads 10. Q4: uploads 963 of 1,558. Asked: joined rows, wide norms and short chunks on Turing.

## Qwen4: experts of few rows on the host instead of over the bus (idea, 12-30 01:05, nothing built)

- **Why:** a new prompt of 256 tokens with Q4 sends 9.6 GB in 963 of its 1,558 ms (Lore, RTX 2060). Only the experts' own computing (246 ms) can run beside that, so uploads that overlap perfectly end at about 1,310 ms = 195 tok/s; the bar is 207.
- **Counted in Lore's trace** (`2026-12-29-1425-Lore-expert-trace-qwen4-q4-8texts.txt.gz`, 3,547 slots, simulated by decayed use): prompts of 41 to 67 tokens miss 1,900 to 2,700 experts; 37 to 41 % of those have ONE row, 54 to 62 % at most two, 71 to 78 % at most four. A written token misses 19, one row each. Not counted for 256 tokens: the trace has no such prompt.
- **Estimate, not measured:** uploading an expert (2.2 MB) takes about 220 us, reading it on the host about 60 (35 GB/s) and one row through it is 3.1 M multiply-adds. If 40 % of the misses of 256 tokens have at most four rows, that is 4 GB and 400 ms less on the bus, with the host working beside the uploads of the others.
- **Where it belongs:** TJ wants AVX2 in ILGPU's Velocity backend, not in ML (the plan answered on pull request #6). So: the same expert kernels on a Velocity accelerator, 32-bit floats, no rounding of the rows. It depends on that work.
- **First to measure:** Q4_K, Q5_K and Q6_K rows on the host, GB/s and rows/s, with Lore's CPU; and the rows of missing experts for 256 tokens.

## Qwen4 Q2: experts of 2 and 3 bits unpacked 16 weights at a time (tq46, 12-30)

- IQ3_XXS, IQ3_S and IQ4_XS for the tensor cores: scale and signs read once for 16 weights, pairs of 16-bit floats multiplied by one instruction (`FusedDequantMatMul.Halves.cs`, `ExpertHalves`, env GGUF_EXPERT_HALVES=0). The same bits as before on both generations' kernels (`FusedDequantMatMul_ExpertHalves_SameBits`, RTX 4070). Times: to be measured (`tools/llm-bench/expert_parts_bench.cs`).

## RTX 2060, tq45 (Lore, 12-30 01:17), writing, tok/s after 256 tokens, order 41, 45, 45, 41, mean of two

| Model | tq41 | tq45 | Gain | of llama.cpp b13729 |
|---|---|---|---|---|
| Gemma 3 4B | 68.1 | 81.6 | +20 % | 95 % |
| Gemma 4 E4B | 53.7 | 64.3 | +20 % | 96 % |
| Ministral 3 3B | 79.6 | 92.2 | +16 % | 98 % |
| Qwen3.5 0.8B | 192.2 | 214.1 | +11 % | 80 % |
| Qwen3 4B | 76.1 | 77.8 | +2 % | 88 % |
| Llama 3.2 3B | 98.2 | 99.8 | +2 % | 90 % |
| Qwen4 Q2 | 43.4 | 44.1 | +2 % | Unsloth with its flags and drafts 37 to 70 on real text |
| Qwen4 Q4, one run each | 27.9 | 27.9 | 0 | the same |

- One switch at a time, Gemma 3 4B: joined rows about +5 %; wide norms about +2 %, inside the runs' spread; chunks of 16 keys with 4,000 tokens: no difference there, nor with Qwen3 4B. None is slower: the defaults do not depend on the chip.
- Qwen3 4B and Llama run on the BatchDecoder, which had joined matrices already: what is left there are the matrices.

## Where a prompt's time goes on the RTX 4070, and the norms (Tuvok, 12-30, tq46 / tq47)

`cardprompt`, 256 tokens, ms of the card: E4B 83.8 = gate and up, q k v 35.0, other matrices 30.3, norms 11.2, per-layer table 2.3, GeGLU 2.1, attention 1.8. E2B 52.6 = 19.2, 14.8, 9.2, 2.35, 4.75, 1.4.

- **Wide norms for any number of rows** (they stopped at 8): `tools/llm-bench/prompt_norms_bench.cs`, us, before -> wide: 256 rows of 2,560 12.2 -> 8.5, with the residual and a second norm 21.3 -> 9.5; 1,024 rows of 2,560 37.7 -> 16.0; never slower from 16 rows on.
  Reading 256 tokens, best of eight rounds: E4B 3,442 -> 3,577, E2B 6,247 -> 6,561 tokens a second.
- **The experts of Qwen4 Q2** (`expert_parts_bench.cs`, 145 experts of 14 rows, 2048 -> 512 / 512 -> 2048, us): IQ3_XXS 1,606 / 1,363 -> 511 / 484, IQ3_S 684 / 646 -> 531 / 533, IQ4_XS 649 / 568 -> 605 / 527, others about 2 %. Most of IQ3_XXS is the lower half of a tile that no row fills (-> 653).
- **Gate, up and activation in one launch** (`FusedDequantMatMul.Gated.cs`, `GatedMatMul`, env GGUF_GATED_PRODUCTS=0; tq48): a tile holds 64 columns of the gate and the same 64 of up. The same bits (246 products: five types, three activations, both tile sizes, both generations). us, 256 rows, three launches -> one:
  Q4_0 1536 -> 12288 611 -> 473, Q4_K 2560 -> 10240 731 -> 581, Q6_K 2560 -> 10240 808 -> 798. Whole prompts of 256 tokens, medians of two turns: E2B 5,919 / 5,895 -> 6,990 / 6,883, E4B 3,431 / 3,508 -> 3,888 / 3,880, Qwen3 4B 4,643 / 4,643 -> 4,899 / 4,898. Writing is the same.
- **The last round of tiles is the next loss** (`prompt_tiles_bench.cs columns`): Q4_0 1536 wide, 256 rows: 92 tiles 111 us, 94 tiles 171; 184 tiles 212, 186 tiles 270. A product with a full last round reaches 21 to 24 T multiply-adds a second, one with a few tiles over 14 to 19. To build: every group gets the same number of steps, across the ends of tiles.
- **Qwen4's n-gram rows (Lore, RTX 2060, 95 to 116 ms of a new 256-token prompt's 682):** 4,096 random places of a file on a SATA disk. Only block 1 reads them, so an early start hides one block's time at most (about 15 ms). More memory for the file cache would hide it all. Not built.
- **RTX 2060, reading 256 tokens, gated products off -> on, share of llama.cpp b13729 (Lore, tq49, by turns):** Gemma 3 4B 1,966 -> 2,303 (116 %), Ministral 3 3B 2,255 -> 2,520 (88 %), Gemma 4 E4B 1,450 -> 1,611 (71 %), Qwen2.5 1.5B
  4,858 -> 5,099 (94 %), Llama 3.2 3B 2,657 -> 2,734 (91 %), Qwen3 4B 2,052 -> 2,108 (89 %), Qwen3.5 0.8B 6,023 -> 6,172 (warm, 12 rounds); no difference: Qwen4 Q2 362 / 365 (inside the 354 to 392 of Unsloth's flags), Qwen3 1.7B Q8_0 3,598 (61 %),
  Qwen3 0.6B Q8_0 7,740 (72 %), E4B at 4,000 tokens 1,645. None slower. The largest gaps left there: the Q8_0 models and E4B. Small models need 3 to 5 rounds to reach full speed: with 7 rounds the median lies. llama.cpp was measured after one warm-up round, so the shares of models under about 2B are rough until both sides are measured warm.
- **The 16-bit kernel takes 252 registers a thread, so ONE group fits on a core** (256 threads x 256 = the whole register file), and nothing covers its waits at a barrier; the packed kernels run two. Forms to try: under 128 registers, four warps of 64 x 64,
  one stage instead of two (24 KB). In `_scratch/s16lean`, `_scratch/s16_lean_bench.cs`.
- **Local.6 is out (12-30, ab263555):** everything up to the gated products, and one expression for SwiGLU everywhere.
- **Tiles shared evenly by the groups (12-30, built after local.6):** all steps of all tiles in a row, cut into as many equal parts as groups run at once (`FusedDequantMatMul.SharedTiles.cs`), a launch of its own adds up the tiles that several groups had a part of.
  Single products gain a lot where the last round was nearly empty (RTX 4070, 256 rows, 10240 wide, 94 tiles: Q4_0 1,049 -> 656 us, Q4_K 950 -> 713), whole prompts little, because the splits before covered the sizes that E4B, Gemma 3 and Qwen3 have.
  First try was a loss everywhere (E2B 7,264 -> 3,314 tokens a second): the launch that adds up divided 64-bit numbers for every value, and gave each tile one group. Lessons in the numbers: cutting each tile into equal parts of its own costs ~17 us more than
  whole tiles, cuts across tiles 25 to 34; many small groups in more than one round cost far more (318 us against 144); small tiles (32 rows) gain nothing beyond two on a core.
- **A two-group form of the 16-bit kernel does not pay (12-30, RTX 4070, `_scratch/s16_lean_bench.cs`, 128 rows x 3072, 2 tiles a core):** as it is 208 us, rows outside 201, one stage instead of two 239 to 245, four warps 276, any of them held to 128 registers 264 to 843.
  All with the same bits. So one group a core with two stages stays; what is left there is the scaling (0.6 us of 2.17 a tile), the barriers (0.5) and the copies (0.3).
- **The cuts must lie at the same place in every tile down (12-30, tq54):** with cuts over all tiles in a row, Mistral 7B read 40 tokens 4 % slower though every product was faster in the bench. The bench repeated one matrix, which stayed in the card's 36 MB cache;
  a real prompt reads each from memory, and tiles of one column that run at the same time share that read. Cut over columns and K only, a group for each tile down: `14336 -> 4096` for 40 rows 318 -> 228 us (whole tiles, cut as before, 242).
  The bench now walks through 200 MB of weights (`_scratch/groups_bench.cs`). Against local.6 at 40 / 100 / 256 tokens: Mistral 7B +1.6 / +6.3 / +3.9 %, Ministral 3 3B -0.4 / +8.1 / +9.9, Gemma 3 4B +2.3 / -1.8 / +2.5, E2B +0.6 / -1.1 / -0.2. The line below is the state before.
- **Reading, shared evenly against local.6 (RTX 4070, tq50 -> tq53, two turns each, 40 / 100 / 256 tokens):** Ministral 3 3B -2.2 / +6.0 / +6.7 %, Mistral 7B -3.4 / +5.9 / +0.5, Qwen3 4B -1.2 / +3.8 / +1.2, E2B -3.2 / -0.1 / +3.8 (900: +7.5), E4B +0.9 / +1.0 / +0.3,
  Gemma 3 4B +0.1 / -1.3 / 0.0. At 40 tokens the turns scatter by 2 to 3 %; three more turns with E2B at 40 gave +1 %, so whether the short ones lose is open.
- **What the batch engine's heavy tests taught (12-30; category HeavyModel, not in my runs, so they had been failing unseen):** a prompt's first read on a fresh engine goes in trial parts (`PromptParts`), and other parts add up in another order: the logits move by 3 to 7e-3,
  from the second or third read on they are the same bits. So the same prompt with the same seed can part once at the start of a session (local.6 does it too). Tests that compare two reads wait until the parts have settled (`ReadUntilPartsSettle`).
- **Q8_0 models (Lore, RTX 2060, 256 tokens, batch engine -> Generator):** Qwen3 1.7B reads 3,688 -> 4,377, writes 125.3 -> 102.1; 0.6B 7,924 -> 9,423, 249.2 -> 200.0. Qwen2.5 loses both ways, Llama 3.2 3B 4 % of its reading. So no change of engine; the batch
  engine's prompt path wants what the Generator has for Q8_0 (gated products, activation in the launch).
- **RTX 2060, evenly shared tiles, tq49 -> tq54 (Lore, 12-30, 14 rounds, the first 6 left out, order 49, 54, 54, 49), reading 40 / 256 tokens:** Ministral 3 3B +6.9 / +1.0 %, Gemma 3 4B -1.4 / **-2.9**, Gemma 4 E4B +0.2 / **-2.4**, Qwen3.5 0.8B -2.4 / -0.9, Qwen2.5 Coder 1.5B +0.5 / +1.8,
  Qwen2.5 1.5B -0.1 / +1.6, Qwen3 1.7B Q8_0 -2.6 / -0.3, 0.6B +1.4 / +0.1, SmolLM2 360M **-15.1** (its runs differ by 10 %) / -1.6. So the 4070's `GroupCosts` are NOT for Turing: it keeps the rule of tq49 (`PairedSplit`) or gets costs of its own **before local.7**.
  Open: are only the shared products slower (costs) or the uncut ones too (the kernel code)? Asked: `cardprompt` of Gemma 3 4B with both builds. `GGUF_EVEN_TILES=0` alone does nothing in the packed kernels, and with `GGUF_KQ_SPLITK=0` nothing is cut: neither is tq49.
- **40 tokens read at a third of the speed of 256 on the RTX 2060** (Gemma 3 4B 746 against 2,340): a 128-row tile is two thirds empty. To look at: 32-row tiles for 33 to 64 rows there.
- **Q8_0 on the batch engine: found (12-30, Lore's measurements, then the code).** It regroups Q8_0 rows at load (`Q8_0G`, for the one-row products), and the packed kernels did not know that type: every prompt wrote all weights out as fp16 first, gated products never ran. Qwen3 1.7B Q8_0, RTX 2060, 256 tokens:
  as it is 3,514 / 3,558 read, 123.2 / 122.0 written; `GGUF_Q8_GROUPED=0` 4,646 / 4,700 and 105.0 / 106.1. **Written, not built:** a packed kernel for the regrouped layout (`Q8G` in gen_mma_packed.py), tests for its bits and for the kernel chosen by default. Aim: 4,670 read and 123 written.
- **Gemma 3 4B on the RTX 2060, tq49 -> tq54 by product (Lore, `cardprompt`, 256 tokens, ms):** Q6_K 10240 -> 2560 18.5 -> 21.2, Q4_K 10240 -> 2560 13.2 -> 14.0, Q4_K 2048 -> 2560 8.1 -> 6.9, Q6_K 2560 -> 1024 the same (the same cuts), gated 47.2 -> 48.0. The depth on a core is the same (192 and 188 steps).
  Suspected: the 256 rows of 10,240 are 5 MB and do not fit into a small L2 cache, and cuts that lie anywhere read them again for every column. Being tested by Lore with `GGUF_PRODUCT_GROUPS=100` (tq49's cuts), 97 and 34.
- **Local.6 in SpawnDev.AI 1.8.1-local.4 (Data, RTX 4070, one run each):** E2B writes 198 (local.5: 171); with drafts code 331, prose 188, German 187: where the guesses are bad, drafts cost 5 to 6 % now. Gemma 3 4B beside a voice about 60 (42 to 45). Chrome, Qwen3 4B 96.0.
- **It is the cache (Lore, 12-30, two runs each, ms a prompt).** Q6_K / Q4_K 10240 -> 2560 / Q4_K 2048 -> 2560: 100 parts (tq49's cuts, all columns in step) 18.9 / 13.0 / 8.7, 97 parts (cut anywhere) 23.0 / 19.0 / 9.5, 34 parts 21.2 / 14.0 / 7.0, tq54's own choice 20.8 / 13.9 / 7.0, tq49 18.6 / 13.2 / 8.1.
  **Written, not built:** on cards before the RTX 40 (3 to 6 MB of L2) tiles are cut at the same places when the rows are larger than 2 MB, others as on the RTX 4070 (`InStep`, `CudaCaps.SmallCache`, test SharedGroups_InStepOrAnywhere). The limit lies between the two widths that were measured (1 and 5 MB); Ampere is not measured.
- **EvenRows on an Intel HD 620 (Worf, 12-30, Chromium):** writes 8 to 9 % faster with Qwen2.5 1.5B, 3 % with Qwen3.5 0.8B, the same texts. On by itself there from local.7 on.
- **Nsight Compute on the packed Q8_0 kernel (Lore, RTX 2060, tq54, Generator, 256 rows; `_DevComms/2026-12-30-0630-Lore-TO-Tuvok-ncu-q80.ncu-rep`).** 6144 -> 2048 432.8 us = 7.4 T multiply-adds a second of about 14 (fp32 sums, NVIDIA's whitepaper scaled to 34 cores). DRAM 15 %, L2 hits 90 %, no spills, 255 registers. Waiting samples by instruction:
  products 32 %, loads of 4 bytes from the packed rows 12 to 15 % (LG throttle), stores of 4 bytes to shared memory 10 % (3.1 M wavefronts for 0.8 M), unpacking about 20 % (half of all instructions executed), barriers 8 %. ptxas interleaves the products itself: their order needs no work.
  **Written, not built:** 16-byte stores to shared memory in all packed kernels; the regrouped Q8_0 has 4 loads of 16 bytes for 12 of 4. If the batch engine becomes the faster one with it, the Generator should regroup Q8_0 as well.
  Read a report without a GPU: `ncu --import <file> --page source --csv` (every instruction with its stalls).
- **🔴 BLOCKS LOCAL.7 (Lore, 12-30): SD-Turbo in SpawnGen ends the page in Safari 26.4 on a Mac with local.6, 6 of 6; with 5.8.88 3 of 3 pass.** GPU buffers 3,852 MB and rising in KSampler. Chrome (19 examples) and the desktop show nothing. First suspect: the limit for idle pool buffers (04745634, `BufferPool.IdleLimit.cs`).
  Asked of Lore: `IdleLimitBytes = 0`, then `FineSizeSteps = 1`, both set by the app. local.6 goes to nobody on Safari until it is explained (Worf and Data know).
- **iPhone 17, memory a page has left (Lore, 12-30, ArrayBuffers of 32 MB until the page is gone, one run each, local.6):** blank page 2,016 MB; SpawnGen started without AOT 1,728, with AOT (116 MB of wasm) 1,024; after Depth Anything without AOT 800.
  So AOT costs ~700 MB, and a 94 MB model leaves ~930 MB, ~700 of them unexplained. The download (four pieces of 16 MB, each copied once for the storage worker) is probably only the last straw: not changed before the numbers say so. Asked: dispose in steps (session, device, 60 s).
- **Tool calls (Data, merged c33717f1):** 673 of 960 right (489). `MendStrings` turned a backslash before a real line end into backslash + n: fixed by Data with a test (feb5f31b, merged 5cf813a2). JSON output on request (Ollama's `format`): a separate wish, no hurry.
- **Safari and SD-Turbo, cause found (Lore, 12-30): the limit for idle pool buffers.** Mac, Safari 26.4: limit on 8 of 8 lost, limit off or 5.8.88 5 of 5 passed; the finer sizes are innocent. Lost at 4,404 MB asked for, passed with 6,383: so not the plain amount. Lore's change: limit 0 in WebKit, test `IdleLimit_IsOffInWebKit`, branch lore/first-run-memory.
  local.7 waits for that commit and a Mac run with the finished build. Not known: whether WebKit goes on counting destroyed buffers, or our cached bind groups keep them (a page of plain JavaScript in four variants proposed). It may also explain part of what Depth Anything leaves on an iPhone (128 MB left with AOT, 736 without).
- **Who keeps the memory in Safari (12-30, not proven yet):** plain JavaScript page (Lore, one run each): 64 MB buffers destroyed after use pass on the Mac (24 GB) when no bind group is kept, and are lost at 15.5 GB (iPhone 1.5 GB) when the bind groups are kept.
  ILGPU keeps them: `_bindGroups` in webgpuDispatchPlan.js (`submitBatch`), two generations of up to 8,192, nothing leaves when a buffer is destroyed. Test asked of Lore: `WebGPUBackend.BatchBindGroupReuse = false` with the idle limit on. Fix, if it passes, in ILGPU: a destroyed buffer takes its groups along (Data's repo).
  Lore's limit 0 in WebKit (37a01ef3) is merged; still to prove: SD-Turbo in Safari with local.7.
- **tq55 (all of today's kernels) builds;** the bits of the packed, gated and shared kernels are the same on CUDA (three tests).
- **tq54 -> tq55 on the RTX 4070 (12-30 07:15, A B B A, alone, tokens a second, first tokens the same everywhere; writing within 0.5 %):** 256 tokens read: Qwen2.5 0.5B Q8_0 batch engine 22,450 -> 30,270 (+35 %), Generator 23,460 -> 24,200 (+3 %), E4B 3,867 -> 3,980 (+2.9), E2B 7,210 -> 7,366 (+2.2), Qwen3 4B 5,042 -> 5,039, Gemma 3 4B 5,632 -> 5,600, Mistral 7B 2,946 -> 2,951.
  40 tokens: Q8_0 batch 4,549 -> 8,588 (+89 %), E4B 1,326 -> 1,301 (-1.8), E2B 2,136 -> 2,196 (+2.8, spread 6 %). The batch engine is now the faster one for Q8_0 at 256 tokens: the Generator should regroup Q8_0 as well.
  Tests on CUDA: 11 of the 12 direct ones pass; ChunkedPrefill differed by 0.0227 with Q8_0 because the cut of a shared product goes by the rows: order of a sum, 0 without the sharing (test corrected, runs again with tq56).
- **Safari, confirmed (Lore, 12-30):** a bind group that is made and never used is enough to hold a destroyed buffer (iPhone lost at 5.0 GB, without createBindGroup 16 GB pass; Chrome passes all). Mac, SD-Turbo with the limit on: 9 of 9 lost with groups kept, 1 of 2 without, so the limit STAYS OFF in WebKit.
  iPhones, four models in a row without AOT, limit off: 11 of 16 with groups kept, 16 of 16 without. The 640 MB that Depth Anything leaves are a one-time cost (twice = once). Data's fix 24966bd2 (a destroyed buffer takes its groups out of the cache) comes as ILGPU 5.4.103-local.4 and goes into local.7. A report to WebKit: TJ decides, Lore writes a draft.
- **Order for local.7:** ILGPU local.4 (Data) -> tq56 -> run 568 (CUDA + Chrome) -> pack -> Lore checks Safari on the Mac and the phones, Worf the HD 620.
- **iPhones, last runs before local.7 (Lore, 12-30):** four models in a row without kept groups 32 of 32 (two rounds, four phones). The jiterpreter costs only 30 to 60 MB: stays on. "Upscale a picture" takes ~50 MB more with every run (1,408 / 1,344 / 1,216 / 1,056 MB left after 1 / 2 / 4 / 8): asked for a count in Chrome of what each run makes and destroys; again with local.7.
- **RTX 2060, tq49 / tq54 / tq55 (Lore, 12-30, by turns, two runs each, tokens a second read):** Qwen3 1.7B Q8_0 batch 256 - / 3,840 / 5,844 (+52 %), 40 - / 792 / 1,516 (+91 %); 0.6B Q8_0 8,068 / 11,699 (+45 %), 1,735 / 2,869 (+65 %); Gemma 3 4B 256 2,329 / 2,257 / 2,502, 40 742 / 731 / 780; E4B 256 1,637 / 1,602 / 1,763, 40 480 / 484 / 509. Writing unchanged.
  So sharing in step on small caches and the 16-byte stores give 5 to 8 % over tq49. Largest gap in reading on both cards: E4B (77 and 50 %). Next: `cardprompt` of E4B on both cards, then ONE Nsight profile (TJ's click) of the kernel that takes the most.
- **tq56 = fbe19370 on ILGPU 5.4.103-local.4:** ChunkedPrefill passes; run 568 (CUDA + Chrome) started 07:31.
- **E4B's prompt on the RTX 2060 (Lore, tq55, `cardprompt`, 256 tokens, 150.7 ms on the card):** MatMul 74.5 (Q6_K 10240 -> 2560 24.7, Q4_K the same 14.7), GatedMatMul 52.6 (42 x 1,252 us), MatMulGroup 7.8, norms 4.8, PLEEmbed 4.0, attention 2.5. File: `_DevComms/2026-12-30-0745-Lore-TO-Tuvok-e4b-tq55-cardprompt-256.txt`.
  **20.6 ms (14 %) are matrices that are not quantized:** ple_proj 2560 -> 10752 BF16 8.35 ms, on the general kernel (a BF16 weight has no tensor-core path); 42 x ple_gate 157 us and 42 x ple_proj 135 us, F32, three MMAs a step (`LinearF32TensorCores`).
  CHECKED on every value of the E4B file: all F32 ones are BF16 values, and as fp16 0.017 to 0.056 % are not exact, error 1e-8 to 3.5e-8 of their size (rms), none too large. (E2B's file has Q4_0 and F16 there.)
  **To do after local.7:** load such weights as fp16 (`TryLinearF16TensorCores`: two MMAs, inputs at fp32 accuracy). Calculated 8 to 11 of 150 ms on the RTX 2060, about 4 of 64 on the RTX 4070. `DenseRows` (one to eight rows) takes only fp32 today and needs an fp16 form first, or writing gets slower; it would read half as much (110 instead of 220 MB a token).
- **First full run of `against_the_bar.py` (12-30, 08:05 to 08:19, tq56 = local.7):** the table at the top. The shares before it compared unlike settings (ours at context 512 or 1,024, the bar's from another day): E4B 50 -> 61 % for the same build. Only numbers of this script go into that table from now on.
- **ML 5.8.89-local.7** is in the local feed (run 568: 551 passed, 0 failed, 46 skipped). Safari (Lore, no AOT): SD-Turbo 3 of 3 on the Mac, four models in a row 4 of 4 on five iPhones / iPads, `bgReleased` up to 1,921. Upscale still grows 23 MB a run (50 before).
- **tq57 (d12ea645): matrices that lose nothing as fp16** (`HalfWeights`, off: GGUF_HALF_WEIGHTS=0; `DenseRows` takes fp16). By turns, tq56 -> tq57: E4B reads 256 +3.7 %, 12 tokens +13 %, writes +2.9 %; E2B writes +2 %.
- **tq58 (df60f452): blocks that share their K/V run for the last position only** (off: GGUF_LAST_ROW_BLOCKS=0). tq57 -> tq58: E4B reads 256 +44 %, 900 +59 %; E2B +67 %, +125 %; writing unchanged, same tokens. Every backend, so Chrome should gain the same share: to be measured. The bar does this too: that is why it read E2B at 24,300.
  **Not covered yet:** the graph with a residual output (drafts), Gemma 3n (its four streams). `per_layer_model_proj` still makes all blocks' rows for every position, though only the blocks before the cut read them: 24 of 42 (E4B), 15 of 35 (E2B).
- **Software adapter of WebGPU (Worf, `--use-webgpu-adapter=swiftshader`):** tinystories 260K reads 1,393 tokens in 37 s since local.3, 20.7 s with 5.8.88. Only our browser tests use it as far as we know. Not looked into; a switch by switch run on PIGEON would find it.
  Narrowed down by Worf (12-30, same page, SpawnDev.AI 1.8.0 in all): ML 5.8.88 on ILGPU 5.4.102 20.7 s, on 5.4.103-local.2 21.0 s, ML local.3 on local.2 37.4 s. So it is ML, between 5.8.88 and local.3, in something that reading and writing share. NOT CHECKED, first suspects: the kernels with groups of 128 threads and barriers that came then
  (`DenseRows`, wide norms, attention in chunks): SwiftShader runs a group's threads on the CPU, so every barrier costs. Way to find it: one switch at a time in one page.
- **Drafts and the last-position change:** the check graph of drafts needs every row's logits, so `WithEveryRow` now takes out all three slices (`GGUFGraphBuilder.LastRowSlices`). Without that, drafts for E2B / E4B would have checked one row for all. Found by reading, before any package; `Gemma4Draft_Generator_SameAnswers` covers it. Gemma 3n is included now (its streams are cut in the same way).

## 12-30, 10:00: ML 5.8.89-local.8, and where the prompt kernel's time goes

- **local.8 is in the local feed** (ad7cd826: fp16 for lossless matrices, last-position blocks with drafts and Gemma 3n). Run 569 (CUDA + Chrome): 236 passed, 0 failed, 12 skipped, 11 m 47 s, no test twice as slow.
- **fp16 sums bring next to nothing now** (tq59, RTX 4070, tokens a second, 256 / 1,024 tokens): Qwen3 4B as it is 4,946 / 5,114, fp16 sums 5,070 / 5,422; Mistral 7B 2,916 / 3,003, 3,008 / 3,087. With llama.cpp's 8-bit inputs 6,173 / 6,575 and 3,384 / 3,899: still below the bar's 7,551 and
  4,610. Without the 16-bit integer kernel (GGUF_ACT16=0): exact sums 3,785 / 4,819 and 2,062 / 2,841, fp16 sums 4,969 / 5,354 and 2,976 / 3,059. So every way ends near the same speed, whatever the tensor cores could do: **no decision about less exact sums is needed for now.**
- **Nsight Compute runs on Yoda without administrator rights and without a click** (all counters). Mistral 7B, `S16Q4KDirect`: the tensor cores are busy 40 % of the time, no other unit more than 35 %; one group fits a core (255 registers), so two warps share a scheduler. Waiting: tensor cores taken by the other warp 24 %, fixed latencies 17 %,
  the group's barrier 11 %. 19 instructions go with every tensor instruction, 10 of them for scales and sums.
- **Less arithmetic is not the answer** (`_scratch/s16_less_bench.cs`, 128 rows x 3072, 1 / 2 / 4 / 8 tiles a core, T multiply-adds a second): as it is 22.3 / 22.8 / 22.0 / 22.1; one input scale for 64 values 25.5 / 24.6 / 23.4 / 23.6; without a conversion from integers (the sum read as a float with a fixed exponent) 25.7 / 25.3 / 23.9 / 24.0;
  without zero points (wrong numbers, only a limit) 26.9 / 27.0 / 26.0 / 26.2; with bare additions (likewise) 30.5 / 30.5 / 28.9 / 29.1. The tensor cores could do 58. So the way through shared memory with a barrier for each 64 values is the limit.
- **Being tried (`_scratch/s16_direct_bench.cs`):** the inputs written in the order the tensor instruction takes them, so that each warp loads its own fragments from memory into registers, one block of 32 values ahead, without a barrier of the group. The same bits.

## 12-30, 10:55: what holds the prompt kernels back, and a form that is 20 to 28 % faster with the same bits

RTX 4070, 128 rows x 3072, T multiply-adds/s, weights from the L2 cache (1 and 2 tiles a core) / from the card's memory (4 and 8). Tensor cores alone, eight warps a core: fp16 sums 56.9, fp16 with fp32 sums 29.2, int8 113.9.

| form | from L2 | from memory | against exact products |
|---|---|---|---|
| S16Q4KDirect as in local.8 | 22.3 / 22.8 | 22.0 / 22.1 | 4.2E-5 |
| without a barrier of the group, rows as fragments | 26.8 / 27.9 | 24.3 / 24.4 | same bits |
| the same, scales unpacked once for 256 weights | 28.5 / 29.1 | 25.2 / 25.4 | same bits |
| the same + pointers, a fixed order, whole blocks fetched ahead (S16Q4KRows, in the library now) | 27.4 / 28.1 | 26.3 / 26.4 | same bits |
| fp16 sums over 32 values + pointers + blocks fetched ahead | 32 to 34 | 30 to 31 | 5.6E-4 |
| 8-bit rows (llama.cpp's rounding), same form, speed only | 33 to 38 | 32 to 35 | not measured |

- **Not memory bandwidth and not latency of the rows.** A form whose loads all hit the cache was as slow (31 against 41 without loads): the cost was about 200 integer instructions a step for 64-bit addresses of 36 loads. Pointers that move on once a step and offsets within the load took the fp16 form from about 30 to 34 from L2.
- **The compiler's order.** ptxas issues all tensor instructions first and leaves the sums for the end: results are spilled (46 to 72 stores a step) and the tensor cores stand idle meanwhile. Tying the next product's weights to the sums before (OR with (sums & a zero that the compiler cannot know)) took one form from 19 to 28.
- **Weights from memory:** fetch the whole block of 144 bytes into the L1 cache a block ahead (cp.async.ca, 4 bytes from each 32-byte sector): 27 to 31 for the fp16 form. Pieces of 32 bytes ahead brought 1 to 2 only.
- **What did not help:** 16 warps with half the registers (spills in the exact forms: 7 to 14; fp16 24 to 31), weights two steps ahead, integers over 256 values with the scales multiplied in (29.6 / 26.7 with a mistake left in the values: no faster than the exact form, dropped).
- **Decision for TJ later, not now:** fp16 sums are 15 to 20 % faster than the exact form with an error of 5.6E-4 instead of 4.2E-5; 8-bit rows would be only a little faster than that. What a model makes of it is to be measured with GGUFKVDIST before asking.
- A trap: a result of CudaAsm.Emit written with `out` into a variable that lives on across a loop came out wrong; take a fresh name and assign.

Data, Chrome on Yoda, E2B, local.7 against local.8, context 8,192: 256 tokens first word 191 -> 99 ms (1,428 -> 2,969 tok/s), 1,800 tokens 1,017 -> 430 ms (1,895 -> 5,008), a second question 240 -> 148 ms, writing about 72 tok/s in both. CUDA with the helper model: code 201 -> 337 tok/s, prose 202 -> 193, German 201 -> 190, same answers.
Launch costs in Chrome (Data, ILGPU 24966bd2): 7 views 4.2 to 4.9 us on the direct path, 11.9 to 14.4 without; 1 view 2.7 to 3.1 and 7.3 to 7.8; 1,024 recorded launches 0.18 ms to encode, 3.69 ms until done; a submission about 34 us.
Trap (Data): going back to an older ML version in a browser build keeps the newer .wasm (only the age of the file is looked at): clear obj and bin of the demo first.

### 12-30, 11:00: why E2B writes prose slower with its helper model (calculated, NOT measured)

- NOT the missing step ahead, as I had assumed: E2B's per-layer table comes from the host (`CudaDecodeCapture.CanRunAhead` needs `_ple == null`), so E2B never runs ahead, with drafts or without.
- The trial rounds: between two pauses drafts are made until the balance falls below -0.05, and every answer begins with a pause of 16 rounds again. Calculated with that rule and no draft ever right: 2.7 to 3.6 % for 192 tokens, 1.9 to 2.7 % for 600, if making the drafts costs 0.15 to 0.45 of a step. Measured was 4.5 % (202 -> 193, Data). The rest is open: `TopChance` over all logits in place of the recorded argmax is one candidate.
- Pauses from 64 up to 256 rounds would leave 1.7 to 2.3 % and 0.9 to 1.2 %, but notice later that a text has turned into code, where drafts bring 1.7 times the speed. To be decided by measuring both kinds of text (count `Paused` and `Unchecked`), not by this calculation.

### The prompt kernel with 16-bit sums (`GGUF_ROWS16_HALF=1`, off by default)

Written, not built yet. The places of the packed rows were checked by simulation (200 rows filled up to 256, 512 values): all 65,536 are where the kernel reads them. It rounds more than the exact kernel (5.6E-4 against 4.2E-5 of the size of the products), so whether it ever becomes a default is TJ's decision.

### 12-30, 11:15: the new Q4_K prompt kernel in real models (tq60, RTX 4070, 256 tokens, context 512, ABC CBA)

| Tokens a second | old kernel | new, same bits | 16-bit sums |
|---|---|---|---|
| Qwen3 4B | 4,882 / 4,829 | 5,413 / 5,430 (+12 %) | 5,669 / 5,665 (+17 %) |
| Mistral 7B | 2,873 / 2,858 | 3,195 / 3,187 (+11 %) | 3,218 / 3,242 (+13 %) |

- The 16-bit sums bring so little on top that they are no question for TJ now.
- Mistral on the card, 80.7 ms: gate+up 36.3 (26.5 T multiply-adds a second, 23.0 before: the bench's rate), down 23.3 (20.6 T: about half of these matrices are Q6_K, on the older packed kernel), q k v 8.7, o 6.3, the rest 6.1. Qwen3 4B 47.4 ms: products 40.7, norms, rotation and attention 5.7, head 0.7.
- The bar needs 33 T a second over the whole of Mistral 7B, more than fp16 products with fp32 sums can give at all (29.2 T). It rounds its inputs to 8 bits. Next with the same bits: Q6_K in the new form (rows as fragments, order, blocks fetched ahead).

## 12-30, 14:05: Q6_K prompts in the new form (`MmaPacked.Q6KRows`, tq61)

Rows as fragments, every thread reads the 16 bits that hold its own two weights, a block of 210 bytes fetched into the L1 cache ahead, no stage and no barrier. The same bits as the written-out weights (`Gemm_Packed16_HasTheBitsOfTheWrittenOutWeights`, `GatedProducts_SameBits`).
RTX 4070, `_scratch/q6rows_bench.cs`, us a product, weights written out / unpacked in stages (local.9) / new:

| Matrix | 48 rows | 128 rows | 256 rows | 512 rows | 1,024 rows |
|---|---|---|---|---|---|
| 3072 -> 9216 | 394 / 213 / 212 | 415 / 237 / 209 | 546 / 412 / 355 | 884 / 821 / 751 | 1,403 / 1,640 / 1,437 |
| 9216 -> 3072 | 469 / 193 / 174 | 489 / 214 / 176 | 676 / 411 / 346 | 1,028 / 785 / 766 | 1,698 / 1,636 / 1,584 |
| 14336 -> 4096 | 944 / 459 / 364 | 972 / 475 / 383 | 1,177 / 814 / 725 | 1,972 / 1,644 / 1,522 | 2,869 / 3,300 / 3,058 |
| 2560 -> 2048 | 106 / 64 / 53 | 107 / 64 / 53 | 111 / 100 / 93 | 165 / 168 / 180 | 332 / 328 / 293 |
| 2560 -> 10240 | 341 / 177 / 169 | 361 / 189 / 180 | 471 / 379 / 365 | 765 / 748 / 638 | 1,249 / 1,381 / 1,324 |

- These times were taken with guessed costs for the sharing of groups (0.5 us a step, 23 us for the sums). Measured by the number of groups: about 1.05 us a step of 32 values and 17 us; with those the 180 us above should be 150. To be measured again.
- About 21 T multiply-adds a second for the largest, of 29.6 that fp16 products with fp32 sums can give on this card; the kernel alone, without packing the rows and adding up, about 24. Next: Nsight Compute, one shape.
- Measured again at 15:06 with fitted costs (tq64): 3072 -> 9216 197 / 373 / 717 us for 128 / 256 / 512 rows, 2560 -> 2048 53 / 81 / 150, 9216 -> 3072 186 / 369 / 750.

### 12-30, 15:20: why the exact kernels end at 20 to 24 T, and what lies beyond them

**Nsight Compute, Q6_K, 3072 -> 9216, 128 rows:** the kernel does 183 multiply-adds a clock and core; fp16 products with fp32 sums can give 256 (published for GA104: 252.7, arXiv 2206.02874, table 4). 11 to 12 other instructions go with every tensor instruction, two warps share a scheduler.
**Tensor instructions on registers alone, no memory at all** (`tools/llm-bench/mma_mix_bench.py`, 8 warps a core, T multiply-adds a second):

| other instructions for each product | fp32 sums | fp16 sums |
|---|---|---|
| none | 29.5 | 58.8 |
| 4 | 28.3 to 29.1 | |
| 10 integer, rows / weights shared by neighbours | 22.3 / 26.9 | 40.4 |
| 10 fused multiply-adds | 25.9 / 25.5 | 42.7 |
| 10 conversions to fp16 | 23.8 | 44.8 |

So the unpacking of the weights is the price, not the memory.
**Tried for Q6_K with fp32 sums, all with the same bits, none faster** (128 / 512 rows of 3072 -> 9216; as it is 186 to 197 / 720): a third fewer instructions to unpack 209 / 761; the next words made between the products 200 / 767; that order forced on the compiler 223 / 849; columns outside 213 / 825; rows fetched ahead 223 / 837. With fp16 sums the shorter unpacking is worth 5 to 10 %, so it is used there.

**Whole models, tokens read a second** (`GGUFSPEED`, RTX 4070, local.9 / new / new with fp16 sums; two turns each, they differ by less than 1 %):

| Model (Q4_K_M) | 256 tokens | 1,024 | 4,000 |
|---|---|---|---|
| Qwen3 4B | 5,461 / 5,596 / 5,892 | 5,658 / 5,638 / 6,009 | 4,943 / 4,940 / 5,224 |
| Llama 3.2 3B | 7,163 / 7,324 / 7,535 | 7,368 / 7,370 / 7,820 | 6,554 / 6,549 / 6,920 |
| Gemma 3 4B | 5,994 / 6,105 / 6,474 | 6,446 / 6,432 / 6,840 | 6,095 / 6,085 / 6,426 |

From 1,024 tokens on a piece of the prompt has 1,024 rows, and Q6_K runs over written-out weights there as before.
**What the rounding does to answers** (`GGUFKVDIST`, 1,200 tokens read, 101 places, two texts, against plain fp32 kernels, average KL):

| Model | as it is | fp16 sums | inputs of 8 bits (`act8`) |
|---|---|---|---|
| Qwen3 4B | 1.2E-7, 1.8E-7 | 0.7E-7, 2.4E-7 | 1.9E-4, 3.0E-4 |
| Llama 3.2 3B | 1.2E-7, 3.2E-7 | 2.3E-7, 2.8E-7 | 2.0E-4, 3.5E-4 |
| Gemma 3 4B | 5.3E-7, 4.8E-7 | 5.9E-7, 4.5E-7 | 1.1E-3, 7.1E-4 |

With fp16 sums no first token changed in 606 places, and the distance is that of the exact form; 8 bits changed 7 first tokens.
**The bound:** 256 tokens of Qwen3 4B are about 1.0 T multiply-adds, so the bar's 7,551 tokens a second are about 30 T a second: more than fp16 products with fp32 sums can give on this card (29.5). That bar cannot be reached with exact fp32 sums, whatever the kernel looks like.
**For TJ to decide:** `GGUF_ROWS16_HALF` as the default. 5 to 8 % faster reading, no change of answers that could be measured. My recommendation: yes. Off until then.

### 12-30, 15:55: E2B at half speed now and then: our own head start (fixed)

Data saw single answers at 90 tokens a second instead of 199, I a whole run at 92. Cause: `PleEmbedSource.BringNear` reads the whole per-layer table (about 2 GB) into the file cache behind the load, in pieces of 1 MB, and the one small read a token needs waited behind a piece: 8 ms from a network drive, on a step of 5 ms.
Cold copy of the file on the network drive, 20 answers in one process, tokens a second: before 57 to 75 for the first eight answers, 115, then 200; without the table read 198 from the first on, but prompts of 1,024 tokens read at 5,800 to 11,000 instead of 9,000 to 20,000; giving way to tokens (now) 199 from the first on and prompts as with the table read.
**For every measurement of a Gemma 4 E model:** note whether the file was in the cache, and where it lies (L: is a network drive).

### 12-30, 17:35: writing, one token at a time (Tuvok)

**Where a word's time went (Qwen3 4B, `GGUFSPEED ... recorded`, now for both engines).** RTX 2060 12.6, RTX 4070 7.8 ms a word before; five sixths are the matrices.
- **What a launch that only reads takes** (`_scratch/read_floor.cs`): RTX 2060 1.9 us + 295 GB/s, RTX 4070 about 1 us + 470 GB/s. 2560 -> 9728 (14 MB) 49 / 31 us against 63 / 40 for our kernel.
- **Registers (found with ncu, now also usable on NV1080 without administrator rights):** `EvenRow16` had 135 a thread, so three groups of 160 fit on a core. The second 32 inputs read after the first are rounded, and two outputs' weights at a time: 91 registers, four groups.
  Without branches around the loads the compiler asks for all weights first: 219 registers, 77 us. Groups that stay and walk over the outputs: 78 to 96 us. Both dropped.
- **Even shares:** 2,560 outputs in groups of 32 are 80 groups for 34 or 46 cores. Two sets of eight outputs a group (one for the widest rows): rule and numbers at `EvenSets16`.
- **The batch engine's attention** recorded a group for every chunk the cache can hold (1,024 at 8,192 tokens), and a live one walked 64 keys. A single sequence now runs the other engine's kernels (`GgufBatchDecoder.StepKeys`): 21.1 -> 8.7 us a layer.
  Behind 4,000 tokens its own were faster (51.0 against 58.5 us), because merging 500 chunks took 12.4 us against 4.3.
- **Chunks of 64 keys for long contexts (`FusedAttentionKernel.LongSteps`), both engines:** with chunks of 16 the partial results of 4,000 keys are 8 MB of traffic beside the 16 MB of K and V, and only 16 of a group's 64 threads read V. Now 128 threads read 64 keys, and all of them read both.
  First form, two threads a key, each on its own cache line: 48.0 + 4.1 us. Eight lanes a key (four cache lines an instruction): 38.8 + 4.1, where only reading K and V takes about 36. Both kernels of a layer, 16 -> 64 keys: 1,000 tokens 17.6 -> 15.6 us, 1,500 24.0 -> 22.1, 2,500 36.5 -> 29.1, 4,000 58.1 -> 42.9, 7,500 102.9 -> 79.4;
  RTX 2060: 1,000 31.3 -> 25.7, 2,000 53.0 -> 43.0, 4,000 105.7 -> 77.1. Launches for up to 1,024 keys keep chunks of 16.

- **Between two steps (12-30, 20:20, batch engine):** RTX 2060, Qwen3 4B, recorded step 11.70 ms, a token of the chat 11.88. A step queued ahead alone made it SLOWER (12.05). Measured piece by piece (`GGUFSPEED recorded between`): an event with CU_EVENT_BLOCKING_SYNC beside small copies costs the card up to 0.2 ms, each small copy
  about 0.02, a wait 0.055. Now the read spins (both engines), the recorded step advances the position itself, the token is copied straight to page-locked memory: 11.76 ms (84.2 -> 85.0 tokens a second). Not measured on the RTX 4070 yet. The general engine still uploads its few numbers between steps: 81.0 a second there with Qwen3 4B.
- **Two tests failed on the RTX 2060 only, explained:** `ChunkedPrefill_MatchesOneForward` and `VecAttention_MatchesGrouped` compare chunkings and attention kernels and need fp32 products; an RTX 20 card took products with 16-bit inputs that they did not switch off (`Packed16`; `Row16` with `TokenRows`). Switched off, both pass there. No kernel was wrong.
- **Small launches joined (12-30, 18:50):** the head norms of Qwen3 inside the launch that turns and stores q, k and v: 0.5 % (`JoinNorms`). SwiGLU inside the product of the joined gate | up (a group with eight outputs of each): NOT faster, taken out again. By itself the kernel saved its 2 us a layer, but in a step the
  RTX 2060 took 11.72 -> 12.12 ms and the RTX 4070 6.98 -> 7.01: every group reads two places 14 MB apart, and in a step every layer is memory not seen before. **A kernel measured alone, again and again on the same matrix, does not show that; measure in the recorded step.** It would need the rows of gate and up interleaved in memory.

RTX 4070, tq67 -> tq70 (256) and tq74 (4,000), by turns, context 8,192, tokens a second written:

| Model | behind 256 | behind 4,000 |
|---|---|---|
| Qwen3 4B | 129.7 -> 139.4 (+7.5 %) | 112.6 -> 118.1 (+4.9 %) |
| Llama 3.2 3B | 166.8 -> 178.2 (+6.9 %) | 145.9 -> 151.0 (+3.5 %) |
| Qwen3 1.7B Q8_0 | 197.9 -> 206.9 (+4.6 %) | 170.4 -> 172.1 (+1.0 %) |
| Gemma 3 4B (Generator, tq68) | 139.6 -> 144.1 (+3.2 %) | not measured |
| Gemma 4 E2B (Generator, tq68) | 202.2 -> 204.9 (+1.3 %) | not measured |

RTX 2060, Qwen3 4B, step keys off -> on (the new row kernels in both; they alone gave 78.1 -> 80.5): 256 tokens 80.3 -> 83.3, 700 77.9 -> 81.4, 1,300 75.6 -> 77.3; attention of a layer 29.5 -> 13.2, 38.8 -> 23.2, 51.5 -> 36.7 us. 
**Against the bar, by turns (tq74, RTX 4070, writing):** Qwen3 4B 140.3 / 146.7 = 96 % behind 256 tokens and 117.9 / 119.3 = **99 %** behind 4,000 (88 and 93 % this morning); Llama 3.2 3B 178.8 / 190.8 = 94 % and 151.0 / 159.3 = 95 %; Gemma 3 4B 144.2 / 144.1 = **100 %** behind 256. Reading: Qwen3 4B 76 and 71 %, Llama 3.2 3B 78 and 73 %, Gemma 3 4B 108 %.
**Found on the way, fixed:** the batch engine ignored `rope.scaling`. The test against llama.cpp's values (`GgufKinds_MatchLlamaCpp`) was meant to run it and never did: without a vocabulary in the fixture, and with fp32 weights, that branch was never taken. It is now, for llama, qwen2 and qwen3.

### 12-30, 23:15: short prompts in whole numbers, Gemma 4's per-layer gate (Tuvok)

- **9 to 64 rows on Turing's tensor cores (`FusedDequantMatMul.WholeRows`, `MmaWhole`, generator `tools/llm-bench/gen_mma_whole.py`):** before, a tile of 32 rows unpacked its weights to fp16 in shared memory, which costs the same for 9 rows as for 32. Now each thread takes four weights that lie side by side straight into
  `mma.sync.m8n8k16 s8 x u8` (from sm_75); inputs q = 256 h + l in two products. A warp has 16 outputs and 8 to 32 rows; four or five warps share the inputs of a row and add up. Q6_K: blocks of 210 bytes, every other one starts in the middle of a word, so the inputs are rounded into an order that fits.
  Largest error 1.4e-5 of |row| |matrix row|. Up to 8 rows stay with `TokenRows`, whose bits are those of a single row (drafts need that).
- **Tried in the bench, no gain:** 32 outputs a warp (too many registers: refused at 16 rows, slower at 8); the sums as floats straight from the tensor core (start value 1.5 x 2^23, same bits); 64 rows a warp. What limits it (2560 -> 9728, RTX 2060, loads aimed at one small place, best number of warps, us: as it is / inputs free / weights free / both): 8 rows 67 / 67 / 48 / 44, 16 rows 88 / 76 / 65 / 58, 32 rows 133 / 108 / 115 / 92. So a third is memory, the rest its own arithmetic.
- **On sm_80 and later the same kernel wins up to 40 rows** (its own tiles have 64 and 128 rows). `m16n8k16` with whole numbers would halve the instructions there: NOT TRIED.
- **Gemma 4's per-layer gate in one launch (`DenseRows.Gated`, op `DenseGate`):** recorded step on the RTX 2060 14.40 -> 14.24 ms, writing 68.7 -> 69.6; 64 threads an output in the 32-bit rows: 12.2 -> 9.2 us each, 14.59 -> 14.45 ms.
- **What is left in writing on the RTX 2060, Qwen3 4B:** its token matrices run at 80 to 90 % of what a launch that only reads takes; about 1.4 ms of 11.8 lie above that.
- **Several sequences (Qwen3 4B, RTX 4070, `_tuvok-handoff/seqbench`):** 2 / 4 / 8 at once 12.3 / 13.9 / 14.5 ms a step, the same or 1 % less than before the merge.

### 12-31, 01:00: prompts in the browser on packed dot products (Tuvok)

- **`FusedDequantMatMul.PromptDots`** (`PromptDots`, generator `tools/llm-bench/gen_prompt_dots.py`): 9 rows and more times Q4_K / Q6_K, inputs q = 256 h + l as two signed bytes, `dot4I8Packed`; the whole sums start at the bits of 1.5 x 2^23 and need no conversion; no shared memory, no barrier. On by itself where `PacksByItself` says so (WebGPU, "lovelace").
- **Chrome on Windows splits a 16-byte load into four:** 0.42 to 0.45 T loads a second against 1.5 T for 4 bytes, whatever the type or binding (vec4, mat4x4, words, read or read_write); through CUDA 0.87 T and more. Workgroup memory and textures were not faster, uniform buffers eight times slower. Without its loads the kernel needs 725 us of 1,150.
  So the best form differs: CUDA 16 rows x 3 outputs a thread, Chrome 8 x 6 for Q4_K (922 against 1,261 us) and 16 x 4 for Q6_K (1,267 against 1,700 for 8 x 6). Not the cause: bounds checks (`disable_robustness`: same time), writable bindings, the running sum of the dot products.
- **Rates, RTX 4070, T instructions a second:** `dp4a` 7.2 through CUDA, 6.2 in Chrome; fp32 multiply-add 14.0 and 11.5. RTX 2060 (CUDA): 3.0 and 3.1.
- **Measuring in Chrome:** forms one after the other gave small products times that rose with their place in the list (the card clocks down between them); in turns, 7 rounds, runs of 20 ms, they are steady.
- **Q5_K, Q8_0 (as in the file and regrouped) and Q4_0 too** (01:45, run 577: 50 passed), all 8 x 6. Chrome, us, before -> now: Q5_K 2560 -> 9728 64 rows 691 -> 436, 256 rows 1,759 -> 1,109; Q4_0 480 -> 426, 1,211 -> 960; Q8_0G 2048 -> 6144 377 -> 229, 802 -> 593; Q8_0G 1024 -> 3072 with 64 rows 303 -> 359, the only loss.
- Gate 576 (99b4777c): 507 passed, 1 failed (the new buffer was not in `ReleaseScratch`; fixed, green in 577), 36 skipped.
- Open: a prompt of a whole model in Chrome; the inputs of q, k, v and of gate and up are rounded once for each matrix (about 20 us each).

### 12-31, 03:20: a prompt's attention in blocks, in the browser and without tensor cores (Tuvok)

- **`PromptAttention`** (generator `tools/llm-bench/gen_prompt_attention.py`; `GGUF_PROMPT_ATTENTION` = 0 / 1 for never / before the tensor cores too): a group takes 32 queries and walks their keys in blocks of 64; its 64 threads first score 4 queries x 8 keys each, then sum
  8 queries x 8 values (8 x 4 for heads of 64, 16 x 8 for 256). The scores of a block lie in workgroup memory, the running sums wait in the output between blocks. fp16 and bf16 stores are read as they are, two values a word, converted by a shift and a factor of 2^112. From 32 rows on, heads of 256 from 64 (Chrome, E2B: 32 rows 0.9 times as fast, 64 rows 0.95, 256 rows 1.8).
- **Chrome, RTX 4070, us, before -> now:** 512 rows behind 1,280, 32 heads of 128 on 8: 4,580 -> 2,530; 256 rows behind nothing: 272 -> 185. Largest difference to float64 1.5e-5 of a row's length.
- **RTX 2060 without tensor cores (OpenCL, or bf16 stores):** 256 rows 2.1 to 2.4 times as fast, 512 behind 1,280 1.8 to 1.9, E2B's heads 1.3 to 1.7; below 32 rows slower.
- **Hand-written WGSL of the same shape takes 2,120 us,** so 16 % are lost in the translation. Excluded one at a time: storage barriers, order of loads, division, the group / window checks, scalars for vectors, conversion, unrolled loops, branches around loads, `loop` for `for`. Of influence: every view's offset is added at
  every load (without: 7 % at 512 rows, 14 % at 256; Data tries a variant without offsets in ILGPU). Sub-views made outside the loops gave 5 %. The rest is not explained.
- **In the browser use `IntrinsicMath.Fast.Exp` in inner loops:** `MathF.Exp` and `/` are correctly rounded functions of 30 to 40 operations there.
- **A race that no test saw:** a thread read the sum of the weights that another one had just written, with no barrier between; right on both cards by luck of timing. Now there is a barrier.

### 12-31, 05:30: Gated DeltaNet's prompts, second round (Tuvok, RTX 2060)

- **Three quarters of Dory 2.0's block scan were products of keys and queries, formed anew for each of 96 value heads though only 8 key heads exist.** Now: `RatesImpl` (beta and g of each token), `ProductsImpl` (once for each key head), `PairsImpl` (fades and gates for each value head), `BlocksImpl` (the state, four
  channels a load; heads of up to 64 channels let all 32 threads learn).
- **The scan alone, ms, before -> now:** Dory's shape (96 heads of 32 x 64, 3 steps a token) 256 tokens 3.26 -> 1.02, 1,024 tokens 13.0 -> 4.03; Qwen's (32 heads of 128 x 128) 1.28 -> 0.78 and 4.91 -> 2.90. OpenCL, 256 tokens: 2.28 -> 0.91 and 1.09 -> 0.73.
- **Dory 2.0 4B Q4_K_M:** reads 256 tokens at 528 -> 710 tokens a second (token by token: 356), 1,024 at 803; writes 33.7. A step is 24 of 29.6 ms matrices (about 5 GB of weights a token). Small change left: some 580 launches of Mul and Add, about 1 ms a step, 32 ms of a prompt's 365.
- **Qwen3.5 0.8B Q4_K_M:** reads about 7,000 (256 tokens) and 8,650 (1,024), writes 214 to 218. Prompt of 256, 34 ms: MatMul 13.8, Gated DeltaNet 11.6, gated MLP 5.4.
- Without effect: `AsAligned16` on the rows (CUDA loads them whole either way). Not explained: the state launch is 10 to 13 % faster through OpenCL than through CUDA on the same card.
- An apparent outlier (Q6_K 1024 -> 512 at 1.2 ms) was one stall in one of five prompts; alone 62 us, in the next profile 66. `GGUFSPEED ... cardprompt` now lists the slowest single nodes of the last prompt, `each` 40 of them.
- NOT yet run in Chrome or on the RTX 4070.

### 12-31, 06:30: one token times Q5_K in 16 bits, and what a small matrix waits for (Tuvok, RTX 2060)

- **Bench by type and shape, weights outside the cache:** `tools/llm-bench/one_row_types_bench.cs`. Before: Q6_K 165 to 263 GB/s, Q4_K 174 to 233 (short rows 81 to 134), Q5_K 112 to 176. Q5_K still cut every weight out in fp32. Now `EvenRow16Body` is generic over the weights (`Weights4`, `Weights5`); the fifth bits are turned into place with one `shf.l.wrap`.
- **Shapes of a group (`Shape16`):** up to 2,048 inputs four sets of eight outputs; up to 512 outputs one set of four; Q5_K of 2,304 to 3,072 inputs four sets of four; else as before. Reason for the first: a group reserves 8 KB of shared memory whatever its size, so a core holds eight, and groups of 32 threads left half of the core idle.
- **Tried, little gain:** the four matrices of a Gated DeltaNet block side by side on two streams (`beside_bench.cs`): 55.1 -> 52.7 us a block at best, with everything but the first beside it slower.
- **In models, by turns:** Qwen3.5 0.8B Q4_K_M writes 217.6 -> 228.9 (86 % of llama.cpp's about 266); a step 4.46 -> 4.24 ms, kernels 3.96 -> 3.56. Dory 2.0 4B 33.5 -> 33.7, Qwen3 4B and Gemma 4 E4B unchanged (hardly any Q5_K). First tokens the same in all four.
- **RTX 4070 (same bench):** Q5_K gains in the same groups (2560 -> 6144 40.4 -> 27.9 us, 2560 -> 10240 62.1 -> 43.0). Q4_K only for few outputs and short rows (3584 -> 1024 11.2 -> 7.6, 1024 -> 6144 12.5 -> 10.8), so only those are routed there.
- **A test that found a near tie:** `GgufGenerator_PrefixInAFile_OfModelsWithStates` gave other tokens for the wide Qwen4. Its random weights leave experts 0 and 2 of block 1 1.7e-4 apart at one token; 16-bit rows move the router's scores by 2.3e-4, and which way depends on whether the prompt was read whole or in two parts. Every single product was right to 3e-5. That model reads with fp32 rows in the test.

## TJ's decision on quality, 2026-12-31

"I am willing to allow our quality to go down to llama.cpp's but no lower. We can have the option for the slower but higher quality options if they are available and default to the same quality as llama.cpp/Unsloth." For the language models' engine only.

What follows from it:

1. One public setting for all kernels: as llama.cpp rounds (default), or the kernels in use up to now (option).
2. Prompts: the inputs of a product rounded to 8 bits in blocks of 32 as ggml's q8_1 does, on kernels that take the rows as fragments (being written), and fp16 sums where they are the faster way.
3. "No lower" is measured, not assumed: KL and first tokens against the fp32 kernels on real text (GGUFKVDIST), for each model, ours at most llama.cpp's scheme's. A kernel that rounds more than q8_1 does not become the default.
4. Where two ways are equally fast the more exact one is the default: a single token keeps its 16-bit inputs, which also keeps drafts from changing a token.
5. The option's results stay under test on every lane, like the default's.

**Done the same day (12-31, 08:30), RTX 4070.** `ProductRounding` (`FusedDequantMatMul.Rounding`, env GGUF_ROUNDING=exact) and `S8Q4KRows`:

- 24 forms measured (`_scratch/s8rows_bench.cs`). Best: tiles of 64 x 32 a warp, the weights' minima as a product of their own (16 sums of a row an instruction, fp16 with fp32 sums), instructions in the compiler's order. 40 T multiply-adds a second at 512 rows without the rounding, 32 to 35 with it; S16Q4KRows 25.
- One launch rounds the rows, writes them as fragments, and the sums in fp16. A power of two for each row keeps the sums within fp16.
- KL against fp32 (README.md, 1,200 read at once + 300 one by one), llama.cpp's scheme / ours / exact: Qwen3 4B 2.8E-4 / 4.9E-5 / 1.5E-7, E4B 2.7E-3 / 9.8E-4 / 2.8E-6, Gemma 3 4B 8.4E-4 / 3.0E-4 / 5.5E-7. First tokens changed of 301: 0 / 0, 7 / 3, 3 / 2.
- The real llama.cpp b13729 with Qwen3.5 0.8B Q4_K_M and pictures, first token's log-probabilities against its own float reference (`tools/llm-bench/first_token_against_float.py`), rms: 0.176, 0.142, 0.163, 0.070; ours by default 0.022, 0.031, 0.066, 0.009, exact 0.007, 0.007, 0.004, 0.002. The test holds the default below llama.cpp's.
- Q6_K with fp16 sums: allowed now, but no model read faster with it (256, 500, 1,000 tokens) and one question's error doubled (0.066 -> 0.117): stays off (point 4).

**Prompts of up to 64 tokens (12-31, 09:30), RTX 4070.** `S8Q4KRowsM64`: tiles of 64 rows, four warps, two groups a core. By itself 1.3 to 1.85 times the exact way for wide matrices at 40 to 64 rows; up to 32 rows `MmaWhole` with 16 bits is faster and stays.

- Reading 40 / 48 / 64 tokens, 2a820cd5 -> this, share of the bar: Qwen3 4B 65 -> 79 / 60 -> 79 / 69 -> 87 %; E4B 104 -> 115 / 103 -> 118 / 109 -> 126 %.
- KL against fp32 behind 48 tokens read at once, 152 one by one, llama.cpp's scheme / ours / exact: Qwen3 4B 9.0E-4 / 4.4E-5 / 4.6E-8, E4B 2.2E-2 / 2.2E-3 / 6.4E-6, Gemma 3 4B 8.3E-3 / 6.6E-4 / 1.3E-6.

**Q6_K, Q8_0 and Q4_0 with 8-bit inputs (12-31, noon), RTX 4070.** `S8W8Rows` (and `M64`, and the gated forms): the weights are written out as int8 with a scale for 32 (`WriteInt8Impl`), the product needs no shared memory. Q8_0 and Q4_0 are exact in it. Q6_K has a scale for 16: of two groups the one with the larger scale is exact, the other rounded to a quarter of that step.

- One matrix, us with the write-out, before -> now, 512 / 1,024 rows: Q6_K 9728 -> 2560 625 -> 502 / 1,289 -> 878; Q8_0 2560 -> 9728 563 -> 487 / 1,112 -> 780; Q4_0 the same 570 -> 447 / 1,090 -> 743. At 128 rows slower for most, so the rule (`Rows8Of8Faster`) starts at 321 rows from 4M weights on and at 449 for all (at 256 single matrices of 4M to 8M weights gain, E2B as a whole does not).
- Writing the weights out in words of eight a thread, not four: 9728 -> 2560 about 200 -> 130 us. It is still the reason that few rows lose. Not tried: keeping the written weights from one chunk of a prompt to the next (costs the memory of the matrices).
- Reading 500 / 4,000 tokens, off -> on, two turns each: Qwen3 4B 6,950 -> 7,220 / 5,980 -> 6,320; E4B 8,340 -> 8,630 / 8,900 -> 9,430; Gemma 3 4B 7,920 -> 8,170 / 7,550 -> 8,090; Ministral 3 3B 8,420 -> 8,720 / 7,040 -> 7,670; Mistral 7B 4,100 -> 4,400 / 3,810 -> 4,080.
- **Quality**, mean KL against fp32 (1,200 read at once, the rest one by one), llama.cpp's scheme / ours without this kernel / with it. README: Qwen3 4B 2.8E-4 / 4.9E-5 / 6.9E-5, E4B 2.1E-3 / 9.8E-4 / 1.4E-3, Gemma 3 4B 8.4E-4 / 3.0E-4 / 2.9E-4. E4B on three longer texts: 3.7E-3 / 3.4E-4 / 5.4E-4, 6.5E-3 / 6.8E-4 / 1.3E-3, 7.0E-3 / 1.3E-3 / 2.8E-3.
  Two more texts, scheme / with it: Gemma 3 2.7E-3 / 3.0E-4, 6.6E-4 / 4.3E-4; Ministral 5.1E-4 / 2.5E-4, 1.8E-4 / 1.1E-4; Mistral code 2.1E-4 / 6.8E-5; Qwen3 1.7E-3 / 1.5E-3 (one position makes nearly all of it for both; without the worst 1 %: 2.4E-4 / 6.3E-5), 1.7E-4 / 6.5E-5.
  So the mean is below llama.cpp's scheme in every text, but the kernel costs E4B up to half of its margin, and single positions can be further off than with the scheme (E4B, the plan as text: 0.84 against 0.70; README: another first token 6 times of 301 against 3).
- The picture test (first token against llama.cpp's own float reference) has the same numbers as before: its prompts are too short for the kernel.
- **E2B, a Q4_0 file (gate and up in the gated forms):** off -> on, 400 / 500 / 600 / 700 / 850 tokens 14,490 -> 17,510 / 18,840 -> 22,330 / 20,330 -> 24,680 / 20,070 -> 25,070 / 21,860 -> 26,870, 4,000 tokens 20,100 -> 25,600 (llama.cpp b13729 this morning: 23,990). KL, scheme / ours, four texts: 2.5E-3 / 5.8E-4, 2.5E-3 / 5.0E-4, 2.6E-3 / 5.4E-4, 5.6E-3 / 5.9E-4.
- **The yardstick was blind for Q4_0:** `act8` rounded inputs for Q4_K and Q6_K only, so llama.cpp's scheme came out at 4.6E-7 for E2B. `Int8ActOthers` rounds the others too; the tool prints how many products of which type.
- E2B needs about six rounds of warm-up: medians of six rounds showed 500 tokens 15 % slower with the kernel, twelve rounds 18 % faster.
- **The first prompt after loading takes 3 to 4.4 s for 1,000 tokens** (E2B 3.9 without this kernel, 4.4 with it; Qwen3 4B 3.0, 3.7): kernels are compiled on first use. This is the measuring program: SpawnDev.AI's server and BrainSpawn turn on ILGPU's `CudaKernelStore`, which keeps them on disk. `GGUF_KERNEL_STORE=1` does so in GGUFSPEED; to be measured with it.
- Not measured on a whole model: Q8_0 files.

**A prompt's attention straight from the store into registers (12-31, 14:00), CUDA.** `MmaDirectHeads` (gen_mma_direct_heads.py), chosen in `PromptCores`: keys and values go from the K/V store into the fragments of the tensor cores without shared memory; scores in fp32 sums, values in fp16 sums as llama.cpp does (`ProductRounding.Exact`: fp32).

- RTX 4070, 1,024 rows behind 3,072, us, shared memory -> fp32 sums -> fp16 sums (`tools/llm-bench/prompt_cores_bench.cs`): Qwen3 4B 1,487 -> 1,298 -> 1,036; Ministral 1,188 -> 971 -> 806; SmolLM2 773 -> 685 -> 561; E4B 922 -> 851 -> 668, its global heads of 512 2,631 -> 2,366 -> 2,040. With few keys it is slower: from 384 keys on (heads of 64 and 128), 512 (256 and 512), 1,200 there with fp32 sums.
- **RTX 2060: slower**, the same case 2,721 -> 3,210 (Qwen3), 2,079 -> 2,474 (Ministral), 1,565 -> 1,779 (SmolLM2), 1,831 -> 1,853 (E4B); only the global heads of 512 gain (4,942 -> 4,506). Off on Turing.
- The norms of q and k, the rotation and the store in one launch for prompts too (`JoinNorms`): Qwen3 4B +2.4 % at 4,000 tokens on the RTX 4070, +1.8 % at 2,000 on the RTX 2060 (2,315 -> 2,357). Same bits.
- Quality, mean KL against fp32, llama.cpp's scheme with its fp16 attention (`act8+16h`) / ours: Qwen3 2.4E-4 / 8.2E-5, Ministral 4.4E-4 / 1.7E-4 and 1.1E-3 / 8.4E-4, Llama 3.2 2.4E-4 / 7.7E-5, Mistral 2.3E-4 / 1.0E-4, Gemma 3 8.1E-4 / 2.8E-4, E2B 2.8E-3 / 6.0E-4, SmolLM2 7.9E-4 / 1.7E-4, E4B README 2.6E-3 / 2.6E-3 (no better there; four more texts 2.5 to 11 times closer). The fp16 sums make no measurable difference.
- **One text is one draw (Data, 12-31, 15:50):** roundings to 8 bits flip with the last bits of anything before them; the same setting gave 2.4E-3 and 4.8E-3 for the same 2,000 tokens with two cache sizes. So single pairs above say little; the 13 together: geometric mean of the ratios 2.9 (95 % about 2.0 to 4.2), 11 of 13 pairs at 2 or more. Compare settings over many texts from now on.

## Qwen3.5 0.8B, 2026-12-31 night (after 5.8.89, RTX 4070)

- Gated DeltaNet: loads several at a time, the convolution four tokens a thread (0.20 -> 0.106 ms at 1,024), two tokens a thread for up to 64 keys (Dory 2.0's layer 2.07 -> 1.42 ms). No gain for 128 keys: 64-token blocks, keys copied in memory order, two warps a group, two tokens a thread.
- Q5_K prompts with 8-bit inputs (`MmaS8Gemm.S8Q5KRows`): 0.57 to 0.99 of the fp16 kernels' time in 28 sizes.
- Quality, mean KL against fp32, 1,024 read + 60, geometric mean of eight texts: llama.cpp's scheme 4.7E-4, ours 1.2E-4 (6.6E-5 with Q5_K in 16 bits); lower than llama.cpp's in 8 of 8.
- Writing: one row times Q6_K in 16 bits (`Row16Of6`, 0.78 to 0.98 of the time), SmolLM2 289.2 -> 301.0, Qwen3.5 0.8B 444.1 -> 447.1 tokens a second. Not measured on Turing: off there. Left in SmolLM2's token (3.3 ms, the bar 3.03): gate and up 1.05 ms at 430 GB/s, the attention 0.36, q / k / v / o 0.6 at 300 to 345 GB/s.
- Convolution and norms of a delta net layer in one launch (`TryConvAndNorm`, GGUF_CONV_NORM=0 is the A/B): 446.7 -> 453.2, three rounds by turns. More sets a group for the joined gate and up: no gain (11.8 us now, 12.1).
- A delta net layer's four input matrices in one launch (`ForwardMixedRow`): 15.4 us instead of 12.9 + 4.0 + 2.7 + 2.7 and three gaps; 450.8 -> 488.0 tokens/s, 364 -> 292 launches a token (with the norms in the convolution). A kernel parameter that is a struct of structs with views does not compile for CUDA in ILGPU 5.4.103: flat fields.
- Qwen3.5 9B (4,096 wide): one launch gains nothing for a token (77.7, without 78.0), the joined graph step does for a prompt of 256: 3,192 -> 3,407 tokens/s, two rounds by turns; 2,000 tokens 3,766 and 3,768. Card time by operator: the products take as long, one wait of 1.5 ms before a Mul is gone; that explains a part of the 5 ms only.
- SmolLM2 1.7B, attention of a written token (`OwnKeysImpl`: 32 heads of 64, none shares keys): 96.7 -> 72.6 us a layer behind 4,000 tokens (347 -> 451 GB/s), 15.9 -> 8.0 behind 256. Tried before it: the groups of `LongKeysImpl` head by head or chunk by chunk, 2 % apart for SmolLM2, the same for Llama 3.2 3B.

## 2027-01-01: prompts with 8-bit inputs, without conversions

- **Parts left out one at a time** (`_scratch/gen_q6forms.py`, S8Q6KRows, 256 rows of 9216 -> 2944, the product alone): all 246 us, without loading weights 197, without conversions and sums 175, without any loads 187, without the prefetch 244. The tensor cores are not the limit: 117 T multiply-adds a second for m16n8k16 and m16n8k32 alike, of which this kernel reaches 28 to 30.
- **Sums that start at the bits of 1.5 x 2^23:** the tensor instruction's fourth operand is that number instead of zero, its result read as a float is 12,582,912 + sum. Scale x 12,582,912 is exact (a scale has 17 or 18 digits), so fma(scale, result, -scale x 12,582,912) rounds scale x sum once. Q4_K 168 -> 152 us, Q6_K 246 -> 236. For weights written out as int8 it is 3 % slower, so not there.
- **The order of instructions** again: without ties between the sums of one column of tiles and the products of the next ptxas spills 284 loads and 229 stores a tile, 900 us. Ties to only some of the sums: 516 to 886. For Q4_K, which does not spill, ties cost 5 %.
- **Blocks of 210 bytes:** whole words where a block starts on one, half words elsewhere, as one if / else for all columns: 236 -> 220 to 230. A branch for each word: 263. Two ifs in a row in place of if / else: 245.
- **Quality**, Ministral 3 3B, 256 tokens read and 200 more, eight texts, mean KL against the exact kernels (geometric mean): 771c147b 3.8E-5, now 4.3E-5, all products with llama.cpp's rounding (`act8+16h`) 3.2E-4.
  Mistral 7B, the same eight texts: ours 5.3E-5, `act8+16h` 2.5E-4, every product rounded (`round8`) 3.0E-4; lower than both in 8 of 8.

### 2027-01-01: short prompts from memory

One row alone shows what reading a matrix takes: 73 us for the 28 MB of gate and up of Qwen3 4B, 36 for a Q4_K `down`, 48 for a Q6_K one (RTX 4070, 385 to 425 GB/s). 24 rows took 104, 91 and 77. `Benchmark_ShortPromptsFromMemory` takes its matrices in turns from 120 MB; a benchmark over one matrix reads it from the L2 cache (36 MB) and had given a rule that cost 16 tokens 12 % of their speed.

us a product with its rounding, 24 / 40 rows, without 8-bit inputs -> tiles of 32 and 64 rows with the old loads -> now:

| | 24 rows | 40 rows |
|---|---|---|
| gate and up, 2560 -> 2 x 9728, Q4_K | 104 -> 103 -> 87 | 175 -> 119 -> 98 |
| down, 9728 -> 2560, Q4_K | 90 -> 76 -> 58 | 125 -> 86 -> 67 |
| down, 9728 -> 2560, Q6_K | 77 -> 91 -> 72 | 145 -> 104 -> 87 |

- **Tiles that fit** (16, 32, 48 rows): less work for rows that are not there.
- **Rounding:** a group of 256 threads a row went through 9,728 values in 38 turns, 14 us; with 1,024 threads (up to 32 rows) or 512 (up to 64) 4 to 7. Padding rows are no longer rounded.
- **Cache lines:** the L1 cache takes an address a line and cycle, whatever a thread reads there. 4 bytes of weights a thread touched each of an instruction's eight rows twice, so 8 bytes now, with the 32 input values in pairs of words (`paired`; Q6_K and the int8 kernels keep their order). Looking ahead took a thread a row, 32 lines an instruction; four threads a row take 8.
- **v on a stream of its own (`OverlapV`), off now:** waiting for another stream twice takes longer than v's product by itself. 16 tokens, on -> off, by turns: Qwen3 4B 1,650 -> 1,721 tokens/s, Llama 3.2 3B 1,864 -> 2,013, SmolLM2 3,180 -> 3,438, Mistral 7B 963 -> 999; Qwen3 4B writes 140.9 -> 143.0.
- **16 rows, a group a core:** the first or level in all ten sizes measured (4096 -> 2 x 14336: 177 us, a group a tile 195); `SharedGroups` counts 64 values a step and took whole tiles there. The 16-row tile fetches two blocks at once. With 24 to 48 rows one block ahead stays the fastest: two or four at once 2 to 10 % slower, two ahead twice as slow, none ahead 20 to 30 % slower.
- Nothing gained: more warps in the whole-number kernel (6, 8, 10 in place of 4 and 5).

Reading short prompts against Unsloth's llama.cpp (b13729), RTX 4070, by turns, in percent. First table: d256c067 (16 / 40 / 100 / 256 tokens), second: with the changes above (16 / 24 / 40).

| d256c067 | 16 | 40 | 100 | 256 |
|---|---|---|---|---|
| Gemma 4 E4B | 133 | 132 | 139 | 135 |
| Gemma 4 E2B | 104 | 109 | 107 | 108 |
| Gemma 3 4B | 165 | 151 | 140 | 155 |
| Qwen3 4B | 97 | 93 | 101 | 105 |
| Qwen3.5 0.8B | 182 | 153 | 135 | 131 |
| Ministral 3 3B | 82 | 90 | 94 | 101 |
| Llama 3.2 3B | 91 | 88 | 100 | 106 |
| Mistral 7B | 80 | 94 | 96 | 106 |
| SmolLM2 1.7B | 92 | 90 | 99 | 106 |

| now | 16 | 24 | 40 |
|---|---|---|---|
| Qwen3 4B | 99 | 93 | 98 |
| Mistral 7B | 91 | 89 | 94 |
| Llama 3.2 3B | 95 | 88 | 92 |
| Ministral 3 3B | 86 | 81 | 91 |
| SmolLM2 1.7B | 98 | 93 | 94 |

With Mistral 3 in the batch engine and the norm that rounds for the products behind it (a0d67bd9):

| a0d67bd9 | 16 | 24 | 40 | 256 |
|---|---|---|---|---|
| Qwen3 4B | 98 | 94 | 102 | 107 |
| Mistral 7B | 92 | 90 | 97 | 107 |
| Llama 3.2 3B | 95 | 89 | 95 | 109 |
| Ministral 3 3B | 96 | 92 | 105 | 110 |
| SmolLM2 1.7B | 98 | 92 | 98 | 111 |
| Gemma 4 E4B | 134 | 133 | 131 | |

**Where the card's time goes** (GGUFSPEED `cardprompt`, us a launch, 16 / 24 / 40 tokens; in brackets what reading the matrix takes): Mistral 7B, 14.6 / 15.8 / 17.6 ms in all: gate and up 176 / 200 / 228 (155), down 126 / 134 / 149 (96), q and k 52 / 50 / 54 (28), o 46 / 51 / 52 (22), v 20 / 23 / 38 (8), attention 10.5, the norm behind it 6, the store 6. Between the products the memory has nothing to do for about a tenth of the time.

Tried for that, and not kept (2027-01-01):

- **The next matrix fetched into the L2 cache by idle cores while the inputs are rounded:** 0.5 to 1 MB saves 2 to 3 us on small Q4_K products and costs 2 to 10 on gate and up with 24 rows; 4 MB costs everywhere. `prefetch.global.L2` changes nothing at 16 rows, 1 to 2 us either way at 24.
- **The next block's rounded inputs fetched ahead, as the weights are:** 0 to 5 % slower in nearly every size, 64 rows up to 20 %. They lie in the L2 cache already, and the loads take the weights' places in the queue.
- **Small values (ids, position) read by a kernel straight from page-locked memory, without a copy:** the same time as the copy. Of the 110 us until the first row is embedded 80 pass before an idle card begins at all.

Kept: the ids and the draw's settings no longer wait for the card (`GgufBatchDecoder.Put`): SmolLM2 about 1 % at 40 tokens and 0 to 2 % at 16; Llama 3.2 within the noise.

**One step too many behind every measured answer (2027-01-01).** 32 tokens took 350 ms and 128 took 1,366: 10.58 ms a token and 12 ms once, a whole step. After the last token an answer may have, the batch engine drew one more to see whether the answer had ended by itself; with `IgnoreEos`, as here, nothing can end it. Now that step runs only where a stop token or a form could. llama-server (b13729) counts as we do: N - 1 tokens over the time behind the first.

Writing 128 tokens behind 256, share of b13729: Mistral 7B 97 %, Llama 3.2 3B 97 %, SmolLM2 1.7B 98 %, Qwen3 4B 101 %. What is left: gate and up are read at 440 to 456 GB/s (a launch that only reads reached 470), the small matrices at 350 to 380, and the small launches leave the memory idle for 5 % (Mistral) to 8 % (Llama) of a token.

**The next matrix read ahead in a recorded step (`GgufBatchDecoder.FetchAhead`, 2027-01-01).** In a CUDA graph a second stream can run beside the step's own launches: 46 groups of 256 threads, a load for 32 bytes, 2 MB spread over the matrix, before gate and up, `down` and the next layer's q/k/v. It joins once, at the end of the step. Tokens a second behind 256 (RTX 4070, context 8,192):

| | off | on | on, and the output matrix during the attention |
|---|---|---|---|
| SmolLM2 1.7B | 321 | 334 | 331 |
| Mistral 7B | 93.5 | 95.3 | 95.6 |
| Llama 3.2 3B | 184.6 | 187.4 | 188.7 |
| Qwen3 4B | 145.8 | 146.9 | 145.8 |
| Ministral 3 3B | 174.2 | 175.2 | 175.8 |
| Qwen2.5 1.5B, all three places | 329.4 | 318.5 | 312.5 |

- Qwen2.5's q/k/v has 1.8 MB: fetched ahead it alone costs 4 %, its gate and `down` gain 1 %. So matrices from 4 MB on (`FetchFrom`).
- Behind 4,000 tokens: SmolLM2 209 -> 215, Llama 155.5 -> 157.5, Qwen3 123.3 -> 124.1.
- 1.5 to 4 MB and 23 or 46 groups are alike; 92 groups and 512 threads are slower. Behind the store or the attention instead of before them: no better for any of three models.
- For a prompt nothing: in the launch that rounds (above), and on a second stream either, 1 to 4 MB in four places, 16 and 24 tokens, Llama 3.2 and Mistral 7B: 0 to 3 % slower. Outside a recorded graph every wait between streams costs the card more than the fetch brings.
- **Tiles of 24 and 40 rows (01-01, RTX 4070): no gain, not kept.** The last eight rows with the sides of the tensor instruction exchanged (16 columns x 8 rows, the same registers), six instructions in place of eight; right in all tests (rounding, gated, shared). us a product, tiles of 32 / 24 for 24 rows: Q4_K gated 2560 -> 9728 89 / 117,
  3072 -> 9216 99 / 127, 4096 -> 14336 191 / 224; Q4_K 9728 -> 2560 59 / 61, 14336 -> 4096 111 / 111; Q6_K 9216 -> 3072 81 / 80. Tiles of 48 / 40 for 40 rows: Q4_K -5 to +3 %, Q6_K 2 to 5 % faster, once its sums are tied to the next products (without: a third slower). At this size a product waits for the memory, not for the tensor cores.
- Not measured on a card with a small L2 cache (RTX 20 and 30 series): off there (`CudaCaps.SmallCache`).

- Not done: Q6_K's own loads (six of 4 bytes for 128 weights, twelve of 2 bytes in every other block).

**Where the session engine's time goes with few tokens.** Ministral 3 3B, 40 tokens: 11.5 ms, of which the host works 10.4 on 252 steps (a product 48 us, two that share an input 65, RoPE 43, sum and norm 31, attention 28). It is only 0.1 to 0.5 ms ahead of the card, so a faster kernel
barely shows: the RoPE table from 8 tokens on (it was 32) took each RoPE from 11.9 to 5.8 us and the prompt only from 83 to 84 % of the bar. E4B is the same kind of run, with fewer tokens lost because llama.cpp is further behind there.
The batch engine keeps the card busy, and Mistral 3 is a Llama with YaRN (which that engine has) and queries that grow from position 16,384 on. So it goes there (`GgufBatchDecoder.Kinds`) instead of making the session engine's 252 steps cheaper one by one.
Other kinds that are a Llama with a few factors (granite, minicpm, internlm2, arcee, ernie4_5, seed_oss) could follow the same way; each has a small model with llama.cpp's probabilities in `gguf-kinds.json` to be held against.

### 2027-01-01, morning: both engines launch by launch (Nsight Systems, RTX 4070)

Nsight Systems' command line traces llama-server and our DemoConsole alike, without admin rights: every launch with its length. One written token, us a launch (llama.cpp / ours without / with fetch-ahead), behind 24 tokens:

| Mistral 7B | llama.cpp | ours | ours, fetch-ahead |
|---|---|---|---|
| gate and up, 32 x | 141.5 | 145.6 | 143.4 |
| o and `down`, Q4_K, 48 x | 38.2 | 40.4 | 39.4 |
| `down`, Q6_K, 16 x | 103.2 | 107.6 | 105.3 |
| q, k and v, 16 x | 31.1 | 40.9 | 36.3 |
| q and k, 16 x | 26.2 | 29.6 | 26.0 |
| output matrix | 232.8 | 236.3 | 236.3 |
| the whole token | 10,109 | 10,400 | 10,200 |

- **Group shape is not the cause.** llama.cpp gives each output row a group of 128 threads (many short groups); ours have 16 outputs a group of 64. Groups of one warp (8 outputs, 32 threads; twice as many groups) ran level with two: Mistral 10,194 against 10,202 us a token, Llama 3.2 5,219 against 5,229. Four outputs a warp were slower (Mistral 11,164), because each group rounds the row's inputs itself. Not kept.
- **Pauses between launches are not the cause either:** 30 us a token in all.
- **Shared memory is one cause.** A core's shared memory and L1 cache are one block, divided by what the running kernels ask for. The fetch asked for none; a product that needs some waited until the fetch had left the core: the launch of gate and up began 2.3 us after the norm before it had ended. With the fetch asking for 8 or 16 KB that wait is gone (tokens a second behind 256, without fetch / 4 bytes / 8 KB / 16 KB): Llama 3.2 3B 185.2 / 187.7 / **191.4** / 190.0, Qwen3 4B 147.5 / 148.5 / **151.4** / 151.0, Qwen2.5 1.5B 329.6 / 333.2 / 334.5 / **344.5**, Mistral 7B 94.4 / **96.2** / 96.0 / 95.8 (its products use no shared memory).

### 2027-01-01, 08:30 to 10:03: the next matrix fetched ahead, the draw in groups, a row rounded once (RTX 4070)

Writing behind 256 tokens, tokens a second. Each column pair was measured in one session by turns; the pairs are from different sessions.

| Model | Next matrix fetched ahead: without / with | Row rounded once: without / with (fetch on) |
|---|---|---|
| Mistral 7B | 94.0 / 96.4 | 95.9 / **98.4** (+2.6 %) |
| Ministral 3 3B | 174.7 / 181.0 | 180.0 / **184.0** (+2.2 %) |
| Llama 3.2 3B | 184.5 / 193.2 | 192.0 / **193.9** (+1.0 %) |
| SmolLM2 1.7B | 320 / 333 | 333.8 / **345.9** (+3.6 %) |
| Qwen2.5 1.5B | 328 / 341 | 339.7 / **346.3** (+1.9 %) |
| Qwen3 4B | 146.9 / 151.3 | 151.3 / **153.6** (+1.6 %) |
| Qwen3.5 9B | slower, not kept (76.7 / 75.1) | 78.2 / **80.3** (+2.8 %) |
| Qwen3.5 0.8B | slower, not kept (484 / 478) | 507.3 / **514.4** (+1.4 %) |
| Gemma 3 4B | slower, not kept (147.2 / 145.5) | 149.5 / **151.8** (+1.5 %) |
| Gemma 4 E4B | slower, not kept (122.0 / 121.1) | 123.9 / **125.6** (+1.3 %) |
| Gemma 4 E2B | level, not kept (217.3 / 219.1) | 221.3 / 220.3 (level) |

- **Draw in groups** (`GpuArgMax`, CUDA, from 16,384 scores) and **two Q8_0 matrices in one launch**: Qwen3.5 0.8B 482 -> 506, 9B 76.4 -> 77.8. Same token on ties.
- **A row rounded once** (`FusedDequantMatMul.RowPairs.cs`, env `GGUF_ROUND_ONCE=0` is the A/B). Every group of a one-row kernel rounded all inputs to 16 bits for itself. Now the launch that writes the row (norms, the gate, the attention's merge in the batch engine, the delta net's last norm) writes it rounded as well. Rows of 4,096 and more that nothing has rounded get a launch of 1.2 us; shorter ones are rounded by the product as before.
  Q4_K and Q5_K: the same bits. **Q6_K: other bits**, one step for 32 inputs instead of 16; off by 5.8e-6 of |row| |matrix row| at most over all three types (`RowPairs_SameBits`, against f64).
- **Gates of the session engine too (b96ca503, 10:27):** the 9B's gate had a rounding launch of its own because GatedMatMul did not pass its output's name on; Gemma's GELU gates now have the kernel as well. Qwen3.5 9B 80.3 -> **81.1**, Gemma 3 4B 151.8 -> **152.6**, E4B 125.6 -> 125.9, E2B 220.3 -> 221.4. Not yet: the attention's merge in the session engine (8 launches of 1.2 us a token with the 9B).
- **Group shapes again, now that a group rounds nothing** (us a launch, 9B, eight outputs a thread in sets of two / four in sets of two): Q5_K 4096 -> 4096 52.3 / **51.4**, 4096 -> 2048 28.3 / **26.9** (taken). Sets of one or four, or eight outputs in one set: 51.4 to 52.7. Q4_K with four outputs a warp, Mistral 7B: gate and up level (143.8 / 143.7), `down` slower (72.2 / 80.5), q and k 27.9 / 27.1 and 32.8 / 32.1; not taken.
- **The 9B after all this:** the fastest tenth of the steps takes 12,238 us (12,317 before these two), llama.cpp 12,106. Still longer than there: gate and up 127.3 / 125.4, Q6_K `down` 91.2 / 88.6, Q5_K 51.4 / 49.6 and 26.9 / 25.8, Q4_K 35.6 / 34.7.
- **Qwen3.5 9B before the rounding, us a token, ours / llama.cpp:** whole 12,919 / 12,106; gate and up 32 x 133.7 / 125.4; Q4_K 48 x 37.3 / 34.7; Q6_K `down` 16 x 92.7 / 88.6; Q5_K 24 x 54.0 / 49.6 and 24 x 30.6 / 25.8; output matrix 1,762 / 1,757. After it gate and up 127.3, Q5_K 52.3 and 28.4.

**The table before all this** (664a37e2, 08:00 to 08:26), 35 of 44 at 100 % or more:

| Model | Reading 256 | Reading 4,000 | Writing behind 256 | Writing behind 4,000 |
|---|---|---|---|---|
| Gemma 3 4B | 8,326 / 5,743 = **145 %** | 9,051 / 7,611 = **119 %** | 146.5 / 142.7 = **103 %** | 139.9 / 137.0 = **102 %** |
| Gemma 4 E2B | 14,772 / 14,291 = **103 %** | 27,797 / 24,403 = **114 %** | 216.7 / 213.3 = **102 %** | 210.3 / 205.8 = **102 %** |
| Gemma 4 E4B | 8,626 / 6,392 = **135 %** | 10,650 / 9,669 = **110 %** | 121.8 / 113.8 = **107 %** | 119.1 / 111.2 = **107 %** |
| Qwen3 4B | 8,037 / 7,396 = **109 %** | 7,435 / 6,945 = **107 %** | 148.4 / 145.7 = **102 %** | 124.2 / 119.1 = **104 %** |
| Mistral 7B | 4,898 / 4,587 = **107 %** | 4,676 / 4,282 = **109 %** | 96.6 / 98.1 = **98 %** | 86.1 / 85.6 = **101 %** |
| Ministral 3 3B | 9,751 / 8,925 = **109 %** | 9,196 / 8,586 = **107 %** | 177.9 / 165.5 = **108 %** | 150.9 / 138.3 = **109 %** |
| Llama 3.2 3B | 10,435 / 9,593 = **109 %** | 9,912 / 8,899 = **111 %** | 188.5 / 190.7 = **99 %** | 156.7 / 157.7 = **99 %** |
| SmolLM2 1.7B | 16,422 / 14,866 = **110 %** | 16,822 / 13,080 = **129 %** | 336.8 / 329.2 = **102 %** | 214.6 / 213.3 = **101 %** |
| Qwen3.5 0.8B | 17,490 / 12,771 = **137 %** | 24,493 / 24,372 = **100 %** | 488.3 / 506.6 = **96 %** | 455.2 / 463.9 = **98 %** |
| Qwen2.5 1.5B | 17,975 / 15,848 = **113 %** | 18,421 / 16,607 = **111 %** | 334.0 / 335.8 = **99 %** | 290.6 / 287.8 = **101 %** |
| Qwen3.5 9B | 3,789 / 2,968 = **128 %** | 4,027 / 4,104 = **98 %** | 77.5 / 82.5 = **94 %** | 74.8 / 79.1 = **95 %** |

### 2027-01-01: prompts of 9 to 32 tokens read every weight once (MmaFew)

A trace of 24 tokens with Llama 3.2 3B (Nsight Systems): 8.8 ms against llama.cpp's 7.1, of which the products 7.2 against 5.8. llama.cpp has kernels for few rows (`mmq-few.cu`, MIT): all rows and 16 columns a group, the weights through a ring in shared memory. `gen_mma_few.py` does that on our layouts, for Q4_K (one matrix, or gate and up in one launch) and Q6_K. Env `GGUF_FEW=0` is the A/B.

us a product with its rounding, the best way before -> now:

| | 16 rows | 24 | 32 |
|---|---|---|---|
| gate and up, 3072 -> 2 x 8192, Q4_K | 87 -> 77 | 96 -> 77 | 96 -> 77 |
| gate and up, 4096 -> 2 x 14336, Q4_K | 177 -> 164 | 193 -> 176 | 198 -> 185 |
| down, 8192 -> 3072, Q4_K | 53 -> 43 | 59 -> 44 | 59 -> 50 |
| down, 8192 -> 3072, Q6_K | 69 -> 57 | 72 -> 59 | 72 -> 67 |
| o, 3072 -> 3072, Q4_K | 27 -> 21 | 32 -> 22 | 32 -> 23 |

| c4eaacb6, ours / the bar | 16 | 24 | 32 | 40 |
|---|---|---|---|---|
| Llama 3.2 3B | 2,423 / 2,141 = **113 %** | 3,522 / 3,089 = **114 %** | 4,526 / 3,706 = **122 %** | 4,112 / 4,218 = **97 %** |
| Mistral 7B | 1,292 / 1,216 = **106 %** | 1,829 / 1,721 = **106 %** | 2,368 / 2,088 = **113 %** | 2,351 / 2,387 = **99 %** |
| Qwen3 4B | 1,965 / 1,735 = **113 %** | 2,753 / 2,448 = **112 %** | 3,455 / 2,902 = **119 %** | 3,404 / 3,257 = **105 %** |

GGUFSPEED, off -> on, tokens/s (median of 12 rounds, two turns each): 24 tokens Llama 3.2 2,750 -> 3,545, SmolLM2 4,508 -> 5,715, Qwen2.5 1.5B 3,645 -> 5,250, Gemma 3 4B 2,097 -> 2,210 (session engine, turns differ by 2 %).

- **Registers first:** with the rows of 256 values loaded ahead the kernels took 255 and spilled, and 32 rows were half as fast as before. 64 ahead: 128 to 233, no spills.
- **One warp a group is best for most matrices:** 1 / 2 / 4 warps that share K, gate and up 3072 -> 2 x 8192 with 32 rows: 77 / 86 / 106 us. The fewer warps a group has, the more groups fit in a core. Long rows take two or four (`FewParts`).
- **Gate and up in one group** (8 warps, as first written): 101 us with 24 rows; as two matrices of one launch 77 to 84.
- **Not for more rows:** two groups with the same columns for 33 to 64 rows were 5 to 72 % slower than the tiles of 64 for the large matrices.
- **Not below 6 million weights:** level or slower (2560 -> 2048: 16 -> 18, 21 -> 21, 21 -> 21).
- **RTX 2060:** NOT MEASURED, these kernels need the 8-bit tensor cores of sm_80.

### 2027-01-01: delta nets, 4,000 tokens

Products of keys and queries take eight keys at a time (a9c05b39: 106 -> 73 us a launch), and two tokens a thread pay for 32 heads too where a core gets many groups (31f84a91): the scan over 1,024 tokens 1.18 -> 0.82 ms with 32 heads. Prompt attention with 8 or 12 warps a group in place of 4: heads of 128 1,335 and 1,136 us against 1,036, heads of 256 918 against 674 (8 warps). Not kept.

### 2027-01-01, afternoon: short prompts of the session engine (c27727ac)

What held E2B back (96 / 87 / 99 % at 16 / 40 / 100 tokens) was the processor, not the card: each launch costs it 3.5 us with a busy card and 6 us with an idle one (`tools/llm-bench/launch_cost.cs`; the number of arguments and the binding change nothing), and every wait for the card adds an idle stretch.

- **No waits inside a run on CUDA:** up to 20 a run before, 0 now, the same bits in 120 runs (`Session_OnCuda_QueuesAheadWithTheSameBits`). The decode steps never skipped the last wait either: the switch reached only `RunAsync`. Now in `BeforeRun`. `ML_CUDA_DRAINS=1`: as before.
- **Q4_0 in MmaFew,** us a launch for 16 / 24 / 32 / 48 / 64 rows, before -> now: 1536 -> 2 x 12288 gated 138, 138, 139, 179, 188 -> 61, 60, 62, 104, 83; 12288 -> 1536 85, 85, 85, 116, 118 -> 42, 40, 62, 86, 81. Its own rule in `FewServes`: from 2 million weights, above 32 rows from 1.5.
- **GeGLU reads its part of the per-layer table:** 35 launches fewer for a prompt of E2B, on every backend.
- **q, k and v round their shared input once:** about 2 % for Gemma 3 at 256 tokens, no measurable effect for E2B and E4B. `GGUF_ROUND_SHARED=0`.
- **Result, E2B against the bar, 15:28:** reading 16 / 40 / 100 tokens 110 / 120 / 109 %, writing behind 40 and 100 106 %.
- **Quality, KL against fp32 over eight texts** (geometric mean, all products rounded as ggml does / ours): E2B 16 tokens 9.5E-3 / 2.4E-3, 48: 1.0E-2 / 2.9E-3, 98: 1.2E-2 / 4.0E-6, ours closer in 22 of 24; Qwen3.5 0.8B closer in 24 of 24. Qwen3.5 with pictures, rms over four prompts: ours 0.125, llama.cpp 0.144; the prompt "note" alone 0.181 / 0.142, which is why the test takes the four together.

### 2027-01-01, evening: BrainSpawn itself beside the bar, and prompts between two tiles

**BrainSpawn's desktop app** (`tools/llm-bench/app_against_the_bar.py`: both over their local address, timed from outside), Qwen3 4B, branch try-meanings with ML 5.8.90-local.7 and AI 1.8.2-local.6, 16:08, app / bar: first word behind 41 tokens 29.3 / 27.8 ms, 266: 70.5 / 55.7, 4,132: 605 / 726; writing 149.1 / 150.6, 147.8 / 147.6, 123.7 / 119.3 tokens a second. Two causes, neither seen by GGUFSPEED:

- 10 to 15 ms a question before the engine starts: SpawnDev.AI read and parsed the file's header for each request (trace: `ServedAsync` -> `ShowAsync` -> `HeaderAsync`). Data: fixed in 1dd9d52.
- **Products in tiles of 128 rows:** 256 tokens 32 ms, 257 44 ms. The tables above have 256 and 4,000 tokens only. Against the bar before the fix, Qwen3 4B, 140 / 192 / 264 / 300 / 400 / 520 / 700 tokens: 81 / 88 / 86 / 95 / 93 / 98 / 103 %.
- Now a rest of 1 to 64 rows has its own launch (`RowsOfNext`, `TryRestOfQ40`; env `GGUF_ROWS8_REST=0`). A rest of 65 to 88 rows in two launches more was slower (200 tokens 6,251 -> 5,968).
- STILL BEHIND: lengths whose rest is 65 to 127 rows, for Q4_K and Q6_K: Qwen3 4B 330 tokens 93 %, Mistral 7B 200 and 330 95 and 93 %. IDEA: a tile of 96 rows.
- SOLVED: the app wrote 148 tokens a second where GGUFSPEED wrote 155. An app's questions have another length each time; buffers for the prompt's rows grew with each that was longer, and the next step was recorded again (27 ms). With room for the next power of two (`RowsOfRoom`): 149.6 -> 154.2 behind about 256 tokens, 128 written.

**BrainSpawn beside llama.cpp, step 1's packages** (ML 5.8.90-local.8, AI 1.8.2-local.7; c5d34a0 with the new versions), RTX 4070, 19:01 to 19:14, app / b13729, from outside, medians of 6 after 2 in two turns each:

| Model | about 40 tokens: first word, writing | about 260 | about 4,000 |
|---|---|---|---|
| Qwen3 4B | 12.7 / 31.3 ms = **246 %**, 155.0 / 150.5 = **103 %** | 48.5 / 69.8 ms = **144 %**, 153.7 / 147.9 = **104 %** | 589.0 / 735.2 ms = **125 %**, 127.7 / 119.5 = **107 %** |
| Gemma 4 E2B Q4_0 | 20.7 / 14.0 ms = **67 %**, 225.2 / 221.9 = **102 %** | 33.6 / 26.6 ms = **79 %**, 223.9 / 220.2 = **102 %** | 182.5 / 169.2 ms = **93 %**, 214.7 / 211.4 = **102 %** |
| Gemma 3 4B | 28.9 / 31.3 ms = **108 %**, 154.7 / 148.6 = **104 %** | 49.4 / 59.8 ms = **121 %**, 152.7 / 145.2 = **105 %** | 463.4 / 581.2 ms = **125 %**, 144.2 / 138.3 = **104 %** |
| Gemma 4 E4B | 28.1 / 31.5 ms = **112 %**, 127.0 / 118.3 = **107 %** | 43.2 / 49.6 ms = **115 %**, 126.2 / 116.0 = **109 %** | 411.2 / 431.7 ms = **105 %**, 122.0 / 112.5 = **108 %** |
| Qwen3.5 0.8B | 31.4 / 29.1 ms = **93 %**, 518.1 / 547.7 = **95 %** | 41.3 / 34.8 ms = **84 %**, 517.4 / 539.6 = **96 %** | 205.0 / 210.9 ms = **103 %**, 483.9 / 506.9 = **95 %** |
| Mistral 7B | 21.2 / 36.8 ms = **173 %**, 99.6 / 99.5 = **100 %** | 76.5 / 93.3 ms = **122 %**, 98.9 / 98.4 = **101 %** | 999.5 / 1193.1 ms = **119 %**, 87.1 / 85.0 = **102 %** |

**The same on the FINAL files** (ML 5.8.90, AI 1.8.2, ILGPU 5.4.104, SpawnJS 3.0.25; the libraries in the app compared with the packages byte for byte), 2027-01-02, 00:25 to 00:37, the same way (two turns of 6 rounds a side, each after 2 warm ones):

| Model | about 40 tokens: first word, writing | about 260 | about 4,000 |
|---|---|---|---|
| Qwen3 4B | 15.4 / 25.8 ms = **168 %**, 155.9 / 151.7 = **103 %** | 44.2 / 59.4 ms = **134 %**, 154.7 / 149.2 = **104 %** | 583.8 / 761.8 ms = **130 %**, 128.4 / 120.7 = **106 %** |
| Gemma 4 E2B Q4_0 | 18.9 / 23.4 ms = **124 %**, 224.3 / 220.6 = **102 %** | 34.5 / 24.3 ms = **70 %**, 224.5 / 219.3 = **102 %** | 181.7 / 165.8 ms = **91 %**, 215.6 / 210.5 = **102 %** |
| Gemma 3 4B | 27.8 / 30.6 ms = **110 %**, 152.6 / 147.0 = **104 %** | 41.2 / 49.0 ms = **119 %**, 152.0 / 143.7 = **106 %** | 454.1 / 598.1 ms = **132 %**, 143.4 / 137.8 = **104 %** |
| Gemma 4 E4B | 29.3 / 23.7 ms = **81 %**, 127.1 / 119.2 = **107 %** | 45.1 / 38.0 ms = **84 %**, 125.2 / 116.8 = **107 %** | 408.4 / 426.5 ms = **104 %**, 121.5 / 113.3 = **107 %** |
| Qwen3.5 0.8B | 31.6 / 32.9 ms = **104 %**, 522.0 / 550.6 = **95 %** | 35.8 / 37.1 ms = **103 %**, 520.2 / 542.8 = **96 %** | 195.2 / 207.8 ms = **106 %**, 487.0 / 510.5 = **95 %** |
| Mistral 7B | 23.7 / 36.7 ms = **155 %**, 100.1 / 99.6 = **100 %** | 84.9 / 81.0 ms = **95 %**, 98.8 / 99.1 = **100 %** | 998.1 / 1198.1 ms = **120 %**, 87.1 / 85.7 = **102 %** |

28 of 36 at 100 % or more again (Mistral 7B behind 260 tokens, 98.8 / 99.1, counts as level). Writing and the first word behind 4,000 tokens repeat within about 5 %. **The first word behind 40 and 260 tokens does not:** it takes 13 to 93 ms, and the same program differs by up to 1.8 times from one start to the next (Mistral 7B 16.8 and 29.7 ms, llama.cpp's Qwen3.5 0.8B 36.7 and 21.5). Cells there change sides between the two runs: E2B 40 (67, 124 %), E4B 40 (112, 81) and 260 (115, 84), Qwen3.5 0.8B 40 (93, 104) and 260 (84, 103), Mistral 260 (122, 95). Both runs together (24 rounds a side): 30 of 36; behind are E2B's first word behind 260 (75 %) and 4,000 (92 %), Qwen3.5 0.8B's first word behind 260 (91 %) and its writing (95, 96, 95 %).

28 of 36 at 100 % or more. Behind: E2B's first word, Qwen3.5 0.8B's first word behind 40 and 260 tokens and its writing (text of words here; with made-up tokens GGUFSPEED is level). At 16:08 Qwen3 4B's first word took 29.3 and 70.5 ms.

**Qwen4 35B Q4 in BrainSpawn on the RTX 2060 (Worf, one run each, b13729 with Unsloth's own arguments, no drafts there; K/V of 8 bits there, 16 here), ours / llama.cpp:** writing at 32k context 27.2 / 37.5, 28.9 / 39.9, behind 2,886 tokens 25.8 / 31.9; at 262k 15.6 / 26.0, 16.5 / 28.4, 14.0 / 21.5. Reading 2,886 tokens 494 / 485 and 331 / 393. Experts missing for 160 tokens: about 7,000 and 23,000. OPEN: K/V of 8 bits (262k: 2.8 GB more for experts), and at 32k the way to the host in every block.

**Another length each time** (GGUFSPEED `vary=<lengths>`, `against_the_bar.py --vary <lengths>`): ALL TABLES ABOVE repeat one length, and for the session engine that hid a cost. A new length is a new graph. 256 tokens, before: E2B 15,729 with one length, 7,135 with another each time; Gemma 3 4B 8,510 / 5,304; Qwen3.5 0.8B 18,604 / 13,420. Where it went (trace, E2B): small tables uploaded with a wait for everything queued 27 %, compile 22 %. Now: tables in pages (`ContentParamBuffers`), optimizer passes without their operator left out, no sort of a graph that is in order.

**Reading with another length each round, 6caa7a14, 18:28 to 18:37, RTX 4070, against llama.cpp b13729** (`--vary 97`, 24 rounds after 4, by turns; tokens a second, ours / bar):

| Model | 40 to 136 | 256 to 352 | 900 to 996 |
|---|---|---|---|
| Gemma 4 E2B Q4_0 | 4,936 / 6,158 = **80 %** | 12,910 / 14,517 = **89 %** | 26,805 / 20,458 = **131 %** |
| Gemma 3 4B | 3,604 / 3,160 = **114 %** | 6,963 / 5,514 = **126 %** | 8,838 / 6,174 = **143 %** |
| Gemma 4 E4B | 3,302 / 3,262 = **101 %** | 7,372 / 6,520 = **113 %** | 10,262 / 8,459 = **121 %** |
| Qwen3.5 0.8B | 5,573 / 5,651 = **99 %** | 15,938 / 14,175 = **112 %** | 24,221 / 19,948 = **121 %** |
| Qwen3 4B | 4,824 / 4,570 = **106 %** | 7,123 / 7,003 = **102 %** | 8,164 / 7,652 = **107 %** |
| Mistral 7B | 3,297 / 3,365 = **98 %** | 4,275 / 4,182 = **102 %** | 4,874 / 4,456 = **109 %** |

14 of 18 at 100 % or more. Behind: E2B's short questions, by 2 to 4 ms; compiling the graph for the new length is probably most of that (estimated from a trace, not measured by itself). IDEA: one compiled graph for all lengths.

### 2027-01-01: 33 to 64 rows too (941c2c63)

The warps of a group fill and read one ring together and share the rows: three warps of 16 rows, or two of 32. us a product, before -> now, 48 / 64 rows: gate and up 3072 -> 2 x 8192 113 -> 96 / 125 -> 101; 4096 -> 2 x 14336 218 -> 206 / 236 -> 231; down 8192 -> 3072 68 -> 60 / 76 -> 69; 3072 -> 3072 38 -> 27 / 44 -> 30. Q4_K only: Q6_K, unpacked by every warp, 11 to 25 % slower in five forms; Q4_K with K = 14336 and 48 rows slower too (126 -> 146).

**The table before** (342f2ec5, 11:03 to 11:32), 41 of 44 at 100 % or more, the lowest 98 %:

| Model | Reading 256 | Reading 4,000 | Writing behind 256 | Writing behind 4,000 |
|---|---|---|---|---|
| Gemma 3 4B | 8,388 / 5,811 = **144 %** | 8,984 / 7,554 = **119 %** | 153.3 / 144.3 = **106 %** | 144.4 / 136.5 = **106 %** |
| Gemma 4 E2B | 15,437 / 14,686 = **105 %** | 27,728 / 23,895 = **116 %** | 222.4 / 215.7 = **103 %** | 212.7 / 205.6 = **103 %** |
| Gemma 4 E4B | 8,847 / 6,513 = **136 %** | 10,569 / 9,653 = **109 %** | 126.6 / 115.4 = **110 %** | 122.4 / 111.2 = **110 %** |
| Qwen3 4B | 8,015 / 7,496 = **107 %** | 7,396 / 6,909 = **107 %** | 155.1 / 146.8 = **106 %** | 128.4 / 119.4 = **108 %** |
| Mistral 7B | 4,873 / 4,583 = **106 %** | 4,661 / 4,294 = **109 %** | 99.2 / 97.9 = **101 %** | 89.0 / 86.5 = **103 %** |
| Ministral 3 3B | 9,770 / 8,909 = **110 %** | 9,160 / 8,631 = **106 %** | 186.1 / 164.6 = **113 %** | 157.6 / 140.2 = **112 %** |
| Llama 3.2 3B | 10,356 / 9,551 = **108 %** | 9,899 / 8,951 = **111 %** | 196.6 / 190.9 = **103 %** | 163.1 / 159.3 = **102 %** |
| SmolLM2 1.7B | 16,409 / 14,930 = **110 %** | 16,774 / 13,080 = **128 %** | 349.8 / 329.6 = **106 %** | 220.9 / 214.4 = **103 %** |
| Qwen3.5 0.8B | 17,891 / 12,537 = **143 %** | 24,454 / 24,955 = **98 %** | 517.8 / 506.1 = **102 %** | 483.6 / 469.3 = **103 %** |
| Qwen2.5 1.5B | 17,919 / 15,835 = **113 %** | 18,410 / 16,521 = **111 %** | 348.8 / 336.0 = **104 %** | 304.1 / 289.6 = **105 %** |
| Qwen3.5 9B | 3,763 / 2,908 = **129 %** | 4,026 / 4,102 = **98 %** | 81.4 / 82.3 = **99 %** | 79.4 / 79.5 = **100 %** |

**Short prompts, reading, Qwen3 4B on the RTX 4070, 2027-01-01, 02:22 to 02:28** (12 rounds a turn, 8 tokens written; a2c6dea5 for 16, 32 and 100 tokens, 6e9703a0 for the others): 16 tokens 1,611 / 1,668 = **97 %**, 24: 2,217 / 2,475 = 90 %, 32: 2,819 / 2,894 = **97 %**, 40: 3,134 / 3,373 = 93 %, 48: 3,657 / 3,758 = **97 %**, 64: 4,561 / 4,497 = **101 %**, 100: 5,131 / 5,094 = **101 %**, 256: 7,766 / 7,403 = **105 %**. At 01:19, before the section "Short prompts from memory": 91 / 82 / - / 83 / - / 94 / 99 %. Before, 12-30: 16 tokens 922 / 1,768 = 52 %, 40: 1,988 / 3,376 = 59 %, 100: 4,147 / 5,135 = 81 % (1e6d4117). Since 3394433b 16 tokens read at 1,561 and 40 at 2,160 at a context of 2,048 (88 and 64 % of the same bar).

### 2027-01-02, morning: Qwen3.5 0.8B writes in Chrome (RTX 4070, Tuvok)

`Qwen35_08B_ChatSpeed_Benchmark` (128 tokens written), `Qwen35_08B_Token_ByKernel_Benchmark` (256, a story) and, on CUDA, `GGUFSPEED` and the new `GGUFDRAWS`. 124 GB free on F:.

| | Chrome before | Chrome now | CUDA now | Chrome / CUDA |
|---|---|---|---|---|
| reads 256 | 5,818 | 6,489 (3,416 to 7,089: one launch more or less) | 18,559 | 35 % |
| reads 4,000 | 9,807 | 9,778 | 24,609 | 40 % |
| writes behind 256, best token | 293.6 | 377.4 | 544.6 | **69 %** (54 %) |
| writes behind 4,000, best token | 305.8 | 350.7 | 505.3 | **69 %** (60 %) |
| writes a story, drawn (top-p 0.95, temperature 0.8, penalty 1.1) | 137 | 337 | 460.5 (320.3 before) | **73 %** |

1. **Q5_K for one token on packed dot products, inputs in 8 bits** (`PackedTokenQ5K`): 28.4 -> 12.8 us and 10.5 -> 5.8 us, 18 of each a token. 2.75 -> 2.54 ms a token, the steps one behind the other.
2. **The four products of a delta net in one launch** (`PackedDelta`; two large in Q4_K or Q5_K, two small in Q8_0): 2.54 -> 2.43 ms. Needs 10 storage buffers.
3. **Drawn tokens run a step ahead in models with running states too** (until now only their best token did). Every 16th step keeps the states and the logits; a draw that the device leaves to the host goes back to them and runs on again.
4. **The device draws from up to 4,096 tokens** (`DeviceSampler.Wide.cs`; 64 until now). An answer in plain language has many likely tokens: 42 of 256 draws of that story went to the host (67 of 256 on CUDA with its text), each reads 248,320 logits back, some 33 ms in the browser, and throws the step ahead away.
   This was the largest loss by far, and no benchmark with the best token shows it. Gemma 3 4B, Gemma 4 E4B (none of 256 draws) and the batch engine (draws from whole rows already) write as before.
   On CUDA 3 without 4 was SLOWER than neither (223 against 320 tokens a second), 3 with 4 is 460.
5. The host's own draw (`TextGenerationSampler`) added up in single precision: behind some hundred tokens the nucleus ended up to three tokens early, 2E-4 of its mass. Found by comparing; it adds up in double precision now.

**No gain: read-only bindings.** Every storage buffer is bound `read_write`. Written as `read` where a kernel only reads (48 of 50 shaders), a step takes as long as before (2.52 ms both ways): on D3D12 no launch of a step overlaps another, since each writes a buffer that an earlier one wrote. Only joining work in ONE launch helps.

**What is left:** the card needs 2.42 ms a token, the chat 2.57 to 2.84. Drawing takes 0.4 ms in Chrome and 0.28 ms on CUDA.
