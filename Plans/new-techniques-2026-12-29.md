# New techniques from papers: what fits us (TJ's list of 2026-12-29)

TJ asked Gemini for recent work and passed the list on "to help brainstorm on new techniques"; not everything on it is needed. All eight exist. READ = I had the paper's text or a report of it with figures; FOUND = only search results, its figures are not checked.
The papers' figures were measured on their models, cards and baselines. None of them says what we would gain.

| Technique | Source | What it says | For us |
|---|---|---|---|
| Speculative decoding that stays on the card, in the browser | arXiv 2610.39761, READ in large part | Against WebLLM 3.5 to 8.6 times. Of that: better kernels 2.1 to 3.4, no reading back between tokens 1.18 to 2.23, drafts 1.13 to 1.54 (heads that need training: up to 1.32 more). Greedy only as far as I read. Weights 4 bits, activations 8 | **Yes, in two parts, see below** |
| Fewer dispatches in WebGPU | arXiv 2604.02344 and 2608.08730 (READ) | 876 -> 564 dispatches: 13.5 -> 20.6 tokens/s. Their program submits every operation by itself; 78 % of a dispatch's cost is submitting and making the command buffer | **Mostly done.** Our recorded step goes out in few submissions, and `StepFusion` joins norms, sums and gates (their list: RMSNorm, MLP gate, K with V projection). Left: our share per dispatch in Chrome is to be measured; joining K and V projections |
| Megakernels | LMSYS, 2026-11-05 (READ) | Muse Spark Open on eight GB300: 517 -> 1,109 tokens/s, 1,450 -> 97 launches. The draft's 2.6 times come from joined launches; the article does not say that weights stay in SRAM | **Idea for CUDA, later.** A token of Gemma 3 4B is 482 nodes here, of Gemma 4 E4B 784 (before joining). Their hardware features (TMA, thread block clusters) are missing on RTX 20 to 40 |
| Speculative speculative decoding (Saguaro) | arXiv 2603.03251, FOUND | 30 % on average over the best speculative decoding | Later: needs spare computing power beside the target model |
| Transform coding of the K/V store (AATC) | arXiv 2608.14191, FOUND (5.8 times not confirmed); also kvtc 2511.01815 and RDKV 2605.08317 | Bits given by what the error does to attention | **Candidates for the TurboQuant comparison** (`turboquant-chat-models-2026-12-28.md`): same measurement, against fp32 |
| RoCoKV | arXiv 2611.25433, FOUND | Throws old K/V rows away in long reasoning | Not as a default: it removes what the model has read. Perhaps a choice for very long reasoning, after measuring |
| Static memory in the browser (LlamaWeb) | arXiv 2605.20706, FOUND | 29 to 33 % less peak memory; 41 and 49 % is how much MORE Transformers.js and WebLLM took | Partly there (recorded steps have fixed buffers). To do: our peak in Chrome with a 4B model against theirs |
| Forcing-KV | arXiv 2605.09681, FOUND | 1.35 to 1.5 times, up to 2.82 at 1080p, 30 % less store | Not now: for video models that work frame after frame; ours (LTX, Wan) do not |

## What gets built

1. **No waiting for the token before the next step.** Data is on it (branch data/step-ahead). The paper keeps two command buffers of several steps on the way, with the end mark, the position and the chosen tokens in a small buffer on the card. Our loss today: 3.4 to 4 ms of a token's 15 to 33 in Chrome (Data).
2. **Drafts from the text itself** (`SpeculativeGenerator` needs a second model today). Look for earlier places in the chat, the page or the code where the last few words occurred, and check what followed there in one step of several rows. No extra download. It pays where text repeats (code, summaries, answers about
   a document), and next to nothing in free prose; their adaptive control was up to 7 % slower than no drafts in the worst case, so it must switch itself off. Desktop and browser.
   - Rule: the answer has the same tokens as without drafts. In the paper 69 to 99 of 220 answers did when the order of sums was not fixed. We have the means (`FusedDequantMatMul.RowsAlike`, made for Qwen4's drafts), but it costs speed: Row16 is off with it. So first a Row16 for 2 to 8 rows.
   - Sampling: the standard acceptance rule, as planned in `speculative-decoding-2026-11-29.md`.
   - First step, without any kernel: count on recorded real answers how many tokens such a look-up would have got right, by kind of text. Only then build.
3. **AATC, kvtc and RDKV beside TurboQuant** when the smaller K/V store is measured.

Their 8-bit activations are the same question as `GGUF_INT8_ACT` here: TJ's decision, model by model.

# TJ's second, deeper list (2026-12-29, afternoon)

Written for ML 5.8.67, so part of it is here already. READ = the paper's own text; FOUND = search results only; OWN = read in our code.

## First: the draft models of Gemma 4 (READ, arXiv 2611.25813, Google)

Google has a small draft model for every Gemma 4 (E2B 76 M weights, E4B 77 M, 12B 400 M, 26B 430 M, 31B 500 M; Apache 2.0). It guesses a few tokens, the big model checks all in one step. Their measurements, one answer at a time:

| Model | H100, vLLM, 16 bits, guesses a round | Phone (Galaxy S26 Ultra, quantized, 3 guesses, greedy) |
|---|---|---|
| E2B | 279 -> 550 tokens/s, 1.97 (4) | 1.69; free writing 1.36, code 1.67 |
| E4B | 178 -> 415, 2.33 (9; 2.26 at 4) | 2.18; free writing 1.71, code 2.25 |
| 12B | 93.5 -> 249.7, 2.67 | |
| 26B A4B | 249 -> 334, 1.34 (other guesses want other experts) | |
| 31B | 73 -> 230, 3.14 | |

- **What it is** (paper and the header of `unsloth/gemma-4-E4B-it-GGUF/MTP/mtp-gemma-4-E4B-it-Q8_0.gguf`, 98.7 MB, 49 tensors): 4 blocks 256 wide, three with the sliding window and one that sees all. No keys and values of its own: it asks those of the big model's last such blocks, always from the same position. Input: the
  last token's embedding from the BIG model beside its last hidden state (5,120 -> 256); after each guess its own state goes back up (256 -> 2,560). Its head of 256 x 262,144 is in the file as `token_embd`; the paper's shortened head (2,048 groups) is not in this one, and gains 1 % in their table.
- **llama.cpp** has it as `gemma4-assistant` (FOUND: PR 23398, June). It was on our list of open file kinds.
- **Here already** (OWN): Qwen4's drafts (`MtpRounds`): guess, check in one step, take back, sampling too. The guessing part is new, the round is not. No running state in Gemma 4, so taking back is only the position.
- **What decides it here:** how much a check of 4 or 5 tokens costs next to a step of one. On 11-29 Qwen3 8B's cost 3 to 4 steps, and drafts made it slower. Since then the few-row kernels on tensor cores (RTX 30 and later) and the small shared kernels came. MEASURE THIS FIRST (E2B, E4B, 1 to 8 rows, CUDA and Chrome).
- The answer must be the one without drafts: `RowsAlike` switches the 16-bit rows off, so a row kernel with 16 bits for 2 to 8 rows comes before or with it.
- **The bar is measured without drafts on both sides.** Drafts do not close that gap: Unsloth can use the same draft file. Both are to be done, and the table gets a second line with drafts on both sides.
- Browser: 99 MB more to download; the per-layer table of E2B / E4B stays on the host, and the guesses are read there anyway.

## The rest

| Technique | State | For us |
|---|---|---|
| Drafts from the text (n-gram) | OWN: counting tool written, not built | Stays next; helps models without a draft model (Gemma 3, Mistral). For Gemma 4 the draft model comes first |
| 8-bit inputs on by default (`q8_1`) | OWN, measured | **No, 16 bits instead.** Of 301 tokens 2 to 10 came out differently with 8 bits, none with 16; on the RTX 2060 16 bits give 17 to 20 % (8 bits: 23 to 41 %). TJ decides on 8 bits model by model |
| Packed products of bytes in WebGPU | OWN: kernel written today, not built | On its way. Subgroups: our browser kernels still add up through group memory; to be tried for norms and rows, never assuming 32 lanes |
| Output that must fit a form (JSON, tool calls; XGrammar, llguidance) | OWN: nothing like it here. XGrammar 2: arXiv 2601.04426, FOUND | **Yes, a real gap.** A small model cannot write a broken tool call then. Own design in C#; the masks are made on the host. Ask Data what SpawnDev.AI needs |
| Longest time to think | OWN: no limit here | Small and useful: a limit of thinking tokens. The trick with "Wait" was shown on one 32B model |
| Skipping steps in image and video models (First-Block Cache, Spectrum, TaylorSeer) | OWN: Wan 2.2 has MagCache. Spectrum FOUND: up to 4.79 (FLUX.1), 4.67 (Wan 2.1) | Pays with 30 to 50 steps, hardly with models made for 4 to 8. It changes the picture: a choice for the user, never the default. After the chat models |
| Sparse attention for video (SpargeAttn, Radial, SVG) | FOUND: SpargeAttn 1.83 on Mochi, one card | Same: changes the result. Radial's longer videos need a trained addition. Later |
| FlashAttention-4 | FOUND: 1.3 over cuDNN on B200 | Its gain comes from Blackwell. A cheaper exp() in our own attention: measure before believing in it |
| Drafts from an early pass of looped models | READ in part: LoopSkim 1.5 to 1.6 on Ouro without training; up to 7.5 with training | **Not for Dory at two passes.** Only 24 of its 52 blocks repeat: a guess with one pass costs 12.4 ms, the whole token 18.1. With four passes (29.2 ms) perhaps |
| Gated delta nets, Mamba, looped models, 1- and 2-bit files, experts read from disk | OWN: all here | Done (Mamba-3 and RWKV-7 not checked) |
| Rotations for MXFP4 (BRQ, MR-GPTQ) | FOUND, real | For those who MAKE model files; we read them |
| Look-up tables on the processor (T-MAC) | FOUND: 2.8 times llama.cpp for a 2-bit Llama 2 7B | Later, with the Velocity backend |
| Training in little memory (APOLLO) | not checked | Later, with the training work |
| LaCT, SmolVLM2, Gemma 3 270M | not checked | No need seen now |
| "2x slower prompt reading than Ollama" | an old figure (5.8.6) | The current ones are in `fast-enough-2026-12-29.md` |

The list's figures for looped models (2.42 and 4.81) were not found in any paper.

## Output that must fit a form: what SpawnDev.AI needs (Data, 12-29)

- A real gap: Ollama's `format` ("json" or a schema) and OpenAI's `response_format` in chat completions are ignored without a word today; `/v1/responses` refuses with an error. Ollama forces the form, so we are behind our own bar. Wanted, but after the speed work.
- Handed over: a JSON schema as text. Three cases: any valid JSON; JSON by one schema; tool calls (names, each with the schema of its arguments). For tool calls the rule begins only when the model starts a call: its start mark is known to ML's reply reader.
- With steps ahead (Data's idea): the model chooses freely and the host checks the token; only when it breaks the form is that one choice repeated with the forbidden tokens left out. Needs the logits of the step before the last or that step again, and running states put back.
- First count: how many tool calls of our supported models are broken today (in Data's plan).

## What a dispatch costs in WebGPU (Data, 12-29, Node with Dawn on D3D12, RTX 4070; Chrome not yet)

1,024 tiny dispatches in 2 submissions: 5 to 9 us each with the card's work, 3 to 5 us of it on the page's side. One submission each: 58 to 72 us. So submitting is over 90 % there, as in the paper, and our recorded steps with few submissions pay little.

## Gemma 4 drafts: the design (12-29, 16:10; llama.cpp's `src/models/gemma4-assistant.cpp`, MIT, read for it)

- **They can pay (GGUFROWS, RTX 4070, steps not recorded, behind 256 tokens):** a step of 2 to 8 tokens costs 1.35 to 1.41 steps of one with E2B (16.4 to 17.2 ms), 1.39 to 1.44 with E4B (22.1 to 22.8), 1.58 to 1.64 with Qwen3 4B (16.3 to 16.9), and all 8 rows choose the same token as alone. With "exact" rows it grows with every row (E4B 24.1 for two, 78.8
  for eight), so drafts run without `RowsAlike`. **But a recorded step of one takes 11 ms with E4B and 6 with E2B: the check step has to be recorded too**, one recording for each number of rows (2 to 5), or E2B gains nothing.
- **The draft's graph:** x = target's embedding of the token * sqrt(target's width); h = target's hidden state; `nextn.pre_projection`(concat(x, h)). Each of 4 blocks: attn_norm, Q, attn_q_norm by head, RoPE, attention (scale 1, only Q), post_attention_norm, + ; ffn_norm, GELU gate * up, down, post_ffw_norm, + ; * layer_output_scale. Then output_norm;
  logits = own token_embd (tied, no soft cap); next h = `nextn.post_projection`(output_norm(..)). RoPE factors on the global block.
- **K/V:** a block with the window reads the target's block n - 2, the one without n - 1, which for E2B and E4B share others' rows: `KvSourceLayer(target, n - 2 / n - 1)`. The same position for every draft of a round. llama.cpp: `n_past`, so the position of the token that is not in the store yet, and only stored rows are visible. **To settle by measuring how many
  drafts are right:** that position or the one before, and the hidden state after or before the target's final norm (the paper says after).
- **In our code:** `kv_shared` with `layer` is already there for a block that reads another's store (`GraphExecutor`, FusedAttention intercept). New: an attribute for a store of ANOTHER model (rows = DecodePastLen, none of the query's own; K and V inputs only stand for a shape). The draft file as its own `InferenceSession` with one input [1, 1, 2 * width], the embedding
  row by `FusedDequantGather` from the target's table. `MtpRounds` keeps the round; what it asks the block for (first draft, next draft, keep, take back) becomes an interface with two makers, and the check step (`CheckGraph`, `Checks`, `TopChance`) moves out of `MtpBlock`.
- llama.cpp drafts 3 tokens a round by default and stops at no chance. Theirs had no draft right with K/V in q8_0 (a bug of theirs). Ours: `Sure`, `Most` as for Qwen4, to be measured.
- **Order:** graph and loader with a tiny made-up pair of models against a host reference; real files, share of right drafts; rounds in `GgufGenerator`; recorded check steps on CUDA; then the browser (bar there: more than 73.5 tok/s with E2B).
