# Qwen4 (GGUF arch "qwen4exp") - implementation spec

Lore 2026-12-21. Sources: llama.cpp `src/models/qwen4exp.cpp` (MIT; Unsloth's tree b13171), the GGUF header of
unsloth/Qwen4-35B-A3B-GGUF UD-Q4_K_XL, and the numpy reference `tools/qwen4exp-ref/qwen4exp_ref.py`.

**Proof of this spec:** the numpy reference matches llama.cpp to 0.0003 in log-probability (top 20, 10-token
prompt) on an F32 cut of the real model (blocks 0, 1, 3 + the PLE table, `make_truncated_gguf.py --pick 0,1,3
--f32`). Each convention below was red-checked by flipping it in the reference: the smallest change moved the
result by 0.055 (180x the match), most by far more. On the quantized file llama.cpp's CPU path agrees only to
about 0.05-0.2: ggml quantizes the ACTIVATIONS to the weight's dot type (Q8_0 / Q8_K / BF16) in every matmul,
so a quantized llama.cpp run is a cross-check, never a float oracle. Not covered by the proof: context past
the all-fit limit (QSA), the MTP block, vision, blocks other than 0/1/3 (same code, different weights; the
full 40-block run gives " Paris" at -1.23 vs llama's -1.11 with the same top-20 set).

## Model (Qwen4-35B-A3B)
41 blocks = 40 trunk + 1 MTP block (`nextn_predict_layers` = 1, blk.40 + `blk.40.nextn.*`). n_embd 2048, vocab
248320, tokenizer gpt2 / pre "qwen4", no BOS. Files: split GGUF (file 2 holds only `per_layer_token_embd`),
mmproj (qwen3vl_merger), MTP/dflash drafter (arch "dflash"). Types: F32 F16 BF16 Q8_0 Q4_K Q5_K Q6_K IQ4_NL.
`attention.recurrent_layers[il]` true = Gated DeltaNet block, false = full attention (every 4th: 3, 7, ... 39).
There are NO layer norms and no output_norm: hyper-connections do that job.

## Forward (T tokens; weights W[n_out, n_in] = ggml ne [n_in, n_out])
```
x   = token_embd[tokens]                         [T, 2048]
res = 4 copies of x                              [T, hc=4, 2048]
ple = PLE rows (below)                           [T, 2048]
for il in 0..39:
    if il in ple.layers (only 1):  res = PLE(ple, res)
    cur, inj = HCmix(res, blk.il.hc_attn_*)
    cur = GDN(cur) or ATTN(cur)
    res = res + cur[:, None, :] * 2*sigmoid(inj)[:, :, None]
    cur, inj = HCmix(res, blk.il.hc_ffn_*)
    cur = FFN(cur)
    res = res + cur[:, None, :] * 2*sigmoid(inj)[:, :, None]
cur, _ = HCmix(res, output_hc_*)                 (no inject rows; this IS the output norm)
logits = output.weight @ cur
```

### HCmix(res, p)  (rms eps = attention.layer_norm_rms_epsilon = 1e-6)
```
xn   = rmsnorm(res, per stream over 2048) * gamma       gamma = p_norm.weight [8192] as [hc, 2048]; (1+w) is folded in
xn   = flat [T, 8192]
li   = (p_down_inject @ xn) / hc                        [T, 260]; lo = li[:, :256], inj = li[:, 256:]
       (head: p_down [8192->256] only, lo = (p_down @ xn) / hc, no inj)
gate = p_up @ silu(lo)                                  [T, 8192]
cur  = mean over the hc streams of xn * sigmoid(gate)   [T, 2048]
```

### GDN (qwen35's Gated DeltaNet, see qwen35-qwen3next-arch-spec-2026-07-14.md) - three differences
- merged projections: `attn_qkv_gate` [2048->12288] = rows [qkv 8192 | z 4096]; `ssm_beta_alpha` [2048->64] =
  rows [beta 32 | alpha 32]. (Separate attn_qkv/attn_gate, ssm_beta/ssm_alpha are the fallback names.)
- output gate is `rmsnorm(scan) * ssm_norm * SIGMOID(z)` (qwen35: silu).
- bias tensor is named `ssm_dt.bias`.
Everything else as qwen35: conv k=4 + SiLU over [q|k|v], L2 norm of q and k, k-head = v-head % 16, q scaled by
1/sqrt(128), g = softplus(alpha + dt) * ssm_a, beta = sigmoid, then `ssm_out`.

### ATTN (as qwen35's gated attention)
attn_q [2048->8192] = per head [q 256 | gate 256]; 16 heads, 2 KV heads (head h reads KV h/8), head dim 256.
q, k: per-head RMSNorm with attn_q_norm / attn_k_norm, then RoPE (NeoX pairs (i, i+32) over the first 64 dims,
base 1e7; IMROPE sections [11,11,10,0], for text all sections carry the token position). Causal softmax
attention, scale 1/16. out * sigmoid(gate) -> attn_output [4096->2048].
QSA indexer (`blk.N.indexer.*`, compress ratio 4, top_k 2048): scores blocks of 4 cells and attends the top
512 blocks plus the incomplete tail. While the context has <= 512 complete blocks every block is kept
(llama.cpp's all-fit path) = plain dense attention. Dense is exact to 2,051 tokens; past that the indexer is
REQUIRED. BUILT 2026-12-22: `BlockSelect` (Kernels/SparseAttentionKernels.cs) lists the blocks, FusedAttention reads them (input `key_blocks`).
```
raw_t   = indexer.k_proj @ x_t                         [128], x = the attention block's input
key_b   = rope(rmsnorm(mean of raw over 4b..4b+3) * indexer.k_norm, position 4b)       64 rotated dims, base as the attention's
q_t     = rope(rmsnorm(indexer.q_proj @ x_t, per head) * indexer.q_norm, position t)   [4 heads, 128]
score   = sum over the heads of max(0, q . key_b) / sqrt(128)
```
Position t sees the (t + 1) // 4 blocks that end at or before it, keeps the 512 best (equal scores: the lower block, llama.cpp cmp_top_k), and
always attends its last (t + 1) % 4 positions. PROVEN against llama.cpp (CPU, no flash attention), largest log-probability difference in its top 20:
real blocks 0, 1, 3 as F32: 1.4e-4 at 3,000 tokens (2.4e-2 when everything is attended), 3.8e-4 at 2,600 (5.0e-3), 3e-5 at 1,900 (below the limit);
the tiny model with a budget of two blocks, every length from 11 to 30: at most 0.005 (its CPU path quantizes activations), 0.014-0.064 without the
selection from 12 on. Fixtures: `make_qsa_fixture.py` (logits and lists), `make_qsa_attention_fixture.py` (the attention step alone).

### FFN = MoE + shared expert (no biases anywhere)
```
p    = softmax(ffn_gate_inp @ x)                 over all 256 experts
sel  = top 8 of p;  w = p[sel] / sum(p[sel])
moe  = sum_e w_e * down_e @ (silu(gate_e @ x) * (up_e @ x))        expert e = slice e of ffn_*_exps [.., 256]
sh   = ffn_down_shexp @ (silu(ffn_gate_shexp @ x) * (ffn_up_shexp @ x))
out  = moe + sh * sigmoid(ffn_gate_inp_shexp . x)                  one scalar gate per token
```

### PLE (per-layer n-gram hash embedding; layer 1 only)
Rows, host side (uint64 wraparound): ctx = [t_i, t_{i-1}, t_{i-2}]; a missing predecessor, or anything at or
before an EOS (`ple.eos_token_id`) in the window, reads as EOS; the token's own EOS does not cut.
```
for n in 2..ngram_size(3):  mixed = (ctx[0]*m[0]) ^ ... ^ (ctx[n-1]*m[n-1])        m = ple.layer_multipliers
    for g in 0..7:  h = (n-2)*8 + g;  row[h] = mixed % head_vocab_sizes[h] + head_offsets[h]
ple[t] = concat over h of per_layer_token_embd[row[h]]            16 x 128 = 2048
```
Table: 160,003,584 rows x 128, IQ4_NL, 11.5 GB: 16 rows per token, read on demand, never resident whole.
(A K-quant table is stored row-paired, ne0 = 256: stored row r = rows 2r, 2r+1.)
```
key   = gnorm(ple_key @ ple, ple_norm_key)        [T, 4, 2048]   gnorm = per-stream rmsnorm * gamma[4, 2048]
query = gnorm(res, ple_norm_query)
s     = sum(key * query, over 2048) / sqrt(2048)  [T, 4]
gate  = sigmoid(sign(s) * sqrt(max(|s|, 1e-6)))
gated = (ple_value @ ple)[:, None, :] * gate[:, :, None]
conv  = silu(depthwise causal conv over the 8192 channels of gnorm(gated, ple_norm_conv), kernel 4, DILATION 3)
        out[t, c] = sum_k w[c, k] * x[t - (3 - k)*3, c]      (history 9 tokens, zero before the start)
res   = res + gated + conv
```
Decode state: the last 9 rows of the conv input [9, 8192], and the last 2 tokens for the hash.

## Per-step state for KV-cache decode
GDN blocks: conv history [3, 8192] + scan state [32, 128, 128] (as qwen35). Attention blocks: K/V (after
norm + RoPE). PLE block: conv history [9, 8192]. Host: previous 2 token ids.

## Not built yet
QSA indexer (context past ~2K), MTP block and dflash drafter (speculative decoding only), mmproj vision,
expert residency for 12 GB cards (Tuvok).

## Port status (Lore + Tuvok, 2026-12-21 22:25, branch lore/qwen4exp) - READ THIS FIRST WHEN RESUMING
Done and proven:
- Reference + fixture (above). Routing trace for Tuvok's expert cache: `_qwen4_ref_dump/traces/csharp-moe-2000tok.npy`.
- Library: qwen4exp routing in `GGUF/GGUFGraphBuilder.cs` (isHC branches, AddHCMix, AddPle, shared expert, trunk =
  block_count - nextn_predict_layers); ops HCExpand/HCNorm/HCGate/HCMix/HCCombine (`Kernels/HyperConnectionKernels.cs`),
  PLEEmbed/PLEGate/PLEConv (`Kernels/PleKernels.cs`, host hash + row reads in `GGUF/PleEmbedSource.cs`), GatedDeltaNet
  `gate_sigmoid` + conv with history, MoE `act=silu` + optional biases; an expert runs once for all the tokens that picked it.
- `Qwen4Exp_TinyModel_PrefillMatchesReference`: CPU and CUDA (NV1080), largest logit error 2e-6.
- Every new kernel at the real dimensions against the host (`MLTestBase.Qwen4KernelTests`), convs also in decode-sized steps
  through `RecurrentStateCache` and around a snapshot.
- **REAL WEIGHTS on CUDA**: the quantized cut of blocks 0, 1, 3 (`_qwen4_ref_dump/qwen4-L013-q4.gguf`: Q4_K / Q5_K / Q6_K experts, Q8_0,
  BF16, F16 conv, the PLE table read from the file) gives the numpy reference's top 20 in the same order, largest log-probability
  difference 0.00035, at 12 and at 79 tokens. Recipe: DemoConsole `GGUFTOP <gguf> <ids|text:...> CUDA`, then `qwen4exp_ref.py` with the
  printed ids (PYTHONIOENCODING=utf-8).
- Split GGUF: `GGUF/GGUFSplitStream.cs` (all files as one stream, one address space); `CreateFromGGUFFileAsync` takes any one file's path;
  `GGUFModel.OpenTensorStream(name)` for the expert store. The session owns the files of a model that reads them during inference
  (`InferenceSession.ReadsGgufSource`). PLE rows: distinct, sorted, exact size, 128 reads in flight (32,768 cold rows on a SATA SSD: 0.6 s; one by one 7-8 s) (`GetTensorRowsFloat32Async`), every weight type.
- Q5_K (65 tensors, 8.8 GB of the Unsloth file) in FusedDequantMatMul / Gather / the Wasm rows. No tensor-core GEMM for it yet.
- Tokenizer `pre = qwen4` (Qwen3.5's word split + whole words first) and 65 other pre-tokenizer names (13 patterns, 12 checked): `Preprocessing/BpePreTokenizer.cs`,
  1,575 of 1,575 texts equal to llama.cpp on the full vocabulary. Chat template: `ChatFormat.Qwen4`, id by id against llama.cpp's rendering.
- Decode: the tiny model equals the reference token by token, after a prefill, after a reset and around a state snapshot, on CPU, CUDA, OpenCL,
  Velocity, WebGPU and Wasm. The 2.5e-4 seen at cursor 0 was the default BF16 K/V cache (red check: BF16 brings it back); the tests use F32. The K/V
  cache holds the attention blocks only (`GGUFGraphBuilder.GetKvCacheGeometry`). WebGL cannot run the Gated DeltaNet scan (several stores a thread).
- No capture records this graph: MoE and PLEEmbed say `DispatchDependsOnData`, and WebGPU decode capture also refuses recurrent state.

OPEN, in this order:
1. The full model on NV1080 (item 4). Experts that do not fit the card run from `ExpertStore`'s slots: `expertCacheBytes` on the GGUF loaders,
   `GgufGenerator` and the text pipeline (null = automatic, a size = that pool, 0 = all on the device). Tiny model: 3 and 2 of 32 slots give the
   resident model's bits. For the first full run pass the size (6 GB); what the automatic choice leaves free (1.5 GB) is not measured yet.
2. The prefix-reuse veto of the recurrent state has no test of its own yet.
3. Browser PLE rows (Lore; waits for a SpawnJS package from Data). MEASURED, NV1080, Chrome, 72-byte rows of a 1 GB OPFS file: a blob
   slice costs 0.9-2 ms, one by one, 32 at once or gathered in one Blob alike, so about 35 s for a 2,048-token prompt (32,768 rows) and
   15-19 ms a generated token. A read-only sync access handle in a worker: 7.7 us a row, 32,768 rows in 0.26-0.87 s round trip, 16 rows
   1.6 ms. Data builds it as `SpawnDev.SpawnJS.Toolbox.OPFSRangeReader`: `Open(IReadOnlyList<FileSystemFileHandle> files)` (one address space
   over the files), `ReadRangesAsync(long[] offsets, int count | int[] counts)` -> Uint8Array back to back, `Length`, `UsesSyncAccess`,
   `Dispose()`; it falls back to blob slices by itself. The files are needed because `OpfsModelCache` stores a download as 128 MiB parts
   (this table: about 90). ML side to write: `OpfsModelCache.OpenCachedAsync` returns a stream that also carries the reader, and
   `GGUFModel.GetTensorRowsFloat32Async` uses it (through `GGUFSplitStream`, whose parts are such streams). Until then the slow path is correct.
   Split models through the hub: done (`IModelSource.OpenGgufAsync`, `Hub/GgufModelSource.cs`).
4. Full model: needs Tuvok's expert residency (Plans/qwen4exp-expert-residency-2026-12-21.md). Then 50 greedy tokens vs llama.cpp
   top-1, and a DECODE routing trace [T,40,8] int16 for Tuvok.
5. QSA: DONE (2026-12-22, selection Lore, attention over the list Tuvok). The tiny model with a budget of two blocks equals the reference at all 30 positions in one pass
   and in five decode orders (3e-6, five lanes); real blocks 0, 1, 3 (quantized), 3,000 tokens: logits within 0.0011 over the whole vocabulary, attending everything is 0.059 off.
   State between steps: the finished keys by block, 128 values each = 1.3 KB a token over 10 layers as fp32 (160 MB at 128K tokens), and the summed inputs of the unfinished block
   (in snapshots). The key's projection is linear, so the four inputs are averaged first: one product a block instead of one a token; queries are projected only when a position
   has more blocks than it may keep. OPEN: a decode step's attention is serial over up to 2,051 keys, 1.7 ms a block on an RTX 2060 (17 ms a token): Tuvok.
6. Later: MTP / dflash, vision.

Decode speed, measured (RTX 2060, i7-4770, blocks 0, 1, 3 of UD-Q4_K_XL, fp32 K/V, all experts resident, `GGUFFORCED ... profile`, step = median of 20, 0.8 ms of it the tool's
own logits copy; 2026-12-22):

| state | after 40 tokens | at 2,900 tokens |
|---|---|---|
| master before the split attention kernel and the readback fix (461cb575 with GGUF_ATTN_SPLITKV=0) | 8.0-8.2 ms | 13.2-14.5 ms |
| master de897b5f | 8.0-8.2 ms | 8.4-8.8 ms |
| + grouped expert launches and shaped rows (Tuvok) | 7.0-7.7 ms | 7.3-7.5 ms |

- ALWAYS measure after a long prompt too: a readback of the whole buffer instead of its range cost about 15 ms a token over 40 blocks and showed only there.
- Projection to 40 blocks from the last row: about 46 ms a token, plus what expert misses cost (12.3 ms today, Plans/qwen4exp-expert-residency-2026-12-21.md). Not a measurement.
- Two medians of 13.4 and 13.8 ms among 7.3: both within a minute after a build, cause not proven. Seven runs in a row without a build, clocks and throttle reasons logged: 7.1-7.5 ms,
  no outlier. Pause between a build and a measurement.
- BlockSelect above 2,051 tokens: 0.30 -> 0.15 ms an attention block with its float projections kept as the file stores them (one row through TryF32Row); costs 25 MB over 10 blocks.

Oracle recipe (NV1080): llama-server is `C:\Users\TJ\.unsloth\llama.cpp\build\bin\Release\llama-server.exe`
(`--device none -ngl 0 --flash-attn off --spec-type none --no-mmproj-auto`, `/completion` with `n_probs`); it never
loaded CUDA from a plain shell and that is fine: use an F32 cut for exact numbers. Python: `L:\Projects\_qwen4-ref-venv`
with `PYTHONPATH=C:/Users/TJ/.unsloth/llama.cpp/gguf-py`. PMT here: `PMT_LANES=cuda,cpu PMT_FILTER=Qwen4Exp
PMT_CONSOLE_LOG=qwen4exp`, about 6 minutes a run (the publish), needs `PlaywrightMultiTest/assets/testcert.pfx`
(gitignored; copied from Yoda's tree).
