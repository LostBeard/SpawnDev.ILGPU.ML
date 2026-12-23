"""Seeded tiny synthetic Qwen4 (qwen4exp) GGUF + the numpy reference's expected values: the PMT fixture.

Real structure, toy sizes: n_embd 64, 4 hyper-connection streams, 4 blocks (0-2 Gated DeltaNet, 3 gated full
attention), PLE on block 1 (16 n-gram heads, 64 rows each), 8 experts top 2 + a shared expert, vocab 512.
Mostly F32 (exact oracle); token_embd is IQ4_NL, output.weight and most expert tensors Q8_0, two
hc_*_down_inject Q4_K, so the quantized paths run inside the real graph. Quantized tensors are seeded random
VALID blocks (no quantizer involved); the reference dequantizes them with gguf-py, so it stays exact.

  python make_synthetic_gguf.py --out-dir <SpawnDev.ILGPU.ML.Demo/wwwroot/test-models>
writes qwen4exp-tiny.gguf and qwen4exp-tiny.expected.json (prompt of 12 tokens with an EOS inside the n-gram
window; the logits of every position, for the decode-one-token-at-a-time check; per-block residual statistics
so a test names the first wrong block; the PLE rows and the routed experts).
"""
import argparse, json, os, sys
import numpy as np
import gguf
from gguf import GGMLQuantizationType as Q, GGUFValueType as V
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qwen4exp_ref as R

ap = argparse.ArgumentParser(); ap.add_argument('--out-dir', required=True); ap.add_argument('--seed', type=int, default=4)
ap.add_argument('--mtp', action='store_true', help='another model, qwen4exp-tiny-mtp: an MTP block behind the trunk, and a sparse attention that selects from 12 tokens on')
ap.add_argument('--wide', action='store_true', help='another model, qwen4exp-wide: 256 values wide, every expert Q4_K, so that the kernels that run several experts in one launch take it; sparse attention selects from 12 tokens on. No expected values')
a = ap.parse_args()
rng = np.random.default_rng(a.seed)
A = 'qwen4exp'
E, HC, LR, NB, VOC = 256 if a.wide else 64, 4, 16, 4, 512               # n_embd, streams, hc low rank, blocks, vocab
KH, VH, S, CK = 2, 4, 16, 4                           # GDN k-heads, v-heads, head dim, conv kernel
H, KV, HD, NROT = 2, 1, 32, 16                        # attention heads, kv heads, head dim, rotated dims
NE, NU, FF = 8, 2, 256 if a.wide else 32              # experts, used, expert hidden
NGRAM, PER, PK, PD = 3, 8, 4, E // 16                 # PLE: n-gram size, heads per n-gram, conv kernel, head dim
IH, ID = 2, 16                                        # indexer heads / key length (tensors only; dense below the all-fit limit)
EOS = 3
MTP = int(a.mtp); TOPK = 8 if MTP or a.wide else 2048
RECR = [True, True, True, False] + [False] * MTP
out = os.path.join(a.out_dir, 'qwen4exp-wide.gguf' if a.wide else 'qwen4exp-tiny-mtp.gguf' if MTP else 'qwen4exp-tiny.gguf')
w = gguf.GGUFWriter(out, arch=A)
w.add_name('qwen4exp-tiny (synthetic test model)')
u32 = lambda k, v: w.add_uint32(f'{A}.{k}', v)
u32('block_count', NB + MTP); u32('context_length', 4096); u32('embedding_length', E)
u32('attention.head_count', H); u32('attention.head_count_kv', KV)
w.add_array(f'{A}.rope.dimension_sections', [6, 5, 5, 0]); w.add_float32(f'{A}.rope.freq_base', 1e7)
w.add_float32(f'{A}.attention.layer_norm_rms_epsilon', 1e-6)
u32('expert_count', NE); u32('expert_used_count', NU); u32('attention.key_length', HD); u32('attention.value_length', HD)
u32('expert_feed_forward_length', FF); u32('expert_shared_feed_forward_length', FF); u32('nextn_predict_layers', MTP)
u32('ssm.conv_kernel', CK); u32('ssm.state_size', S); u32('ssm.group_count', KH); u32('ssm.time_step_rank', VH); u32('ssm.inner_size', VH * S)
w.add_array(f'{A}.attention.recurrent_layers', RECR); u32('full_attention_interval', 4); u32('rope.dimension_count', NROT)
u32('hyper_connection.count', HC); u32('hyper_connection.low_rank', LR)
u32('attention.indexer.head_count', IH); u32('attention.indexer.key_length', ID); u32('attention.indexer.top_k', TOPK)
w.add_array(f'{A}.attention.compress_ratios', [0 if r else 4 for r in RECR])
w.add_array(f'{A}.ple.layers', [1]); u32('ple.ngram_size', NGRAM); u32('ple.heads_per_ngram', PER); u32('ple.conv_kernel', PK)
u32('ple.eos_token_id', EOS); u32('embedding_length_per_layer_input', PD)
if MTP: u32('ple.image_token_id', 7)       # the pictures' places (PAD below)
NHEADS = (NGRAM - 1) * PER
voc = [61 + 2 * h for h in range(NHEADS)]             # distinct sizes, so mod and offset both matter
offs = [int(sum(voc[:h])) for h in range(NHEADS)]
w.add_key_value(f'{A}.ple.layer_multipliers', [23703573157769, 20109073645365, 8052911324071], V.ARRAY, sub_type=V.UINT64)
w.add_key_value(f'{A}.ple.head_offsets', offs, V.ARRAY, sub_type=V.UINT64)
w.add_key_value(f'{A}.ple.head_vocab_sizes', voc, V.ARRAY, sub_type=V.UINT64)
w.add_string('tokenizer.ggml.model', 'gpt2'); w.add_string('tokenizer.ggml.pre', 'qwen4')
w.add_array('tokenizer.ggml.tokens', [f't{i}' for i in range(VOC)]); w.add_array('tokenizer.ggml.token_type', [1] * VOC)
w.add_array('tokenizer.ggml.merges', ['t 0']); w.add_uint32('tokenizer.ggml.eos_token_id', EOS)
w.add_bool('tokenizer.ggml.add_bos_token', False)

def f32(name, n_out, n_in=None, scale=None, mean=0.0):
    shape = (n_out,) if n_in is None else (n_out, n_in)
    sc = scale if scale is not None else (1.0 / np.sqrt(n_in) if n_in else 1.0)
    w.add_tensor(name, (mean + sc * rng.standard_normal(shape)).astype(np.float32))

def raw(name, shape, qt):
    """Seeded random valid blocks of a quantized type; shape is numpy order (..., ne0)."""
    blk, tsz = gguf.GGML_QUANT_SIZES[qt]
    nb = int(np.prod(shape)) // blk
    b = rng.integers(0, 256, size=(nb, tsz), dtype=np.uint8)
    def half(col, lo, hi):   # an fp16 scale in [lo, hi], random sign
        v = (rng.uniform(lo, hi, nb) * rng.choice([-1.0, 1.0], nb)).astype(np.float16)
        b[:, col:col + 2] = v.view(np.uint8).reshape(nb, 2)
    if qt == Q.Q8_0: half(0, 0.0006, 0.0014)
    elif qt == Q.IQ4_NL: half(0, 0.0006, 0.0014)
    elif qt == Q.Q4_K: half(0, 2e-4, 5e-4); half(2, 2e-4, 5e-4)
    else: raise ValueError(qt)
    w.add_tensor(name, b.reshape(*shape[:-1], shape[-1] // blk * tsz), raw_dtype=qt)

def lin(name, n_in, n_out, qt=None):
    if qt is None: f32(name + '.weight', n_out, n_in)
    else: raw(name + '.weight', (n_out, n_in), qt)

raw('token_embd.weight', (VOC, E), Q.IQ4_NL)
raw('output.weight', (VOC, E), Q.Q8_0)
f32('output_hc_norm.weight', HC * E, scale=0.1, mean=1.0); lin('output_hc_down', HC * E, LR); lin('output_hc_up', LR, HC * E)
f32('per_layer_token_embd.weight', sum(voc), PD, scale=1.0)
for il in range(NB + MTP):
    p = f'blk.{il}'
    if il == NB:
        f32(f'{p}.nextn.hnorm.weight', HC * E, scale=0.1, mean=1.0); f32(f'{p}.nextn.enorm.weight', E, scale=0.1, mean=1.0); lin(f'{p}.nextn.eh_proj', 2 * E, E, Q.Q8_0)
        f32(f'{p}.nextn.hc_head_norm.weight', HC * E, scale=0.1, mean=1.0); lin(f'{p}.nextn.hc_head_down', HC * E, LR); lin(f'{p}.nextn.hc_head_up', LR, HC * E)
    for k in ('attn', 'ffn'):
        f32(f'{p}.hc_{k}_norm.weight', HC * E, scale=0.1, mean=1.0); lin(f'{p}.hc_{k}_up', LR, HC * E)
        lin(f'{p}.hc_{k}_down_inject', HC * E, LR + HC, Q.Q4_K if (il in (0, 2) and k == 'ffn') else None)
    if RECR[il]:
        C = 2 * KH * S + VH * S
        lin(f'{p}.attn_qkv_gate', E, C + VH * S); lin(f'{p}.ssm_beta_alpha', E, 2 * VH); lin(f'{p}.ssm_out', VH * S, E)
        f32(f'{p}.ssm_conv1d.weight', C, CK, scale=0.5)
        w.add_tensor(f'{p}.ssm_dt.bias', rng.uniform(-1, 1, VH).astype(np.float32))
        w.add_tensor(f'{p}.ssm_a', (-np.exp(rng.uniform(-2, 0.5, VH))).astype(np.float32))
        f32(f'{p}.ssm_norm.weight', S, scale=0.1, mean=1.0)
    else:
        lin(f'{p}.attn_q', E, 2 * H * HD); lin(f'{p}.attn_k', E, KV * HD); lin(f'{p}.attn_v', E, KV * HD); lin(f'{p}.attn_output', H * HD, E)
        f32(f'{p}.attn_q_norm.weight', HD, scale=0.1, mean=1.0); f32(f'{p}.attn_k_norm.weight', HD, scale=0.1, mean=1.0)
        lin(f'{p}.indexer.q_proj', E, IH * ID); lin(f'{p}.indexer.k_proj', E, ID)
        f32(f'{p}.indexer.q_norm.weight', ID, scale=0.1, mean=1.0); f32(f'{p}.indexer.k_norm.weight', ID, scale=0.1, mean=1.0)
    if il == 1:
        lin(f'{p}.ple_key', E, HC * E, Q.Q4_K if a.wide else None); lin(f'{p}.ple_value', E, E, Q.Q4_K if a.wide else None)
        for k in ('key', 'query', 'conv'): f32(f'{p}.ple_norm_{k}.weight', HC * E, scale=0.1, mean=1.0)
        f32(f'{p}.ple_conv1d.weight', HC * E, PK, scale=0.5)
    f32(f'{p}.ffn_gate_inp.weight', NE, E, scale=1.0)       # sharp router: clear top-k margins
    f32(f'{p}.ffn_gate_inp_shexp.weight', E, scale=1.0 / np.sqrt(E))
    q = Q.Q4_K if a.wide else None if il == 1 else Q.Q8_0
    for k, shp in (('gate', (NE, FF, E)), ('up', (NE, FF, E)), ('down', (NE, E, FF))):
        if q is None: w.add_tensor(f'{p}.ffn_{k}_exps.weight', (rng.standard_normal(shp) / np.sqrt(shp[-1])).astype(np.float32))
        else: raw(f'{p}.ffn_{k}_exps.weight', shp, q)
    q = Q.Q4_K if a.wide else None      # wide: 0.8 MB a block as fp32
    lin(f'{p}.ffn_gate_shexp', E, FF, q); lin(f'{p}.ffn_up_shexp', E, FF, q); lin(f'{p}.ffn_down_shexp', FF, E, q)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
if a.wide: print(f'{out}: {os.path.getsize(out)} bytes'); sys.exit()

if MTP:     # the MTP block's logits at every position, from the trunk's residual one position earlier, and three drafts after the last token, each from the block's own residual
    tokens = [int(t) for t in np.random.default_rng(a.seed + 1).integers(4, VOC, 26)]; tokens[9] = EOS
    ref = R.Ref(R.Model(out)); ref.want_all = True; ref.forward(tokens); h = ref.res_after[-1]; prev = np.concatenate([np.zeros_like(h[:1]), h[:-1]])
    logits, res = ref.mtp(tokens, prev); seq, hs, drafts = list(tokens), prev, []; own = res; last = logits
    for _ in range(3):
        drafts.append(int(last[-1].argmax())); seq.append(drafts[-1]); hs = np.concatenate([hs, own[-1:]]); last, own = ref.mtp(seq, hs)
    jp = os.path.join(a.out_dir, 'qwen4exp-tiny-mtp.expected.json')
    json.dump({'model': os.path.basename(out), 'generator': 'tools/qwen4exp-ref/make_synthetic_gguf.py --mtp', 'tokens': tokens, 'drafts': drafts, 'logits': [[round(float(v), 6) for v in r] for r in logits]},
              open(jp, 'w', newline='\n'), separators=(',', ':'))
    print(f'{out}: {os.path.getsize(out)} bytes; {jp}: {os.path.getsize(jp)} bytes; drafts {drafts}')
    # the same model with two pictures among the tokens: the trunk's logits and the block's at every position
    r2 = np.random.default_rng(a.seed + 2); PAD = 7; tokens = [int(t) for t in r2.integers(8, VOC, 30)]; pictures = []
    for start, rows, cols in ((5, 2, 3), (15, 3, 2)):
        tokens[start:start + rows * cols] = [PAD] * (rows * cols); pictures.append((start, rows, cols, np.round(r2.standard_normal((rows * cols, E)) * .8, 5).astype(np.float32)))
    ref = R.Ref(R.Model(out)); ref.want_all = True; ref.forward(tokens, pictures=pictures); h = ref.res_after[-1]; trunk = ref.all_logits
    block, _ = ref.mtp(tokens, np.concatenate([np.zeros_like(h[:1]), h[:-1]]), pictures)
    plain = R.Ref(R.Model(out)); plain.want_all = True; plain.forward(tokens); print('logits with and without the pictures differ by', np.abs(plain.all_logits - trunk).max())
    line = R.Ref(R.Model(out)); line.want_all = True; line.positions = lambda T, p=(): np.repeat(np.arange(T)[:, None], 3, 1); line.forward(tokens, pictures=pictures); print('with running numbers for positions by', np.abs(line.all_logits - trunk).max())
    rnd = lambda m: [[round(float(v), 6) for v in r] for r in m]
    jp = os.path.join(a.out_dir, 'qwen4exp-tiny-mtp-pictures.expected.json')
    json.dump({'model': os.path.basename(out), 'generator': 'tools/qwen4exp-ref/make_synthetic_gguf.py --mtp', 'tokens': tokens, 'pictures': [dict(start=s, rows=y, columns=x, values=[round(float(v), 5) for v in d.ravel()]) for s, y, x, d in pictures],
               'positions': R.Ref.positions(30, pictures).tolist(), 'logits': rnd(trunk), 'mtp': rnd(block)}, open(jp, 'w', newline='\n'), separators=(',', ':'))
    print(f'{jp}: {os.path.getsize(jp)} bytes'); sys.exit()

# ── expected values from the numpy reference ──
tokens = [17, 301, 45, 9, EOS, 120, 121, 7, 500, 64, 64, 233]     # EOS at 4: positions 5 and 6 see it in their window
md = R.Model(out); ref = R.Ref(md); ref.want_all = True
ref.forward(tokens)
stat = lambda x: {'sum': float(np.sum(x, dtype=np.float64)), 'abs_sum': float(np.sum(np.abs(x), dtype=np.float64)),
                  'first': [float(v) for v in np.asarray(x).reshape(-1)[:8]]}
logits = ref.all_logits.astype(np.float32)
srt = np.sort(logits, axis=1)
exp = {
    'model': 'qwen4exp-tiny.gguf', 'generator': 'tools/qwen4exp-ref/make_synthetic_gguf.py', 'seed': a.seed,
    'tokens': tokens, 'eos': EOS,
    'ple_rows': ref.rows.tolist(),
    'experts': [[[int(e) for e in sorted(t)] for t in blk] for blk in ref.trace],            # [block][token] sorted ids
    'block_residual': [dict(stat(r), last_token=stat(r[-1])) for r in ref.res_after],        # res [T, hc, n_embd] after block i
    'logits_shape': list(logits.shape),
    'logits': [[round(float(v), 6) for v in row] for row in logits],                         # every position
    'top1': [int(i) for i in logits.argmax(1)],
    'top1_margin': [float(v) for v in (srt[:, -1] - srt[:, -2])],
}
jp = os.path.join(a.out_dir, 'qwen4exp-tiny.expected.json')
json.dump(exp, open(jp, 'w', newline='\n'), separators=(',', ':'))
print(f'{out}: {os.path.getsize(out)} bytes; {jp}: {os.path.getsize(jp)} bytes')
print('top1', exp['top1'], 'min margin', min(exp['top1_margin']))
print('logit range', float(logits.min()), float(logits.max()), '| res abs mean per block', [float(np.abs(r).mean()) for r in ref.res_after])
