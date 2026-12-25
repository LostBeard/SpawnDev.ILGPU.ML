"""Tiny random GPT-2 models in the form Optimum gave them for generation: decoder_model_merged.onnx, one If on use_cache_branch (the prompt's decoder and the decoder with
past keys and values) over one set of weights. Exports differ in where the positions come from, and in whether there is a decoder without a past at all:

  tiny_merged.onnx            from the length of the past, inside the graph (Xenova/distilgpt2 and other exports of its time)
  tiny_merged_positions.onnx  from an input position_ids (newer exports)
  tiny_past.onnx              no If: the decoder with a past alone, positions as an input (what Optimum writes as model.onnx today)

and tiny_merged.json: ONNX Runtime's greedy tokens for some prompts, with the logits of every step (computed with the past, checked against runs without it).

    py -3.13 tools/gen_tiny_gpt2_merged.py [output folder]
"""
import json, os, shutil, sys, tempfile

import numpy as np
import onnxruntime as ort
import torch
from optimum.onnx import merge_decoders                      # optimum-onnx 0.1 merges but no longer exports the two halves; huggingface-hub < 1.0
from transformers import DynamicCache, GPT2Config, GPT2LMHeadModel

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "SpawnDev.ILGPU.ML.Demo", "wwwroot", "references", "gpt2")
SEED = int(os.environ.get("SEED", 11))      # of 1 to 12 the one whose best token leads most clearly everywhere
VOCAB, HEADS, DIM, LAYERS, POSITIONS = 96, 4, 32, 2, 80
PROMPTS = [[5], [17, 3, 88, 41, 60], [int(x) for x in np.random.default_rng(7).integers(0, VOCAB, 37)]]
NEW = 30


def model():
    torch.manual_seed(SEED)
    m = GPT2LMHeadModel(GPT2Config(vocab_size=VOCAB, n_positions=POSITIONS, n_embd=DIM, n_layer=LAYERS, n_head=HEADS, bos_token_id=0, eos_token_id=0, attn_implementation="eager")).eval()
    with torch.no_grad():                                   # the usual 0.02 would leave the logits all but equal, and the answer one token repeated
        for n, p in m.named_parameters():
            if p.dim() > 1: p.mul_(12 if "wpe" in n else 8)
    return m


class Half(torch.nn.Module):
    """One half of the pair: input_ids, attention_mask (, position_ids) (, past keys and values) -> logits, present keys and values."""
    def __init__(self, m, positions, past):
        super().__init__(); self.m, self.positions, self.past = m, positions, past
        self.register_buffer("causal", torch.tril(torch.ones((POSITIONS, POSITIONS), dtype=torch.bool))[None, None])

    def forward(self, ids, mask, *rest):
        rest = list(rest); at = rest.pop(0) if self.positions else None
        kv = DynamicCache.from_legacy_cache(tuple(zip(rest[::2], rest[1::2]))) if self.past else None
        # the mask as GPT-2 made it when Xenova/distilgpt2 was exported: a slice of the causal table, and the smallest float where the caller masks (what
        # transformers does today cannot be traced)
        n, total = ids.shape[1], mask.shape[1]; low = torch.finfo(torch.float32).min
        allowed = torch.where(self.causal[:, :, total - n:total, :total], 0.0, low)
        mask = torch.clamp(allowed + (1.0 - mask[:, None, None, :].to(torch.float32)) * low, min=low)
        out = self.m(input_ids=ids, attention_mask=mask, position_ids=at, past_key_values=kv, use_cache=True)
        return (out.logits, *[t for layer in out.past_key_values.to_legacy_cache() for t in layer])


def export(folder, positions):
    m = model(); paths = []
    for past in (False, True):
        n, p = (1, 6) if past else (5, 0)
        args = [torch.zeros((2, n), dtype=torch.long), torch.ones((2, p + n), dtype=torch.long)]; names = ["input_ids", "attention_mask"]
        axes = {"input_ids": {0: "batch_size", 1: "sequence_length"}, "attention_mask": {0: "batch_size", 1: "attention_mask_sequence_length" if past else "sequence_length"},
                "logits": {0: "batch_size", 1: "sequence_length"}}
        if positions: args.append(torch.arange(p, p + n)[None].repeat(2, 1)); names.append("position_ids"); axes["position_ids"] = axes["input_ids"]
        kinds = [f"{l}.{k}" for l in range(LAYERS) for k in ("key", "value")]
        if past:
            args += [torch.zeros((2, HEADS, p, DIM // HEADS)) for _ in kinds]; names += ["past_key_values." + k for k in kinds]
            axes |= {"past_key_values." + k: {0: "batch_size", 2: "past_sequence_length"} for k in kinds}
        axes |= {"present." + k: {0: "batch_size", 2: "past_sequence_length + 1" if past else "sequence_length"} for k in kinds}
        paths.append(os.path.join(folder, "with_past.onnx" if past else "decoder.onnx"))
        torch.onnx.export(Half(m, positions, past), tuple(args), paths[-1], input_names=names, output_names=["logits"] + ["present." + k for k in kinds],
                          dynamic_axes=axes, opset_version=14, dynamo=False)
    merged = os.path.join(folder, "merged.onnx"); merge_decoders(paths[0], paths[1], save_path=merged)
    return merged, paths[1]


def generate(path, prompt, past):
    s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    names = {i.name for i in s.get_inputs()}; outs = [o.name for o in s.get_outputs()]
    ids, kv, steps = list(prompt), None, []
    for _ in range(NEW):
        use = past and kv is not None
        new = ids[-1:] if use else ids
        feed = {"input_ids": np.array([new], np.int64), "attention_mask": np.ones((1, len(ids)), np.int64)}
        if "use_cache_branch" in names: feed["use_cache_branch"] = np.array([use])
        if "position_ids" in names: feed["position_ids"] = np.arange(len(ids) - len(new), len(ids), dtype=np.int64)[None]
        for n in names:
            if n.startswith("past_key_values."): feed[n] = kv["present." + n[16:]] if use else np.zeros((1, HEADS, int("use_cache_branch" in names), DIM // HEADS), np.float32)
        out = dict(zip(outs, s.run(None, feed)))
        kv = {k: v for k, v in out.items() if k.startswith("present.")}
        steps.append(out["logits"][0, -1]); ids.append(int(steps[-1].argmax()))
    return ids[len(prompt):], np.stack(steps)


os.makedirs(OUT, exist_ok=True)
result = {"vocab": VOCAB, "positions": POSITIONS, "heads": HEADS, "layers": LAYERS, "cases": []}
with tempfile.TemporaryDirectory() as tmp:
    files = {}
    for positions in (False, True):
        f = os.path.join(tmp, str(positions)); os.makedirs(f)
        merged, with_past = export(f, positions)
        for name, path in (("tiny_merged_positions.onnx", merged), ("tiny_past.onnx", with_past)) if positions else (("tiny_merged.onnx", merged),):
            files[name] = os.path.join(OUT, name); shutil.copyfile(path, files[name])
            have = [i.name for i in ort.InferenceSession(files[name], providers=["CPUExecutionProvider"]).get_inputs()]
            assert ("position_ids" in have) == positions, have
            print(name, os.path.getsize(files[name]), "bytes;", [h for h in have if not h.startswith("past")])
    for p in PROMPTS:
        ids, logits = generate(files["tiny_merged.onnx"], p, True)
        for name in files:
            for past in (False, True):
                i2, l2 = generate(files[name], p, past)
                assert i2 == ids and np.abs(l2 - logits).max() < 1e-3, (name, past, np.abs(l2 - logits).max())
        top = np.sort(logits, 1)
        print(f"prompt of {len(p)}: {ids}, smallest lead {(top[:, -1] - top[:, -2]).min():.3f}, {len(set(ids))} different tokens")
        result["cases"].append({"prompt": p, "tokens": ids, "logits": [[round(float(x), 5) for x in r] for r in logits]})
with open(os.path.join(OUT, "tiny_merged.json"), "w", encoding="utf-8", newline="\n") as f: json.dump(result, f, separators=(",", ":"))
