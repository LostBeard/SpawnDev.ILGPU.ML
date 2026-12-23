"""Greedy continuations of a GGUF from PyTorch (transformers dequantizes the file's own weights, CPU, float32 or float64), in the format of tools/qwen4exp-ref/greedy_llama.py. llama.cpp quantizes the activations too,
this does not: the closest reference for our engine. Compare with DemoConsole GGUFFORCED <model.gguf> <out.json> CUDA.
  py -3.13 gguf_hf_ref.py --gguf <model.gguf> --out greedy.json [--n 40] [--double] [--act gelu] [--tokenizer <folder>]
--act: another activation than the config's, to see what it costs. --tokenizer: the model's own files; what transformers builds from the GGUF splits Gemma's words wrongly ("The capital of France is": 11 tokens).
"""
import argparse, json, os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument('--gguf', required=True); ap.add_argument('--out', required=True); ap.add_argument('--n', type=int, default=40); ap.add_argument('--double', action='store_true'); ap.add_argument('--tokenizer'); ap.add_argument('--act'); ap.add_argument('--threads', type=int, default=4)
a = ap.parse_args(); torch.set_num_threads(a.threads)
folder, name = os.path.split(os.path.abspath(a.gguf))
tok = AutoTokenizer.from_pretrained(a.tokenizer) if a.tokenizer else AutoTokenizer.from_pretrained(folder, gguf_file=name)
model = AutoModelForCausalLM.from_pretrained(folder, gguf_file=name, dtype=torch.float32, attn_implementation='eager').eval()
if a.double: model = model.double()
acts = [m for m in model.modules() if hasattr(m, 'act_fn')]
if a.act:
    from transformers.activations import ACT2FN
    for m in acts: m.act_fn = ACT2FN[a.act]
print(type(model).__name__, 'activation:', acts[0].act_fn if acts else '?')
story = 'The keeper of the lighthouse wrote in his book every evening: the wind, the height of the water, the ships he had seen. ' * 12
cases = [('plain', tok('The capital of France is')['input_ids']), ('code', tok('def is_prime(n):\n    """Return True if n is a prime number."""\n')['input_ids']), ('long', tok(story)['input_ids'])]
chat = tok.apply_chat_template([{'role': 'user', 'content': 'Name the planets of the solar system in order, one per line.'}], add_generation_prompt=True, tokenize=True)
cases.append(('chat', list(chat['input_ids'] if hasattr(chat, 'keys') else chat)))
out = []
with torch.no_grad():
    for label, prompt in cases:
        ids, toks, lps, top5, past = torch.tensor([prompt]), [], [], [], None
        for _ in range(a.n):
            r = model(ids, past_key_values=past, use_cache=True); past = r.past_key_values
            lp = torch.log_softmax(r.logits[0, -1].double(), -1); v, i = lp.topk(5)
            toks.append(int(i[0])); lps.append(round(float(v[0]), 6)); top5.append([[int(x), round(float(y), 6)] for x, y in zip(i, v)]); ids = i[:1].view(1, 1)
        out.append({'name': label, 'prompt': [int(x) for x in prompt], 'tokens': toks, 'logprob': lps, 'top5': top5}); print(label, len(prompt), 'tokens:', repr(tok.decode(toks))[:160])
json.dump(out, open(a.out, 'w'))
