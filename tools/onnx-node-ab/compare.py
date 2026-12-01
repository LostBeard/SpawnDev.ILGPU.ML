# Compare onnx-node-ab's capture with an onnxruntime dump ({"order": [...], "values": {name: {shape, first}}}); print the first nodes that differ.
#   py -3.13 tools/onnx-node-ab/compare.py <ort_nodes.json> <ours.json> [how many to show, default 12]
import json, sys
ort = json.load(open(sys.argv[1])); ours = json.load(open(sys.argv[2])); show = int(sys.argv[3]) if len(sys.argv) > 3 else 12
if ours.get("error"): print("OUR RUN FAILED:", ours["error"].split("\n")[0][:400])
vals, info = ours["values"], ours.get("info", {})
# capture keys are "{node index:D3}_{op type}_{output name}" (op types hold no underscore): index them by the exact output name
by_output = {}
for k in vals:
    parts = k.split("_", 2)
    by_output[parts[2] if len(parts) == 3 else k] = k
def key_for(name):
    return name if name in vals else by_output.get(name)
bad = 0; missing = 0
for name in ort["order"]:
    r = ort["values"][name]; k = key_for(name)
    if k is None: missing += 1; continue
    got = vals[k]; want = r["first"]; n = min(len(got), len(want))
    scale = max(1e-6, max((abs(x) for x in want[:n]), default=0))
    worst = max((abs(got[i] - want[i]) for i in range(n)), default=0)
    if (len(want) > 0 and n == 0) or worst > 1e-3 * scale + 1e-5 or (len(want) == 0 and len(got) > 0):
        bad += 1
        print(f"DIFF {name}: ort shape {r['shape']} first {[round(x, 4) for x in want[:6]]} | ours first {[round(x, 4) for x in got[:6]]} max|d| {worst:.4g}")
        print(f"     ours node: {info.get(k, '?')[:300]}")
        if bad >= show: break
print(f"{bad} differing shown, {missing} ORT outputs not captured by ours (folded / elided / not reached)")
