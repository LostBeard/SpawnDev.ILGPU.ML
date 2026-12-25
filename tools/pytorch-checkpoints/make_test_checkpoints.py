"""make_test_checkpoints.py OUTDIR : small checkpoints written by PyTorch itself, one for each way torch.save is used, and what is in them (expected.json).
Used by MLTestBase.PyTorchCheckpointTests. Run with any PyTorch >= 2.0:  python tools/pytorch-checkpoints/make_test_checkpoints.py SpawnDev.ILGPU.ML.Demo/wwwroot/test-models/pt"""
import json, os, pickle, sys
import torch
from collections import OrderedDict
out = sys.argv[1]; os.makedirs(out, exist_ok=True); expected = {}

def tensors(value, name=""):
    """name -> tensor, named as the reader names them"""
    if isinstance(value, torch.nn.Module): value = value.state_dict()
    if isinstance(value, torch.Tensor): return {name: value}
    items = value.items() if isinstance(value, dict) else enumerate(value) if isinstance(value, (list, tuple)) else []
    found = {}
    for k, v in items: found.update(tensors(v, f"{name}.{k}" if name else str(k)))
    return found

def save(name, value, weights=None, **options):
    torch.save(value, os.path.join(out, name), **options)
    expected[name] = {n: {"dtype": str(t.dtype).replace("torch.", ""), "shape": list(t.shape), "values": t.detach().to(torch.float64).flatten().tolist()} for n, t in tensors(value if weights is None else weights).items()}

torch.manual_seed(7)
types = OrderedDict((str(t).replace("torch.", ""), (torch.arange(6).reshape(2, 3) - 2).abs().to(t)) for t in
    [torch.float32, torch.float16, torch.bfloat16, torch.float64, torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8, torch.bool])
big = torch.arange(24, dtype=torch.float32).reshape(4, 6)
views = {"whole": big, "row": big[2], "turned": big.t(), "every_second": big[:, ::2], "part": big[1:3, 2:4], "expanded": torch.tensor([3.5]).expand(2, 3), "one": torch.tensor(1.25), "nothing": torch.zeros(0, 5), "tied": big}
class Net(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.first = torch.nn.Linear(3, 2); self.blocks = torch.nn.ModuleList([torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.BatchNorm1d(2)) for _ in range(2)]); self.register_buffer("steps", torch.arange(4))
net = Net(); optimizer = torch.optim.Adam(net.parameters()); net.first(torch.ones(1, 3)).sum().backward(); optimizer.step()
save("types.pt", types)
save("types-old.pt", types, _use_new_zipfile_serialization=False)
save("views.pt", views)
save("views-old.pt", views, _use_new_zipfile_serialization=False)
save("training.pt", {"epoch": 3, "best": 0.25, "note": "h\u00e4lt", "big": 1 << 70, "minus": -5, "state_dict": net.state_dict(), "optimizer": optimizer.state_dict()}, net.state_dict())
save("parameters.pt", {"a": torch.nn.Parameter(torch.ones(2, 2)), "nested": {"b": torch.nn.Parameter(torch.full((3,), 2.0)), "list": [torch.zeros(1), torch.ones(1)]}})
for protocol in (3, 4, 5): save(f"protocol{protocol}.pt", net.state_dict(), pickle_protocol=protocol)
import __main__; __main__.Net = Net
torch.save(net, os.path.join(out, "module.pt")); expected["module.pt"] = {n: {"dtype": str(t.dtype).replace("torch.", ""), "shape": list(t.shape), "values": t.detach().to(torch.float64).flatten().tolist()} for n, t in net.state_dict().items()}
json.dump(expected, open(os.path.join(out, "expected.json"), "w", newline="\n"), separators=(",", ":"))
print(torch.__version__, {f: os.path.getsize(os.path.join(out, f)) for f in sorted(os.listdir(out))})
