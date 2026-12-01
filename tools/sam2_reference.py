# SAM 2.1 hiera-tiny reference for MLTestBase.Sam2Tests (parity vs onnxruntime).
#
#   py -3.13 tools/sam2_reference.py <dir with vision_encoder.onnx + prompt_encoder_mask_decoder.onnx (+ .onnx_data)>
#
# Input: SpawnDev.ILGPU.ML.Demo/wwwroot/references/sam2/street_1024.png (already 1024x1024, so preprocessing is ONLY rescale + ImageNet
# normalisation: a parity failure is the model, not a resize). Writes street_1024.json beside it: per encoder level its mean, mean |x| and
# first 64 values; per prompt the IoU scores, the object score, each mask's positive-logit pixel count and a 32x32 sample of its logits
# (every 8th row/column of the 256x256 low-res mask).
import json, os, sys
import numpy as np
import onnxruntime as ort
from PIL import Image

model_dir = sys.argv[1]
here = os.path.dirname(os.path.abspath(__file__))
ref_dir = os.path.join(here, "..", "SpawnDev.ILGPU.ML.Demo", "wwwroot", "references", "sam2")
img = np.asarray(Image.open(os.path.join(ref_dir, "street_1024.png")).convert("RGB"), np.float32) / 255.0
mean = np.array([0.485, 0.456, 0.406], np.float32); std = np.array([0.229, 0.224, 0.225], np.float32)
pix = ((img - mean) / std).transpose(2, 0, 1)[None].astype(np.float32)

enc = ort.InferenceSession(os.path.join(model_dir, "vision_encoder.onnx"), providers=["CPUExecutionProvider"])
dec = ort.InferenceSession(os.path.join(model_dir, "prompt_encoder_mask_decoder.onnx"), providers=["CPUExecutionProvider"])
embs = enc.run(None, {"pixel_values": pix})
out = {"model": "onnx-community/sam2.1-hiera-tiny-ONNX fp32", "image": "street_1024.png", "embeddings": []}
for e in embs:
    out["embeddings"].append({"shape": list(e.shape), "mean": float(e.mean()), "meanAbs": float(np.abs(e).mean()), "first": e.reshape(-1)[:64].tolist()})

prompts = [
    {"name": "taxi", "points": [[583, 790]], "labels": [1]},
    {"name": "suv_not_taxi", "points": [[625, 865], [583, 790]], "labels": [1, 0]},
]
out["prompts"] = []
for p in prompts:
    iou, masks, obj = dec.run(None, {
        "input_points": np.array([[p["points"]]], np.float32), "input_labels": np.array([[p["labels"]]], np.int64),
        "input_boxes": np.zeros((1, 0, 4), np.float32),
        "image_embeddings.0": embs[0], "image_embeddings.1": embs[1], "image_embeddings.2": embs[2]})
    m = masks[0, 0]   # [3, 256, 256]
    out["prompts"].append({**p, "iou": iou[0, 0].tolist(), "objectScore": float(obj.reshape(-1)[0]), "maskShape": list(masks.shape),
                           "positive": [int((m[k] > 0).sum()) for k in range(3)],
                           "grid": [m[k, ::8, ::8].reshape(-1).tolist() for k in range(3)]})
    print(p["name"], "iou", np.round(iou[0, 0], 3).tolist(), "positive", out["prompts"][-1]["positive"])
json.dump(out, open(os.path.join(ref_dir, "street_1024.json"), "w"), separators=(",", ":"))
print("wrote", os.path.join(ref_dir, "street_1024.json"))
