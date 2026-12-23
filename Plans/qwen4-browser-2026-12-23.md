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
| `writeBuffer`, 2.3 MB | 1.45 ms (1.6 GB/s), nearly all of it inside the call |
| storage in Windows' file cache -> GPU, 2.3 MB, 4 or 8 workers | 1.5 ms: as from an array in the tab |

| ranges of 0.45 MB in one call | SSD, 8 workers / 1 | file cache, 8 workers / 1 |
|---|---|---|
| 1 | 2.6 / 2.7 ms | 0.3 / 0.3 ms |
| 8 | 14.9 / 21.3 | 1.1 / 1.9 |
| 40 | 73.7 / 107.6 | 3.9 / 8.8 |

Experts fetched a token by pool size, from the full model's recorded choices (`tools/qwen4exp-ref/pool_sim.py`, 179 tokens of four short prompts from an empty pool: too high for a long answer):

| pool | 2 GB | 3 GB | 4 GB | 6 GB | 8 GB |
|---|---|---|---|---|---|
| UD-Q4_K_XL, 2.2 MB an expert | 154 | 119 | 96 | 68 | 51 |
| UD-Q2_K_XL, 1.37 MB | 112 | 81 | 62 | 44 | 38 |

What follows:
1. No cache in JS memory at first: Windows keeps the file in RAM outside the tab, and reading it there is no slower. It needs that RAM free: 13.7 GB for Q2_K_XL's experts.
2. The upload is the narrow part. A 4 GB pool with Q2_K_XL: 83 MB a token, about 55 ms (calculated). From the SSD about 340 ms: such a PC needs a larger pool or reading ahead.
3. Mapped staging buffers against `writeBuffer`: not measured.

## Lore's steps

1. `ReadRangesAsync` itself with ranges of this size, on a file in 134 MB parts: a part belongs to one worker today, so a block's experts are read at the one-worker speed. Spread them if that holds.
2. Overlapping calls and arrays that stay as they are: tests.
3. The full model through OpenCL on the RTX 2060, then on the RX 590 if that PC has the RAM.
