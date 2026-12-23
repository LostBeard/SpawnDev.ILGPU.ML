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
| storage in Windows' file cache -> GPU, 2.3 MB, 4 or 8 workers | 1.5 ms: as from an array in the tab |

| ranges of 0.45 MB in one call | SSD, 8 workers / 1 | file cache, 8 workers / 1 |
|---|---|---|
| 1 | 2.6 / 2.7 ms | 0.3 / 0.3 ms |
| 8 | 14.9 / 21.3 | 1.1 / 1.9 |
| 40 | 73.7 / 107.6 | 3.9 / 8.8 |

Uploads from an array in the tab, median of 20 (`upload_probe.js`): how long the calling thread is blocked / until the queue is done.

| | 1 x 1.375 MB | 8 x 1.375 MB |
|---|---|---|
| `writeBuffer` (a SharedArrayBuffer is no better) | 0.68 / 1.75 ms | 4.98 / 9.79 ms |
| a new buffer each, mappedAtCreation | 0.26 / 3.13 | 1.60 / 6.64 |
| ring of 16 mapped buffers, mapAsync | 0.22 / 3.56 | 1.27 / 5.73 |

Pools of 2, 4, 6 and 8 GB in buffers of 1,984 MB, filled completely: a shader reads all of them at 104 to 118 GB/s, so they stay on the card; one upload still takes 1.0 to 1.1 ms.

Experts a token has to fetch once the pool is full, from the full model's recorded choices (`tools/qwen4exp-ref/pool_sim.py`, 6,040 tokens of one text, the first 1,000 not counted; where the text changes 15 to 40 % more):

| pool | 2 GB | 3 GB | 4 GB | 6 GB | 8 GB |
|---|---|---|---|---|---|
| UD-Q4_K_XL, 2.2 MB an expert | 149 | 115 | 90 | 56 | 35 |
| UD-Q2_K_XL, 1.37 MB | 109 | 74 | 51 | 24 | 11 |

webml-community/Qwen4-WebGPU (UD-Q2_K_XL) on this PC, twice: it loads (965 s with the download, 190 s from storage), fills the card to 11.4 to 11.95 of 12.3 GB, and loses its GPU device at the first generation. No answer, no speed.
The reason is not in its messages.

What follows:
1. No cache in JS memory at first: Windows keeps the file in RAM outside the tab, and reading it there is no slower. It needs that RAM free: 13.7 GB for Q2_K_XL's experts.
2. The pool's size counts most. Uploads through the ring, calculated for Q2_K_XL: about 37 ms a token with 4 GB, 17 with 6, 8 with 8. The rest of that model is 2.4 GB, so 12 GB is tight: room for a generation has to stay free.
3. A miss that comes from the SSD costs about 5.5 ms: a PC with little RAM needs reading ahead.

Decided (Tuvok, 2026-12-23): uploads through a ring of mapped buffers; the pool in buffers of up to 1,984 MB, each expert whole in one; as large a pool as the card allows.

## Lore's steps

1. `ReadRangesAsync` itself with ranges of this size, on a file in 134 MB parts: a part belongs to one worker today, so a block's experts are read at the one-worker speed. Spread them if that holds.
2. Overlapping calls and arrays that stay as they are: tests.
3. The full model through OpenCL on the RTX 2060, then on the RX 590 if that PC has the RAM.
