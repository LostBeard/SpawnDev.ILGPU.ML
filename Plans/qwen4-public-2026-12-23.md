# Qwen4 for visitors (Lore, 2026-12-23)

TJ, 2026-12-23: Qwen4 can go on public pages, likely in other demos too (SpawnDev.AI), and in BrainSpawn in the browser and on the desktop. "Be up front about the resources it needs/uses but make it easy to use (and remove)." Some
visitors have Strix Halo or NVIDIA Spark machines. It is like any other large model.

State: the full UD-Q2_K_XL runs in Chrome on an RTX 2060 with the pool size and the router set by hand in the page's address (qwen4-browser-2026-12-23.md).

## Before the click: what it needs

1. The size of the download and of the storage (27.7 GB), what it takes of the graphics card, how fast it was on which card. Measured numbers only: today that is one card.
2. A check of this machine before anything is downloaded: free storage of the browser (`GetStorageEstimateAsync`), WebGPU there, its buffer limits. A no comes with its reason, not after 20 minutes.
3. The download can be stopped and goes on later (it does today), with the time left.

## Easy to use

4. The pool chooses its size by itself. WebGPU does not say how much memory a card has: grow the pool until the device says no (an error scope for out of memory), keep a reserve for the K/V store and the desktop, remember what
   worked. With enough memory every expert stays on the device and nothing ever stops. A choice for the visitor only as a way out.
   (Tuvok, 12-23: the device does not say no. On Windows Chrome moves the least recently used memory out before it creates more. Measured by Lore on the 2060, `tools/browser-probes/memory_probe.js`: a read of 1 GB takes 5.1 ms
   up to 9 GB, one part takes 78 ms at 10 GB, all of them 370 ms from 11 GB on, no error at 13 GB. So `DeviceRoom` adds parts of 0.5 GB, reads all of them after each one, and stops at the first slow one. What it finds becomes
   `DeviceMemoryBudgetBytes`, and the pool takes what the rest of the model leaves, as on CUDA. It measures at every load instead of remembering: other programs' memory changes. In the code, not run yet.)
5. The router on the device and the recorded step are on by themselves where they work.
6. A device that is lost says so in words and offers a smaller pool, instead of an error text.
7. The first answer: say what happens while the kernels are built and the step is recorded.

## Easy to remove

8. "Remove from this browser (27.7 GB)" beside the model, not only on the cache page, and what is stored, also of a download that was not finished.

## In the library, for SpawnDev.AI and BrainSpawn

9. One description of a model's needs (download, storage, device memory with every expert there and at least, host memory), worked out from the GGUF header, for browser and desktop.
10. Points 2, 4, 5 and 6 in the pipeline (`GgufTextGenerationPipeline`), not in a page.

## Not known yet

- Cards with 8 GB, AMD, Intel, Apple. An 8 GB card has room for a pool of about 3 GB: 22 stops a token (simulated and counted on CUDA, not run in a browser).
- Firefox and Safari: their OPFS handles lock files (SpawnJS 3.0.18 handles that, tested in Chrome only).
- A long chat on 12 GB beside a pool of 7,000 MB.
