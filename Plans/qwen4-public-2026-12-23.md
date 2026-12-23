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
   (Tuvok, 12-23, from Dawn's source, not measured: on Windows Chrome moves the least recently used memory out before it creates more, up to 95 % of the budget Windows gives, and reports out of memory only when creating it fails.
   So the error may come late or never, and the pool would get slow instead. `tools/browser-probes/memory_probe.js` measures what does show it: the time to read every part after each new one.)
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
