# LTX decode: two-level tiling (2026-12-10, Tuvok)

## Why

TJ's LTX-Video 2B run in SpawnGen (Chrome, RTX 2060): 1344x960 x 257 frames (upscale recipe), latent 33 x 30 x 42. The decode took 60+ minutes.
Lore's eager GPU timestamps (SpawnDev.ILGPU 5.4.70, Data) showed the kernels at full speed (GemmVec ~25 ms a dispatch, as at 65 frames) doing ~35x the
work: the plan was 22 x 10 x 14 = 3,080 tiles from checkpoint 1 with 10-frame / 10-px halos (~140x recompute of the tiled stages), because the float
device frames (3.8 GB) sat inside the 6 GiB fallback budget (WebGPU reports no free memory: 3 x the 2 GiB buffer limit).

Shipped so far (ML 5.8.64-local.5, master): DeviceRgbaFrames (1.3 GB sink instead of 3.8; RgbaRounding.Truncate01 for ComfyUI parity) -> 9 x 2 x 6 =
108 tiles, still from checkpoint 1 (~25x).

MEASURED (Lore, 12-10, Chrome on the RTX 2060, ML 5.8.64-local.5): TJ's 257-frame upscale run FINISHES for the first time. The [LtxVae] line shows exactly
the 9 x 2 x 6 plan (sink 1264 MiB). Decode 13.5 min (30,359 dispatches, 785 s GPU; before: > 28 min unfinished at 3,080 tiles); 1 long task (2.6 s) in the
36-min run. Per frame 3.2 s vs 0.45 s at 65 frames (one pass): ~7x left, the gap two-level tiling targets. Packed and float saves are the same file
(sha256 equal, 65 frames). Whole run 2,172 s: LTX node 1,532 s, Save Animated WEBP 639 s (Lore -> Geordi).

SHIPPED to Lore as 5.8.64-local.6 (3bfd7140) and MEASURED (12-10 23:06, Chrome on the RTX 2060, TJ's 257-frame upscale, packed RGBA + Truncate01): the plan is
"tiled from checkpoint 2: 6 x 2 x 4 tiles, halo 7/7 (prefix: whole to checkpoint 1, then 2 x 1 x 2 tiles, halo 6/6); peak 6138 MiB of 6143". Decode 2 min 58.5 s
(local.5: 13.5 min, 4.5x; 5.8.63: > 60 min); 0.69 s a frame vs 0.45 at 65 frames one pass. Saved WebP the same size as local.5's. LTX node 915 s (1,532),
whole run 1,435 s (2,172). 9 long tasks, worst 3.1 s.

## The binding constraint

PlanFor (LtxDecodeTiling) runs the PREFIX (latent -> checkpoint s) over the whole clip in one pass and keeps checkpoint s whole. At this size the prefix
to checkpoint 2 peaks above the budget (stage 1's upsample conv output alone is 65 x 60 x 84 x 2048 floats = 2.7 GB; checkpoint 2 itself is
129 x 120 x 168 x 256 floats = 2.66 GB). Raising the buffer limit to 4 GiB does not change the plan (offline PlanFor): the budget binds, not the limit.

## Design

1. Checkpoint store in parts: checkpoint s as consecutive buffers of whole frames, channel-last [T, Hs, Ws, Cs], each within the buffer limit.
   - Tile input: a box (frames ta..tb, rows, cols) is gathered part by part with BoxChannelLast into the box buffer at the right frame offset
     (no kernel change: the destination SubView starts at the frame). A box inside one part's whole frames reads in place, as today.
2. Prefix tiled: run the decoder from -1 (latent) to s on tiles with the halos of THAT range (Reach for -1 -> s, not -1 -> end), and write each
   tile's exact core into the store (a new kernel: put a [t, h, w, C] core into the channel-last store at (t0, y0, x0); per part).
3. Planner: a two-level plan = prefix tiles (-1 -> s, resident: the store's bytes) + stage tiles (s -> end + head, resident: store + sink).
   Choose s and both tilings by total cost (sum over both levels of the recomputed volume x the FLOPs a voxel at each level), subject to
   peak <= budget and every buffer <= limit. One-level plans stay candidates (cheaper when they fit).
4. Exactness gate: tiled == one pass, bitwise, as Ltx_VaeDecode_TiledMatchesOnePass / Ltx2_VideoDecode_TiledMatchesOnePass do today, adding
   forced two-level plans (a PlanOverride with prefix tiles) at small sizes on CUDA and WebGPU. LTX-2 shares the tiler: same gate.

## Expected

1344x960 x 257 with the RGBA sink in 6 GiB: store 2.66 GB + sink 1.26 GB resident; stage-2 tiles of ~30 x 60 x 80 at checkpoint 2 (halo 7):
~3x recompute of the last stage (~60% of the decode's FLOPs) + a tiled prefix (~1.5x): ~2.4x one-pass work overall vs ~25x for the 108-tile plan.
Measure on Lore's 2060 with the [LtxVae] plan line and the decode wall time.
