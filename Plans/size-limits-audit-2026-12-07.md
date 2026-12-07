# Size limits audit - 2026-12-07

TJ via Lore (12-07): LTX-Video at 1024x768 x 185 with Upscale asked WebGPU for 7.6 GB buffers and failed after sampling. "Options that break when
changed from the defaults are pointless." Every pipeline a SpawnGen node exposes with size widgets must run at the sizes its API accepts, or the API
must state the real bound up front (never fail after a minute of sampling).

Device limits: `Accelerator.MaxBufferLengthInBytes` (SpawnDev.ILGPU 5.4.66; WebGPU 2,147,483,644 on the 4070, WebGL 1 GiB, Wasm 1 GiB - 128 KiB,
OpenCL CL_DEVICE_MAX_MEM_ALLOC_SIZE, CUDA device memory); free memory `Accelerator.TryGetFreeMemory`. Every kernel indexes and dispatches with int:
no buffer may hold more than int.MaxValue elements on any backend.

## Done (ML 5.8.59-local.1, 64722862 + follow-ups)

| What | How | Gate |
|---|---|---|
| LTX-Video VAE decode | exact halo tiles, planned from the limits (`Ltx/LtxDecodeTiling.cs`) | `Ltx_VaeDecode_TiledMatchesOnePass` (0 values differ, CUDA + WebGPU), `Ltx_VaeDecodePlan_FitsDeviceLimits` |
| LTX-2 video decode | the same planner (reflection padding: exact too) | `Ltx2_VideoDecode_TiledMatchesOnePass` |
| Device frames past one buffer | `WanVideo.DeviceFrameParts` (LTX, LTX-2) | the two tiled tests (automatic plan, 2 parts) |
| Wan VAE spatial attention (Qwen-Image VAE at 1328^2 needed 3.04 GB) | query chunks from the buffer limit | `Wan_SpatialAttention_ChunkedMatchesWhole` |
| `DiTKernels.Linear` int wrap (`_linear(M * N)` past int.MaxValue) | row chunks | `DiT_Linear_RowChunks_MatchOneCall` |
| Browser GPU watchdog (TDR) on slower cards: LTX DiT, attention, Linear, ConvTaps, SdVae convs | submit per block third / per chunk; work-capped row chunks | `DiT_Linear_RowChunks_MatchOneCall`, `ConvTaps_BrowserSubmitChunks_MatchOneCall`; Lore's RTX 2060 rerun |
| TRELLIS.2 token cap (MemorySize, WebGPU only; cascade stopped over the cap at 1024; plain pipelines unchecked) | buffer-derived bound on every backend, fail before the flows | (bound only: chunking the last level is item 4) |
| Rule 4 (Lore's heap report, `_DevComms/2026-12-07-1330-Lore-TO-Tuvok-ml-apis-through-dotnet-heap.md`) | LTX device conditions, device tokens, Upscale on device, FLUX.2 / Flux3 device IMAGE out, FLUX.2 references from a device IMAGE, Flux3 latents into the VAE on device, LTX preview on device | `Ltx_ImageCover_MatchesPrepareImage`, `Flux2_DeviceImage_MatchesHostPlanes`, `Flux2_ReferencePrep_Device_MatchesHost`, `LatentPreview_Device_MatchesHost`, pipeline device-vs-host tests |

## Open, in the order they break at sizes a user picks (WebGPU 2 GiB)

Numbers are from the audit agent's reading (file:line cited there were opened and match); recompute before quoting.

1. (DONE 12-07, decoder AND encoder: row bands, `SdVae_RowBands_MatchOneBand`. The bound is `DecodeBandBytes` / `EncodeBandBytes`: no library
   pipeline decodes through SdVae (SpawnGen's graph loads it, Lore told), so the before-sampling check is the graph's. Flux2Pipeline's own ONNX VAE:
   audited 12-07, fine: always decoded in fixed 512 px tiles, only the 3-channel sums grow) **Z-Image / FLUX.1 VAE (`StableDiffusion/SdVae.cs`) above ~2.1 MP** (1536^2, 2048x1152): two work slots of H W 256 floats (1 KiB a pixel).
   GroupNorm dispatches cast `(int)((long)rows * C)` (`SdKernels.cs:93/101/752`) and wrap above 8.4 MP.
   Design: GroupNorm is GLOBAL per level (statistics over the whole map), so depth-first exact tiles do not exist. Run layer by layer with every
   activation held as ROW BANDS (each band a buffer within the limit): a 3x3 conv reads its band plus a 1-row halo gathered from the neighbours;
   GroupNorm accumulates per-group sum / sum of squares over the bands (two passes) then normalises each band. Exact (float order aside), all on the
   device (`Tiling/TiledVaeUpDecoder` does the same math but offloads tiles to the HOST: rule 4, not reusable as is). Solves the buffer limit; total
   memory stays the whole maps (2048^2 x 1 KiB x 2 slots = 8.6 GB): state that bound in the API (throw before sampling when it cannot fit).
   Test: banded vs one-pass on a size that fits both (bit-near), plus a forced small band height.
2. (DONE 12-07, FLUX.2 and FLUX 3: q/k/v whole, MLP rows in token chunks, double-block FFNs chunked) **FLUX.2 transformer `_single` = N x 27,648 floats** (`Flux2/Flux2Transformer.cs:57`): over 2 GiB at N >= 19,419 = 1024^2 + 4 one-megapixel
   references (within today's 10-reference cap), or 2208^2. `_gateUp` N x 18,432 at N >= 29,128.
   Design: the fused `to_qkv_mlp_proj` output splits into q/k/v (needed for all tokens at once: N x 9,216 floats, 2 GiB at 58k tokens) and the MLP
   part (row-local): project the MLP rows of the weight in token chunks, swiglu + to_out per chunk. Needs `Flux2Weights` row ranges for the q4 / q8
   formats too. Same for the double blocks' `_gateUp` / `_act`. Flux3 (`Flux3Transformer`) has the same layout: check its buffers in the same pass.
3. (DONE 12-07: FFN row chunks; k | v per batch item (was 2.14 GB); the other B x rows x Dv buffers are 1.07 GB at 1920x1088x121, under the limit) **LTX-2 transformer `_hid` / `_xs` B x nv x 16,384 floats** (`Ltx2/Ltx2Transformer.cs:274`): 4.28 GB at 1920x1088x121 with CFG (B = 2).
   Unguarded int products at `Ltx2Transformer.cs:341/354/356/638` and `DiTKernels.cs:775` wrap at (F + 1) hw >= 262,144. Row chunks (rows are
   independent outside attention), and long arithmetic for the products.
4. (BOUNDS DONE 12-07: buffer-derived token cap on every backend before the flows; `TextureBaker.MaxTextureSize` checked before sampling.
   12-07 later: CAP RAISED (decoder row bands with gathered conv inputs, remesher quad temporary dropped, cap from the simplifier's quadrics
   40,960 B a token = 52,428 on WebGPU; gate Trellis2_DecoderBands_MatchOneBand). Was: `BufferTokenCap` = limit / (400 voxels x 64 ch x 4 B) = 20,971 tokens on WebGPU vs the 49,152 default, so the browser
   builds coarser models. Scope (12-07 reading): every per-voxel map of the decoder's last 1-2 levels (h2 / h3 / h4 / xs [m, 64], nbr2 [m, 27] ints)
   held as index-range bands; children are written in parent order, so a band of parents with x in [a, b] has its 3x3x3 neighbours among parents
   with x in [a-1, b+1]: a contiguous index window (verify the x-major order at level 0 first); each conv gathers that window and rebases its
   neighbour table. THEN the consumers of the decoder's [m, outCh] output (mesh extraction, texture decoder, bake) must be audited at m = 400 x 49k
   voxels before the cap moves) **TRELLIS.2** (`Trellis2/`): token cap only for the cascade and only on WebGPU, from `MemorySize` (not the binding limit: use
   `MaxBufferLengthInBytes`); the step-down loop exits at 1024 still over the cap (`Trellis2Pipeline.cs:410`); plain `Resolution = 1024` has no cap
   (64^3 tokens). Decoder last level [m4, 64] (`SparseVaeDecoder.cs:195/216/220/242`, 256 B a voxel) is over 2 GiB at ~23k tokens: the sparse
   decoder is fully local, so exact chunks with a 1-2 voxel halo. Texture bake `a` / `b` 24 B a texel (`TextureBaker.cs:237`): `TextureSize` above
   9,459 fails on WebGPU, int wraps at 18,918, `int texels = size * size` at 46,341: bound the option (or bake in row bands).
5. (PARTLY DONE 12-07: VAE causal convs in row pieces when [cache | chunk] passes a buffer, DiT feed-forward in token chunks, device frame parts;
   12-07 later: exact automatic tiles DONE (TiledUpAndHeadAsync, halo 13; gate Wan_VaeTiles_MatchWholeFrame). After the row pieces the largest Wan VAE buffer at 1920x1088 is stage 1's output,
   4 frames x 272 x 480 x 1024 floats = 2,139,095,040 bytes: UNDER WebGPU's 2,147,483,644 by 8 MB, so any wider picture breaks it: the tiles are the fix)
   **Wan 2.2 at 1920x1088** (any frame count): VAE stage-3 concat `Tmp((long)(cnt + T) * hw * cin)` (`Wan/WanVae.cs:90`) 3.2 GB; DiT `_mlp`
   N x 14,336 (`WanDiT.cs:129`) from 73 frames; whole-clip `DeviceFrames` (`WanVae.cs:462/586`) from 89 frames: needs `DeviceFrameParts` like LTX.
   The VAE's frame slicing estimate (`WanVae.cs:733`) is 4x its own comment. The VAE's norms are per-voxel (`ChannelRmsNorm`): exact spatial halo
   tiles are possible below the mid block (whose attention is at latent resolution, small). `TiledDecode` today is diffusers' BLENDED mode (1.8e-2 off):
   replace by the exact one and make it automatic.
6. (DONE 12-07: token chunks, gates run chunked) **Qwen-Image transformer `_mlp`** max(I, T) x 12,288 floats: over 2 GiB from 3360^2 (earlier with references). **Z-Image `_gateUp`** N x 20,480 from
   2576^2. Row chunks (same as 2).
7. (DONE 12-07: `EncodeReferencesDeviceAsync`, device token cache, `Image01` references) **Flux3 references** stay host rows (`Flux3Pipeline.EncodeReferencesAsync`, cached as `float[]`): encode and keep them on the device; accept
   `Flux2ReferenceImage.Image01` there too.
8. ~~**WebGL** has no flash attention: every transformer's score buffer passes its 1 GiB limit at about N > 4.7k tokens.~~ DONE: `ScoresElements` +
   query-chunked `ReferenceAttention` (`DiT_ReferenceAttention_QueryChunks_MatchWhole`).

Every item: a test at a size the device holds with the chunk / band / tile size forced small, against the unchunked path (exact or float-order
bound), plus a red check; the planner arithmetic tested on the host at the failing production size.
