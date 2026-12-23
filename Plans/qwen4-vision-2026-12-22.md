# Qwen4: pictures (plan, Lore, 2026-12-22)

Goal: a picture in a chat with Qwen4-35B-A3B gives the answer llama.cpp gives. Reference: llama.cpp (MIT, `C:/Users/TJ/.unsloth/llama.cpp`, attribution where code follows it). Read in its code and in the header of
Unsloth's `mmproj-F16.gguf` (858 MB, 334 tensors; also BF16 and F32), and in the original (transformers, `modeling_qwen4_moe.py`, Apache-2.0).

State 2026-12-22 18:35: the tower's reference values stand. `tools/qwen4exp-ref/qwen4_vision_ref.py` (numpy, fp32) against llama.cpp's own library (`vision_llama.py`, mtmd.dll on the CPU), a drawn picture of 256 x 192,
48 tokens: difference 0.0011 rms of 0.065, cosine of a token 0.998 to 1.000, and 0.00003 / 0.99999 once the reference rounds the patch input and the GELU to 16 bits as ggml does. So the difference is llama.cpp's rounding.

The tower itself is built: `GGUF/GGUFGraphBuilder.Qwen3Vision.cs` (the graph), `Pipelines/Qwen3VisionEncoder.cs` (its inputs, and running it). Real tower, CUDA, against numpy (GGUFVISION <mmproj> <npz>), RTX 2060:

| picture | patches | difference rms / of | smallest cosine of a token | time |
|---|---|---|---|---|
| 256 x 192 | 192 | 3.2e-6 / 0.065 | 1.0000000 | 0.26 s |
| 992 x 416 | 1,612 | 7.7e-7 / 0.050 | 1.0000000 | 9.2 s |
| 768 x 768 | 2,304 | 1.6e-6 / 0.056 | 0.9999999 | 18.1 s |

The time grows with the square of the patches: heads of 72 get the per-query attention kernel today. Tuvok builds the fast one for them (whole prompts and no mask on the SplitKeys kernel).
Tiny tower with heads of 72 (`tools/qwen4exp-ref/make_tiny_vision.py`, tests `Qwen3Vision_*`): right to 1.2e-6 on CUDA, WebGPU, OpenCL, CPU and Wasm. WebGL has not been run.
On the way: our `Gelu` operator ignored ONNX's `approximate = "tanh"`; it does both forms now. The GGUF graph of the Gemma family still asks for the exact one where the originals have tanh: Tuvok changes that.

Pictures in the language model (steps 3 and 4) are built too: `Kernels/ContextPictures.cs` maps a context's pictures to each token's time, row and column and holds the rows that stand in the places of their tokens.
`InferenceSession.CreateFromGGUF...(withPictures: true)`, `SetPictures`. RoPE and BlockSelect ask the map: text behind a picture gets its running number moved, only a run with picture tokens in it takes a table; a graph
built for pictures has one node more ("PictureRows", behind the token table, in the trunk and in the MTP block). Tiny model with an MTP block and a sparse selection, 30 tokens with two pictures, runs that end before, in
and behind them, against numpy: 2e-6 (`Qwen4Pictures_*`; numbering the tokens on instead would be 0.1 off). Text alone keeps its bits. Red-checked: the shift, the blocks' positions, row and column swapped.

Pictures in a chat (step 5): `GgufGenerator.CreateAsync(..., mmproj: stream)`, `Vision.EncodeAsync(rgb, width, height)`, `ChatTemplates.BuildQwen4PromptTokens(..., pictures: counts per message)`,
`GenerateAsync(..., pictures: all of the prompt's)`. Resizing as torchvision does it, across first and then down (Pillow 13 picks the order by cost, up to 8 levels apart). In the prefix cache's comparison each picture has a
number of its own in place of its pads.

The full model (step 6), four questions about three drawn pictures (`tools/qwen4exp-ref/picture_llama.py`, GGUFPICTURE): all answers are right in content, a drawn shopping list is read word for word. The wording differs
from llama.cpp's, with our picture values and with its own. So numpy computed the full model (`qwen4exp_ref.py`, 6 to 7 minutes a prompt). Log-probabilities of llama.cpp's best 100 for the first token, rms from numpy:

| | ours, K/V in fp32 | ours, K/V in bf16 (the generator's) | llama.cpp |
|---|---|---|---|
| picture question, 118 tokens | 0.015 | 0.67 | 1.17 |
| text question, 102 tokens | 0.57 | 0.57 | 1.98 |

One prompt each says little, so later that night five prompts, and the store apart from the experts it flips: numpy with K (rotated) and V rounded as the store does and every block forced to the reference's experts
("alone"). The same measure, rms from numpy fp32; the experts chosen differently, of 25,440:

| prompt | tokens | ours, fp32 store | ours, bf16 store | bf16 alone | fp16 alone |
|---|---|---|---|---|---|
| shapes | 118 | 0.015 | 0.67 | 0.031 | 0.0033 |
| note | 109 | 0.89 | 1.13 | 0.017 | 0.0016 |
| bars | 109 | 0.19 | 0.38 | 0.009 | 0.0011 |
| two pictures | 198 | 1.05 | 1.01 | 0.022 | 0.0016 |
| no picture | 102 | 0.57 | 0.57 | 0.012 | 0.0011 |
| experts that differ | | 14.7 % | 25.1 % | 0 | 0 |

So what is seen is flipped experts, with either store; bf16 starts them at router gaps up to 0.003, fp32 up to 0.00007. An fp16 store takes the same memory for a tenth of the error, and its range is no question: the largest
|K| is 43.4 (block 3), the largest |V| 84.0 (block 23). Tuvok makes it the default if it is as fast. For comparisons with the reference take fp32 (GGUFPICTURE ... f32).

Tower with Tuvok's attention for whole prompts (f55ef96c), RTX 2060 at 1,935 MHz: 256 x 192 0.14 s, 992 x 416 1.97 s, 768 x 768 3.57 s (the table above: the old kernels in the afternoon). The largest picture, 2048 x 2048
(16,384 patches, 4,096 tokens), beside the full model: 150 s, 793 MB of the card left free (1,327 before). Memory is no problem, time is: attention grows with the square of the patches (86 ms a block at 2,304).
Tuvok has tensor-core kernels for heads of 72 and the tower's fp16 matrices in his tree.

The pixels stay on the device from the upload on (`EncodeAsync` for RGB bytes, packed RGBA, a JS typed array, a device view): resize, patches, rotary table and the key that tells pictures apart are kernels.

Qwen3.5 (`qwen35`) takes pictures too: the same tower type, rope sections and token ids; its file does not name the picture token, the vocabulary does. Qwen3.5-0.8B (508 MB + 195 MB for the tower, heads of 64) is the
chat page's model for pictures. The first token's log-probabilities, llama.cpp's best 100, against llama.cpp on the CPU, fp32 store:

| prompt | llama.cpp with the Q4_K_M file | with the same weights as F32 |
|---|---|---|
| shapes | 0.34 | 0.009 |
| note | 0.47 | 0.008 |
| bars | 0.42 | 0.005 |
| two pictures | 0.29 | 0.004 |
| no picture | 0.13 | 0.003 |

llama.cpp's own picture rows change nothing of that (they are 5e-4 from ours): the difference is its rounding of activations beside quantized weights. A comparison needs `llama-quantize --allow-requantize <file> <out> F32`.
Test: `Qwen35Pictures_AnswersAsLlamaCpp` (HeavyModel; picture tokens numbered on like text: 0.12 instead of 0.015, while the note is still read right, so answers alone show nothing).
The page: AI Chat, "Qwen3.5 0.8B with pictures". Files are decoded by the browser, at most 1,024 pixels on the long side, and go from the canvas to the GPU. `tools/drive-ai-chat-page.cs -- <url> 3` holds a conversation about two pictures.
In Chrome on the RTX 2060: a 640 x 400 picture 0.24 s (the first 3.3 s, kernels compile), text about 50 ms a token; the decode runs without capture there (recurrent state).

Drafts with pictures on the full Qwen4 (GGUFPICTURE ... bf16 drafts: off and on in turns, two rounds): the same tokens in every run, 110 of 122 drafts right, 47.8 -> 43.3 ms a token over the five answers. The note, 13 tokens
with 5 of 15 drafts wrong, is slower with them (47 -> 56 ms); the other four are 10 to 14 % faster.

Open: a large picture's time; decode capture for `qwen35` on WebGPU; video.

## The vision tower (`clip.projector_type = qwen3vl_merger`, `tools/mtmd/models/qwen3vl.cpp`)

| | |
|---|---|
| patches | 16 x 16, two kernels (`v.patch_embd.weight`, `.weight.1`), one per time slot: a still picture goes through both, the results are added; then the bias |
| order | merge blocks of 2 x 2 patches, row by row; inside a block row by row |
| position | learned, 48 x 48 x 1152 (`v.position_embd`), resized to the picture's patch grid, bilinear with ALIGNED CORNERS, added |
| 27 blocks | `x += out(attn(rope(qkv(ln1 x))))`, `x += down(gelu(up(ln2 x)))`; width 1152, 16 heads of 72, MLP 4304, layer norm eps 1e-6, full attention over the picture |
| rope | 2D, theta 10,000: half of the pairs turn by the patch row, half by the column |
| merger | `post_ln`, four neighbours side by side (4608), `mm.0`, GELU, `mm.2` -> 2048 = the model's width |
| deepstack | none: `is_deepstack_layers` is false for all 27 |

`clip.use_gelu` is true: `FFN_GELU` in the blocks, and the merger has it fixed. In ggml that is the tanh form (`ggml_gelu`; the exact one is `ggml_gelu_erf`). The original
has the tanh form in the blocks (`gelu_pytorch_tanh`) but the EXACT one in the merger (`nn.GELU`). We follow the original.
Size: `smart_resize` to multiples of 32 px (Python's round, half to even), aspect kept, within the smallest and largest pixel count; bicubic; mean and std 0.5.
The original allows 65,536 to 16,777,216 pixels (64 to 16,384 tokens), llama.cpp 8 to 4,096 tokens. A 768 x 768 picture is 2,304 patches and 576 tokens.

## The language side (`src/models/qwen4exp.cpp`)

1. The text around a picture: `<|vision_start|>` (248053), one `<|image_pad|>` (248056) per merged token, `<|vision_end|>` (248054). The rows of the pads are the tower's instead of the token table's.
2. n-gram table (PLE): a picture's tokens hash as `<|image_pad|>` (`qwen4exp.ple.image_token_id`). With the pads in `input_ids` our hash does that already. So: keep the ids AND replace rows, not `inputs_embeds` alone
   (`GGUFGraphBuilder` refuses that for this architecture, for this reason).
3. Positions: interleaved M-RoPE (`LLAMA_ROPE_TYPE_IMROPE`), sections 11 / 11 / 10 of the 32 pairs for time, row, column. Text has the same number in all three, which is the plain rope we run today. A picture that
   starts at position p has time p, row p + y, column p + x for all its tokens, and the text goes on at p + max(rows, columns), NOT at p + tokens.
   From then on a token's rope position is no longer its index. Both are needed: the index for the K/V store and the recurrent state, the position for the rope.
4. The rope is applied in the 10 attention blocks (q, k), in the sparse attention's selection (query, and the averaged key of a block of tokens, which gets the position of its FIRST token, all three parts:
   `qwen4exp.cpp:1016`; the original does the same, "group-start M-RoPE"), and in the MTP block.
5. Gated DeltaNet has no positions: nothing to do.
6. Prefix reuse compares token ids. Two pictures of one size have the same ids: the picture itself has to be part of the comparison, or the second one is answered with the first.

## Steps, each checked before the next

1. Reference values: numpy for a tiny tower, llama.cpp for the real one (patch embedding, block 1, last block, merger; a picture made for the test). Unsloth's `llama-server.exe` with `mtmd.dll` is built on NV1080,
   for the answers of step 6.
2. The tower on every backend that can run it; the tiny one as a unit test, the real one by the command line.
3. Rope positions apart from the index in the attention, the selection and the MTP block; text alone must keep its bits.
4. Rows of a picture in place of the pads; prompts in parts; prefix reuse.
5. Chat template, picture loading and resizing, `GgufGenerator` / the pipeline.
6. The full model against llama.cpp: greedy answers about a few pictures, with and without drafts.

Open for Tuvok: `QwenImage/QwenVisionEncoder.cs` is Qwen2.5-VL's tower on hand-written kernels (`DiTKernels`), its weights from safetensors. A second such class, or the tower as a graph through `InferenceSession`
(layer norm, GELU, rotary and attention exist as operators, the GGUF loader and quantized weights come for free)? My choice is the graph, unless he knows a reason against it.
Not in this plan: video (two frames a time slot, time stamps in the text), several pictures larger than the prompt parts allow to be tested here.
