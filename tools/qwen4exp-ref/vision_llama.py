"""llama.cpp's own embeddings of a picture (mtmd.dll through ctypes, CPU), against qwen4_vision_ref.py's.

Usage: python vision_llama.py --lib <folder with llama.dll and mtmd.dll> --model <the text model, vocabulary only> --mmproj <mmproj.gguf> --npz <qwen4_vision_ref.py --dump> [--save out.npy]
       python vision_llama.py --lib .. --model .. --mmproj .. --ppm <folder> [--width 1024]    every .ppm there -> <name>.rows.npy, without a comparison
The structs follow llama.h / mtmd.h of the tree the libraries were built from.
"""
import argparse, ctypes as C, os
import numpy as np

WIDTH = 2048      # the text model's
class ModelParams(C.Structure):
    _fields_ = [('devices', C.c_void_p), ('overrides', C.c_void_p), ('n_gpu_layers', C.c_int32), ('split_mode', C.c_int), ('load_mode', C.c_int), ('lazy_mode', C.c_int), ('main_gpu', C.c_int32), ('tensor_split', C.c_void_p),
                ('progress', C.c_void_p), ('progress_data', C.c_void_p), ('kv_overrides', C.c_void_p), ('vocab_only', C.c_bool), ('check_tensors', C.c_bool), ('use_extra_bufts', C.c_bool), ('no_host', C.c_bool),
                ('no_alloc', C.c_bool), ('load_mtp', C.c_bool), ('cpu_host_buffer', C.c_int)]
class ContextParams(C.Structure):
    _fields_ = [('use_gpu', C.c_bool), ('device', C.c_void_p), ('print_timings', C.c_bool), ('n_threads', C.c_int), ('image_marker', C.c_char_p), ('media_marker', C.c_char_p), ('flash_attn_type', C.c_int), ('warmup', C.c_bool),
                ('image_min_tokens', C.c_int), ('image_max_tokens', C.c_int), ('cb_eval', C.c_void_p), ('cb_eval_data', C.c_void_p), ('batch_max_tokens', C.c_int32), ('progress', C.c_void_p), ('progress_data', C.c_void_p)]
class InputText(C.Structure):
    _fields_ = [('text', C.c_char_p), ('text_len', C.c_size_t), ('add_special', C.c_bool), ('parse_special', C.c_bool)]

def main():
    global WIDTH; a = argparse.ArgumentParser(); [a.add_argument(x, required=True) for x in ('--lib', '--model', '--mmproj')]; a.add_argument('--npz'); a.add_argument('--ppm'); a.add_argument('--save'); a.add_argument('--width', type=int, default=WIDTH, help="the text model's: 2048 for Qwen4-35B, 1024 for Qwen3.5-0.8B"); a = a.parse_args(); WIDTH = a.width
    os.add_dll_directory(a.lib); ggml = C.CDLL(os.path.join(a.lib, 'ggml.dll')); L = C.CDLL(os.path.join(a.lib, 'llama.dll')); M = C.CDLL(os.path.join(a.lib, 'mtmd.dll'))
    ggml.ggml_backend_load_all_from_path.argtypes = [C.c_char_p]; ggml.ggml_backend_load_all_from_path(a.lib.encode())
    L.llama_model_default_params.restype = ModelParams; L.llama_model_load_from_file.restype = C.c_void_p; L.llama_model_load_from_file.argtypes = [C.c_char_p, ModelParams]
    p = L.llama_model_default_params(); assert not p.vocab_only and p.use_extra_bufts, 'the struct does not fit the library'
    p.vocab_only = True; p.n_gpu_layers = 0; model = L.llama_model_load_from_file(a.model.encode(), p); assert model
    M.mtmd_context_params_default.restype = ContextParams; M.mtmd_init_from_file.restype = C.c_void_p; M.mtmd_init_from_file.argtypes = [C.c_char_p, C.c_void_p, ContextParams]
    c = M.mtmd_context_params_default(); print('defaults:', c.media_marker, 'threads', c.n_threads, 'flash', c.flash_attn_type, 'batch', c.batch_max_tokens); assert c.batch_max_tokens == 1024, 'the struct does not fit the library'
    c.use_gpu = False; c.flash_attn_type = 0; c.warmup = False; ctx = M.mtmd_init_from_file(a.mmproj.encode(), model, c); assert ctx
    if a.ppm:
        from PIL import Image
        import glob
        for f in sorted(glob.glob(os.path.join(a.ppm, '*.ppm'))): encode(M, ctx, c, np.asarray(Image.open(f).convert('RGB')), None, f[:-4] + '.rows.npy')
    else: z = np.load(a.npz); encode(M, ctx, c, z['picture'], z['out'], a.save)

def encode(M, ctx, c, pic, ref, save):
    h, w, _ = pic.shape; raw = pic.tobytes()
    M.mtmd_bitmap_init.restype = C.c_void_p; M.mtmd_bitmap_init.argtypes = [C.c_uint32, C.c_uint32, C.c_char_p]; bmp = C.c_void_p(M.mtmd_bitmap_init(w, h, raw))
    M.mtmd_input_chunks_init.restype = C.c_void_p; chunks = M.mtmd_input_chunks_init(); text = c.media_marker; t = InputText(text, len(text), False, True)
    M.mtmd_tokenize.argtypes = [C.c_void_p, C.c_void_p, C.POINTER(InputText), C.POINTER(C.c_void_p), C.c_size_t]; assert M.mtmd_tokenize(ctx, chunks, C.byref(t), C.byref(bmp), 1) == 0
    M.mtmd_input_chunks_size.restype = C.c_size_t; M.mtmd_input_chunks_size.argtypes = [C.c_void_p]; M.mtmd_input_chunks_get.restype = C.c_void_p; M.mtmd_input_chunks_get.argtypes = [C.c_void_p, C.c_size_t]
    M.mtmd_input_chunk_get_type.argtypes = [C.c_void_p]; M.mtmd_input_chunk_get_n_tokens.restype = C.c_size_t; M.mtmd_input_chunk_get_n_tokens.argtypes = [C.c_void_p]
    M.mtmd_input_chunk_get_tokens_text.restype = C.POINTER(C.c_int32); M.mtmd_input_chunk_get_tokens_text.argtypes = [C.c_void_p, C.POINTER(C.c_size_t)]
    M.mtmd_encode_chunk.argtypes = [C.c_void_p, C.c_void_p]; M.mtmd_get_output_embd.restype = C.POINTER(C.c_float); M.mtmd_get_output_embd.argtypes = [C.c_void_p]
    for i in range(M.mtmd_input_chunks_size(chunks)):
        k = M.mtmd_input_chunks_get(chunks, i); n = M.mtmd_input_chunk_get_n_tokens(k)
        if M.mtmd_input_chunk_get_type(k) == 0:
            m = C.c_size_t(); ids = M.mtmd_input_chunk_get_tokens_text(k, C.byref(m)); print('text', [ids[j] for j in range(m.value)]); continue
        assert M.mtmd_encode_chunk(ctx, k) == 0; got = np.ctypeslib.as_array(M.mtmd_get_output_embd(ctx), (n, WIDTH)).copy(); print('picture', w, 'x', h, '->', got.shape)
        if save: np.save(save, got)
        if ref is None: continue
        assert got.shape == ref.shape; d = got - ref; cos = (got * ref).sum(-1) / np.linalg.norm(got, axis=-1) / np.linalg.norm(ref, axis=-1)
        print(f'llama.cpp rms {np.sqrt((got ** 2).mean()):.5f}, difference rms {np.sqrt((d ** 2).mean()):.6f}, largest {abs(d).max():.5f}, cosine of a token {cos.min():.6f} to {cos.max():.6f}')
main()
