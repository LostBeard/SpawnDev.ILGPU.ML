using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Multimodal;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// <see cref="Gemma4MultimodalProjectorGpu.LoadAsync"/> (the zero-copy mmproj load: header parsed, each tensor streamed to the device, f16 / bf16
    /// widened on the device; audit V4) against the host-weights constructor. The synthetic projector weights are written as an mmproj GGUF with
    /// the three dtypes a real mmproj uses (BF16 patch_embd and audio projection, F16 input projection, F32 the rest), loaded from a stream, and both
    /// projectors run the same image and audio inputs: the outputs must be BIT-identical (the same values reach the same kernels). Every backend.
    /// </summary>
    [TestMethod]
    public async Task Gemma4ProjectorGpu_StreamLoad_MatchesHostWeights() => await RunTest(async accelerator =>
    {
        var w = MakeSyntheticWeights(seed: 777);
        static byte[] F32(float[] a) { var b = new byte[a.Length * 4]; Buffer.BlockCopy(a, 0, b, 0, b.Length); return b; }
        static (byte[] Bytes, float[] Widened) Bf16(float[] a)
        {
            var b = new byte[a.Length * 2]; var r = new float[a.Length];
            for (int i = 0; i < a.Length; i++)
            {
                uint u = BitConverter.SingleToUInt32Bits(a[i]);
                ushort h = (ushort)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);   // round to nearest even
                b[2 * i] = (byte)h; b[2 * i + 1] = (byte)(h >> 8);
                r[i] = BitConverter.UInt32BitsToSingle((uint)h << 16);
            }
            return (b, r);
        }
        static (byte[] Bytes, float[] Widened) F16(float[] a)
        {
            var b = new byte[a.Length * 2]; var r = new float[a.Length];
            for (int i = 0; i < a.Length; i++)
            {
                var h = (System.Half)a[i]; ushort bits = BitConverter.HalfToUInt16Bits(h);
                b[2 * i] = (byte)bits; b[2 * i + 1] = (byte)(bits >> 8);
                r[i] = (float)h;
            }
            return (b, r);
        }
        var pe = Bf16(w.PatchEmbdW!); var mmA = Bf16(w.MmAInputProjW!); var mmW = F16(w.MmInputProjW!);
        var tensors = new List<(string Name, long[] Ne, GGMLType Type, byte[] Data)>
        {
            ("v.patch_embd.weight", new long[] { GpuProjPatchLen, GpuProjD }, GGMLType.BF16, pe.Bytes),
            ("v.patch_embd.bias", new long[] { GpuProjD }, GGMLType.F32, F32(w.PatchEmbdB!)),
            ("v.patch_norm.1.weight", new long[] { GpuProjPatchLen }, GGMLType.F32, F32(w.PatchNorm1W!)),
            ("v.patch_norm.1.bias", new long[] { GpuProjPatchLen }, GGMLType.F32, F32(w.PatchNorm1B!)),
            ("v.patch_norm.2.weight", new long[] { GpuProjD }, GGMLType.F32, F32(w.PatchNorm2W!)),
            ("v.patch_norm.2.bias", new long[] { GpuProjD }, GGMLType.F32, F32(w.PatchNorm2B!)),
            ("v.patch_norm.3.weight", new long[] { GpuProjD }, GGMLType.F32, F32(w.PatchNorm3W!)),
            ("v.patch_norm.3.bias", new long[] { GpuProjD }, GGMLType.F32, F32(w.PatchNorm3B!)),
            ("v.position_embd.weight", new long[] { GpuProjD, GpuProjPosTable, 2 }, GGMLType.F32, F32(w.PosEmbd!)),
            ("mm.input_projection.weight", new long[] { GpuProjD, GpuProjD }, GGMLType.F16, mmW.Bytes),
            ("mm.a.input_projection.weight", new long[] { GpuProjAudioLen, GpuProjD }, GGMLType.BF16, mmA.Bytes),
        };
        var metadata = new (string Key, object Value)[]
        {
            ("general.architecture", "clip"),
            ("clip.has_vision_encoder", 1u),
            ("clip.has_audio_encoder", 1u),
            ("clip.vision.projection_dim", (uint)GpuProjD),
            ("clip.audio.embedding_length", (uint)GpuProjAudioLen),
        };
        var gguf = SerializeGGUF(tensors, metadata);
        // the host-weights reference holds the SAME values the file stores
        var hostW = new Gemma4ProjectorWeights
        {
            EmbedDim = w.EmbedDim, PatchLen = w.PatchLen, AudioFrameLen = w.AudioFrameLen, PosTableLen = w.PosTableLen,
            PatchEmbdW = pe.Widened, PatchEmbdB = w.PatchEmbdB, PatchNorm1W = w.PatchNorm1W, PatchNorm1B = w.PatchNorm1B,
            PatchNorm2W = w.PatchNorm2W, PatchNorm2B = w.PatchNorm2B, PatchNorm3W = w.PatchNorm3W, PatchNorm3B = w.PatchNorm3B,
            PosEmbd = w.PosEmbd, MmInputProjW = mmW.Widened, MmAInputProjW = mmA.Widened,
        };
        using var reference = new Gemma4MultimodalProjectorGpu(accelerator, hostW);
        using var ms = new MemoryStream(gguf, writable: false);
        using var streamed = await Gemma4MultimodalProjectorGpu.LoadAsync(accelerator, ms);
        if (!streamed.SupportsVision || !streamed.SupportsAudio || streamed.EmbedDim != GpuProjD || streamed.PatchLen != GpuProjPatchLen
            || streamed.PosTableLen != GpuProjPosTable || streamed.AudioFrameLen != GpuProjAudioLen)
            throw new Exception($"streamed projector header wrong: vision={streamed.SupportsVision} audio={streamed.SupportsAudio} D={streamed.EmbedDim} " +
                $"PatchLen={streamed.PatchLen} PosTable={streamed.PosTableLen} AudioLen={streamed.AudioFrameLen}");

        var rng = new Random(31);
        const int nCols = 3, nRows = 2, nPatches = nCols * nRows, nFrames = 4;
        var patches = new float[nPatches * GpuProjPatchLen]; for (int i = 0; i < patches.Length; i++) patches[i] = (float)rng.NextDouble();
        var frames = new float[nFrames * GpuProjAudioLen]; for (int i = 0; i < frames.Length; i++) frames[i] = (float)(rng.NextDouble() * 2 - 1);
        var imgRef = await reference.EncodeImageAsync(patches, nPatches, nCols, nRows);
        var imgGot = await streamed.EncodeImageAsync(patches, nPatches, nCols, nRows);
        var audRef = await reference.EncodeAudioAsync(frames, nFrames);
        var audGot = await streamed.EncodeAudioAsync(frames, nFrames);
        static int Diff(float[] a, float[] b) { if (a.Length != b.Length) return -1; int d = 0; for (int i = 0; i < a.Length; i++) if (BitConverter.SingleToInt32Bits(a[i]) != BitConverter.SingleToInt32Bits(b[i])) d++; return d; }
        int di = Diff(imgGot, imgRef), da = Diff(audGot, audRef);
        if (di != 0 || da != 0) throw new Exception($"streamed load differs from the host weights: image {di} of {imgRef.Length} values, audio {da} of {audRef.Length} (-1 = length)");

        bool threw = false;
        try { using var bad = await Gemma4MultimodalProjectorGpu.LoadAsync(accelerator, new NonSeekableStream(gguf)); }
        catch (ArgumentException) { threw = true; }
        if (!threw) throw new Exception("a non-seekable mmproj stream must be refused with an ArgumentException");
        return $"BF16 / F16 / F32 mmproj streamed: image {imgRef.Length} + audio {audRef.Length} values bit-identical to the host-weights projector ({BackendName})";
    });

    private sealed class NonSeekableStream(byte[] data) : MemoryStream(data, writable: false)
    {
        public override bool CanSeek => false;
    }
}
