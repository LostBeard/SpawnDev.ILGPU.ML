using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML;

using FV = ArrayView1D<float, Stride1D.Dense>;

/// <summary>
/// A live preview of a video sampler: a model-space latent (the sampler's current x0 estimate) to colours without the VAE, one pixel per latent voxel, by a linear map fitted
/// by least squares over clips this library decoded (<c>tools/ltx-harness/fit_latent_preview.py</c>; the tables are in LatentPreview.Factors.g.cs). Cheap enough to show at
/// every denoising step: an LTX latent of a 704x480 x 97 clip is 13 frames of 22 x 15 voxels.
/// </summary>
public sealed partial class LatentPreview
{
    private readonly float[] _w, _b;
    private static LatentPreview? _ltx, _wan;

    /// <summary>LTX-Video 0.9.8: 128 channels, one latent frame per 8 video frames (the first alone), 32 x 32 pixels per voxel.</summary>
    public static LatentPreview Ltx => _ltx ??= new LatentPreview(128, 8, 32, LtxFactors, LtxBias);
    /// <summary>Wan 2.2 TI2V-5B: 48 channels, one latent frame per 4 video frames (the first alone), 16 x 16 pixels per voxel.</summary>
    public static LatentPreview Wan => _wan ??= new LatentPreview(48, 4, 16, WanFactors, WanBias);

    public int Channels { get; }
    /// <summary>Video frames per latent frame (after the first).</summary>
    public int TemporalRatio { get; }
    /// <summary>Pixels per latent voxel side.</summary>
    public int SpatialRatio { get; }

    private LatentPreview(int channels, int temporal, int spatial, float[] factors, float[] bias)
    {
        Channels = channels; TemporalRatio = temporal; SpatialRatio = spatial; _w = factors; _b = bias;
        if (factors.Length != channels * 3 || bias.Length != 3) throw new ArgumentException("the preview table does not match the channel count");
    }

    /// <summary>
    /// Latent frame <paramref name="f"/> of <paramref name="latent"/> ([Channels, <paramref name="frames"/>, <paramref name="h"/>, <paramref name="w"/>] channel-first, model space) as RGBA
    /// bytes, <paramref name="w"/> x <paramref name="h"/> pixels.
    /// </summary>
    public byte[] FrameRgba(float[] latent, int frames, int h, int w, int f)
    {
        int hw = h * w;
        if (latent.Length != (long)Channels * frames * hw) throw new ArgumentException("the latent must be [Channels, frames, h, w]");
        var o = new byte[hw * 4];
        for (int p = 0; p < hw; p++)
        {
            float r = _b[0], g = _b[1], b = _b[2];
            for (int c = 0; c < Channels; c++)
            {
                float v = latent[((long)c * frames + f) * hw + p];
                r += v * _w[c * 3]; g += v * _w[c * 3 + 1]; b += v * _w[c * 3 + 2];
            }
            o[p * 4] = ToByte(r); o[p * 4 + 1] = ToByte(g); o[p * 4 + 2] = ToByte(b); o[p * 4 + 3] = 255;
        }
        return o;
    }

    private static byte ToByte(float v) => (byte)Math.Clamp((int)MathF.Round((v + 1f) * 127.5f), 0, 255);

    /// <summary>
    /// The same preview computed on the device from the sampler's own buffers (rule 4: the latent is not read back, only the preview's RGBA, one pixel per latent voxel): x0 = x - sigma v, then
    /// the linear map. Reads element (channel c, voxel n) at <c>offset + c * channelStride + n * voxelStride</c> (channel-first [C, frames * hw]: hw-stride ... 1; token-major [tokens, C]: 1 ... C),
    /// with one sigma per latent frame. Rounds half away from zero where <see cref="FrameRgba"/> rounds half to even: a channel can differ by one level at an exact half.
    /// </summary>
    public sealed class DeviceRenderer : IDisposable
    {
        private readonly Accelerator _acc;
        private readonly MemoryBuffer1D<float, Stride1D.Dense> _table;
        private readonly int _channels;
        private Action<Index1D, FV, FV, FV, FV, ArrayView1D<int, Stride1D.Dense>, int, int, int, int, int>? _render;

        public DeviceRenderer(Accelerator accelerator, LatentPreview preview)
        {
            _acc = accelerator; _channels = preview.Channels;
            var t = new float[preview._w.Length + 3];
            Array.Copy(preview._w, t, preview._w.Length); Array.Copy(preview._b, 0, t, preview._w.Length, 3);
            _table = accelerator.Allocate1D(t);
        }

        private static int Byte(float v) { float q = (v + 1f) * 127.5f; int i = (int)(q < 0f ? q - 0.5f : q + 0.5f); return i < 0 ? 0 : (i > 255 ? 255 : i); }
        private static void RenderImpl(Index1D idx, FV x, FV v, FV sig, FV table, ArrayView1D<int, Stride1D.Dense> o, int hw, int C, int cs, int ns, int off)
        {
            int n = idx, f = n / hw;
            float sg = sig[f];
            float r = table[3 * C], g = table[3 * C + 1], b = table[3 * C + 2];
            for (int c = 0; c < C; c++)
            {
                long at = off + (long)c * cs + (long)n * ns;
                float val = x[at] - sg * v[at];
                r += val * table[c * 3]; g += val * table[c * 3 + 1]; b += val * table[c * 3 + 2];
            }
            o[n] = Byte(r) | (Byte(g) << 8) | (Byte(b) << 16) | (255 << 24);
        }

        /// <summary>
        /// The preview of every latent frame as RGBA bytes, frame after frame (w x h pixels each), from the sampler's current <paramref name="x"/> and velocity <paramref name="v"/>
        /// (x0 = x - sigma v, <paramref name="frameSigma"/>: one sigma per latent frame). Only the RGBA comes back to the host.
        /// </summary>
        public async Task<byte[]> FramesRgbaAsync(FV x, FV v, float[] frameSigma, int hw, int channelStride, int voxelStride, int offset)
        {
            int n = frameSigma.Length * hw;
            _render ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, FV, FV, ArrayView1D<int, Stride1D.Dense>, int, int, int, int, int>(RenderImpl);
            using var sig = _acc.Allocate1D(frameSigma);
            using var o = _acc.Allocate1D<int>(n);
            _render(n, x, v, sig.View, _table.View, o.View, hw, _channels, channelStride, voxelStride, offset);
            var ints = await o.View.CopyToHostAsync();                                  // drains: sig and o may go
            var bytes = new byte[4 * n];
            Buffer.BlockCopy(ints, 0, bytes, 0, bytes.Length);
            return bytes;
        }

        public void Dispose() => _table.Dispose();
    }
}
