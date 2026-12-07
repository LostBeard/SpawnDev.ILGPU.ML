using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Trellis2;

using FV = ArrayView1D<float, Stride1D.Dense>;
using IV = ArrayView1D<int, Stride1D.Dense>;
using HV = ArrayView1D<global::ILGPU.Half, Stride1D.Dense>;

/// <summary>
/// The TRELLIS.2 structured-latent decoders (trellis2/models/sc_vaes/sparse_unet_vae.py), shape and texture, on the device.
///   from_latent Linear -> 5 levels of SparseConvNeXt blocks, a channel-to-spatial upsample (C2S) block between levels
///   -> plain LayerNorm -> output Linear.
/// The shape decoder predicts which of the 8 children of every voxel exist (<c>to_subdiv</c>, logit &gt; 0); the texture decoder
/// is given those subdivisions instead (<c>guide</c>), so both walk the same voxel sets. fp16 weights, fp32 activations;
/// the 3x3x3 convolutions run as gathered-row implicit GEMMs (see <see cref="SparseKernels"/>).
/// </summary>
public sealed class SparseVaeDecoder : IDisposable
{
    /// <summary>Test hook: (stage, features, coordinates, voxel count, channels); valid only during the call.</summary>
    public delegate void TapFn(string stage, FV feats, IV coords, int count, int channels);

    /// <summary>The result of <see cref="Decode"/>: features [Count, Channels] and coordinates [Count, 3] on the device.</summary>
    public sealed class Result : IDisposable
    {
        public MemoryBuffer1D<float, Stride1D.Dense> Feats = null!;
        public MemoryBuffer1D<int, Stride1D.Dense> Coords = null!;
        public int Count, Channels, Grid;
        /// <summary>Per-level subdivision logits [n_i, 8] (shape decoder with <c>keepSubdivisions</c>); guides the texture decoder.</summary>
        public List<(MemoryBuffer1D<float, Stride1D.Dense> Logits, int Count)> Subdivisions { get; } = new();
        /// <summary>
        /// Frees the features and coordinates, keeping <see cref="Subdivisions"/> (all the texture decoder needs): the shape decoder's output after its mesh is
        /// extracted (12-07 size audit: [voxels, 7] + [voxels, 3] held through the texture decode, ~0.6 GB at 16M voxels). The caller drains the device first.
        /// </summary>
        public void ReleaseFeatures() { Feats?.Dispose(); Coords?.Dispose(); Feats = null!; Coords = null!; }

        public void Dispose()
        {
            Feats?.Dispose(); Coords?.Dispose();
            foreach (var s in Subdivisions) s.Logits.Dispose();
            Subdivisions.Clear();
        }
    }

    private readonly Accelerator _acc;
    private readonly SparseKernels _sk;
    private readonly DiTKernels _dk;
    private readonly GpuWeights _w;
    private readonly int[] _channels, _numBlocks;
    private readonly int _latentCh, _outCh;
    private readonly bool _predSubdiv;

    /// <summary>Floats of the upsample conv's output held at a time (the rest of the decoder's buffers are at most one voxel tensor each): 128 Mi floats = 512 MB.</summary>
    public static long ChunkFloats { get; set; } = long.TryParse(Environment.GetEnvironmentVariable("TRELLIS2_C2S_CHUNK_FLOATS"), out var cf) && cf > 0 ? cf : 128L << 20;   // env: tests and A/B runs

    /// <summary>
    /// Multiply-adds a sparse 3x3x3 conv sends to the device in one piece (default 2^35, about 69 GFLOP; env TRELLIS2_CONV_MACS): every conv runs over chunks of
    /// rows of at most this much work (a multiple of 64 rows: the neighbour views stay 256-byte aligned), and each chunk is its own command buffer in the
    /// browser. Windows resets a GPU whose one submission runs past ~2 s; an upsample conv at 512 was ~1.8 T multiply-adds in one piece (2026-11-19, Lore: the
    /// texture decode lost the device on an RX 590 in Chrome). The rows are independent, so the chunks give the same values as one dispatch.
    /// </summary>
    public static long MaxConvMacsPerSubmit { get; set; } = long.TryParse(Environment.GetEnvironmentVariable("TRELLIS2_CONV_MACS"), out var cm) && cm > 0 ? cm : 1L << 35;

    // rows of a [rows, 27] sparse conv with cin -> cout channels that fit MaxConvMacsPerSubmit: a multiple of 64, at least 64
    private static long ConvChunkRows(int cin, int cout) => Math.Max(64L, MaxConvMacsPerSubmit / (27L * cin * cout) / 64 * 64);

    // a sparse 3x3x3 conv in chunks of rows (ConvChunkRows), each followed by a browser submit
    private void Conv3Chunked(FV x, IV nbr, HV weight, HV bias, FV o, int rows, int cin, int cout)
    {
        long per = ConvChunkRows(cin, cout);
        for (long r0 = 0; r0 < rows; r0 += per)
        {
            int r = (int)Math.Min(per, rows - r0);
            _sk.Conv3(x, nbr.SubView(r0 * 27, (long)r * 27), weight, bias, o.SubView(r0 * cout, (long)r * cout), r, cin, cout);
            _acc.Submit();
        }
    }

    public int LatentChannels => _latentCh;
    public int OutChannels => _outCh;
    public bool PredictsSubdivision => _predSubdiv;
    public TapFn? Tap { get; set; }

    public SparseVaeDecoder(Accelerator accelerator, SparseKernels sparse, DiTKernels dit, GpuWeights weights)
    {
        _acc = accelerator; _sk = sparse; _dk = dit; _w = weights;
        var a = weights.Args;
        _channels = a.GetProperty("model_channels").EnumerateArray().Select(e => e.GetInt32()).ToArray();
        _numBlocks = a.GetProperty("num_blocks").EnumerateArray().Select(e => e.GetInt32()).ToArray();
        _latentCh = a.GetProperty("latent_channels").GetInt32();
        _predSubdiv = !a.TryGetProperty("pred_subdiv", out var ps) || ps.GetBoolean();
        _outCh = weights.Shape("output_layer.weight")[0];
        foreach (var t in a.GetProperty("block_type").EnumerateArray())
            if (t.GetString() != "SparseConvNeXtBlock3d") throw new NotSupportedException($"block_type {t.GetString()}");
        foreach (var t in a.GetProperty("up_block_type").EnumerateArray())
            if (t.GetString() != "SparseResBlockC2S3d") throw new NotSupportedException($"up_block_type {t.GetString()}");
    }

    private MemoryBuffer1D<float, Stride1D.Dense> F(long n) => _acc.Allocate1D<float>(n);
    private MemoryBuffer1D<int, Stride1D.Dense> I(long n) => _acc.Allocate1D<int>(n);

    /// <summary>
    /// Decode <paramref name="n0"/> latent voxels (<paramref name="latent"/> [n0, latentCh], <paramref name="coords0"/> [n0, 3] on a
    /// <paramref name="grid0"/>^3 lattice). With <paramref name="guide"/> (the shape decoder's subdivisions, one entry per level) a
    /// texture decoder follows that structure; otherwise the subdivisions are predicted, and kept when <paramref name="keepSubdivisions"/>.
    /// </summary>
    public Result Decode(FV latent, IV coords0, int n0, int grid0, IReadOnlyList<(MemoryBuffer1D<float, Stride1D.Dense> Logits, int Count)>? guide = null, bool keepSubdivisions = false, bool forceGuide = false)
        => Task.Run(() => DecodeAsync(latent, coords0, n0, grid0, guide, keepSubdivisions, forceGuide)).GetAwaiter().GetResult();

    // ---------------------------------------------------------------------------------------------------------------------------------
    // ROW BANDS (12-07 size audit). A level's per-voxel maps ([n, C] floats, the 27-neighbour table) are held as bands of rows when one buffer would pass
    // the device's limit (the last level at 1024 is 16.1M voxels x 64 channels = 4.1 GB at 46,668 tokens; WebGPU allows 2 GiB). Every operation is
    // row-local (LayerNorm, the MLP, SiLU, the residuals) or indexed by parent (Channel2Spatial: the children of a band's parents are a contiguous range,
    // children being written in parent order), except the 3x3x3 convolutions: each band's table names the rows it reads, which are marked, compacted into
    // a sorted list, gathered from the bands and renumbered, so a conv reads exactly the rows it would read from one buffer. One band (every level that fits)
    // is the plain path. Bit for bit the same as one band: every output row is the same sum (bands and MLP chunks keep at least 16 rows: the GEMM path does
    // not change with the row count).
    // ---------------------------------------------------------------------------------------------------------------------------------

    /// <summary>The most floats one band buffer (and one conv's gathered input) may hold; null: the device's buffer limit. Internal: a test forces several bands.</summary>
    internal static long? BandFloatsOverride { get; set; }

    /// <summary>The bands the last decode's widest level used (1: every level in one buffer a map).</summary>
    public int LastBandCount { get; private set; }

    /// <summary>The most bands any decode used since a test reset it (the pipelines build their decoders internally). Internal.</summary>
    internal static int MostBandsSeen { get; set; }

    private long BandFloats() => BandFloatsOverride ?? Math.Min(SpawnDev.ILGPU.ML.Ltx.LtxDecodeTiling.Limit(_acc, null) / 4, int.MaxValue);

    private sealed class Level : IDisposable
    {
        public int N, Grid, C;
        public int[] Starts = null!;                                          // B + 1 row starts
        public MemoryBuffer1D<int, Stride1D.Dense>[] Nbr = null!;             // per band: its [rows, 27] table (global rows with one band; gather-list positions with several)
        public MemoryBuffer1D<int, Stride1D.Dense>?[] List = null!;           // per band (several bands): the sorted rows its table reads
        public int[] ListLen = null!;
        public MemoryBuffer1D<float, Stride1D.Dense>? Gather;                 // one band's gathered input [max list, C]
        public int B => Starts.Length - 1;
        public int Rows(int b) => Starts[b + 1] - Starts[b];
        public int MaxRows { get { int m = 0; for (int b = 0; b < B; b++) m = Math.Max(m, Rows(b)); return m; } }
        public void Dispose()
        {
            foreach (var t in Nbr) t?.Dispose();
            foreach (var l in List) l?.Dispose();
            Gather?.Dispose();
        }
    }

    private sealed class Bands : IDisposable
    {
        public readonly Level L; public readonly int C; public readonly MemoryBuffer1D<float, Stride1D.Dense>[] Bufs;
        public Bands(Accelerator acc, Level l, int c)
        {
            L = l; C = c; Bufs = new MemoryBuffer1D<float, Stride1D.Dense>[l.B];
            for (int b = 0; b < l.B; b++) Bufs[b] = acc.Allocate1D<float>(Math.Max(1, (long)l.Rows(b) * c));
        }
        public FV View(int b) => Bufs[b].View.SubView(0, (long)L.Rows(b) * C);
        public void Dispose() { foreach (var b in Bufs) b.Dispose(); }
    }

    // the level's bands and their tables: one band when the widest map fits a buffer; else bands of whole 64-row blocks sized so a band's gathered input fits
    // too (halved until every band's does), the last band never shorter than 64 rows
    private async Task<Level> BuildLevelAsync(IV coords, int n, int grid, int C, long cap)
    {
        using var hash = _sk.BuildHash(coords, n, grid);
        long R = (long)n * C <= cap ? n : Math.Max(64, cap / C / 2 / 64 * 64);
        while (true)
        {
            var starts = new List<int> { 0 };
            for (long s = R; s < n; s += R) starts.Add((int)s);
            if (starts.Count > 1 && n - starts[^1] < 64) starts.RemoveAt(starts.Count - 1);
            starts.Add(n);
            var lv = new Level { N = n, Grid = grid, C = C, Starts = starts.ToArray() };
            lv.Nbr = new MemoryBuffer1D<int, Stride1D.Dense>[lv.B]; lv.List = new MemoryBuffer1D<int, Stride1D.Dense>?[lv.B]; lv.ListLen = new int[lv.B];
            for (int b = 0; b < lv.B; b++)
            {
                lv.Nbr[b] = I((long)lv.Rows(b) * 27);
                _sk.HashNeighbors(coords.SubView((long)lv.Starts[b] * 3, (long)lv.Rows(b) * 3), lv.Rows(b), hash, lv.Nbr[b].View);
            }
            if (lv.B == 1) { await _acc.SynchronizeAsync(); return lv; }
            bool fits = true; int most = 0;
            using (var flag = I(n)) using (var prefix = I(n + 1L))
            {
                for (int b = 0; b < lv.B && fits; b++)
                {
                    flag.View.MemSetToZero();
                    _sk.MarkNeighbors(lv.Nbr[b].View, lv.Rows(b) * 27, flag.View);
                    int len = await _sk.ExclusiveScanAsync(flag.View, n, prefix.View);
                    if ((long)len * C > cap) { fits = false; break; }
                    lv.ListLen[b] = len; most = Math.Max(most, len);
                    lv.List[b] = I(Math.Max(1, len));
                    _sk.CompactIndices(flag.View, prefix.View, lv.List[b]!.View, n);
                    _sk.RemapNeighbors(lv.Nbr[b].View, lv.Rows(b) * 27, prefix.View);
                }
                await _acc.SynchronizeAsync();                        // flag / prefix / hash are freed on return
            }
            if (fits) { lv.Gather = F(Math.Max(1, (long)most * C)); return lv; }
            lv.Dispose();
            if (R <= 64) throw new InvalidOperationException($"the sparse decoder cannot band {n:N0} voxels x {C} channels within {cap * 4:N0}-byte buffers: one 64-row band reads more rows than fit");
            R = Math.Max(64, R / 2 / 64 * 64);
        }
    }

    // a band's conv input: the map itself with one band; else its gathered rows (one pass per band of the map)
    private FV ConvInput(Level lv, Bands x, int b)
    {
        if (lv.B == 1) return x.View(0);
        var g = lv.Gather!.View.SubView(0, Math.Max(1, (long)lv.ListLen[b] * x.C));
        for (int s = 0; s < lv.B; s++) _sk.GatherRows(lv.List[b]!.View, lv.ListLen[b], x.View(s), lv.Starts[s], lv.Rows(s), g, x.C);
        return g;
    }

    private void ConvBands(Level lv, Bands x, string p, Bands y)
    {
        for (int b = 0; b < lv.B; b++) Conv3Chunked(ConvInput(lv, x, b), lv.Nbr[b].View, _w.F16(p + "weight"), _w.F16(p + "bias"), y.View(b), lv.Rows(b), x.C, y.C);
    }

    // the parent of child c: children are written in parent order, parent p owning [off[p], off[p + 1])
    private static int ParentOf(int[] off, int c)
    {
        int lo = 0, hi = off.Length - 2;
        while (lo < hi) { int mid = (lo + hi + 1) >> 1; if (off[mid] <= c) lo = mid; else hi = mid - 1; }
        return lo;
    }

    // the rows [r0, r1) of a banded map into dst (contiguous)
    private static void CopyRows(Bands x, int r0, int r1, FV dst)
    {
        var lv = x.L;
        for (int b = 0; b < lv.B; b++)
        {
            int a = Math.Max(r0, lv.Starts[b]), e = Math.Min(r1, lv.Starts[b + 1]);
            if (e > a) dst.SubView((long)(a - r0) * x.C, (long)(e - a) * x.C).CopyFrom(x.View(b).SubView((long)(a - lv.Starts[b]) * x.C, (long)(e - a) * x.C));
        }
    }

    /// <summary><see cref="Decode"/>, browser-safe (the child counts are awaited readbacks). <paramref name="stopAfterUpsamples"/> &gt; 0 returns after that many channel-to-spatial upsamples with only <see cref="Result.Coords"/> set (a pred_subdiv decoder).</summary>
    public async Task<Result> DecodeAsync(FV latent, IV coords0, int n0, int grid0, IReadOnlyList<(MemoryBuffer1D<float, Stride1D.Dense> Logits, int Count)>? guide = null, bool keepSubdivisions = false, bool forceGuide = false, int stopAfterUpsamples = 0)
    {
        // forceGuide (tests): a pred_subdiv decoder still computes its own logits (tapped as "level{i}_subdiv") but takes the
        // STRUCTURE from the guide, so a low-precision run cannot diverge from the reference voxel sets by one flipped logit.
        if (guide != null && _predSubdiv && !forceGuide) throw new InvalidOperationException("this decoder predicts its own subdivisions; guide is for pred_subdiv=false decoders");
        if (guide == null && !_predSubdiv) throw new InvalidOperationException("this decoder needs the shape decoder's subdivisions (guide)");
        var result = new Result { Grid = grid0 };
        long cap = BandFloats();
        int n = n0, grid = grid0, most = 1;
        var coords = I(n * 3L); coords.View.CopyFrom(coords0.SubView(0, n * 3L));
        var lv = await BuildLevelAsync(coords.View, n, grid, _channels[0], cap);
        most = Math.Max(most, lv.B);
        var x = new Bands(_acc, lv, _channels[0]);
        for (int b = 0; b < lv.B; b++)
            _sk.Linear(latent.SubView((long)lv.Starts[b] * _latentCh, (long)lv.Rows(b) * _latentCh), _w.F16("from_latent.weight"), _w.F16("from_latent.bias"), x.View(b), lv.Rows(b), _latentCh, _channels[0]);
        if (lv.B == 1) Tap?.Invoke("from_latent", x.View(0), coords.View, n, _channels[0]);

        int levels = _channels.Length;
        for (int i = 0; i < levels; i++)
        {
            int C = _channels[i];
            if (_numBlocks[i] > 0)
            {
                // The MLP's hidden tensor [rows, 4C] is the largest of the block (3.7 GB at 1024: more than the 2 GiB a WebGPU buffer can be), so the
                // MLP runs over chunks of rows (a multiple of 64 so every chunk starts on a 256-byte boundary; a short last chunk joins the one before: no
                // chunk under 16 rows, the GEMM path does not change): hid holds one chunk, z one band.
                int mlpRows = (int)Math.Min(n, Math.Max(64L, ChunkFloats / (4L * C) / 64 * 64));
                using var y = new Bands(_acc, lv, C);
                using var z = F((long)lv.MaxRows * C); using var hid = F((long)Math.Min(lv.MaxRows, mlpRows + DiTKernels.ChunkSlack) * 4 * C);
                for (int j = 0; j < _numBlocks[i]; j++)
                {
                    string p = $"blocks.{i}.{j}.";
                    ConvBands(lv, x, p + "conv.", y);
                    for (int b = 0; b < lv.B; b++)
                    {
                        int rowsB = lv.Rows(b);
                        var zb = z.View.SubView(0, (long)rowsB * C);
                        _sk.LayerNorm(y.View(b), zb, _w.F16(p + "norm.weight"), _w.F16(p + "norm.bias"), rowsB, C, 1e-6f);
                        for (int r0 = 0, rows; r0 < rowsB; r0 += rows)
                        {
                            rows = DiTKernels.NextChunk(rowsB - r0, mlpRows);
                            _sk.Linear(zb.SubView((long)r0 * C, (long)rows * C), _w.F16(p + "mlp.0.weight"), _w.F16(p + "mlp.0.bias"), hid.View, rows, C, 4 * C, act: 1);
                            _sk.Linear(hid.View, _w.F16(p + "mlp.2.weight"), _w.F16(p + "mlp.2.bias"), y.View(b).SubView((long)r0 * C, (long)rows * C), rows, 4 * C, C, res: x.View(b).SubView((long)r0 * C, (long)rows * C));
                            _acc.Submit();   // a command buffer per MLP chunk in the browser (DeviceSync.Submit: the GPU watchdog on slower cards)
                        }
                    }
                    for (int b = 0; b < lv.B; b++) (x.Bufs[b], y.Bufs[b]) = (y.Bufs[b], x.Bufs[b]);   // y now holds the old x, reused as scratch
                }
                await _acc.SynchronizeAsync();                       // y / z / hid are freed here (a real drain on the browser)
                if (lv.B == 1) Tap?.Invoke($"level{i}_convnext", x.View(0), coords.View, n, C);
            }
            if (i == levels - 1) break;

            // ---- channel-to-spatial upsample block (blocks.i.<numBlocks[i]>) ----
            string u = $"blocks.{i}.{_numBlocks[i]}.";
            int outC = _channels[i + 1], cc8 = C / 8;
            MemoryBuffer1D<float, Stride1D.Dense> subdiv; bool ownSubdiv;
            if (_predSubdiv)
            {
                subdiv = F((long)n * 8); ownSubdiv = true;
                for (int b = 0; b < lv.B; b++)
                    _sk.Linear(x.View(b), _w.F16(u + "to_subdiv.weight"), _w.F16(u + "to_subdiv.bias"), subdiv.View.SubView((long)lv.Starts[b] * 8, (long)lv.Rows(b) * 8), lv.Rows(b), C, 8);
                if (forceGuide && guide != null)
                {
                    Tap?.Invoke($"level{i}_subdiv", subdiv.View, coords.View, n, 8);
                    if (guide.Count <= i || guide[i].Count != n) throw new InvalidOperationException($"guide level {i} mismatch");
                    subdiv.Dispose(); subdiv = guide[i].Logits; ownSubdiv = false;
                }
            }
            else
            {
                if (guide!.Count <= i || guide[i].Count != n) throw new InvalidOperationException($"guide level {i} has {(guide.Count > i ? guide[i].Count : -1)} voxels, decoder has {n}");
                subdiv = guide[i].Logits; ownSubdiv = false;
            }
            var xn = new Bands(_acc, lv, C);
            for (int b = 0; b < lv.B; b++)
            {
                _sk.LayerNorm(x.View(b), xn.View(b), _w.F16(u + "norm1.weight"), _w.F16(u + "norm1.bias"), lv.Rows(b), C, 1e-6f);
                _sk.SiluInPlace(xn.View(b), lv.Rows(b) * C);
            }
            // The children are counted first, then the conv that gives each parent its 8 children's channels runs over CHUNKS of parents and each chunk is scattered straight into the children's tensor: the [n, 8 * outC]
            // conv output is never held whole (at 1024 it is 3.9 GB, more than the 2 GiB a WebGPU buffer can be, and it is the largest buffer of the decoder).
            using var offsets = I(n + 1);
            int m = await _sk.CountChildrenAsync(subdiv.View, n, offsets.View);
            // A guided decoder must find exactly the children the shape decoder found from the SAME logits. 2026-11-23, Lore (RX 590, Chrome, 5.8.27,
            // 1 run in 5, the GPU shared with another browser): the texture decoder counted 0 children where the shape decoder had 5341 ("guide level 1
            // has 5341 voxels, decoder has 0"). Either the logits changed between the two decoders or the count's GPU work did not run (a WebGPU
            // submit dropped by validation leaves the zero-initialised offsets). Say which, instead of failing one level later with no evidence:
            // recount after a full wait, and count the positive logits on the host. Error path only: the readback happens only on a mismatch.
            if (guide != null && !_predSubdiv && i + 1 < guide.Count && m != guide[i + 1].Count)
            {
                await _acc.SynchronizeAsync();
                int recount = await _sk.CountChildrenAsync(subdiv.View, n, offsets.View);
                var host = await subdiv.View.SubView(0, (long)n * 8).CopyToHostAsync();
                int positive = 0, nan = 0;
                foreach (var v in host) { if (v > 0f) positive++; else if (float.IsNaN(v)) nan++; }
                throw new InvalidOperationException($"guided decoder level {i}: counted {m} children from the guide's logits, the shape decoder had {guide[i + 1].Count}; " +
                    $"recount after a full wait = {recount}; the logits hold {positive} positive of {(long)n * 8} ({nan} NaN). " +
                    (positive == guide[i + 1].Count ? "The logits are intact: the first count's GPU work did not run or was read too early."
                                                    : "The logits changed after the shape decoder used them."));
            }
            var newCoords = I((long)m * 3); using var parent = I(m); using var slot = I(m);
            _sk.WriteChildren(subdiv.View, offsets.View, coords.View, n, newCoords.View, parent.View, slot.View);
            var offHost = await offsets.View.CopyToHostAsync();
            var lvN = await BuildLevelAsync(newCoords.View, m, grid * 2, outC, cap);
            most = Math.Max(most, lvN.B);
            var h2 = new Bands(_acc, lvN, outC);
            {
                long chunkRows = Math.Min(Math.Max(1, ChunkFloats / ((long)outC * 8)), ConvChunkRows(C, outC * 8));   // memory, and the work of one submission
                using var hc = F(Math.Min(chunkRows, lv.MaxRows) * outC * 8);
                for (int b = 0; b < lv.B; b++)
                {
                    var xin = ConvInput(lv, xn, b);
                    for (int r0 = 0; r0 < lv.Rows(b); r0 += (int)chunkRows)
                    {
                        int rows = (int)Math.Min(chunkRows, lv.Rows(b) - r0), p0 = lv.Starts[b] + r0;
                        _sk.Conv3(xin, lv.Nbr[b].View.SubView((long)r0 * 27, (long)rows * 27), _w.F16(u + "conv1.weight"), _w.F16(u + "conv1.bias"), hc.View, rows, C, outC * 8);
                        int c0 = offHost[p0], c1 = offHost[p0 + rows];
                        for (int cb = 0; cb < lvN.B; cb++)                  // the children of these parents, band by band
                        {
                            int a = Math.Max(c0, lvN.Starts[cb]), e = Math.Min(c1, lvN.Starts[cb + 1]);
                            if (e > a) _sk.Channel2SpatialChunk(hc.View, parent.View.SubView(a, e - a), slot.View.SubView(a, e - a), h2.View(cb).SubView((long)(a - lvN.Starts[cb]) * outC, (long)(e - a) * outC), e - a, outC, p0);
                        }
                        _acc.Submit();
                    }
                }
                await _acc.SynchronizeAsync();                       // the chunk buffer and xn are reused / freed below: a real drain on the browser
            }
            xn.Dispose();
            var xs = new Bands(_acc, lvN, cc8);
            if (lv.B == 1 && lvN.B == 1) _sk.Channel2Spatial(x.View(0), parent.View, slot.View, xs.View(0), m, cc8);
            else
            {
                // each child band reads its parents' rows: a contiguous range (children are in parent order), copied out of the parent bands
                int widest = 0; var ranges = new (int P0, int P1)[lvN.B];
                for (int cb = 0; cb < lvN.B; cb++) if (lvN.Rows(cb) > 0) { ranges[cb] = (ParentOf(offHost, lvN.Starts[cb]), ParentOf(offHost, lvN.Starts[cb + 1] - 1) + 1); widest = Math.Max(widest, ranges[cb].P1 - ranges[cb].P0); }
                using var px = F((long)widest * C);
                for (int cb = 0; cb < lvN.B; cb++)
                {
                    if (lvN.Rows(cb) == 0) continue;
                    var (p0, p1) = ranges[cb];
                    CopyRows(x, p0, p1, px.View);
                    _sk.Channel2SpatialChunk(px.View, parent.View.SubView(lvN.Starts[cb], lvN.Rows(cb)), slot.View.SubView(lvN.Starts[cb], lvN.Rows(cb)), xs.View(cb), lvN.Rows(cb), cc8, p0);
                }
                await _acc.SynchronizeAsync();
            }
            var h3 = new Bands(_acc, lvN, outC);
            for (int b = 0; b < lvN.B; b++) _sk.LayerNorm(h2.View(b), h3.View(b), null, null, lvN.Rows(b), outC, 1e-6f);
            h2.Dispose();
            for (int b = 0; b < lvN.B; b++) _sk.SiluInPlace(h3.View(b), lvN.Rows(b) * outC);
            var h4 = new Bands(_acc, lvN, outC);
            ConvBands(lvN, h3, u + "conv2.", h4);
            h3.Dispose();
            for (int b = 0; b < lvN.B; b++) _sk.AddRepeat(h4.View(b), xs.View(b), lvN.Rows(b), outC, outC / cc8);
            xs.Dispose();

            if (!_predSubdiv || !ownSubdiv) { /* guided: the logits belong to the caller */ }
            else if (keepSubdivisions) result.Subdivisions.Add((subdiv, n));
            else subdiv.Dispose();
            x.Dispose(); coords.Dispose(); lv.Dispose();
            x = h4; coords = newCoords; lv = lvN; n = m; grid *= 2;
            if (lv.B == 1) Tap?.Invoke($"level{i}_up", x.View(0), coords.View, n, outC);
            if (stopAfterUpsamples > 0 && i + 1 == stopAfterUpsamples)
            {   // the reference decoder's upsample(x, times): only the coordinates after that many subdivisions, no output layer (the cascade pipelines' high-resolution token set)
                await _acc.SynchronizeAsync();
                x.Dispose(); lv.Dispose();
                result.Coords = coords; result.Count = n; result.Grid = grid;
                LastBandCount = most; MostBandsSeen = Math.Max(MostBandsSeen, most);
                return result;
            }
        }

        // ---- output: F.layer_norm(h.feats) (eps 1e-5, no affine), output_layer ----
        int last = _channels[^1];
        var outF = F((long)n * _outCh);
        using (var ln = F((long)lv.MaxRows * last))
        {
            for (int b = 0; b < lv.B; b++)
            {
                var lnb = ln.View.SubView(0, (long)lv.Rows(b) * last);
                _sk.LayerNorm(x.View(b), lnb, null, null, lv.Rows(b), last, 1e-5f);
                _sk.Linear(lnb, _w.F16("output_layer.weight"), _w.F16("output_layer.bias"), outF.View.SubView((long)lv.Starts[b] * _outCh, (long)lv.Rows(b) * _outCh), lv.Rows(b), last, _outCh);
            }
            await _acc.SynchronizeAsync();
        }
        x.Dispose(); lv.Dispose();
        result.Feats = outF; result.Coords = coords; result.Count = n; result.Channels = _outCh; result.Grid = grid;
        LastBandCount = most; MostBandsSeen = Math.Max(MostBandsSeen, most);
        Tap?.Invoke("out", outF.View, coords.View, n, _outCh);
        return result;
    }

    public void Dispose() { }
}
