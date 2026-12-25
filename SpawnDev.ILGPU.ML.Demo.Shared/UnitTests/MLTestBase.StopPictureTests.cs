using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Flux2;
using SpawnDev.ILGPU.ML.Flux3;
using SpawnDev.ILGPU.ML.Hub;
using SpawnDev.ILGPU.ML.Pipelines;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

/// <summary>Stopping a picture (<see cref="ImageGenerationRequest.Cancel"/>, <see cref="Flux2Request.Cancel"/>, <see cref="Flux3Request.Cancel"/>): it ends where it is, and the device holds what a finished run leaves there.</summary>
public abstract partial class MLTestBase
{
    /// <summary>A source that never delivers: a request to it ends only by its token.</summary>
    private sealed class NeverDelivers : IModelSource
    {
        public int Asked; public Action? OnAsk;
        private async Task<T> Wait<T>(CancellationToken ct) { Asked++; OnAsk?.Invoke(); await Task.Delay(System.Threading.Timeout.Infinite, ct); throw new InvalidOperationException("not reached"); }
        public Task<Stream> OpenAsync(string repoId, string filePath, CancellationToken cancellationToken = default) => Wait<Stream>(cancellationToken);
        public Task<byte[]> FetchBytesAsync(string repoId, string filePath, CancellationToken cancellationToken = default) => Wait<byte[]>(cancellationToken);
        public Task<long?> GetSizeAsync(string repoId, string filePath, CancellationToken cancellationToken = default) => Task.FromResult<long?>(null);
    }

    /// <summary>Local files; <see cref="Inside"/> is called once in the middle of reading the file it names.</summary>
    private sealed class InterruptedFiles(string root) : IModelSource
    {
        private readonly LocalFolderModelSource _files = new(root);
        public readonly List<string> Opened = new();
        public (string File, Action Then)? Inside;
        /// <summary>The part of the last interrupted file that was read after the call, 0 to 1.</summary>
        public double ReadOn => _middle == null ? 0 : (double)_middle.After / _middle.Length;
        private Middle? _middle;
        public async Task<Stream> OpenAsync(string repoId, string filePath, CancellationToken cancellationToken = default)
        {
            Opened.Add(filePath); var s = await _files.OpenAsync(repoId, filePath, cancellationToken);
            if (Inside is not { } inside || inside.File != filePath) return s;
            Inside = null; return _middle = new Middle(s, inside.Then);
        }
        public Task<byte[]> FetchBytesAsync(string repoId, string filePath, CancellationToken cancellationToken = default) => _files.FetchBytesAsync(repoId, filePath, cancellationToken);
        public Task<long?> GetSizeAsync(string repoId, string filePath, CancellationToken cancellationToken = default) => _files.GetSizeAsync(repoId, filePath, cancellationToken);

        private sealed class Middle(Stream s, Action then) : Stream
        {
            private long _read; private bool _done; private readonly long _length = s.Length; public long After;
            private int Count(int n) { _read += n; if (_done) After += n; if (!_done && _read > s.Length / 3) { _done = true; then(); } return n; }
            public override bool CanRead => true; public override bool CanSeek => s.CanSeek; public override bool CanWrite => false; public override long Length => _length;
            public override long Position { get => s.Position; set => s.Position = value; }
            public override int Read(byte[] buffer, int offset, int count) => Count(s.Read(buffer, offset, count));
            public override async ValueTask<int> ReadAsync(Memory<byte> buffer, CancellationToken cancellationToken = default) => Count(await s.ReadAsync(buffer, cancellationToken));
            public override async Task<int> ReadAsync(byte[] buffer, int offset, int count, CancellationToken cancellationToken) => Count(await s.ReadAsync(buffer.AsMemory(offset, count), cancellationToken));
            public override long Seek(long offset, SeekOrigin origin) => s.Seek(offset, origin);
            public override void Flush() { } public override void SetLength(long value) => throw new NotSupportedException(); public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();
            protected override void Dispose(bool disposing) { if (disposing) s.Dispose(); base.Dispose(disposing); }
        }
    }

    /// <summary>All three engines of <see cref="ImageGenerator"/>: a request that is stopped already asks for no file; a stop during the first file's download ends the call, and the next call begins the load again.</summary>
    [TestMethod(Timeout = 120000)]
    public async Task Pictures_StopBeforeAndDuringTheDownload() => await RunTest(async accelerator =>
    {
        foreach (var engine in new[] { ImageEngine.Flux3, ImageEngine.Flux2, ImageEngine.SdTurbo })
        {
            var source = new NeverDelivers(); using var generator = new ImageGenerator(accelerator, source);
            Task Draw(CancellationToken stop) => generator.GenerateAsync(new ImageGenerationRequest { Prompt = "a cat", Engine = engine, Cancel = stop }).WaitAsync(TimeSpan.FromSeconds(20));
            using var before = new CancellationTokenSource(); before.Cancel();
            Ur_Expect(await Ig_Throws<OperationCanceledException>(() => Draw(before.Token)) != null && source.Asked == 0, $"{engine}: stopped before it began, and asked for {source.Asked} files");
            for (int i = 1; i <= 2; i++)
            {
                using var during = new CancellationTokenSource(); source.OnAsk = during.Cancel;
                Ur_Expect(await Ig_Throws<OperationCanceledException>(() => Draw(during.Token)) != null && source.Asked == i, $"{engine}: call {i} stopped during its download ({source.Asked} files asked for)");
            }
        }
    });

    private static Flux2ReferenceImage St_Reference(int w, int h, int k)
    {
        var rgba = new byte[4 * w * h];
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) { int p = 4 * (y * w + x); rgba[p] = (byte)(x * 255 / w); rgba[p + 1] = (byte)(y * 255 / h); rgba[p + 2] = (byte)(80 * k); rgba[p + 3] = 255; }
        return new Flux2ReferenceImage(w, h, rgba);
    }

    /// <summary>
    /// The 4-bit FLUX.2 stopped at every stage, in the middle of each file, in a tiled decode and between pictures: an <see cref="OperationCanceledException"/> each time, the bytes on the device those of a finished run (the
    /// transformer kept when it was loaded, everything else free), and afterwards the same picture as before, byte for byte. The pipeline's creation token is cancelled first: it has no say in the runs.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "HeavyModel")]
    public async Task Flux2_StoppedAnywhere_LeavesTheDeviceAsAFinishedRun() => await RunTest(async accelerator =>
    {
        const string Encoder = Flux2Pipeline.EncoderFile, Transformer = Flux2Pipeline.TransformerFile, VaeEncoder = Flux2Pipeline.VaeEncoderFile, P = "a red teapot on a wooden table", Other = "a blue bicycle in the rain";
        var dir = Path.Combine(F2_Require(accelerator), "hf_upload");
        foreach (var f in new[] { Encoder, Transformer, VaeEncoder, Flux2Pipeline.VaeFile, Flux2Pipeline.TokenizerFile, Flux2Pipeline.NormFile }) if (!File.Exists(Path.Combine(dir, f))) throw new UnsupportedTestException($"{f} not found in {dir}");
        var source = new InterruptedFiles(dir); using var creation = new CancellationTokenSource();
        using var pipe = await Flux2Pipeline.CreateAsync(accelerator, source, "", 512, null, creation.Token); creation.Cancel();
        pipe.KeepTransformerResident = true;
        var refs = new[] { St_Reference(128, 128, 1), St_Reference(128, 128, 2) };
        Flux2Request Request(CancellationToken stop = default, Action<string, int, int>? progress = null, string prompt = P, Flux2ReferenceImage[]? references = null, bool device = false) =>
            new() { Prompt = prompt, Seed = 7, Width = 512, Height = 512, References = references ?? refs, Cancel = stop, Progress = progress, DeviceImage = device };
        async Task<long> Held() { await accelerator.SynchronizeAsync(); pipe.ReleaseDecoderMemory(); return accelerator.AllocatedDeviceBytes; }
        // the most a picture holds at once: of the first prompt, and of a second one beside the kept transformer
        async Task<(Flux2Image Image, long Most)> Watched(Flux2Request r)
        {
            long most = 0; bool over = false; var watch = Task.Run(async () => { while (!Volatile.Read(ref over)) { most = Math.Max(most, accelerator.AllocatedDeviceBytes); await Task.Delay(2); } });
            try { return (await pipe.RunAsync(r), most); } finally { Volatile.Write(ref over, true); await watch; }
        }
        var (_, most1) = await Watched(Request(prompt: Other)); var (first, most2) = await Watched(Request());
        Console.WriteLine($"[Flux2] {accelerator.AcceleratorType}, 512 x 512 with two references: at most {most1 >> 20} MiB held for the first prompt, {most2 >> 20} MiB for a second one with the transformer kept");
        Ur_Expect(most2 < most1 + (512L << 20), $"a second prompt holds {(most2 - most1) >> 20} MiB more than the first: the text encoder was loaded beside the last decode's feature maps");
        long with = await Held(); pipe.ReleaseResident(); long without = await Held();
        Ur_Expect(with - without > 2L << 30, $"the kept transformer is {(with - without) >> 20} MiB: the comparison below would show nothing");

        async Task Stopped(string where, long left, Func<CancellationTokenSource, Task> run)
        {
            using var stop = new CancellationTokenSource(); var threw = await Ig_Throws<OperationCanceledException>(() => run(stop)); long held = await Held();
            Ur_Expect(threw != null, $"stopped {where}: the run went on to its end");
            Ur_Expect(held == left, $"stopped {where}: {held - left} bytes more on the device than after a finished run");
        }
        Action<string, int, int> At(CancellationTokenSource stop, string stage, int step) => (s, i, _) => { if (s == stage && i == step) stop.Cancel(); };
        void ReadNoFurther(string file) => Ur_Expect(source.ReadOn < 0.3, $"after a stop in the {file}'s file {source.ReadOn:P0} of it were still read");
        Task In(CancellationTokenSource stop, string file, Flux2Request request) { source.Inside = (file, stop.Cancel); return pipe.RunAsync(request); }

        await Stopped("before the text encoder", without, s => pipe.RunAsync(Request(s.Token, At(s, "text encoder", 0), "a third prompt")));
        await Stopped("in the text encoder's file", without, s => In(s, Encoder, Request(s.Token, prompt: "a third prompt"))); ReadNoFurther("text encoder");
        await Stopped("before the first reference", without, s => pipe.RunAsync(Request(s.Token, At(s, "reference 1", 0))));
        await Stopped("between two references", without, s => pipe.RunAsync(Request(s.Token, At(s, "reference 2", 1))));
        await Stopped("before the transformer", without, s => pipe.RunAsync(Request(s.Token, At(s, "transformer", 0))));
        await Stopped("in the transformer's file", without, s => In(s, Transformer, Request(s.Token))); ReadNoFurther("transformer");
        await Stopped("before the first step", with, s => pipe.RunAsync(Request(s.Token, At(s, "denoise", 0))));
        await Stopped("before the third step", with, s => pipe.RunAsync(Request(s.Token, At(s, "denoise", 2))));
        await Stopped("before the decoder", with, s => pipe.RunAsync(Request(s.Token, At(s, "vae", 0))));
        await Stopped("in a tiled decode", with, async s => { using var latents = accelerator.Allocate1D(new float[32 * 96 * 96]); s.Cancel(); await pipe.DecodeCoreAsync(latents.View, 48, 48, null, false, s.Token); });
        await Stopped("at the second of three pictures nobody was given", with, s => pipe.RunManyAsync(Request(s.Token, At(s, "denoise 2/3", 1), device: true), new[] { 1, 2, 3 }));
        int given = 0;
        await Stopped("by whoever got the first of three pictures", with, s => pipe.RunManyAsync(Request(s.Token), new[] { 1, 2, 3 }, (_, _) => { given++; s.Cancel(); return Task.CompletedTask; }));
        Ur_Expect(given == 1, $"{given} pictures were given out after the stop at the first");
        pipe.KeepTransformerResident = false;
        await Stopped("before the second step, the transformer not kept", without, s => pipe.RunAsync(Request(s.Token, At(s, "denoise", 1))));

        // on a manager others may wait for the same load: it runs to its end, and the next run takes it
        await using (var residency = new ModelResidency(accelerator))
        {
            pipe.Residency = residency; int loads = source.Opened.Count(f => f == Transformer);
            using (var stop = new CancellationTokenSource()) Ur_Expect(await Ig_Throws<OperationCanceledException>(() => In(stop, Transformer, Request(stop.Token))) != null, "stopped in a managed load: the run went on");
            var last = await pipe.RunAsync(Request());
            Ur_Expect(source.Opened.Count(f => f == Transformer) == loads + 1, "the managed transformer was loaded again after the stop");
            Rp_SameBytes(first.Rgba, last.Rgba, "after all the stops, the first picture again");
            // the picture encoder's file, last: it is built per size, so what is held differs from here on
            using (var stop = new CancellationTokenSource()) Ur_Expect(await Ig_Throws<OperationCanceledException>(() => In(stop, VaeEncoder, Request(stop.Token, references: new[] { St_Reference(128, 192, 3) }))) != null, "stopped in the picture encoder's file: the run went on");
            ReadNoFurther("picture encoder");
            Rp_SameBytes(first.Rgba, (await pipe.RunAsync(Request())).Rgba, "after a stop in the picture encoder's file");
            pipe.Residency = null;
        }
    });

    /// <summary>The same for the 4-bit FLUX 3: before each stage, in its transformer's file, and the same picture afterwards.</summary>
    [TestMethod(Timeout = 1800000, Category = "HeavyModel")]
    public async Task Flux3_StoppedAnywhere_LeavesTheDeviceAsAFinishedRun() => await RunTest(async accelerator =>
    {
        F3_Require(accelerator); var dir = Path.Combine(Environment.GetEnvironmentVariable("F3_DIR") ?? "E:/spawndev-flux3", "hf_upload"); var (encoder, transformer) = Flux3Pipeline.StageFiles(4);
        foreach (var f in new[] { encoder, transformer, Flux3Pipeline.VaeFile, Flux3Pipeline.VaeEncoderFile, Flux3Pipeline.TokenizerFile, Flux3Pipeline.NormFile }) if (!File.Exists(Path.Combine(dir, f))) throw new UnsupportedTestException($"{f} not found in {dir}");
        var source = new InterruptedFiles(dir); using var creation = new CancellationTokenSource();
        using var pipe = await Flux3Pipeline.CreateAsync(accelerator, source, "", null, creation.Token); creation.Cancel();
        pipe.KeepTransformerResident = true; var refs = new[] { St_Reference(128, 128, 1), St_Reference(128, 128, 2) };
        // the references are kept while the same objects are given: a new array of new pictures encodes them again
        Flux3Request Request(CancellationToken stop = default, Action<string, int, int>? progress = null, string caption = "a red teapot on a wooden table", bool again = false) =>
            new() { Caption = caption, Seed = 7, Width = 512, Height = 512, Steps = 4, Cancel = stop, Progress = progress, References = again ? new[] { St_Reference(128, 128, 1), St_Reference(128, 128, 2) } : refs };
        async Task<long> Held() { await accelerator.SynchronizeAsync(); return accelerator.AllocatedDeviceBytes; }
        var first = await pipe.RunAsync(Request()); long with = await Held(); pipe.ReleaseResident(); long without = await Held();
        Ur_Expect(with - without > 2L << 30, $"the kept transformer is {(with - without) >> 20} MiB: the comparison below would show nothing");
        async Task Stopped(string where, long left, string stage, int step, string caption = "a red teapot on a wooden table", bool again = false, string? file = null)
        {
            using var stop = new CancellationTokenSource(); if (file != null) source.Inside = (file, stop.Cancel);
            var threw = await Ig_Throws<OperationCanceledException>(() => pipe.RunAsync(Request(stop.Token, (s, i, _) => { if (s == stage && i == step) stop.Cancel(); }, caption, again))); long held = await Held();
            Ur_Expect(threw != null, $"stopped {where}: the run went on to its end");
            Ur_Expect(held == left, $"stopped {where}: {held - left} bytes more on the device than after a finished run");
        }
        await Stopped("before the text encoder", without, "text encoder", 0);
        await Stopped("in the text encoder's file", without, "", 0, caption: "another caption", file: encoder); Ur_Expect(source.ReadOn < 0.3, $"{source.ReadOn:P0} of the text encoder were read after the stop");
        await Stopped("between two references", without, "reference", 1, again: true);
        await Stopped("before the transformer", without, "transformer", 0);
        await Stopped("in the transformer's file", without, "", 0, file: transformer); Ur_Expect(source.ReadOn < 0.3, $"{source.ReadOn:P0} of the transformer were read after the stop");
        await Stopped("before the first step", with, "denoise", 0);
        await Stopped("before the third step", with, "denoise", 2);
        await Stopped("before the decoder", with, "vae", 0);
        Rp_SameBytes(first.Rgba, (await pipe.RunAsync(Request())).Rgba, "after all the stops, the first picture again");
    });

    // the connection ends, and by then the device is gone too
    private sealed class LosesDevice(Accelerator device) : IModelSource
    {
        public const string Why = "the connection was lost";
        public Task<Stream> OpenAsync(string repoId, string filePath, CancellationToken cancellationToken = default) { device.Dispose(); throw new IOException(Why); }
        public Task<byte[]> FetchBytesAsync(string repoId, string filePath, CancellationToken cancellationToken = default) => throw new NotSupportedException();
    }

    /// <summary>
    /// A load that fails waits for the device before it frees what it had, and when that wait fails as well, the caller still hears why the load failed. In the browser, where a closed device answers with an exception; what a
    /// desktop driver does with one is its own affair.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task FailedLoad_OnALostDevice_SaysWhyItFailed() => await RunTest(async accelerator =>
    {
        if (!OperatingSystem.IsBrowser()) throw new UnsupportedTestException("browser backends only");
        var (context, lost) = await CreateAcceleratorAsync(); using var _ = context;
        string? said = null;
        try { using var pipe = await SpawnDev.ILGPU.ML.Pipelines.ImageGenerationPipeline.CreateAsync(lost, new LosesDevice(lost)); } catch (Exception ex) { said = $"{ex.GetType().Name}: {ex.Message}"; }
        string? wait = null; try { await SpawnDev.ILGPU.ML.AcceleratorExtensions.SynchronizeAsync(lost); } catch (Exception ex) { wait = ex.GetType().Name; }
        Console.WriteLine($"[LostDevice] {accelerator.AcceleratorType}: the load said {said}; waiting for the closed device: {wait ?? "no error"}");
        if (said != $"{nameof(IOException)}: {LosesDevice.Why}") throw new Exception($"the load said: {said ?? "nothing"}");
        if (wait == null) throw new UnsupportedTestException("a closed device waits without an error here: the test shows nothing");
    });
}
