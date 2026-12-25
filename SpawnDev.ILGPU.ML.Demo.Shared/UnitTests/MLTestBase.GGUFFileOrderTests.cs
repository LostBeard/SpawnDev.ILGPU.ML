using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>A stream over bytes that notes where each read began and how far it went.</summary>
    private sealed class NotingStream(byte[] bytes) : MemoryStream(bytes)
    {
        public readonly List<(long From, long To)> Reads = [];
        public override int Read(byte[] buffer, int offset, int count) { long at = Position; int n = base.Read(buffer, offset, count); if (n > 0) Reads.Add((at, at + n)); return n; }
        public override int Read(Span<byte> buffer) => base.Read(buffer);         // comes back to the Read above, as for every class derived from MemoryStream
        public override Task<int> ReadAsync(byte[] buffer, int offset, int count, CancellationToken ct) => Task.FromResult(Read(buffer, offset, count));
        public override ValueTask<int> ReadAsync(Memory<byte> buffer, CancellationToken ct = default) => ValueTask.FromResult(Read(buffer.Span));
    }

    /// <summary>
    /// A GGUF whose tensors lie the other way round than the graph names them is read from its start to its end: after the header, reading steps back once at most, from the small weights the host keeps to the large ones of the device.
    /// Over HTTP each step back throws away what was on its way: a model of 676 MB took 2.9 GB. The model gives the values it gives when it is loaded from memory.
    /// </summary>
    [TestMethod]
    public async Task GGUFSession_Stream_ReadsInTheOrderOfTheFile() => await RunTest(async accelerator =>
    {
        using var _simt = PinSimtGemm(); const int vocab = 32; var bytes = BuildTinyQuantizedLlamaGGUF(256, vocab, 320, 64, new Random(2026), backwards: true);
        async Task<float[]> Logits(InferenceSession session)
        {
            using var ids = accelerator.Allocate1D(new float[] { 3 }); var o = await session.RunAsync(new Dictionary<string, Tensor> { ["input_ids"] = new Tensor(ids.View, [1, 1], "input_ids") });
            using var kept = accelerator.Allocate1D<float>(vocab); await kept.View.CopyFromAsync((o.TryGetValue("logits", out var l) ? l : o.Values.First()).Data.SubView(0, vocab)); await accelerator.SynchronizeAsync(); return await kept.CopyToHostAsync<float>(0, vocab);
        }
        float[] want; using (var whole = InferenceSession.CreateFromGGUF(accelerator, bytes)) want = await Logits(whole);
        var file = new NotingStream(bytes); float[] got; using (var session = await InferenceSession.CreateFromGGUFStreamAsync(accelerator, file)) got = await Logits(session);
        for (int i = 0; i < vocab; i++) if (!(MathF.Abs(got[i] - want[i]) <= 1e-4f * MathF.Max(1f, MathF.Abs(want[i])))) throw new Exception($"logit {i}: {got[i]} from the stream, {want[i]} from memory");
        long data = GGUF.GGUFParser.Parse(bytes).DataStartOffset; var reads = file.Reads.Where(r => r.From >= data).ToList(); int back = 0; for (int i = 1; i < reads.Count; i++) if (reads[i].From < reads[i - 1].To) back++;
        string how = $"{reads.Count} reads of weights, {back} steps back"; Console.WriteLine($"[GGUF] {accelerator.AcceleratorType}: {how}"); if (reads.Count < 11 || back > 1) throw new Exception($"{how}: {string.Join(", ", reads.Select(r => r.From - data))}"); return how;
    });
}
