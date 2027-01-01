using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// The tensors a load keeps on the host (<see cref="GGUFModel.FillDeferredHostReadsAsync"/>): each under all of its names, whether the file gives its ranges in one call, in none, or reads nothing in ranges at all.
    /// Two tensors at one place are read once, a large one by itself, and a failing read is no silent zero.
    /// </summary>
    [TestMethod(Timeout = 60000)]
    public async Task HostReads_InOneCall_AreTheFilesTensors()
    {
        const int Start = 128, Small = 40, Large = 300_000; var random = new Random(5);
        var file = new List<byte>(Enumerable.Repeat((byte)0xEE, Start)); var tensors = new List<GGUFTensorInfo>(); var expected = new Dictionary<string, float[]>();
        for (int i = 0; i <= Small; i++)
        {
            for (int gap = random.Next(3) * 32; gap > 0 || file.Count % 32 != 0; gap--) file.Add(0xEE);
            var values = Enumerable.Range(0, i == Small / 2 ? Large : 1 + i * 7).Select(_ => (float)(Half)(random.NextSingle() * 8 - 4)).ToArray(); bool half = i % 3 == 1;
            tensors.Add(new GGUFTensorInfo { Name = $"t{i}", Dimensions = [values.Length], Type = half ? GGMLType.F16 : GGMLType.F32, DataOffset = (ulong)(file.Count - Start) });
            foreach (var v in values) file.AddRange(half ? BitConverter.GetBytes((Half)v) : BitConverter.GetBytes(v));
            expected[$"t{i}"] = values;
        }
        tensors.Add(new GGUFTensorInfo { Name = "same", Dimensions = tensors[3].Dimensions, Type = tensors[3].Type, DataOffset = tensors[3].DataOffset }); expected["same"] = expected["t3"];
        expected["another name"] = expected["t4"];
        var order = tensors.OrderBy(_ => random.Next()).ToArray();

        async Task Check(string what, Stream source, int together)
        {
            var model = new GGUFModel { SourceStream = source, DataStartOffset = Start, Tensors = tensors.ToArray(), DeferredHostReads = order.Select(t => (t, t.Name == "t4" ? new List<string> { "t4", "another name" } : new List<string> { t.Name })).ToList() };
            var got = new Dictionary<string, float[]>(); await model.FillDeferredHostReadsAsync(got);
            if (got.Count != expected.Count) throw new Exception($"{what}: {got.Count} of {expected.Count} names");
            foreach (var (name, values) in expected) if (!got[name].AsSpan().SequenceEqual(values)) throw new Exception($"{what}: '{name}' is not the file's");
            if (GGUFModel.LastHydrateTogether != together || GGUFModel.LastHydrateTensors != Small + 1) throw new Exception($"{what}: {GGUFModel.LastHydrateTogether} of {GGUFModel.LastHydrateTensors} tensors came in one call, expected {together} of {Small + 1}");
        }
        bool page = OperatingSystem.IsBrowser(); var bytes = file.ToArray();
        await Check("in ranges", new LateRangesStream(bytes), page ? Small : 0);
        await Check("closed for ranges", new LateRangesStream(bytes) { ClosedFrom = 1 }, 0);
        await Check("a plain stream", new MemoryStream(bytes), 0);
        try { await Check("a read that fails", new LateRangesStream(bytes) { FailAt = 1 }, 0); }
        catch (IOException) { return; }
        throw new Exception("a read that failed went unnoticed");
    }
}
