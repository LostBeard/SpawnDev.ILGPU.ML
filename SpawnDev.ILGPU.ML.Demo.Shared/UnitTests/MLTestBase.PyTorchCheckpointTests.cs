using System.Text.Json;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.PyTorch;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

/// <summary>PyTorch checkpoints: files torch.save wrote (tools/pytorch-checkpoints/make_test_checkpoints.py), in both formats, and pickles made to do harm.</summary>
public abstract partial class MLTestBase
{
    private static readonly string[] PtFiles = ["types.pt", "types-old.pt", "views.pt", "views-old.pt", "training.pt", "parameters.pt", "protocol3.pt", "protocol4.pt", "protocol5.pt", "module.pt"];

    /// <summary>Every tensor of every file has the name, type, shape and values PyTorch says: views that are not in one row, weights that are shared, a training run's file, a whole module, the format before version 1.6.</summary>
    [TestMethod]
    public async Task PyTorchCheckpoint_EveryKindOfFile_GivesPyTorchsValues() => await RunPureTest(async () =>
    {
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        using var expected = JsonDocument.Parse(await http.GetByteArrayAsync("test-models/pt/expected.json")); int values = 0;
        foreach (string file in PtFiles)
        {
            var bytes = await http.GetByteArrayAsync($"test-models/pt/{file}");
            if (InferenceSession.DetectModelFormat(bytes) != ModelFormat.PyTorch) throw new Exception($"{file}: taken for {InferenceSession.DetectModelFormat(bytes)}");
            var checkpoint = PyTorchLoader.Parse(bytes); var weights = PyTorchLoader.ToSafeTensors(checkpoint); var want = expected.RootElement.GetProperty(file);
            string names = string.Join(" ", checkpoint.TensorNames.Order(StringComparer.Ordinal)), wanted = string.Join(" ", want.EnumerateObject().Select(t => t.Name).Order(StringComparer.Ordinal));
            if (names != wanted) throw new Exception($"{file}: tensors {names}, not {wanted}");
            foreach (var t in want.EnumerateObject())
            {
                var meta = checkpoint.Tensors.Single(x => x.Name == t.Name); var info = weights.Tensors.Single(x => x.Name == t.Name);
                string dtype = t.Value.GetProperty("dtype").GetString()!; var shape = t.Value.GetProperty("shape").EnumerateArray().Select(x => x.GetInt32()).ToArray(); var numbers = t.Value.GetProperty("values").EnumerateArray().Select(x => (float)x.GetDouble()).ToArray();
                if (meta.DType != dtype || !info.Shape.SequenceEqual(shape)) throw new Exception($"{file} {t.Name}: {meta.DType} ({string.Join(",", info.Shape)}), not {dtype} ({string.Join(",", shape)})");
                var got = weights.GetTensorFloat32(info) ?? []; if (!got.SequenceEqual(numbers)) throw new Exception($"{file} {t.Name}: {string.Join(" ", got.Take(12))}, not {string.Join(" ", numbers.Take(12))}");
                values += got.Length;
            }
        }
        if (values < 300) throw new Exception($"only {values} values compared");
    });

    /// <summary>
    /// Small files that take the same large value again and again: a pickle names a value once and takes it again with two bytes, however large it is. Each of these is refused at once; without the reader's count it would be read to
    /// its end, in a time that grows with the square of its size. The largest real files take each value a few times.
    /// </summary>
    [TestMethod]
    public async Task PyTorchCheckpoint_TheSameValuesOverAndOver_AreRefused() => await RunPureTest(async () =>
    {
        const byte Dict = (byte)'}', Set = (byte)'s', Stop = (byte)'.', List = (byte)']', Put = (byte)'q', Get = (byte)'h', Str = 0x8C, Mark = (byte)'(', Tuple = (byte)'t';
        static byte[] Class(string module, string name) => [(byte)'c', .. System.Text.Encoding.ASCII.GetBytes($"{module}\n{name}\n")];
        static byte[] Word(string s) => [Str, (byte)s.Length, .. System.Text.Encoding.ASCII.GetBytes(s)];
        static byte[] Again(int times, params byte[] what) => Enumerable.Repeat(what, times).SelectMany(x => x).ToArray();
        byte[] longWord = [(byte)'X', .. BitConverter.GetBytes(1 << 20), .. Enumerable.Repeat((byte)'k', 1 << 20)], number = [(byte)'K', 1];
        await SfRefused("a list of 20,000 pairs made a dictionary 20,000 times", () => PickleReader.ReadTensors([0x80, 2, .. Class("collections", "OrderedDict"), Put, 1, .. Word("a"), .. number, 0x86, Put, 2, List, Mark, .. Again(20_000, Get, 2), (byte)'e', 0x85, Put, 3,
            .. Again(20_000, Get, 1, Get, 3, (byte)'R', (byte)'0'), Stop]), 512 << 20);
        await SfRefused("a key of a million letters set 3,000 times", () => PickleReader.ReadTensors([0x80, 2, .. longWord, Put, 1, Dict, .. Again(3_000, Get, 1, (byte)'N', Set), Stop]), 64 << 20);
        await SfRefused("a storage with a name of a million letters 3,000 times", () => PickleReader.ReadTensors([0x80, 2, Mark, .. Word("storage"), .. Class("torch", "FloatStorage"), .. longWord, .. Word("cpu"), .. number, Tuple, Put, 1, .. Again(3_000, Get, 1, (byte)'Q', (byte)'0'), Stop]), 64 << 20);
        await SfRefused("a list of 20,000 numbers in 20,000 places", () => PickleReader.ReadTensors([0x80, 2, List, Mark, .. Again(20_000, number), (byte)'e', Put, 1, List, Mark, .. Again(20_000, Get, 1), (byte)'e', Stop]), 512 << 20);
        byte[] far = [0x80, 2, List, (byte)'r', .. BitConverter.GetBytes(16 << 20), .. new byte[16 << 20]];
        await SfRefused("entry 16 million of the memo at the ninth byte", () => PickleReader.ReadTensors(far), 64 << 20);
        // a file that takes one name 200,000 times, as the states of an optimizer do, is read
        await SfRead("200,000 dictionaries with the same key", () => PickleReader.ReadTensors([0x80, 2, .. Word("a_name_as_long_as_the_names_of_an_optimizer"), Put, 1, (byte)'0', List, Mark, .. Again(200_000, Dict, Get, 1, (byte)'K', 1, Set), (byte)'e', Stop]), 512 << 20);
    });
}
