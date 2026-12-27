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

    /// <summary>
    /// Pickles made to do harm: lists inside lists, an object that holds itself, dictionaries that hold the same one twice, twenty levels deep (a million tensors out of 200 bytes), a memo entry with the number two billion, commands without
    /// the values they need, and steps between values that lead out of the storage or wrap around. All are refused, or give nothing, at once.
    /// </summary>
    [TestMethod]
    public async Task PyTorchCheckpoint_Harmful_IsRefused() => await RunPureTest(async () =>
    {
        const byte Dict = (byte)'}', Set = (byte)'s', Stop = (byte)'.', List = (byte)']', Add = (byte)'a', Put = (byte)'q', Get = (byte)'h', Str = 0x8C, Mark = (byte)'(', Tuple = (byte)'t';
        static byte[] Class(string module, string name) => [(byte)'c', .. System.Text.Encoding.ASCII.GetBytes($"{module}\n{name}\n")];
        static byte[] Word(string s) => [Str, (byte)s.Length, .. System.Text.Encoding.ASCII.GetBytes(s)];
        byte[] Storage(string key, byte count) => [Mark, .. Word("storage"), .. Class("torch", "FloatStorage"), .. Word(key), .. Word("cpu"), (byte)'K', count, Tuple, (byte)'Q'];
        byte[] Tensor(int offset, int[] shape, int[] stride)
        {
            byte[] Ints(int[] all) => [Mark, .. all.SelectMany(n => new[] { (byte)'J' }.Concat(BitConverter.GetBytes(n))), Tuple];
            return [.. Class("torch._utils", "_rebuild_tensor_v2"), Mark, .. Storage("0", 16), (byte)'J', .. BitConverter.GetBytes(offset), .. Ints(shape), .. Ints(stride), 0x89, (byte)'N', Tuple, (byte)'R'];
        }
        byte[] One(byte[] tensor) => [0x80, 2, Dict, .. Word("w"), .. tensor, Set, Stop];

        // what PyTorch writes, so that the refusals below mean something
        var storage = new Dictionary<string, byte[]> { ["0"] = Enumerable.Range(0, 16).SelectMany(i => BitConverter.GetBytes((float)i)).ToArray() };
        float[]? Values(byte[] pickle) { var c = new PyTorchCheckpoint { DataFiles = storage, Tensors = PickleReader.ReadTensors(pickle) }; var st = PyTorchLoader.ToSafeTensors(c); return st.GetTensorFloat32(st.Tensors.Single()); }
        Sf(Values(One(Tensor(1, [2, 3], [3, 1]))) is [1, 2, 3, 4, 5, 6], "a tensor in one row"); Sf(Values(One(Tensor(1, [3, 2], [1, 3]))) is [1, 4, 2, 5, 3, 6], "a turned tensor"); Sf(Values(One(Tensor(15, [1, 1], [900, 7]))) is [15], "sides of one with any step");
        foreach (var (what, offset, shape, stride) in new (string, int, int[], int[])[] { ("behind its storage", 11, [2, 3], [3, 1]), ("before it", -1, [2], [1]), ("steps that lead out", 0, [2, 2], [15, 1]), ("steps back", 5, [2], [-1]), ("more sides than steps", 0, [2, 2], [1]),
            ("a side below 0", 0, [-2, -2], [1, 1]), ("2^62 values of one", 0, [int.MaxValue, int.MaxValue], [0, 0]), ("100 million values of one", 0, [10_000, 10_000], [0, 0]) })
            await SfRefused(what, () => Values(One(Tensor(offset, shape, stride))));

        await SfRead("200,000 lists inside one another", () => PickleReader.ReadTensors([0x80, 2, .. Enumerable.Repeat(List, 200_000), .. Enumerable.Repeat(Add, 199_999), Stop]), 64 << 20);
        await SfRead("a list that holds itself", () => PickleReader.ReadTensors([0x80, 2, List, Put, 0, Get, 0, Add, Stop]));
        await SfRefused("a list that holds itself twice", () => PickleReader.ReadTensors([0x80, 2, List, Put, 0, Get, 0, Add, Get, 0, Add, Stop]), 512 << 20);
        byte[] doubled = [0x80, 2, .. Tensor(0, [1], [1]), Put, 0, .. Enumerable.Range(0, 24).SelectMany(_ => (byte[])[Dict, .. Word("a"), Get, 0, Set, .. Word("b"), Get, 0, Set, Put, 0]), Stop];
        await SfRefused("the same dictionary twice, 24 times", () => PickleReader.ReadTensors(doubled), 128 << 20);
        await SfRefused("entry two billion of the memo", () => PickleReader.ReadTensors([0x80, 2, List, (byte)'r', 0, 0, 0, 0x7F, Stop]));
        await SfRefused("6 million dictionaries", () => PickleReader.ReadTensors([0x80, 2, .. Enumerable.Repeat(Dict, 6_000_000), Stop]), 512 << 20);
        foreach (byte op in "0a2estudlbRQoi\x81\x85\x86\x87\x92\x93".Select(c => (byte)c)) await SfRefused($"command {op:X2} without its values", () => PickleReader.ReadTensors([0x80, 2, op, Stop]));
        foreach (byte op in new byte[] { 0x54, 0x55, 0x58, 0x42, 0x43, 0x8A, 0x8B, 0x8C, 0x8D, 0x8E, 0x96, 0x95, 0x4A, 0x4D, 0x47 }) await SfRefused($"command {op:X2} that ends early", () => PickleReader.ReadTensors([0x80, 2, op, 0xFF]));
        await SfRefused("an unknown command", () => PickleReader.ReadTensors([0x80, 2, 0x5B, Stop])); await SfRefused("no end", () => PickleReader.ReadTensors([0x80, 2, List]));
    });
}
