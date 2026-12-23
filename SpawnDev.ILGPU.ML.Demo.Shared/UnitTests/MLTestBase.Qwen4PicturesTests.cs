using System.Text.Json;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    // Pictures among the tokens of Qwen4, on the tiny model with an MTP block and a sparse attention that selects from 12 tokens on. Two pictures of 2 x 3 and 3 x 2 tokens stand in 30 tokens; their rows are random
    // numbers. The expected values come from numpy (tools/qwen4exp-ref/make_synthetic_gguf.py --mtp), whose positions follow transformers' get_rope_index and llama.cpp's M-RoPE.

    /// <summary>The logits of every position and those of the MTP block, for the whole context in one run and for runs that begin and end before, in and behind the pictures.</summary>
    [TestMethod(Timeout = 600000)]
    public async Task Qwen4Pictures_InTheContext_MatchReference() => await RunTest(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator);
        using var _simt = PinSimtGemm();
        var (session, kv, expected, tokens) = await LoadQwen4Mtp(accelerator, lastPositionLogits: false, pictures: true);
        using var _s = session; using var _k = kv; var values = new List<MemoryBuffer1D<float, Stride1D.Dense>>(); double worst = 0, worstMtp = 0;
        try
        {
            var pictures = new List<ContextPictures.Picture>();
            foreach (var p in expected.GetProperty("pictures").EnumerateArray())
            {
                values.Add(accelerator.Allocate1D(p.GetProperty("values").EnumerateArray().Select(v => v.GetSingle()).ToArray()));
                pictures.Add(new(p.GetProperty("start").GetInt32(), p.GetProperty("rows").GetInt32(), p.GetProperty("columns").GetInt32(), values[^1].View));
            }
            var want = expected.GetProperty("logits").EnumerateArray().Select(r => r.EnumerateArray().Select(v => v.GetSingle()).ToArray()).ToArray();
            var wantMtp = expected.GetProperty("mtp").EnumerateArray().Select(r => r.EnumerateArray().Select(v => v.GetSingle()).ToArray()).ToArray();
            // where the runs end: all at once; at the pictures' edges; inside them; and the text behind the last one token by token
            var orders = new List<int[]> { new[] { 30 }, new[] { 5, 11, 15, 21, 30 }, new[] { 7, 9, 18, 24, 30 }, new[] { 22, 23, 24, 25, 26, 27, 28, 29, 30 } };
            foreach (var ends in accelerator.AcceleratorType == AcceleratorType.CPU ? orders.Skip(2).Take(1) : orders)
            {
                string how = $"runs to {string.Join(", ", ends)}"; int at = 0; Tensor? before = null; MemoryBuffer1D<float, Stride1D.Dense>? last = null;
                session.ResetGGUFDecode(); session.SetPictures(pictures);
                foreach (int end in ends)
                {
                    int n = end - at; using var ids = accelerator.Allocate1D(tokens[at..end].Select(i => (float)i).ToArray()); var x = new Tensor(ids.View, new[] { 1, n }, "input_ids");
                    var o = await session.RunDecodeStepAsync(new() { ["input_ids"] = x });
                    var got = await ReadTensor(accelerator, o["logits"]); int vocab = got.Length / n;
                    for (int r = 0; r < n; r++) for (int v = 0; v < vocab; v++)
                    {
                        double d = Math.Abs(got[r * vocab + v] - want[at + r][v]); worst = Math.Max(worst, d);
                        if (!(d < 1e-4)) throw new Exception($"{how}: logit {v} of token {at + r} is {got[r * vocab + v]}, expected {want[at + r][v]}");
                    }
                    // the MTP block over the same tokens: each takes the trunk's residual of the one before
                    var h = o[session.TrunkResidualName!]; int wide = h.Shape[^1];
                    using (var shifted = accelerator.Allocate1D<float>((long)n * wide))
                    {
                        if (last == null) shifted.View.SubView(0, wide).MemSetToZero(); else shifted.View.SubView(0, wide).CopyFrom(last.View);
                        if (n > 1) shifted.View.SubView(wide, (n - 1L) * wide).CopyFrom(h.Data.SubView(0, (n - 1L) * wide));
                        last ??= accelerator.Allocate1D<float>(wide); last.View.CopyFrom(h.Data.SubView((n - 1L) * wide, wide));
                        var draft = await ReadTensor(accelerator, (await session.RunMtpAsync(x, new Tensor(shifted.View, new[] { 1, n, wide }, "h"), at)).Logits);
                        for (int v = 0; v < draft.Length; v++)
                        {
                            double d = Math.Abs(draft[v] - wantMtp[end - 1][v]); worstMtp = Math.Max(worstMtp, d);
                            if (!(d < 1e-4)) throw new Exception($"{how}: the MTP block's logit {v} at token {end - 1} is {draft[v]}, expected {wantMtp[end - 1][v]}");
                        }
                    }
                    at = end;
                }
                last?.Dispose();
            }
            Console.WriteLine($"[qwen4 pictures] {accelerator.AcceleratorType}: 30 tokens with two pictures match the reference, largest error {worst:E2}, the MTP block's {worstMtp:E2}");
        }
        finally { session.DisableGGUFDecode(); foreach (var v in values) v.Dispose(); }
    });

    /// <summary>A session loaded for pictures gives text the bits it has in one that is not, before a picture was set and after one was forgotten.</summary>
    [TestMethod(Timeout = 600000)]
    public async Task Qwen4Pictures_TextAlone_KeepsItsBits() => await RunTest(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator);
        using var _simt = PinSimtGemm();
        var (plain, kv1, _, tokens) = await LoadQwen4Mtp(accelerator); var (able, kv2, _, _) = await LoadQwen4Mtp(accelerator, pictures: true);
        using var _1 = plain; using var _2 = able; using var _3 = kv1; using var _4 = kv2; tokens = tokens.Select(t => t == 7 ? 8 : t).ToArray();
        try
        {
            if (plain.TakesPictures || !able.TakesPictures) throw new Exception("pictures are for the session that asks for them");
            async Task<List<float[]>> Run(InferenceSession s)
            {
                var all = new List<float[]>(); s.ResetGGUFDecode();
                foreach (var part in new[] { tokens[..14], tokens[14..15], tokens[15..16], tokens[16..19] })
                {
                    using var ids = accelerator.Allocate1D(part.Select(i => (float)i).ToArray());
                    all.Add(await ReadTensor(accelerator, (await s.RunDecodeStepAsync(new() { ["input_ids"] = new Tensor(ids.View, new[] { 1, part.Length }, "input_ids") }))["logits"]));
                }
                return all;
            }
            void Same(List<float[]> a, List<float[]> b, string when) { for (int i = 0; i < a.Count; i++) for (int v = 0; v < a[i].Length; v++) if (BitConverter.SingleToInt32Bits(a[i][v]) != BitConverter.SingleToInt32Bits(b[i][v])) throw new Exception($"{when}: run {i}, logit {v} is {b[i][v]}, without the option {a[i][v]}"); }
            var want = await Run(plain); Same(want, await Run(able), "no picture yet");
            using var rows = accelerator.Allocate1D(Enumerable.Range(0, 1 << 14).Select(i => i % 7 - 3f).ToArray());
            able.ResetGGUFDecode(); able.SetPictures(new[] { new ContextPictures.Picture(2, 2, 2, rows.View) });
            using (var ids = accelerator.Allocate1D(tokens[..14].Select(i => (float)i).ToArray()))
            {
                var other = await ReadTensor(accelerator, (await able.RunDecodeStepAsync(new() { ["input_ids"] = new Tensor(ids.View, new[] { 1, 14 }, "input_ids") }))["logits"]);
                if (other.Zip(want[0]).Max(p => Math.Abs(p.First - p.Second)) < 1e-2) throw new Exception("a picture changed nothing");
            }
            Same(want, await Run(able), "after a picture");
        }
        finally { plain.DisableGGUFDecode(); able.DisableGGUFDecode(); }
    });
}
