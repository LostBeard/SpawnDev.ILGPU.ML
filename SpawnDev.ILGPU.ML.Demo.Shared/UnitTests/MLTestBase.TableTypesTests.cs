using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Pipelines;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// The batch decoder looks words up in a table of every type it accepts: a prompt and a step behind it give the session engine's logits, whose lookup is compared with the host decoder elsewhere. Files of IQ3_S,
    /// IQ3_XS and IQ4_XS with an output matrix of their own have such tables; they loaded, were called fit to run, and failed at the first question (found by Worf in BrainSpawn, 2026-12-26).
    /// </summary>
    [TestMethod(Timeout = 600000)]
    public Task GgufBatchDecoder_ATableOfEveryType() => RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.WebGPU)) throw new UnsupportedTestException("the batch decoder runs on CUDA, OpenCL and WebGPU");
        using var _simt = PinSimtGemm(); const int Embd = 256, Vocab = 256, Ffn = 512; var prompt = new[] { 3, 250, 0, 77, 255, 77, 128, 9, 31, 200, 1 }; const int next = 142; var wrong = new List<string>(); double most = 0;
        var types = Enum.GetValues<GGMLType>().Distinct().Where(FusedDequantGather.Accepts).ToArray(); foreach (var needed in new[] { GGMLType.IQ3_XXS, GGMLType.IQ3_S, GGMLType.IQ4_XS, GGMLType.Q4_K, GGMLType.BF16 }) if (!types.Contains(needed)) throw new Exception($"{needed} is not among the types");
        foreach (var type in types)
        {
            var file = BuildTinyQuantizedLlamaGGUF(Embd, Vocab, Ffn, 64, new Random(8600 + (int)type), table: type); bool fits = GgufBatchDecoder.Supports(GGUFParser.Parse(file), out string reason);
            if (type == GGMLType.F32) { if (fits) wrong.Add("F32: called fit to run"); continue; }        // the lookup takes it for the position tables of vision towers; the decoder's products do not, and it has to say so
            if (!fits) { wrong.Add($"{type}: not for the batch decoder, {reason}"); continue; }
            var want = new List<float[]>();
            using (var session = InferenceSession.CreateFromGGUF(accelerator, file))
            {
                var tokens = prompt.Append(next).ToArray(); using var ids = accelerator.Allocate1D(tokens.Select(i => (float)i).ToArray()); var o = await session.RunAsync(new Dictionary<string, Tensor> { ["input_ids"] = new Tensor(ids.View, new[] { 1, tokens.Length }, "input_ids") });
                var all = await o["logits"].Data.SubView(0, tokens.Length * Vocab).CopyToHostAsync(); session.ReturnOutputs(o); want.Add(all[^(2 * Vocab)..^Vocab]); want.Add(all[^Vocab..]);
            }
            using var decoder = await GgufBatchDecoder.CreateAsync(accelerator, new MemoryStream(file), maxSeq: 64, maxBatch: 1); var got = new List<float[]>();
            await decoder.PrefillAsync(prompt); got.Add((await decoder.ReadLogitsAsync())[..Vocab]); await decoder.StepAsync(new[] { next }); got.Add((await decoder.ReadLogitsAsync())[..Vocab]);
            for (int s = 0; s < 2; s++)
            {
                double top = want[s].Max(Math.Abs), off = want[s].Zip(got[s], (a, b) => Math.Abs((double)a - b)).Max() / top; if (!(top > 1e-3) || !double.IsFinite(top)) throw new Exception($"{type}: the largest logit is {top}");
                if (!(off <= 2e-3)) wrong.Add($"{type}, {(s == 0 ? "the prompt" : "the step")}: off by {off:E1}"); else most = Math.Max(most, off);
            }
        }
        if (wrong.Count > 0) throw new Exception(string.Join("; ", wrong)); return $"{types.Length} types, off by {most:E1} of the largest logit";
    });
}
