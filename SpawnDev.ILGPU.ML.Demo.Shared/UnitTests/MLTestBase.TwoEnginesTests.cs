using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// Two engines in one process, each with its own accelerator on the same card: one records its decode step again and again while the other allocates, computes and frees (as training does), then both record at the same time. Every answer
    /// has the logits of the engine that runs each step. Until 2026-12-29 the first half ended the process (Worf, 940MX, 3 of 3 runs): a CUDA recording in Global mode forbids every thread of the process to allocate; the second half threw.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task RecordedStep_BesideASecondEngine() => await RunTest(accelerator => TwoEngines(accelerator, shared: false));

    /// <summary>
    /// The same with ONE accelerator for both, as in BrainSpawn (chat, speech, embeddings, training): the other engine launches through the accelerator's default stream and frees its buffers while the chat records. None of it may get into the
    /// recording, and the chat must not go without one because the other engine makes objects. Needs ILGPU 5.4.103-local.3 (a default stream for its own flow only).
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task RecordedStep_BesideASecondEngine_OnTheSameAccelerator() => await RunTest(accelerator => TwoEngines(accelerator, shared: true));

    private async Task TwoEngines(Accelerator accelerator, bool shared)
    {
        if (accelerator.AcceleratorType != AcceleratorType.Cuda) throw new UnsupportedTestException("CUDA's recordings are what concerns other threads");
        const int embd = 256, vocab = 32, ffn = 320, total = 30, prompt = 7, answered = 16, next = 5, rounds = 4; var rng = new Random(3); var tokens = Enumerable.Range(0, total).Select(_ => rng.Next(vocab)).ToArray();
        byte[] model = BuildTinyQwen35GGUF(embd, vocab, ffn, 64, rng); var own = shared ? default : await CreateAcceleratorAsync(); var second = shared ? accelerator : own.accelerator;
        try
        {
            Task<float[][]> Answer(Accelerator on, StepsBy by) => StatefulDecode(on, model, vocab, tokens, prompt, answered, next, by);
            var want = await Answer(accelerator, StepsBy.Running);
            void Same(float[][] got, string which) { for (int i = 0; i < want.Length; i++) for (int v = 0; v < vocab; v++) if (MathF.Abs(got[i][v] - want[i][v]) > 1e-3f * (1f + MathF.Abs(want[i][v]))) throw new Exception($"{which}: step {i}, token {v}: {got[i][v]} instead of {want[i][v]}"); }

            bool stop = false; long made = 0; Exception? trouble = null;
            var other = new Thread(() =>
            {
                try
                {
                    var fill = second.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, float>(FillForSecondEngine); var sizes = new Random(5);
                    while (!Volatile.Read(ref stop))
                    {
                        int n = 1 + sizes.Next(1 << 20); float value = made % 1000; using var b = second.Allocate1D<float>(n); fill(n, b.View.BaseView, value); second.Synchronize(); var last = new float[1]; b.View.SubView(n - 1, 1).CopyToCPU(last);
                        if (last[0] != value) throw new Exception($"the second engine read {last[0]} instead of {value}"); made++;
                    }
                }
                catch (Exception e) { trouble = e; }
            }) { IsBackground = true };
            other.Start();
            try { for (int r = 0; r < rounds; r++) Same(await Task.Run(() => Answer(accelerator, StepsBy.Replaying)), $"beside allocations, round {r}"); }
            finally { Volatile.Write(ref stop, true); other.Join(); }
            if (trouble != null) throw new Exception("the second engine failed beside a recording: " + trouble.Message, trouble);
            if (made < 50) throw new Exception($"the second engine only came to {made} allocations: this proves nothing");

            for (int r = 0; r < rounds; r++)
            {
                var both = await Task.WhenAll(Task.Run(() => Answer(accelerator, StepsBy.Replaying)), Task.Run(() => Answer(second, StepsBy.Replaying))); Same(both[0], $"both recording, round {r}, first"); Same(both[1], $"both recording, round {r}, second");
            }
            Console.WriteLine($"[TwoEngines] {(shared ? "one accelerator" : "two accelerators")}: {rounds} recordings beside {made:N0} allocations of the other engine, {rounds} times both at once");
        }
        finally { if (!shared) { second.Dispose(); own.context.Dispose(); } }
    }

    private static void FillForSecondEngine(Index1D i, ArrayView<float> to, float value) => to[i] = value;
}
