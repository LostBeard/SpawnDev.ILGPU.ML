#:project ../../SpawnDev.ILGPU.ML/SpawnDev.ILGPU.ML.csproj
#:property PublishAot=false
// The attention of one decode step (one query a head) by itself, with the heads of the models we care about, by context and store type. Launched many times without waiting, so the card's time counts once it is longer than the host's.
// Prints a checksum of the results' bits: two builds that agree in it compute the same.
//
//   dotnet run tools/llm-bench/attention_step_bench.cs -c Release [CUDA|OPENCL]
using ILGPU; using ILGPU.Runtime; using ILGPU.Runtime.Cuda; using SpawnDev.ILGPU.ML; using SpawnDev.ILGPU.ML.Kernels;
using var context = MLContext.Create().ToContext(); string on = args.FirstOrDefault()?.ToUpperInvariant() ?? "CUDA";
using var acc = context.Devices.First(d => d.AcceleratorType.ToString().Equals(on, StringComparison.OrdinalIgnoreCase)).CreateAccelerator(context); Console.WriteLine($"# {acc.Name} ({acc.AcceleratorType}); us an attention, the best of 3 times 200");
foreach (var (name, H, KvH, D, Keys) in new[] { ("Gemma 4 E2B", 8, 1, 256, new[] { 64, 320, 512 }), ("Gemma 4 E2B, no window", 8, 1, 512, new[] { 320, 4096, 32768 }), ("Gemma 3 4B", 8, 4, 256, new[] { 320, 1024 }), ("Mistral 7B, Llama 3.1 8B", 32, 8, 128, new[] { 320, 4096, 32768 }), ("Qwen3.5 / Qwen4", 16, 2, 256, new[] { 320, 4096, 32768 }), ("Qwen2.5 1.5B", 12, 2, 128, new[] { 320, 4096 }) })
    foreach (int keys in Keys)
    {
        int room = keys + 8, n = KvH * room * D; var rng = new Random(3); using var fa = new FusedAttentionKernel(acc);
        float[] R(int count) { var a = new float[count]; for (int i = 0; i < count; i++) a[i] = rng.NextSingle() * 2 - 1; return a; }
        var kHost = R(n); var vHost = R(n); using var q = acc.Allocate1D(R(H * D)); using var o = acc.Allocate1D<float>(H * D);
        using var k = acc.Allocate1D(kHost); using var v = acc.Allocate1D(vHost); using var kb = acc.Allocate1D(kHost.Select(x => (BFloat16)x).ToArray()); using var vb = acc.Allocate1D(vHost.Select(x => (BFloat16)x).ToArray());
        (double Us, ulong Bits) Time(Action run)
        {
            for (int i = 0; i < 20; i++) run(); acc.Synchronize(); double best = 1e9;
            for (int r = 0; r < 3; r++) { var t = System.Diagnostics.Stopwatch.StartNew(); for (int i = 0; i < 200; i++) run(); acc.Synchronize(); best = Math.Min(best, t.Elapsed.TotalMilliseconds * 5); }
            ulong bits = 14695981039346656037; foreach (float x in o.GetAsArray1D()) bits = (bits ^ BitConverter.SingleToUInt32Bits(x)) * 1099511628211; return (best, bits);
        }
        foreach (int most in new[] { 0, int.MaxValue })     // chunks of 64 keys, then of 16
        {
        FusedAttentionKernel.ShortStepKeys = most;
        var a = Time(() => fa.ForwardStrided<float>(q.View, k.View, v.View, o.View, H, KvH, 1, keys, D, true, int.MaxValue, keys - 1, 0f, room * D, null, 0, true, true, true));
        var b = Time(() => fa.ForwardStrided<BFloat16>(q.View, kb.View, vb.View, o.View, H, KvH, 1, keys, D, true, int.MaxValue, keys - 1, 0f, room * D, null, 0, true, true, true));
        Console.WriteLine($"{name,-26} {H,2}/{KvH} heads of {D}, {keys,5} keys, {(most == 0 ? 64 : 16)} a chunk: fp32 {a.Us,7:F1} us ({a.Bits:x16}), bf16 {b.Us,7:F1} us ({b.Bits:x16})");
        }
    }
