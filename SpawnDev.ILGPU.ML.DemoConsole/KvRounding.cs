using System.Numerics;

/// <summary>
/// What a K/V store of fewer bits would keep of a row, computed on the host: the measurement before the kernels (Plans/turboquant-chat-models-2026-12-28.md, step 1). A row is one token's key or value of one head.
///   q8 / q4   : blocks of 32 values with one scale, as llama.cpp's Q8_0 and Q4_0 (what "-ctk q8_0" and "-ctk q4_0" store)
///   q8b<n>    : 8 bits with one scale for n values instead of 32 (q8b9999: one for a whole row of a head)
///   t8b<n>    : signs flipped and Walsh-Hadamard transform as in TurboQuant, then 8 bits in even steps with one scale for n values (a kernel reads that without a table)
///   tq3 ... tq8: TurboQuant: signs flipped, Walsh-Hadamard transform, then each value to the nearest of 2^bits levels that are best for a normal distribution; one scale a row
///   qjl4      : TurboQuant's form without a bias in products: 3 bits, and one bit a value for the sign of the rest under a random projection
/// </summary>
sealed class KvRounding
{
    private readonly string _kind; private readonly int _bits, _block = 32; private readonly bool _mixed; private readonly float[] _levels, _edges; private readonly Dictionary<int, float[]> _projections = new();
    public KvRounding(string kind)
    {
        if (kind.StartsWith("q8b")) { _block = int.Parse(kind[3..]); kind = "q8"; }
        if (kind.StartsWith("t8b")) { _block = int.Parse(kind[3..]); kind = "q8"; _mixed = true; }
        _kind = kind; _bits = kind[^1] - '0'; if (kind == "qjl4") _bits = 3;
        (_levels, _edges) = kind[0] == 'q' && kind != "qjl4" ? (Array.Empty<float>(), Array.Empty<float>()) : Levels(_bits);
    }

    /// <summary>Bits a value, scales included (a float a row, half a float a block of 32).</summary>
    public double BitsPerValue(int headDim) => _kind switch { "q8" => 8 + 16.0 / Math.Min(_block, headDim), "q4" => 4.5, "qjl4" => 4 + 64.0 / headDim, _ => _bits + 32.0 / headDim };

    public void Apply(float[] values, int headDim) => Parallel.For(0, values.Length / headDim, r => Row(values.AsSpan(r * headDim, headDim)));

    private void Row(Span<float> x)
    {
        if (_mixed)
        {
            for (int at = 0; at < x.Length;)
            {
                int n = 1 << BitOperations.Log2((uint)(x.Length - at)); var y = x.Slice(at, n); for (int i = 0; i < n; i++) y[i] *= Sign(i);
                Hadamard(y); for (int b = 0; b < n; b += _block) Block(y[b..Math.Min(b + _block, n)]);
                Hadamard(y); for (int i = 0; i < n; i++) y[i] *= Sign(i);
                at += n;
            }
            return;
        }
        if (_kind is "q8" or "q4") { for (int at = 0; at < x.Length; at += _block) Block(x[at..Math.Min(at + _block, x.Length)]); return; }
        // a head size that is not a power of two: the largest powers of two one after the other (80 = 64 + 16), each with its own scale
        for (int at = 0; at < x.Length;) { int n = 1 << BitOperations.Log2((uint)(x.Length - at)); Turbo(x.Slice(at, n)); at += n; }
    }

    private void Block(Span<float> x)
    {
        float most = 0; foreach (float v in x) if (MathF.Abs(v) > MathF.Abs(most)) most = v;
        if (most == 0) return;
        if (_kind == "q8") { float s = MathF.Abs(most) / 127; for (int i = 0; i < x.Length; i++) x[i] = MathF.Round(x[i] / s) * s; }
        else { float s = most / -8; for (int i = 0; i < x.Length; i++) x[i] = Math.Clamp(MathF.Round(x[i] / s), -8, 7) * s; }     // the largest value lies on -8, as in Q4_0
    }

    private void Turbo(Span<float> x)
    {
        int n = x.Length; double sum = 0; foreach (float v in x) sum += (double)v * v; if (sum == 0) return;
        Span<float> y = stackalloc float[n]; for (int i = 0; i < n; i++) y[i] = Sign(i) * x[i];
        Hadamard(y); float rms = (float)Math.Sqrt(sum / n);
        Span<float> q = stackalloc float[n]; double yq = 0, qq = 0;
        for (int i = 0; i < n; i++) { q[i] = Nearest(y[i] / rms); yq += (double)y[i] * q[i]; qq += (double)q[i] * q[i]; }
        float scale = (float)(yq / qq);      // the scale that leaves the smallest rest: costs nothing more than the norm
        if (_kind == "qjl4")
        {
            float[] g; lock (_projections) if (!_projections.TryGetValue(n, out g!)) { var random = new Random(n); g = new float[n * n]; for (int i = 0; i < g.Length; i++) g[i] = (float)(Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble())); _projections[n] = g; }
            Span<float> rest = stackalloc float[n]; double left = 0; for (int i = 0; i < n; i++) { rest[i] = y[i] - scale * q[i]; left += (double)rest[i] * rest[i]; }
            float each = (float)(Math.Sqrt(Math.PI / 2) * Math.Sqrt(left) / n); Span<float> back = stackalloc float[n]; back.Clear();
            for (int r = 0; r < n; r++)
            {
                var row = g.AsSpan(r * n, n); float dot = 0; for (int i = 0; i < n; i++) dot += row[i] * rest[i];
                float s = dot >= 0 ? each : -each; for (int i = 0; i < n; i++) back[i] += row[i] * s;
            }
            for (int i = 0; i < n; i++) y[i] = scale * q[i] + back[i];
        }
        else for (int i = 0; i < n; i++) y[i] = scale * q[i];
        Hadamard(y); for (int i = 0; i < n; i++) x[i] = Sign(i) * y[i];
    }

    /// <summary>The rest's share of a row's energy on random normal rows (1,000 of 128): 0.0345 for the best 8 levels and 0.0095 for the best 16 (Max, 1960). Throws when the rounding is not that good.</summary>
    public static void Check()
    {
        foreach (var (kind, known) in new[] { ("tq3", .0345), ("tq4", .0095) })
        {
            var random = new Random(1); var x = new float[128000]; for (int i = 0; i < x.Length; i++) x[i] = (float)(Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble()));
            var y = (float[])x.Clone(); new KvRounding(kind).Apply(y, 128); double rest = 0, all = 0; for (int i = 0; i < x.Length; i++) { rest += ((double)x[i] - y[i]) * ((double)x[i] - y[i]); all += (double)x[i] * x[i]; }
            Console.WriteLine($"  check {kind}: {rest / all:F4} of the energy is lost, known for the best levels: {known}"); if (Math.Abs(rest / all / known - 1) > .05) throw new Exception($"the rounding {kind} is wrong");
        }
    }

    private static float Sign(int i) { uint h = (uint)i * 2654435761u; h ^= h >> 15; h *= 2246822519u; h ^= h >> 13; return (h & 1) == 0 ? 1f : -1f; }

    // keeps lengths: applied twice it gives the row back
    private static void Hadamard(Span<float> x)
    {
        for (int h = 1; h < x.Length; h *= 2) for (int i = 0; i < x.Length; i += 2 * h) for (int j = i; j < i + h; j++) { float a = x[j], b = x[j + h]; x[j] = a + b; x[j + h] = a - b; }
        float s = 1 / MathF.Sqrt(x.Length); for (int i = 0; i < x.Length; i++) x[i] *= s;
    }

    private float Nearest(float v) { int lo = Array.BinarySearch(_edges, v); return _levels[lo < 0 ? ~lo : lo]; }

    // Lloyd's algorithm on the normal distribution: each edge halfway between two levels, each level at the mean of what lies between its edges
    private static (float[] Levels, float[] Edges) Levels(int bits)
    {
        int n = 1 << bits; var level = Enumerable.Range(0, n).Select(i => (i + .5 - n / 2.0) * 8 / n).ToArray(); var edge = new double[n - 1];
        double Density(double x) => double.IsInfinity(x) ? 0 : Math.Exp(-x * x / 2) / Math.Sqrt(2 * Math.PI);
        for (int pass = 0; pass < 20000; pass++)
        {
            for (int i = 0; i < n - 1; i++) edge[i] = (level[i] + level[i + 1]) / 2;
            for (int i = 0; i < n; i++)
            {
                double a = i == 0 ? -12 : edge[i - 1], b = i == n - 1 ? 12 : edge[i], mass = 0; const int Steps = 32;
                for (int s = 0; s <= Steps; s++) mass += Density(a + (b - a) * s / Steps) * (s == 0 || s == Steps ? 1 : s % 2 == 1 ? 4 : 2);
                mass *= (b - a) / Steps / 3; if (mass > 1e-300) level[i] = (Density(a) - Density(b)) / mass;
            }
        }
        return (level.Select(x => (float)x).ToArray(), edge.Select(x => (float)x).ToArray());
    }
}
