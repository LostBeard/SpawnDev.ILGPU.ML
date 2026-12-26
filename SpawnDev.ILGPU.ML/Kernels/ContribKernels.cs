using ILGPU;
using ILGPU.Runtime;
using V = ILGPU.Runtime.ArrayView1D<float, ILGPU.Stride1D.Dense>;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>Kernels of the smaller operators of ONNX Runtime (domain com.microsoft). Every thread writes one element, so that they run on every backend.</summary>
public class ContribKernels(Accelerator accelerator)
{
    private Action<Index1D, V, V, float, float>? _affine;
    private Action<Index1D, V, V, int>? _scaleRows;
    private Action<Index1D, V, V, V, int, int, int>? _distance;
    private Action<Index1D, V, V, V, V, Crop>? _crop;
    private Action<Index1D, V, V, V, Pool>? _pool;
    private Action<Index1D, V, V, Slices>? _slices;
    private Action<Index1D, V, V, int, int, int>? _repeats;
    private Action<Index1D, V, V, V, V, V, Words>? _words;
    private Action<Index1D, V, V, V, V, V, Axes>? _axes;
    private Action<Index1D, V, V, V, Streams>? _reduce;
    private Action<Index1D, V, V, V, V, V, Streams>? _inject;
    private Action<Index1D, V, V, V, int>? _agreement;
    private Action<Index1D, V, V, V, Route>? _groupScores;
    private Action<Index1D, V, V, V, V, Route>? _routed;
    private Action<Index1D, V, V, V, V, Nibbles>? _nibbles;

    /// <summary>output = scale * x + shift.</summary>
    internal void Affine(V x, V output, int count, float scale, float shift) { if (count > 0) (_affine ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, float, float>(AffineImpl))(count, x, output, scale, shift); }

    private static void AffineImpl(Index1D i, V x, V output, float scale, float shift) => output[i] = scale * x[i] + shift;

    /// <summary>Products of complex numbers; the table holds the rank, then for every dimension its size and the steps of a and b.</summary>
    internal void ComplexProduct(V a, V b, V output, ArrayView1D<int, Stride1D.Dense> table, int count, bool conjugate)
    {
        if (count > 0) (_complex ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, ArrayView1D<int, Stride1D.Dense>, int>(ComplexImpl))(count, a, b, output, table, conjugate ? 1 : 0);
    }

    private static void ComplexImpl(Index1D i, V a, V b, V output, ArrayView1D<int, Stride1D.Dense> table, int conjugate)
    {
        int rest = i / 2, part = i - rest * 2, ia = 0, ib = 0;
        for (int d = table[0] - 1; d >= 0; d--)
        {
            int size = table[1 + 3 * d], next = rest / size, at = rest - next * size;
            ia += at * table[2 + 3 * d]; ib += at * table[3 + 3 * d]; rest = next;
        }
        float a0 = a[2 * ia], a1 = a[2 * ia + 1], b0 = b[2 * ib], b1 = b[2 * ib + 1]; if (conjugate != 0) b1 = -b1;
        output[i] = part == 0 ? a0 * b0 - a1 * b1 : a0 * b1 + a1 * b0;
    }

    /// <summary>What a bias by relative position needs: the buckets of a head, where those of the keys behind their query begin (0: all of these fall into the first), and the last distance the table of distances has.</summary>
    public struct Positions { public int Queries, Keys, Buckets, Behind, Last; }

    internal void PositionBias(V table, ArrayView1D<int, Stride1D.Dense> buckets, V output, int count, Positions s)
    {
        if (count > 0) (_positions ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, ArrayView1D<int, Stride1D.Dense>, V, Positions>(PositionsImpl))(count, table, buckets, output, s);
    }

    private static void PositionsImpl(Index1D i, V table, ArrayView1D<int, Stride1D.Dense> buckets, V output, Positions s)
    {
        int row = i / s.Keys, key = i - row * s.Keys, head = row / s.Queries, query = row - head * s.Queries, distance = query - key, from = 0;
        if (distance < 0) { from = s.Behind; distance = s.Behind > 0 ? -distance : 0; }
        output[i] = table[head * s.Buckets + from + buckets[IntrinsicMath.Min(distance, s.Last)]];
    }

    /// <summary>The numbers of a SwiGLU; a limit of 0 or less is none.</summary>
    public struct Gated { public float Alpha, Beta, Limit; public int Half; }

    /// <summary>With gate and up in tensors of their own.</summary>
    internal void SwiGLU(V gate, V up, V output, int count, Gated s) { if (count > 0) (_gated ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, Gated>(GatedImpl))(count, gate, up, output, s); }
    /// <summary>With the gate in the first half of every row and up in the second.</summary>
    internal void SwiGLU(V both, V output, int count, Gated s) { if (count > 0) (_gatedHalves ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, Gated>(GatedHalvesImpl))(count, both, output, s); }

    private static void GatedImpl(Index1D i, V gate, V up, V output, Gated s) => output[i] = Gate(gate[i], up[i], s);
    private static void GatedHalvesImpl(Index1D i, V both, V output, Gated s) { int row = i / s.Half, at = row * s.Half + i; output[i] = Gate(both[at], both[at + s.Half], s); }

    private static float Gate(float gate, float up, Gated s)
    {
        if (s.Limit > 0f) { gate = Math.Min(gate, s.Limit); up = Math.Max(-s.Limit, Math.Min(up, s.Limit)); }
        // the exponential in two halves: far below zero it would be 0 before large factors are on it
        float x = s.Alpha * gate, half = MathF.Exp(-.5f * Math.Abs(x)), whole = half * half, more = up + s.Beta;
        return x < 0f ? gate * half * more * half / (1f + whole) : gate * more / (1f + whole);
    }

    /// <summary>output = x * cos(angle) + turned * sin(angle), with the angles of <paramref name="each"/> values for every head.</summary>
    internal void TurnBy(V x, V turned, V angles, V output, int count, int heads, int each) { if (count > 0) (_turnBy ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, V, int, int>(TurnByImpl))(count, x, turned, angles, output, heads, each); }

    private static void TurnByImpl(Index1D i, V x, V turned, V angles, V output, int heads, int each)
    {
        int row = i / each; float angle = angles[row / heads * each + (i - row * each)];
        output[i] = x[i] * MathF.Cos(angle) + turned[i] * MathF.Sin(angle);
    }

    private Action<Index1D, V, V, V, ArrayView1D<int, Stride1D.Dense>, int>? _complex;
    private Action<Index1D, V, ArrayView1D<int, Stride1D.Dense>, V, Positions>? _positions;
    private Action<Index1D, V, V, V, Gated>? _gated;
    private Action<Index1D, V, V, Gated>? _gatedHalves;
    private Action<Index1D, V, V, V, V, int, int>? _turnBy;

    /// <summary>output = the number of a row, 0 where there is no such row.</summary>
    internal void RowOrFirst(V rows, V output, int count, int there) { if (count > 0) (_rowOrFirst ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, int>(RowOrFirstImpl))(count, rows, output, there); }

    private static void RowOrFirstImpl(Index1D i, V rows, V output, int there) { float row = rows[i]; if (row < 0f || row >= there) row = 0f; output[i] = row; }

    /// <summary>x = max(x, 0) squared.</summary>
    internal void SquaredRelu(V x, int count) { if (count > 0) (_squaredRelu ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V>(SquaredReluImpl))(count, x); }

    private static void SquaredReluImpl(Index1D i, V x) { float y = Math.Max(x[i], 0f); x[i] = y * y; }

    private Action<Index1D, V, V, int>? _rowOrFirst;
    private Action<Index1D, V>? _squaredRelu;

    /// <summary>Multiplies every row of <paramref name="wide"/> values with <paramref name="scale"/>.</summary>
    internal void ScaleRows(V x, V scale, int count, int wide) { if (count > 0) (_scaleRows ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, int>(ScaleRowsImpl))(count, x, scale, wide); }

    private static void ScaleRowsImpl(Index1D i, V x, V scale, int wide) => x[i] *= scale[i % wide];

    /// <summary>output [rows of a, rows of b]: the distance of each pair, or its square. From the differences, which keeps what a difference of squares loses for near neighbours.</summary>
    internal void Distances(V a, V b, V output, int rowsA, int rowsB, int width, bool squared)
    {
        if (rowsA > 0 && rowsB > 0) (_distance ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, int, int, int>(DistanceImpl))(checked(rowsA * rowsB), a, b, output, rowsB, width, squared ? 1 : 0);
    }

    private static void DistanceImpl(Index1D i, V a, V b, V output, int rowsB, int width, int squared)
    {
        int from = i / rowsB * width, to = i % rowsB * width; float sum = 0f;
        for (int k = 0; k < width; k++) { float d = a[from + k] - b[to + k]; sum += d * d; }
        output[i] = squared != 0 ? sum : MathF.Sqrt(sum);
    }

    /// <summary>What <see cref="Crops"/> cuts out. Public because ILGPU's launchers, in an assembly of their own, take it; so are the others here.</summary>
    public struct Crop
    {
        /// <summary>Channels, height and width of a picture, height and width of a crop, 1 for the nearest pixel, and the value outside of the picture.</summary>
        public int Channels, Height, Width, OutHeight, OutWidth, Nearest;
        /// <summary>The value outside of the picture.</summary>
        public float Outside;
    }

    /// <summary>output [boxes, channels, height, width]: each box (y1, x1, y2, x2 as parts of the picture, corners on corners) at a size of its own.</summary>
    internal void Crops(V pictures, V boxes, V which, V output, int count, Crop s) { if (count > 0) (_crop ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, V, Crop>(CropImpl))(count, pictures, boxes, which, output, s); }

    private static float Place(float first, float last, int at, int count, int size)
    {
        if (count <= 1) return 0.5f * (first + last) * (size - 1);
        if (at == 0) return first * (size - 1);
        if (at == count - 1) return last * (size - 1);
        return first * (size - 1) + at * ((last - first) * (size - 1) / (count - 1));
    }

    private static void CropImpl(Index1D i, V pictures, V boxes, V which, V output, Crop s)
    {
        int x = i % s.OutWidth, y = i / s.OutWidth % s.OutHeight, plane = i / (s.OutWidth * s.OutHeight), box = plane / s.Channels, channel = plane % s.Channels;
        float v = Place(boxes[box * 4], boxes[box * 4 + 2], y, s.OutHeight, s.Height), u = Place(boxes[box * 4 + 1], boxes[box * 4 + 3], x, s.OutWidth, s.Width), value = s.Outside;
        if (v >= 0f && v <= s.Height - 1 && u >= 0f && u <= s.Width - 1)
        {
            int start = ((int)which[box] * s.Channels + channel) * s.Height * s.Width;
            if (s.Nearest != 0) value = pictures[start + (int)MathF.Floor(v + 0.5f) * s.Width + (int)MathF.Floor(u + 0.5f)];
            else
            {
                int top = (int)MathF.Floor(v), left = (int)MathF.Floor(u), below = top < v ? top + 1 : top, right = left < u ? left + 1 : left; float dy = v - top, dx = u - left;
                float a = pictures[start + top * s.Width + left], b = pictures[start + top * s.Width + right], c = pictures[start + below * s.Width + left], d = pictures[start + below * s.Width + right];
                float upper = a + (b - a) * dx, lower = c + (d - c) * dx; value = upper + (lower - upper) * dy;
            }
        }
        output[i] = value;
    }

    /// <summary>Pooling windows over one to three axes; a missing axis has the size 1.</summary>
    public struct Pool
    {
        /// <summary>The input's sizes.</summary>
        public int A, B, C;
        /// <summary>The output's sizes.</summary>
        public int OutA, OutB, OutC;
        /// <summary>The window's sizes.</summary>
        public int KernelA, KernelB, KernelC;
        /// <summary>Steps from one window to the next.</summary>
        public int StepA, StepB, StepC;
        /// <summary>Padding before the first value.</summary>
        public int PadA, PadB, PadC;
        /// <summary>Planes the mask has; the planes of the input take them in turn.</summary>
        public int Masks;
        /// <summary>1: one axis. With more, ONNX Runtime never looks at the mask of a plane's first value.</summary>
        public int OneAxis;
    }

    /// <summary>The largest value of each window up to the first masked one of a row (the last axis), as ONNX Runtime has it; the first value of a plane is never masked.</summary>
    internal void MaskedPool(V x, V mask, V output, int count, Pool s) { if (count > 0) (_pool ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, Pool>(PoolImpl))(count, x, mask, output, s); }

    private static void PoolImpl(Index1D i, V x, V mask, V output, Pool s)
    {
        int size = s.OutA * s.OutB * s.OutC, plane = i / size, at = i % size, c0 = at % s.OutC * s.StepC - s.PadC, b0 = at / s.OutC % s.OutB * s.StepB - s.PadB, a0 = at / (s.OutC * s.OutB) * s.StepA - s.PadA;
        int all = s.A * s.B * s.C, from = plane * all, shown = plane % s.Masks * all; float most = float.MinValue;
        for (int row = 0; row < s.KernelA * s.KernelB; row++)
        {
            int a = a0 + row / s.KernelB, b = b0 + row % s.KernelB, open = a >= 0 && a < s.A && b >= 0 && b < s.B ? 1 : 0;
            for (int k = 0; k < s.KernelC; k++)
            {
                int c = c0 + k; if (open == 0 || c < 0 || c >= s.C) continue;
                int place = (a * s.B + b) * s.C + c; if ((place > 0 || s.OneAxis != 0) && mask[shown + place] == 0f) { open = 0; continue; }
                float value = x[from + place]; if (value > most) most = value;
            }
        }
        output[i] = most;
    }

    /// <summary>Slices along one axis.</summary>
    public struct Slices
    {
        /// <summary>Values behind the axis, its length, slices of it, the length of one, and from one to the next.</summary>
        public int Inner, Length, Count, Size, Step;
    }

    /// <summary>output [outer, slices, inner, size]: every slice of an axis, its values last.</summary>
    internal void Unfold(V x, V output, int count, Slices s) { if (count > 0) (_slices ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, Slices>(UnfoldImpl))(count, x, output, s); }

    private static void UnfoldImpl(Index1D i, V x, V output, Slices s)
    {
        int at = i % s.Size, inner = i / s.Size % s.Inner, slice = i / (s.Size * s.Inner) % s.Count, outer = i / (s.Size * s.Inner * s.Count);
        output[i] = x[(outer * s.Length + slice * s.Step + at) * s.Inner + inner];
    }

    /// <summary>Sets the score of every token to minus infinity that would complete a run of <paramref name="length"/> tokens which the text already has.</summary>
    internal void ForbidRepeats(V tokens, V scores, int batch, int said, int vocabulary, int length)
    {
        if (said >= length && batch > 0) (_repeats ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, int, int, int>(RepeatsImpl))(checked(batch * (said - length + 1)), tokens, scores, said, vocabulary, length);
    }

    private static void RepeatsImpl(Index1D i, V tokens, V scores, int said, int vocabulary, int length)
    {
        int places = said - length + 1, row = i / places, at = row * said + i % places, end = row * said + places, differs = 0;
        for (int k = 0; k < length - 1; k++) if (tokens[at + k] != tokens[end + k]) differs = 1;      // from 0 to 1: Direct3D's compiler loses a note that goes from 1 to 0 (Loops_ThatNoteWhatDoesNotFit)
        int token = (int)tokens[at + length - 1];
        if (differs == 0 && token >= 0 && token < vocabulary) scores[row * vocabulary + token] = float.NegativeInfinity;
    }

    /// <summary>Words of letters, each letter a vector, and filters over a few letters.</summary>
    public struct Words
    {
        /// <summary>Letters of a word, values of a letter, letters in the table, filters, letters under a filter.</summary>
        public int Letters, Wide, Known, Filters, Window;
    }

    /// <summary>output [words, filters]: the largest tanh(filter over letters + bias) of each word; 0 for a word that begins with no letter.</summary>
    internal void WordVectors(V words, V filters, V bias, V letters, V output, int count, Words s) { if (count > 0) (_words ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, V, V, Words>(WordsImpl))(count, words, filters, bias, letters, output, s); }

    private static void WordsImpl(Index1D i, V words, V filters, V bias, V letters, V output, Words s)
    {
        int word = i / s.Filters * s.Letters, filter = i % s.Filters, length = 0; float most = -1e12f;
        if (words[word] > 0f) for (int k = 0; k < s.Letters; k++) if (words[word + k] > 0f) length++;
        int places = length == 0 ? 0 : Math.Max(length, s.Window) - s.Window + 1;
        for (int at = 0; at < places; at++)
        {
            float sum = 0f;
            for (int k = 0; k < s.Window * s.Wide; k++)
            {
                int letter = (int)words[word + at + k / s.Wide];
                if (letter >= 0 && letter < s.Known) sum += letters[letter * s.Wide + k % s.Wide] * filters[(filter * s.Window) * s.Wide + k];
            }
            float value = MathF.Tanh(sum + bias[filter]); if (value > most) most = value;
        }
        output[i] = length == 0 ? 0f : most;
    }

    /// <summary>Rotary positions of three axes (time, height, width).</summary>
    public struct Axes
    {
        /// <summary>Values of a head, those of them that turn, from one position to the next, from one text to the next, positions of a text, texts.</summary>
        public int Head, Turned, PositionStride, BatchStride, Positions, Batch;
        /// <summary>Angles that belong to time, height and width.</summary>
        public int Time, High, Wide;
        /// <summary>1: the axes take turns; 1: the two parts of a number are neighbours.</summary>
        public int Woven, Neighbours;
        /// <summary>What the turned values are multiplied with.</summary>
        public float Scale;
    }

    /// <summary>Turns every pair of values by the angle of its position on the axis that the pair belongs to.</summary>
    internal void Turn(V x, V positions, V cos, V sin, V output, int count, Axes s) { if (count > 0) (_axes ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, V, V, Axes>(TurnImpl))(count, x, positions, cos, sin, output, s); }

    private static void TurnImpl(Index1D i, V x, V positions, V cos, V sin, V output, Axes s)
    {
        int at = i % s.Head; float value = x[i];
        if (at < s.Turned)
        {
            int half = s.Turned / 2, pair = s.Neighbours != 0 ? at / 2 : at % half, second = s.Neighbours != 0 ? at % 2 : at / half, axis;
            if (s.Woven == 0) axis = pair < s.Time ? 0 : pair < s.Time + s.High ? 1 : 2;
            else axis = pair % 3 == 1 && pair < s.High * 3 ? 1 : pair % 3 == 2 && pair < s.Wide * 3 ? 2 : 0;
            int text = i / s.BatchStride, position = i % s.BatchStride / s.PositionStride % s.Positions, row = (int)positions[(axis * s.Batch + text) * s.Positions + position] * half + pair;
            float c = cos[row] * s.Scale, t = sin[row] * s.Scale, other = x[second == 0 ? i + (s.Neighbours != 0 ? 1 : half) : i - (s.Neighbours != 0 ? 1 : half)];
            value = second == 0 ? value * c - other * t : value * c + other * t;
        }
        output[i] = value;
    }

    /// <summary>Streams of one feature vector each.</summary>
    public struct Streams
    {
        /// <summary>Streams and features.</summary>
        public int Count, Wide;
        /// <summary>1: a gate for every feature, 0: one for a stream; 1: the streams are mixed.</summary>
        public int PerFeature, Mixed;
        /// <summary>What a sum over the streams is multiplied with.</summary>
        public float Scale;
    }

    /// <summary>output [rows, wide] = scale * the sum of gate * stream.</summary>
    internal void Reduce(V streams, V gates, V output, int count, Streams s) { if (count > 0) (_reduce ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, Streams>(ReduceImpl))(count, streams, gates, output, s); }

    private static void ReduceImpl(Index1D i, V streams, V gates, V output, Streams s)
    {
        int row = i / s.Wide * s.Count, h = i % s.Wide; float sum = 0f;
        for (int c = 0; c < s.Count; c++) sum += streams[(row + c) * s.Wide + h] * gates[s.PerFeature != 0 ? (row + c) * s.Wide + h : row + c];
        output[i] = sum * s.Scale;
    }

    /// <summary>output [rows, streams, wide] = the mixed streams + gate * block.</summary>
    internal void Inject(V streams, V block, V gates, V mix, V output, int count, Streams s) { if (count > 0) (_inject ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, V, V, Streams>(InjectImpl))(count, streams, block, gates, mix, output, s); }

    private static void InjectImpl(Index1D i, V streams, V block, V gates, V mix, V output, Streams s)
    {
        int h = i % s.Wide, stream = i / s.Wide % s.Count, row = i / (s.Wide * s.Count); float sum = 0f;
        if (s.Mixed == 0) sum = streams[i];
        else for (int c = 0; c < s.Count; c++) sum += mix[(row * s.Count + c) * s.Count + stream] * streams[(row * s.Count + c) * s.Wide + h];
        output[i] = sum + gates[s.PerFeature != 0 ? i : row * s.Count + stream] * block[row * s.Wide + h];
    }

    /// <summary>output [rows]: how far two rows agree, as a gate from 0 to 1: sigmoid(sign * sqrt(|dot| / sqrt(width))).</summary>
    internal void Agreement(V a, V b, V output, int rows, int width) { if (rows > 0) (_agreement ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, int>(AgreementImpl))(rows, a, b, output, width); }

    private static void AgreementImpl(Index1D i, V a, V b, V output, int width)
    {
        float dot = 0f; for (int k = 0; k < width; k++) dot += a[i * width + k] * b[i * width + k];
        dot /= MathF.Sqrt(width); float size = MathF.Sqrt(Math.Max(Math.Abs(dot), 1e-6f)); if (dot < 0f) size = -size; else if (dot == 0f) size = 0f;
        output[i] = 1f / (1f + MathF.Exp(-size));
    }

    /// <summary>Experts in groups.</summary>
    public struct Route
    {
        /// <summary>Experts, groups, experts of a group that count for its score, groups that are taken, experts that are taken.</summary>
        public int Experts, Groups, Counted, TakenGroups, Taken;
        /// <summary>What an expert gets that is not taken.</summary>
        public float NotTaken;
    }

    private static float Score(int row, int expert, V logits, V bias, Route s) => 1f / (1f + MathF.Exp(-logits[row * s.Experts + expert])) + bias[expert];

    /// <summary>output [rows, groups]: the sum of the best experts of each group.</summary>
    internal void GroupScores(V logits, V bias, V output, int rows, Route s) { if (rows > 0) (_groupScores ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, Route>(GroupScoresImpl))(rows * s.Groups, logits, bias, output, s); }

    private static void GroupScoresImpl(Index1D i, V logits, V bias, V output, Route s)
    {
        int row = i / s.Groups, size = s.Experts / s.Groups, first = i % s.Groups * size; float sum = 0f, last = float.PositiveInfinity; int lastAt = -1;
        // the best one, then the best behind it, and so on: of equal ones the first
        for (int k = 0; k < s.Counted; k++)
        {
            float best = float.NegativeInfinity; int at = -1;
            for (int e = 0; e < size; e++) { float v = Score(row, first + e, logits, bias, s); if ((v < last || v == last && e > lastAt) && (v > best || at < 0)) { best = v; at = e; } }
            if (at >= 0) sum += best; last = best; lastAt = at;
        }
        output[i] = sum;
    }

    /// <summary>output [rows, experts]: the logarithm of the sigmoid for the best experts of the best groups.</summary>
    internal void Routed(V logits, V bias, V groups, V output, int rows, Route s) { if (rows > 0) (_routed ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, V, Route>(RoutedImpl))(rows * s.Experts, logits, bias, groups, output, s); }

    private static int Before(float a, int atA, float b, int atB) => a > b || a == b && atA < atB ? 1 : 0;

    private static int GroupTaken(int row, int group, V groups, Route s)
    {
        float own = groups[row * s.Groups + group]; int better = 0;
        for (int g = 0; g < s.Groups; g++) better += Before(groups[row * s.Groups + g], g, own, group);
        return better < s.TakenGroups ? 1 : 0;
    }

    private static void RoutedImpl(Index1D i, V logits, V bias, V groups, V output, Route s)
    {
        int row = i / s.Experts, expert = i % s.Experts, size = s.Experts / s.Groups; float value = s.NotTaken;
        if (GroupTaken(row, expert / size, groups, s) != 0)
        {
            float own = Score(row, expert, logits, bias, s); int better = 0;
            for (int g = 0; g < s.Groups; g++)
            {
                int taken = GroupTaken(row, g, groups, s);
                for (int e = 0; e < size; e++) if (taken != 0) better += Before(Score(row, g * size + e, logits, bias, s), g * size + e, own, expert);
            }
            if (better < s.Taken) value = MathF.Log(Math.Max(1f / (1f + MathF.Exp(-logits[i])), 1e-20f));
        }
        output[i] = value;
    }

    /// <summary>Weights of 4 bits with a table of 16 values and a largest value a block, as bitsandbytes stores them.</summary>
    public struct Nibbles
    {
        /// <summary>Rows and columns of the weights, values of a block, 1 for NF4 (else FP4), 1 to multiply with the weights as they lie (else turned).</summary>
        public int Rows, Columns, Block, Normal, Straight;
    }

    /// <summary>output [m, rows] = a [m, columns] * the weights turned, or [m, columns] = a [m, rows] * the weights.</summary>
    internal void NibbleProduct(V a, V codes, V largest, V output, int count, Nibbles s) { if (count > 0) (_nibbles ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, V, Nibbles>(NibbleImpl))(count, a, codes, largest, output, s); }

    // FP4: in the order of the codes, not of the values; the upper half of the codes is the lower one negated. NF4: the 16 places that a normal distribution fills equally
    private static float Small(int code)
    {
        int c = code & 7; float v = c < 4 ? c == 0 ? 0f : c == 1 ? 0.005208333333f : c == 2 ? 0.66666667f : 1f : c == 4 ? 0.33333333f : c == 5 ? 0.5f : c == 6 ? 0.16666667f : 0.25f;
        return code >= 8 ? -v : v;
    }

    private static float Normal(int c)
    {
        if (c < 4) return c == 0 ? -1f : c == 1 ? -0.6961928009986877f : c == 2 ? -0.5250730514526367f : -0.39491748809814453f;
        if (c < 8) return c == 4 ? -0.28444138169288635f : c == 5 ? -0.18477343022823334f : c == 6 ? -0.09105003625154495f : 0f;
        if (c < 12) return c == 8 ? 0.07958029955625534f : c == 9 ? 0.16093020141124725f : c == 10 ? 0.24611230194568634f : 0.33791524171829224f;
        return c == 12 ? 0.44070982933044434f : c == 13 ? 0.5626170039176941f : c == 14 ? 0.7229568362236023f : 1f;
    }

    private static void NibbleImpl(Index1D i, V a, V codes, V largest, V output, Nibbles s)
    {
        int inner = s.Straight != 0 ? s.Rows : s.Columns, outer = s.Straight != 0 ? s.Columns : s.Rows, row = i / outer * inner, at = i % outer; float sum = 0f;
        for (int k = 0; k < inner; k++)
        {
            int w = s.Straight != 0 ? k * s.Columns + at : at * s.Columns + k, code = ((int)codes[w / 2] >> ((1 - w % 2) << 2)) & 15;
            sum += a[row + k] * (s.Normal != 0 ? Normal(code) : Small(code)) * largest[w / s.Block];
        }
        output[i] = sum;
    }
}
