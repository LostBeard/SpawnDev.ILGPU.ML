using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Hub;
using SpawnDev.ILGPU.ML.Kernels;

namespace SpawnDev.ILGPU.ML;

/// <summary>
/// What a GGUF model needs of a machine, worked out from its header, before anything of it is downloaded or loaded: for a page or an application that says so before the user starts.
/// These are sizes, not speeds. In a browser: <see cref="Hub.GgufModelSource.GetNeedsAsync"/>.
/// </summary>
/// <param name="Architecture">The model's kind, as its file names it.</param>
/// <param name="FileBytes">The download, and the space it takes in the browser's storage or on the disk. All files of a split model.</param>
/// <param name="WeightBytes">The weights that go to the device when there is room for all of them.</param>
/// <param name="ExpertBytes">The part of <paramref name="WeightBytes"/> that may stay outside, in the file or in host memory: the experts of a mixture of experts, where they are quantized (in 16-bit float or fp32 they are always on the device). 0 for other models.</param>
/// <param name="WorkBytes">What the model takes beside its weights for a conversation of <paramref name="ContextTokens"/> tokens.</param>
/// <param name="ContextTokens">The conversation's length that <paramref name="WorkBytes"/> is for.</param>
/// <param name="FewestExpertBytes">The experts of one token: with less than this on the device the model does not run.</param>
public sealed record ModelNeeds(string Architecture, long FileBytes, long WeightBytes, long ExpertBytes, long WorkBytes, int ContextTokens, long FewestExpertBytes)
{
    /// <summary>Device memory for the model at its fastest: all of it on the device.</summary>
    public long DeviceBytes => WeightBytes + WorkBytes;

    /// <summary>Device memory below which the model does not run. A mixture of experts is slow there: nearly every expert is read while it answers.</summary>
    public long LeastDeviceBytes => WeightBytes - ExpertBytes + FewestExpertBytes + WorkBytes;

    /// <summary>True when a part of the model can stay outside the device.</summary>
    public bool CanRunInPart => ExpertBytes > 0;

    /// <summary>The share of the experts that <paramref name="deviceBytes"/> of device memory hold: 1 = the whole model fits, 0 = it does not run. The others are read while the model answers, which makes it slower.</summary>
    public double ExpertShare(long deviceBytes) => deviceBytes >= DeviceBytes ? 1 : deviceBytes < LeastDeviceBytes ? 0 : (double)(deviceBytes - WorkBytes - (WeightBytes - ExpertBytes)) / ExpertBytes;

    /// <summary>The needs of <paramref name="model"/>, whose header was read from a stream of <paramref name="fileBytes"/> bytes. Reads no weights.</summary>
    /// <param name="drafts">Count the model's draft block too, if it has one (Qwen4): its weights and its own K/V store. It is loaded by default on CUDA (<see cref="Pipelines.GgufGenerator.UseDrafts"/>), unless too few experts would fit beside it (<see cref="Pipelines.GgufGenerator.DraftsLeftOut"/>).</param>
    /// <exception cref="InvalidDataException">The header names weights that do not lie within <paramref name="fileBytes"/>: loading the file would fail as well, after its download.</exception>
    public static ModelNeeds Of(GGUFModel model, long fileBytes, int contextTokens = 4096, KVCachePrecision kv = KVCachePrecision.F16, bool drafts = false)
    {
        drafts &= GGUFGraphBuilder.HasMtp(model); var graph = GraphOf(model, fileBytes, drafts); var tensors = model.Tensors.ToDictionary(t => t.Name); long experts = 0, fewest = 0;
        foreach (var node in graph.Nodes.Where(n => n.OpType == "MoE").DistinctBy(n => n.Inputs[ExpertStore.ExpertInputs[0]]))      // a looped block has a node for every pass
        {
            long block = ExpertStore.TensorsOf(node.Inputs).Select(n => tensors[n]).Where(t => ExpertStore.CanHold(t.Type)).Sum(t => GGMLTypes.TypeSize(t.Type, model.GetTensorElementCount(t)));
            experts += block; fewest += block / node.Attributes!["n_expert"].GetInt32() * node.Attributes["n_expert_used"].GetInt32();
        }
        return new(model.Architecture, fileBytes, ExpertStore.WholeBytes(graph, model), experts, ExpertStore.WorkBytes(graph, model, contextTokens, kv, out _, out _) + (drafts ? InferenceSession.DraftBytes(model, contextTokens, kv) : 0), contextTokens, fewest);
    }

    /// <summary>The needs of a model that is not built here: its sizes only, so that a page can show them beside the reason.</summary>
    internal static ModelNeeds OfSizes(GGUFModel model, long fileBytes, int contextTokens) => new(model.Architecture, fileBytes, model.Tensors.Sum(t => GGMLTypes.BytesInFile(model, t)), 0, 0, contextTokens, 0);

    /// <summary>The graph of a model whose header alone is there, or the exception that loading it ends with.</summary>
    internal static Graph.ModelGraph GraphOf(GGUFModel model, long fileBytes, bool drafts = false)
    {
        // the build notes the tensors it wants on the host instead of reading them, and of a model in a stream it notes where the others are: this stream has the size of the file and nothing to read
        var (before, source) = (model.DeferredHostReads, model.SourceStream); model.DeferredHostReads = new();
        var pooling = model.Pooling; if (pooling == null && GGUFGraphBuilder.PoolingOf(model) is { } how and not GgufPooling.None) model.Pooling = (how, true);      // a model of a kind that writes text can be one that makes vectors
        try
        {
            model.SourceStream = new SizeOnly(fileBytes); if (!drafts) return GGUFGraphBuilder.BuildGraph(model).Graph;
            var (trunk, block) = (GGUFGraphBuilder.BuildTrunkForMtp(model, null).Graph, GGUFGraphBuilder.BuildMtpGraph(model).Graph); var both = new Graph.ModelGraph { Name = trunk.Name };      // as the loader joins them
            both.Nodes.AddRange(trunk.Nodes); both.Nodes.AddRange(block.Nodes); both.Outputs.AddRange(trunk.Outputs); foreach (var (name, shape) in trunk.Initializers.Concat(block.Initializers)) both.Initializers.TryAdd(name, shape);
            return both;
        }
        finally { model.DeferredHostReads = before; model.SourceStream = source; model.Pooling = pooling; }
    }

    /// <summary>A file that is not there yet: its size is known, a read is a fault of ours.</summary>
    private sealed class SizeOnly(long length) : Stream
    {
        public override bool CanRead => true; public override bool CanSeek => true; public override bool CanWrite => false;
        public override long Length => length; public override long Position { get; set; }
        public override int Read(byte[] buffer, int offset, int count) => throw new InvalidOperationException("ModelNeeds reads the header only, and something asked for the file's weights.");
        public override long Seek(long offset, SeekOrigin origin) => Position = origin switch { SeekOrigin.Begin => offset, SeekOrigin.Current => Position + offset, _ => length + offset };
        public override void Flush() { }
        public override void SetLength(long value) => throw new NotSupportedException();
        public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();
    }
}

/// <summary>A model's needs held against one browser (<see cref="GgufModelSource.GetFitAsync"/>).</summary>
/// <param name="StoredBytes">What this browser stores of it already.</param>
/// <param name="Stored">All of it is stored: nothing is downloaded.</param>
/// <param name="RoomBytes">The room left in the browser's storage; null when the browser does not say: Chrome always names 10 GiB more than is used. Clearly more than that is a real limit (Firefox names half of the disk once it may keep the
/// site's data), though not a promise: the disk can be fuller than that, and then the download stops with <see cref="ModelStoreFullException"/>.</param>
/// <param name="Problem">Why it does not work here, in words for the user; null when nothing is known against it.</param>
public sealed record BrowserModelFit(ModelNeeds Needs, long StoredBytes, bool Stored, long? RoomBytes, string? Problem)
{
    /// <summary>A program of WebAssembly addresses at most 4 GB: a model on the Wasm and WebGL backends has to fit in there.</summary>
    internal const long WasmBytes = 4L << 30;

    /// <summary>The model does not fit into the room this browser gives now: <see cref="HubModelSource.KeepStoredAsync"/> may get more (Firefox), then ask again.</summary>
    public bool NeedsRoom => !TooLarge && RoomBytes is long room && room < ToDownload;

    /// <summary>The model needs more memory than a page gets on this device: no room in the storage changes that.</summary>
    public bool TooLarge { get; init; }

    /// <summary>Whether the model runs here at all, and how sure that is: checked against another engine, or only expected to.</summary>
    public GgufSupport? Support { get; init; }

    /// <summary>What is still to be downloaded.</summary>
    public long ToDownload => Stored ? 0 : Math.Max(0, Needs.FileBytes - StoredBytes);

    internal static BrowserModelFit Of(ModelNeeds needs, long storedBytes, bool stored, BrowserStorageEstimate? storage, AcceleratorType? backend, WebKitDevice device = WebKitDevice.None)
    {
        long? room = storage?.Headroom;
        if (room is >= BrowserStorageEstimate.ReportedWindowBytes and < BrowserStorageEstimate.ReportedWindowBytes + (1L << 30)) room = null;      // Chrome's window, with some play: a visitor must not be turned away for a few bytes
        var fit = new BrowserModelFit(needs, storedBytes, stored, room, null);
        if (backend is AcceleratorType.Wasm or AcceleratorType.WebGL && needs.LeastDeviceBytes > WasmBytes)
            return fit with { TooLarge = true, Problem = $"This browser offers no WebGPU here. Without it a model has to fit into 4 GB, and this one needs at least {Gb(needs.LeastDeviceBytes)}." };
        if (needs.LeastDeviceBytes > WebKitDevices.Most(device))
            return fit with { TooLarge = true, Problem = $"{(device == WebKitDevice.Phone ? "An iPhone" : "This iPad")} gives a page about {(device == WebKitDevice.Tablet ? "3" : "2")} GB of graphics memory at most, and this model needs at least {Gb(needs.LeastDeviceBytes)}. It runs in a browser on a computer." };
        if (fit.NeedsRoom)
            return fit with { Problem = $"This browser has room for {Gb(fit.RoomBytes!.Value)} more, and {Gb(fit.ToDownload)} are still to be downloaded." };
        return fit;
    }

    /// <summary>A size as the pages write it: 27.7 GB (of 1,000,000,000 bytes, as download pages count), 640 MB.</summary>
    public static string Gb(long bytes) => bytes >= 1_000_000_000 ? string.Create(System.Globalization.CultureInfo.InvariantCulture, $"{bytes / 1e9:0.0} GB") : $"{Math.Max(0, bytes) / 1_000_000} MB";
}
