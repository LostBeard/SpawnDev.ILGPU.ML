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
/// <param name="ExpertBytes">The part of <paramref name="WeightBytes"/> that may stay outside, in the file or in host memory: the experts of a mixture of experts. 0 for other models.</param>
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
    public static ModelNeeds Of(GGUFModel model, long fileBytes, int contextTokens = 4096, KVCachePrecision kv = KVCachePrecision.BF16)
    {
        // the build notes the tensors it wants on the host instead of reading them, and of a model in a stream it notes where the others are: this stream is empty, a read would throw
        var (before, source) = (model.DeferredHostReads, model.SourceStream); model.DeferredHostReads = new(); model.SourceStream = Stream.Null;
        try
        {
            var graph = GGUFGraphBuilder.BuildGraph(model).Graph; var tensors = model.Tensors.ToDictionary(t => t.Name); long experts = 0, fewest = 0;
            foreach (var node in graph.Nodes.Where(n => n.OpType == "MoE"))
            {
                long block = ExpertStore.ExpertInputs.Select(i => tensors[node.Inputs[i]]).Sum(t => GGMLTypes.TypeSize(t.Type, model.GetTensorElementCount(t)));
                experts += block; fewest += block / node.Attributes!["n_expert"].GetInt32() * node.Attributes["n_expert_used"].GetInt32();
            }
            return new(model.Architecture, fileBytes, ExpertStore.WholeBytes(graph, model), experts, ExpertStore.WorkBytes(graph, model, contextTokens, kv, out _, out _), contextTokens, fewest);
        }
        finally { model.DeferredHostReads = before; model.SourceStream = source; }
    }
}

/// <summary>A model's needs held against one browser (<see cref="GgufModelSource.GetFitAsync"/>).</summary>
/// <param name="StoredBytes">What this browser stores of it already.</param>
/// <param name="Stored">All of it is stored: nothing is downloaded.</param>
/// <param name="RoomBytes">The room left in the browser's storage; null when the browser does not say (<see cref="BrowserStorageEstimate.HeadroomIsOpenEnded"/>).</param>
/// <param name="Problem">Why it does not work here, in words for the user; null when nothing is known against it.</param>
public sealed record BrowserModelFit(ModelNeeds Needs, long StoredBytes, bool Stored, long? RoomBytes, string? Problem)
{
    /// <summary>A program of WebAssembly addresses at most 4 GB: a model on the Wasm and WebGL backends has to fit in there.</summary>
    internal const long WasmBytes = 4L << 30;

    /// <summary>What is still to be downloaded.</summary>
    public long ToDownload => Stored ? 0 : Math.Max(0, Needs.FileBytes - StoredBytes);

    internal static BrowserModelFit Of(ModelNeeds needs, long storedBytes, bool stored, BrowserStorageEstimate? storage, AcceleratorType? backend)
    {
        var fit = new BrowserModelFit(needs, storedBytes, stored, storage is { HeadroomIsOpenEnded: false } s ? s.Headroom : null, null);
        if (backend is AcceleratorType.Wasm or AcceleratorType.WebGL && needs.LeastDeviceBytes > WasmBytes)
            return fit with { Problem = $"This browser offers no WebGPU here. Without it a model has to fit into 4 GB, and this one needs at least {Gb(needs.LeastDeviceBytes)}." };
        if (fit.RoomBytes is long room && room < fit.ToDownload)
            return fit with { Problem = $"This browser has room for {Gb(room)} more, and {Gb(fit.ToDownload)} are still to be downloaded." };
        return fit;
    }

    /// <summary>A size as the pages write it: 27.7 GB (of 1,000,000,000 bytes, as download pages count), 640 MB.</summary>
    public static string Gb(long bytes) => bytes >= 1_000_000_000 ? string.Create(System.Globalization.CultureInfo.InvariantCulture, $"{bytes / 1e9:0.0} GB") : $"{Math.Max(0, bytes) / 1_000_000} MB";
}
