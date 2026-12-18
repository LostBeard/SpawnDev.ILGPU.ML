using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// A model file as a seekable stream, loaded the way an app should (<see cref="OpenSeekableModelStreamAsync"/>: in a browser an OPFS-cached Blob whose bytes
    /// stay in JavaScript, elsewhere a disk-cached file), never the whole file in the .NET heap (TJ, 2026-12-16: "putting the whole model in .net wasm memory is
    /// not correct procedure"). Several sessions may load from one stream (<see cref="SessionFromStreamAsync"/> rewinds it). <paramref name="http"/> is unused:
    /// it keeps the call sites that downloaded bytes with it readable.
    /// </summary>
    protected Task<Stream> OpenModelStreamAsync(HttpClient http, string url) => OpenSeekableModelStreamAsync(url);

    /// <summary>A session from <see cref="OpenModelStreamAsync"/>'s stream (and an external-data one), each read from its start.</summary>
    protected static Task<InferenceSession> SessionFromStreamAsync(Accelerator accelerator, Stream model, Dictionary<string, int[]>? inputShapes = null,
        bool enableOptimization = true, Stream? externalData = null)
    {
        model.Position = 0;
        if (externalData != null) externalData.Position = 0;
        return InferenceSession.CreateFromStreamAsync(accelerator, model, inputShapes: inputShapes, enableOptimization: enableOptimization, externalDataStream: externalData);
    }

    /// <summary>ZipVoice's three graphs from <see cref="OpenModelStreamAsync"/>'s streams, as the Text to Speech page loads them (IlgpuZipVoiceGraphs.Create takes byte arrays).</summary>
    protected static async Task<Pipelines.IlgpuZipVoiceGraphs> ZipVoiceGraphsFromStreamsAsync(Accelerator accelerator, Stream encoder, Stream decoder, Stream vocoder)
        => new(await SessionFromStreamAsync(accelerator, encoder), await SessionFromStreamAsync(accelerator, decoder), await SessionFromStreamAsync(accelerator, vocoder), accelerator);
}
