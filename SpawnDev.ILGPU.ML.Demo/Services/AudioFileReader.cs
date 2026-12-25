using Microsoft.AspNetCore.Components.Forms;
using SpawnDev.ILGPU.ML.Pipelines;
using SpawnDev.SpawnJS.JSObjects;

namespace SpawnDev.ILGPU.ML.Demo.Services;

/// <summary>
/// A visitor's recording as one channel of samples. WAV files are read by the library, at their own rate; everything else (MP3, OGG, M4A, FLAC, WebM) goes through the decoder of the browser, which reads what it can play.
/// </summary>
public static class AudioFileReader
{
    /// <param name="file">The chosen file.</param>
    /// <param name="mostBytes">Larger files are refused.</param>
    /// <param name="rate">Samples per second the browser's decoder shall give (it converts); a WAV file keeps its own.</param>
    /// <exception cref="InvalidDataException">Neither reads it.</exception>
    public static async Task<(float[] Samples, int SampleRate)> ReadAsync(IBrowserFile file, long mostBytes, int rate)
    {
        await using var stream = file.OpenReadStream(mostBytes);        // throws for a larger file, before its memory is taken
        var bytes = new byte[file.Size]; await stream.ReadExactlyAsync(bytes);
        if (WavDecoder.Decode(bytes) is { } wav) return wav;
        using var context = new OfflineAudioContext(1, 1, rate); using var data = new Uint8Array(bytes); using var buffer = data.Buffer;
        AudioBuffer sound;
        try { sound = await context.DecodeAudioData(buffer); }
        catch (Exception e) { throw new InvalidDataException($"This browser cannot read {file.Name} as sound. WAV and MP3 work everywhere.", e); }
        using (sound)
        {
            var samples = new float[(int)sound.Length]; int channels = sound.NumberOfChannels;
            for (int c = 0; c < channels; c++) { using var channel = sound.GetChannelData(c); var part = channel.ToArray(); for (int i = 0; i < samples.Length; i++) samples[i] += part[i] / channels; }
            return (samples, rate);
        }
    }
}
