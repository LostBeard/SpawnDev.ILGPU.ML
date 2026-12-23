using System.Collections;
using System.Reflection;
using System.Runtime.CompilerServices;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// The device buffers an object of this library reaches through its fields, each with the path to it: what a memory check prints when it fails, instead of a number of bytes. Weights are among them; compare with the
    /// list from before.
    /// </summary>
    private static List<(MemoryBuffer Buffer, string Path)> HeldBuffers(object root)
    {
        var found = new List<(MemoryBuffer, string)>(); var seen = new HashSet<object>(ReferenceEqualityComparer.Instance); var open = new Queue<(object Value, string Path)>(); open.Enqueue((root, root.GetType().Name));
        while (open.Count > 0)
        {
            var (value, path) = open.Dequeue(); var type = value.GetType();
            if (value is string or Accelerator or Delegate or MemberInfo || type.IsPrimitive || type.IsEnum || !type.IsValueType && !seen.Add(value)) continue;
            if ((value as MemoryBuffer ?? (value as IArrayView)?.Buffer) is { } buffer)       // a view counts as the buffer it looks into
            {
                var raw = BufferPool.RawBuffer(buffer);
                if (!raw.IsDisposed && (ReferenceEquals(raw, value) || seen.Add(raw))) found.Add((raw, path));
                continue;
            }
            if (value is IArrayView) continue;
            void Add(object? next, string name) { if (next != null) open.Enqueue((next, path + name)); }
            if (value is System.Array array) { if (type.GetElementType() is { IsPrimitive: false } element && element != typeof(string)) { int i = 0; foreach (var e in array) Add(e, $"[{i++}]"); } }
            else if (value is ITuple tuple) for (int i = 0; i < tuple.Length; i++) Add(tuple[i], $".{i}");
            else if (type.Namespace?.StartsWith("System") == true)
            {
                if (value is IDictionary map) foreach (DictionaryEntry e in map) Add(e.Value, $"[{e.Key}]");
                else if (value is IEnumerable list) { int i = 0; foreach (var e in list) Add(e, $"[{i++}]"); }
            }
            else if (type.FullName?.StartsWith("SpawnDev.ILGPU.ML") == true)
                for (var t = type; t != null && t != typeof(object); t = t.BaseType)
                    foreach (var field in t.GetFields(BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly)) if (!field.FieldType.IsPrimitive && !field.FieldType.IsByRefLike) Add(field.GetValue(value), "." + field.Name);
        }
        return found;
    }

    /// <summary>The buffers of <paramref name="root"/> that <paramref name="before"/> does not have, the largest first.</summary>
    private static string NewBuffers(object root, HashSet<MemoryBuffer> before)
        => string.Join(", ", HeldBuffers(root).Where(b => !before.Contains(b.Buffer)).OrderByDescending(b => b.Buffer.LengthInBytes).Take(12).Select(b => $"{b.Path}: {b.Buffer.LengthInBytes}"));
}
