using System.Globalization;
using System.Text;
using SpawnDev.ILGPU.ML.Kernels;

namespace SpawnDev.ILGPU.ML.Formats;

/// <summary>
/// Wavefront OBJ exporter and loader for triangle meshes.
/// The simplest 3D format — plain text, universally supported.
/// Used by Blender, Unity, game engines, 3D printing software.
/// </summary>
public static class OBJExporter
{
    /// <summary>
    /// Export MeshData to OBJ format.
    /// </summary>
    public static byte[] Export(MeshData mesh, string objectName = "mesh")
    {
        var sb = new StringBuilder();
        sb.AppendLine($"# SpawnDev.ILGPU.ML — {mesh.VertexCount} vertices, {mesh.TriangleCount} triangles");
        sb.AppendLine($"o {objectName}");

        // Vertices
        for (int i = 0; i < mesh.VertexCount; i++)
        {
            float x = mesh.Vertices[i * 3];
            float y = mesh.Vertices[i * 3 + 1];
            float z = mesh.Vertices[i * 3 + 2];
            sb.AppendLine(string.Format(CultureInfo.InvariantCulture, "v {0:F6} {1:F6} {2:F6}", x, y, z));
        }

        // Faces (OBJ uses 1-based indices)
        for (int i = 0; i < mesh.TriangleCount; i++)
        {
            int a = mesh.Indices[i * 3] + 1;
            int b = mesh.Indices[i * 3 + 1] + 1;
            int c = mesh.Indices[i * 3 + 2] + 1;
            sb.AppendLine($"f {a} {b} {c}");
        }

        return Encoding.UTF8.GetBytes(sb.ToString());
    }

    /// <summary>
    /// Load an OBJ file into MeshData.
    /// Handles v (vertex) and f (face) lines. Ignores normals, texcoords, materials.
    /// </summary>
    public static MeshData Load(byte[] objBytes)
    {
        var text = Encoding.UTF8.GetString(objBytes);
        var lines = text.Split('\n');

        var vertices = new List<float>();
        var indices = new List<int>();

        foreach (var rawLine in lines)
        {
            var line = rawLine.TrimEnd('\r').Trim();
            if (line.StartsWith("v "))
            {
                var parts = line.Substring(2).Split(' ', StringSplitOptions.RemoveEmptyEntries);
                if (parts.Length >= 3)
                {
                    vertices.Add(float.Parse(parts[0], CultureInfo.InvariantCulture));
                    vertices.Add(float.Parse(parts[1], CultureInfo.InvariantCulture));
                    vertices.Add(float.Parse(parts[2], CultureInfo.InvariantCulture));
                }
            }
            else if (line.StartsWith("f "))
            {
                var parts = line.Substring(2).Split('#')[0].Split(' ', StringSplitOptions.RemoveEmptyEntries);
                if (parts.Length >= 3)
                {
                    // OBJ faces can be "f 1 2 3" or "f 1/1/1 2/2/2 3/3/3": from 1 on, or with a minus sign counted back from the last vertex so far
                    int soFar = vertices.Count / 3;
                    int ParseIndex(string s) => int.TryParse(s.Split('/')[0], NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out int v)
                        ? v < 0 ? soFar + v : v - 1 : throw new InvalidDataException($"OBJ: '{line}'");
                    int first = ParseIndex(parts[0]), last = ParseIndex(parts[1]);
                    for (int i = 2; i < parts.Length; i++)      // a fan from the first corner: as many triangles as the face has corners more than two
                    {
                        int next = ParseIndex(parts[i]);
                        indices.Add(first); indices.Add(last); indices.Add(next);
                        last = next;
                    }
                }
            }
        }

        int vertexCount = vertices.Count / 3;
        foreach (int i in indices)
            if ((uint)i >= (uint)vertexCount) throw new InvalidDataException($"OBJ: a face of vertex {i + 1L}, and there are {vertexCount}");
        return new MeshData
        {
            Vertices = vertices.ToArray(),
            Indices = indices.ToArray(),
            VertexCount = vertexCount,
            TriangleCount = indices.Count / 3,
        };
    }
}
