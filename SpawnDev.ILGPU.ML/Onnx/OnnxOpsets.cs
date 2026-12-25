namespace SpawnDev.ILGPU.ML.Onnx;

/// <summary>
/// What an operator meant in an earlier version of the standard. A model names the version (opset) it was written for, and some operators changed their defaults or their meaning since; the
/// operators here follow the newest version, so the parser writes into the nodes of an older model what they left unsaid or meant differently.
/// </summary>
public static class OnnxOpsets
{
    /// <summary>Attribute: Softmax, LogSoftmax and Hardmax work on all elements from the axis on together (before opset 13), not along the axis alone.</summary>
    internal const string FromAxisOn = "_from_axis_on";

    /// <summary>Adjusts the nodes of a parsed model, those in the bodies of If, Loop and Scan included, to what this library's operators expect.</summary>
    internal static OnnxModelProto Apply(OnnxModelProto model)
    {
        long version = 0;
        foreach (var import in model.OpsetImports) if (import.Domain is "" or "ai.onnx") version = import.Version;
        if (version > 0 && model.Graph != null) Apply(model.Graph, version);
        return model;
    }

    private static void Apply(OnnxGraphProto graph, long version)
    {
        foreach (var node in graph.Nodes)
        {
            foreach (var attribute in node.Attributes) if (attribute.G != null) Apply(attribute.G, version);
            if (node.Domain is not ("" or "ai.onnx")) continue;
            switch (node.OpType)
            {
                case "Softmax" or "LogSoftmax" or "Hardmax" when version < 13:
                    Default(node, "axis", 1);
                    Default(node, FromAxisOn, 1);
                    break;
                case "DFT" when version < 20:
                    Default(node, "axis", 1);
                    break;
                case "RoiAlign" when version < 16:
                    Default(node, "coordinate_transformation_mode", "output_half_pixel");
                    break;
                case "HammingWindow" when version < 29:
                    Default(node, "alpha", 25f / 46f);
                    Default(node, "beta", 21f / 46f);
                    break;
            }
        }
    }

    private static void Default(OnnxNodeProto node, string name, long value)
    {
        if (!node.Attributes.Any(a => a.Name == name)) node.Attributes.Add(new OnnxAttributeProto { Name = name, Type = OnnxAttributeType.INT, I = value });
    }

    private static void Default(OnnxNodeProto node, string name, string value)
    {
        if (!node.Attributes.Any(a => a.Name == name)) node.Attributes.Add(new OnnxAttributeProto { Name = name, Type = OnnxAttributeType.STRING, S = System.Text.Encoding.UTF8.GetBytes(value) });
    }

    private static void Default(OnnxNodeProto node, string name, float value)
    {
        if (!node.Attributes.Any(a => a.Name == name)) node.Attributes.Add(new OnnxAttributeProto { Name = name, Type = OnnxAttributeType.FLOAT, F = value });
    }
}
