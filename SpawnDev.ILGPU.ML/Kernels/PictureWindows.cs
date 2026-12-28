namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// The square windows in which some blocks of a vision tower let the patches of a picture see each other, cut from its upper left corner on; those at the right and the lower edge can be smaller. Windows of equal size form a group (four at
/// most), and the patches go group by group, in a group first by their place in the window and then by the window. So the first patches of all windows are neighbours, then the second ones: for an attention with [patches, heads, head]
/// values the windows of a group are simply more heads, and a group is one launch however many windows it has (<see cref="Operators.FusedAttentionOperator"/>, "windows_of").
/// </summary>
internal static class PictureWindows
{
    /// <summary>Down x Across windows of Rows x Columns patches, the first one at (Row, Column).</summary>
    internal readonly record struct Group(int Row, int Column, int Down, int Across, int Rows, int Columns)
    {
        public int Count => Down * Across;
    }

    /// <summary>The groups of a picture of <paramref name="rows"/> x <paramref name="columns"/> patches with windows of <paramref name="side"/> x <paramref name="side"/>.</summary>
    internal static IEnumerable<Group> Groups(int rows, int columns, int side)
    {
        if (rows <= 0 || columns <= 0 || side <= 0) throw new ArgumentException($"windows of {side} patches in {rows} x {columns}");
        int down = rows / side, across = columns / side, lower = rows % side, right = columns % side;
        if (down > 0 && across > 0) yield return new(0, 0, down, across, side, side);
        if (down > 0 && right > 0) yield return new(0, across * side, down, 1, side, right);
        if (lower > 0 && across > 0) yield return new(down * side, 0, 1, across, lower, side);
        if (lower > 0 && right > 0) yield return new(down * side, across * side, 1, 1, lower, right);
    }

    /// <summary>The place (row * columns + column) of each patch in this order.</summary>
    internal static int[] Places(int rows, int columns, int side)
    {
        var place = new int[checked(rows * columns)]; int p = 0;
        foreach (var g in Groups(rows, columns, side))
            for (int y = 0; y < g.Rows; y++) for (int x = 0; x < g.Columns; x++)
                for (int down = 0; down < g.Down; down++) for (int across = 0; across < g.Across; across++) place[p++] = (g.Row + down * side + y) * columns + g.Column + across * side + x;
        return place;
    }
}
