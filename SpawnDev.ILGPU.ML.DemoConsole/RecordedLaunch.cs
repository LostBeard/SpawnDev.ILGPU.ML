using System.Runtime.InteropServices;
using ILGPU.Runtime.Cuda;

/// <summary>GGUFSPEED recorded: a launch of a recorded step once more on another stream, with the bytes of arguments it had there.</summary>
internal static unsafe class RecordedLaunch
{
    [DllImport("nvcuda", EntryPoint = "cuLaunchKernel")]
    private static extern int Launch(IntPtr f, uint gx, uint gy, uint gz, uint bx, uint by, uint bz, uint shared, IntPtr stream, IntPtr parameters, IntPtr* extra);

    public static void Again(CudaGraphOperation o, CudaStream stream)
    {
        var bytes = o.Arguments.ToArray(); nint size = bytes.Length; using var bound = stream.BindScoped();
        fixed (byte* p = bytes)
        {
            var extra = stackalloc IntPtr[5]; extra[0] = 1; extra[1] = (IntPtr)p; extra[2] = 2; extra[3] = (IntPtr)(&size); extra[4] = 0;      // CU_LAUNCH_PARAM_BUFFER_POINTER, _BUFFER_SIZE, _END
            int error = Launch(o.Kernel!.FunctionPtr, (uint)o.GridDim.X, (uint)o.GridDim.Y, (uint)o.GridDim.Z, (uint)o.GroupDim.X, (uint)o.GroupDim.Y, (uint)o.GroupDim.Z, (uint)o.DynamicSharedMemory, stream.StreamPtr, IntPtr.Zero, extra);
            if (error != 0) throw new InvalidOperationException($"cuLaunchKernel {o.Kernel.CompiledKernel.Name}: error {error}");
        }
    }
}
