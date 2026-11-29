using System.Collections.Concurrent;
using GPUSharp;

public static class Rgb
{
    [GpuKernel]
    public static float Grayscale(float r, float g, float b)
    {
        return 0.299f * r + 0.587f * g + 0.114f * b;
    }

    public static float[] CpuSingleThread(
        float[] red,
        float[] green,
        float[] blue)
    {
        float[] output = new float[red.Length];
        for (int i = 0; i < output.Length; i++)
        {
            output[i] = Grayscale(red[i], green[i], blue[i]);
        }

        return output;
    }

    public static float[] CpuMultiThread(
        float[] red,
        float[] green,
        float[] blue)
    {
        float[] output = new float[red.Length];
        Parallel.ForEach(Partitioner.Create(0, output.Length), range =>
        {
            for (int i = range.Item1; i < range.Item2; i++)
            {
                output[i] = Grayscale(red[i], green[i], blue[i]);
            }
        });

        return output;
    }
}
