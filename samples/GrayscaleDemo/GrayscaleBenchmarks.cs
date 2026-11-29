using BenchmarkDotNet.Attributes;
using StbImageSharp;

[MemoryDiagnoser]
public class GrayscaleBenchmarks
{
    private float[] _red = [];
    private float[] _green = [];
    private float[] _blue = [];

    public int Pixels { get; private set; }

    [GlobalSetup]
    public void Setup()
    {
        string path = Path.Combine(AppContext.BaseDirectory, "Assets", "input.jpg");
        using FileStream stream = File.OpenRead(path);
        ImageResult image = ImageResult.FromStream(stream, ColorComponents.RedGreenBlue);

        Pixels = image.Width * image.Height;
        _red = new float[Pixels];
        _green = new float[Pixels];
        _blue = new float[Pixels];

        byte[] data = image.Data;
        for (int i = 0, p = 0; i < Pixels; i++, p += 3)
        {
            _red[i] = data[p] / 255f;
            _green[i] = data[p + 1] / 255f;
            _blue[i] = data[p + 2] / 255f;
        }
    }

    [Benchmark]
    public float[] CpuSingleThread() => Rgb.CpuSingleThread(_red, _green, _blue);

    [Benchmark]
    public float[] CpuMultiThread() => Rgb.CpuMultiThread(_red, _green, _blue);

    [Benchmark]
    public float[] Gpu() => RgbGpu.Grayscale(_red, _green, _blue);
}
