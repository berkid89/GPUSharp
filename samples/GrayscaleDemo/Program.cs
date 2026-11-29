using BenchmarkDotNet.Running;

#if DEBUG
Console.Error.WriteLine("Release build required. Run: dotnet run -c Release --project samples/GrayscaleDemo");
return 1;
#else
BenchmarkSwitcher.FromAssembly(typeof(GrayscaleBenchmarks).Assembly).RunAll(args: args);
#endif
