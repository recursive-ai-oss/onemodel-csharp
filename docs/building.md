# Building from source

The .NET SDK in `global.json` is required. Build output goes to `$ONEMODEL_ARTIFACTS` (default: a folder in the temp directory), never into the checkout.

    dotnet build -c Release
    dotnet test --solution OneModel.slnx -c Release

`-c Checked` builds optimized code with the `CHECKED` symbol, which enables bounds assertions at kernel entry points and poisons freed buffers. Tests and fuzzing run in `Checked`.

## Layout

| Path | Holds |
|---|---|
| `src/OneModel` | the library, package `RecursiveAI.OneModel` |
| `src/OneModel.Training` | training, package `RecursiveAI.OneModel.Training` |
| `src/OneModel.Gpu` | the GPU backend, package `RecursiveAI.OneModel.Gpu` (on [RecursiveAI.OneGpu](https://www.nuget.org/packages/RecursiveAI.OneGpu)) |
| `tests/OneModel.Tests` | unit tests (xUnit v3) |
| `tests/OneModel.Gpu.Tests` | GPU tests; skipped, with the reason printed, on a machine with no GPU device |
| `tests/AotSmoke`, `tests/GpuAotSmoke`, `tests/WasmSmoke` | NativeAOT, GPU NativeAOT and browser-wasm smoke apps |
| `tests/GuideSamples` | the examples of the usage guide, built and run in CI |
| `tests/OnnxSweep` | runs the ONNX backend test cases and writes the conformance table |
| `bench/Micro` | BenchmarkDotNet micro-benchmarks and kernel timing |
| `bench/Bar` | side-by-side timing against ONNX Runtime (the only place it is referenced) |
| `tools/` | scripts that fetch and export reference models, produce reference outputs and compare output hashes across machines |
| `fuzz/` | SharpFuzz targets |
| `docs/` | the usage guide and the specifications; see [README.md](README.md) |
