# OneModel

[Website](https://recursiveai.org/onemodel/) · [Docs](https://recursiveai.org/onemodel/docs/) · [Cookbook](https://recursiveai.org/onemodel/cookbook/)

**Run ONNX models and train neural networks in .NET, in pure C# with no
native binaries.** One package runs on Linux, macOS and Windows, x64 and
arm64, under NativeAOT and in the browser (WebAssembly), on SIMD CPU kernels
that keep close to ONNX Runtime's speed. An opt-in exact mode gives
bit-identical results on every machine.

[![NuGet](https://img.shields.io/nuget/v/RecursiveAI.OneModel)](https://www.nuget.org/packages/RecursiveAI.OneModel)
[![CI](https://github.com/recursive-ai-oss/onemodel-csharp/actions/workflows/ci.yml/badge.svg)](https://github.com/recursive-ai-oss/onemodel-csharp/actions/workflows/ci.yml)
[![.NET 10](https://img.shields.io/badge/.NET-10.0-512BD4)](#install)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue)](#license)

## Install

```sh
dotnet add package RecursiveAI.OneModel
```

## Quick start

```csharp
using RecursiveAI.OneModel;
using RecursiveAI.OneModel.Graph;

// Load an ONNX file and run it: input names and shapes come from the model.
using var model = Model.Load("model.onnx");
float[] scores = model.Run(new float[16]);

// The same model in exact mode: the same bits on every OS, CPU, thread count and in WebAssembly.
using var exact = Model.Load("model.onnx", new ModelOptions { Mode = ArithmeticMode.Exact });
float[] same = exact.Run(new float[16]);
```

`Run` takes `float[]`, `long[]` (token ids) or `int[]` and is safe to call
from many threads. For several named inputs, tensors, limits on untrusted
files and allocation-free runs, read [getting started](docs/guide/getting-started.md).

## Speed

Time per run against ONNX Runtime 1.31.1 on CPU, batch 1, in the default
fast mode (below 1 is faster than ONNX Runtime). x64 is a Ryzen 9 7950X3D, arm64 an Apple M2;
"all" is every core.

| Model | x64, 1 thread | x64, all | arm64, 1 thread | arm64, all |
|---|---|---|---|---|
| BERT-base (fp32) | 1.11 | 0.60 | 1.04 | 0.99 |
| ResNet-50 (fp32) | 1.18 | 1.02 | 0.98 | 0.70 |
| MobileNetV3-Large (fp32) | 1.46 | 0.80 | 0.81 | 0.60 |
| Whisper-small encoder (fp32) | 1.23 | 0.52 | 1.41 | 1.05 |
| ResNet-50 (int8) | 1.38 | 0.36 | 1.46 | 0.96 |
| BERT-base (int8) | 2.44 | 1.20 | 1.24 | 1.06 |

The biggest loss is int8 matrix products on one x64 thread, about 2 to 2.8
times slower. [Every row, peak memory and why the slow ones are slow →](docs/performance.md)

## Why OneModel

- **Nothing native to ship.** ONNX Runtime and TorchSharp bring native
  libraries for each platform; OneModel is managed code that references
  nothing beyond the .NET shared framework, so it publishes with NativeAOT,
  trims, and runs in a browser.
- **Broad ONNX coverage.** Any opset from 7, external data, control flow,
  fp16/bf16 and int8 (dynamic, static and QDQ) models, and the whole
  `ai.onnx.ml` domain: scikit-learn, XGBoost and LightGBM models and full
  scikit-learn pipelines run as exported. A model with unsupported
  operators fails to load and names every one. Results against the ONNX
  backend test suite, gaps included: [conformance](docs/conformance.md).
- **Reproducible.** Results never depend on the thread count. Exact mode
  goes further: bit-identical outputs across operating systems, CPUs,
  instruction sets and WebAssembly, for about 1.1 to 2.7 times the
  time of fast mode, because it gives up fused multiply-add and some graph
  fusions ([exact mode](docs/exact-mode.md),
  [its cost per model](docs/golden-hashes.md#exact-versus-fast-indicative)).
- **Training in C#.** `RecursiveAI.OneModel.Training` adds autodiff,
  modules, losses, SGD/Adam/AdamW, bit-exact checkpoints, fine-tuning of
  imported ONNX models, and saving a model trained in C# as a file that the
  runtime loads like an ONNX model ([training](docs/guide/training.md)).
- **GPU without CUDA.** `RecursiveAI.OneModel.Gpu` runs the same sessions
  on Vulkan (Windows, Linux), Metal (Apple silicon) or browser WebGPU,
  calling the platform's own graphics API from managed code, with
  per-operator CPU fallback ([GPU](docs/gpu.md), [speed](docs/bench.md)).

## Where to go

- **Using it:** the [usage guide](docs/guide/README.md): getting started,
  tensors, scikit-learn and tree models, errors, the OneModel file format,
  training, tracing, [NativeAOT](docs/guide/nativeaot.md).
- **Moving over:** [from ONNX Runtime](docs/guide/migrating-from-onnxruntime.md),
  [from TorchSharp](docs/guide/migrating-from-torchsharp.md).
- **Specifications:** [docs](docs/README.md): operators, kernels, exact
  mode, graph passes, the file format.
- **Evidence:** [CPU performance](docs/performance.md),
  [GPU performance](docs/bench.md), [ONNX conformance](docs/conformance.md),
  [reference models](docs/reference-models.md).
- **Building from source:** [building](docs/building.md).
- **What changed:** [CHANGELOG.md](CHANGELOG.md).

## License

Licensed under either of [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE)
at your option. Third-party material is listed in
[THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).

Copyright (c) Recursive AI, LLC.
