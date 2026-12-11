# OneModel

**Run ONNX models and train neural networks in .NET, in pure C# with no native binaries.** One package runs on Linux, macOS and Windows, x64 and arm64, under NativeAOT and in the browser (WebAssembly), on SIMD CPU kernels that keep close to ONNX Runtime's speed. An opt-in exact mode gives bit-identical results on every machine.

- **RecursiveAI.OneModel:** load and run ONNX models (fp32, fp16/bf16, int8, scikit-learn, XGBoost and LightGBM models) or models in its own memory-mappable format.
- **RecursiveAI.OneModel.Training:** autodiff, modules, losses, SGD/Adam/AdamW, bit-exact checkpoints, fine-tuning imported models, and tracing a trained model into a graph the runtime runs.
- **RecursiveAI.OneModel.Gpu:** the same sessions on Vulkan, Metal or browser WebGPU, with per-operator CPU fallback.

```sh
dotnet add package RecursiveAI.OneModel
```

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

Speed against ONNX Runtime, the usage guide, supported operators, source and issues: <https://github.com/recursive-ai-oss/onemodel-csharp>.

Licensed `MIT OR Apache-2.0`.
