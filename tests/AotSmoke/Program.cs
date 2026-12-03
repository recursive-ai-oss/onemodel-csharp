using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.Json;
using RecursiveAI.OneModel;
using RecursiveAI.OneModel.Format;
using RecursiveAI.OneModel.Graph;
using RecursiveAI.OneModel.Onnx;
using RecursiveAI.OneModel.Tensors;
using RecursiveAI.OneModel.Tracing;
using RecursiveAI.OneModel.Training;
using RecursiveAI.OneModel.Training.Data;

// Calls the library from a NativeAOT binary: the tensor/kernel self-check, then a small model end to end (import, session, plan,
// fast and exact runs) against the ONNX Runtime reference output stored with the model. CI fails on any trim or AOT warning when
// publishing, and on x64 the session must have picked an AVX2 or AVX-512 path (the project publishes with a v3 instruction-set
// baseline; a default NativeAOT publish would silently run the 4-lane kernels).
ulong hash = OneModelInfo.SelfCheck();
Console.WriteLine("self-check " + hash.ToString("x16", CultureInfo.InvariantCulture));
if (hash != 0x4242dc5249c33625UL)
{
    return 1;
}

Assembly asm = typeof(Program).Assembly;
using JsonDocument doc = JsonDocument.Parse(Open("reference.json"));
JsonElement c = doc.RootElement.GetProperty("cases").GetProperty("mlp-5");
float[] input = [.. c.GetProperty("input").EnumerateArray().Select(e => (float)e.GetDouble())];
float[] expected = [.. c.GetProperty("output").EnumerateArray().Select(e => (float)e.GetDouble())];
int[] shape = [.. c.GetProperty("shape").EnumerateArray().Select(e => e.GetInt32())];

foreach (ArithmeticMode mode in new[] { ArithmeticMode.Fast, ArithmeticMode.Exact })
{
    using Model m = Model.Load(Open("mlp.onnx"), new ModelOptions { Mode = mode });
    float[] y = m.Run(input, shape);
    double max = 0, diff = 0;
    for (int i = 0; i < y.Length; i++)
    {
        max = Math.Max(max, Math.Abs(expected[i]));
        diff = Math.Max(diff, Math.Abs(y[i] - expected[i]));
    }

    string h = Convert.ToHexString(SHA256.HashData(MemoryMarshal.AsBytes<float>(y)))[..16];
    Console.WriteLine($"{mode}: kernel path {m.Session.KernelPath}, scaled error {diff / max:E2}, output hash {h}");
    if (diff / max > 1e-4)
    {
        return 2;
    }

    if (RuntimeInformation.ProcessArchitecture == Architecture.X64 && m.Session.KernelPath is not ("Avx2" or "Avx512"))
    {
        Console.WriteLine("expected the AVX2 or AVX-512 kernels on x64");
        return 3;
    }
}

// Caller-owned memory uses the same static import and preparation paths in a trimmed binary.
using (var source = Open("mlp.onnx"))
using (var serialized = new MemoryStream())
{
    source.CopyTo(serialized);
    ReadOnlyMemory<byte> bytes = serialized.ToArray();
    using Model memory = Model.Load(bytes, new ModelOptions { IntraOpThreads = 1 });
    using IrModel imported = OnnxImporter.Load(bytes);
    using var container = new MemoryStream();
    ModelFormat.Save(imported, container);
    using Model ownFormat = Model.Load(container.ToArray().AsMemory(), new ModelOptions { IntraOpThreads = 1 });
    if (!memory.Run(input, shape).AsSpan().SequenceEqual(ownFormat.Run(input, shape)))
    {
        return 21;
    }

    Console.WriteLine("caller-owned ONNX and OneModel memory: equal");
}

// The README one-liner on a real encoder, when its file is supplied (ONEMODEL_MINILM); skipped otherwise.
string? minilm = Environment.GetEnvironmentVariable("ONEMODEL_MINILM");
if (!string.IsNullOrEmpty(minilm) && File.Exists(minilm))
{
    using Model enc = Model.Load(minilm);
    long[] tokens = [101, 7592, 2088, 102];
    float[] v = enc.Run(tokens);
    bool finite = v.Length == tokens.Length * 384 && v.All(float.IsFinite);
    string h = Convert.ToHexString(SHA256.HashData(MemoryMarshal.AsBytes<float>(v)))[..16];
    Console.WriteLine($"minilm: {v.Length} values, finite {finite}, hash {h}");
    if (!finite)
    {
        return 5;
    }
}

// Data-movement operators (transpose, slice, gather, concat, pad, top-k, tile) move bits, so they must equal ONNX Runtime's exactly.
using JsonDocument moveDoc = JsonDocument.Parse(Open("shape_ops.json"));
float[] moveInput = [.. moveDoc.RootElement.GetProperty("input").EnumerateArray().Select(e => (float)e.GetDouble())];
float[] moveExpected = [.. moveDoc.RootElement.GetProperty("output").EnumerateArray().Select(e => (float)e.GetDouble())];
int[] moveShape = [.. moveDoc.RootElement.GetProperty("shape").EnumerateArray().Select(e => e.GetInt32())];
foreach (ArithmeticMode mode in new[] { ArithmeticMode.Fast, ArithmeticMode.Exact })
{
    using Model m = Model.Load(Open("shape_ops.onnx"), new ModelOptions { Mode = mode });
    float[] y = m.Run(moveInput, moveShape);
    bool same = y.AsSpan().SequenceEqual(moveExpected);
    Console.WriteLine($"{mode}: shape and indexing operators {(same ? "equal" : "DIFFER")} to ONNX Runtime");
    if (!same)
    {
        return 4;
    }
}

// A tree-ensemble classifier (ai.onnx.ml) exported by onnxmltools: labels equal and probabilities close to ONNX Runtime's, in both modes.
using JsonDocument treeDoc = JsonDocument.Parse(Open("xgb_classifier.json"));
float[] treeInput = [.. treeDoc.RootElement.GetProperty("input").EnumerateArray().Select(e => (float)e.GetDouble())];
long[] treeLabels = [.. treeDoc.RootElement.GetProperty("labels").EnumerateArray().Select(e => e.GetInt64())];
float[] treeProbabilities = [.. treeDoc.RootElement.GetProperty("probabilities").EnumerateArray().Select(e => (float)e.GetDouble())];
int[] treeShape = [.. treeDoc.RootElement.GetProperty("shape").EnumerateArray().Select(e => e.GetInt32())];
foreach (ArithmeticMode mode in new[] { ArithmeticMode.Fast, ArithmeticMode.Exact })
{
    using Model m = Model.Load(Open("xgb_classifier.onnx"), new ModelOptions { Mode = mode });
    long[] labels = m.Run<float, long>(treeInput, treeShape, m.Session.Outputs[0].Name);
    float[] probabilities = m.Run<float, float>(treeInput, treeShape, m.Session.Outputs[1].Name);
    double worst = 0;
    for (int i = 0; i < probabilities.Length; i++)
    {
        worst = Math.Max(worst, Math.Abs(probabilities[i] - treeProbabilities[i]));
    }

    Console.WriteLine($"{mode}: tree ensemble classifier, labels {(labels.AsSpan().SequenceEqual(treeLabels) ? "equal" : "DIFFER")}, max probability difference {worst:E2}");
    if (!labels.AsSpan().SequenceEqual(treeLabels) || worst > 1e-5)
    {
        return 9;
    }
}

// A scikit-learn pipeline that starts with a DictVectorizer: the map goes in through Model.RunMap and the numbers come out as
// ONNX Runtime gave them, in both modes.
using JsonDocument prepDoc = JsonDocument.Parse(Open("preprocess_smoke.json"));
string[] prepKeys = [.. prepDoc.RootElement.GetProperty("keys").EnumerateArray().Select(e => e.GetString()!)];
float[] prepValues = [.. prepDoc.RootElement.GetProperty("values").EnumerateArray().Select(e => (float)e.GetDouble())];
float[] prepWant = [.. prepDoc.RootElement.GetProperty("output").EnumerateArray().Select(e => (float)e.GetDouble())];
foreach (ArithmeticMode mode in new[] { ArithmeticMode.Fast, ArithmeticMode.Exact })
{
    using Model m = Model.Load(Open("preprocess_smoke.onnx"), new ModelOptions { Mode = mode });
    float[] got = m.RunMap<string, float, float>(prepKeys.Select((k, i) => KeyValuePair.Create(k, prepValues[i])));
    double worst = 0;
    for (int i = 0; i < got.Length; i++)
    {
        worst = Math.Max(worst, Math.Abs(got[i] - prepWant[i]));
    }

    Console.WriteLine($"{mode}: DictVectorizer + StandardScaler, max difference {worst:E2}");
    if (got.Length != prepWant.Length || worst > 1e-6)
    {
        return 40;
    }
}

// A scikit-learn classifier with string labels and the default ZipMap: the labels as strings and the probabilities as one map per row,
// with ONNX Runtime's key order, in both modes.
using JsonDocument zipDoc = JsonDocument.Parse(Open("rf_string_zipmap.json"));
float[] zipInput = [.. zipDoc.RootElement.GetProperty("input").EnumerateArray().Select(e => (float)e.GetDouble())];
string[] zipLabels = [.. zipDoc.RootElement.GetProperty("labels").EnumerateArray().Select(e => e.GetString()!)];
string[] zipKeys = [.. zipDoc.RootElement.GetProperty("keys").EnumerateArray().Select(e => e.GetString()!)];
float[] zipProbabilities = [.. zipDoc.RootElement.GetProperty("probabilities").EnumerateArray().Select(e => (float)e.GetDouble())];
int[] zipShape = [.. zipDoc.RootElement.GetProperty("shape").EnumerateArray().Select(e => e.GetInt32())];
foreach (ArithmeticMode mode in new[] { ArithmeticMode.Fast, ArithmeticMode.Exact })
{
    using Model m = Model.Load(Open("rf_string_zipmap.onnx"), new ModelOptions { Mode = mode });
    string[] labels = m.RunStrings<float>(zipInput, zipShape, m.Session.Outputs[0].Name);
    var maps = m.RunStringMaps<float>(zipInput, zipShape, m.Session.Outputs[1].Name);
    double worst = 0;
    bool keysEqual = true;
    for (int r = 0; r < maps.Count; r++)
    {
        keysEqual &= maps[r].Keys.SequenceEqual(zipKeys);
        for (int k = 0; k < zipKeys.Length; k++)
        {
            worst = Math.Max(worst, Math.Abs(maps[r][zipKeys[k]] - zipProbabilities[(r * zipKeys.Length) + k]));
        }
    }

    bool labelsEqual = labels.AsSpan().SequenceEqual(zipLabels);
    Console.WriteLine($"{mode}: string-label classifier with ZipMap, labels {(labelsEqual ? "equal" : "DIFFER")}, keys {(keysEqual ? "equal" : "DIFFER")}, max probability difference {worst:E2}");
    if (!labelsEqual || !keysEqual || maps.Count != zipShape[0] || worst > 1e-5)
    {
        return 10;
    }
}

// A support vector classifier with probabilities (RBF kernel, pairwise coupling) and a linear classifier with string labels, both exported by
// scikit-learn, in both modes: labels equal, scores close to ONNX Runtime's.
foreach ((string stem, bool stringLabels, int failure) in new[] { ("svm_classifier", false, 41), ("linear_classifier_string", true, 42) })
{
    using JsonDocument linDoc = JsonDocument.Parse(Open(stem + ".json"));
    float[] linInput = [.. linDoc.RootElement.GetProperty("input").EnumerateArray().Select(e => (float)e.GetDouble())];
    float[] linScores = [.. linDoc.RootElement.GetProperty("scores").EnumerateArray().Select(e => (float)e.GetDouble())];
    int[] linShape = [.. linDoc.RootElement.GetProperty("shape").EnumerateArray().Select(e => e.GetInt32())];
    foreach (ArithmeticMode mode in new[] { ArithmeticMode.Fast, ArithmeticMode.Exact })
    {
        using Model linModel = Model.Load(Open(stem + ".onnx"), new ModelOptions { Mode = mode });
        bool labelsEqual;
        if (stringLabels)
        {
            string[] linWant = [.. linDoc.RootElement.GetProperty("labels").EnumerateArray().Select(e => e.GetString()!)];
            labelsEqual = linModel.RunStrings<float>(linInput, linShape, linModel.Session.Outputs[0].Name).AsSpan().SequenceEqual(linWant);
        }
        else
        {
            long[] linWant = [.. linDoc.RootElement.GetProperty("labels").EnumerateArray().Select(e => e.GetInt64())];
            labelsEqual = linModel.Run<float, long>(linInput, linShape, linModel.Session.Outputs[0].Name).AsSpan().SequenceEqual(linWant);
        }

        float[] linGot = linModel.Run<float, float>(linInput, linShape, linModel.Session.Outputs[1].Name);
        double linWorst = 0;
        for (int i = 0; i < linGot.Length; i++)
        {
            linWorst = Math.Max(linWorst, Math.Abs(linGot[i] - linScores[i]));
        }

        Console.WriteLine($"{mode}: {stem}, labels {(labelsEqual ? "equal" : "DIFFER")}, max score difference {linWorst:E2}");
        if (!labelsEqual || linGot.Length != linScores.Length || linWorst > 1e-5)
        {
            return failure;
        }
    }
}

// int8: a dynamically quantized MLP and a static QDQ convolution net (made with ONNX Runtime's quantization tool) against ONNX Runtime's
// output. Integer products are exact, so the only differences are float roundings and the odd 8-bit step; the bound is loose on purpose.
foreach ((string name, double bound) in new[] { ("int8_dyn", 2e-2), ("int8_qdq", 1e-1) })
{
    using JsonDocument qd = JsonDocument.Parse(Open(name + ".json"));
    float[] qIn = [.. qd.RootElement.GetProperty("input").EnumerateArray().Select(e => (float)e.GetDouble())];
    float[] qWant = [.. qd.RootElement.GetProperty("output").EnumerateArray().Select(e => (float)e.GetDouble())];
    int[] qShape = [.. qd.RootElement.GetProperty("shape").EnumerateArray().Select(e => e.GetInt32())];
    using Model m = Model.Load(Open(name + ".onnx"));
    float[] y = m.Run(qIn, qShape);
    double max = 1e-30, diff = 0;
    for (int i = 0; i < y.Length; i++)
    {
        max = Math.Max(max, Math.Abs(qWant[i]));
        diff = Math.Max(diff, Math.Abs(y[i] - qWant[i]));
    }

    Console.WriteLine($"{name}: kernel path {m.Session.KernelPath}, scaled error {diff / max:E2}");
    if (!(diff / max <= bound))
    {
        return 6;
    }
}

// The OneModel format: import, save to a stream, load that through the same entry point (chosen by magic), and get the same bits.
foreach (string name in new[] { "mlp", "int8_qdq" })
{
    using JsonDocument fd = JsonDocument.Parse(Open(name == "mlp" ? "reference.json" : "int8_qdq.json"));
    JsonElement fc = name == "mlp" ? fd.RootElement.GetProperty("cases").GetProperty("mlp-5") : fd.RootElement;
    float[] fIn = [.. fc.GetProperty("input").EnumerateArray().Select(e => (float)e.GetDouble())];
    int[] fShape = [.. fc.GetProperty("shape").EnumerateArray().Select(e => e.GetInt32())];
    using var onnxBytes = new MemoryStream();
    Open(name + ".onnx").CopyTo(onnxBytes);
    using var saved = new MemoryStream();
    using (IrModel ir = OnnxImporter.Load(onnxBytes.ToArray()))
    {
        ModelFormat.Save(ir, saved);
    }

    saved.Position = 0;
    using Model direct = Model.Load(new MemoryStream(onnxBytes.ToArray()));
    using Model viaFormat = Model.Load(saved);
    bool same = direct.Run(fIn, fShape).AsSpan().SequenceEqual(viaFormat.Run(fIn, fShape));
    Console.WriteLine($"{name}: saved and reloaded in the OneModel format ({saved.Length} bytes), outputs {(same ? "equal" : "DIFFER")}");
    if (!same)
    {
        return 7;
    }
}

// The public API shape: a result container that owns its outputs, idempotent Dispose, operators, a compute scope, format detection,
// load limits and the exception base.
{
    byte[] mlpBytes;
    using (var ms = new MemoryStream())
    {
        Open("mlp.onnx").CopyTo(ms);
        mlpBytes = ms.ToArray();
    }

    using Session apiSession = Session.Load(new MemoryStream(mlpBytes));
    using Tensor apiX = Tensor.FromSpan<float>(new float[16], 1, 16);
    Tensor apiY;
    using (SessionOutputs apiOut = apiSession.Run(new System.Collections.Generic.Dictionary<string, Tensor> { ["x"] = apiX }))
    {
        apiY = apiOut["y"];
        apiY.Dispose();
    }

    Tensor apiAlias = apiX;
    apiAlias.Dispose();
    using (TensorCompute.Use(ArithmeticMode.Exact, threads: 1))
    using (new ActivationScope())
    {
        Tensor apiA = Tensor.FromSpan<float>([1f, 2f], 2);
        float apiSum = Ops.Sum(apiA * 2f - 1f).Item<float>();
        apiA.Dispose();
        if (apiSum != 4f)
        {
            return 8;
        }
    }

    bool limited = false;
    try
    {
        Model.Load(new MemoryStream(mlpBytes), null, new ModelLoadOptions { MaxModelBytes = 64 }).Dispose();
    }
    catch (OneModelException e) when (e.Category == OneModelErrorCategory.OnnxImport)
    {
        limited = true;
    }

    bool kinds = ModelFormat.Detect(mlpBytes) == ModelFileKind.Onnx && ModelFormat.Detect("ONEMODEL"u8) == ModelFileKind.OneModel;
    Console.WriteLine($"api shape: owned outputs released {apiY.IsReleased}, limit enforced {limited}, format detection {kinds}");
    if (!apiY.IsReleased || !limited || !kinds)
    {
        return 8;
    }
}

// Reverse-mode autodiff: a small conv / norm / attention net, analytic gradients against central finite differences, in fast and
// exact arithmetic (float32 finite differences on a small net: noise of a few 1e-3, while a wrong gradient is off by order one).
foreach (ArithmeticMode gm in new[] { ArithmeticMode.Fast, ArithmeticMode.Exact })
{
    TensorCompute.Mode = gm;
    var rng = new Random(7);
    Tensor Rand(params int[] dims)
    {
        Tensor t = Tensor.Create(DType.F32, Shape.Create(dims));
        Span<float> d = t.MutableData<float>();
        for (int i = 0; i < d.Length; i++)
        {
            d[i] = (float)((rng.NextDouble() * 2) - 1);
        }

        return t.WithRequiresGrad();
    }

    Tensor[] gin = [Rand(1, 2, 4, 4), Rand(3, 2, 3, 3), Rand(1, 2, 3, 4), Rand(3)];
    GradientCheckResult[] gr = GradientCheck.Run(t =>
    {
        Tensor h = Ops.Gelu(Ops.Conv2d(t[0], t[1], default, new Conv2dParams(PadH: 1, PadW: 1)));   // [1,3,4,4]
        Tensor a = Ops.AvgPool2d(h, new Pool2dParams(2, 2, 2, 2, 0, 0)).Reshape(1, 1, 3, 4);       // [1,1,3,4]
        Tensor att = Ops.Attention(a, t[2].Slice(1, 0, 1), a);                    // [1,1,3,4]
        return Ops.LogSoftmax(Ops.Add(att.Reshape(3, 4), t[3].Reshape(3, 1)));
    }, gin);
    double worst = gr.Max(r => r.ScaledError);
    Console.WriteLine($"autograd {gm}: finite-difference check, worst scaled error {worst:E2}");
    if (!(worst < 2e-2))
    {
        return 8;
    }
}

// Training: a small conv net and a transformer layer learn a toy task with AdamW, a cosine schedule, clipping and dropout, and a
// checkpoint saved mid-run reloads to the same bits, in fast and exact arithmetic.
foreach (ArithmeticMode tm in new[] { ArithmeticMode.Fast, ArithmeticMode.Exact })
{
    TensorCompute.Mode = tm;
    var gen = new Generator(5);
    var net = new Sequential(new Conv2d(1, 4, 3, gen, padding: 1), new BatchNorm2d(4), Lambda.Relu(), Lambda.MaxPool2d(2),
        Lambda.Flatten(), new Dropout(0.1f, 3), new Linear(4 * 4 * 4, 3, gen));
    var enc = new TransformerEncoderLayer(8, 2, 16, gen, dropout: 0.1f, dropoutSeed: 9);
    using var holder = new Sequential(net, enc);   // owns both; its state is what the checkpoint saves
    var parameters = holder.Parameters();
    using var opt = new AdamW(parameters, 1e-2f);
    var sched = new CosineLr(1e-2f, 30);
    var data = new Generator(11);
    var xs = new float[12 * 64];
    var ys = new long[12];
    for (int i = 0; i < ys.Length; i++)
    {
        ys[i] = i % 3;
        for (int j = 0; j < 64; j++)
        {
            xs[(i * 64) + j] = data.Uniform(-1, 1) + ((j % 3) == ys[i] ? 1f : 0f);
        }
    }

    float first = 0, last = 0;
    for (int step = 0; step < 30; step++)
    {
        using var scope = new ActivationScope();
        Tensor x = Tensor.FromSpan<float>(xs, Shape.Create(12, 1, 8, 8));
        Tensor y = Tensor.FromSpan<long>(ys, Shape.Create(12));
        ActivationScope.Track(x);
        ActivationScope.Track(y);
        Tensor loss = Losses.CrossEntropy(net.Forward(x), y, labelSmoothing: 0.05f);
        Tensor seq = enc.Forward(Ops.Add(x.Reshape(12, 8, 8), Tensor.Zeros(DType.F32, Shape.Create(12, 8, 8))));
        loss = Ops.Add(loss, Ops.Mul(Ops.Mean(Ops.Mul(seq, seq)), Tensor.Scalar(0.01f)));
        float lv = loss.Data<float>()[0];
        first = step == 0 ? lv : first;
        last = lv;
        opt.ZeroGrad();
        loss.Backward();
        GradClip.ClipNorm(parameters, 1f);
        sched.Apply(opt);
        opt.Step();
    }

    using var ms = new MemoryStream();
    Checkpoint.Save(ms, holder, opt);
    ms.Position = 0;
    var gen2 = new Generator(77);
    using var holder2 = new Sequential(
        new Sequential(new Conv2d(1, 4, 3, gen2, padding: 1), new BatchNorm2d(4), Lambda.Relu(), Lambda.MaxPool2d(2),
            Lambda.Flatten(), new Dropout(0.1f, 3), new Linear(4 * 4 * 4, 3, gen2)),
        new TransformerEncoderLayer(8, 2, 16, gen2, dropout: 0.1f, dropoutSeed: 9));
    using var opt2 = new AdamW(holder2.Parameters(), 1e-2f);
    Checkpoint.Load(ms, holder2, opt2);
    bool same = holder.StateDict().Zip(holder2.StateDict()).All(p => p.First.Tensor.DType != DType.F32 || p.First.Tensor.Data<float>().SequenceEqual(p.Second.Tensor.Data<float>()));
    Console.WriteLine($"training {tm}: loss {first:F4} -> {last:F4}, checkpoint round trip {(same ? "equal" : "DIFFERS")}, step {opt2.StepCount}");
    if (!(last < first) || !same || opt2.StepCount != 30)
    {
        return 11;
    }
}

// Sparse embedding gradients and freezing: a sparse table trained with SparseAdam beside a head trained with AdamW, the head's
// bias frozen, and a checkpoint of the sparse optimizer that reloads (state shapes included) to the same bits.
{
    var sg = new Generator(21);
    using var table = new Embedding(20, 4, sg, 0, true);
    using var head = new Linear(4, 2, sg);
    head.Freeze("bias");
    using var sOpt = new SparseAdam([table.Weight], 1e-2f);
    using var dOpt = new AdamW(head.Parameters(), 1e-2f);
    var ids = Tensor.FromSpan<int>([0, 3, 3, 7, 5, 3], Shape.Create(2, 3));
    var lab = Tensor.FromSpan<long>([0, 1], Shape.Create(2));
    float before = head.Bias.Data<float>()[0];
    for (int step = 0; step < 5; step++)
    {
        using var scope = new ActivationScope();
        Tensor loss = Losses.CrossEntropy(head.Forward(Ops.Mean(table.Forward(ids), 1)), lab);
        sOpt.ZeroGrad();
        dOpt.ZeroGrad();
        loss.Backward();
        sOpt.Step();
        dOpt.Step();
    }

    RowSparseGradient? rg = table.Weight.SparseGrad;
    using var ms2 = new MemoryStream();
    Checkpoint.Save(ms2, table, sOpt);
    ms2.Position = 0;
    using var table2 = new Embedding(20, 4, new Generator(1), 0, true);
    using var sOpt2 = new SparseAdam([table2.Weight], 1e-2f);
    Checkpoint.Load(ms2, table2, sOpt2);
    bool ok = rg is not null && rg.RowCount == 3 && head.Bias.Data<float>()[0] == before && head.Bias.Grad.IsEmpty &&
        table.Weight.Data<float>().SequenceEqual(table2.Weight.Data<float>()) && sOpt2.StepCount == 5;
    Console.WriteLine($"sparse embedding + frozen bias: touched rows {rg?.RowCount}, checkpoint round trip {(ok ? "equal" : "DIFFERS")}");
    if (!ok)
    {
        return 33;
    }
}

// Recurrent, CTC, transposed-convolution and resize gradients: a bidirectional LSTM and a GRU into a CTC loss, and a small decoder.
foreach (ArithmeticMode gm in new[] { ArithmeticMode.Fast, ArithmeticMode.Exact })
{
    TensorCompute.Mode = gm;
    var rng = new Random(11);
    Tensor Rand(params int[] dims)
    {
        Tensor t = Tensor.Create(DType.F32, Shape.Create(dims));
        Span<float> d = t.MutableData<float>();
        for (int i = 0; i < d.Length; i++)
        {
            d[i] = (float)((rng.NextDouble() * 1.2) - 0.6);
        }

        return t.WithRequiresGrad();
    }

    // x [T=5, B=2, 3]; one bidirectional LSTM layer (H=2), a GRU layer (H=2), a linear head to 4 classes, CTC with blank 0.
    Tensor[] rin = [Rand(5, 2, 3), Rand(8, 3), Rand(8, 2), Rand(8), Rand(8, 3), Rand(8, 2), Rand(8), Rand(6, 4), Rand(6, 2), Rand(4, 2)];
    GradientCheckResult[] rr = GradientCheck.Run(t =>
    {
        RnnLayer[] layers = [new RnnLayer(t[1], t[2], t[3], default), new RnnLayer(t[4], t[5], t[6], default)];
        Tensor y = Ops.Lstm(t[0], layers, bidirectional: true);                         // [5,2,4]
        Tensor g = Ops.GruLayer(y, t[7], t[8]);                                         // [5,2,2]
        Tensor lp = Ops.LogSoftmax(Ops.Add(Ops.MatMul(g.Reshape(10, 2), t[9].T()), Ops.Sum(t[9], 1)).Reshape(5, 2, 4));
        return Ops.CtcLoss(lp, [1, 2, 1], [5, 4], [2, 1]);
    }, rin, step: 2e-2);
    double rworst = rr.Max(r => r.ScaledError);
    Console.WriteLine($"autograd {gm}: LSTM/GRU/CTC finite-difference check, worst scaled error {rworst:E2}");
    if (!(rworst < 2e-2))
    {
        return 9;
    }

    Tensor[] din = [Rand(1, 2, 3, 3), Rand(2, 2, 2, 2), Rand(2)];
    GradientCheckResult[] dr = GradientCheck.Run(t =>
        Ops.Resize2d(Ops.ConvTranspose2d(t[0], t[1], t[2], new ConvTranspose2dParams(StrideH: 2, StrideW: 2)), 7, 5, InterpolationMode.Bilinear), din);
    double dworst = dr.Max(r => r.ScaledError);
    Console.WriteLine($"autograd {gm}: ConvTranspose2d/Resize2d finite-difference check, worst scaled error {dworst:E2}");
    if (!(dworst < 2e-2))
    {
        return 10;
    }
}

{
    // Data loading: the same batches from the calling thread and from two workers, hashed.
    var images = new ImageExample[40];
    for (int i = 0; i < images.Length; i++)
    {
        int w = 6 + (i * 7) % 19;
        var px = new float[2 * 4 * w];
        for (int k = 0; k < px.Length; k++)
        {
            px[k] = ((i + k) % 13) / 13f;
        }

        images[i] = new ImageExample(px, 2, 4, w, new[] { 1 + (i % 5), 2 + (i % 3) }, i % 4);
    }

    string LoaderHash(int workers)
    {
        var loader = new DataLoader<ImageExample, ImageBatch>(new ListDataset<ImageExample>(images), EpochSampler.Shuffled(images.Length, 6, 3),
            new ImageBatchCollator(4, -1f, (Span<float> px, int c, int h, int w, ref SampleRng rng) => px[0] += rng.NextSingle()),
            new DataLoaderOptions { Seed = 9, Workers = workers, Prefetch = 3 });
        using IncrementalHash ih = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        using BatchSequence<ImageBatch> seq = loader.Start(2, 20);
        while (seq.TryNext(out ImageBatch? b))
        {
            ih.AppendData(MemoryMarshal.AsBytes(b.Images.Data<float>()));
            ih.AppendData(MemoryMarshal.AsBytes(b.Targets.Data<int>()));
            ih.AppendData(MemoryMarshal.AsBytes(b.Widths.Data<int>()));
            b.Dispose();
        }

        return Convert.ToHexString(ih.GetHashAndReset());
    }

    string lh0 = LoaderHash(0), lh2 = LoaderHash(2);
    Console.WriteLine($"data loader: 18 batches, hash {lh0[..16]}, workers 0 and 2 {(lh0 == lh2 ? "equal" : "DIFFER")}");
    if (lh0 != lh2)
    {
        return 12;
    }
}

{
    // A 3x3 fp32 convolution with 32 channels (fast mode packs its weights in the Winograd layout): traced, run through a session and
    // compared with the eager convolution.
    Tensor R(int seed, params int[] dims)
    {
        var rng = new Random(seed);
        Shape sh = Shape.Create(dims);
        var d = new float[sh.Length];
        for (int i = 0; i < d.Length; i++)
        {
            d[i] = (float)(rng.NextDouble() - 0.5);
        }

        return Tensor.FromSpan<float>(d, sh);
    }

    Tensor w3 = R(21, 40, 32, 3, 3), b3 = R(22, 40);
    Tensor Conv3(Tensor x) => Ops.Relu(Ops.Conv2d(x, w3, b3, new Conv2dParams(PadH: 1, PadW: 1)));
    using Tracer wt = Tracer.Begin();
    Tensor wx = wt.Input("x", R(23, 2, 32, 6, 10), "n", null, null, null);
    using TracedModel wm = wt.Finish("y", Conv3(wx));
    using Session ws = wm.CreateSession();
    Tensor wp = R(24, 3, 32, 6, 10);
    Span<Tensor> wo = new Tensor[1];
    ws.Run(["x"], [wp], ["y"], wo);
    using Tensor weager = Conv3(wp);
    float[] wa = wo[0].ToArray<float>(), we = weager.ToArray<float>();
    double wmax = 0, wdiff = 0;
    for (int i = 0; i < wa.Length; i++)
    {
        wmax = Math.Max(wmax, Math.Abs(we[i]));
        wdiff = Math.Max(wdiff, Math.Abs(wa[i] - we[i]));
    }

    Console.WriteLine($"conv3x3 32->40: scaled error vs eager {wdiff / wmax:E2}");
    if (!(wdiff / wmax < 1e-5))
    {
        return 30;
    }
}

{
    // Tracing: record a small conv / pooling / linear model with a symbolic batch, run it, save it, load it, run it again.
    Tensor W(int seed, params int[] dims)
    {
        var rng = new Random(seed);
        Shape sh = Shape.Create(dims);
        var d = new float[sh.Length];
        for (int i = 0; i < d.Length; i++)
        {
            d[i] = (float)(rng.NextDouble() - 0.5);
        }

        return Tensor.FromSpan<float>(d, sh);
    }

    Tensor cw = W(1, 4, 3, 3, 3), cb = W(2, 4), fw = W(3, 5, 4 * 3 * 3), fb = W(4, 5);
    Tensor Net(Tensor x) =>
        Ops.Linear(Ops.MaxPool2d(Ops.Relu(Ops.Conv2d(x, cw, cb, new Conv2dParams(PadH: 1, PadW: 1))), new Pool2dParams(2, 2, 2, 2, 0, 0)).Reshape(x.Shape[0], 36), fw, fb);
    using Tracer tracer = Tracer.Begin();
    Tensor tx = tracer.Input("x", W(9, 3, 3, 6, 6), "n", null, null, null);
    Tensor ty = Net(tx);
    using TracedModel traced = tracer.Finish("y", ty);
    using Session inMemory = traced.CreateSession();
    string tpath = Path.Combine(Path.GetTempPath(), "aot-trace-" + Guid.NewGuid().ToString("N") + ".onemodel");
    try
    {
        traced.Save(tpath);
        using Session loaded = Session.Load(tpath);
        Tensor probe = W(11, 5, 3, 6, 6);
        Span<Tensor> o1 = new Tensor[1], o2 = new Tensor[1];
        inMemory.Run(["x"], [probe], ["y"], o1);
        loaded.Run(["x"], [probe], ["y"], o2);
        bool same = o1[0].ToArray<float>().AsSpan().SequenceEqual(o2[0].ToArray<float>());
        using Tensor eager = Net(probe);
        double tmax = 0, tdiff = 0;
        float[] a = o1[0].ToArray<float>(), e = eager.ToArray<float>();
        for (int i = 0; i < a.Length; i++)
        {
            tmax = Math.Max(tmax, Math.Abs(e[i]));
            tdiff = Math.Max(tdiff, Math.Abs(a[i] - e[i]));
        }

        Console.WriteLine($"trace: {traced.NodeCount} nodes, saved and loaded outputs {(same ? "equal" : "DIFFER")}, scaled error vs eager at another batch {tdiff / tmax:E2}");
        if (!same || !(tdiff / tmax < 1e-5))
        {
            return 12;
        }
    }
    finally
    {
        File.Delete(tpath);
    }
}

{
    // Training an imported graph: a BERT-style encoder loaded as a module, five AdamW steps, the trained weights served by a session.
    using OnnxModule fm = OnnxModule.FromModel(OnnxImporter.Load(Open("mini_bert.onnx")));
    using var fo = new AdamW(fm.Parameters(), 1e-2f);
    using Tensor fids = Tensor.FromSpan<long>([3, 9, 4, 17, 2, 0, 0, 5, 11, 6, 8, 23, 1, 7], 2, 7);
    using Tensor fmask = Tensor.FromSpan<long>([1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1], 2, 7);
    var finputs = new System.Collections.Generic.Dictionary<string, Tensor> { ["input_ids"] = fids, ["attention_mask"] = fmask };
    using Tensor ftarget = Tensor.Zeros(DType.F32, 2, 16);
    float first = 0, last = 0;
    for (int step = 0; step < 5; step++)
    {
        using var scope = new ActivationScope();
        fo.ZeroGrad();
        Tensor loss = Losses.Mse(fm.Forward(finputs)[1], ftarget);
        last = loss.Item<float>();
        first = step == 0 ? last : first;
        loss.Backward();
        fo.Step();
    }

    double ferr;
    using (var scope = new ActivationScope())
    {
        float[] fromModule = fm.Forward(finputs)[0].Detach().Contiguous().ToArray<float>();
        using Session fs = fm.CreateSession();
        using SessionOutputs fr = fs.Run(finputs);
        float[] fromSession = fr["hidden"].ToArray<float>();
        double fmax = 0, fdiff = 0;
        for (int i = 0; i < fromModule.Length; i++)
        {
            fmax = Math.Max(fmax, Math.Abs(fromModule[i]));
            fdiff = Math.Max(fdiff, Math.Abs(fromModule[i] - fromSession[i]));
        }

        ferr = fdiff / fmax;
    }

    Console.WriteLine($"imported graph training: loss {first:G5} -> {last:G5}, trained weights in a session, scaled error {ferr:E2}");
    if (!(last < first) || !(ferr < 1e-4))
    {
        return 13;
    }
}

{
    // String operators (regular expressions, the longest-match tokenizer, normalizer, split, concat) and a string Reshape, in both modes.
    foreach (ArithmeticMode mode in new[] { ArithmeticMode.Fast, ArithmeticMode.Exact })
    {
        using Model tm = Model.Load(Open("text_smoke.onnx"), new ModelOptions { Mode = mode });
        using var ti = new ModelInputs();
        ti.Add("x", ["abc", "a1"]);
        using ModelOutputs to = tm.Run(ti);
        bool ok = to.Values<bool>("matches").AsSpan().SequenceEqual([true, false])
            && to.Strings("tokens").AsSpan().SequenceEqual(["ab", "a"])
            && to.Strings("joined").AsSpan().SequenceEqual(["abcabc", "a1a1"])
            && to.Strings("upper").AsSpan().SequenceEqual(["ABC", "A1"])
            && to.Strings("pieces").AsSpan().SequenceEqual(["a", "c", "a1", ""])
            && to.Int64s("counts").AsSpan().SequenceEqual([2L, 1L])
            && to.Strings("column").AsSpan().SequenceEqual(["abc", "a1"]);
        Console.WriteLine($"{mode}: string operators {(ok ? "equal" : "DIFFER")}");
        if (!ok)
        {
            return 14;
        }
    }
}

TensorCompute.Mode = ArithmeticMode.Fast;
return 0;

Stream Open(string name) =>
    asm.GetManifestResourceStream(name) ?? throw new FileNotFoundException("embedded resource " + name);
