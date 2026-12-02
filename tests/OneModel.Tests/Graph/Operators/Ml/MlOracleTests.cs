using System.IO.Compression;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text.Json;
using RecursiveAI.OneModel.Graph;
using RecursiveAI.OneModel.Graph.Runtime;
using RecursiveAI.OneModel.Kernels;
using RecursiveAI.OneModel.Onnx;
using RecursiveAI.OneModel.Tensors;
using RecursiveAI.OneModel.Tests.Graph.Operators.Elementwise;

namespace RecursiveAI.OneModel.Tests.Graph.Operators.Ml;

/// <summary>
/// Runs the cases in testdata/ops-ml (tree-ensemble models from scikit-learn, XGBoost and LightGBM exporters and hand-built
/// graphs, with the outputs ONNX Runtime gave for them; made by tools/ml_oracle.py) through the whole stack on every kernel path
/// this machine has, in both modes, on one and several threads. Results must match the oracle (labels exactly, scores within the
/// case's scaled tolerance); exact results must be bit-identical across paths and thread counts, and so must fast results across
/// thread counts.
/// </summary>
public class MlOracleTests
{
    private sealed record Tens(DType Type, int[] Shape, byte[] Data);

    private sealed record Case(string Name, double Tol, byte[] Model, Tens Input, Tens[] Outputs);

    private static string TestDataFile([CallerFilePath] string file = "")
    {
        string? dir = Path.GetDirectoryName(file);
        while (dir is not null && !File.Exists(Path.Combine(dir, "global.json")))
        {
            dir = Path.GetDirectoryName(dir);
        }

        return Path.Combine(dir ?? throw new InvalidOperationException("global.json not found"), "testdata", "ops-ml", "cases.json.gz");
    }

    private static DType ParseType(string s) => s switch
    {
        "f32" => DType.F32, "f64" => DType.F64, "i32" => DType.I32, "i64" => DType.I64,
        _ => throw new InvalidOperationException("type " + s),
    };

    private static Tens ReadTensor(JsonElement e) => new(
        ParseType(e.GetProperty("dtype").GetString()!),
        e.GetProperty("shape").EnumerateArray().Select(d => d.GetInt32()).ToArray(),
        Convert.FromBase64String(e.GetProperty("data").GetString()!));

    private static List<Case> Load()
    {
        using var gz = new GZipStream(File.OpenRead(TestDataFile()), CompressionMode.Decompress);
        using JsonDocument doc = JsonDocument.Parse(gz);
        var list = new List<Case>();
        foreach (JsonElement c in doc.RootElement.GetProperty("cases").EnumerateArray())
        {
            list.Add(new Case(
                c.GetProperty("name").GetString()!, c.GetProperty("tol").GetDouble(), Convert.FromBase64String(c.GetProperty("model").GetString()!),
                ReadTensor(c.GetProperty("inputs")[0]), c.GetProperty("outputs").EnumerateArray().Select(ReadTensor).ToArray()));
        }

        return list;
    }

    // The kernels that are not exact: PROBIT needs the BCL's logarithm, and an opset 5 post transform has no double-precision form
    // that is the same everywhere.
    private static bool ExpectNotExact(string name) =>
        name.Contains("PROBIT", StringComparison.OrdinalIgnoreCase) ||
        (name.StartsWith("v5_", StringComparison.Ordinal) && name.Contains("_post_", StringComparison.Ordinal) && !name.EndsWith("_post_none", StringComparison.Ordinal));

    private static string? Compare(Tens want, Tensor got, double tol)
    {
        if (got.DType != want.Type)
        {
            return $"type {got.DType}, oracle {want.Type}";
        }

        if (!got.Shape.Equals(Shape.Create(want.Shape)))
        {
            return $"shape {got.Shape}, oracle [{string.Join(',', want.Shape)}]";
        }

        byte[] gb = TensorTestHelpers.BytesOf(got);
        if (!TensorTestHelpers.IsFloat(want.Type))
        {
            return gb.AsSpan().SequenceEqual(want.Data) ? null : "integer values differ";
        }

        double[] g = TensorTestHelpers.Doubles(want.Type, gb), w = TensorTestHelpers.Doubles(want.Type, want.Data);
        double scale = 0;
        for (int i = 0; i < w.Length; i++)
        {
            if (double.IsFinite(w[i]))
            {
                scale = Math.Max(scale, Math.Abs(w[i]));
            }
        }

        for (int i = 0; i < w.Length; i++)
        {
            if (double.IsNaN(w[i]) || double.IsNaN(g[i]))
            {
                if (double.IsNaN(w[i]) != double.IsNaN(g[i]))
                {
                    return $"[{i}] NaN mismatch: got {g[i]}, oracle {w[i]}";
                }
            }
            else if (double.IsInfinity(w[i]) || double.IsInfinity(g[i]))
            {
                if (g[i] != w[i])
                {
                    return $"[{i}] infinity mismatch: got {g[i]}, oracle {w[i]}";
                }
            }
            else if (tol == 0)
            {
                if (BitConverter.DoubleToInt64Bits(g[i]) != BitConverter.DoubleToInt64Bits(w[i]))
                {
                    return $"[{i}] got {g[i]:R}, oracle {w[i]:R}";
                }
            }
            else if (Math.Abs(g[i] - w[i]) > tol * Math.Max(scale, 1e-3))
            {
                return $"[{i}] got {g[i]:R}, oracle {w[i]:R} (scale {scale:R})";
            }
        }

        return null;
    }

    private static Tensor[] RunOne(Case c, ArithmeticMode mode, KernelPath path, int threads)
    {
        using IrModel ir = OnnxImporter.Load(c.Model);
        using var s = Session.Create(ir, new ModelOptions { Mode = mode, IntraOpThreads = threads }, OpRegistry.Default, path, default);
        Tensor input = TensorTestHelpers.Make(c.Input.Type, c.Input.Shape, c.Input.Data);
        try
        {
            var outs = new Tensor[s.Outputs.Length];
            s.Run([s.Inputs[0].Name], [input], s.Outputs.Select(o => o.Name).ToArray(), outs);
            return outs;
        }
        finally
        {
            input.Dispose();
        }
    }

    private static void DisposeAll(Tensor[] t)
    {
        foreach (Tensor x in t)
        {
            x.Dispose();
        }
    }

    [Fact]
    public void MatchesTheOracleOnEveryPathInBothModes()
    {
        List<Case> cases = Load();
        Assert.True(cases.Count > 150);
        var failures = new List<string>();
        void Fail(Case c, ArithmeticMode mode, string message) => failures.Add($"{c.Name} {mode} {message}");

        foreach (Case c in cases)
        {
            foreach (ArithmeticMode mode in new[] { ArithmeticMode.Fast, ArithmeticMode.Exact })
            {
                if (mode == ArithmeticMode.Exact && ExpectNotExact(c.Name))
                {
                    continue;
                }

                byte[][]? first = null;
                foreach (KernelPath path in KernelPaths.All.Where(KernelPaths.IsSupported))
                {
                    foreach (int threads in new[] { 1, 4 })
                    {
                        try
                        {
                            Tensor[] got = RunOne(c, mode, path, threads);
                            try
                            {
                                for (int o = 0; o < got.Length; o++)
                                {
                                    string? why = Compare(c.Outputs[o], got[o], c.Tol);
                                    if (why is not null)
                                    {
                                        Fail(c, mode, $"{path} x{threads} output {o}: {why}");
                                    }
                                }

                                // One set of bits: across paths and thread counts in exact mode, across thread counts in fast mode.
                                byte[][] bits = got.Select(TensorTestHelpers.BytesOf).ToArray();
                                if (first is null)
                                {
                                    first = bits;
                                }
                                else if (!first.Zip(bits).All(p => p.First.AsSpan().SequenceEqual(p.Second)))
                                {
                                    Fail(c, mode, $"{path} x{threads}: bits differ from the first run");
                                }
                            }
                            finally
                            {
                                DisposeAll(got);
                            }
                        }
                        catch (Exception e)
                        {
                            Fail(c, mode, $"{path} x{threads}: {e.GetType().Name}: {e.Message}");
                        }
                    }
                }
            }
        }

        Assert.True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(60)));
    }

    /// <summary>
    /// With ONEMODEL_ML_REPORT set to a file name, writes the largest absolute and scaled error of every case group against the
    /// oracle (fast mode, default kernel path, one thread) as a markdown table. Does nothing otherwise.
    /// </summary>
    [Fact]
    public void WritesTheErrorTableWhenAsked()
    {
        string? file = Environment.GetEnvironmentVariable("ONEMODEL_ML_REPORT");
        if (string.IsNullOrEmpty(file))
        {
            return;
        }

        var groups = new SortedDictionary<string, (int Cases, double Abs, double Scaled, int LabelDiffs)>(StringComparer.Ordinal);
        foreach (Case c in Load())
        {
            string[] parts = c.Name.Split('_');
            string group = parts.Length > 1 ? parts[0] + "_" + parts[1] : parts[0];
            if (c.Name.Contains("PROBIT", StringComparison.OrdinalIgnoreCase))
            {
                group += " (PROBIT)";
            }

            Tensor[] got = RunOne(c, ArithmeticMode.Fast, KernelPath.Scalar, 1);
            try
            {
                (int n, double abs, double scaled, int labels) = groups.GetValueOrDefault(group);
                for (int o = 0; o < got.Length; o++)
                {
                    byte[] gb = TensorTestHelpers.BytesOf(got[o]);
                    if (!TensorTestHelpers.IsFloat(c.Outputs[o].Type))
                    {
                        labels += gb.AsSpan().SequenceEqual(c.Outputs[o].Data) ? 0 : 1;
                        continue;
                    }

                    double[] g = TensorTestHelpers.Doubles(c.Outputs[o].Type, gb), w = TensorTestHelpers.Doubles(c.Outputs[o].Type, c.Outputs[o].Data);
                    double scale = w.Where(double.IsFinite).Select(Math.Abs).DefaultIfEmpty(0).Max(), worst = 0;
                    for (int i = 0; i < w.Length; i++)
                    {
                        if (double.IsFinite(w[i]) && double.IsFinite(g[i]))
                        {
                            worst = Math.Max(worst, Math.Abs(g[i] - w[i]));
                        }
                    }

                    abs = Math.Max(abs, worst);
                    scaled = Math.Max(scaled, worst / Math.Max(scale, 1e-3));
                }

                groups[group] = (n + 1, abs, scaled, labels);
            }
            finally
            {
                DisposeAll(got);
            }
        }

        var sb = new System.Text.StringBuilder("| Case group | Cases | Max abs error | Max scaled error | Label outputs differing |\n|---|---|---|---|---|\n");
        foreach (KeyValuePair<string, (int Cases, double Abs, double Scaled, int LabelDiffs)> g in groups)
        {
            sb.Append(System.Globalization.CultureInfo.InvariantCulture, $"| {g.Key} | {g.Value.Cases} | {g.Value.Abs:E2} | {g.Value.Scaled:E2} | {g.Value.LabelDiffs} |\n");
        }

        File.WriteAllText(file, sb.ToString());
    }

    [Fact]
    public void ExactModeRefusesExactlyTheCasesFlaggedNotExact()
    {
        foreach (Case c in Load())
        {
            bool refused;
            try
            {
                DisposeAll(RunOne(c, ArithmeticMode.Exact, KernelPath.Scalar, 1));
                refused = false;
            }
            catch (SessionException e) when (e.Kind == SessionErrorKind.ExactModeUnavailable)
            {
                refused = true;
            }

            Assert.True(refused == ExpectNotExact(c.Name), $"{c.Name}: exact mode {(refused ? "refuses" : "accepts")} it");
        }
    }

    /// <summary>
    /// The scenario of an XGBoost classifier exported with onnxmltools and used through the one-line path: load, run, read the labels
    /// and the probabilities. The same files are in the oracle cases; ONNX Runtime's outputs are the reference.
    /// </summary>
    [Theory]
    [InlineData("onnxmltools_XGBClassifier_binary")]
    [InlineData("onnxmltools_XGBClassifier_multi")]
    [InlineData("onnxmltools_LGBMClassifier_binary")]
    [InlineData("skl2onnx_RandomForestClassifier_multi_ml1")]
    public void ExportedClassifiersWorkThroughTheHappyPath(string name)
    {
        Case c = Load().Single(x => x.Name == name);
        using Model m = Model.Load(new MemoryStream(c.Model));
        float[] x = TensorTestHelpers.Doubles(c.Input.Type, c.Input.Data).Select(v => (float)v).ToArray();

        string labelName = m.Session.Outputs[0].Name, probabilityName = m.Session.Outputs[1].Name;
        long[] labels = m.Run<float, long>(x, c.Input.Shape, labelName);
        float[] probabilities = m.Run<float, float>(x, c.Input.Shape, probabilityName, out Shape shape);

        Assert.Equal(c.Outputs[0].Data, MemoryMarshal.AsBytes<long>(labels).ToArray());
        Assert.Equal(Shape.Create(c.Outputs[1].Shape), shape);
        double[] want = TensorTestHelpers.Doubles(DType.F32, c.Outputs[1].Data);
        for (int i = 0; i < want.Length; i++)
        {
            Assert.True(Math.Abs(probabilities[i] - want[i]) <= 1e-5, $"{name}[{i}]: {probabilities[i]} vs {want[i]}");
        }

        // A classifier has two outputs, so the single-output overloads say so rather than pick one.
        SessionException e = Assert.Throws<SessionException>(() => m.Run(x, c.Input.Shape));
        Assert.Contains("2 outputs", e.Message, StringComparison.Ordinal);
        e = Assert.Throws<SessionException>(() => m.Run<float, float>(x, c.Input.Shape, "nope"));
        Assert.Contains("'nope'", e.Message, StringComparison.Ordinal);
    }

    /// <summary>Steady-state runs on caller-owned buffers allocate nothing, on one thread and on several.</summary>
    [Theory]
    [InlineData(1)]
    [InlineData(4)]
    public void SteadyStateRunsAllocateNothing(int threads)
    {
        Case c = Load().Single(x => x.Name == "onnxmltools_XGBClassifier_multi");
        using Session s = Session.Load(c.Model, new ModelOptions { IntraOpThreads = threads });
        using Tensor input = TensorTestHelpers.Make(c.Input.Type, c.Input.Shape, c.Input.Data);
        Tensor[] outs = [TensorTestHelpers.Make(c.Outputs[0].Type, c.Outputs[0].Shape, c.Outputs[0].Data), TensorTestHelpers.Make(c.Outputs[1].Type, c.Outputs[1].Shape, c.Outputs[1].Data)];
        string[] names = [s.Inputs[0].Name], wanted = [s.Outputs[0].Name, s.Outputs[1].Name];
        Tensor[] ins = [input];
        for (int i = 0; i < 50; i++)
        {
            s.Run(names.AsSpan(), ins.AsSpan(), wanted.AsSpan(), outs.AsSpan());
        }

        long before = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 2000; i++)
        {
            s.Run(names.AsSpan(), ins.AsSpan(), wanted.AsSpan(), outs.AsSpan());
        }

        Assert.Equal(0, GC.GetAllocatedBytesForCurrentThread() - before);
        DisposeAll(outs);
    }
}
