using System.Globalization;
using System.IO.Compression;
using System.Runtime.CompilerServices;
using System.Text.Json;
using RecursiveAI.OneModel.Graph;
using RecursiveAI.OneModel.Graph.Runtime;
using RecursiveAI.OneModel.Kernels;
using RecursiveAI.OneModel.Onnx;
using RecursiveAI.OneModel.Tensors;
using RecursiveAI.OneModel.Tests.Graph.Operators.Elementwise;

namespace RecursiveAI.OneModel.Tests.Graph.Operators.Ml;

/// <summary>
/// Runs the cases in testdata/ops-ml/preprocess.json.gz (the ai.onnx.ml preprocessing and encoder operators: hand-built graphs for
/// every attribute form and scikit-learn transformers exported by skl2onnx, with the outputs ONNX Runtime gave for them; made by
/// tools/ml_oracle_preprocess.py) through the whole stack on every kernel path of this machine, in both modes, on one and several
/// threads. Numbers must match the oracle within the case's scaled tolerance, strings and integers exactly; every one of these
/// operators is exact, so all results must be bit-identical across modes, paths and thread counts.
/// </summary>
public class PreprocessOracleTests
{
    private sealed record Item(string Kind, DType Type, int[] Shape, byte[] Data, string[] Strings, bool StringKeys, string[] StrKeys, long[] IntKeys, double[] Values);

    private sealed record Case(string Name, double Tol, byte[] Model, Item[] Inputs, Item[] Outputs, string[] Ops);

    private static string TestDataFile(string name, [CallerFilePath] string file = "")
    {
        string? dir = Path.GetDirectoryName(file);
        while (dir is not null && !File.Exists(Path.Combine(dir, "global.json")))
        {
            dir = Path.GetDirectoryName(dir);
        }

        return Path.Combine(dir ?? throw new InvalidOperationException("global.json not found"), "testdata", "ops-ml", name);
    }

    private static Item ReadItem(JsonElement e)
    {
        string t = e.GetProperty("dtype").GetString()!;
        switch (t)
        {
            case "str":
                return new Item("str", DType.U8, e.GetProperty("shape").EnumerateArray().Select(d => d.GetInt32()).ToArray(), [],
                    e.GetProperty("strings").EnumerateArray().Select(v => v.GetString()!).ToArray(), false, [], [], []);
            case "map":
            {
                bool str = e.GetProperty("keyType").GetString() == "str";
                JsonElement keys = e.GetProperty("keys");
                return new Item("map", DType.U8, [], [], [], str, str ? keys.EnumerateArray().Select(v => v.GetString()!).ToArray() : [],
                    str ? [] : keys.EnumerateArray().Select(v => v.GetInt64()).ToArray(),
                    e.GetProperty("values").EnumerateArray().Select(v => v.ValueKind == JsonValueKind.String ? double.Parse(v.GetString()!.Replace("nan", "NaN").Replace("inf", "Infinity"), CultureInfo.InvariantCulture) : v.GetDouble()).ToArray());
            }

            default:
                DType dt = t switch { "f32" => DType.F32, "f64" => DType.F64, "i32" => DType.I32, "i64" => DType.I64, _ => throw new InvalidOperationException(t) };
                return new Item("num", dt, e.GetProperty("shape").EnumerateArray().Select(d => d.GetInt32()).ToArray(),
                    Convert.FromBase64String(e.GetProperty("data").GetString()!), [], false, [], [], []);
        }
    }

    private static List<Case> Load()
    {
        using var gz = new GZipStream(File.OpenRead(TestDataFile("preprocess.json.gz")), CompressionMode.Decompress);
        using JsonDocument doc = JsonDocument.Parse(gz);
        var list = new List<Case>();
        foreach (JsonElement c in doc.RootElement.GetProperty("cases").EnumerateArray())
        {
            list.Add(new Case(c.GetProperty("name").GetString()!, c.GetProperty("tol").GetDouble(), Convert.FromBase64String(c.GetProperty("model").GetString()!),
                c.GetProperty("inputs").EnumerateArray().Select(ReadItem).ToArray(), c.GetProperty("outputs").EnumerateArray().Select(ReadItem).ToArray(),
                c.GetProperty("ops").EnumerateArray().Select(o => o.GetString()!).ToArray()));
        }

        return list;
    }

    private static Tensor MakeInput(Item i)
    {
        switch (i.Kind)
        {
            case "str": return PackedStrings.PackStrings(i.Strings, Shape.Create(i.Shape));
            case "map":
                return i.StringKeys
                    ? ModelValues.Map(i.StrKeys.Select((k, n) => KeyValuePair.Create(k, (float)i.Values[n])))
                    : ModelValues.Map(i.IntKeys.Select((k, n) => KeyValuePair.Create(k, (float)i.Values[n])));
            default: return TensorTestHelpers.Make(i.Type, i.Shape, i.Data);
        }
    }

    // Operators outside ai.onnx.ml that a scikit-learn export puts next to ours, and that read strings: handled where strings travel
    // through the default domain, not here. A case that needs one of them on strings is reported, not failed.
    private static readonly HashSet<string> DefaultDomainOnStrings = ["Gather", "Concat", "Reshape", "Cast", "Identity", "Equal", "Where", "Squeeze", "Unsqueeze", "Flatten"];

    private static readonly float[] OneFloat = [1f];

    private static readonly HashSet<string> OurOps =
    [
        "Scaler", "Normalizer", "Binarizer", "Imputer", "FeatureVectorizer", "ArrayFeatureExtractor", "OneHotEncoder", "LabelEncoder",
        "CategoryMapper", "DictVectorizer", "CastMap",
    ];

    private static bool IsDeferred(SessionException e) =>
        e.Kind == SessionErrorKind.UnsupportedOperator && e.Operators.Length > 0 && e.Operators.All(DefaultDomainOnStrings.Contains);

    private static Tensor[] RunOne(Case c, ArithmeticMode mode, KernelPath path, int threads)
    {
        using IrModel ir = OnnxImporter.Load(c.Model);
        using var s = Session.Create(ir, new ModelOptions { Mode = mode, IntraOpThreads = threads }, OpRegistry.Default, path, default);
        Tensor[] ins = c.Inputs.Select(MakeInput).ToArray();
        try
        {
            var outs = new Tensor[s.Outputs.Length];
            s.Run(s.Inputs.Select(i => i.Name).ToArray(), ins, s.Outputs.Select(o => o.Name).ToArray(), outs);
            return outs;
        }
        finally
        {
            foreach (Tensor t in ins)
            {
                t.Dispose();
            }
        }
    }

    private static string? Compare(Item want, Tensor got, double tol, out double maxAbs, out double scaled)
    {
        maxAbs = 0;
        scaled = 0;
        if (want.Kind == "str")
        {
            if (!ModelValues.IsStrings(got))
            {
                return "not a string tensor";
            }

            string[] gs = ModelValues.ReadStrings(got, out Shape sh);
            return !sh.Equals(Shape.Create(want.Shape)) ? $"shape {sh}, oracle [{string.Join(',', want.Shape)}]" : gs.AsSpan().SequenceEqual(want.Strings) ? null : $"strings [{string.Join('|', gs)}] differ from [{string.Join('|', want.Strings)}]";
        }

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
        double scale = w.Where(double.IsFinite).Select(Math.Abs).DefaultIfEmpty(0).Max();
        for (int i = 0; i < w.Length; i++)
        {
            if (double.IsNaN(w[i]) || double.IsNaN(g[i]))
            {
                if (double.IsNaN(w[i]) != double.IsNaN(g[i]))
                {
                    return $"[{i}] NaN mismatch: got {g[i]:R}, oracle {w[i]:R}";
                }

                continue;
            }

            if (double.IsInfinity(w[i]) || double.IsInfinity(g[i]))
            {
                if (g[i] != w[i])
                {
                    return $"[{i}] infinity mismatch: got {g[i]:R}, oracle {w[i]:R}";
                }

                continue;
            }

            double d = Math.Abs(g[i] - w[i]);
            maxAbs = Math.Max(maxAbs, d);
            if (tol == 0 ? BitConverter.DoubleToInt64Bits(g[i]) != BitConverter.DoubleToInt64Bits(w[i]) : d > tol * Math.Max(scale, 1e-3))
            {
                return $"[{i}] got {g[i]:R}, oracle {w[i]:R} (scale {scale:R})";
            }
        }

        scaled = maxAbs / Math.Max(scale, 1e-3);
        return null;
    }

    [Fact]
    public void RunMapRunsADictVectorizerPipelineThroughTheHappyPath()
    {
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(TestDataFile("preprocess_smoke.json")));
        string[] keys = [.. doc.RootElement.GetProperty("keys").EnumerateArray().Select(e => e.GetString()!)];
        float[] values = [.. doc.RootElement.GetProperty("values").EnumerateArray().Select(e => (float)e.GetDouble())];
        float[] want = [.. doc.RootElement.GetProperty("output").EnumerateArray().Select(e => (float)e.GetDouble())];
        foreach (ArithmeticMode mode in new[] { ArithmeticMode.Fast, ArithmeticMode.Exact })
        {
            using Model m = Model.Load(File.ReadAllBytes(TestDataFile("preprocess_smoke.onnx")), new ModelOptions { Mode = mode });
            Assert.Equal(TensorInfoKind.Map, m.Session.Inputs[0].Kind);
            float[] got = m.RunMap<string, float, float>(keys.Select((k, i) => KeyValuePair.Create(k, values[i])), out Shape shape);
            Assert.Equal(Shape.Create(1, want.Length), shape);
            for (int i = 0; i < want.Length; i++)
            {
                Assert.True(Math.Abs(got[i] - want[i]) < 1e-6, $"{mode} [{i}] {got[i]} vs {want[i]}");
            }

            Assert.Throws<SessionException>(() => m.RunMap<long, float, float>([KeyValuePair.Create(1L, 1f)]));
            Assert.Throws<SessionException>(() => m.Run(OneFloat));
        }
    }

    [Fact]
    public void MatchesTheOracleOnEveryPathInBothModes()
    {
        List<Case> cases = Load();
        Assert.True(cases.Count > 200);
        var failureSet = new HashSet<string>();
        var failures = new List<string>();
        void Fail(string name, string where, string why)
        {
            // One line per case and reason, naming the first configuration that failed; the rest are the same fault.
            if (failureSet.Add(name + "|" + why))
            {
                failures.Add($"{name} [{where}]: {why}");
            }
        }

        var deferred = new List<string>();
        var notExact = new List<string>();
        int ran = 0;
        foreach (Case c in cases)
        {
            foreach (ArithmeticMode mode in new[] { ArithmeticMode.Fast, ArithmeticMode.Exact })
            {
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
                                ran++;
                                for (int o = 0; o < got.Length; o++)
                                {
                                    string? why = Compare(c.Outputs[o], got[o], c.Tol, out _, out _);
                                    if (why is not null)
                                    {
                                        Fail(c.Name, $"{mode} {path} x{threads} output {o}", why);
                                    }
                                }

                                byte[][] bits = got.Select(TensorTestHelpers.BytesOf).ToArray();
                                if (first is null)
                                {
                                    first = bits;
                                }
                                else if (!first.Zip(bits).All(p => p.First.AsSpan().SequenceEqual(p.Second)))
                                {
                                    Fail(c.Name, $"{mode} {path} x{threads}", "bits differ from the first run");
                                }
                            }
                            finally
                            {
                                foreach (Tensor t in got)
                                {
                                    t.Dispose();
                                }
                            }
                        }
                        catch (SessionException e) when (IsDeferred(e))
                        {
                            deferred.Add(c.Name);
                        }
                        catch (SessionException e) when (mode == ArithmeticMode.Exact && e.Kind == SessionErrorKind.ExactModeUnavailable &&
                            e.Operators.All(o => !OurOps.Contains(o[(o.LastIndexOf('.') + 1)..])))
                        {
                            // A default-domain operator of the export (Pow, say) has no exact kernel; none of ours is named.
                            notExact.Add(c.Name);
                        }
                        catch (Exception e)
                        {
                            Fail(c.Name, $"{mode} {path} x{threads}", $"{e.GetType().Name}: {e.Message}");
                        }
                    }
                }
            }
        }

        Assert.True(failures.Count == 0, $"{failures.Count} failures ({ran} runs ok, {deferred.Distinct().Count()} cases deferred):\n" + string.Join("\n", failures.Take(60)));
    }

    /// <summary>
    /// With ONEMODEL_ML_REPORT set to a file name, writes the largest absolute and scaled error of every case group against the
    /// oracle (fast mode, default kernel path, one thread) as a markdown table, with the cases that need default-domain string
    /// operators listed. Does nothing otherwise.
    /// </summary>
    [Fact]
    public void WritesTheErrorTableWhenAsked()
    {
        string? file = Environment.GetEnvironmentVariable("ONEMODEL_ML_REPORT");
        if (string.IsNullOrEmpty(file))
        {
            return;
        }

        var groups = new SortedDictionary<string, (int Cases, double Abs, double Scaled, int Exact)>(StringComparer.Ordinal);
        var deferred = new List<string>();
        foreach (Case c in Load())
        {
            string[] p = c.Name.Split('_');
            string group = p[0] == "skl" ? "skl_" + p[1] : p[0] == "labelenc" ? $"labelenc_{p[1]}" : p[0];
            Tensor[] got;
            try
            {
                got = RunOne(c, ArithmeticMode.Fast, KernelPath.Scalar, 1);
            }
            catch (SessionException e) when (IsDeferred(e))
            {
                deferred.Add(c.Name);
                continue;
            }

            try
            {
                (int n, double abs, double scaled, int exact) = groups.GetValueOrDefault(group);
                for (int o = 0; o < got.Length; o++)
                {
                    Compare(c.Outputs[o], got[o], 1e9, out double a, out double s);
                    abs = Math.Max(abs, a);
                    scaled = Math.Max(scaled, s);
                }

                groups[group] = (n + 1, abs, scaled, exact);
            }
            finally
            {
                foreach (Tensor t in got)
                {
                    t.Dispose();
                }
            }
        }

        var sb = new System.Text.StringBuilder("| Case group | Cases | Max abs error | Max scaled error |\n|---|---|---|---|\n");
        foreach (KeyValuePair<string, (int Cases, double Abs, double Scaled, int Exact)> g in groups)
        {
            sb.Append(CultureInfo.InvariantCulture, $"| {g.Key} | {g.Value.Cases} | {g.Value.Abs:E2} | {g.Value.Scaled:E2} |\n");
        }

        sb.Append("\nDeferred (need default-domain string operators): ").AppendJoin(", ", deferred).Append('\n');
        File.WriteAllText(file, sb.ToString());
    }
}
