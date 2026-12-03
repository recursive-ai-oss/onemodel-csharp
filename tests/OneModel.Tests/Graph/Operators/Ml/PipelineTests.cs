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
/// The pipeline matrix: scikit-learn pipelines exported with default options (testdata/ops-ml/pipelines.json.gz, made by
/// tools/ml_pipelines.py with the outputs ONNX Runtime gave) are loaded and run with named inputs of mixed kinds, on every kernel path,
/// in both modes and on one and four threads. Results must match the oracle; exact results must be bit-identical everywhere.
/// </summary>
public class PipelineTests
{
    internal sealed record Spec(string DType, int[] Shape, byte[] Data, string[]? Strings, JsonElement Raw);

    private sealed record Pipeline(string Name, string Group, double Tol, byte[] Model, Dictionary<string, Spec> Inputs, Dictionary<string, Spec> Outputs, string[] Ops);

    private static string DataFile([CallerFilePath] string file = "")
    {
        string? dir = Path.GetDirectoryName(file);
        while (dir is not null && !File.Exists(Path.Combine(dir, "global.json")))
        {
            dir = Path.GetDirectoryName(dir);
        }

        return Path.Combine(dir ?? throw new InvalidOperationException("global.json not found"), "testdata", "ops-ml", "pipelines.json.gz");
    }

    internal static Spec ReadSpec(JsonElement e)
    {
        string type = e.GetProperty("dtype").GetString()!;
        if (type is "maps" or "map")
        {
            return new Spec(type, [], [], null, e.Clone());
        }

        int[] shape = e.GetProperty("shape").EnumerateArray().Select(d => d.GetInt32()).ToArray();
        return type == "str"
            ? new Spec(type, shape, [], e.GetProperty("strings").EnumerateArray().Select(v => v.GetString()!).ToArray(), e.Clone())
            : new Spec(type, shape, Convert.FromBase64String(e.GetProperty("data").GetString()!), null, e.Clone());
    }

    private static List<Pipeline> Load(out List<(string Name, string Status, string Reason)> refused)
    {
        using var gz = new GZipStream(File.OpenRead(DataFile()), CompressionMode.Decompress);
        using JsonDocument doc = JsonDocument.Parse(gz);
        var list = new List<Pipeline>();
        refused = [];
        foreach (JsonElement p in doc.RootElement.GetProperty("pipelines").EnumerateArray())
        {
            string status = p.GetProperty("status").GetString()!;
            if (status != "ok")
            {
                refused.Add((p.GetProperty("name").GetString()!, status, p.GetProperty("reason").GetString()!));
                continue;
            }

            byte[] model = Convert.FromBase64String(p.GetProperty("model").GetString()!);
            string[] ops = p.GetProperty("ops").EnumerateArray().Select(o => o.GetString()!).ToArray();
            string name = p.GetProperty("name").GetString()!, group = p.GetProperty("group").GetString()!;
            double tol = p.GetProperty("tol").GetDouble();

            // A pipeline with a map input is run on several single-map inputs; each run is one entry here.
            if (p.TryGetProperty("runs", out JsonElement runs))
            {
                int r = 0;
                foreach (JsonElement run in runs.EnumerateArray())
                {
                    list.Add(new Pipeline($"{name}#{r++}", group, tol, model,
                        run.GetProperty("inputs").EnumerateObject().ToDictionary(o => o.Name, o => ReadSpec(o.Value)),
                        run.GetProperty("outputs").EnumerateObject().ToDictionary(o => o.Name, o => ReadSpec(o.Value)), ops));
                }

                continue;
            }

            list.Add(new Pipeline(name, group, tol, model,
                p.GetProperty("inputs").EnumerateObject().ToDictionary(o => o.Name, o => ReadSpec(o.Value)),
                p.GetProperty("outputs").EnumerateObject().ToDictionary(o => o.Name, o => ReadSpec(o.Value)), ops));
        }

        return list;
    }

    // Operators other work in the same release adds; a pipeline that needs one the registry lacks cannot run yet.
    private static readonly HashSet<string> LaterOps =
    [
        "ai.onnx.ml.Scaler", "ai.onnx.ml.Normalizer", "ai.onnx.ml.Binarizer", "ai.onnx.ml.Imputer", "ai.onnx.ml.ArrayFeatureExtractor",
        "ai.onnx.ml.OneHotEncoder", "ai.onnx.ml.LabelEncoder", "ai.onnx.ml.CategoryMapper", "ai.onnx.ml.DictVectorizer",
        "ai.onnx.ml.FeatureVectorizer", "ai.onnx.ml.CastMap", "ai.onnx.ml.LinearClassifier", "ai.onnx.ml.LinearRegressor",
        "ai.onnx.ml.SVMClassifier", "ai.onnx.ml.SVMRegressor",
    ];

    private static bool Missing(Pipeline p, out string[] missing)
    {
        missing = p.Ops.Where(o =>
        {
            int dot = o.LastIndexOf('.');
            string domain = o.Substring(0, dot), type = o.Substring(dot + 1);
            return !OpRegistry.Default.TryFind(domain == "ai.onnx" ? "" : domain, type, 99, out _) &&
                !OpRegistry.Default.TryFind(domain == "ai.onnx" ? "" : domain, type, 1, out _) &&
                !OpRegistry.Default.TryFind(domain == "ai.onnx" ? "" : domain, type, 3, out _);
        }).ToArray();
        return missing.Length > 0;
    }

    private static Dictionary<string, Tensor> MakeInputs(Pipeline p, Session s, List<Tensor> owned) => MakeInputs(p.Inputs, s, owned);

    internal static Dictionary<string, Tensor> MakeInputs(Dictionary<string, Spec> specs, Session s, List<Tensor> owned)
    {
        using var inputs = new ModelInputs();
        var maps = new Dictionary<string, Tensor>();
        foreach ((string name, Spec spec) in specs)
        {
            switch (spec.DType)
            {
                case "map":
                {
                    double[] values = spec.Raw.GetProperty("values").EnumerateArray().Select(v => v.GetDouble()).ToArray();
                    JsonElement keys = spec.Raw.GetProperty("keys");
                    Tensor map = spec.Raw.GetProperty("keyType").GetString() == "str"
                        ? ModelValues.Map(keys.EnumerateArray().Select((k, i) => KeyValuePair.Create(k.GetString()!, (float)values[i])))
                        : ModelValues.Map(keys.EnumerateArray().Select((k, i) => KeyValuePair.Create(k.GetInt64(), (float)values[i])));
                    owned.Add(map);
                    maps[name] = map;
                    break;
                }

                case "f32": inputs.Add<float>(name, ToArray<float>(spec.Data), spec.Shape); break;
                case "f64": inputs.Add<double>(name, ToArray<double>(spec.Data), spec.Shape); break;
                case "i64": inputs.Add<long>(name, ToArray<long>(spec.Data), spec.Shape); break;
                case "i32": inputs.Add<int>(name, ToArray<int>(spec.Data), spec.Shape); break;
                case "f16": inputs.Add<Half>(name, ToArray<Half>(spec.Data), spec.Shape); break;
                case "i8": inputs.Add<sbyte>(name, ToArray<sbyte>(spec.Data), spec.Shape); break;
                case "u8": inputs.Add<byte>(name, ToArray<byte>(spec.Data), spec.Shape); break;
                case "u16": inputs.Add<ushort>(name, ToArray<ushort>(spec.Data), spec.Shape); break;
                case "u32": inputs.Add<uint>(name, ToArray<uint>(spec.Data), spec.Shape); break;
                case "u64": inputs.Add<ulong>(name, ToArray<ulong>(spec.Data), spec.Shape); break;
                case "bool": inputs.Add<bool>(name, ToArray<bool>(spec.Data), spec.Shape); break;
                case "str": inputs.Add(name, spec.Strings!, spec.Shape); break;
                default: throw new InvalidOperationException(spec.DType);
            }
        }

        // The tensors made by Build alias the ModelInputs copies, which die with this method, so copy them out.
        Dictionary<string, Tensor> built = inputs.Build(s.Inputs, owned);
        var result = new Dictionary<string, Tensor>(maps);
        foreach ((string name, Tensor t) in built)
        {
            Tensor c = t.Clone();
            owned.Add(c);
            result[name] = c;
        }

        return result;
    }

    internal static T[] ToArray<T>(byte[] bytes) where T : unmanaged => System.Runtime.InteropServices.MemoryMarshal.Cast<byte, T>(bytes).ToArray();

    /// <summary>The largest absolute and scaled error of the last numeric or map comparison (for the error report).</summary>
    [ThreadStatic]
    internal static (double Abs, double Scaled) LastError;

    internal static string? Compare(Spec want, Tensor got, double tol)
    {
        LastError = (0, 0);
        if (want.DType == "maps")
        {
            return CompareMaps(want.Raw, got, tol);
        }

        if (want.DType == "str")
        {
            if (!ModelValues.IsStrings(got))
            {
                return "not a string tensor";
            }

            string[] g = ModelValues.ReadStrings(got, out Shape shape);
            if (!shape.Equals(Shape.Create(want.Shape)))
            {
                return $"shape {shape}, oracle [{string.Join(',', want.Shape)}]";
            }

            int at = 0;
            while (at < g.Length && g[at] == want.Strings![at])
            {
                at++;
            }

            return at == g.Length ? null : $"strings differ at [{at}]: got '{g[at]}', oracle '{want.Strings![at]}'";
        }

        if (ModelValues.IsStrings(got) || ModelValues.IsMaps(got))
        {
            return "got strings or maps, oracle is numeric";
        }

        if (!got.Shape.Equals(Shape.Create(want.Shape)))
        {
            return $"shape {got.Shape}, oracle [{string.Join(',', want.Shape)}]";
        }

        DType type = want.DType switch { "f32" => DType.F32, "f64" => DType.F64, "i64" => DType.I64, "i32" => DType.I32, "bool" => DType.Bool, "f16" => DType.F16, "i8" => DType.I8, "i16" => DType.I16, "u8" => DType.U8, "u16" => DType.U16, "u32" => DType.U32, "u64" => DType.U64, _ => throw new InvalidOperationException(want.DType) };
        if (got.DType != type)
        {
            return $"type {got.DType}, oracle {type}";
        }

        byte[] gb = TensorTestHelpers.BytesOf(got);
        if (!TensorTestHelpers.IsFloat(type))
        {
            int first = 0;
            while (first < gb.Length && gb[first] == want.Data[first])
            {
                first++;
            }

            return first == gb.Length ? null : $"integer or boolean values differ at byte {first}: got {gb[first]}, oracle {want.Data[first]}";
        }

        double[] gd = TensorTestHelpers.Doubles(type, gb), wd = TensorTestHelpers.Doubles(type, want.Data);
        double scale = wd.Where(double.IsFinite).Select(Math.Abs).DefaultIfEmpty(0).Max();
        double worst = 0;
        for (int i = 0; i < wd.Length; i++)
        {
            if (double.IsFinite(gd[i]) && double.IsFinite(wd[i]))
            {
                worst = Math.Max(worst, Math.Abs(gd[i] - wd[i]));
                LastError = (worst, worst / Math.Max(scale, 1e-30));
            }

            if (double.IsNaN(wd[i]) || double.IsNaN(gd[i]))
            {
                if (double.IsNaN(wd[i]) != double.IsNaN(gd[i]))
                {
                    return $"[{i}] NaN mismatch: got {gd[i]}, oracle {wd[i]}";
                }
            }
            else if (double.IsInfinity(wd[i]) || double.IsInfinity(gd[i]))
            {
                if (gd[i] != wd[i])
                {
                    return $"[{i}] infinity mismatch: got {gd[i]}, oracle {wd[i]}";
                }
            }
            else if (Math.Abs(gd[i] - wd[i]) > tol * Math.Max(scale, 1e-3))
            {
                return $"[{i}] got {gd[i]:R}, oracle {wd[i]:R} (scale {scale:R})";
            }
        }

        return null;
    }

    private static string? CompareMaps(JsonElement want, Tensor got, double tol)
    {
        if (!ModelValues.IsMaps(got))
        {
            return "not a sequence of maps";
        }

        bool str = want.GetProperty("keyType").GetString() == "str";
        int rows = want.GetProperty("rows").GetInt32();
        JsonElement keys = want.GetProperty("keys");
        double[] values = want.GetProperty("values").EnumerateArray().Select(v => v.GetDouble()).ToArray();
        string[] wantKeys = keys.EnumerateArray().Select(k => str ? k.GetString()! : k.GetInt64().ToString(System.Globalization.CultureInfo.InvariantCulture)).ToArray();
        string[] gotKeys;
        Func<int, string, double> at;
        int n;
        if (str)
        {
            var sm = ModelValues.ReadStringMaps(got);
            n = sm.Count;
            gotKeys = n > 0 ? sm[0].Keys.ToArray() : [];
            at = (r, k) => sm[r][k];
        }
        else
        {
            var im = ModelValues.ReadInt64Maps(got);
            n = im.Count;
            gotKeys = n > 0 ? im[0].Keys.Select(k => k.ToString(System.Globalization.CultureInfo.InvariantCulture)).ToArray() : [];
            at = (r, k) => im[r][long.Parse(k, System.Globalization.CultureInfo.InvariantCulture)];
        }

        if (n != rows)
        {
            return $"{n} maps, oracle {rows}";
        }

        if (n > 0 && !gotKeys.AsSpan().SequenceEqual(wantKeys))
        {
            return $"keys [{string.Join(',', gotKeys)}] differ from [{string.Join(',', wantKeys)}]";
        }

        double scale = values.Select(Math.Abs).DefaultIfEmpty(0).Max(), worst = 0;
        for (int r = 0; r < n; r++)
        {
            for (int j = 0; j < wantKeys.Length; j++)
            {
                double g = at(r, wantKeys[j]), w = values[(r * wantKeys.Length) + j];
                worst = Math.Max(worst, Math.Abs(g - w));
                LastError = (worst, worst / Math.Max(scale, 1e-30));
                if (Math.Abs(g - w) > tol * Math.Max(scale, 1e-3))
                {
                    return $"row {r} key {wantKeys[j]}: got {g:R}, oracle {w:R}";
                }
            }
        }

        return null;
    }

    // Largest error against ONNX Runtime per pipeline (runs of one map pipeline are merged), mode and output, over every path and thread count.
    private static readonly Dictionary<string, (double Abs, double Scaled)> Errors = [];

    private static void Record(string pipeline, ArithmeticMode mode, string output, (double Abs, double Scaled) e)
    {
        int run = pipeline.IndexOf('#', StringComparison.Ordinal);
        string key = $"{(run < 0 ? pipeline : pipeline.Substring(0, run))}\t{mode}\t{output}";
        Errors[key] = Errors.TryGetValue(key, out var old) ? (Math.Max(old.Abs, e.Abs), Math.Max(old.Scaled, e.Scaled)) : e;
    }

    private static (string? Failure, byte[][]? Bits, bool NotExact) RunOne(Pipeline p, ArithmeticMode mode, KernelPath path, int threads)
    {
        using IrModel ir = OnnxImporter.Load(p.Model);
        Session s;
        try
        {
            s = Session.Create(ir, new ModelOptions { Mode = mode, IntraOpThreads = threads }, OpRegistry.Default, path, default);
        }
        catch (SessionException e) when (e.Kind == SessionErrorKind.ExactModeUnavailable)
        {
            return (null, null, true);
        }

        using (s)
        {
            var owned = new List<Tensor>();
            try
            {
                Dictionary<string, Tensor> inputs = MakeInputs(p, s, owned);
                string[] outNames = s.Outputs.Select(o => o.Name).ToArray();
                var outs = new Tensor[outNames.Length];
                s.Run(inputs.Keys.ToArray(), inputs.Values.ToArray(), outNames, outs);
                try
                {
                    for (int o = 0; o < outNames.Length; o++)
                    {
                        if (!p.Outputs.TryGetValue(outNames[o], out Spec? want))
                        {
                            return ($"unexpected output {outNames[o]}", null, false);
                        }

                        string? why = Compare(want, outs[o], p.Tol);
                        Record(p.Name, mode, outNames[o], LastError);
                        if (why is not null)
                        {
                            return ($"output {outNames[o]}: {why}", null, false);
                        }
                    }

                    return (null, outs.Select(t => ModelValues.IsStrings(t) || PackedValue.IsPacked(t) ? t.ToArray<byte>() : TensorTestHelpers.BytesOf(t)).ToArray(), false);
                }
                finally
                {
                    foreach (Tensor t in outs)
                    {
                        t.Dispose();
                    }
                }
            }
            finally
            {
                foreach (Tensor t in owned)
                {
                    t.Dispose();
                }
            }
        }
    }

    [Fact]
    public void EveryPipelineMatchesTheOracleOnEveryPathInBothModes()
    {
        List<Pipeline> all = Load(out var refused);
        Assert.True(all.Count >= 50, $"only {all.Count} pipelines in the data");
        var failures = new List<string>();
        var waiting = new List<string>();
        int ran = 0, notExact = 0;
        foreach (Pipeline p in all)
        {
            if (Missing(p, out string[] missing))
            {
                // Only operators built by other units of the same release may be absent.
                Assert.True(missing.All(LaterOps.Contains), $"{p.Name}: no kernel for {string.Join(", ", missing.Where(m => !LaterOps.Contains(m)))}");
                waiting.Add($"{p.Name} waits on {string.Join(", ", missing)}");
                continue;
            }

            ran++;
            foreach (ArithmeticMode mode in new[] { ArithmeticMode.Fast, ArithmeticMode.Exact })
            {
                byte[][]? first = null;
                foreach (KernelPath path in KernelPaths.All.Where(KernelPaths.IsSupported))
                {
                    foreach (int threads in new[] { 1, 4 })
                    {
                        try
                        {
                            (string? failure, byte[][]? bits, bool inexact) = RunOne(p, mode, path, threads);
                            if (inexact)
                            {
                                notExact++;
                                goto nextMode;
                            }

                            if (failure is not null)
                            {
                                failures.Add($"{p.Name} {mode} {path} x{threads}: {failure}");
                            }
                            else if (first is null)
                            {
                                first = bits;
                            }
                            else if (!first.Zip(bits!).All(x => x.First.AsSpan().SequenceEqual(x.Second)))
                            {
                                failures.Add($"{p.Name} {mode} {path} x{threads}: bits differ from the first run");
                            }
                        }
                        catch (Exception e)
                        {
                            failures.Add($"{p.Name} {mode} {path} x{threads}: {e.GetType().Name}: {e.Message}");
                        }
                    }
                }

            nextMode:;
            }
        }

        // ONEMODEL_PIPELINE_REPORT=<file> writes the largest absolute and scaled error of every pipeline output (tab separated).
        if (Environment.GetEnvironmentVariable("ONEMODEL_PIPELINE_REPORT") is { Length: > 0 } report)
        {
            File.WriteAllLines(report, Errors.OrderBy(k => k.Key, StringComparer.Ordinal).Select(k => $"{k.Key}\t{k.Value.Abs:E2}\t{k.Value.Scaled:E2}"));
        }

        Assert.True(failures.Count == 0, $"{failures.Count} failures ({ran} pipelines ran, {waiting.Count} waiting):\n" + string.Join("\n", failures.Take(40)));
        if (waiting.Count > 0)
        {
            Assert.Skip($"{waiting.Count} of {all.Count} pipelines wait on operators of the same release: {string.Join("; ", waiting.Take(5))}");
        }
    }

    [Fact]
    public void AColumnTransformerPipelineRunsThroughTheHappyPathWithNamedMixedInputs()
    {
        List<Pipeline> all = Load(out _);
        Pipeline p = all.First(x => x.Name == "ct_LogisticRegression_binary");
        if (Missing(p, out string[] missing))
        {
            Assert.Skip($"waits on {string.Join(", ", missing)}");
        }

        using var m = Model.Load(p.Model);
        using var inputs = new ModelInputs();
        foreach ((string name, Spec spec) in p.Inputs)
        {
            if (spec.DType == "f32")
            {
                inputs.Add<float>(name, ToArray<float>(spec.Data));
            }
            else if (spec.DType == "i64")
            {
                inputs.Add<long>(name, ToArray<long>(spec.Data));
            }
            else
            {
                inputs.Add(name, spec.Strings!);
            }
        }

        using ModelOutputs result = m.Run(inputs);
        Assert.Equal(result.Names.Count, p.Outputs.Count);
        foreach ((string name, Spec want) in p.Outputs)
        {
            if (want.DType == "i64")
            {
                Assert.Equal(ToArray<long>(want.Data), result.Int64s(name));
            }
            else if (want.DType == "maps")
            {
                Assert.Equal(want.Raw.GetProperty("rows").GetInt32(), result.Int64Maps(name).Count);
            }
        }
    }

    [Fact]
    public void WrongInputsGiveTypedErrors()
    {
        List<Pipeline> all = Load(out _);
        Pipeline p = all.First(x => x.Name == "ct_LogisticRegression_binary");
        if (Missing(p, out string[] missing))
        {
            Assert.Skip($"waits on {string.Join(", ", missing)}");
        }

        using var m = Model.Load(p.Model);
        using var unknown = new ModelInputs();
        unknown.Add<float>("nope", [1f]);
        Assert.Equal(SessionErrorKind.InvalidInput, Assert.Throws<SessionException>(() => m.Run(unknown)).Kind);
        using var partial = new ModelInputs();
        partial.Add<float>("age", [1f]);
        Assert.Equal(SessionErrorKind.InvalidInput, Assert.Throws<SessionException>(() => m.Run(partial)).Kind);
        using var wrongKind = new ModelInputs();
        foreach ((string name, Spec spec) in p.Inputs)
        {
            if (spec.DType == "str")
            {
                wrongKind.Add<float>(name, new float[spec.Strings!.Length]);
            }
            else if (spec.DType == "f32")
            {
                wrongKind.Add<float>(name, ToArray<float>(spec.Data));
            }
            else
            {
                wrongKind.Add<long>(name, ToArray<long>(spec.Data));
            }
        }

        Assert.Equal(SessionErrorKind.InvalidInput, Assert.Throws<SessionException>(() => m.Run(wrongKind)).Kind);
    }

    private static readonly string[] RefusalStatuses = ["exporter-refused", "ort-refused"];

    [Fact]
    public void ListsWhatTheExportersRefused()
    {
        Load(out var refused);
        Assert.All(refused, r => Assert.Contains(r.Status, RefusalStatuses));
    }
}
