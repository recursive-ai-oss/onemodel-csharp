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
/// Runs the cases in testdata/ops-ml/linear-svm.json.gz (LinearRegressor, LinearClassifier, SVMClassifier and SVMRegressor models:
/// hand-built graphs and scikit-learn exports, with the outputs ONNX Runtime gave or, where marked "spec", the values the
/// specification gives; made by tools/ml_oracle_linear.py) through the whole stack on every kernel path this machine has, in both
/// modes, on one and several threads. Labels, strings and map keys must be equal, scores within the case's scaled tolerance, and
/// results must be bit-identical across paths, modes and thread counts (these kernels do the same arithmetic in both modes).
/// An export whose other operators are not in the library yet is counted as deferred, never as a pass.
/// </summary>
public class LinearSvmOracleTests
{
    private sealed record Tens(DType Type, int[] Shape, byte[] Data, string[]? Strings = null, MapWant? Maps = null);

    private sealed record MapWant(bool StringKeys, int Rows, string[] StringKeysList, long[] IntKeys, double[] Values);

    private sealed record Case(string Name, double Tol, string[] Ops, byte[] Model, Tens Input, Tens[] Outputs);

    private static string TestDataFile(string name, [CallerFilePath] string file = "")
    {
        string? dir = Path.GetDirectoryName(file);
        while (dir is not null && !File.Exists(Path.Combine(dir, "global.json")))
        {
            dir = Path.GetDirectoryName(dir);
        }

        return Path.Combine(dir ?? throw new InvalidOperationException("global.json not found"), "testdata", "ops-ml", name);
    }

    private static DType ParseType(string s) => s switch
    {
        "f32" => DType.F32, "f64" => DType.F64, "i32" => DType.I32, "i64" => DType.I64,
        _ => throw new InvalidOperationException("type " + s),
    };

    private static Tens ReadTensor(JsonElement e)
    {
        string type = e.GetProperty("dtype").GetString()!;
        if (type == "str")
        {
            return new Tens(DType.U8, e.GetProperty("shape").EnumerateArray().Select(d => d.GetInt32()).ToArray(), [],
                Strings: e.GetProperty("strings").EnumerateArray().Select(v => v.GetString()!).ToArray());
        }

        if (type == "maps")
        {
            bool str = e.GetProperty("keyType").GetString() == "str";
            JsonElement keys = e.GetProperty("keys");
            return new Tens(DType.U8, [], [], Maps: new MapWant(str, e.GetProperty("rows").GetInt32(),
                str ? keys.EnumerateArray().Select(v => v.GetString()!).ToArray() : [],
                str ? [] : keys.EnumerateArray().Select(v => v.GetInt64()).ToArray(),
                e.GetProperty("values").EnumerateArray().Select(v => v.GetDouble()).ToArray()));
        }

        return new Tens(ParseType(type), e.GetProperty("shape").EnumerateArray().Select(d => d.GetInt32()).ToArray(),
            Convert.FromBase64String(e.GetProperty("data").GetString()!));
    }

    private static List<Case> Load()
    {
        using var gz = new GZipStream(File.OpenRead(TestDataFile("linear-svm.json.gz")), CompressionMode.Decompress);
        using JsonDocument doc = JsonDocument.Parse(gz);
        var list = new List<Case>();
        foreach (JsonElement c in doc.RootElement.GetProperty("cases").EnumerateArray())
        {
            list.Add(new Case(c.GetProperty("name").GetString()!, c.GetProperty("tol").GetDouble(),
                c.GetProperty("ops").EnumerateArray().Select(o => o.GetString()!).ToArray(), Convert.FromBase64String(c.GetProperty("model").GetString()!),
                ReadTensor(c.GetProperty("inputs")[0]), c.GetProperty("outputs").EnumerateArray().Select(ReadTensor).ToArray()));
        }

        return list;
    }

    // The kernels that are not exact: PROBIT needs the BCL's logarithm and a polynomial kernel with a non-integer degree needs its pow.
    private static bool ExpectNotExact(Case c) =>
        c.Name.Contains("PROBIT", StringComparison.Ordinal) || c.Name.Contains("degree_2.5", StringComparison.Ordinal);

    // Operators of the export that are not in this library's table yet (they belong to other parts of the ai.onnx.ml domain).
    private static bool IsDeferred(SessionException e, Case c) =>
        e.Kind == SessionErrorKind.UnsupportedOperator && !c.Name.StartsWith("core_", StringComparison.Ordinal) && c.Name.StartsWith("skl_", StringComparison.Ordinal);

    private static string? Compare(Tens want, Tensor got, double tol)
    {
        if (want.Strings is not null)
        {
            if (!ModelValues.IsStrings(got))
            {
                return "not a string tensor";
            }

            string[] gs = ModelValues.ReadStrings(got, out Shape sh);
            return !sh.Equals(Shape.Create(want.Shape)) ? $"shape {sh}" : gs.AsSpan().SequenceEqual(want.Strings) ? null : "strings differ";
        }

        if (want.Maps is { } m)
        {
            if (!ModelValues.IsMaps(got))
            {
                return "not a sequence of maps";
            }

            IReadOnlyList<IReadOnlyDictionary<string, float>>? sm = m.StringKeys ? ModelValues.ReadStringMaps(got) : null;
            IReadOnlyList<IReadOnlyDictionary<long, float>>? im = m.StringKeys ? null : ModelValues.ReadInt64Maps(got);
            int n = sm?.Count ?? im!.Count, k = m.StringKeys ? m.StringKeysList.Length : m.IntKeys.Length;
            if (n != m.Rows)
            {
                return $"{n} maps, oracle {m.Rows}";
            }

            double mapScale = m.Values.Select(Math.Abs).DefaultIfEmpty(0).Max();
            for (int r = 0; r < n; r++)
            {
                string[] gotKeys = m.StringKeys ? sm![r].Keys.ToArray() : im![r].Keys.Select(x => x.ToString(System.Globalization.CultureInfo.InvariantCulture)).ToArray();
                string[] wantKeys = m.StringKeys ? m.StringKeysList : m.IntKeys.Select(x => x.ToString(System.Globalization.CultureInfo.InvariantCulture)).ToArray();
                if (!gotKeys.AsSpan().SequenceEqual(wantKeys))
                {
                    return $"row {r}: keys [{string.Join(',', gotKeys)}] differ from [{string.Join(',', wantKeys)}] (order matters)";
                }

                for (int j = 0; j < k; j++)
                {
                    double gv = m.StringKeys ? sm![r][m.StringKeysList[j]] : im![r][m.IntKeys[j]], wv = m.Values[(r * k) + j];
                    if (Math.Abs(gv - wv) > tol * Math.Max(mapScale, 1e-3))
                    {
                        return $"row {r} key {wantKeys[j]}: got {gv:R}, oracle {wv:R}";
                    }
                }
            }

            return null;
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
        Assert.True(cases.Count > 300);
        var failures = new List<string>();
        int deferred = 0, ran = 0;
        var deferredOperators = new SortedSet<string>(StringComparer.Ordinal);
        foreach (Case c in cases)
        {
            byte[][]? first = null;
            foreach (ArithmeticMode mode in new[] { ArithmeticMode.Fast, ArithmeticMode.Exact })
            {
                if (mode == ArithmeticMode.Exact && ExpectNotExact(c))
                {
                    continue;
                }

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
                                        failures.Add($"{c.Name} {mode} {path} x{threads} output {o}: {why}");
                                    }
                                }

                                // One set of bits across paths, modes and thread counts.
                                byte[][] bits = got.Select(TensorTestHelpers.BytesOf).ToArray();
                                if (first is null)
                                {
                                    first = bits;
                                    ran++;
                                }
                                else if (!first.Zip(bits).All(p => p.First.AsSpan().SequenceEqual(p.Second)))
                                {
                                    failures.Add($"{c.Name} {mode} {path} x{threads}: bits differ from the first run");
                                }
                            }
                            finally
                            {
                                DisposeAll(got);
                            }
                        }
                        catch (SessionException e) when (IsDeferred(e, c))
                        {
                            deferred++;
                            deferredOperators.UnionWith(e.Operators);
                            goto nextCase;
                        }
                        catch (Exception e)
                        {
                            failures.Add($"{c.Name} {mode} {path} x{threads}: {e.GetType().Name}: {e.Message}");
                        }
                    }
                }

            }

        nextCase:;
        }

        Assert.True(failures.Count == 0, $"{failures.Count} failures ({deferred} deferred for [{string.Join(", ", deferredOperators)}], {ran} ran):\n" + string.Join("\n", failures.Take(60)));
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
            catch (SessionException e) when (IsDeferred(e, c))
            {
                continue;
            }

            Assert.True(refused == ExpectNotExact(c), $"{c.Name}: exact mode {(refused ? "refuses" : "accepts")} it");
        }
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
        int deferredCases = 0;
        var deferredOps = new SortedSet<string>(StringComparer.Ordinal);
        foreach (Case c in Load())
        {
            // Rows of infinities and 1e30 are checked for equality in the main test; their absolute errors say nothing.
            if (c.Name.Contains("edge", StringComparison.Ordinal) || c.Name.Contains("large_values", StringComparison.Ordinal))
            {
                continue;
            }

            string[] p = c.Name.Split('_');
            string group = c.Name.StartsWith("skl_", StringComparison.Ordinal) || c.Name.StartsWith("core_skl_", StringComparison.Ordinal)
                ? (p[0] == "core" ? "core " : string.Empty) + string.Join('_', p.Skip(p[0] == "core" ? 2 : 1).TakeWhile(x => x is not ("bin" or "multi" or "1t" or "2t")))
                : (p.Length > 1 ? p[0] + "_" + p[1] : p[0]);
            Tensor[] got;
            try
            {
                got = RunOne(c, ArithmeticMode.Fast, KernelPath.Scalar, 1);
            }
            catch (SessionException e) when (IsDeferred(e, c))
            {
                deferredCases++;
                deferredOps.UnionWith(e.Operators);
                continue;
            }

            try
            {
                (int n, double abs, double scaled, int labels) = groups.GetValueOrDefault(group);
                for (int o = 0; o < got.Length; o++)
                {
                    Tens want = c.Outputs[o];
                    if (want.Strings is not null)
                    {
                        labels += Compare(want, got[o], 0) is null ? 0 : 1;
                        continue;
                    }

                    double[] g, w;
                    if (want.Maps is { } mw)
                    {
                        labels += Compare(want, got[o], 1e9) is null ? 0 : 1;
                        ReadOnlySpan<byte> b = got[o].Data<byte>();
                        MapLayout l = PackedStrings.ParseMaps(b);
                        g = PackedStrings.ReadValues(b, l).Select(v => (double)v).ToArray();
                        w = mw.Values;
                    }
                    else if (!TensorTestHelpers.IsFloat(want.Type))
                    {
                        labels += TensorTestHelpers.BytesOf(got[o]).AsSpan().SequenceEqual(want.Data) ? 0 : 1;
                        continue;
                    }
                    else
                    {
                        g = TensorTestHelpers.Doubles(want.Type, TensorTestHelpers.BytesOf(got[o]));
                        w = TensorTestHelpers.Doubles(want.Type, want.Data);
                    }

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

        sb.Append(System.Globalization.CultureInfo.InvariantCulture, $"\n{deferredCases} export(s) not run: other operators missing ({string.Join(", ", deferredOps)}).\n");
        File.WriteAllText(file, sb.ToString());
    }

    /// <summary>
    /// With ONEMODEL_ML_HASH set to a file name, writes one SHA-256 line per case: the hash of every output of the case run in exact mode
    /// (the cases exact mode refuses are marked) on the default kernel path with four threads. The files of different machines and
    /// instruction-set settings must be equal. Does nothing otherwise.
    /// </summary>
    [Fact]
    public void WritesTheOutputHashesWhenAsked()
    {
        string? file = Environment.GetEnvironmentVariable("ONEMODEL_ML_HASH");
        if (string.IsNullOrEmpty(file))
        {
            return;
        }

        var lines = new List<string>();
        foreach (Case c in Load())
        {
            if (ExpectNotExact(c))
            {
                lines.Add($"{c.Name} not exact");
                continue;
            }

            Tensor[] got;
            try
            {
                got = RunOne(c, ArithmeticMode.Exact, KernelPaths.Best(), 4);
            }
            catch (SessionException e) when (IsDeferred(e, c))
            {
                lines.Add($"{c.Name} deferred");
                continue;
            }

            try
            {
                using var sha = System.Security.Cryptography.IncrementalHash.CreateHash(System.Security.Cryptography.HashAlgorithmName.SHA256);
                foreach (Tensor t in got)
                {
                    sha.AppendData(TensorTestHelpers.BytesOf(t));
                }

                lines.Add($"{c.Name} {Convert.ToHexString(sha.GetHashAndReset())}");
            }
            finally
            {
                DisposeAll(got);
            }
        }

        File.WriteAllLines(file, lines);
    }

    /// <summary>Steady-state runs on caller-owned buffers allocate nothing, on one thread and on several, for all four operators.</summary>
    [Theory]
    [InlineData("lincls_F8_C5_ml1", 1)]
    [InlineData("lincls_F8_C5_ml1", 4)]
    [InlineData("linreg_F17_T3_ml1", 1)]
    [InlineData("svmcls_RBF_C4_prob_ml1", 1)]
    [InlineData("svmcls_RBF_C4_prob_ml1", 4)]
    [InlineData("svmcls_large_prob_ml1", 4)]
    [InlineData("svmreg_RBF_T60_F12_ml1", 1)]
    public void SteadyStateRunsAllocateNothing(string name, int threads)
    {
        Case c = Load().Single(x => x.Name == name);
        using Session s = Session.Load(c.Model, new ModelOptions { IntraOpThreads = threads });
        using Tensor input = TensorTestHelpers.Make(c.Input.Type, c.Input.Shape, c.Input.Data);
        Tensor[] outs = c.Outputs.Select(o => TensorTestHelpers.Make(o.Type, o.Shape, o.Data)).ToArray();
        string[] names = [s.Inputs[0].Name], wanted = s.Outputs.Select(o => o.Name).ToArray();
        Tensor[] ins = [input];
        for (int i = 0; i < 50; i++)
        {
            s.Run(names.AsSpan(), ins.AsSpan(), wanted.AsSpan(), outs.AsSpan());
        }

        long before = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 500; i++)
        {
            s.Run(names.AsSpan(), ins.AsSpan(), wanted.AsSpan(), outs.AsSpan());
        }

        Assert.Equal(0, GC.GetAllocatedBytesForCurrentThread() - before);
        DisposeAll(outs);
    }
}
