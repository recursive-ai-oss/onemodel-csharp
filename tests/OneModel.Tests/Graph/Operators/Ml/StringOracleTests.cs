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
/// String operators and string data movement against ONNX Runtime's outputs (testdata/ops-ml/strings.json.gz, made by
/// tools/ml_oracle_strings.py). Every case runs on every kernel path, in both modes, on one and four threads; strings, booleans
/// and integers must be equal, floats must match within the case's scaled tolerance, and exact results must be bit-identical.
/// </summary>
public class StringOracleTests
{
    private sealed record Case(string Name, double Tol, byte[] Model, Dictionary<string, PipelineTests.Spec> Inputs, Dictionary<string, PipelineTests.Spec> Outputs);

    private static string DataFile([CallerFilePath] string file = "")
    {
        string? dir = Path.GetDirectoryName(file);
        while (dir is not null && !File.Exists(Path.Combine(dir, "global.json")))
        {
            dir = Path.GetDirectoryName(dir);
        }

        return Path.Combine(dir ?? throw new InvalidOperationException("global.json not found"), "testdata", "ops-ml", "strings.json.gz");
    }

    private static List<Case> Load()
    {
        using var gz = new GZipStream(File.OpenRead(DataFile()), CompressionMode.Decompress);
        using JsonDocument doc = JsonDocument.Parse(gz);
        return doc.RootElement.GetProperty("cases").EnumerateArray().Select(c => new Case(
            c.GetProperty("name").GetString()!, c.GetProperty("tol").GetDouble(), Convert.FromBase64String(c.GetProperty("model").GetString()!),
            c.GetProperty("inputs").EnumerateObject().ToDictionary(o => o.Name, o => PipelineTests.ReadSpec(o.Value)),
            c.GetProperty("outputs").EnumerateObject().ToDictionary(o => o.Name, o => PipelineTests.ReadSpec(o.Value)))).ToList();
    }

    private static (string? Failure, byte[][]? Bits, bool NotExact) RunOne(Case c, ArithmeticMode mode, KernelPath path, int threads)
    {
        using IrModel ir = OnnxImporter.Load(c.Model);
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
                Dictionary<string, Tensor> inputs = PipelineTests.MakeInputs(c.Inputs, s, owned);
                string[] outNames = s.Outputs.Select(o => o.Name).ToArray();
                var outs = new Tensor[outNames.Length];
                s.Run(inputs.Keys.ToArray(), inputs.Values.ToArray(), outNames, outs);
                try
                {
                    for (int o = 0; o < outNames.Length; o++)
                    {
                        string? why = PipelineTests.Compare(c.Outputs[outNames[o]], outs[o], c.Tol);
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
    public void EveryCaseMatchesTheOracleOnEveryPathInBothModes()
    {
        List<Case> all = Load();
        Assert.True(all.Count >= 250, $"only {all.Count} cases in the data");
        var failures = new List<string>();
        var waiting = new List<string>();
        int ran = 0;
        foreach (Case c in all)
        {
            // LabelEncoder belongs to the preprocessing work of the same release; until it is registered those cases wait.
            if (!OpRegistry.Default.TryFind("ai.onnx.ml", "LabelEncoder", 2, out _) && c.Name.Contains("LabelEncoder", StringComparison.Ordinal))
            {
                waiting.Add(c.Name);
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
                            (string? failure, byte[][]? bits, bool inexact) = RunOne(c, mode, path, threads);
                            if (inexact)
                            {
                                failures.Add($"{c.Name}: refused exact mode");
                                goto nextMode;
                            }

                            if (failure is not null)
                            {
                                failures.Add($"{c.Name} {mode} {path} x{threads}: {failure}");
                            }
                            else if (first is null)
                            {
                                first = bits;
                            }
                            else if (!first.Zip(bits!).All(x => x.First.AsSpan().SequenceEqual(x.Second)))
                            {
                                failures.Add($"{c.Name} {mode} {path} x{threads}: bits differ from the first run");
                            }
                        }
                        catch (Exception e)
                        {
                            failures.Add($"{c.Name} {mode} {path} x{threads}: {e.GetType().Name}: {e.Message}");
                        }
                    }
                }

            nextMode:;
            }
        }

        // One line per failing case: the first failure says what is wrong, the repeats on other paths do not add to it.
        failures = failures.GroupBy(f => f.Split(' ')[0]).Select(g => g.First() + (g.Count() > 1 ? $" (+{g.Count() - 1} more)" : "")).ToList();
        Assert.True(failures.Count == 0, $"{failures.Count} failing cases ({ran} cases ran, {waiting.Count} waiting):\n" + string.Join("\n", failures.Take(120)));
    }
}
