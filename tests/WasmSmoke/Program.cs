using System;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text.Json;
using OneModel.GoldenModels;
using RecursiveAI.OneModel;

// With arguments: the golden-hash runner (tools/GoldenModels), on the browser-wasm runtime.
if (args.Length > 0)
{
    return Golden.Run(args, Console.Out, Console.Error);
}

// The same call as the AOT smoke app, on the browser-wasm runtime.
ulong hash = OneModelInfo.SelfCheck();
Console.WriteLine(hash.ToString("x16", CultureInfo.InvariantCulture));
if (hash != 0x4242dc5249c33625UL)
{
    return 1;
}

// A string-label classifier with ZipMap (scikit-learn's default export): labels and the maps' probabilities against ONNX Runtime's.
using JsonDocument doc = JsonDocument.Parse(Open("rf_string_zipmap.json"));
float[] input = [.. doc.RootElement.GetProperty("input").EnumerateArray().Select(e => (float)e.GetDouble())];
string[] want = [.. doc.RootElement.GetProperty("labels").EnumerateArray().Select(e => e.GetString()!)];
string[] keys = [.. doc.RootElement.GetProperty("keys").EnumerateArray().Select(e => e.GetString()!)];
float[] probabilities = [.. doc.RootElement.GetProperty("probabilities").EnumerateArray().Select(e => (float)e.GetDouble())];
int[] shape = [.. doc.RootElement.GetProperty("shape").EnumerateArray().Select(e => e.GetInt32())];
using Model model = Model.Load(Open("rf_string_zipmap.onnx"));
string[] labels = model.RunStrings<float>(input, shape, model.Session.Outputs[0].Name);
var maps = model.RunStringMaps<float>(input, shape, model.Session.Outputs[1].Name);
double worst = 0;
for (int r = 0; r < maps.Count; r++)
{
    for (int k = 0; k < keys.Length; k++)
    {
        worst = Math.Max(worst, Math.Abs(maps[r][keys[k]] - probabilities[(r * keys.Length) + k]));
    }
}

Console.WriteLine($"string-label classifier with ZipMap: labels equal {labels.AsSpan().SequenceEqual(want)}, max probability difference {worst:E2}");
return labels.AsSpan().SequenceEqual(want) && worst <= 1e-5 ? 0 : 2;

Stream Open(string name) =>
    typeof(Golden).Assembly.GetManifestResourceStream(name) ?? throw new FileNotFoundException("embedded resource " + name);
