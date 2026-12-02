using RecursiveAI.OneModel.Graph;
using RecursiveAI.OneModel.Tests.Graph;
using RecursiveAI.OneModel.Tensors;

namespace RecursiveAI.OneModel.Gpu.Tests;

/// <summary>
/// A tree classifier with string labels and ZipMap (what scikit-learn exports by default) has no GPU kernels: asking for the GPU
/// leaves every operator on the CPU, with the reason, and the results are the CPU's.
/// </summary>
public class TreeFallbackTests
{
    private static readonly string[] Labels = ["no", "yes"];

    private static byte[] Model()
    {
        (string, object)[] attributes =
        [
            ("nodes_treeids", new long[] { 0, 0, 0 }), ("nodes_nodeids", new long[] { 0, 1, 2 }), ("nodes_featureids", new long[] { 0, 0, 0 }),
            ("nodes_modes", new[] { "BRANCH_LEQ", "LEAF", "LEAF" }), ("nodes_values", new[] { 0.5f, 0f, 0f }),
            ("nodes_truenodeids", new long[] { 1, 0, 0 }), ("nodes_falsenodeids", new long[] { 2, 0, 0 }),
            ("class_treeids", new long[] { 0, 0 }), ("class_nodeids", new long[] { 1, 2 }), ("class_ids", new long[] { 0, 0 }),
            ("class_weights", new[] { 0.25f, 0.75f }), ("classlabels_strings", Labels),
        ];
        return new ModelBuilder().ExtraOpset("ai.onnx.ml", 1).Input("X", 1, "N", 2).Output("Y", 8, "N").SequenceOfMapsOutput("Z", 8)
            .DomainNode("ai.onnx.ml", "TreeEnsembleClassifier", ["X"], ["label", "scores"], attributes)
            .Node("Identity", ["label"], ["Y"])
            .DomainNode("ai.onnx.ml", "ZipMap", ["scores"], ["Z"], ("classlabels_strings", Labels)).Build();
    }

    [Fact]
    public void TheGpuOptionFallsBackToTheCpuForStringsAndMaps()
    {
        GpuTestHost.Require();
        float[] x = [0f, 0f, 1f, 0f, 0.25f, 3f];
        using Tensor input = Tensor.FromSpan<float>(x, Shape.Create(3, 2));
        var feed = new Dictionary<string, Tensor> { ["X"] = input };

        using Session cpu = GpuTestHost.Load(Model(), GpuTestHost.Cpu());
        using Session gpu = GpuTestHost.Load(Model(), GpuTestHost.Gpu());
        using SessionOutputs want = cpu.Run(feed), got = gpu.Run(feed);
        Assert.Equal(["no", "yes", "no"], ModelValues.ReadStrings(got["Y"]));
        Assert.True(want["Y"].Data<byte>().SequenceEqual(got["Y"].Data<byte>()));
        Assert.True(want["Z"].Data<byte>().SequenceEqual(got["Z"].Data<byte>()));
        Assert.Equal(0.75f, ModelValues.ReadStringMaps(got["Z"])[0]["no"]);

        SessionDiagnostics d = gpu.GetDiagnostics(feed);
        Assert.Equal(0, d.NodesOnDevice);
        Assert.All(d.Nodes, n => Assert.NotNull(n.FallbackReason));

        // RequireGpu turns the fallback into an error that names the operators.
        SessionException e = Assert.Throws<SessionException>(() => GpuTestHost.Load(Model(), GpuTestHost.Gpu(require: true)));
        Assert.Equal(SessionErrorKind.DeviceUnsupported, e.Kind);
        Assert.Contains("TreeEnsembleClassifier", e.Message, StringComparison.Ordinal);
    }
}
