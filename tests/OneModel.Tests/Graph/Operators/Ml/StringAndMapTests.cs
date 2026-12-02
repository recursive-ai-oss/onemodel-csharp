using RecursiveAI.OneModel.Format;
using RecursiveAI.OneModel.Graph;
using RecursiveAI.OneModel.Onnx;
using RecursiveAI.OneModel.Tensors;

namespace RecursiveAI.OneModel.Tests.Graph.Operators.Ml;

/// <summary>
/// String tensors and sequences of maps: a classifier with string class labels, ZipMap, strings through Identity and as initializers,
/// the model format, and hostile bytes for the readers. The exporter-made models (default options) are in MlOracleTests.
/// </summary>
public class StringAndMapTests
{
    private const string Ml = "ai.onnx.ml";

    private static readonly string[] NoYes = ["no", "yes"], AB = ["a", "b"];
    private static readonly long[] OneTwo = [1, 2];
    private static readonly float[] OneTwoFloats = [1f, 2f];

    // A one-tree two-class classifier in the binary form: node 0 tests feature 0 against 0.5; the leaves vote 0.25 and 0.75 for class 0.
    private static (string Name, object Value)[] ClassifierAttributes((string, object) labels) =>
    [
        ("nodes_treeids", new long[] { 0, 0, 0 }), ("nodes_nodeids", new long[] { 0, 1, 2 }), ("nodes_featureids", new long[] { 0, 0, 0 }),
        ("nodes_modes", new[] { "BRANCH_LEQ", "LEAF", "LEAF" }), ("nodes_values", new[] { 0.5f, 0f, 0f }),
        ("nodes_truenodeids", new long[] { 1, 0, 0 }), ("nodes_falsenodeids", new long[] { 2, 0, 0 }),
        ("class_treeids", new long[] { 0, 0 }), ("class_nodeids", new long[] { 1, 2 }), ("class_ids", new long[] { 0, 0 }),
        ("class_weights", new[] { 0.25f, 0.75f }), labels,
    ];

    private static byte[] Classifier(object labels, bool zipMap, string key = "classlabels_strings")
    {
        var b = new ModelBuilder().ExtraOpset(Ml, 1).Input("X", 1, "N", 2);
        b.DomainNode(Ml, "TreeEnsembleClassifier", ["X"], zipMap ? ["label", "scores"] : ["Y", "Z"], ClassifierAttributes((key, labels)));
        if (zipMap)
        {
            b.Node("Identity", ["label"], ["Y"]);
            b.DomainNode(Ml, "ZipMap", ["scores"], ["Z"], (key, labels));
            b.Output("Y", key == "classlabels_strings" ? 8 : 7, "N").SequenceOfMapsOutput("Z", key == "classlabels_strings" ? 8 : 7);
        }
        else
        {
            b.Output("Y", key == "classlabels_strings" ? 8 : 7, "N").Output("Z", 1, "N", 2);
        }

        return b.Build();
    }

    private static SessionOutputs Run(Session s, params float[] x)
    {
        using Tensor input = Tensor.FromSpan<float>(x, Shape.Create(x.Length / 2, 2));
        return s.Run(new Dictionary<string, Tensor> { ["X"] = input });
    }

    [Fact]
    public void StringLabelsComeBackAsAStringTensor()
    {
        using Session s = Session.Load(Classifier(NoYes, zipMap: false));
        Assert.Equal(TensorInfoKind.StringTensor, s.Outputs[0].Kind);
        using SessionOutputs o = Run(s, 0f, 0f, 1f, 0f, 0.5f, 0f);
        Assert.Equal(["no", "yes", "no"], ModelValues.ReadStrings(o["Y"], out Shape shape));
        Assert.Equal(Shape.Create(3), shape);
        Assert.Equal([0.75f, 0.25f, 0.25f, 0.75f, 0.75f, 0.25f], o["Z"].Data<float>().ToArray());
    }

    [Fact]
    public void ZipMapMakesOneMapPerRowWithTheModelsKeyOrder()
    {
        using Session s = Session.Load(Classifier(NoYes, zipMap: true));
        Assert.Equal(TensorInfoKind.SequenceOfMaps, s.Outputs[1].Kind);
        using SessionOutputs o = Run(s, 0f, 0f, 1f, 0f);
        Assert.Equal(["no", "yes"], ModelValues.ReadStrings(o["Y"]));
        IReadOnlyList<IReadOnlyDictionary<string, float>> maps = ModelValues.ReadStringMaps(o["Z"]);
        Assert.Equal(2, maps.Count);
        Assert.Equal(["no", "yes"], maps[0].Keys);
        Assert.Equal(0.75f, maps[0]["no"]);
        Assert.Equal(0.25f, maps[0]["yes"]);
        Assert.Equal(0.25f, maps[1]["no"]);
        Assert.False(maps[0].ContainsKey("maybe"));
        Assert.Throws<KeyNotFoundException>(() => maps[0]["maybe"]);
        Assert.Throws<ArgumentException>(() => ModelValues.ReadInt64Maps(o["Z"]));
    }

    [Fact]
    public void ZipMapWithIntegerKeys()
    {
        using Session s = Session.Load(Classifier(new long[] { 7, -3 }, zipMap: true, key: "classlabels_int64s"));
        using SessionOutputs o = Run(s, 0f, 0f);
        IReadOnlyList<IReadOnlyDictionary<long, float>> maps = ModelValues.ReadInt64Maps(o["Z"]);
        Assert.Equal([7L, -3L], maps[0].Keys);
        Assert.Equal([0.75f, 0.25f], maps[0].Values);
        Assert.Equal(new KeyValuePair<long, float>(-3, 0.25f), maps[0].Last());
        Assert.Throws<ArgumentException>(() => ModelValues.ReadStringMaps(o["Z"]));
    }

    [Fact]
    public void StringsAndMapsThroughTheHappyPath()
    {
        using Model m = Model.Load(new MemoryStream(Classifier(NoYes, zipMap: true)));
        float[] x = [0f, 0f, 1f, 0f];
        Assert.Equal(["no", "yes"], m.RunStrings<float>(x, [], "Y"));
        Assert.Equal(0.75f, m.RunStringMaps<float>(x, [], "Z")[0]["no"]);
        SessionException e = Assert.Throws<SessionException>(() => m.RunInt64Maps<float>(x, [], "Z"));
        Assert.Contains("string keys", e.Message, StringComparison.Ordinal);
        e = Assert.Throws<SessionException>(() => m.Run<float, float>(x, [], "Z"));
        Assert.Contains("RunInt64Maps or RunStringMaps", e.Message, StringComparison.Ordinal);
        e = Assert.Throws<SessionException>(() => m.RunStrings<float>(x, [], "Z"));
        Assert.Contains("SequenceOfMaps", e.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void ExactAndFastGiveTheSameBytesAndThreadCountsDoNotMatter()
    {
        byte[] model = Classifier(NoYes, zipMap: true);
        float[] x = new float[2 * 100];
        for (int i = 0; i < x.Length; i++)
        {
            x[i] = (((i * 37) % 11) - 5) / 4f;
        }

        byte[][]? first = null;
        foreach (ArithmeticMode mode in new[] { ArithmeticMode.Fast, ArithmeticMode.Exact })
        {
            foreach (int threads in new[] { 1, 3 })
            {
                using Session s = Session.Load(model, new ModelOptions { Mode = mode, IntraOpThreads = threads });
                using SessionOutputs o = Run(s, x);
                byte[][] bits = [o["Y"].Data<byte>().ToArray(), o["Z"].Data<byte>().ToArray()];
                first ??= bits;
                Assert.True(first[0].AsSpan().SequenceEqual(bits[0]) && first[1].AsSpan().SequenceEqual(bits[1]), $"{mode} x{threads}");
            }
        }
    }

    [Fact]
    public void TheOurFormatCarriesStringLabelsAndMaps()
    {
        byte[] onnx = Classifier(NoYes, zipMap: true);
        using var saved = new MemoryStream();
        using (IrModel ir = OnnxImporter.Load(onnx))
        {
            ModelFormat.Save(ir, saved);
        }

        float[] x = [0f, 0f, 1f, 0f, 0.5f, 3f];
        using Session a = Session.Load(onnx), b = Session.Load(saved.ToArray());
        using SessionOutputs oa = Run(a, x), ob = Run(b, x);
        foreach (string name in new[] { "Y", "Z" })
        {
            Assert.True(oa[name].Data<byte>().SequenceEqual(ob[name].Data<byte>()), name);
        }
    }

    [Fact]
    public void StringsFlowThroughIdentityAsInputsAndInitializers()
    {
        byte[] model = new ModelBuilder().Input("S", 8, "N").Output("T", 8, "N").Output("K", 8, 2)
            .StringInitializer("Konst", ["alpha", "b\u00e9ta"], 2).Node("Identity", ["S"], ["T"]).Node("Identity", ["Konst"], ["K"]).Build();
        using Session s = Session.Load(model);
        Assert.Equal(TensorInfoKind.StringTensor, s.Inputs[0].Kind);
        using Tensor input = ModelValues.Strings(["one", "", "three"]);
        using SessionOutputs o = s.Run(new Dictionary<string, Tensor> { ["S"] = input });
        Assert.Equal(["one", "", "three"], ModelValues.ReadStrings(o["T"]));
        Assert.Equal(["alpha", "b\u00e9ta"], ModelValues.ReadStrings(o["K"], out Shape shape));
        Assert.Equal(Shape.Create(2), shape);
    }

    [Fact]
    public void StringTensorsKeepTheirShapeAndEmptyOnesWork()
    {
        using Tensor t = ModelValues.Strings(["a", "bb", "ccc", "", "e", "f"], [2, 3]);
        Assert.True(ModelValues.IsStrings(t));
        Assert.False(ModelValues.IsMaps(t));
        Assert.Equal(["a", "bb", "ccc", "", "e", "f"], ModelValues.ReadStrings(t, out Shape shape));
        Assert.Equal(Shape.Create(2, 3), shape);
        using Tensor none = ModelValues.Strings([]);
        Assert.Empty(ModelValues.ReadStrings(none));
        Assert.Throws<ArgumentException>(() => ModelValues.Strings(["a", "b"], [3]));
        Assert.Throws<ArgumentException>(() => ModelValues.Strings([null!]));
    }

    [Fact]
    public void EmptyBatchesGiveEmptyStringsAndMaps()
    {
        using Session s = Session.Load(Classifier(NoYes, zipMap: true));
        using Tensor input = Tensor.FromSpan<float>([], Shape.Create(0, 2));
        using SessionOutputs o = s.Run(new Dictionary<string, Tensor> { ["X"] = input });
        Assert.Empty(ModelValues.ReadStrings(o["Y"]));
        Assert.Empty(ModelValues.ReadStringMaps(o["Z"]));
    }

    [Fact]
    public void OperatorsThatCannotReadStringsRefuseThemAtCreation()
    {
        // a string input meeting a numeric operator
        byte[] onInput = new ModelBuilder().Input("S", 8, "N").Output("Y", 6, "N").Node("Cast", ["S"], ["Y"], ("to", 6L)).Build();
        SessionException e = Refused(() => Session.Load(onInput));
        Assert.Equal(SessionErrorKind.UnsupportedOperator, e.Kind);
        Assert.Contains("Cast", e.Operators);

        // the string labels of a classifier, one step along
        var b = new ModelBuilder().ExtraOpset(Ml, 1).Input("X", 1, "N", 2).Output("Y", 7, "N").Output("Z", 1, "N", 2);
        byte[] onLabels = b.DomainNode(Ml, "TreeEnsembleClassifier", ["X"], ["L", "Z"], ClassifierAttributes(("classlabels_strings", NoYes)))
            .Node("Identity", ["L"], ["M"]).Node("Cast", ["M"], ["Y"], ("to", 7L)).Build();
        e = Refused(() => Session.Load(onLabels));
        Assert.Contains("cannot take strings", e.Message, StringComparison.Ordinal);

        // the numeric scores of the same node are not text
        byte[] onScores = new ModelBuilder().ExtraOpset(Ml, 1).Input("X", 1, "N", 2).Output("Y", 1, "N", 2)
            .DomainNode(Ml, "TreeEnsembleClassifier", ["X"], ["L", "Z"], ClassifierAttributes(("classlabels_strings", NoYes)))
            .Node("Abs", ["Z"], ["Y"]).Build();
        using Session s = Session.Load(onScores);
        using SessionOutputs o = Run(s, 0f, 0f);
        Assert.Equal([0.75f, 0.25f], o["Y"].Data<float>().ToArray());
    }

    // ---- hostile models ---------------------------------------------------------------------------------------------------

    private static SessionException Refused(Func<Session> create)
    {
        SessionException e = Assert.Throws<SessionException>(() => create().Dispose());
        return e;
    }

    [Fact]
    public void ClassifierLabelAttributesAreChecked()
    {
        var both = new ModelBuilder().ExtraOpset(Ml, 1).Input("X", 1, "N", 2).Output("Y", 7, "N").Output("Z", 1, "N", 2)
            .DomainNode(Ml, "TreeEnsembleClassifier", ["X"], ["Y", "Z"],
                [.. ClassifierAttributes(("classlabels_strings", AB)), ("classlabels_int64s", OneTwo)]).Build();
        Assert.Contains("both", Refused(() => Session.Load(both)).Message, StringComparison.Ordinal);

        byte[] none = Classifier(Array.Empty<string>(), zipMap: false);
        Assert.Contains("classlabels_strings has 0 entries", Refused(() => Session.Load(none)).Message, StringComparison.Ordinal);

        var wrongType = new ModelBuilder().ExtraOpset(Ml, 1).Input("X", 1, "N", 2).Output("Y", 8, "N").Output("Z", 1, "N", 2)
            .DomainNode(Ml, "TreeEnsembleClassifier", ["X"], ["Y", "Z"], ClassifierAttributes(("classlabels_strings", new long[] { 1, 2 }))).Build();
        Assert.Contains("classlabels_strings", Refused(() => Session.Load(wrongType)).Message, StringComparison.Ordinal);
    }

    [Fact]
    public void ZipMapAttributesAreChecked()
    {
        byte[] Zip(params (string, object)[] attributes) => new ModelBuilder().ExtraOpset(Ml, 1).Input("S", 1, "N", 2)
            .SequenceOfMapsOutput("Z", 7).DomainNode(Ml, "ZipMap", ["S"], ["Z"], attributes).Build();

        Assert.Contains("required", Refused(() => Session.Load(Zip())).Message, StringComparison.Ordinal);
        Assert.Contains("both", Refused(() => Session.Load(Zip(("classlabels_int64s", OneTwo), ("classlabels_strings", AB)))).Message, StringComparison.Ordinal);
        Assert.Contains("between 1 and", Refused(() => Session.Load(Zip(("classlabels_int64s", Array.Empty<long>())))).Message, StringComparison.Ordinal);
        Assert.Contains("classlabels_int64s", Refused(() => Session.Load(Zip(("classlabels_int64s", OneTwoFloats)))).Message, StringComparison.Ordinal);
    }

    [Fact]
    public void ZipMapWithTheWrongNumberOfLabelsOrAnotherInputTypeFailsTyped()
    {
        byte[] model = new ModelBuilder().ExtraOpset(Ml, 1).Input("S", 1, "N", 3).SequenceOfMapsOutput("Z", 7)
            .DomainNode(Ml, "ZipMap", ["S"], ["Z"], ("classlabels_int64s", OneTwo)).Build();
        using Session s = Session.Load(model);
        using Tensor wrong = Tensor.FromSpan<float>(new float[6], Shape.Create(2, 3));
        SessionException e = Assert.Throws<SessionException>(() => s.Run(new Dictionary<string, Tensor> { ["S"] = wrong }));
        Assert.Contains("2 class labels but the input", e.Message, StringComparison.Ordinal);

        byte[] doubles = new ModelBuilder().ExtraOpset(Ml, 1).Input("S", 11, "N", 2).SequenceOfMapsOutput("Z", 7)
            .DomainNode(Ml, "ZipMap", ["S"], ["Z"], ("classlabels_int64s", OneTwo)).Build();
        using Session d = Session.Load(doubles);
        using Tensor dt = Tensor.FromSpan<double>(new double[4], Shape.Create(2, 2));
        SessionException e2 = Assert.Throws<SessionException>(() => d.Run(new Dictionary<string, Tensor> { ["S"] = dt }));
        Assert.Contains("float32", e2.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void AStringClassifierRefusesAnInputThatIsTooNarrowOrTheWrongType()
    {
        byte[] model = new ModelBuilder().ExtraOpset(Ml, 1).Input("X", 1, "N", "F").Output("Y", 8, "N").Output("Z", 1, "N", 2)
            .DomainNode(Ml, "TreeEnsembleClassifier", ["X"], ["Y", "Z"], ClassifierAttributes(("classlabels_strings", NoYes))).Build();
        using Session s = Session.Load(model);
        using Tensor narrow = Tensor.FromSpan<float>([], Shape.Create(3, 0));
        SessionException e = Assert.Throws<SessionException>(() => s.Run(new Dictionary<string, Tensor> { ["X"] = narrow }));
        Assert.Contains("only 0 features", e.Message, StringComparison.Ordinal);

        // An input the session accepts by its declared type but the trees cannot read.
        byte[] bytesIn = new ModelBuilder().ExtraOpset(Ml, 1).Input("X", 2, "N", 2).Output("Y", 8, "N").Output("Z", 1, "N", 2)
            .DomainNode(Ml, "TreeEnsembleClassifier", ["X"], ["Y", "Z"], ClassifierAttributes(("classlabels_strings", NoYes))).Build();
        using Session u = Session.Load(bytesIn);
        using Tensor wrongType = Tensor.FromSpan<byte>(new byte[6], Shape.Create(3, 2));
        e = Assert.Throws<SessionException>(() => u.Run(new Dictionary<string, Tensor> { ["X"] = wrongType }));
        Assert.Contains("float32, float64, int32 or int64", e.Message, StringComparison.Ordinal);
    }

    // ---- hostile bytes handed to the readers ------------------------------------------------------------------------------

    private static Tensor Bytes(params byte[] b) => Tensor.FromSpan<byte>(b, Shape.Create(b.Length));

    private static byte[] Header(byte kind, params byte[] rest) => [(byte)'O', (byte)'M', (byte)'V', (byte)'1', kind, .. rest];

    [Fact]
    public void ReadersRefuseTruncatedAndInconsistentStringBytes()
    {
        // rank 1, extent 2, lengths 1 and 1, one byte of data (needs two)
        using Tensor shortData = Bytes(Header(4, 1, 2, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, (byte)'a'));
        Assert.Throws<FormatException>(() => ModelValues.ReadStrings(shortData));
        // a length that claims 2 GiB - 1
        using Tensor huge = Bytes(Header(4, 1, 1, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0x7F));
        Assert.Throws<FormatException>(() => ModelValues.ReadStrings(huge));
        // a negative length
        using Tensor negative = Bytes(Header(4, 1, 1, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0xFF));
        Assert.Throws<FormatException>(() => ModelValues.ReadStrings(negative));
        // an extent whose lengths cannot be there
        using Tensor wide = Bytes(Header(4, 1, 0xFF, 0xFF, 0xFF, 0x7F));
        Assert.Throws<FormatException>(() => ModelValues.ReadStrings(wide));
        // rank 9, a negative extent, bytes after the last string, cut-off header
        using Tensor rank = Bytes(Header(4, 9, 0, 0, 0, 0));
        Assert.Throws<FormatException>(() => ModelValues.ReadStrings(rank));
        using Tensor negExtent = Bytes(Header(4, 1, 0xFF, 0xFF, 0xFF, 0xFF));
        Assert.Throws<FormatException>(() => ModelValues.ReadStrings(negExtent));
        using Tensor extra = Bytes(Header(4, 1, 1, 0, 0, 0, 1, 0, 0, 0, (byte)'a', (byte)'b'));
        Assert.Throws<FormatException>(() => ModelValues.ReadStrings(extra));
        using Tensor cut = Bytes(Header(4, 1));
        Assert.Throws<FormatException>(() => ModelValues.ReadStrings(cut));
        // not packed at all
        using Tensor plain = Bytes(1, 2, 3);
        Assert.Throws<ArgumentException>(() => ModelValues.ReadStrings(plain));
        Assert.Throws<ArgumentException>(() => ModelValues.ReadStrings(default));
        // a good one for contrast
        using Tensor good = Bytes(Header(4, 1, 1, 0, 0, 0, 1, 0, 0, 0, (byte)'a'));
        Assert.Equal(["a"], ModelValues.ReadStrings(good));
    }

    [Fact]
    public void ReadersRefuseTruncatedAndInconsistentMapBytes()
    {
        // int64 keys, 1 row, 1 key: key (8 bytes) and one value (4)
        byte[] key7 = [7, 0, 0, 0, 0, 0, 0, 0], one = [0, 0, 0x80, 0x3F];
        using Tensor good = Bytes(Header(5, [7, 1, 0, 0, 0, 1, 0, 0, 0, .. key7, .. one]));
        Assert.Equal(1f, ModelValues.ReadInt64Maps(good)[0][7]);
        using Tensor noValue = Bytes(Header(5, [7, 1, 0, 0, 0, 1, 0, 0, 0, .. key7]));
        Assert.Throws<FormatException>(() => ModelValues.ReadInt64Maps(noValue));
        using Tensor hugeRows = Bytes(Header(5, [7, 0xFF, 0xFF, 0xFF, 0x7F, 0xFF, 0xFF, 0xFF, 0x7F]));
        Assert.Throws<FormatException>(() => ModelValues.ReadInt64Maps(hugeRows));
        using Tensor negative = Bytes(Header(5, [7, 0xFF, 0xFF, 0xFF, 0xFF, 1, 0, 0, 0]));
        Assert.Throws<FormatException>(() => ModelValues.ReadInt64Maps(negative));
        using Tensor badKeyType = Bytes(Header(5, [3, 0, 0, 0, 0, 0, 0, 0, 0]));
        Assert.Throws<FormatException>(() => ModelValues.ReadInt64Maps(badKeyType));
        // string keys: a key length past the end, and a length that cannot be there
        using Tensor pastEnd = Bytes(Header(5, [8, 0, 0, 0, 0, 1, 0, 0, 0, 5, 0, 0, 0, (byte)'a']));
        Assert.Throws<FormatException>(() => ModelValues.ReadStringMaps(pastEnd));
        using Tensor manyKeys = Bytes(Header(5, [8, 1, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0x7F]));
        Assert.Throws<FormatException>(() => ModelValues.ReadStringMaps(manyKeys));
        // many rows of no keys would need no value bytes (found by fuzzing: it asked for 2^28 maps)
        using Tensor noKeys = Bytes(Header(5, [8, 1, 0, 0, 0x10, 0, 0, 0, 0]));
        Assert.Throws<FormatException>(() => ModelValues.ReadStringMaps(noKeys));
        // a string tensor is not a map sequence and the reverse
        using Tensor strings = ModelValues.Strings(["a"]);
        Assert.Throws<ArgumentException>(() => ModelValues.ReadInt64Maps(strings));
        Assert.Throws<ArgumentException>(() => ModelValues.ReadStrings(good));
        // the sequence functions say what they got
        Assert.Throws<ArgumentException>(() => PackedValue.Items(strings));
    }
}
