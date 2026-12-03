using System.Runtime.InteropServices;
using RecursiveAI.OneModel.Graph;
using RecursiveAI.OneModel.Graph.Runtime;
using RecursiveAI.OneModel.Onnx;
using RecursiveAI.OneModel.Tensors;

namespace RecursiveAI.OneModel.Tests.Graph.Operators.Ml;

/// <summary>
/// The ai.onnx.ml preprocessing and encoder operators where ONNX Runtime cannot be the oracle (types it does not implement, behaviour
/// the specification fixes and it does not, string-valued maps its Python API cannot take), the hostile-attribute and hostile-input
/// cases, string and map plumbing, and the allocation check. The oracle cases are in <see cref="PreprocessOracleTests"/>.
/// </summary>
public class PreprocessEdgeTests
{
    private const string Ml = "ai.onnx.ml";
    private const int Float = 1, Int16 = 5, Int32 = 6, Int64 = 7, Str = 8, Double = 11;

    private static readonly int[] Shape34 = [3, 4];

    private static readonly long[][] BadIndices = [[4], [-1], [0, 9], []];

    private static long[] Ls(params long[] v) => v;

    private static float[] Fs(params float[] v) => v;

    private static string[] Ss(params string[] v) => v;

    private static byte[] Bytes<T>(params T[] v)
        where T : unmanaged => MemoryMarshal.AsBytes(v.AsSpan()).ToArray();

    // One node of an ai.onnx.ml operator with one input of rank `rank` and one output.
    private static byte[] One(string op, int opset, int inType, int outType, int rank, params (string, object)[] attrs)
    {
        object[] dims = Enumerable.Range(0, rank).Select(i => (object)("d" + i)).ToArray();
        return new ModelBuilder().ExtraOpset(Ml, opset).Input("X", inType, dims).Output("Y", outType, "o0", "o1")
            .DomainNode(Ml, op, ["X"], ["Y"], attrs).Build();
    }

    private static SessionOutputs Go(byte[] model, ArithmeticMode mode, params Tensor[] inputs)
    {
        using Session s = Session.Load(model, new ModelOptions { Mode = mode });
        var d = new Dictionary<string, Tensor>();
        for (int i = 0; i < inputs.Length; i++)
        {
            d[s.Inputs[i].Name] = inputs[i];
        }

        return s.Run(d);
    }

    private static T[] Read<T>(Tensor t)
        where T : unmanaged => t.Data<T>().ToArray();

    private static Tensor F(float[] v, params int[] shape) => Tensor.FromSpan<float>(v, Shape.Create(shape));

    private static Tensor L(long[] v, params int[] shape) => Tensor.FromSpan<long>(v, Shape.Create(shape));

    public static TheoryData<ArithmeticMode> Modes => new() { ArithmeticMode.Fast, ArithmeticMode.Exact };

    // ---- numeric preprocessing: the types ONNX Runtime does not implement -----------------------------------------------------

    [Theory]
    [MemberData(nameof(Modes))]
    public void BinarizerTakesEveryNumericTypeAndNaNIsNotGreater(ArithmeticMode mode)
    {
        using Tensor xd = Tensor.FromSpan<double>([1.0, 2.0, 3.0, double.NaN, 2.5000000001], Shape.Create(1, 5));
        using (SessionOutputs o = Go(One("Binarizer", 1, Double, Double, 2, ("threshold", 2.5f)), mode, xd))
        {
            Assert.Equal([0.0, 0.0, 1.0, 0.0, 1.0], Read<double>(o["Y"]));
        }

        using Tensor xl = L([1, 2, 3, 4], 1, 4);
        using (SessionOutputs o = Go(One("Binarizer", 1, Int64, Int64, 2, ("threshold", 2.5f)), mode, xl))
        {
            Assert.Equal([0L, 0, 1, 1], Read<long>(o["Y"]));
        }

        using Tensor xi = Tensor.FromSpan<int>([1, 2, 3, 4], Shape.Create(1, 4));
        using (SessionOutputs o = Go(One("Binarizer", 1, Int32, Int32, 2, ("threshold", 2.5f)), mode, xi))
        {
            Assert.Equal([0, 0, 1, 1], Read<int>(o["Y"]));
        }

        using Tensor xf = F([float.NaN, float.PositiveInfinity, float.NegativeInfinity], 1, 3);
        using SessionOutputs of = Go(One("Binarizer", 1, Float, Float, 2), mode, xf);
        Assert.Equal([0f, 1f, 0f], Read<float>(of["Y"]));
    }

    [Theory]
    [MemberData(nameof(Modes))]
    public void ImputerTakesDoubleAndInt32(ArithmeticMode mode)
    {
        using Tensor xd = Tensor.FromSpan<double>([1.0, double.NaN, 3.0, double.NaN], Shape.Create(2, 2));
        using (SessionOutputs o = Go(One("Imputer", 1, Double, Double, 2, ("imputed_value_floats", Fs(7f, 8f)), ("replaced_value_float", float.NaN)), mode, xd))
        {
            Assert.Equal([1.0, 8.0, 3.0, 8.0], Read<double>(o["Y"]));
        }

        using Tensor xi = Tensor.FromSpan<int>([1, -1, -1, 4], Shape.Create(2, 2));
        using SessionOutputs oi = Go(One("Imputer", 1, Int32, Int32, 2, ("imputed_value_int64s", Ls(9)), ("replaced_value_int64", -1L)), mode, xi);
        Assert.Equal([1, 9, 9, 4], Read<int>(oi["Y"]));
    }

    [Fact]
    public void ImputerChecksTheImputedValuesAgainstTheInput()
    {
        using Tensor xi = Tensor.FromSpan<int>([1, 2], Shape.Create(1, 2));
        byte[] big = One("Imputer", 1, Int32, Int32, 2, ("imputed_value_int64s", Ls(1L << 40)));
        SessionException e = Assert.Throws<SessionException>(() => Go(big, ArithmeticMode.Fast, xi).Dispose());
        Assert.Contains("int32", e.Message, StringComparison.Ordinal);

        using Tensor xf = F([1f, 2f], 1, 2);
        byte[] wrongKind = One("Imputer", 1, Float, Float, 2, ("imputed_value_int64s", Ls(1)));
        Assert.Throws<SessionException>(() => Go(wrongKind, ArithmeticMode.Fast, xf).Dispose());

        byte[] wrongCount = One("Imputer", 1, Float, Float, 2, ("imputed_value_floats", Fs(1f, 2f, 3f)));
        e = Assert.Throws<SessionException>(() => Go(wrongCount, ArithmeticMode.Fast, xf).Dispose());
        Assert.Contains("3 imputed values", e.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void NormalizerRejectsRankThreeAndScalerChecksTheFeatureCount()
    {
        using Tensor x3 = F(new float[12], 2, 2, 3);
        Assert.Throws<SessionException>(() => Go(One("Normalizer", 1, Float, Float, 3, ("norm", "L2")), ArithmeticMode.Fast, x3).Dispose());
        using Tensor x2 = F(new float[6], 2, 3);
        byte[] twoOfThree = One("Scaler", 1, Float, Float, 2, ("offset", Fs(1f, 2f)), ("scale", Fs(1f, 2f)));
        SessionException e = Assert.Throws<SessionException>(() => Go(twoOfThree, ArithmeticMode.Fast, x2).Dispose());
        Assert.Contains("3 features", e.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void FeatureVectorizerChecksTypesAndRows()
    {
        byte[] model = new ModelBuilder().ExtraOpset(Ml, 1).Input("a", Float, "N", 2).Input("b", Int64, "N", 2).Output("Y", Float, "N", 4)
            .DomainNode(Ml, "FeatureVectorizer", ["a", "b"], ["Y"], ("inputdimensions", Ls(2, 2))).Build();
        using Tensor a = F(new float[4], 2, 2);
        using Tensor b = L(new long[4], 2, 2);
        SessionException e = Assert.Throws<SessionException>(() => Go(model, ArithmeticMode.Fast, a, b).Dispose());
        Assert.Contains("element type", e.Message, StringComparison.Ordinal);

        byte[] rows = new ModelBuilder().ExtraOpset(Ml, 1).Input("a", Float, "N", 2).Input("b", Float, "M", 2).Output("Y", Float, "N", 4)
            .DomainNode(Ml, "FeatureVectorizer", ["a", "b"], ["Y"], ("inputdimensions", Ls(2, 2))).Build();
        using Tensor b3 = F(new float[6], 3, 2);
        Assert.Throws<SessionException>(() => Go(rows, ArithmeticMode.Fast, a, b3).Dispose());
    }

    // ---- hostile attributes: typed errors when the session is created ---------------------------------------------------------

    public static IEnumerable<object[]> BadAttributes()
    {
        object[] Case(string name, byte[] m) => [name, m];
        yield return Case("Scaler without values", One("Scaler", 1, Float, Float, 2));
        yield return Case("Scaler lengths", One("Scaler", 1, Float, Float, 2, ("offset", Fs(1f)), ("scale", Fs(1f, 2f))));
        yield return Case("Normalizer name", One("Normalizer", 1, Float, Float, 2, ("norm", "L3")));
        yield return Case("Imputer both", One("Imputer", 1, Float, Float, 2, ("imputed_value_floats", Fs(1f)), ("imputed_value_int64s", Ls(1))));
        yield return Case("Imputer none", One("Imputer", 1, Float, Float, 2));
        yield return Case("FeatureVectorizer no dims", One("FeatureVectorizer", 1, Float, Float, 2));
        yield return Case("FeatureVectorizer count", One("FeatureVectorizer", 1, Float, Float, 2, ("inputdimensions", Ls(1, 2))));
        yield return Case("FeatureVectorizer negative", One("FeatureVectorizer", 1, Float, Float, 2, ("inputdimensions", Ls(-1))));
        yield return Case("FeatureVectorizer huge", One("FeatureVectorizer", 1, Float, Float, 2, ("inputdimensions", Ls(1L << 40))));
        yield return Case("OneHotEncoder none", One("OneHotEncoder", 1, Int64, Float, 2));
        yield return Case("OneHotEncoder both", One("OneHotEncoder", 1, Int64, Float, 2, ("cats_int64s", Ls(1)), ("cats_strings", Ss("a"))));
        yield return Case("LabelEncoder 4 no keys", One("LabelEncoder", 4, Int64, Int64, 1, ("values_int64s", Ls(1))));
        yield return Case("LabelEncoder 4 two keys", One("LabelEncoder", 4, Int64, Int64, 1, ("keys_int64s", Ls(1)), ("keys_strings", Ss("a")), ("values_int64s", Ls(1))));
        yield return Case("LabelEncoder 4 lengths", One("LabelEncoder", 4, Int64, Int64, 1, ("keys_int64s", Ls(1, 2)), ("values_int64s", Ls(1))));
        yield return Case("LabelEncoder 2 tensor", One("LabelEncoder", 2, Int64, Int64, 1, ("keys_tensor", ModelBuilder.RawTensor("k", Int64, [1], Bytes(1L))), ("values_int64s", Ls(1))));
        yield return Case("LabelEncoder 4 tensor 2-D", One("LabelEncoder", 4, Int64, Int64, 1, ("keys_tensor", ModelBuilder.RawTensor("k", Int64, [1, 1], Bytes(1L))), ("values_int64s", Ls(1))));
        yield return Case("LabelEncoder 4 default type", One("LabelEncoder", 4, Int64, Int64, 1, ("keys_int64s", Ls(1)), ("values_int64s", Ls(1)),
            ("default_tensor", ModelBuilder.RawTensor("d", Float, [1], Bytes(1f)))));
        yield return Case("LabelEncoder 4 default count", One("LabelEncoder", 4, Int64, Int64, 1, ("keys_int64s", Ls(1)), ("values_int64s", Ls(1)),
            ("default_tensor", ModelBuilder.RawTensor("d", Int64, [2], Bytes(1L, 2L)))));
        yield return Case("LabelEncoder 4 default range", One("LabelEncoder", 4, Int64, Int32, 1, ("keys_int64s", Ls(1)),
            ("values_tensor", ModelBuilder.RawTensor("v", Int32, [1], Bytes(1))), ("default_int64", 1L << 40)));
        yield return Case("CategoryMapper lengths", One("CategoryMapper", 1, Str, Int64, 1, ("cats_strings", Ss("a", "b")), ("cats_int64s", Ls(1))));
        yield return Case("CategoryMapper no ints", One("CategoryMapper", 1, Str, Int64, 1, ("cats_strings", Ss("a"))));
        yield return Case("LabelEncoder 1 no classes", One("LabelEncoder", 1, Str, Int64, 1));
        yield return Case("DictVectorizer none", One("DictVectorizer", 1, Str, Float, 1));
        yield return Case("DictVectorizer both", One("DictVectorizer", 1, Str, Float, 1, ("string_vocabulary", Ss("a")), ("int64_vocabulary", Ls(1))));
        yield return Case("CastMap cast_to", One("CastMap", 1, Str, Float, 1, ("cast_to", "TO_BYTES")));
        yield return Case("CastMap map_form", One("CastMap", 1, Str, Float, 1, ("map_form", "SKEW")));
        yield return Case("CastMap max_map", One("CastMap", 1, Str, Float, 1, ("map_form", "SPARSE"), ("max_map", 1L << 40)));
        yield return Case("CastMap max_map zero", One("CastMap", 1, Str, Float, 1, ("map_form", "SPARSE"), ("max_map", 0L)));
    }

    [Theory]
    [MemberData(nameof(BadAttributes))]
    public void HostileAttributesFailWhenTheSessionIsCreated(string name, byte[] model)
    {
        _ = name;
        SessionException e = Assert.Throws<SessionException>(() => Session.Load(model).Dispose());
        Assert.Equal(SessionErrorKind.InvalidModel, e.Kind);
    }

    [Fact]
    public void OneHotOutputSizeIsCheckedBeforeAnythingIsAllocated()
    {
        long[] cats = Enumerable.Range(0, 100_000).Select(i => (long)i).ToArray();
        byte[] model = One("OneHotEncoder", 1, Int64, Float, 2, ("cats_int64s", cats));
        using Tensor x = L(new long[100_000 * 30], 100_000, 30);
        SessionException e = Assert.Throws<SessionException>(() => Go(model, ArithmeticMode.Fast, x).Dispose());
        Assert.Contains("limit", e.Message, StringComparison.Ordinal);
    }

    // ---- encoders -------------------------------------------------------------------------------------------------------------

    [Theory]
    [MemberData(nameof(Modes))]
    public void LabelEncoderOpset4TakesTheLastOfRepeatedKeysAndMatchesEveryNaN(ArithmeticMode mode)
    {
        byte[] dup = One("LabelEncoder", 4, Int64, Int64, 1, ("keys_int64s", Ls(1, 1, 2)), ("values_int64s", Ls(10, 11, 12)));
        using (Tensor x = L([1, 2, 3], 3))
        using (SessionOutputs o = Go(dup, mode, x))
        {
            Assert.Equal([11L, 12, -1], Read<long>(o["Y"]));
        }

        byte[] nan = One("LabelEncoder", 4, Float, Float, 1, ("keys_floats", Fs(float.NaN, 0f)), ("values_floats", Fs(5f, 6f)), ("default_float", 9f));
        float otherNan = BitConverter.Int32BitsToSingle(unchecked((int)0xFFC12345));
        using Tensor xf = F([float.NaN, otherNan, 1f, -0f, 0f], 5);
        using SessionOutputs of = Go(nan, mode, xf);
        Assert.Equal([5f, 5f, 9f, 6f, 6f], Read<float>(of["Y"]));
    }

    [Theory]
    [MemberData(nameof(Modes))]
    public void LabelEncoderOpset2TakesTheFirstOfRepeatedKeys(ArithmeticMode mode)
    {
        byte[] dup = One("LabelEncoder", 2, Int64, Int64, 1, ("keys_int64s", Ls(1, 1, 2)), ("values_int64s", Ls(10, 11, 12)));
        using Tensor x = L([1, 2, 3], 3);
        using SessionOutputs o = Go(dup, mode, x);
        Assert.Equal([10L, 12, -1], Read<long>(o["Y"]));
    }

    [Theory]
    [MemberData(nameof(Modes))]
    public void LabelEncoderOpset4TensorTypesThatTheOracleCannotRun(ArithmeticMode mode)
    {
        // int32 keys to strings, and int16 to int16 with a default tensor.
        byte[] i32s = One("LabelEncoder", 4, Int32, Str, 1, ("keys_tensor", ModelBuilder.RawTensor("k", Int32, [2], Bytes(1, 2))), ("values_strings", Ss("p", "q")));
        using (Tensor x = Tensor.FromSpan<int>([2, 3, 1], Shape.Create(3)))
        using (SessionOutputs o = Go(i32s, mode, x))
        {
            Assert.Equal(["q", "_Unused", "p"], ModelValues.ReadStrings(o["Y"]));
        }

        byte[] i16 = One("LabelEncoder", 4, Int16, Int16, 1, ("keys_tensor", ModelBuilder.RawTensor("k", Int16, [2], Bytes<short>(1, 2))),
            ("values_tensor", ModelBuilder.RawTensor("v", Int16, [2], Bytes<short>(10, 20))), ("default_tensor", ModelBuilder.RawTensor("d", Int16, [1], Bytes<short>(42))));
        using Tensor x16 = Tensor.FromSpan<short>([2, 3, 1], Shape.Create(3));
        using SessionOutputs o16 = Go(i16, mode, x16);
        Assert.Equal<short>([20, 42, 10], Read<short>(o16["Y"]));

        byte[] str = One("LabelEncoder", 4, Str, Double, 1, ("keys_tensor", ModelBuilder.StringTensor("k", ["a", "b"])), ("values_tensor", ModelBuilder.RawTensor("v", Double, [2], Bytes(0.5, 1.5))));
        using Tensor xs = ModelValues.Strings(["b", "z", "a"]);
        using SessionOutputs os = Go(str, mode, xs);
        Assert.Equal([1.5, -0.0, 0.5], Read<double>(os["Y"]));
    }

    [Fact]
    public void LabelEncoderRejectsAnInputOfTheWrongType()
    {
        byte[] m = One("LabelEncoder", 4, Float, Int64, 1, ("keys_int64s", Ls(1)), ("values_int64s", Ls(1)));
        using Tensor x = F([1f], 1);
        SessionException e = Assert.Throws<SessionException>(() => Go(m, ArithmeticMode.Fast, x).Dispose());
        Assert.Contains("keys", e.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void OneHotWithZerosOffNamesTheUnknownCategory()
    {
        byte[] m = One("OneHotEncoder", 1, Int64, Float, 2, ("cats_int64s", Ls(1, 2)), ("zeros", 0L));
        using Tensor x = L([1, 7], 1, 2);
        SessionException e = Assert.Throws<SessionException>(() => Go(m, ArithmeticMode.Fast, x).Dispose());
        Assert.Equal(SessionErrorKind.InvalidInput, e.Kind);
        Assert.Contains("'7'", e.Message, StringComparison.Ordinal);

        byte[] s = One("OneHotEncoder", 1, Str, Float, 2, ("cats_strings", Ss("a")), ("zeros", 0L));
        using Tensor xs = ModelValues.Strings(["a", "q"], [1, 2]);
        e = Assert.Throws<SessionException>(() => Go(s, ArithmeticMode.Fast, xs).Dispose());
        Assert.Contains("'q'", e.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void OneHotWithStringCategoriesNeedsAStringInput()
    {
        byte[] s = One("OneHotEncoder", 1, Str, Float, 2, ("cats_strings", Ss("a")));
        using Tensor x = L([1], 1, 1);
        SessionException e = Assert.Throws<SessionException>(() => Go(s, ArithmeticMode.Fast, x).Dispose());
        Assert.Equal(SessionErrorKind.InvalidInput, e.Kind);
    }

    [Fact]
    public void ArrayFeatureExtractorRejectsBadIndices()
    {
        byte[] m = new ModelBuilder().ExtraOpset(Ml, 1).Input("X", Float, "N", 4).Input("I", Int64, "K").Output("Z", Float, "N", "K")
            .DomainNode(Ml, "ArrayFeatureExtractor", ["X", "I"], ["Z"]).Build();
        using Tensor x = F(new float[8], 2, 4);
        foreach (long[] bad in BadIndices)
        {
            using Tensor i = L(bad, bad.Length);
            SessionException e = Assert.Throws<SessionException>(() => Go(m, ArithmeticMode.Fast, x, i).Dispose());
            Assert.Equal(SessionErrorKind.InvalidInput, e.Kind);
        }

        using Tensor wrongType = F([1f], 1);
        Assert.Throws<SessionException>(() => Go(m, ArithmeticMode.Fast, x, wrongType).Dispose());
    }

    // ---- maps -----------------------------------------------------------------------------------------------------------------

    private static Tensor Map<TK, TV>(params (TK, TV)[] entries)
        where TK : notnull => ModelValues.Map(entries.Select(e => KeyValuePair.Create(e.Item1, e.Item2)));

    [Fact]
    public void MapsRoundTripThroughTheirPackedForm()
    {
        using Tensor a = Map(("a", 1.5f), ("é", -2f));
        Assert.True(ModelValues.IsMap(a));
        Assert.Equal(new Dictionary<string, float> { ["a"] = 1.5f, ["é"] = -2f }, ModelValues.ReadMap<string, float>(a));
        using Tensor b = Map((3L, "x"), (-9L, ""));
        Assert.Equal(new Dictionary<long, string> { [3] = "x", [-9] = "" }, ModelValues.ReadMap<long, string>(b));
        using Tensor c = Map((1L, 2.5), (2L, double.NaN));
        Assert.Equal(2.5, ModelValues.ReadMap<long, double>(c)[1]);
        using Tensor d = Map(("k", 7L));
        Assert.Equal(7L, ModelValues.ReadMap<string, long>(d)["k"]);
        Assert.Throws<ArgumentException>(() => ModelValues.ReadMap<long, float>(a));
        Assert.Throws<ArgumentException>(() => ModelValues.ReadMap<string, double>(a));
        Assert.Throws<ArgumentException>(() => ModelValues.Map(new List<KeyValuePair<int, float>> { KeyValuePair.Create(1, 2f) }));
        Assert.Throws<ArgumentException>(() => ModelValues.Map(new List<KeyValuePair<string, string>> { KeyValuePair.Create("a", (string)null!) }));
        using Tensor empty = ModelValues.Map(Array.Empty<KeyValuePair<string, float>>());
        Assert.Empty(ModelValues.ReadMap<string, float>(empty));
    }

    [Fact]
    public void DamagedMapBytesGiveTypedErrorsOnly()
    {
        using Tensor good = Map(("alpha", 1.5f), ("beta", 2.5f), ("gamma", 0.5f));
        byte[] bytes = good.Data<byte>().ToArray();
        byte[] model = new ModelBuilder().ExtraOpset(Ml, 1).MapInput("X", Str, Float).Output("Y", Float, 1, 3)
            .DomainNode(Ml, "DictVectorizer", ["X"], ["Y"], ("string_vocabulary", Ss("alpha", "beta", "gamma"))).Build();
        using Session s = Session.Load(model);
        var rng = new Random(5);
        int tried = 0;
        for (int cut = 1; cut <= bytes.Length; cut++)
        {
            tried += Feed(s, bytes.AsSpan(0, cut).ToArray());
        }

        for (int k = 0; k < 600; k++)
        {
            byte[] m = (byte[])bytes.Clone();
            for (int f = rng.Next(1, 4); f > 0; f--)
            {
                m[rng.Next(5, m.Length)] = (byte)rng.Next(256);
            }

            tried += Feed(s, m);
        }

        Assert.True(tried > 600);
    }

    private static int Feed(Session s, byte[] bytes)
    {
        using Tensor t = Tensor.FromSpan<byte>(bytes, Shape.Create(Math.Max(bytes.Length, 1)));
        try
        {
            using SessionOutputs o = s.Run(new Dictionary<string, Tensor> { ["X"] = t });
        }
        catch (SessionException)
        {
            // the typed error for a map that is not valid
        }

        return 1;
    }

    [Theory]
    [MemberData(nameof(Modes))]
    public void DictVectorizerFillsEveryVocabularyPositionWhateverTheValueType(ArithmeticMode mode)
    {
        byte[] strings = new ModelBuilder().ExtraOpset(Ml, 1).MapInput("X", Str, Str).Output("Y", Str, 1, 3)
            .DomainNode(Ml, "DictVectorizer", ["X"], ["Y"], ("string_vocabulary", Ss("a", "b", "a"))).Build();
        using (Tensor m = Map(("a", "xx"), ("q", "no")))
        using (SessionOutputs o = Go(strings, mode, m))
        {
            Assert.Equal(["xx", "", "xx"], ModelValues.ReadStrings(o["Y"], out Shape sh));
            Assert.Equal(Shape.Create(1, 3), sh);
        }

        byte[] ints = new ModelBuilder().ExtraOpset(Ml, 1).MapInput("X", Str, Int64).Output("Y", Int64, 1, 3)
            .DomainNode(Ml, "DictVectorizer", ["X"], ["Y"], ("string_vocabulary", Ss("a", "b", "c"))).Build();
        using (Tensor m = Map(("a", 5L), ("c", 7L)))
        using (SessionOutputs o = Go(ints, mode, m))
        {
            Assert.Equal([5L, 0, 7], Read<long>(o["Y"]));
        }

        byte[] doubles = new ModelBuilder().ExtraOpset(Ml, 1).MapInput("X", Int64, Double).Output("Y", Double, 1, 3)
            .DomainNode(Ml, "DictVectorizer", ["X"], ["Y"], ("int64_vocabulary", Ls(3, 2, 1))).Build();
        using (Tensor m = Map((1L, 0.5), (3L, 1.5)))
        using (SessionOutputs o = Go(doubles, mode, m))
        {
            Assert.Equal([1.5, 0.0, 0.5], Read<double>(o["Y"]));
        }

        using (Tensor empty = ModelValues.Map(Array.Empty<KeyValuePair<long, double>>()))
        using (SessionOutputs o = Go(doubles, mode, empty))
        {
            Assert.Equal([0.0, 0.0, 0.0], Read<double>(o["Y"]));
        }
    }

    [Fact]
    public void DictVectorizerRefusesAMapWithTheWrongKeysAndAnythingThatIsNotAMap()
    {
        byte[] model = new ModelBuilder().ExtraOpset(Ml, 1).MapInput("X", Str, Float).Output("Y", Float, 1, 2)
            .DomainNode(Ml, "DictVectorizer", ["X"], ["Y"], ("string_vocabulary", Ss("a", "b"))).Build();
        using Tensor wrongKeys = Map((1L, 1f));
        SessionException e = Assert.Throws<SessionException>(() => Go(model, ArithmeticMode.Fast, wrongKeys).Dispose());
        Assert.Contains("int64 keys", e.Message, StringComparison.Ordinal);
        using Tensor notMap = ModelValues.Strings(["a"]);
        Assert.Throws<SessionException>(() => Go(model, ArithmeticMode.Fast, notMap).Dispose());
    }

    [Theory]
    [MemberData(nameof(Modes))]
    public void CastMapConvertsStringValues(ArithmeticMode mode)
    {
        byte[] toFloat = new ModelBuilder().ExtraOpset(Ml, 1).MapInput("X", Int64, Str).Output("Y", Float, 1, 2)
            .DomainNode(Ml, "CastMap", ["X"], ["Y"]).Build();
        using (Tensor m = Map((2L, "2.5"), (1L, "-1e2")))
        using (SessionOutputs o = Go(toFloat, mode, m))
        {
            Assert.Equal([-100f, 2.5f], Read<float>(o["Y"]));
        }

        byte[] toInt = new ModelBuilder().ExtraOpset(Ml, 1).MapInput("X", Int64, Str).Output("Y", Int64, 1, 2)
            .DomainNode(Ml, "CastMap", ["X"], ["Y"], ("cast_to", "TO_INT64")).Build();
        using (Tensor m = Map((1L, "7"), (2L, "-3")))
        using (SessionOutputs o = Go(toInt, mode, m))
        {
            Assert.Equal([7L, -3], Read<long>(o["Y"]));
        }

        byte[] toStr = new ModelBuilder().ExtraOpset(Ml, 1).MapInput("X", Int64, Str).Output("Y", Str, 1, 2)
            .DomainNode(Ml, "CastMap", ["X"], ["Y"], ("cast_to", "TO_STRING"), ("map_form", "SPARSE"), ("max_map", 3L)).Build();
        using (Tensor m = Map((2L, "b"), (0L, "a")))
        using (SessionOutputs o = Go(toStr, mode, m))
        {
            Assert.Equal(["a", "0.f", "b"], ModelValues.ReadStrings(o["Y"]));
        }

        using Tensor bad = Map((1L, "seven"));
        SessionException e = Assert.Throws<SessionException>(() => Go(toInt, mode, bad).Dispose());
        Assert.Contains("seven", e.Message, StringComparison.Ordinal);
        Assert.Throws<SessionException>(() => Go(toFloat, mode, bad).Dispose());
    }

    [Fact]
    public void CastMapSparseRefusesNegativeKeysAndStringKeys()
    {
        byte[] model = new ModelBuilder().ExtraOpset(Ml, 1).MapInput("X", Int64, Float).Output("Y", Float, 1, 3)
            .DomainNode(Ml, "CastMap", ["X"], ["Y"], ("map_form", "SPARSE"), ("max_map", 3L)).Build();
        using Tensor neg = Map((-1L, 1f));
        Assert.Throws<SessionException>(() => Go(model, ArithmeticMode.Fast, neg).Dispose());
        using Tensor strKeys = Map(("a", 1f));
        Assert.Throws<SessionException>(() => Go(model, ArithmeticMode.Fast, strKeys).Dispose());
        using Tensor big = Map((1L, 1f), (2L, 2f), (3L, 3f), (100L, 9f));
        using SessionOutputs o = Go(model, ArithmeticMode.Fast, big);
        Assert.Equal([0f, 1f, 2f], Read<float>(o["Y"]));
    }

    // ---- strings and maps through a plan --------------------------------------------------------------------------------------

    [Fact]
    public void NumericOperatorsRefuseStringsAndMapsButEncodersFeedThem()
    {
        // Scaler straight on a string input, and on a map input: refused at creation.
        byte[] onStrings = One("Scaler", 1, Str, Float, 2, ("offset", Fs(0f)), ("scale", Fs(1f)));
        Assert.Equal(SessionErrorKind.UnsupportedOperator, Assert.Throws<SessionException>(() => Session.Load(onStrings).Dispose()).Kind);
        byte[] onMap = new ModelBuilder().ExtraOpset(Ml, 1).MapInput("X", Str, Float).Output("Y", Float, 1, 1)
            .DomainNode(Ml, "Scaler", ["X"], ["Y"], ("offset", Fs(0f)), ("scale", Fs(1f))).Build();
        Assert.Equal(SessionErrorKind.UnsupportedOperator, Assert.Throws<SessionException>(() => Session.Load(onMap).Dispose()).Kind);

        // Strings encoded to integers are numbers again: a Scaler may follow a CategoryMapper (strings in, integers out)...
        byte[] chain = new ModelBuilder().ExtraOpset(Ml, 1).Input("X", Str, "N", 1).Output("Y", Float, "N", 1)
            .DomainNode(Ml, "CategoryMapper", ["X"], ["I"], ("cats_strings", Ss("a", "b")), ("cats_int64s", Ls(3, 4)))
            .DomainNode(Ml, "Scaler", ["I"], ["Y"], ("offset", Fs(1f)), ("scale", Fs(2f))).Build();
        using Tensor x = ModelValues.Strings(["b", "a", "q"], [3, 1]);
        using (SessionOutputs o = Go(chain, ArithmeticMode.Fast, x))
        {
            Assert.Equal([6f, 4f, -4f], Read<float>(o["Y"]));
        }

        // ...but not after integers to strings.
        byte[] back = new ModelBuilder().ExtraOpset(Ml, 1).Input("X", Int64, "N", 1).Output("Y", Float, "N", 1)
            .DomainNode(Ml, "CategoryMapper", ["X"], ["S"], ("cats_strings", Ss("a")), ("cats_int64s", Ls(3)), ("default_string", "z"))
            .DomainNode(Ml, "Scaler", ["S"], ["Y"], ("offset", Fs(1f)), ("scale", Fs(2f))).Build();
        Assert.Equal(SessionErrorKind.UnsupportedOperator, Assert.Throws<SessionException>(() => Session.Load(back).Dispose()).Kind);

        // A map of numbers into DictVectorizer gives numbers a Scaler takes.
        byte[] dv = new ModelBuilder().ExtraOpset(Ml, 1).MapInput("X", Str, Float).Output("Y", Float, 1, 2)
            .DomainNode(Ml, "DictVectorizer", ["X"], ["V"], ("string_vocabulary", Ss("a", "b")))
            .DomainNode(Ml, "Scaler", ["V"], ["Y"], ("offset", Fs(1f)), ("scale", Fs(2f))).Build();
        using Tensor m = Map(("b", 5f));
        using SessionOutputs od = Go(dv, ArithmeticMode.Fast, m);
        Assert.Equal([-2f, 8f], Read<float>(od["Y"]));
    }

    // ---- steady state ---------------------------------------------------------------------------------------------------------

    private static long AllocatedBytes(Action loop)
    {
        long best = long.MaxValue;
        for (int attempt = 0; attempt < 3 && best != 0; attempt++)
        {
            long before = GC.GetAllocatedBytesForCurrentThread();
            loop();
            best = Math.Min(best, GC.GetAllocatedBytesForCurrentThread() - before);
        }

        return best;
    }

    [Theory]
    [MemberData(nameof(Modes))]
    public void SteadyStateRunsOfNumericGraphsAllocateNothing(ArithmeticMode mode)
    {
        float[] x = Enumerable.Range(0, 12).Select(i => (i % 5 == 0 ? float.NaN : (i * 7 % 11) - 3f)).ToArray();
        byte[] chain = new ModelBuilder().ExtraOpset(Ml, 2).Input("x", Float, 3, 4).Output("y", Float, 3, 4)
            .DomainNode(Ml, "Imputer", ["x"], ["a"], ("imputed_value_floats", Fs(1f, 2f, 3f, 4f)), ("replaced_value_float", float.NaN))
            .DomainNode(Ml, "Scaler", ["a"], ["b"], ("offset", Fs(1f)), ("scale", Fs(0.5f)))
            .DomainNode(Ml, "Normalizer", ["b"], ["c"], ("norm", "L2"))
            .DomainNode(Ml, "LabelEncoder", ["c"], ["d"], ("keys_floats", Fs(0.5f)), ("values_floats", Fs(1f)))
            .DomainNode(Ml, "FeatureVectorizer", ["d"], ["y"], ("inputdimensions", Ls(4))).Build();
        using (IrModel ir = OnnxImporter.Load(chain))
        using (var s = Session.Create(ir, new ModelOptions { Mode = mode, IntraOpThreads = 1 }, OpRegistry.Default, null, default))
        {
            float[] y = new float[12];
            for (int i = 0; i < 20; i++)
            {
                s.Run("x", x.AsSpan(), Shape34, "y", y.AsSpan());
            }

            long a0 = AllocatedBytes(() =>
            {
                for (int i = 0; i < 200; i++)
                {
                    s.Run("x", x.AsSpan(), Shape34, "y", y.AsSpan());
                }
            });
            Assert.True(a0 == 0, "chain allocates " + a0 + " bytes");
        }

        // Integer encoders and the extractor, whose output sizes are known only when they run.
        byte[] enc = new ModelBuilder().ExtraOpset(Ml, 1).Input("x", Int64, 3, 4).Output("y", Float, 3, 4, 3)
            .DomainNode(Ml, "OneHotEncoder", ["x"], ["y"], ("cats_int64s", Ls(1, 2, 3))).Build();
        byte[] afe = new ModelBuilder().ExtraOpset(Ml, 1).Input("x", Float, 3, 4).Initializer("i", Ls(3, 0), 2).Output("y", Float, 3, 2)
            .DomainNode(Ml, "ArrayFeatureExtractor", ["x", "i"], ["y"]).Build();
        long[] xl = [1, 2, 3, 4, 1, 2, 3, 4, 3, 3, 2, 1];
        using (IrModel ir = OnnxImporter.Load(enc))
        using (var s = Session.Create(ir, new ModelOptions { Mode = mode, IntraOpThreads = 1 }, OpRegistry.Default, null, default))
        {
            float[] y = new float[36];
            for (int i = 0; i < 20; i++)
            {
                s.Run("x", xl.AsSpan(), Shape34, "y", y.AsSpan());
            }

            long a1 = AllocatedBytes(() =>
            {
                for (int i = 0; i < 200; i++)
                {
                    s.Run("x", xl.AsSpan(), Shape34, "y", y.AsSpan());
                }
            });
            Assert.True(a1 == 0, "one-hot allocates " + a1 + " bytes");
        }

        using (IrModel ir = OnnxImporter.Load(afe))
        using (var s = Session.Create(ir, new ModelOptions { Mode = mode, IntraOpThreads = 1 }, OpRegistry.Default, null, default))
        {
            float[] y = new float[6];
            for (int i = 0; i < 20; i++)
            {
                s.Run("x", x.AsSpan(), Shape34, "y", y.AsSpan());
            }

            long a2 = AllocatedBytes(() =>
            {
                for (int i = 0; i < 200; i++)
                {
                    s.Run("x", x.AsSpan(), Shape34, "y", y.AsSpan());
                }
            });
            Assert.True(a2 == 0, "extractor allocates " + a2 + " bytes");
            Assert.Equal(new[] { x[3], x[0], x[7], x[4], x[11], x[8] }.Select(v => float.IsNaN(v) ? 0f : v), y.Select(v => float.IsNaN(v) ? 0f : v));
        }
    }
}
