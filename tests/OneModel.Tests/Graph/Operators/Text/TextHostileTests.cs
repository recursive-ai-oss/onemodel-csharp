using RecursiveAI.OneModel.Graph;
using RecursiveAI.OneModel.Tensors;

namespace RecursiveAI.OneModel.Tests.Graph.Operators.Text;

/// <summary>
/// The string operators refuse inconsistent, unsupported or absurd attributes with a typed error when the session is created, naming
/// the operator and what was wrong, never with an index, null or overflow exception.
/// </summary>
public class TextHostileTests
{
    private static byte[] Build(string domain, string op, (string Name, object Value)[] attributes, int inputs = 1, int outType = 8)
    {
        var b = new ModelBuilder(21);
        if (domain.Length > 0)
        {
            b.ExtraOpset(domain, 1);
        }

        string[] names = inputs == 1 ? ["X"] : ["X", "W"];
        foreach (string n in names)
        {
            b.Input(n, 8, "N");
        }

        b.Output("Y", outType, "N");
        return b.DomainNode(domain, op, names, ["Y"], attributes).Build();
    }

    private static void Refuses(string domain, string op, string mentions, params (string, object)[] attributes)
    {
        SessionException e = Assert.Throws<SessionException>(() => Session.Load(Build(domain, op, attributes), new ModelOptions { IntraOpThreads = 1 }).Dispose());
        Assert.Contains(mentions, e.Message, StringComparison.Ordinal);
        Assert.Contains(op, e.Message, StringComparison.Ordinal);
    }

    private static readonly float[] OneWeight = [1f];
    private static readonly string[] FourWords = ["a", "b", "a", "b"], OneSpace = [" "], SpaceAndEmpty = [" ", ""];

    private static (string, object) Tf(string name, object value) => (name, value);

    [Fact]
    public void RegexFullMatchRefusesPatternsItCannotHonour()
    {
        foreach (string p in new[] { "(?=a)", "(?!a)", "(?<=a)", "(a)\\1", "a{1001}", "(", "[a", "a**", "(?>a)", "\\Z", "\\C", "\\p{Greek}x\\", new string('a', 20000)})
        {
            SessionException e = Assert.Throws<SessionException>(() =>
                Session.Load(Build("", "RegexFullMatch", [Tf("pattern", p)], 1, 9), new ModelOptions { IntraOpThreads = 1 }).Dispose());
            Assert.Contains("RegexFullMatch", e.Message, StringComparison.Ordinal);
        }
    }

    [Fact]
    public void RegexFullMatchWithoutAPatternIsRefused() => Refuses("", "RegexFullMatch", "pattern");

    [Fact]
    public void StringNormalizerRefusesAnUnknownAction() =>
        Refuses("", "StringNormalizer", "TITLE", Tf("case_change_action", "TITLE"));

    [Fact]
    public void TfIdfVectorizerRefusesInconsistentAttributes()
    {
        (string, object)[] good =
        [
            Tf("mode", "TF"), Tf("min_gram_length", 1L), Tf("max_gram_length", 2L), Tf("max_skip_count", 0L),
            Tf("ngram_counts", new long[] { 0, 2 }), Tf("ngram_indexes", new long[] { 0, 1, 2 }), Tf("pool_int64s", new long[] { 1, 2, 1, 2 }),
        ];

        static (string, object)[] With(IEnumerable<(string, object)> a, string name, object? value) =>
            a.Where(x => x.Item1 != name).Concat(value is null ? [] : [(name, value)]).ToArray();

        // The unmodified attributes must work, so each refusal below is about its change.
        using (Session.Load(Build("", "TfIdfVectorizer", good, 1, 1), new ModelOptions { IntraOpThreads = 1 }))
        {
        }

        var cases = new (string Why, (string, object)[] Attributes)[]
        {
            ("mode", With(good, "mode", "BOGUS")),
            ("mode", With(good, "mode", null)),
            ("ngram_counts", With(good, "ngram_counts", new long[] { 2, 0 })),
            ("ngram_counts", With(good, "ngram_counts", new long[] { 0, 9 })),
            ("ngram_counts", With(good, "ngram_counts", new long[] { -1, 2 })),
            ("ngram_counts", With(good, "ngram_counts", Array.Empty<long>())),
            ("ngram_counts", With(good, "ngram_counts", new long[65])),
            ("ngram_indexes", With(good, "ngram_indexes", new long[] { 0, 1 })),
            ("ngram_indexes", With(good, "ngram_indexes", new long[] { 0, 1, -1 })),
            ("ngram_indexes", With(good, "ngram_indexes", new long[] { 0, 1, 1L << 40 })),
            ("ngram_indexes", With(good, "ngram_indexes", new long[] { 0, 1, 1 << 30 })),
            ("weights", With(good, "weights", OneWeight)),
            ("pool", With(good, "pool_int64s", new long[] { 1, 2, 1 })),
            ("pool", With(good, "pool_strings", FourWords)),
            ("pool", With(With(good, "pool_int64s", null), "pool_int64s", null)),
            ("min_gram_length", With(good, "min_gram_length", 0L)),
            ("gram_length", With(good, "min_gram_length", 3L)),
            ("max_gram_length", With(good, "max_gram_length", 1000L)),
            ("max_skip_count", With(good, "max_skip_count", -1L)),
            ("max_skip_count", With(good, "max_skip_count", 1L << 40)),
            ("ngram_counts", With(good, "ngram_counts", null)),
        };
        foreach ((string why, (string, object)[] attributes) in cases)
        {
            SessionException e = Assert.Throws<SessionException>(() =>
                Session.Load(Build("", "TfIdfVectorizer", attributes, 1, 1), new ModelOptions { IntraOpThreads = 1 }).Dispose());
            Assert.Contains("TfIdfVectorizer", e.Message, StringComparison.Ordinal);
            Assert.Contains(why, e.Message, StringComparison.Ordinal);
        }
    }

    [Fact]
    public void TokenizerRefusesInconsistentAttributes()
    {
        const string Ms = "com.microsoft";
        Refuses(Ms, "Tokenizer", "mincharnum", Tf("mincharnum", 0L), Tf("tokenexp", "[a-z]+"));
        Refuses(Ms, "Tokenizer", "mincharnum", Tf("mincharnum", -3L), Tf("tokenexp", "[a-z]+"));
        Refuses(Ms, "Tokenizer", "exactly one", Tf("mincharnum", 1L));
        Refuses(Ms, "Tokenizer", "exactly one", Tf("mincharnum", 1L), Tf("tokenexp", "a"), Tf("separators", OneSpace));
        Refuses(Ms, "Tokenizer", "separators", Tf("mincharnum", 1L), Tf("separators", Array.Empty<string>()));
        Refuses(Ms, "Tokenizer", "empty separator", Tf("mincharnum", 1L), Tf("separators", SpaceAndEmpty));
        Refuses(Ms, "Tokenizer", "pattern", Tf("mincharnum", 1L), Tf("tokenexp", "(?=x)"));
        Refuses(Ms, "Tokenizer", "pattern", Tf("mincharnum", 1L), Tf("tokenexp", "a{5000}"));
    }

    [Fact]
    public void CastToAnUnknownTypeIsRefused()
    {
        var b = new ModelBuilder(21).Input("X", 8, "N").Output("Y", 1, "N");
        byte[] model = b.Node("Cast", ["X"], ["Y"], ("to", 99L)).Build();
        SessionException e = Assert.Throws<SessionException>(() => Session.Load(model, new ModelOptions { IntraOpThreads = 1 }).Dispose());
        Assert.Contains("Cast", e.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void TheRegexNeverBacktracksCatastrophically()
    {
        // (a+)+b on a long run of a's is the classic exponential case for backtracking engines.
        string text = new('a', 40000);
        var b = new ModelBuilder(21).Input("X", 8, "N").Output("Y", 9, "N").Node("RegexFullMatch", ["X"], ["Y"], ("pattern", "(a+)+b"));
        using Session s = Session.Load(b.Build(), new ModelOptions { IntraOpThreads = 1 });
        using Tensor x = ModelValues.Strings([text]);
        Span<Tensor> outs = [default];
        s.Run(["X"], [x], ["Y"], outs);
        try
        {
            Assert.Equal([false], outs[0].Data<bool>().ToArray());
        }
        finally
        {
            outs[0].Dispose();
        }
    }

    [Fact]
    public void GatherAlongTheFirstAxisCopiesWholeSlicesOfStrings()
    {
        // The specification's result, which the reference runtime gets wrong for string slices longer than one element.
        var b = new ModelBuilder(21).Input("X", 8, 2, 3).Input("I", 7, 2).Output("Y", 8, 2, 3).Node("Gather", ["X", "I"], ["Y"], ("axis", 0L));
        using Session s = Session.Load(b.Build(), new ModelOptions { IntraOpThreads = 1 });
        using Tensor x = ModelValues.Strings(["a", "b", "c", "d", "e", "f"], [2, 3]);
        using Tensor i = Tensor.FromSpan<long>([1, 0], Shape.Create(2));
        Span<Tensor> outs = [default];
        s.Run(["X", "I"], [x, i], ["Y"], outs);
        try
        {
            Assert.Equal(["d", "e", "f", "a", "b", "c"], ModelValues.ReadStrings(outs[0]));
        }
        finally
        {
            outs[0].Dispose();
        }
    }
}
