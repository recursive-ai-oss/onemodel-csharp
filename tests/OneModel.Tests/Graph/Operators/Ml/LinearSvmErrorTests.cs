using RecursiveAI.OneModel.Graph;
using RecursiveAI.OneModel.Tensors;

namespace RecursiveAI.OneModel.Tests.Graph.Operators.Ml;

/// <summary>
/// The linear and SVM operators refuse inconsistent or hostile attributes with a typed error when the session is created (or, for
/// an input of the wrong width, when the first run shapes the node), never with an index or null exception and without allocating by
/// the claimed sizes. Also pins the behaviour the oracle cases cannot show: forms where the specification and ONNX Runtime differ
/// and forms ONNX Runtime refuses.
/// </summary>
public class LinearSvmErrorTests
{
    private const string Ml = "ai.onnx.ml";

    private static readonly float[] Pair = [1f, 2f];

    private static byte[] Build(string op, Dictionary<string, object> attributes, object? features = null, int xType = 1)
    {
        bool classifier = op.EndsWith("Classifier", StringComparison.Ordinal);
        var b = new ModelBuilder().ExtraOpset(Ml, 1).Input("X", xType, "N", features ?? 2);
        if (classifier)
        {
            b.Output("Y", 7, "N").Output("Z", 1, "N", "C");
        }
        else
        {
            b.Output("Y", 1, "N", 1);
        }

        string[] outs = classifier ? ["Y", "Z"] : ["Y"];
        return b.DomainNode(Ml, op, ["X"], outs, attributes.Select(kv => (kv.Key, kv.Value)).ToArray()).Build();
    }

    private static Session Create(byte[] model) => Session.Load(model, new ModelOptions { IntraOpThreads = 1 });

    private static SessionException Refuses(string op, Dictionary<string, object> attributes, string mentions)
    {
        SessionException e = Assert.Throws<SessionException>(() => Create(Build(op, attributes)).Dispose());
        Assert.Contains(mentions, e.Message, StringComparison.Ordinal);
        return e;
    }

    // y0 = x0 + 2 x1 + 0.5 ; y1 = -x0 + 1.
    private static Dictionary<string, object> Regressor() => new()
    {
        ["coefficients"] = new[] { 1f, 2f, -1f, 0f },
        ["intercepts"] = new[] { 0.5f, 1f },
        ["targets"] = 2L,
    };

    // Three classes over two features; scores = rows of the coefficient matrix applied to x.
    private static Dictionary<string, object> LinearClassifier() => new()
    {
        ["coefficients"] = new[] { 1f, 0f, 0f, 1f, -1f, -1f },
        ["intercepts"] = new[] { 0f, 0f, 0.25f },
        ["classlabels_ints"] = new long[] { 10, 20, 30 },
    };

    // Three classes, one support vector each, linear kernel over one feature. Pair scores: s01 = 2 x * 1 + 5 x * 2 + rho0, etc.
    private static Dictionary<string, object> SvmClassifier() => new()
    {
        ["support_vectors"] = new[] { 1f, 2f, 3f },
        ["coefficients"] = new[] { 0.5f, -1f, 2f, 1.5f, 0.25f, -0.75f },
        ["vectors_per_class"] = new long[] { 1, 1, 1 },
        ["rho"] = new[] { 0.1f, -0.2f, 0.3f },
        ["kernel_type"] = "LINEAR",
        ["kernel_params"] = new[] { 0f, 0f, 0f },
        ["classlabels_ints"] = new long[] { 5, 6, 7 },
    };

    private static Dictionary<string, object> SvmRegressor() => new()
    {
        ["support_vectors"] = new[] { 1f, 3f },
        ["coefficients"] = new[] { 2f, 5f },
        ["rho"] = new[] { 0.5f },
        ["n_supports"] = 2L,
        ["kernel_type"] = "LINEAR",
        ["kernel_params"] = new[] { 0f, 0f, 0f },
    };

    private static float[] RunFloats(Session s, string output, float[] x, int features)
    {
        using Tensor input = Tensor.FromSpan<float>(x, Shape.Create(x.Length / features, features));
        Span<Tensor> outs = [default];
        s.Run(["X"], [input], [output], outs);
        try
        {
            return outs[0].Data<float>().ToArray();
        }
        finally
        {
            outs[0].Dispose();
        }
    }

    private static long[] RunLabels(Session s, float[] x, int features)
    {
        using Tensor input = Tensor.FromSpan<float>(x, Shape.Create(x.Length / features, features));
        Span<Tensor> outs = [default];
        s.Run(["X"], [input], ["Y"], outs);
        try
        {
            return outs[0].Data<long>().ToArray();
        }
        finally
        {
            outs[0].Dispose();
        }
    }

    [Fact]
    public void TheValidModelsRun()
    {
        using (Session r = Create(Build("LinearRegressor", Regressor())))
        {
            // y0 = x0 + 2 x1 + 0.5, y1 = -x0 + 1
            Assert.Equal([3.5f, 0f, 1.5f, 0f], RunFloats(r, "Y", [1f, 1f, 1f, 0f], 2));
        }

        using (Session c = Create(Build("LinearClassifier", LinearClassifier())))
        {
            // x = (3, 1): scores 3, 1, -3.75 -> class 0; x = (0, 4): 0, 4, -3.75 -> class 1; x = (-5, -5): -5, -5, 10.25 -> class 2.
            Assert.Equal([10L, 20L, 30L], RunLabels(c, [3f, 1f, 0f, 4f, -5f, -5f], 2));
        }

        using (Session m = Create(Build("SVMClassifier", SvmClassifier(), features: 1)))
        {
            // x = 1, linear kernel, k = (1, 2, 3). Pair scores: s01 = 0.5*1 - 1*2 + 0.1 = -1.4, s02 = 1.5*1 + 2*3 - 0.2 = 7.3,
            // s12 = 0.25*2 - 0.75*3 + 0.3 = -1.45. Votes: class 1, class 0, class 2: a tie, which the first class wins.
            Assert.Equal([5L], RunLabels(m, [1f], 1));
            float[] z = RunFloats(m, "Z", [1f], 1);
            Assert.Equal(3, z.Length);
            Assert.Equal(-1.4f, z[0], 1e-6f);
            Assert.Equal(7.3f, z[1], 1e-5f);
            Assert.Equal(-1.45f, z[2], 1e-6f);
        }

        using (Session v = Create(Build("SVMRegressor", SvmRegressor(), features: 1)))
        {
            Assert.Equal([17.5f, 0.5f], RunFloats(v, "Y", [1f, 0f], 1));
        }
    }

    [Fact]
    public void MissingRequiredAttributesAreNamed()
    {
        foreach (string name in new[] { "coefficients" })
        {
            Dictionary<string, object> a = Regressor();
            a.Remove(name);
            Refuses("LinearRegressor", a, name);
        }

        foreach (string name in new[] { "coefficients", "classlabels_ints" })
        {
            Dictionary<string, object> a = LinearClassifier();
            a.Remove(name);
            Refuses("LinearClassifier", a, name == "classlabels_ints" ? "classlabels" : name);
        }

        foreach (string name in new[] { "support_vectors", "coefficients", "vectors_per_class", "rho", "classlabels_ints" })
        {
            Dictionary<string, object> a = SvmClassifier();
            a.Remove(name);
            Refuses("SVMClassifier", a, name == "classlabels_ints" ? "classlabels" : name);
        }

        foreach (string name in new[] { "support_vectors", "coefficients", "rho" })
        {
            Dictionary<string, object> a = SvmRegressor();
            a.Remove(name);
            Refuses("SVMRegressor", a, name);
        }
    }

    [Fact]
    public void InconsistentLengthsAreRefusedAndNameTheAttribute()
    {
        Dictionary<string, object> a = Regressor();
        a["intercepts"] = new[] { 0.5f };
        Refuses("LinearRegressor", a, "intercepts");

        a = Regressor();
        a["coefficients"] = new[] { 1f, 2f, 3f };
        Refuses("LinearRegressor", a, "coefficients");

        a = Regressor();
        a["targets"] = 0L;
        Refuses("LinearRegressor", a, "targets");

        a = Regressor();
        a["targets"] = long.MaxValue;
        Refuses("LinearRegressor", a, "targets");

        a = LinearClassifier();
        a["intercepts"] = new[] { 0f, 0f };
        Refuses("LinearClassifier", a, "intercepts");

        a = LinearClassifier();
        a["coefficients"] = new[] { 1f, 0f, 0f, 1f, -1f };
        Refuses("LinearClassifier", a, "coefficients");

        a = LinearClassifier();
        a["classlabels_ints"] = new long[] { 10 };
        Refuses("LinearClassifier", a, "class labels");

        a = LinearClassifier();
        a["classlabels_strings"] = new[] { "a", "b", "c" };
        Refuses("LinearClassifier", a, "one kind of label");

        a = SvmClassifier();
        a["vectors_per_class"] = new long[] { 1, 1 };
        Refuses("SVMClassifier", a, "vectors_per_class");

        a = SvmClassifier();
        a["vectors_per_class"] = new long[] { 1, -1, 3 };
        Refuses("SVMClassifier", a, "vectors_per_class");

        // Counts whose sum is far beyond the data fail before any array of that size exists, and cannot overflow.
        a = SvmClassifier();
        a["vectors_per_class"] = new long[] { long.MaxValue, long.MaxValue, long.MaxValue };
        Refuses("SVMClassifier", a, "vectors_per_class");

        a = SvmClassifier();
        a["coefficients"] = new[] { 0.5f, -1f, 2f };
        Refuses("SVMClassifier", a, "coefficients");

        a = SvmClassifier();
        a["rho"] = new[] { 0.1f };
        Refuses("SVMClassifier", a, "rho");

        a = SvmClassifier();
        a["support_vectors"] = new[] { 1f, 2f, 3f, 4f };
        Refuses("SVMClassifier", a, "support_vectors");

        a = SvmClassifier();
        a["prob_a"] = new[] { -1f, -1f, -1f };
        Refuses("SVMClassifier", a, "prob_a");

        a = SvmClassifier();
        a["prob_a"] = new[] { -1f, -1f };
        a["prob_b"] = new[] { 0f, 0f };
        Refuses("SVMClassifier", a, "prob_a");

        a = SvmRegressor();
        a["coefficients"] = new[] { 2f, 5f, 1f };
        Refuses("SVMRegressor", a, "coefficients");

        a = SvmRegressor();
        a["rho"] = new[] { 0.5f, 0.1f };
        Refuses("SVMRegressor", a, "rho");

        a = SvmRegressor();
        a["n_supports"] = 7L;
        Refuses("SVMRegressor", a, "n_supports");

        a = SvmRegressor();
        a["n_supports"] = -1L;
        Refuses("SVMRegressor", a, "n_supports");
    }

    [Fact]
    public void KernelAndPostTransformNamesAreChecked()
    {
        Dictionary<string, object> a = SvmClassifier();
        a["kernel_type"] = "BOGUS";
        Refuses("SVMClassifier", a, "kernel_type");

        a = SvmClassifier();
        a["kernel_type"] = "RBF";
        a["kernel_params"] = new[] { 0.5f };
        Refuses("SVMClassifier", a, "kernel_params");

        a = SvmRegressor();
        a["kernel_type"] = "POLY";
        a.Remove("kernel_params");
        Refuses("SVMRegressor", a, "kernel_params");

        a = Regressor();
        a["post_transform"] = "WHATEVER";
        Refuses("LinearRegressor", a, "post_transform");

        a = SvmClassifier();
        a["post_transform"] = "WHATEVER";
        Refuses("SVMClassifier", a, "post_transform");
    }

    [Fact]
    public void InputsOfTheWrongShapeOrTypeAreRefused()
    {
        // The model is built for two features; three arrive.
        using Session s = Create(Build("LinearRegressor", Regressor(), features: "F"));
        using Tensor wide = Tensor.FromSpan<float>(new float[6], Shape.Create(2, 3));
        Tensor[] outs = [default];
        SessionException e = Assert.Throws<SessionException>(() => s.Run(["X"], [wide], ["Y"], outs.AsSpan()));
        Assert.Contains("features", e.Message, StringComparison.Ordinal);

        // A rank-3 input is refused when the node is shaped.
        using Session r3 = Session.Load(new ModelBuilder().ExtraOpset(Ml, 1).Input("X", 1, "N", 2, 2).Output("Y", 1, "N", 1)
            .DomainNode(Ml, "LinearRegressor", ["X"], ["Y"], ("coefficients", Pair)).Build(), new ModelOptions { IntraOpThreads = 1 });
        using Tensor cube = Tensor.FromSpan<float>(new float[8], Shape.Create(2, 2, 2));
        e = Assert.Throws<SessionException>(() => r3.Run(["X"], [cube], ["Y"], outs.AsSpan()));
        Assert.Contains("1-D or 2-D", e.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void ExactModeRefusesTheNotExactForms()
    {
        Dictionary<string, object> a = Regressor();
        a["post_transform"] = "PROBIT";
        SessionException e = Assert.Throws<SessionException>(() =>
            Session.Load(Build("LinearRegressor", a), new ModelOptions { Mode = ArithmeticMode.Exact }).Dispose());
        Assert.Equal(SessionErrorKind.ExactModeUnavailable, e.Kind);

        a = SvmClassifier();
        a["kernel_type"] = "POLY";
        a["kernel_params"] = new[] { 1f, 0f, 2.5f };
        e = Assert.Throws<SessionException>(() => Session.Load(Build("SVMClassifier", a, features: 1), new ModelOptions { Mode = ArithmeticMode.Exact }).Dispose());
        Assert.Equal(SessionErrorKind.ExactModeUnavailable, e.Kind);

        // An integer degree is exact.
        a["kernel_params"] = new[] { 1f, 0f, 3f };
        Session.Load(Build("SVMClassifier", a, features: 1), new ModelOptions { Mode = ArithmeticMode.Exact }).Dispose();
    }

    [Fact]
    public void FormsThatOnnxRuntimeRefusesButTheSpecificationAllows()
    {
        // No intercepts: zero. (ONNX Runtime refuses at load.)
        Dictionary<string, object> a = LinearClassifier();
        a.Remove("intercepts");
        using Session c = Create(Build("LinearClassifier", a));
        Assert.Equal([10L, 20L], RunLabels(c, [3f, 1f, 0f, 4f], 2));

        // n_supports absent (0): the number of coefficients is the number of support vectors.
        a = SvmRegressor();
        a.Remove("n_supports");
        using Session v = Create(Build("SVMRegressor", a, features: 1));
        Assert.Equal([17.5f], RunFloats(v, "Y", [1f], 1));
    }

    [Fact]
    public void PostTransformsOfAOneTargetRegressionFollowTheSpecification()
    {
        // ONNX Runtime ignores LOGISTIC and SOFTMAX for one target; the specification applies them (docs/ops-ml.md).
        var a = new Dictionary<string, object>
        {
            ["coefficients"] = new[] { 1f, 1f },
            ["intercepts"] = new[] { 0f },
            ["post_transform"] = "LOGISTIC",
        };
        using Session s = Create(Build("LinearRegressor", a));
        float[] y = RunFloats(s, "Y", [0f, 0f, 1f, 1f], 2);
        Assert.Equal(0.5f, y[0]);
        Assert.InRange(y[1], 0.8807f, 0.8808f);
    }
}
