using RecursiveAI.OneModel.Graph;
using RecursiveAI.OneModel.Graph.Operators.Ml;
using RecursiveAI.OneModel.Tensors;

namespace RecursiveAI.OneModel.Tests.Graph.Operators.Ml;

/// <summary>
/// The tree-ensemble operators refuse inconsistent or hostile attributes with a typed error when the session is created (or, for a
/// feature the input is too narrow for, when the first run shapes the node), never with an index or null exception, and without
/// allocating by the claimed sizes. Also pins the behaviour the oracle cases leave out: the documented classifier forms, string
/// labels and ZipMap.
/// </summary>
public class TreeEnsembleErrorTests
{
    private const string Ml = "ai.onnx.ml";

    // A one-tree regressor: node 0 tests feature 0 against 0.5; leaf 1 votes 1.0 and leaf 2 votes 2.0 for target 0.
    private static Dictionary<string, object> RegressorAttributes() => new()
    {
        ["nodes_treeids"] = new long[] { 0, 0, 0 },
        ["nodes_nodeids"] = new long[] { 0, 1, 2 },
        ["nodes_featureids"] = new long[] { 0, 0, 0 },
        ["nodes_modes"] = new[] { "BRANCH_LEQ", "LEAF", "LEAF" },
        ["nodes_values"] = new[] { 0.5f, 0f, 0f },
        ["nodes_truenodeids"] = new long[] { 1, 0, 0 },
        ["nodes_falsenodeids"] = new long[] { 2, 0, 0 },
        ["target_treeids"] = new long[] { 0, 0 },
        ["target_nodeids"] = new long[] { 1, 2 },
        ["target_ids"] = new long[] { 0, 0 },
        ["target_weights"] = new[] { 1f, 2f },
        ["n_targets"] = 1L,
    };

    // The same tree as a two-class classifier whose leaves vote for class 0 (the binary form).
    private static Dictionary<string, object> ClassifierAttributes()
    {
        Dictionary<string, object> a = RegressorAttributes();
        a.Remove("target_treeids");
        a.Remove("target_nodeids");
        a.Remove("target_ids");
        a.Remove("target_weights");
        a.Remove("n_targets");
        a["class_treeids"] = new long[] { 0, 0 };
        a["class_nodeids"] = new long[] { 1, 2 };
        a["class_ids"] = new long[] { 0, 0 };
        a["class_weights"] = new[] { 0.25f, 0.75f };
        a["classlabels_int64s"] = new long[] { 10, 20 };
        return a;
    }

    private static byte[] Build(string op, Dictionary<string, object> attributes, int mlOpset = 1, int xType = 1)
    {
        var b = new ModelBuilder().ExtraOpset(Ml, mlOpset).Input("X", xType, "N", 2);
        if (op == "TreeEnsembleClassifier")
        {
            b.Output("Y", 7, "N").Output("Z", 1, "N", 2);
        }
        else
        {
            b.Output("Y", xType, "N", 1);
        }

        string[] outs = op == "TreeEnsembleClassifier" ? ["Y", "Z"] : ["Y"];
        return b.DomainNode(Ml, op, ["X"], outs, attributes.Select(kv => (kv.Key, kv.Value)).ToArray()).Build();
    }

    private static Session Create(byte[] model) => Session.Load(model, new ModelOptions { IntraOpThreads = 1 });

    private static SessionException Refuses(string op, Dictionary<string, object> attributes, string mentions, int mlOpset = 1)
    {
        SessionException e = Assert.Throws<SessionException>(() => Create(Build(op, attributes, mlOpset)).Dispose());
        Assert.Contains(mentions, e.Message, StringComparison.Ordinal);
        return e;
    }

    private static float[] RunRegressor(Session s, float[] x, int features = 2)
    {
        using Tensor input = Tensor.FromSpan<float>(x, Shape.Create(x.Length / features, features));
        Span<Tensor> outs = [default];
        s.Run(["X"], [input], ["Y"], outs);
        try
        {
            return outs[0].Data<float>().ToArray();
        }
        finally
        {
            outs[0].Dispose();
        }
    }

    [Fact]
    public void TheValidModelsRun()
    {
        using Session r = Create(Build("TreeEnsembleRegressor", RegressorAttributes()));
        // A missing value goes to the false branch unless the node says otherwise.
        Assert.Equal([1f, 2f, 2f], RunRegressor(r, [0f, 9f, 1f, 9f, float.NaN, 9f]));
    }

    [Fact]
    public void AttributeArraysOfDifferentLengthAreRefusedAndNameTheAttribute()
    {
        foreach (string name in new[] { "nodes_nodeids", "nodes_featureids", "nodes_modes", "nodes_values", "nodes_truenodeids", "nodes_falsenodeids" })
        {
            Dictionary<string, object> a = RegressorAttributes();
            a[name] = name == "nodes_modes" ? new[] { "BRANCH_LEQ", "LEAF" } : name == "nodes_values" ? new[] { 0.5f } : new long[] { 0, 1 };
            Refuses("TreeEnsembleRegressor", a, name);
        }

        foreach (string name in new[] { "target_nodeids", "target_ids", "target_weights" })
        {
            Dictionary<string, object> a = RegressorAttributes();
            a[name] = name == "target_weights" ? new[] { 1f } : new long[] { 1 };
            Refuses("TreeEnsembleRegressor", a, name);
        }
    }

    [Fact]
    public void MissingRequiredAttributesAreNamed()
    {
        foreach (string name in new[] { "nodes_treeids", "nodes_nodeids", "nodes_modes", "nodes_values", "target_ids", "n_targets" })
        {
            Dictionary<string, object> a = RegressorAttributes();
            a.Remove(name);
            Refuses("TreeEnsembleRegressor", a, name);
        }

        Dictionary<string, object> c = ClassifierAttributes();
        c.Remove("classlabels_int64s");
        Refuses("TreeEnsembleClassifier", c, "classlabels_int64s");
    }

    [Fact]
    public void ChildrenAndVotesThatPointNowhereAreRefused()
    {
        Dictionary<string, object> a = RegressorAttributes();
        a["nodes_truenodeids"] = new long[] { 7, 0, 0 };
        Refuses("TreeEnsembleRegressor", a, "nodes_truenodeids");

        a = RegressorAttributes();
        a["nodes_falsenodeids"] = new long[] { -1, 0, 0 };
        Refuses("TreeEnsembleRegressor", a, "nodes_falsenodeids");

        // A child id that exists, but in another tree.
        a = RegressorAttributes();
        a["nodes_treeids"] = new long[] { 0, 1, 1 };
        Refuses("TreeEnsembleRegressor", a, "no node with that id");

        a = RegressorAttributes();
        a["target_nodeids"] = new long[] { 1, 9 };
        Refuses("TreeEnsembleRegressor", a, "does not exist");

        a = RegressorAttributes();
        a["target_treeids"] = new long[] { 0, 5 };
        Refuses("TreeEnsembleRegressor", a, "does not exist");

        // A vote on an interior node can never fire.
        a = RegressorAttributes();
        a["target_nodeids"] = new long[] { 0, 2 };
        Refuses("TreeEnsembleRegressor", a, "not a leaf");

        a = RegressorAttributes();
        a["nodes_nodeids"] = new long[] { 0, 1, 1 };
        Refuses("TreeEnsembleRegressor", a, "appears twice");
    }

    [Fact]
    public void TargetAndClassIdsOutOfRangeAreRefused()
    {
        Dictionary<string, object> a = RegressorAttributes();
        a["target_ids"] = new long[] { 0, 1 };
        Refuses("TreeEnsembleRegressor", a, "target_ids");

        a = RegressorAttributes();
        a["target_ids"] = new long[] { 0, -1 };
        Refuses("TreeEnsembleRegressor", a, "target_ids");

        Dictionary<string, object> c = ClassifierAttributes();
        c["class_ids"] = new long[] { 0, 2 };
        Refuses("TreeEnsembleClassifier", c, "class_ids");

        a = RegressorAttributes();
        a["n_targets"] = 0L;
        Refuses("TreeEnsembleRegressor", a, "n_targets");

        // A hostile width fails before anything of that size is allocated.
        a = RegressorAttributes();
        a["n_targets"] = int.MaxValue;
        Refuses("TreeEnsembleRegressor", a, "n_targets");
    }

    [Fact]
    public void CyclesAreRefused()
    {
        // The false branch of the root leads back to the root.
        Dictionary<string, object> a = RegressorAttributes();
        a["nodes_falsenodeids"] = new long[] { 0, 0, 0 };
        Refuses("TreeEnsembleRegressor", a, "cycle");

        // A longer loop: 0 -> 1 -> 2 -> 0, with a leaf (node 3) that the votes use.
        a = RegressorAttributes();
        a["nodes_treeids"] = new long[] { 0, 0, 0, 0 };
        a["nodes_nodeids"] = new long[] { 0, 1, 2, 3 };
        a["nodes_featureids"] = new long[] { 0, 0, 0, 0 };
        a["nodes_modes"] = new[] { "BRANCH_LEQ", "BRANCH_LT", "BRANCH_GT", "LEAF" };
        a["nodes_values"] = new[] { 0.5f, 0.5f, 0.5f, 0f };
        a["nodes_truenodeids"] = new long[] { 1, 2, 0, 0 };
        a["nodes_falsenodeids"] = new long[] { 3, 3, 3, 0 };
        a["target_nodeids"] = new long[] { 3, 3 };
        Refuses("TreeEnsembleRegressor", a, "cycle");
    }

    [Fact]
    public void UnknownModesAndEnumerationsAreRefused()
    {
        Dictionary<string, object> a = RegressorAttributes();
        a["nodes_modes"] = new[] { "BRANCH_SOMETIMES", "LEAF", "LEAF" };
        Refuses("TreeEnsembleRegressor", a, "BRANCH_SOMETIMES");

        a = RegressorAttributes();
        a["post_transform"] = "SQUARE";
        Refuses("TreeEnsembleRegressor", a, "post_transform");

        a = RegressorAttributes();
        a["aggregate_function"] = "MEDIAN";
        Refuses("TreeEnsembleRegressor", a, "aggregate_function");

        a = RegressorAttributes();
        a["nodes_featureids"] = new long[] { -3, 0, 0 };
        Refuses("TreeEnsembleRegressor", a, "feature");
    }

    [Fact]
    public void BaseValuesMustMatchTheTargetsOrClasses()
    {
        Dictionary<string, object> a = RegressorAttributes();
        a["base_values"] = new[] { 1f, 2f };
        Refuses("TreeEnsembleRegressor", a, "base_values");

        Dictionary<string, object> c = ClassifierAttributes();
        c["base_values"] = new[] { 1f, 2f, 3f };
        Refuses("TreeEnsembleClassifier", c, "base_values");
    }

    [Fact]
    public void AFeatureTheInputDoesNotHaveIsRefusedWhenTheNodeIsShaped()
    {
        Dictionary<string, object> a = RegressorAttributes();
        a["nodes_featureids"] = new long[] { 5, 0, 0 };
        using Session s = Create(Build("TreeEnsembleRegressor", a));
        SessionException e = Assert.Throws<SessionException>(() => RunRegressor(s, [0f, 1f]));
        Assert.Equal(SessionErrorKind.InvalidModel, e.Kind);
        Assert.Contains("feature 5", e.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void InputsOfTheWrongRankAreRefused()
    {
        var b = new ModelBuilder().ExtraOpset(Ml, 1).Input("X", 1, "N", 2, 2).Output("Y", 1, "N", 1);
        byte[] model = b.DomainNode(Ml, "TreeEnsembleRegressor", ["X"], ["Y"], RegressorAttributes().Select(kv => (kv.Key, kv.Value)).ToArray()).Build();
        using Session s = Create(model);
        using Tensor cube = Tensor.FromSpan<float>(new float[4], Shape.Create(1, 2, 2));
        Tensor[] outs = [default];
        SessionException e = Assert.Throws<SessionException>(() => s.Run(["X"], [cube], ["Y"], outs));
        Assert.Contains("1-D or 2-D", e.Message, StringComparison.Ordinal);
    }

    // ---- opset 5 ------------------------------------------------------------------------------------------------------------

    private static Dictionary<string, object> V5Attributes() => new()
    {
        ["n_targets"] = 1L,
        ["tree_roots"] = new long[] { 0 },
        ["nodes_modes"] = ModelBuilder.UInt8Tensor("nodes_modes", [0]),
        ["nodes_featureids"] = new long[] { 0 },
        ["nodes_splits"] = ModelBuilder.FloatTensor("nodes_splits", [0.5f], 1),
        ["nodes_trueleafs"] = new long[] { 1 },
        ["nodes_truenodeids"] = new long[] { 0 },
        ["nodes_falseleafs"] = new long[] { 1 },
        ["nodes_falsenodeids"] = new long[] { 1 },
        ["leaf_targetids"] = new long[] { 0, 0 },
        ["leaf_weights"] = ModelBuilder.FloatTensor("leaf_weights", [1f, 2f], 2),
    };

    [Fact]
    public void TheValidOpset5ModelRuns()
    {
        using Session s = Create(Build("TreeEnsemble", V5Attributes(), mlOpset: 5));
        Assert.Equal([1f, 2f], RunRegressor(s, [0f, 0f, 1f, 0f]));
    }

    [Fact]
    public void Opset5ReferencesOutsideTheTablesAreRefused()
    {
        Dictionary<string, object> a = V5Attributes();
        a["nodes_truenodeids"] = new long[] { 3 };
        Refuses("TreeEnsemble", a, "nodes_truenodeids", mlOpset: 5);

        a = V5Attributes();
        a["nodes_trueleafs"] = new long[] { 2 };
        Refuses("TreeEnsemble", a, "nodes_trueleafs", mlOpset: 5);

        a = V5Attributes();
        a["nodes_trueleafs"] = new long[] { 0 };
        a["nodes_truenodeids"] = new long[] { 0 }; // the root's true branch is the root itself
        Refuses("TreeEnsemble", a, "cycle", mlOpset: 5);

        a = V5Attributes();
        a["tree_roots"] = new long[] { 4 };
        Refuses("TreeEnsemble", a, "tree_roots", mlOpset: 5);

        a = V5Attributes();
        a["leaf_targetids"] = new long[] { 0, 1 };
        Refuses("TreeEnsemble", a, "leaf_targetids", mlOpset: 5);

        a = V5Attributes();
        a["nodes_featureids"] = new long[] { 0, 0 };
        Refuses("TreeEnsemble", a, "nodes_truenodeids", mlOpset: 5);

        a = V5Attributes();
        a["nodes_modes"] = ModelBuilder.UInt8Tensor("nodes_modes", [9]);
        Refuses("TreeEnsemble", a, "nodes_modes", mlOpset: 5);

        a = V5Attributes();
        a["nodes_modes"] = ModelBuilder.UInt8Tensor("nodes_modes", [0, 0]);
        Refuses("TreeEnsemble", a, "nodes_modes", mlOpset: 5);

        a = V5Attributes();
        a["post_transform"] = 9L;
        Refuses("TreeEnsemble", a, "post_transform", mlOpset: 5);

        a = V5Attributes();
        a["aggregate_function"] = 7L;
        Refuses("TreeEnsemble", a, "aggregate_function", mlOpset: 5);
    }

    [Fact]
    public void Opset5MembershipSetsMustMatchTheMembershipNodes()
    {
        // A BRANCH_MEMBER root with no membership_values at all, then one with a set too many.
        Dictionary<string, object> a = V5Attributes();
        a["nodes_modes"] = ModelBuilder.UInt8Tensor("nodes_modes", [6]);
        Refuses("TreeEnsemble", a, "membership", mlOpset: 5);

        a = V5Attributes();
        a["membership_values"] = ModelBuilder.FloatTensor("membership_values", [1f, float.NaN], 2);
        Refuses("TreeEnsemble", a, "membership_values", mlOpset: 5);

        // Attribute tensors that disagree in element type.
        a = V5Attributes();
        a["leaf_weights"] = ModelBuilder.DoubleTensor("leaf_weights", [0.0, 0.0]);
        Refuses("TreeEnsemble", a, "same element type", mlOpset: 5);
    }

    [Fact]
    public void Opset5AttributeTensorsMustMatchTheInputType()
    {
        using Session s = Create(Build("TreeEnsemble", V5Attributes(), mlOpset: 5, xType: 11));
        using Tensor x = Tensor.FromSpan<double>(new double[2], Shape.Create(1, 2));
        Tensor[] outs = [default];
        SessionException e = Assert.Throws<SessionException>(() => s.Run(["X"], [x], ["Y"], outs));
        Assert.Contains("match", e.Message, StringComparison.Ordinal);
    }

    // ---- what is not supported, said clearly ------------------------------------------------------------------------------

    [Fact]
    public void StringClassLabelsAreRefusedWithAdvice()
    {
        Dictionary<string, object> c = ClassifierAttributes();
        c.Remove("classlabels_int64s");
        c["classlabels_strings"] = new[] { "no", "yes" };
        SessionException e = Refuses("TreeEnsembleClassifier", c, "string class labels");
        Assert.Equal(SessionErrorKind.Unsupported, e.Kind);
        Assert.Contains("integer labels", e.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void ZipMapIsRefusedWithAdviceNamingTheExporterOptions()
    {
        byte[] model = new ModelBuilder().ExtraOpset(Ml, 1).Input("X", 1, "N", 2).Output("Y", 1, "N", 2)
            .DomainNode(Ml, "ZipMap", ["X"], ["Y"], ("classlabels_int64s", new long[] { 0, 1 })).Build();
        SessionException e = Assert.Throws<SessionException>(() => Create(model).Dispose());
        Assert.Equal(SessionErrorKind.Unsupported, e.Kind);
        Assert.Contains("ZipMap", e.Message, StringComparison.Ordinal);
        Assert.Contains("zipmap", e.Message, StringComparison.Ordinal);
    }

    // ---- documented behaviour that ONNX Runtime does not settle (docs/ops-ml.md) ----------------------------------------------

    private static (long[] Labels, float[] Scores) RunClassifier(Dictionary<string, object> attributes, float[] x)
    {
        using Session s = Create(Build("TreeEnsembleClassifier", attributes));
        using Tensor input = Tensor.FromSpan<float>(x, Shape.Create(x.Length / 2, 2));
        Tensor[] outs = new Tensor[2];
        s.Run(["X"], [input], ["Y", "Z"], outs);
        try
        {
            return (outs[0].Data<long>().ToArray(), outs[1].Data<float>().ToArray());
        }
        finally
        {
            outs[0].Dispose();
            outs[1].Dispose();
        }
    }

    [Fact]
    public void ProbitIsTheInverseNormalDistribution()
    {
        Assert.Equal(0.0, TreePostTransform.Probit(0.5));
        Assert.Equal(1.959963984540054, TreePostTransform.Probit(0.975), 12);
        Assert.Equal(-1.959963984540054, TreePostTransform.Probit(0.025), 12);
        Assert.Equal(-6.361340902404056, TreePostTransform.Probit(1e-10), 9);
        Assert.Equal(double.NegativeInfinity, TreePostTransform.Probit(0.0));
        Assert.Equal(double.PositiveInfinity, TreePostTransform.Probit(1.0));
        Assert.True(double.IsNaN(TreePostTransform.Probit(1.5)));
        Assert.True(double.IsNaN(TreePostTransform.Probit(-0.1)));
        Assert.True(double.IsNaN(TreePostTransform.Probit(double.NaN)));
    }

    [Fact]
    public void BinaryFormScoresAndLabelsFollowTheDocumentedRules()
    {
        // Votes 0.25 (x0 <= 0.5) and 0.75 (otherwise), all for class 0, probabilities: scores are [1 - s, s] and the label is s > 0.5.
        (long[] labels, float[] z) = RunClassifier(ClassifierAttributes(), [0f, 0f, 1f, 0f]);
        Assert.Equal([10L, 20L], labels);
        Assert.Equal([0.75f, 0.25f, 0.25f, 0.75f], z);

        // LOGISTIC gives [sigmoid(-s), sigmoid(s)]; the label still compares s with 0.5.
        Dictionary<string, object> a = ClassifierAttributes();
        a["post_transform"] = "LOGISTIC";
        (labels, z) = RunClassifier(a, [0f, 0f, 1f, 0f]);
        Assert.Equal([10L, 20L], labels);
        Assert.Equal(1f / (1f + MathF.Exp(0.25f)), z[0], 6);
        Assert.Equal(1f / (1f + MathF.Exp(-0.25f)), z[1], 6);

        // PROBIT: the first score is probit(s), the second its complement.
        a["post_transform"] = "PROBIT";
        (_, z) = RunClassifier(a, [0f, 0f]);
        Assert.Equal(TreePostTransform.Probit(0.25f), z[0], 5);
        Assert.Equal(-z[0], z[1]);

        // A base value is added to the score of a row that received a vote.
        a = ClassifierAttributes();
        a["base_values"] = new[] { 0.5f };
        (labels, z) = RunClassifier(a, [0f, 0f]);
        Assert.Equal(0.25f, z[0]);
        Assert.Equal(0.75f, z[1]);
        Assert.Equal([20L], labels);

        // Negative weights: scores are [-s, s] and the label is s > 0.
        a = ClassifierAttributes();
        a["class_weights"] = new[] { -0.25f, 0.75f };
        (labels, z) = RunClassifier(a, [0f, 0f, 1f, 0f]);
        Assert.Equal([10L, 20L], labels);
        Assert.Equal([0.25f, -0.25f, -0.75f, 0.75f], z);
    }

    [Fact]
    public void TwoClassesWithVotesForBothTakeTheHigherScore()
    {
        // ONNX Runtime 1.31.1 labels such a row class 1 whenever the second score is positive; the documented rule is the argmax.
        Dictionary<string, object> a = ClassifierAttributes();
        a["class_treeids"] = new long[] { 0, 0, 0, 0 };
        a["class_nodeids"] = new long[] { 1, 1, 2, 2 };
        a["class_ids"] = new long[] { 0, 1, 0, 1 };
        a["class_weights"] = new[] { 0.8f, 0.2f, 0.3f, 0.7f };
        (long[] labels, float[] z) = RunClassifier(a, [0f, 0f, 1f, 0f]);
        Assert.Equal([10L, 20L], labels);
        Assert.Equal([0.8f, 0.2f, 0.3f, 0.7f], z);
    }

    [Fact]
    public void ARowNoClassScoredTakesTheFirstLabel()
    {
        Dictionary<string, object> a = ClassifierAttributes();
        a["classlabels_int64s"] = new long[] { 5, 6, 7 };
        a["class_ids"] = new long[] { 1, 2 };
        a["class_treeids"] = new long[] { 0, 0 };
        a["class_nodeids"] = new long[] { 1, 1 };
        a["class_weights"] = new[] { 0.5f, 0.5f };
        // x0 <= 0.5 reaches node 1 (votes for classes 1 and 2, tie: the first wins); x0 > 0.5 reaches node 2, which has no votes.
        (long[] labels, float[] z) = RunClassifier(a, [0f, 0f, 1f, 0f]);
        Assert.Equal([6L, 5L], labels);
        Assert.Equal([0f, 0.5f, 0.5f, 0f, 0f, 0f], z);
    }

    [Fact]
    public void SeveralVotesOfOneLeafForOneTargetAreSummed()
    {
        Dictionary<string, object> a = RegressorAttributes();
        a["target_treeids"] = new long[] { 0, 0, 0 };
        a["target_nodeids"] = new long[] { 1, 1, 2 };
        a["target_ids"] = new long[] { 0, 0, 0 };
        a["target_weights"] = new[] { 1f, 5f, 2f };
        using Session s = Create(Build("TreeEnsembleRegressor", a));
        Assert.Equal([6f, 2f], RunRegressor(s, [0f, 0f, 1f, 0f]));
    }

    [Fact]
    public void IntegerInputsAreComparedAsNumbers()
    {
        byte[] model = new ModelBuilder().ExtraOpset(Ml, 1).Input("X", 7, "N", 2).Output("Y", 1, "N", 1)
            .DomainNode(Ml, "TreeEnsembleRegressor", ["X"], ["Y"], RegressorAttributes().Select(kv => (kv.Key, kv.Value)).ToArray()).Build();
        using Session s = Create(model);
        using Tensor x = Tensor.FromSpan<long>([0L, 0L, 1L, 0L], Shape.Create(2, 2));
        Tensor[] outs = new Tensor[1];
        s.Run(["X"], [x], ["Y"], outs);
        Assert.Equal([1f, 2f], outs[0].Data<float>().ToArray());
        outs[0].Dispose();
    }

    // ---- a bounded smoke fuzz of the attribute checks ------------------------------------------------------------------------

    private static readonly long[] AwkwardLongs = [-1, 0, 1, 2, 3, 4, 100, int.MaxValue, long.MaxValue, long.MinValue, 1L << 40];
    private static readonly float[] AwkwardFloats = [float.NaN, float.PositiveInfinity, float.NegativeInfinity, 0f, -0f, 1e30f, -1e30f, float.Epsilon];
    private static readonly string[] Modes = ["LEAF", "BRANCH_LEQ", "BRANCH_LT", "BRANCH_GTE", "BRANCH_GT", "BRANCH_EQ", "BRANCH_NEQ", "", "junk"];

    private static void Mutate(Dictionary<string, object> attributes, Random random)
    {
        string[] keys = attributes.Keys.ToArray();
        for (int m = random.Next(1, 4); m > 0; m--)
        {
            string key = keys[random.Next(keys.Length)];
            if (!attributes.TryGetValue(key, out object? value))
            {
                continue;
            }

            int action = random.Next(5);
            switch (value)
            {
                case long[] ls:
                    if (action == 0 && ls.Length > 0) { attributes[key] = ls[..random.Next(ls.Length)]; }
                    else if (action == 1) { attributes[key] = ls.Append(AwkwardLongs[random.Next(AwkwardLongs.Length)]).ToArray(); }
                    else if (action == 2) { attributes.Remove(key); }
                    else if (ls.Length > 0) { ls = (long[])ls.Clone(); ls[random.Next(ls.Length)] = AwkwardLongs[random.Next(AwkwardLongs.Length)]; attributes[key] = ls; }
                    break;
                case float[] fs:
                    if (action == 0 && fs.Length > 0) { attributes[key] = fs[..random.Next(fs.Length)]; }
                    else if (action == 1) { attributes[key] = fs.Append(1f).ToArray(); }
                    else if (action == 2) { attributes.Remove(key); }
                    else if (fs.Length > 0) { fs = (float[])fs.Clone(); fs[random.Next(fs.Length)] = AwkwardFloats[random.Next(AwkwardFloats.Length)]; attributes[key] = fs; }
                    break;
                case string[] ss:
                    if (action == 0 && ss.Length > 0) { attributes[key] = ss[..random.Next(ss.Length)]; }
                    else if (action == 2) { attributes.Remove(key); }
                    else if (ss.Length > 0) { ss = (string[])ss.Clone(); ss[random.Next(ss.Length)] = Modes[random.Next(Modes.Length)]; attributes[key] = ss; }
                    break;
                case long:
                    attributes[key] = action == 2 ? (object)"junk" : AwkwardLongs[random.Next(AwkwardLongs.Length)];
                    break;
                case int:
                    attributes[key] = AwkwardLongs[random.Next(AwkwardLongs.Length)];
                    break;
            }
        }
    }

    [Fact]
    public void MutatedAttributesOnlyEverGiveTypedErrors()
    {
        var random = new Random(20261202);
        int accepted = 0, refused = 0;
        for (int trial = 0; trial < 6000; trial++)
        {
            int kind = trial % 3;
            string op = kind == 0 ? "TreeEnsembleRegressor" : kind == 1 ? "TreeEnsembleClassifier" : "TreeEnsemble";
            Dictionary<string, object> a = kind == 0 ? RegressorAttributes() : kind == 1 ? ClassifierAttributes() : V5Attributes();
            Mutate(a, random);
            byte[] model;
            try
            {
                model = Build(op, a, kind == 2 ? 5 : 1);
            }
            catch (Exception e) when (e is ArgumentException or InvalidCastException)
            {
                continue; // a mutation the test's own model writer cannot express
            }

            try
            {
                using Session s = Create(model);
                using Tensor x = Tensor.FromSpan<float>([0f, 1f, float.NaN, 2f], Shape.Create(2, 2));
                Tensor[] outs = new Tensor[kind == 1 ? 2 : 1];
                s.Run(["X"], [x], kind == 1 ? ["Y", "Z"] : ["Y"], outs);
                foreach (Tensor o in outs)
                {
                    o.Dispose();
                }

                accepted++;
            }
            catch (SessionException)
            {
                refused++;
            }
            catch (RecursiveAI.OneModel.Onnx.OnnxImportException)
            {
                refused++;
            }
        }

        // Both outcomes occurred, so the mutations were neither all harmless nor all fatal.
        Assert.True(accepted > 100 && refused > 1000, $"accepted {accepted}, refused {refused}");
    }
}
