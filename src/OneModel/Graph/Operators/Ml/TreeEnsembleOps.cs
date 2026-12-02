using System;
using System.Numerics;
using RecursiveAI.OneModel.Graph.Runtime;
using RecursiveAI.OneModel.Tensors;

namespace RecursiveAI.OneModel.Graph.Operators.Ml;

// ai.onnx.ml tree ensembles: TreeEnsembleRegressor and TreeEnsembleClassifier (opsets 1 and 3) and TreeEnsemble (opset 5).
// docs/ops-ml.md is the normative text: attributes, accumulation order, the classifier's output rules and the limits.
//
// Rows are independent, so they are split into chunks of RowsPerChunk rows (a constant) and each chunk writes only its own rows:
// results never depend on the thread count. Within a row the trees are summed in tree order and a leaf's votes in attribute
// order, in the accumulator type of the input (float for float, double for double), with plain IEEE additions, so the same bits come
// out on every machine. Only PROBIT (it needs the BCL's logarithm) and, for opset 5, any post transform on a double input are
// outside that promise, and those kernels say they are not exact.

/// <summary>The registrations of the ai.onnx.ml tree operators and ZipMap.</summary>
internal static class TreeEnsembleOps
{
    public const string Domain = "ai.onnx.ml";

    public static readonly OpDef[] Defs =
    [
        new("TreeEnsembleRegressor", 1, int.MaxValue, static n => new TreeRegressorKernel(n), Domain),
        new("TreeEnsembleClassifier", 1, int.MaxValue, static n => new TreeClassifierKernel(n), Domain),
        new("TreeEnsemble", 5, int.MaxValue, static n => new TreeEnsembleKernel(n), Domain),
        new("ZipMap", 1, int.MaxValue, static n => new ZipMapKernel(n), Domain),
    ];
}

/// <summary>Per-thread scratch rows for the tree kernels; grown on first use and then reused, so steady-state runs allocate nothing.</summary>
internal static class TreeScratch<TAcc>
    where TAcc : unmanaged
{
    [ThreadStatic]
    private static TAcc[]? t_acc;

    [ThreadStatic]
    private static bool[]? t_has;

    [ThreadStatic]
    private static float[]? t_floats;

    [ThreadStatic]
    private static double[]? t_doubles;

    public static Span<TAcc> Acc(int n)
    {
        TAcc[]? a = t_acc;
        if (a is null || a.Length < n)
        {
            t_acc = a = new TAcc[n];
        }

        return a.AsSpan(0, n);
    }

    public static Span<bool> Has(int n)
    {
        bool[]? a = t_has;
        if (a is null || a.Length < n)
        {
            t_has = a = new bool[n];
        }

        return a.AsSpan(0, n);
    }

    public static Span<float> Floats(int n)
    {
        float[]? a = t_floats;
        if (a is null || a.Length < n)
        {
            t_floats = a = new float[n];
        }

        return a.AsSpan(0, n);
    }

    public static Span<double> Doubles(int n)
    {
        double[]? a = t_doubles;
        if (a is null || a.Length < n)
        {
            t_doubles = a = new double[n];
        }

        return a.AsSpan(0, n);
    }
}

/// <summary>What the three tree operators share: the checked ensemble, input checking and the row-chunk loop.</summary>
internal abstract class TreeKernelBase : OpKernel
{
    /// <summary>Rows per chunk. A constant, so chunking never depends on the thread count.</summary>
    protected const int RowsPerChunk = 32;

    protected TreeKernelBase(TreeEnsembleModel model)
    {
        Model = model;
    }

    protected TreeEnsembleModel Model { get; }

    /// <summary>Checks the input's element type and shape; returns rows and features.</summary>
    protected void CheckInput(InferContext ctx, bool allowIntegers, out int rows, out int features)
    {
        if (!ctx.HasInput(0))
        {
            throw ctx.Fail("expects one input X");
        }

        DType t = ctx.InputType(0);
        bool ok = t is DType.F32 or DType.F64 || (allowIntegers && t is DType.I32 or DType.I64);
        if (!ok)
        {
            throw ctx.Unsupported($"input element type {t} is not supported (float32 and float64{(allowIntegers ? ", int32 and int64" : string.Empty)})");
        }

        Shape s = ctx.InputShape(0);
        if (s.Rank is not (1 or 2))
        {
            throw ctx.Fail($"the input {s} must be 1-D or 2-D: the trees only work on [N, F] (or [F]) data");
        }

        features = s[s.Rank - 1];
        rows = s.Rank == 2 ? s[0] : 1;
        if (features < Model.FeaturesNeeded)
        {
            throw ctx.Fail($"the trees read feature {Model.FeaturesNeeded - 1}, but the input {s} has only {features} features");
        }
    }

    protected static int ChunksFor(int rows) => (rows + RowsPerChunk - 1) / RowsPerChunk;
}

/// <summary>Sums, averages or takes the extreme of the leaf values per target.</summary>
internal static class TreeAccumulate
{
    /// <summary>Evaluates every tree on one row. After the call <paramref name="has"/> says which targets got at least one vote.</summary>
    public static void Row<TX, TAcc>(TreeEnsembleModel m, ReadOnlySpan<TX> row, LeafAggregate agg, Span<TAcc> acc, Span<bool> has)
        where TX : unmanaged, INumberBase<TX>
        where TAcc : unmanaged, IFloatingPointIeee754<TAcc>
    {
        acc.Clear();
        has.Clear();
        int[] roots = m.Roots;
        for (int t = 0; t < roots.Length; t++)
        {
            int leaf = m.FindLeaf(roots[t], row);
            for (int v = m.LeafStart[leaf], end = m.LeafStart[leaf + 1]; v < end; v++)
            {
                int target = m.VoteTarget[v];
                TAcc w = TAcc.CreateTruncating(m.VoteWeight[v]);
                switch (agg)
                {
                    case LeafAggregate.Min:
                        if (!has[target] || w < acc[target])
                        {
                            acc[target] = w;
                        }

                        break;
                    case LeafAggregate.Max:
                        if (!has[target] || w > acc[target])
                        {
                            acc[target] = w;
                        }

                        break;
                    default:
                        acc[target] += w;
                        break;
                }

                has[target] = true;
            }
        }
    }
}

// ---- TreeEnsembleRegressor ----------------------------------------------------------------------------------------------------

internal sealed class TreeRegressorKernel : TreeKernelBase
{
    private readonly LeafAggregate _aggregate;
    private readonly PostTransform _post;
    private readonly double[] _base;

    public TreeRegressorKernel(NodeInfo node)
        : base(Build(node, out LeafAggregate aggregate, out PostTransform post, out double[] baseValues))
    {
        _aggregate = aggregate;
        _post = post;
        _base = baseValues;
    }

    private static TreeEnsembleModel Build(NodeInfo node, out LeafAggregate aggregate, out PostTransform post, out double[] baseValues)
    {
        if (!node.Has("n_targets"))
        {
            throw node.Error("required attribute 'n_targets' is missing");
        }

        long targets = node.GetInt("n_targets", 0);
        if (targets < 1 || targets > TreeEnsembleModel.MaxTargets)
        {
            throw node.Error($"n_targets is {targets}; it must be between 1 and {TreeEnsembleModel.MaxTargets}");
        }

        aggregate = ParseAggregate(node);
        post = ParsePost(node);
        TreeEnsembleModel m = TreeEnsembleModel.FromLegacy(node, classifier: false, (int)targets);
        baseValues = TreeEnsembleModel.Reals(node, "base_values", -1, required: false) ?? [];
        if (baseValues.Length != 0 && baseValues.Length != targets)
        {
            throw node.Error($"base_values has {baseValues.Length} entries; it must have n_targets = {targets} or none");
        }

        return m;
    }

    internal static LeafAggregate ParseAggregate(NodeInfo node)
    {
        switch (node.GetString("aggregate_function", "SUM"))
        {
            case "SUM": return LeafAggregate.Sum;
            case "AVERAGE": return LeafAggregate.Average;
            case "MIN": return LeafAggregate.Min;
            case "MAX": return LeafAggregate.Max;
            case var other: throw node.Error($"aggregate_function is '{other}'; expected SUM, AVERAGE, MIN or MAX");
        }
    }

    internal static PostTransform ParsePost(NodeInfo node)
    {
        string name = node.GetString("post_transform", "NONE");
        if (!TreePostTransform.TryParse(name, out PostTransform p))
        {
            throw node.Error($"post_transform is '{name}'; expected NONE, SOFTMAX, LOGISTIC, SOFTMAX_ZERO or PROBIT");
        }

        return p;
    }

    // Every step is an IEEE operation or our own polynomial; PROBIT uses the BCL's log and sqrt.
    public override bool SupportsExact => _post != PostTransform.Probit;

    public override void Infer(InferContext ctx)
    {
        CheckInput(ctx, allowIntegers: true, out int rows, out _);
        ctx.SetOutput(0, DType.F32, Shape.Create(rows, Model.Targets));
    }

    public override void Run(in OpRun run)
    {
        Tensor x = run.Inputs[0], y = run.Outputs[0];
        int rows = y.Shape[0];
        int features = x.Shape[x.Rank - 1];
        switch (x.DType)
        {
            case DType.F32: Go<float, float>(run, x, y, rows, features); break;
            case DType.F64: Go<double, double>(run, x, y, rows, features); break;
            case DType.I32: Go<int, float>(run, x, y, rows, features); break;
            case DType.I64: Go<long, float>(run, x, y, rows, features); break;
            default: throw new InvalidOperationException($"Element type {x.DType} reached the kernel although inference rejects it.");
        }
    }

    private void Go<TX, TAcc>(in OpRun run, Tensor x, Tensor y, int rows, int features)
        where TX : unmanaged, INumberBase<TX>
        where TAcc : unmanaged, IFloatingPointIeee754<TAcc>
    {
        var work = new Work<TX, TAcc> { Kernel = this, X = x, Y = y, Rows = rows, Features = features };
        Chunked.Run(work, ChunksFor(rows), run.Threads);
    }

    private struct Work<TX, TAcc> : IChunkWork
        where TX : unmanaged, INumberBase<TX>
        where TAcc : unmanaged, IFloatingPointIeee754<TAcc>
    {
        public TreeRegressorKernel Kernel;
        public Tensor X, Y;
        public int Rows, Features;

        public void RunChunk(int chunk)
        {
            TreeRegressorKernel k = Kernel;
            TreeEnsembleModel m = k.Model;
            int targets = m.Targets;
            int first = chunk * RowsPerChunk, last = Math.Min(Rows, first + RowsPerChunk);
            ReadOnlySpan<TX> x = X.Data<TX>();
            Span<float> y = Y.MutableData<float>();
            Span<TAcc> acc = TreeScratch<TAcc>.Acc(targets);
            Span<bool> has = TreeScratch<TAcc>.Has(targets);
            TAcc trees = TAcc.CreateTruncating(m.TreeCount);
            for (int r = first; r < last; r++)
            {
                TreeAccumulate.Row(m, x.Slice(r * Features, Features), k._aggregate, acc, has);
                Span<float> outRow = y.Slice(r * targets, targets);
                for (int t = 0; t < targets; t++)
                {
                    TAcc v = acc[t];
                    if (k._aggregate == LeafAggregate.Average)
                    {
                        v /= trees;
                    }

                    // The base value goes to every target of a single-target model, and otherwise to the targets that received a vote.
                    if (k._base.Length > 0 && (has[t] || targets == 1))
                    {
                        v += TAcc.CreateTruncating(k._base[t]);
                    }

                    outRow[t] = float.CreateTruncating(v);
                }

                TreePostTransform.Apply(k._post, outRow);
            }
        }
    }
}

// ---- TreeEnsembleClassifier ---------------------------------------------------------------------------------------------------

internal sealed class TreeClassifierKernel : TreeKernelBase
{
    private readonly PostTransform _post;
    private readonly double[] _base;
    private readonly long[] _labels;

    // Set when the labels are strings: the class index is computed as for integer labels, and the label output (a packed string
    // tensor, whose size depends on which labels win) is built by Run once every row is classified.
    private readonly ReadOnlyMemory<byte>[]? _stringLabels;
    private readonly string _describe;

    // The two-class layouts the common exporters write: every vote for class 0 (one score per leaf) is the "binary" form; every vote
    // for class 1 is the "second class only" form. See docs/ops-ml.md.
    private readonly bool _binary;
    private readonly bool _onlySecond;

    public TreeClassifierKernel(NodeInfo node)
        : base(Build(node, out PostTransform post, out double[] baseValues, out long[] labels, out ReadOnlyMemory<byte>[]? stringLabels))
    {
        _post = post;
        _base = baseValues;
        _labels = labels;
        _stringLabels = stringLabels;
        _describe = node.Describe();
        int c = labels.Length;
        _binary = c == 2 && Model.TargetVoted[0] && !Model.TargetVoted[1];
        _onlySecond = c == 2 && !Model.TargetVoted[0] && Model.TargetVoted[1];
    }

    private static TreeEnsembleModel Build(NodeInfo node, out PostTransform post, out double[] baseValues, out long[] labels,
        out ReadOnlyMemory<byte>[]? stringLabels)
    {
        IrAttr? l = node.Find("classlabels_int64s"), strings = node.Find("classlabels_strings");
        stringLabels = null;
        if (l is not null && strings is not null)
        {
            throw node.Error("both 'classlabels_int64s' and 'classlabels_strings' are present; a classifier has one kind of label");
        }

        if (strings is not null)
        {
            if (strings.Type != IrAttributeType.Texts)
            {
                throw node.Error($"attribute 'classlabels_strings' is {strings.Type}, expected a list of strings");
            }

            stringLabels = strings.Texts.AsSpan().ToArray();
            if (stringLabels.Length == 0 || stringLabels.Length > TreeEnsembleModel.MaxTargets)
            {
                throw node.Error($"classlabels_strings has {stringLabels.Length} entries; it needs between 1 and {TreeEnsembleModel.MaxTargets}");
            }

            // The kernel works on class indices; the strings are looked up when the output is written.
            labels = new long[stringLabels.Length];
            for (int i = 0; i < labels.Length; i++)
            {
                labels[i] = i;
            }
        }
        else
        {
            if (l is null)
            {
                throw node.Error("one of 'classlabels_int64s' and 'classlabels_strings' is required");
            }

            if (l.Type != IrAttributeType.Wholes)
            {
                throw node.Error($"attribute 'classlabels_int64s' is {l.Type}, expected a list of integers");
            }

            labels = l.Wholes.AsSpan().ToArray();
            if (labels.Length == 0 || labels.Length > TreeEnsembleModel.MaxTargets)
            {
                throw node.Error($"classlabels_int64s has {labels.Length} entries; it needs between 1 and {TreeEnsembleModel.MaxTargets}");
            }
        }

        post = TreeRegressorKernel.ParsePost(node);
        TreeEnsembleModel m = TreeEnsembleModel.FromLegacy(node, classifier: true, labels.Length);
        baseValues = TreeEnsembleModel.Reals(node, "base_values", -1, required: false) ?? [];
        int c = labels.Length;
        if (baseValues.Length != 0 && baseValues.Length != c && !(c == 2 && baseValues.Length == 1))
        {
            throw node.Error($"base_values has {baseValues.Length} entries; it must have one per class ({c}) or none");
        }

        return m;
    }

    public override bool SupportsExact => _post != PostTransform.Probit;

    // String labels make the size of output 0 depend on which classes win, so the kernel allocates its outputs itself.
    public override bool OutputsDataDependent => _stringLabels is not null;

    public override bool OutputIsText(int output) => output == 0 && _stringLabels is not null;

    public override void Infer(InferContext ctx)
    {
        if (_stringLabels is not null)
        {
            throw new InvalidOperationException("A classifier with string labels is shaped when it runs.");
        }

        CheckInput(ctx, allowIntegers: true, out int rows, out _);
        ctx.SetOutput(0, DType.I64, Shape.Create(rows));
        if (ctx.OutputCount > 1)
        {
            ctx.SetOutput(1, DType.F32, Shape.Create(rows, Model.Targets));
        }
    }

    public override void Run(in OpRun run)
    {
        Tensor x = run.Inputs[0];
        if (_stringLabels is null)
        {
            Dispatch(run, x, run.Outputs[0].Shape[0], run.Outputs[0], run.Outputs.Length > 1 ? run.Outputs[1] : default);
            return;
        }

        // The same checks Infer makes for the other form, made here because this kernel is not asked to infer.
        if (x.DType is not (DType.F32 or DType.F64 or DType.I32 or DType.I64) || x.Rank is not (1 or 2))
        {
            throw new SessionException(SessionErrorKind.InvalidInput,
                $"{_describe}: the input must be a 1-D or 2-D float32, float64, int32 or int64 tensor, not {x.DType} {x.Shape}");
        }

        int features = x.Shape[x.Rank - 1], rows = x.Rank == 2 ? x.Shape[0] : 1;
        if (features < Model.FeaturesNeeded)
        {
            throw new SessionException(SessionErrorKind.InvalidInput,
                $"{_describe}: the trees read feature {Model.FeaturesNeeded - 1}, but the input {x.Shape} has only {features} features");
        }

        Tensor index = run.Scratch(DType.I64, Shape.Create(rows));
        Tensor scores = run.Outputs.Length > 1 ? run.AllocateOutput(1, DType.F32, Shape.Create(rows, Model.Targets)) : default;
        Dispatch(run, x, rows, index, scores);

        ReadOnlySpan<long> picked = index.Data<long>();
        long bytes = 0;
        foreach (long c in picked)
        {
            bytes += _stringLabels[(int)c].Length;
        }

        Shape shape = Shape.Create(rows);
        Tensor packed = run.AllocateOutput(0, DType.U8, Shape.Create(PackedStrings.StringTensorSize(shape, bytes)));
        Span<byte> b = packed.MutableData<byte>();
        StringLayout layout = PackedStrings.WriteStringHeader(b, shape, (int)bytes);
        int at = layout.DataAt;
        for (int r = 0; r < picked.Length; r++)
        {
            ReadOnlyMemory<byte> label = _stringLabels[(int)picked[r]];
            label.Span.CopyTo(b.Slice(at));
            System.Buffers.Binary.BinaryPrimitives.WriteInt32LittleEndian(b.Slice(layout.LengthsAt + (4 * r)), label.Length);
            at += label.Length;
        }
    }

    private void Dispatch(in OpRun run, Tensor x, int rows, Tensor labels, Tensor scores)
    {
        int features = x.Shape[x.Rank - 1];
        switch (x.DType)
        {
            case DType.F32: Go<float, float>(run, x, rows, features, labels, scores); break;
            case DType.F64: Go<double, double>(run, x, rows, features, labels, scores); break;
            case DType.I32: Go<int, float>(run, x, rows, features, labels, scores); break;
            case DType.I64: Go<long, float>(run, x, rows, features, labels, scores); break;
            default: throw new InvalidOperationException($"Element type {x.DType} reached the kernel although inference rejects it.");
        }
    }

    private void Go<TX, TAcc>(in OpRun run, Tensor x, int rows, int features, Tensor labels, Tensor scores)
        where TX : unmanaged, INumberBase<TX>
        where TAcc : unmanaged, IFloatingPointIeee754<TAcc>
    {
        var work = new Work<TX, TAcc>
        {
            Kernel = this,
            X = x,
            Labels = labels,
            Scores = scores,
            Rows = rows,
            Features = features,
        };
        Chunked.Run(work, ChunksFor(rows), run.Threads);
    }

    private struct Work<TX, TAcc> : IChunkWork
        where TX : unmanaged, INumberBase<TX>
        where TAcc : unmanaged, IFloatingPointIeee754<TAcc>
    {
        public TreeClassifierKernel Kernel;
        public Tensor X, Labels, Scores;
        public int Rows, Features;

        public void RunChunk(int chunk)
        {
            TreeClassifierKernel k = Kernel;
            TreeEnsembleModel m = k.Model;
            int classes = m.Targets;
            int first = chunk * RowsPerChunk, last = Math.Min(Rows, first + RowsPerChunk);
            ReadOnlySpan<TX> x = X.Data<TX>();
            Span<long> labels = Labels.MutableData<long>();
            bool wantScores = !Scores.IsEmpty;
            Span<float> scores = wantScores ? Scores.MutableData<float>() : default;
            Span<TAcc> acc = TreeScratch<TAcc>.Acc(classes);
            Span<bool> has = TreeScratch<TAcc>.Has(classes);
            Span<float> scratchRow = TreeScratch<TAcc>.Floats(classes);
            for (int r = first; r < last; r++)
            {
                TreeAccumulate.Row(m, x.Slice(r * Features, Features), LeafAggregate.Sum, acc, has);
                Span<float> z = wantScores ? scores.Slice(r * classes, classes) : scratchRow;
                labels[r] = k._labels[k.Score(acc, has, z)];
            }
        }
    }

    // Turns the summed votes of one row into the class scores z and returns the index of the winning class. The rules were settled
    // against ONNX Runtime 1.31.1 and are written out in docs/ops-ml.md.
    private int Score<TAcc>(Span<TAcc> acc, Span<bool> has, Span<float> z)
        where TAcc : unmanaged, IFloatingPointIeee754<TAcc>
    {
        int c = Model.Targets;

        // Base values: in the binary form only the one score (when it received a vote); with one value per class, to every class
        // (which then all count as scored); a single value for two classes goes to class 0 when it received a vote.
        if (_base.Length > 0)
        {
            if (_binary || _base.Length != c)
            {
                if (has[0])
                {
                    acc[0] += TAcc.CreateTruncating(_base[0]);
                }
            }
            else
            {
                for (int i = 0; i < c; i++)
                {
                    acc[i] += TAcc.CreateTruncating(_base[i]);
                    has[i] = true;
                }
            }
        }

        // Positive weights are probabilities: the second class's score is then compared with 0.5, otherwise with 0.
        float threshold = Model.WeightsNonNegative ? 0.5f : 0f;

        if (_binary)
        {
            float s = float.CreateTruncating(acc[0]);
            switch (_post)
            {
                case PostTransform.Logistic:
                    z[0] = TreePostTransform.Logistic(-s);
                    z[1] = TreePostTransform.Logistic(s);
                    break;
                case PostTransform.Probit:
                    // The first score is the probit of the vote sum. The second is its complement under the probit link,
                    // probit(1 - s) = -probit(s); ONNX Runtime leaves it unset.
                    z[0] = (float)TreePostTransform.Probit(s);
                    z[1] = -z[0];
                    break;
                default:
                    // SOFTMAX and SOFTMAX_ZERO have nothing to normalise over in this form and leave the scores as they are.
                    z[0] = Model.WeightsNonNegative ? 1f - s : -s;
                    z[1] = s;
                    break;
            }

            return s > threshold ? 1 : 0;
        }

        for (int i = 0; i < c; i++)
        {
            z[i] = float.CreateTruncating(acc[i]);
        }

        int label = 0;
        if (_onlySecond)
        {
            label = z[1] > threshold ? 1 : 0;
        }
        else
        {
            // Highest raw score among the classes that were scored; the first one wins a tie. No class scored: class 0.
            bool found = false;
            for (int i = 0; i < c; i++)
            {
                if (has[i] && (!found || z[i] > z[label]))
                {
                    label = i;
                    found = true;
                }
            }
        }

        TreePostTransform.Apply(_post, z.Slice(0, c));
        return label;
    }
}

// ---- TreeEnsemble (opset 5) ---------------------------------------------------------------------------------------------------

internal sealed class TreeEnsembleKernel : TreeKernelBase
{
    private readonly LeafAggregate _aggregate;
    private readonly PostTransform _post;
    private readonly DType _type;

    public TreeEnsembleKernel(NodeInfo node)
        : base(TreeEnsembleModel.FromV5(node, out _, out DType type, out LeafAggregate aggregate, out PostTransform post))
    {
        _type = type;
        _aggregate = aggregate;
        _post = post;
    }

    // Float post transforms would be exact, but the element type is only known when the plan is made, and a double input has no
    // exact transform, so any post transform makes the node "not exact".
    public override bool SupportsExact => _post == PostTransform.None;

    public override void Infer(InferContext ctx)
    {
        CheckInput(ctx, allowIntegers: false, out int rows, out _);
        if (ctx.InputType(0) != _type)
        {
            throw ctx.Fail($"the attribute tensors are {_type} but the input is {ctx.InputType(0)}; opset 5 requires them to match");
        }

        ctx.SetOutput(0, _type, Shape.Create(rows, Model.Targets));
    }

    public override void Run(in OpRun run)
    {
        Tensor x = run.Inputs[0], y = run.Outputs[0];
        int rows = y.Shape[0];
        int features = x.Shape[x.Rank - 1];
        if (x.DType == DType.F32)
        {
            Chunked.Run(new Work<float> { Kernel = this, X = x, Y = y, Rows = rows, Features = features }, ChunksFor(rows), run.Threads);
        }
        else
        {
            Chunked.Run(new Work<double> { Kernel = this, X = x, Y = y, Rows = rows, Features = features }, ChunksFor(rows), run.Threads);
        }
    }

    private struct Work<T> : IChunkWork
        where T : unmanaged, IFloatingPointIeee754<T>
    {
        public TreeEnsembleKernel Kernel;
        public Tensor X, Y;
        public int Rows, Features;

        public void RunChunk(int chunk)
        {
            TreeEnsembleKernel k = Kernel;
            TreeEnsembleModel m = k.Model;
            int targets = m.Targets;
            int first = chunk * RowsPerChunk, last = Math.Min(Rows, first + RowsPerChunk);
            ReadOnlySpan<T> x = X.Data<T>();
            Span<T> y = Y.MutableData<T>();
            Span<bool> has = TreeScratch<T>.Has(targets);
            T trees = T.CreateTruncating(m.TreeCount);
            for (int r = first; r < last; r++)
            {
                Span<T> row = y.Slice(r * targets, targets);
                TreeAccumulate.Row(m, x.Slice(r * Features, Features), k._aggregate, row, has);
                if (k._aggregate == LeafAggregate.Average)
                {
                    for (int t = 0; t < targets; t++)
                    {
                        row[t] /= trees;
                    }
                }

                if (k._post != PostTransform.None)
                {
                    PostRow(k._post, row);
                }
            }
        }

        // The element type is float or double. Float rows use the library's polynomials (identical everywhere); double rows use the BCL.
        private static void PostRow(PostTransform p, Span<T> row)
        {
            if (typeof(T) == typeof(float))
            {
                Span<float> z = TreeScratch<T>.Floats(row.Length);
                for (int i = 0; i < z.Length; i++)
                {
                    z[i] = float.CreateTruncating(row[i]);
                }

                TreePostTransform.Apply(p, z);
                for (int i = 0; i < z.Length; i++)
                {
                    row[i] = T.CreateTruncating(z[i]);
                }
            }
            else
            {
                Span<double> z = TreeScratch<T>.Doubles(row.Length);
                for (int i = 0; i < z.Length; i++)
                {
                    z[i] = double.CreateTruncating(row[i]);
                }

                TreePostTransform.Apply(p, z);
                for (int i = 0; i < z.Length; i++)
                {
                    row[i] = T.CreateTruncating(z[i]);
                }
            }
        }
    }
}
