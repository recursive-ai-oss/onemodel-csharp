using System;
using System.Numerics;
using RecursiveAI.OneModel.Graph.Runtime;
using RecursiveAI.OneModel.Kernels;
using RecursiveAI.OneModel.Kernels.Exact;
using RecursiveAI.OneModel.Tensors;

namespace RecursiveAI.OneModel.Graph.Operators.Ml;

// ai.onnx.ml linear models: LinearRegressor and LinearClassifier. docs/ops-ml.md ("Linear models and SVMs") is the normative text.
//
// Every score is a dot product accumulated in float, in increasing feature index, starting from +0, with a rounded product and a
// rounded sum (no fused multiply-add), and the intercept is added last. Several outputs are computed side by side in vector lanes
// and several rows are interleaved to hide the latency of the sum, but each output keeps its own chain, so every kernel path, both
// arithmetic modes and every thread count give the same bits. Rows are split into chunks of RowsPerChunk rows (a constant).

/// <summary>The registrations of the ai.onnx.ml linear operators.</summary>
internal static class LinearModelOps
{
    public static readonly OpDef[] Defs =
    [
        new("LinearRegressor", 1, int.MaxValue, static n => new LinearRegressorKernel(n), TreeEnsembleOps.Domain),
        new("LinearClassifier", 1, int.MaxValue, static n => new LinearClassifierKernel(n), TreeEnsembleOps.Domain),
    ];
}

/// <summary>Per-thread scratch for the ai.onnx.ml linear and SVM kernels; grown on first use, so steady-state runs allocate nothing.</summary>
internal static class MlScratch
{
    [ThreadStatic]
    private static float[]? t_floats;

    [ThreadStatic]
    private static float[]? t_rows;

    [ThreadStatic]
    private static float[]? t_scores;

    [ThreadStatic]
    private static double[]? t_doubles;

    [ThreadStatic]
    private static int[]? t_ints;

    /// <summary>A float scratch array of at least <paramref name="n"/> entries.</summary>
    public static float[] Floats(int n) => Grow(ref t_floats, n);

    /// <summary>A second float scratch array (converted input rows), independent of <see cref="Floats"/>.</summary>
    public static float[] Rows(int n) => Grow(ref t_rows, n);

    /// <summary>A third float scratch array (the scores of one row), independent of the other two.</summary>
    public static float[] Scores(int n) => Grow(ref t_scores, n);

    /// <summary>A double scratch array of at least <paramref name="n"/> entries.</summary>
    public static double[] Doubles(int n) => Grow(ref t_doubles, n);

    /// <summary>An int scratch array of at least <paramref name="n"/> entries.</summary>
    public static int[] Ints(int n) => Grow(ref t_ints, n);

    private static T[] Grow<T>(ref T[]? slot, int n)
    {
        T[]? a = slot;
        if (a is null || a.Length < n)
        {
            slot = a = new T[n];
        }

        return a;
    }
}

/// <summary>
/// The score transforms of the linear and SVM operators, applied to one row of float scores. Logistic, softmax and tanh-free paths use
/// the library's own polynomials, so they are the same bits everywhere; PROBIT needs the BCL's logarithm and is not exact.
/// </summary>
internal static class MlPost
{
    // ONNX Runtime treats scores within 1e-7 of zero as "zero" in SOFTMAX_ZERO (measured: 9.9e-8 is skipped, 1.01e-7 is not).
    private const float ZeroBand = 1e-7f;

    public static bool TryParse(string name, out PostTransform p) => TreePostTransform.TryParse(name, out p);

    public static PostTransform Parse(NodeInfo node)
    {
        string name = node.GetString("post_transform", "NONE");
        if (!TreePostTransform.TryParse(name, out PostTransform p))
        {
            throw node.Error($"post_transform is '{name}'; expected NONE, SOFTMAX, LOGISTIC, SOFTMAX_ZERO or PROBIT");
        }

        return p;
    }

    public static float Logistic(float x) => TreePostTransform.Logistic(x);

    /// <summary>Applies the transform to a whole row, in place.</summary>
    public static void Apply(PostTransform p, Span<float> z)
    {
        switch (p)
        {
            case PostTransform.None:
                return;
            case PostTransform.Softmax:
                Softmax(z);
                return;
            case PostTransform.SoftmaxZero:
                SoftmaxZero(z);
                return;
            default:
                // LOGISTIC and PROBIT are elementwise, so the tree transform's row loop is the one to use.
                TreePostTransform.Apply(p, z);
                return;
        }
    }

    // exp(z - max) over the row, summed in increasing index, then divided. Rows with a NaN or an infinite maximum give NaN, as in
    // ONNX Runtime.
    private static void Softmax(Span<float> z)
    {
        if (z.Length == 0)
        {
            return;
        }

        float max = z[0];
        for (int i = 1; i < z.Length; i++)
        {
            if (z[i] > max || float.IsNaN(z[i]))
            {
                max = z[i];
            }
        }

        float sum = 0f;
        for (int i = 0; i < z.Length; i++)
        {
            float e = ExactVecScalar.SoftmaxExp(z[i] - max);
            z[i] = e;
            sum += e;
        }

        for (int i = 0; i < z.Length; i++)
        {
            z[i] /= sum;
        }
    }

    // ONNX's SOFTMAX_ZERO: softmax that leaves the entries equal to zero out of the sum. Measured against ONNX Runtime: the maximum is
    // taken over every entry (zeros included), an entry within ZeroBand of zero is not exponentiated and not summed, and every entry,
    // those included, is divided by the sum, so a row with no entry outside the band divides by zero. A zero entry therefore stays 0
    // (0/sum), and a row of all zeros is NaN.
    private static void SoftmaxZero(Span<float> z)
    {
        if (z.Length == 0)
        {
            return;
        }

        float max = z[0];
        for (int i = 1; i < z.Length; i++)
        {
            if (z[i] > max || float.IsNaN(z[i]))
            {
                max = z[i];
            }
        }

        float scaleOfZero = ExactVecScalar.Exp(-max);
        float sum = 0f;
        for (int i = 0; i < z.Length; i++)
        {
            float v = z[i];
            if (v > ZeroBand || v < -ZeroBand || float.IsNaN(v))
            {
                float e = ExactVecScalar.SoftmaxExp(v - max);
                z[i] = e;
                sum += e;
            }
            else
            {
                z[i] = v * scaleOfZero;
            }
        }

        for (int i = 0; i < z.Length; i++)
        {
            z[i] /= sum;
        }
    }

    /// <summary>The two scores of a binary model that has one score s (the form the exporters write, see docs/ops-ml.md).</summary>
    public static void BinaryFromOne(PostTransform p, float s, Span<float> z, bool negatedPair)
    {
        switch (p)
        {
            case PostTransform.Logistic:
                z[0] = Logistic(-s);
                z[1] = Logistic(s);
                break;
            case PostTransform.Probit:
                z[0] = (float)TreePostTransform.Probit(1f - s);
                z[1] = (float)TreePostTransform.Probit(s);
                break;
            default:
                // SOFTMAX and SOFTMAX_ZERO have nothing to normalise over here; NONE is the pair itself. The linear classifier's pair
                // is [1 - s, s] for all three, the SVM classifier's is [-s, s] for NONE and [1 - s, s] for the two softmaxes.
                z[0] = negatedPair && p == PostTransform.None ? -s : 1f - s;
                z[1] = s;
                break;
        }
    }
}

/// <summary>What the linear and SVM classifiers share: reading labels, checking inputs and writing string labels.</summary>
internal static class MlClassifierParts
{
    /// <summary>Reads exactly one of classlabels_ints and classlabels_strings. Returns the number of classes.</summary>
    public static int ReadLabels(NodeInfo node, out long[] intLabels, out ReadOnlyMemory<byte>[]? stringLabels)
    {
        IrAttr? ints = node.Find("classlabels_ints"), strings = node.Find("classlabels_strings");
        if (ints is not null && strings is not null)
        {
            throw node.Error("both 'classlabels_ints' and 'classlabels_strings' are present; a classifier has one kind of label");
        }

        stringLabels = null;
        if (strings is not null)
        {
            if (strings.Type != IrAttributeType.Texts)
            {
                throw node.Error($"attribute 'classlabels_strings' is {strings.Type}, expected a list of strings");
            }

            stringLabels = strings.Texts.AsSpan().ToArray();
            intLabels = new long[stringLabels.Length];
            for (int i = 0; i < intLabels.Length; i++)
            {
                intLabels[i] = i;
            }
        }
        else
        {
            if (ints is null)
            {
                throw node.Error("one of 'classlabels_ints' and 'classlabels_strings' is required");
            }

            if (ints.Type != IrAttributeType.Wholes)
            {
                throw node.Error($"attribute 'classlabels_ints' is {ints.Type}, expected a list of integers");
            }

            intLabels = ints.Wholes.AsSpan().ToArray();
        }

        if (intLabels.Length < 2 || intLabels.Length > TreeEnsembleModel.MaxTargets)
        {
            throw node.Error($"the class labels have {intLabels.Length} entries; a classifier needs between 2 and {TreeEnsembleModel.MaxTargets}");
        }

        return intLabels.Length;
    }

    /// <summary>The float list <paramref name="name"/>; empty when absent.</summary>
    public static float[] Floats(NodeInfo node, string name, bool required)
    {
        IrAttr? a = node.Find(name);
        if (a is null)
        {
            if (required)
            {
                throw node.Error($"required attribute '{name}' is missing");
            }

            return [];
        }

        if (a.Type != IrAttributeType.Reals)
        {
            throw node.Error($"attribute '{name}' is {a.Type}, expected a list of floats");
        }

        return a.Reals.AsSpan().ToArray();
    }

    /// <summary>Checks the element type (float, double, int32, int64) and the rank (1 or 2); returns rows and features.</summary>
    public static void CheckInput(InferContext ctx, out int rows, out int features)
    {
        if (!ctx.HasInput(0))
        {
            throw ctx.Fail("expects one input X");
        }

        DType t = ctx.InputType(0);
        if (t is not (DType.F32 or DType.F64 or DType.I32 or DType.I64))
        {
            throw ctx.Unsupported($"input element type {t} is not supported (float32, float64, int32 and int64)");
        }

        Shape s = ctx.InputShape(0);
        if (s.Rank is not (1 or 2))
        {
            throw ctx.Fail($"the input {s} must be 1-D or 2-D, [N, F] or [F]");
        }

        features = s[s.Rank - 1];
        rows = s.Rank == 2 ? s[0] : 1;
    }

    /// <summary>The same checks for kernels that are shaped when they run (string labels).</summary>
    public static void CheckRunInput(string describe, Tensor x, int expectedFeatures, out int rows)
    {
        if (x.DType is not (DType.F32 or DType.F64 or DType.I32 or DType.I64) || x.Rank is not (1 or 2))
        {
            throw new SessionException(SessionErrorKind.InvalidInput,
                $"{describe}: the input must be a 1-D or 2-D float32, float64, int32 or int64 tensor, not {x.DType} {x.Shape}");
        }

        int features = x.Shape[x.Rank - 1];
        if (features != expectedFeatures)
        {
            throw new SessionException(SessionErrorKind.InvalidInput, $"{describe}: the model has {expectedFeatures} features but the input {x.Shape} has {features}");
        }

        rows = x.Rank == 2 ? x.Shape[0] : 1;
    }

    /// <summary>Allocates output 0 as a packed string tensor holding, per row, the label of the class index in <paramref name="index"/>.</summary>
    public static void WriteStringLabels(in OpRun run, ReadOnlyMemory<byte>[] labels, ReadOnlySpan<long> index)
    {
        long bytes = 0;
        foreach (long c in index)
        {
            bytes += labels[(int)c].Length;
        }

        Shape shape = Shape.Create(index.Length);
        Tensor packed = run.AllocateOutput(0, DType.U8, Shape.Create(PackedStrings.StringTensorSize(shape, bytes)));
        Span<byte> b = packed.MutableData<byte>();
        StringLayout layout = PackedStrings.WriteStringHeader(b, shape, (int)bytes);
        int at = layout.DataAt;
        for (int r = 0; r < index.Length; r++)
        {
            ReadOnlyMemory<byte> label = labels[(int)index[r]];
            label.Span.CopyTo(b.Slice(at));
            System.Buffers.Binary.BinaryPrimitives.WriteInt32LittleEndian(b.Slice(layout.LengthsAt + (4 * r)), label.Length);
            at += label.Length;
        }
    }
}

/// <summary>A dense linear model: E outputs over F features with float coefficients and intercepts.</summary>
internal sealed class LinearModel
{
    /// <summary>Rows per chunk. A constant, so chunking never depends on the thread count.</summary>
    public const int RowsPerChunk = 32;

    // Rows computed side by side by one pass over the coefficients.
    private const int RowTile = 4;

    private readonly float[] _wt;
    private readonly float[] _bias;

    public LinearModel(NodeInfo node, float[] coefficients, float[] intercepts, int outputs)
    {
        Outputs = outputs;
        if (coefficients.Length == 0 || coefficients.Length % outputs != 0)
        {
            throw node.Error($"'coefficients' has {coefficients.Length} entries, which is not a positive multiple of the {outputs} output(s)");
        }

        Features = coefficients.Length / outputs;
        OutputsPadded = (outputs + 3) & ~3;

        // Transposed to [feature, output], outputs padded to a multiple of 4 lanes with zeros, so that one load gets the weights of
        // several outputs for the same feature.
        _wt = new float[checked(Features * OutputsPadded)];
        for (int e = 0; e < outputs; e++)
        {
            for (int f = 0; f < Features; f++)
            {
                _wt[(f * OutputsPadded) + e] = coefficients[(e * Features) + f];
            }
        }

        _bias = new float[OutputsPadded];
        if (intercepts.Length > 0)
        {
            Array.Copy(intercepts, _bias, outputs);
        }
    }

    public int Outputs { get; }

    public int Features { get; }

    public int OutputsPadded { get; }

    public static int ChunksFor(int rows) => (rows + RowsPerChunk - 1) / RowsPerChunk;

    /// <summary>
    /// Scores up to four rows, <paramref name="first"/> to <paramref name="first"/> + <paramref name="count"/> - 1, of x ([rows, Features], any
    /// numeric type) and returns their scores: row t of the tile is <c>OutputsPadded</c> floats starting at t * OutputsPadded, of which the
    /// first Outputs are scores.
    /// </summary>
    public Span<float> ScoreTile<TX>(KernelPath path, ReadOnlySpan<TX> x, int first, int count)
        where TX : unmanaged, INumberBase<TX>
    {
        float[] outBuffer = MlScratch.Floats(RowTile * OutputsPadded);
        if (path == KernelPath.Scalar)
        {
            Tile<TX, float, ExactVecScalar>(x, first, count, outBuffer);
        }
        else
        {
            Tile<TX, System.Runtime.Intrinsics.Vector128<float>, ExactVec128>(x, first, count, outBuffer);
        }

        return outBuffer;
    }

    public const int Tile4 = RowTile;

    private void Tile<TX, TV, TO>(ReadOnlySpan<TX> x, int first, int count, Span<float> outs)
        where TX : unmanaged, INumberBase<TX>
        where TV : struct
        where TO : IVecOps<TV>
    {
        int f = Features, ep = OutputsPadded;
        Span<float> rows = MlScratch.Rows(RowTile * f);
        for (int t = 0; t < RowTile; t++)
        {
            // A missing row of the last tile repeats the first one; its scores are not used.
            int source = first + (t < count ? t : 0);
            for (int i = 0; i < f; i++)
            {
                rows[(t * f) + i] = float.CreateTruncating(x[(source * f) + i]);
            }
        }

        for (int eb = 0; eb < ep; eb += TO.Lanes)
        {
            TV a0 = TO.Zero, a1 = TO.Zero, a2 = TO.Zero, a3 = TO.Zero;
            for (int k = 0; k < f; k++)
            {
                TV w = TO.Load(_wt, (k * ep) + eb);
                a0 = TO.Accumulate(a0, w, TO.Splat(rows[k]));
                a1 = TO.Accumulate(a1, w, TO.Splat(rows[f + k]));
                a2 = TO.Accumulate(a2, w, TO.Splat(rows[(2 * f) + k]));
                a3 = TO.Accumulate(a3, w, TO.Splat(rows[(3 * f) + k]));
            }

            TV b = TO.Load(_bias, eb);
            TO.Store(outs, eb, TO.Add(a0, b));
            TO.Store(outs, ep + eb, TO.Add(a1, b));
            TO.Store(outs, (2 * ep) + eb, TO.Add(a2, b));
            TO.Store(outs, (3 * ep) + eb, TO.Add(a3, b));
        }
    }
}

// ---- LinearRegressor ----------------------------------------------------------------------------------------------------------

internal sealed class LinearRegressorKernel : OpKernel
{
    private readonly LinearModel _model;
    private readonly PostTransform _post;

    public LinearRegressorKernel(NodeInfo node)
    {
        long targets = node.GetInt("targets", 1);
        if (targets < 1 || targets > TreeEnsembleModel.MaxTargets)
        {
            throw node.Error($"targets is {targets}; it must be between 1 and {TreeEnsembleModel.MaxTargets}");
        }

        float[] coefficients = MlClassifierParts.Floats(node, "coefficients", required: true);
        float[] intercepts = MlClassifierParts.Floats(node, "intercepts", required: false);
        if (intercepts.Length != 0 && intercepts.Length != targets)
        {
            throw node.Error($"'intercepts' has {intercepts.Length} entries; it must have one per target ({targets}) or none");
        }

        _post = MlPost.Parse(node);
        _model = new LinearModel(node, coefficients, intercepts, (int)targets);
    }

    public override bool SupportsExact => _post != PostTransform.Probit;

    public override void Infer(InferContext ctx)
    {
        MlClassifierParts.CheckInput(ctx, out int rows, out int features);
        if (features != _model.Features)
        {
            throw ctx.Fail($"the model has {_model.Features} features per target but the input {ctx.InputShape(0)} has {features}");
        }

        ctx.SetOutput(0, DType.F32, Shape.Create(rows, _model.Outputs));
    }

    public override void Run(in OpRun run)
    {
        Tensor x = run.Inputs[0], y = run.Outputs[0];
        int rows = y.Shape[0];
        switch (x.DType)
        {
            case DType.F32: Go<float>(run, x, y, rows); break;
            case DType.F64: Go<double>(run, x, y, rows); break;
            case DType.I32: Go<int>(run, x, y, rows); break;
            case DType.I64: Go<long>(run, x, y, rows); break;
            default: throw new InvalidOperationException($"Element type {x.DType} reached the kernel although inference rejects it.");
        }
    }

    private void Go<TX>(in OpRun run, Tensor x, Tensor y, int rows)
        where TX : unmanaged, INumberBase<TX>
    {
        Chunked.Run(new Work<TX> { Kernel = this, X = x, Y = y, Rows = rows, Path = run.Path }, LinearModel.ChunksFor(rows), run.Threads);
    }

    private struct Work<TX> : IChunkWork
        where TX : unmanaged, INumberBase<TX>
    {
        public LinearRegressorKernel Kernel;
        public Tensor X, Y;
        public int Rows;
        public KernelPath Path;

        public void RunChunk(int chunk)
        {
            LinearModel m = Kernel._model;
            int first = chunk * LinearModel.RowsPerChunk, last = Math.Min(Rows, first + LinearModel.RowsPerChunk);
            ReadOnlySpan<TX> x = X.Data<TX>();
            Span<float> y = Y.MutableData<float>();
            int targets = m.Outputs;
            for (int r = first; r < last; r += LinearModel.Tile4)
            {
                int n = Math.Min(LinearModel.Tile4, last - r);
                Span<float> tile = m.ScoreTile(Path, x, r, n);
                for (int t = 0; t < n; t++)
                {
                    Span<float> o = y.Slice((r + t) * targets, targets);
                    tile.Slice(t * m.OutputsPadded, targets).CopyTo(o);
                    MlPost.Apply(Kernel._post, o);
                }
            }
        }
    }
}

// ---- LinearClassifier ---------------------------------------------------------------------------------------------------------

internal sealed class LinearClassifierKernel : OpKernel
{
    private readonly LinearModel _model;
    private readonly PostTransform _post;
    private readonly long[] _labels;
    private readonly ReadOnlyMemory<byte>[]? _stringLabels;
    private readonly string _describe;

    public LinearClassifierKernel(NodeInfo node)
    {
        int classes = MlClassifierParts.ReadLabels(node, out _labels, out _stringLabels);
        float[] coefficients = MlClassifierParts.Floats(node, "coefficients", required: true);
        float[] intercepts = MlClassifierParts.Floats(node, "intercepts", required: false);
        _post = MlPost.Parse(node);
        _describe = node.Describe();

        // One row of coefficients per class, or, for two classes, a single row (the score of the second class). Without intercepts
        // the number of rows cannot be told from the lengths alone, so it is taken to be one per class.
        int rows = intercepts.Length == 0 ? classes : intercepts.Length;
        if (rows != classes && !(classes == 2 && rows == 1))
        {
            throw node.Error($"'intercepts' has {intercepts.Length} entries but there are {classes} classes; it must have one per class (or one for two classes)");
        }

        _model = new LinearModel(node, coefficients, intercepts, rows);
        Classes = classes;
    }

    private int Classes { get; }

    // The scores of the single-row binary form have two columns.
    private int ScoreColumns => _model.Outputs == 1 ? 2 : _model.Outputs;

    public override bool SupportsExact => _post != PostTransform.Probit;

    public override bool OutputsDataDependent => _stringLabels is not null;

    public override bool OutputIsText(int output) => output == 0 && _stringLabels is not null;

    public override void Infer(InferContext ctx)
    {
        if (_stringLabels is not null)
        {
            throw new InvalidOperationException("A classifier with string labels is shaped when it runs.");
        }

        MlClassifierParts.CheckInput(ctx, out int rows, out int features);
        if (features != _model.Features)
        {
            throw ctx.Fail($"the model has {_model.Features} features but the input {ctx.InputShape(0)} has {features}");
        }

        ctx.SetOutput(0, DType.I64, Shape.Create(rows));
        if (ctx.OutputCount > 1)
        {
            ctx.SetOutput(1, DType.F32, Shape.Create(rows, ScoreColumns));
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

        MlClassifierParts.CheckRunInput(_describe, x, _model.Features, out int rows);
        Tensor index = run.Scratch(DType.I64, Shape.Create(rows));
        Tensor scores = run.Outputs.Length > 1 ? run.AllocateOutput(1, DType.F32, Shape.Create(rows, ScoreColumns)) : default;
        Dispatch(run, x, rows, index, scores);
        MlClassifierParts.WriteStringLabels(run, _stringLabels, index.Data<long>());
    }

    private void Dispatch(in OpRun run, Tensor x, int rows, Tensor labels, Tensor scores)
    {
        switch (x.DType)
        {
            case DType.F32: Go<float>(run, x, rows, labels, scores); break;
            case DType.F64: Go<double>(run, x, rows, labels, scores); break;
            case DType.I32: Go<int>(run, x, rows, labels, scores); break;
            case DType.I64: Go<long>(run, x, rows, labels, scores); break;
            default: throw new InvalidOperationException($"Element type {x.DType} reached the kernel although inference rejects it.");
        }
    }

    private void Go<TX>(in OpRun run, Tensor x, int rows, Tensor labels, Tensor scores)
        where TX : unmanaged, INumberBase<TX>
    {
        Chunked.Run(new Work<TX> { Kernel = this, X = x, Labels = labels, Scores = scores, Rows = rows, Path = run.Path },
            LinearModel.ChunksFor(rows), run.Threads);
    }

    private struct Work<TX> : IChunkWork
        where TX : unmanaged, INumberBase<TX>
    {
        public LinearClassifierKernel Kernel;
        public Tensor X, Labels, Scores;
        public int Rows;
        public KernelPath Path;

        public void RunChunk(int chunk)
        {
            LinearClassifierKernel k = Kernel;
            LinearModel m = k._model;
            int first = chunk * LinearModel.RowsPerChunk, last = Math.Min(Rows, first + LinearModel.RowsPerChunk);
            bool wantScores = !Scores.IsEmpty;
            ReadOnlySpan<TX> x = X.Data<TX>();
            Span<long> labels = Labels.MutableData<long>();
            Span<float> scores = wantScores ? Scores.MutableData<float>() : default;
            int columns = k.ScoreColumns;
            for (int r = first; r < last; r += LinearModel.Tile4)
            {
                int n = Math.Min(LinearModel.Tile4, last - r);
                Span<float> tile = m.ScoreTile(Path, x, r, n);
                for (int t = 0; t < n; t++)
                {
                    Span<float> raw = tile.Slice(t * m.OutputsPadded, m.Outputs);
                    Span<float> z = wantScores ? scores.Slice((r + t) * columns, columns) : MlScratch.Scores(columns).AsSpan(0, columns);
                    labels[r + t] = k.Classify(raw, z);
                }
            }
        }
    }

    // Turns the raw scores of one row into the label and the class scores z.
    private long Classify(Span<float> raw, Span<float> z)
    {
        if (raw.Length == 1)
        {
            // A single row of coefficients scores the second class: positive means class 1; zero, NaN and negative mean class 0.
            float s = raw[0];
            MlPost.BinaryFromOne(_post, s, z, negatedPair: false);
            return _labels[s > 0f ? 1 : 0];
        }

        // The label comes from the raw scores: the first of the largest. NaN scores never win.
        int best = 0;
        for (int i = 1; i < raw.Length; i++)
        {
            if (raw[i] > raw[best])
            {
                best = i;
            }
        }

        raw.CopyTo(z);
        MlPost.Apply(_post, z);
        return _labels[best];
    }
}
