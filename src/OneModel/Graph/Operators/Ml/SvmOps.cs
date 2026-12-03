using System;
using System.Numerics;
using System.Runtime.Intrinsics;
using RecursiveAI.OneModel.Graph.Runtime;
using RecursiveAI.OneModel.Kernels;
using RecursiveAI.OneModel.Kernels.Exact;
using RecursiveAI.OneModel.Tensors;

namespace RecursiveAI.OneModel.Graph.Operators.Ml;

// ai.onnx.ml support vector machines: SVMClassifier and SVMRegressor. docs/ops-ml.md ("Linear models and SVMs") is the normative text.
//
// For one input row the kernel value of every support vector is computed first, in float, in vector lanes across the support vectors:
// each lane runs its own chain over the features in increasing index with a rounded product and a rounded sum, so every path gives
// the same bits. The kernel functions (exp, tanh, an integer power by repeated squaring) are the library's own polynomials and IEEE
// operations. The coefficient-weighted sums that follow are accumulated in double in increasing support-vector order. Only a POLY
// kernel with a non-integer degree (it needs the BCL's pow) and the PROBIT post transform (it needs the BCL's logarithm) are not
// exact. Rows are split into chunks whose size depends only on the model's size, never on the thread count.

/// <summary>The registrations of the ai.onnx.ml SVM operators.</summary>
internal static class SvmOps
{
    public static readonly OpDef[] Defs =
    [
        new("SVMClassifier", 1, int.MaxValue, static n => new SvmClassifierKernel(n), TreeEnsembleOps.Domain),
        new("SVMRegressor", 1, int.MaxValue, static n => new SvmRegressorKernel(n), TreeEnsembleOps.Domain),
    ];
}

internal enum SvmKernelKind
{
    Linear,
    Poly,
    Rbf,
    Sigmoid,
}

/// <summary>The support vectors of one model and the kernel function over them.</summary>
internal sealed class SvmKernelValues
{
    // Support vectors are padded to a multiple of this many, which is a whole number of the widest vector pair (2 x 16 lanes).
    private const int Padding = 32;

    // Largest |degree| done by repeated squaring; beyond it the BCL's pow is used (not exact).
    private const float MaxIntegerDegree = 1e9f;

    private readonly float[] _svt;
    private readonly SvmKernelKind _kind;
    private readonly float _gamma, _coef0, _degree;
    private readonly int _integerDegree;

    public SvmKernelValues(NodeInfo node, float[] supportVectors, int count)
    {
        Count = count;
        if (count < 1 || supportVectors.Length == 0 || supportVectors.Length % count != 0)
        {
            throw node.Error($"'support_vectors' has {supportVectors.Length} entries, which is not a positive multiple of the {count} support vector(s)");
        }

        Features = supportVectors.Length / count;
        Padded = checked((count + Padding - 1) / Padding * Padding);

        string kernel = node.GetString("kernel_type", "LINEAR");
        switch (kernel)
        {
            case "LINEAR": _kind = SvmKernelKind.Linear; break;
            case "POLY": _kind = SvmKernelKind.Poly; break;
            case "RBF": _kind = SvmKernelKind.Rbf; break;
            case "SIGMOID": _kind = SvmKernelKind.Sigmoid; break;
            default: throw node.Error($"kernel_type is '{kernel}'; expected LINEAR, POLY, RBF or SIGMOID");
        }

        float[] p = MlClassifierParts.Floats(node, "kernel_params", required: false);
        if (_kind != SvmKernelKind.Linear)
        {
            if (p.Length < 3)
            {
                throw node.Error($"'kernel_params' has {p.Length} entries; the {kernel} kernel needs 3 (gamma, coef0, degree)");
            }
        }

        if (p.Length >= 3)
        {
            _gamma = p[0];
            _coef0 = p[1];
            _degree = p[2];
        }

        if (_kind == SvmKernelKind.Poly)
        {
            IsExact = MathF.Floor(_degree) == _degree && MathF.Abs(_degree) <= MaxIntegerDegree;
            _integerDegree = IsExact ? (int)_degree : 0;
        }
        else
        {
            IsExact = true;
        }

        // Transposed to [feature, support vector] so that one load gets a feature of several support vectors; the padding is zero.
        _svt = new float[checked(Features * Padded)];
        for (int s = 0; s < count; s++)
        {
            for (int f = 0; f < Features; f++)
            {
                _svt[(f * Padded) + s] = supportVectors[(s * Features) + f];
            }
        }
    }

    public int Count { get; }

    public int Features { get; }

    public int Padded { get; }

    /// <summary>False for a POLY kernel whose degree is not an integer.</summary>
    public bool IsExact { get; }

    /// <summary>Work for one row, in multiply-adds; decides chunk sizes.</summary>
    public long WorkPerRow => (long)Features * Padded;

    /// <summary>Writes the kernel value of every support vector for the row x into k[0, Count).</summary>
    public void Compute(KernelPath path, ReadOnlySpan<float> x, Span<float> k)
    {
        switch (path)
        {
            case KernelPath.Scalar: Compute<float, ExactVecScalar>(x, k); break;
            case KernelPath.Avx2: Compute<Vector256<float>, ExactVec256>(x, k); break;
            case KernelPath.Avx512: Compute<Vector512<float>, ExactVec512>(x, k); break;
            default: Compute<Vector128<float>, ExactVec128>(x, k); break;
        }
    }

    private void Compute<TV, TO>(ReadOnlySpan<float> x, Span<float> k)
        where TV : struct
        where TO : IVecOps<TV>
    {
        int ep = Padded, f = Features;
        bool rbf = _kind == SvmKernelKind.Rbf;
        for (int tb = 0; tb < ep; tb += 2 * TO.Lanes)
        {
            TV a0 = TO.Zero, a1 = TO.Zero;
            for (int j = 0; j < f; j++)
            {
                TV xj = TO.Splat(x[j]);
                TV w0 = TO.Load(_svt, (j * ep) + tb), w1 = TO.Load(_svt, (j * ep) + tb + TO.Lanes);
                if (rbf)
                {
                    TV d0 = TO.Sub(w0, xj), d1 = TO.Sub(w1, xj);
                    a0 = TO.Accumulate(a0, d0, d0);
                    a1 = TO.Accumulate(a1, d1, d1);
                }
                else
                {
                    a0 = TO.Accumulate(a0, w0, xj);
                    a1 = TO.Accumulate(a1, w1, xj);
                }
            }

            TO.Store(k, tb, Finish<TV, TO>(a0));
            TO.Store(k, tb + TO.Lanes, Finish<TV, TO>(a1));
        }

        if (_kind == SvmKernelKind.Poly && !IsExact)
        {
            for (int s = 0; s < Count; s++)
            {
                k[s] = (float)Math.Pow(k[s], _degree);
            }
        }
    }

    // The kernel function of the dot product (or, for RBF, the squared distance).
    private TV Finish<TV, TO>(TV acc)
        where TV : struct
        where TO : IVecOps<TV>
    {
        switch (_kind)
        {
            case SvmKernelKind.Linear:
                return acc;
            case SvmKernelKind.Rbf:
                // exp(-gamma * squared distance)
                return Transcendental.Exp<TV, TO>(TO.Mul(TO.Splat(-_gamma), acc));
            case SvmKernelKind.Sigmoid:
                return Transcendental.Tanh<TV, TO>(TO.Add(TO.Mul(TO.Splat(_gamma), acc), TO.Splat(_coef0)));
            default:
            {
                TV b = TO.Add(TO.Mul(TO.Splat(_gamma), acc), TO.Splat(_coef0));
                return IsExact ? PowInt<TV, TO>(b, _integerDegree) : b;
            }
        }
    }

    // b^n by repeated squaring: the multiplications are done in a fixed order (binary digits of |n| from the lowest), each one a
    // single IEEE product, so every lane gives the bits of the scalar loop. A negative n is the reciprocal of b^|n|.
    private static TV PowInt<TV, TO>(TV b, int n)
        where TV : struct
        where TO : IVecOps<TV>
    {
        uint m = n < 0 ? (uint)(-(long)n) : (uint)n;
        TV r = TO.Splat(1f);
        while (m != 0)
        {
            if ((m & 1) != 0)
            {
                r = TO.Mul(r, b);
            }

            b = TO.Mul(b, b);
            m >>= 1;
        }

        return n < 0 ? TO.Div(TO.Splat(1f), r) : r;
    }
}

/// <summary>What the two SVM kernels share.</summary>
internal abstract class SvmKernelBase : OpKernel
{
    protected SvmKernelBase(SvmKernelValues values)
    {
        Values = values;
        long perChunk = 65536 / Math.Max(1, values.WorkPerRow);
        RowsPerChunk = (int)Math.Clamp(perChunk, 1, 32);
    }

    protected SvmKernelValues Values { get; }

    // Depends only on the model's size.
    protected int RowsPerChunk { get; }

    protected int ChunksFor(int rows) => (rows + RowsPerChunk - 1) / RowsPerChunk;

    /// <summary>Checks the input and that its width is the model's; returns rows.</summary>
    protected int CheckShape(InferContext ctx)
    {
        MlClassifierParts.CheckInput(ctx, out int rows, out int features);
        if (features != Values.Features)
        {
            throw ctx.Fail($"the support vectors have {Values.Features} features but the input {ctx.InputShape(0)} has {features}");
        }

        return rows;
    }

    /// <summary>The coefficient sum of one set of support vectors in double, in increasing order.</summary>
    protected static double WeightedSum(ReadOnlySpan<double> coefficients, ReadOnlySpan<float> k, int from, int to)
    {
        double acc = 0.0;
        for (int s = from; s < to; s++)
        {
            acc += coefficients[s] * (double)k[s];
        }

        return acc;
    }
}

// ---- SVMRegressor -------------------------------------------------------------------------------------------------------------

internal sealed class SvmRegressorKernel : SvmKernelBase
{
    private readonly double[] _coefficients;
    private readonly double _rho;
    private readonly bool _oneClass;
    private readonly PostTransform _post;

    public SvmRegressorKernel(NodeInfo node)
        : base(Build(node, out double[] coefficients, out double rho))
    {
        _coefficients = coefficients;
        _rho = rho;
        _oneClass = node.GetInt("one_class", 0) != 0;
        _post = MlPost.Parse(node);
    }

    private static SvmKernelValues Build(NodeInfo node, out double[] coefficients, out double rho)
    {
        float[] sv = MlClassifierParts.Floats(node, "support_vectors", required: true);
        float[] coef = MlClassifierParts.Floats(node, "coefficients", required: true);
        float[] r = MlClassifierParts.Floats(node, "rho", required: true);
        long supports = node.GetInt("n_supports", 0);
        if (supports < 0 || supports > coef.Length)
        {
            throw node.Error($"n_supports is {supports} but 'coefficients' has {coef.Length} entries");
        }

        // n_supports defaults to 0 in the specification; the number of coefficients is then the number of support vectors.
        int count = supports == 0 ? coef.Length : (int)supports;
        if (coef.Length != count)
        {
            throw node.Error($"'coefficients' has {coef.Length} entries; it must have one per support vector ({count})");
        }

        if (r.Length != 1)
        {
            throw node.Error($"'rho' has {r.Length} entries; a regressor has exactly one");
        }

        var values = new SvmKernelValues(node, sv, count);
        coefficients = new double[count];
        for (int i = 0; i < count; i++)
        {
            coefficients[i] = coef[i];
        }

        rho = r[0];
        return values;
    }

    // A one-class model outputs the sign only, whatever the post transform.
    public override bool SupportsExact => Values.IsExact && (_post != PostTransform.Probit || _oneClass);

    public override void Infer(InferContext ctx) => ctx.SetOutput(0, DType.F32, Shape.Create(CheckShape(ctx), 1));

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
        Chunked.Run(new Work<TX> { Kernel = this, X = x, Y = y, Rows = rows, Path = run.Path }, ChunksFor(rows), run.Threads);
    }

    private struct Work<TX> : IChunkWork
        where TX : unmanaged, INumberBase<TX>
    {
        public SvmRegressorKernel Kernel;
        public Tensor X, Y;
        public int Rows;
        public KernelPath Path;

        public void RunChunk(int chunk)
        {
            SvmRegressorKernel k = Kernel;
            SvmKernelValues v = k.Values;
            int first = chunk * k.RowsPerChunk, last = Math.Min(Rows, first + k.RowsPerChunk);
            ReadOnlySpan<TX> x = X.Data<TX>();
            Span<float> y = Y.MutableData<float>();
            Span<float> row = MlScratch.Rows(v.Features).AsSpan(0, v.Features);
            Span<float> kv = MlScratch.Floats(v.Padded);
            for (int r = first; r < last; r++)
            {
                for (int i = 0; i < row.Length; i++)
                {
                    row[i] = float.CreateTruncating(x[(r * row.Length) + i]);
                }

                v.Compute(Path, row, kv);
                float s = (float)(WeightedSum(k._coefficients, kv, 0, v.Count) + k._rho);
                if (k._oneClass)
                {
                    // +1 for an inlier, -1 for an outlier; zero and NaN are outliers.
                    y[r] = s > 0f ? 1f : -1f;
                }
                else
                {
                    y[r] = s;
                    MlPost.Apply(k._post, y.Slice(r, 1));
                }
            }
        }
    }
}

// ---- SVMClassifier ------------------------------------------------------------------------------------------------------------

internal sealed class SvmClassifierKernel : SvmKernelBase
{
    private readonly long[] _labels;
    private readonly ReadOnlyMemory<byte>[]? _stringLabels;
    private readonly string _describe;
    private readonly int _classes;
    private readonly int _pairs;
    private readonly int[] _classStart;   // [classes + 1]: first support vector of each class
    private readonly double[] _coefficients; // [classes - 1, supports], rows of the one-against-one layout
    private readonly double[] _rho;
    private readonly float[]? _probA, _probB;
    private readonly PostTransform _post;

    public SvmClassifierKernel(NodeInfo node)
        : base(Build(node, out long[] labels, out ReadOnlyMemory<byte>[]? stringLabels, out int[] start, out double[] coefficients,
            out double[] rho, out float[]? probA, out float[]? probB))
    {
        _labels = labels;
        _stringLabels = stringLabels;
        _classes = labels.Length;
        _pairs = checked(_classes * (_classes - 1) / 2);
        _classStart = start;
        _coefficients = coefficients;
        _rho = rho;
        _probA = probA;
        _probB = probB;
        _post = MlPost.Parse(node);
        _describe = node.Describe();
    }

    private static SvmKernelValues Build(NodeInfo node, out long[] labels, out ReadOnlyMemory<byte>[]? stringLabels, out int[] start,
        out double[] coefficients, out double[] rho, out float[]? probA, out float[]? probB)
    {
        int classes = MlClassifierParts.ReadLabels(node, out labels, out stringLabels);
        float[] sv = MlClassifierParts.Floats(node, "support_vectors", required: true);
        float[] coef = MlClassifierParts.Floats(node, "coefficients", required: true);
        float[] r = MlClassifierParts.Floats(node, "rho", required: true);
        float[] a = MlClassifierParts.Floats(node, "prob_a", required: false), b = MlClassifierParts.Floats(node, "prob_b", required: false);

        if (!node.Has("vectors_per_class"))
        {
            throw node.Error("required attribute 'vectors_per_class' is missing");
        }

        System.Collections.Immutable.ImmutableArray<long> vpc = node.GetInts("vectors_per_class");
        if (vpc.Length != classes)
        {
            throw node.Error($"'vectors_per_class' has {vpc.Length} entries but there are {classes} classes");
        }

        // Class offsets, with every count and the total checked: a count is not negative and the total fits the coefficients.
        start = new int[classes + 1];
        long total = 0;
        for (int c = 0; c < classes; c++)
        {
            if (vpc[c] < 0 || vpc[c] > coef.Length)
            {
                throw node.Error($"'vectors_per_class'[{c}] is {vpc[c]}; it must be between 0 and the number of coefficients ({coef.Length})");
            }

            total += vpc[c];
            if (total > coef.Length)
            {
                throw node.Error($"'vectors_per_class' adds up to more than the {coef.Length} entries of 'coefficients'");
            }

            start[c + 1] = (int)total;
        }

        long expected = total * (classes - 1);
        if (total == 0 || coef.Length != expected)
        {
            throw node.Error($"'coefficients' has {coef.Length} entries; {total} support vector(s) and {classes} classes need {expected} (one row of {total} per class but the last)");
        }

        long pairs = (long)classes * (classes - 1) / 2;
        if (r.Length != pairs)
        {
            throw node.Error($"'rho' has {r.Length} entries; {classes} classes need one per pair of classes ({pairs})");
        }

        if (a.Length != b.Length || (a.Length != 0 && a.Length != pairs))
        {
            throw node.Error($"'prob_a' has {a.Length} and 'prob_b' {b.Length} entries; both must have one per pair of classes ({pairs}) or be absent");
        }

        var values = new SvmKernelValues(node, sv, (int)total);
        coefficients = new double[coef.Length];
        for (int i = 0; i < coef.Length; i++)
        {
            coefficients[i] = coef[i];
        }

        rho = new double[r.Length];
        for (int i = 0; i < r.Length; i++)
        {
            rho[i] = r[i];
        }

        probA = a.Length == 0 ? null : a;
        probB = b.Length == 0 ? null : b;
        return values;
    }

    private bool Probabilities => _probA is not null;

    // Two columns for two classes, one per class with probabilities, otherwise one score per pair of classes.
    private int ScoreColumns => _classes == 2 ? 2 : Probabilities ? _classes : _pairs;

    public override bool SupportsExact => Values.IsExact && _post != PostTransform.Probit;

    public override bool OutputsDataDependent => _stringLabels is not null;

    public override bool OutputIsText(int output) => output == 0 && _stringLabels is not null;

    public override void Infer(InferContext ctx)
    {
        if (_stringLabels is not null)
        {
            throw new InvalidOperationException("A classifier with string labels is shaped when it runs.");
        }

        int rows = CheckShape(ctx);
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

        MlClassifierParts.CheckRunInput(_describe, x, Values.Features, out int rows);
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
        Chunked.Run(new Work<TX> { Kernel = this, X = x, Labels = labels, Scores = scores, Rows = rows, Path = run.Path }, ChunksFor(rows), run.Threads);
    }

    private struct Work<TX> : IChunkWork
        where TX : unmanaged, INumberBase<TX>
    {
        public SvmClassifierKernel Kernel;
        public Tensor X, Labels, Scores;
        public int Rows;
        public KernelPath Path;

        public void RunChunk(int chunk)
        {
            SvmClassifierKernel k = Kernel;
            SvmKernelValues v = k.Values;
            int first = chunk * k.RowsPerChunk, last = Math.Min(Rows, first + k.RowsPerChunk);
            bool wantScores = !Scores.IsEmpty;
            ReadOnlySpan<TX> x = X.Data<TX>();
            Span<long> labels = Labels.MutableData<long>();
            Span<float> scores = wantScores ? Scores.MutableData<float>() : default;
            int columns = k.ScoreColumns;
            Span<float> row = MlScratch.Rows(v.Features).AsSpan(0, v.Features);
            Span<float> kv = MlScratch.Floats(v.Padded);
            Span<float> pair = MlScratch.Scores(k._pairs).AsSpan(0, k._pairs);
            for (int r = first; r < last; r++)
            {
                for (int i = 0; i < row.Length; i++)
                {
                    row[i] = float.CreateTruncating(x[(r * row.Length) + i]);
                }

                v.Compute(Path, row, kv);
                k.PairScores(kv, pair);
                Span<float> z = wantScores ? scores.Slice(r * columns, columns) : default;
                labels[r] = k._labels[k.Classify(pair, z)];
            }
        }
    }

    // The score of every pair (i, j), i < j, in the order (0,1), (0,2), ..., (1,2), ...: the support vectors of class i weighted by
    // the coefficient row j - 1 plus those of class j weighted by row i, plus rho (the one-against-one layout of the specification
    // and of LIBSVM, with ONNX Runtime's sign convention for rho: it is added).
    private void PairScores(ReadOnlySpan<float> kv, Span<float> pair)
    {
        int total = Values.Count;
        int n = 0;
        for (int i = 0; i < _classes; i++)
        {
            for (int j = i + 1; j < _classes; j++)
            {
                double acc = WeightedSum(_coefficients.AsSpan((j - 1) * total, total), kv, _classStart[i], _classStart[i + 1]);
                acc += WeightedSum(_coefficients.AsSpan(i * total, total), kv, _classStart[j], _classStart[j + 1]);
                pair[n] = (float)(acc + _rho[n]);
                n++;
            }
        }
    }

    // Returns the class index of the row and writes its scores to z (nothing when z is empty).
    private int Classify(ReadOnlySpan<float> pair, Span<float> z)
    {
        if (_classes == 2)
        {
            float s = pair[0];
            if (!z.IsEmpty)
            {
                if (Probabilities)
                {
                    double p0 = PairwiseProbability(0, s);
                    z[0] = (float)p0;
                    z[1] = (float)(1.0 - p0);
                    MlPost.Apply(_post, z);
                }
                else
                {
                    MlPost.BinaryFromOne(_post, s, z, negatedPair: true);
                }
            }

            // A positive score is class 0 (the first of the pair).
            return s > 0f ? 0 : 1;
        }

        // One-against-one voting: a positive pair score votes for the first class of the pair, anything else for the second.
        // The class with the most votes wins and the first of equals does.
        Span<int> votes = MlScratch.Ints(_classes).AsSpan(0, _classes);
        votes.Clear();
        int n = 0;
        for (int i = 0; i < _classes; i++)
        {
            for (int j = i + 1; j < _classes; j++)
            {
                votes[pair[n] > 0f ? i : j]++;
                n++;
            }
        }

        int best = 0;
        for (int c = 1; c < _classes; c++)
        {
            if (votes[c] > votes[best])
            {
                best = c;
            }
        }

        if (!z.IsEmpty)
        {
            if (Probabilities)
            {
                Couple(pair, z);
            }
            else
            {
                pair.CopyTo(z);
            }

            MlPost.Apply(_post, z);
        }

        return best;
    }

    // Platt's sigmoid of one pair's score, 1 / (1 + exp(A s + B)), clipped to [1e-7, 1 - 1e-7] as LIBSVM does (Chang and Lin 2011).
    private double PairwiseProbability(int pairIndex, float score)
    {
        float t = (score * _probA![pairIndex]) + _probB![pairIndex];
        double p = MlPost.Logistic(-t);
        return Math.Min(Math.Max(p, 1e-7), 1.0 - 1e-7);
    }

    // Pairwise coupling, method 2 of Wu, Lin and Weng, "Probability estimates for multi-class classification by pairwise coupling",
    // JMLR 5 (2004), in the form of the appendix of the LIBSVM paper: minimise p'Qp subject to sum p = 1 by the iteration
    // there, stopping when the largest |(Qp)_t - p'Qp| is below 0.005 / k or after max(100, k) sweeps.
    private void Couple(ReadOnlySpan<float> pair, Span<float> z)
    {
        int k = _classes;
        double[] work = MlScratch.Doubles((2 * k * k) + (2 * k));
        Span<double> r = work.AsSpan(0, k * k), q = work.AsSpan(k * k, k * k), qp = work.AsSpan(2 * k * k, k), p = work.AsSpan((2 * k * k) + k, k);
        int n = 0;
        for (int i = 0; i < k; i++)
        {
            for (int j = i + 1; j < k; j++)
            {
                double pr = PairwiseProbability(n, pair[n]);
                r[(i * k) + j] = pr;
                r[(j * k) + i] = 1.0 - pr;
                n++;
            }
        }

        for (int t = 0; t < k; t++)
        {
            p[t] = 1.0 / k;
            q[(t * k) + t] = 0;
            for (int j = 0; j < t; j++)
            {
                q[(t * k) + t] += r[(j * k) + t] * r[(j * k) + t];
                q[(t * k) + j] = q[(j * k) + t];
            }

            for (int j = t + 1; j < k; j++)
            {
                q[(t * k) + t] += r[(j * k) + t] * r[(j * k) + t];
                q[(t * k) + j] = -r[(j * k) + t] * r[(t * k) + j];
            }
        }

        double eps = 0.005 / k;
        int sweeps = Math.Max(100, k);
        for (int it = 0; it < sweeps; it++)
        {
            double pQp = 0;
            for (int t = 0; t < k; t++)
            {
                double s = 0;
                for (int j = 0; j < k; j++)
                {
                    s += q[(t * k) + j] * p[j];
                }

                qp[t] = s;
                pQp += p[t] * s;
            }

            double maxError = 0;
            for (int t = 0; t < k; t++)
            {
                maxError = Math.Max(maxError, Math.Abs(qp[t] - pQp));
            }

            if (maxError < eps)
            {
                break;
            }

            for (int t = 0; t < k; t++)
            {
                double diff = (-qp[t] + pQp) / q[(t * k) + t];
                p[t] += diff;
                pQp = (pQp + (diff * ((diff * q[(t * k) + t]) + (2 * qp[t])))) / (1 + diff) / (1 + diff);
                for (int j = 0; j < k; j++)
                {
                    qp[j] = (qp[j] + (diff * q[(t * k) + j])) / (1 + diff);
                    p[j] /= 1 + diff;
                }
            }
        }

        for (int c = 0; c < k; c++)
        {
            z[c] = (float)p[c];
        }
    }
}
