using System;
using System.Collections.Immutable;
using RecursiveAI.OneModel.Graph.Runtime;
using RecursiveAI.OneModel.Tensors;

namespace RecursiveAI.OneModel.Graph.Operators.Ml;

// ai.onnx.ml preprocessing: Scaler, Normalizer, Binarizer, Imputer and FeatureVectorizer (all opset 1). docs/ops-ml.md, "Preprocessing
// and encoders", is the normative text.
//
// They are elementwise or row-wise, so each output element depends on the same row of the input only. Every operation is one IEEE
// add, subtract, multiply, divide or square root in a stated type, applied in a fixed order with no fused multiply-add, so the fast and
// exact modes give the same bits on every machine and these kernels are exact.

/// <summary>The registrations of the ai.onnx.ml preprocessing and encoder operators.</summary>
internal static class PreprocessOps
{
    public const string Domain = "ai.onnx.ml";

    public static readonly OpDef[] Defs =
    [
        new("Scaler", 1, int.MaxValue, static n => new ScalerKernel(n), Domain),
        new("Normalizer", 1, int.MaxValue, static n => new NormalizerKernel(n), Domain),
        new("Binarizer", 1, int.MaxValue, static n => new BinarizerKernel(n), Domain),
        new("Imputer", 1, int.MaxValue, static n => new ImputerKernel(n), Domain),
        new("FeatureVectorizer", 1, int.MaxValue, static n => new FeatureVectorizerKernel(n), Domain),
        new("OneHotEncoder", 1, int.MaxValue, static n => new OneHotEncoderKernel(n), Domain),
        new("LabelEncoder", 1, 1, static n => new CategoryMapperKernel(n, labelEncoder1: true), Domain),
        new("LabelEncoder", 2, int.MaxValue, static n => new LabelEncoderKernel(n), Domain),
        new("CategoryMapper", 1, int.MaxValue, static n => new CategoryMapperKernel(n, labelEncoder1: false), Domain),
        new("ArrayFeatureExtractor", 1, int.MaxValue, static n => new ArrayFeatureExtractorKernel(n), Domain),
        new("DictVectorizer", 1, int.MaxValue, static n => new DictVectorizerKernel(n), Domain),
        new("CastMap", 1, int.MaxValue, static n => new CastMapKernel(n), Domain),
    ];

    /// <summary>The last dimension of a shape, which is the feature count of the preprocessing operators (a scalar has one feature).</summary>
    public static int Features(Shape s) => s.Rank == 0 ? 1 : s[s.Rank - 1];

    /// <summary>Checks that input 0 is one of the numeric types the operator takes, and returns it.</summary>
    public static DType NumericInput(InferContext ctx, string what)
    {
        if (!ctx.HasInput(0))
        {
            throw ctx.Fail("expects one input");
        }

        DType t = ctx.InputType(0);
        if (t is not (DType.F32 or DType.F64 or DType.I64 or DType.I32))
        {
            throw ctx.Unsupported($"the input is {t}; {what} takes float32, float64, int64 or int32");
        }

        return t;
    }

    /// <summary>Reads a list-of-floats attribute that must have the given type, or an empty array when it is absent.</summary>
    public static ImmutableArray<float> Floats(NodeInfo node, string name) => node.Find(name) is null ? [] : node.GetFloats(name);

    /// <summary>Reads a list-of-ints attribute that must have the given type, or an empty array when it is absent.</summary>
    public static ImmutableArray<long> Ints(NodeInfo node, string name) => node.Find(name) is null ? [] : node.GetInts(name);

    /// <summary>Converts an int64 to float32 the way the other kernels do: round to nearest even.</summary>
    public static float ToFloat(long v) => (float)v;

    /// <summary>
    /// The cast of a float to int64 that the encoders use: truncation toward zero, and the x86 result (the smallest int64) for NaN and
    /// out-of-range values, so the result is the same on every machine (ONNX Runtime on x64 gives these values).
    /// </summary>
    public static long TruncateToInt64(double v) =>
        v >= -9223372036854775808.0 && v < 9223372036854775808.0 ? (long)v : long.MinValue;
}

/// <summary>Scaler: Y = (X - offset) * scale, float32 output.</summary>
internal sealed class ScalerKernel : OpKernel
{
    private readonly float[] _offset, _scale;
    private readonly double[] _offsetD, _scaleD;

    public ScalerKernel(NodeInfo node)
    {
        ImmutableArray<float> o = PreprocessOps.Floats(node, "offset"), s = PreprocessOps.Floats(node, "scale");
        if (o.IsDefaultOrEmpty || s.IsDefaultOrEmpty)
        {
            throw node.Error("both 'offset' and 'scale' are required and must not be empty");
        }

        if (o.Length != s.Length)
        {
            throw node.Error($"'offset' has {o.Length} values and 'scale' has {s.Length}; they must be the same length");
        }

        _offset = [.. o];
        _scale = [.. s];
        _offsetD = new double[o.Length];
        _scaleD = new double[o.Length];
        for (int i = 0; i < _offset.Length; i++)
        {
            _offsetD[i] = _offset[i];
            _scaleD[i] = _scale[i];
        }
    }

    public override bool SupportsExact => true;

    public override int InPlaceInput => -1;

    public override void Infer(InferContext ctx)
    {
        PreprocessOps.NumericInput(ctx, "Scaler");
        Shape s = ctx.InputShape(0);
        int f = PreprocessOps.Features(s);
        if (_offset.Length != 1 && _offset.Length != f)
        {
            throw ctx.Fail($"'offset' and 'scale' have {_offset.Length} values but the input {s} has {f} features; they must have 1 or {f}");
        }

        ctx.SetOutput(0, DType.F32, s);
    }

    public override void Run(in OpRun run)
    {
        Tensor x = run.Inputs[0];
        Span<float> y = run.Outputs[0].MutableData<float>();
        int f = PreprocessOps.Features(x.Shape);
        bool one = _offset.Length == 1;
        int rows = f == 0 ? 0 : y.Length / f;
        switch (x.DType)
        {
            case DType.F32:
            {
                ReadOnlySpan<float> xs = x.Data<float>();
                for (int r = 0; r < rows; r++)
                {
                    for (int c = 0; c < f; c++)
                    {
                        int k = one ? 0 : c;
                        y[(r * f) + c] = (xs[(r * f) + c] - _offset[k]) * _scale[k];
                    }
                }

                break;
            }

            case DType.F64:
            {
                ReadOnlySpan<double> xs = x.Data<double>();
                for (int r = 0; r < rows; r++)
                {
                    for (int c = 0; c < f; c++)
                    {
                        int k = one ? 0 : c;
                        y[(r * f) + c] = (float)((xs[(r * f) + c] - _offsetD[k]) * _scaleD[k]);
                    }
                }

                break;
            }

            case DType.I64:
            {
                ReadOnlySpan<long> xs = x.Data<long>();
                for (int r = 0; r < rows; r++)
                {
                    for (int c = 0; c < f; c++)
                    {
                        int k = one ? 0 : c;
                        y[(r * f) + c] = (PreprocessOps.ToFloat(xs[(r * f) + c]) - _offset[k]) * _scale[k];
                    }
                }

                break;
            }

            default:
            {
                ReadOnlySpan<int> xs = x.Data<int>();
                for (int r = 0; r < rows; r++)
                {
                    for (int c = 0; c < f; c++)
                    {
                        int k = one ? 0 : c;
                        y[(r * f) + c] = ((float)xs[(r * f) + c] - _offset[k]) * _scale[k];
                    }
                }

                break;
            }
        }
    }
}

/// <summary>Normalizer: each row divided by its max, L1 norm or L2 norm; computed in float32 whatever the input type.</summary>
internal sealed class NormalizerKernel : OpKernel
{
    private enum Norm
    {
        Max,
        L1,
        L2,
    }

    private readonly Norm _norm;

    public NormalizerKernel(NodeInfo node)
    {
        string s = node.GetString("norm", "MAX");
        _norm = s switch
        {
            "MAX" => Norm.Max,
            "L1" => Norm.L1,
            "L2" => Norm.L2,
            _ => throw node.Error($"attribute 'norm' is '{s}', expected MAX, L1 or L2"),
        };
    }

    public override bool SupportsExact => true;

    public override void Infer(InferContext ctx)
    {
        PreprocessOps.NumericInput(ctx, "Normalizer");
        Shape s = ctx.InputShape(0);
        if (s.Rank is < 1 or > 2)
        {
            throw ctx.Fail($"the input {s} must be [C] or [N, C]");
        }

        ctx.SetOutput(0, DType.F32, s);
    }

    public override void Run(in OpRun run)
    {
        Tensor x = run.Inputs[0];
        Span<float> y = run.Outputs[0].MutableData<float>();
        int c = x.Shape[x.Rank - 1];
        int rows = c == 0 ? 0 : y.Length / c;
        for (int r = 0; r < rows; r++)
        {
            Span<float> row = y.Slice(r * c, c);
            Load(x, r * c, row);
            Row(row);
        }
    }

    // The row's values as float32: a double or an integer is rounded to nearest even once, then everything happens in float32.
    private static void Load(Tensor x, int at, Span<float> row)
    {
        switch (x.DType)
        {
            case DType.F32: x.Data<float>().Slice(at, row.Length).CopyTo(row); break;
            case DType.F64:
            {
                ReadOnlySpan<double> s = x.Data<double>().Slice(at, row.Length);
                for (int i = 0; i < row.Length; i++)
                {
                    row[i] = (float)s[i];
                }

                break;
            }

            case DType.I64:
            {
                ReadOnlySpan<long> s = x.Data<long>().Slice(at, row.Length);
                for (int i = 0; i < row.Length; i++)
                {
                    row[i] = PreprocessOps.ToFloat(s[i]);
                }

                break;
            }

            default:
            {
                ReadOnlySpan<int> s = x.Data<int>().Slice(at, row.Length);
                for (int i = 0; i < row.Length; i++)
                {
                    row[i] = s[i];
                }

                break;
            }
        }
    }

    private void Row(Span<float> row)
    {
        float d;
        switch (_norm)
        {
            case Norm.Max:
                // The largest value, not the largest magnitude, as the specification writes it; NaNs are skipped.
                d = float.NegativeInfinity;
                foreach (float v in row)
                {
                    if (v > d)
                    {
                        d = v;
                    }
                }

                if (d == 0)
                {
                    return;
                }

                for (int i = 0; i < row.Length; i++)
                {
                    row[i] /= d;
                }

                return;

            case Norm.L1:
                d = 0;
                foreach (float v in row)
                {
                    d += MathF.Abs(v);
                }

                if (d == 0)
                {
                    return;
                }

                for (int i = 0; i < row.Length; i++)
                {
                    row[i] /= d;
                }

                return;

            default:
                d = 0;
                foreach (float v in row)
                {
                    d += v * v;
                }

                if (d == 0)
                {
                    return;
                }

                // sqrt(x^2 / sum) with the sign of x put back: the specification's formula loses it.
                for (int i = 0; i < row.Length; i++)
                {
                    float v = row[i];
                    float q = MathF.Sqrt((v * v) / d);
                    row[i] = v < 0 ? -q : q;
                }

                return;
        }
    }
}

/// <summary>Binarizer: 1 where the value is greater than the threshold, else 0, in the input's type.</summary>
internal sealed class BinarizerKernel : OpKernel
{
    private readonly float _threshold;

    public BinarizerKernel(NodeInfo node)
    {
        _threshold = node.GetFloat("threshold", 0f);
    }

    public override bool SupportsExact => true;

    public override int InPlaceInput => 0;

    public override void Infer(InferContext ctx)
    {
        DType t = PreprocessOps.NumericInput(ctx, "Binarizer");
        ctx.SetOutput(0, t, ctx.InputShape(0));
    }

    public override void Run(in OpRun run)
    {
        Tensor x = run.Inputs[0];
        Tensor y = run.Outputs[0];
        double t = _threshold;
        switch (x.DType)
        {
            case DType.F32:
            {
                ReadOnlySpan<float> s = x.Data<float>();
                Span<float> d = y.MutableData<float>();
                for (int i = 0; i < s.Length; i++)
                {
                    d[i] = s[i] > _threshold ? 1f : 0f;
                }

                break;
            }

            case DType.F64:
            {
                ReadOnlySpan<double> s = x.Data<double>();
                Span<double> d = y.MutableData<double>();
                for (int i = 0; i < s.Length; i++)
                {
                    d[i] = s[i] > t ? 1.0 : 0.0;
                }

                break;
            }

            case DType.I64:
            {
                ReadOnlySpan<long> s = x.Data<long>();
                Span<long> d = y.MutableData<long>();
                for (int i = 0; i < s.Length; i++)
                {
                    d[i] = s[i] > t ? 1 : 0;
                }

                break;
            }

            default:
            {
                ReadOnlySpan<int> s = x.Data<int>();
                Span<int> d = y.MutableData<int>();
                for (int i = 0; i < s.Length; i++)
                {
                    d[i] = s[i] > t ? 1 : 0;
                }

                break;
            }
        }
    }
}

/// <summary>Imputer: replaces one value (or NaN) with the imputed value of the feature.</summary>
internal sealed class ImputerKernel : OpKernel
{
    private readonly ImmutableArray<float> _floats;
    private readonly ImmutableArray<long> _ints;
    private readonly float _replacedFloat;
    private readonly long _replacedInt;

    public ImputerKernel(NodeInfo node)
    {
        _floats = PreprocessOps.Floats(node, "imputed_value_floats");
        _ints = PreprocessOps.Ints(node, "imputed_value_int64s");
        if (_floats.IsDefaultOrEmpty == _ints.IsDefaultOrEmpty)
        {
            throw node.Error("exactly one of 'imputed_value_floats' and 'imputed_value_int64s' is required, and it must not be empty");
        }

        _replacedFloat = node.GetFloat("replaced_value_float", 0f);
        _replacedInt = node.GetInt("replaced_value_int64", 0);
    }

    public override bool SupportsExact => true;

    public override int InPlaceInput => 0;

    public override void Infer(InferContext ctx)
    {
        DType t = PreprocessOps.NumericInput(ctx, "Imputer");
        bool floating = t is DType.F32 or DType.F64;
        if (floating != !_floats.IsDefaultOrEmpty)
        {
            throw ctx.Fail($"the input is {t} but the node gives its imputed values as {(floating ? "int64s" : "floats")}; " +
                (floating ? "a float input needs 'imputed_value_floats'" : "an integer input needs 'imputed_value_int64s'"));
        }

        Shape s = ctx.InputShape(0);
        int f = PreprocessOps.Features(s);
        int n = floating ? _floats.Length : _ints.Length;
        if (n != 1 && n != f)
        {
            throw ctx.Fail($"the node has {n} imputed values but the input {s} has {f} features; it needs 1 or {f}");
        }

        if (t == DType.I32)
        {
            foreach (long v in _ints)
            {
                if (v < int.MinValue || v > int.MaxValue)
                {
                    throw ctx.Fail($"the imputed value {v} does not fit an int32 input");
                }
            }
        }

        ctx.SetOutput(0, t, s);
    }

    public override void Run(in OpRun run)
    {
        Tensor x = run.Inputs[0];
        Tensor y = run.Outputs[0];
        int f = PreprocessOps.Features(x.Shape);
        int n = x.Length;
        switch (x.DType)
        {
            case DType.F32:
            {
                ReadOnlySpan<float> s = x.Data<float>();
                Span<float> d = y.MutableData<float>();
                bool nan = float.IsNaN(_replacedFloat);
                bool one = _floats.Length == 1;
                for (int i = 0; i < n; i++)
                {
                    float v = s[i];
                    d[i] = (nan ? float.IsNaN(v) : v == _replacedFloat) ? _floats[one ? 0 : i % f] : v;
                }

                break;
            }

            case DType.F64:
            {
                ReadOnlySpan<double> s = x.Data<double>();
                Span<double> d = y.MutableData<double>();
                double rep = _replacedFloat;
                bool nan = double.IsNaN(rep);
                bool one = _floats.Length == 1;
                for (int i = 0; i < n; i++)
                {
                    double v = s[i];
                    d[i] = (nan ? double.IsNaN(v) : v == rep) ? _floats[one ? 0 : i % f] : v;
                }

                break;
            }

            case DType.I64:
            {
                ReadOnlySpan<long> s = x.Data<long>();
                Span<long> d = y.MutableData<long>();
                bool one = _ints.Length == 1;
                for (int i = 0; i < n; i++)
                {
                    d[i] = s[i] == _replacedInt ? _ints[one ? 0 : i % f] : s[i];
                }

                break;
            }

            default:
            {
                ReadOnlySpan<int> s = x.Data<int>();
                Span<int> d = y.MutableData<int>();
                bool one = _ints.Length == 1;
                for (int i = 0; i < n; i++)
                {
                    d[i] = s[i] == _replacedInt ? (int)_ints[one ? 0 : i % f] : s[i];
                }

                break;
            }
        }
    }
}

/// <summary>FeatureVectorizer: concatenates its inputs along the feature axis into float32, each input cut or zero-padded to its stated width.</summary>
internal sealed class FeatureVectorizerKernel : OpKernel
{
    private readonly int[] _widths;
    private readonly int _total;

    public FeatureVectorizerKernel(NodeInfo node)
    {
        ImmutableArray<long> dims = PreprocessOps.Ints(node, "inputdimensions");
        if (dims.IsDefaultOrEmpty)
        {
            throw node.Error("attribute 'inputdimensions' is required and must not be empty");
        }

        if (dims.Length != node.InputCount)
        {
            throw node.Error($"'inputdimensions' has {dims.Length} values but the node has {node.InputCount} inputs");
        }

        _widths = new int[dims.Length];
        long total = 0;
        for (int i = 0; i < dims.Length; i++)
        {
            if (dims[i] < 0 || dims[i] > (1 << 24))
            {
                throw node.Error($"'inputdimensions' value {dims[i]} at position {i} is outside 0 to {1 << 24}");
            }

            _widths[i] = (int)dims[i];
            total += dims[i];
        }

        if (total > (1 << 26))
        {
            throw node.Error($"the inputs add up to {total} features; the limit is {1 << 26}");
        }

        _total = (int)total;
    }

    public override bool SupportsExact => true;

    private static int Rows(Shape s) => s.Rank <= 1 ? 1 : s[0];

    private static long Cols(Shape s)
    {
        if (s.Rank == 0)
        {
            return 1;
        }

        long c = s.Rank == 1 ? s[0] : 1;
        for (int d = 1; d < s.Rank && s.Rank > 1; d++)
        {
            c *= s[d];
        }

        return c;
    }

    public override void Infer(InferContext ctx)
    {
        DType first = PreprocessOps.NumericInput(ctx, "FeatureVectorizer");
        int rows = Rows(ctx.InputShape(0));
        for (int i = 0; i < _widths.Length; i++)
        {
            if (!ctx.HasInput(i))
            {
                throw ctx.Fail($"input {i} is missing");
            }

            if (ctx.InputType(i) != first)
            {
                throw ctx.Fail($"input {i} is {ctx.InputType(i)} but input 0 is {first}; all inputs must have the same element type");
            }

            if (Rows(ctx.InputShape(i)) != rows)
            {
                throw ctx.Fail($"input {i} {ctx.InputShape(i)} has {Rows(ctx.InputShape(i))} rows but input 0 has {rows}");
            }
        }

        ctx.SetOutput(0, DType.F32, Shape.Create(rows, _total));
    }

    public override void Run(in OpRun run)
    {
        Span<float> y = run.Outputs[0].MutableData<float>();
        y.Clear();
        int rows = Rows(run.Inputs[0].Shape);
        int at = 0;
        for (int i = 0; i < _widths.Length; i++)
        {
            Tensor x = run.Inputs[i];
            int cols = (int)Math.Min(Cols(x.Shape), int.MaxValue);
            int take = Math.Min(cols, _widths[i]);
            for (int r = 0; r < rows; r++)
            {
                int src = r * cols, dst = (r * _total) + at;
                switch (x.DType)
                {
                    case DType.F32: x.Data<float>().Slice(src, take).CopyTo(y.Slice(dst)); break;
                    case DType.F64:
                    {
                        ReadOnlySpan<double> s = x.Data<double>().Slice(src, take);
                        for (int c = 0; c < take; c++)
                        {
                            y[dst + c] = (float)s[c];
                        }

                        break;
                    }

                    case DType.I64:
                    {
                        ReadOnlySpan<long> s = x.Data<long>().Slice(src, take);
                        for (int c = 0; c < take; c++)
                        {
                            y[dst + c] = PreprocessOps.ToFloat(s[c]);
                        }

                        break;
                    }

                    default:
                    {
                        ReadOnlySpan<int> s = x.Data<int>().Slice(src, take);
                        for (int c = 0; c < take; c++)
                        {
                            y[dst + c] = s[c];
                        }

                        break;
                    }
                }
            }

            at += _widths[i];
        }
    }
}
