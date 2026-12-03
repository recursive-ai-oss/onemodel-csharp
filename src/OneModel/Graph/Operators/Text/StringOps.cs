using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text;
using System.Text.RegularExpressions;
using RecursiveAI.OneModel.Graph.Runtime;
using RecursiveAI.OneModel.Tensors;

namespace RecursiveAI.OneModel.Graph.Operators.Text;

/// <summary>Shared parts of the operators that read string tensors: they are shaped at run time, because a string tensor's shape is inside its bytes.</summary>
internal abstract class TextKernel : OpKernel
{
    public override bool SupportsExact => true;

    public override bool OutputsDataDependent => true;

    public override bool AcceptsText => true;

    public override void Infer(InferContext ctx) => throw new InvalidOperationException("A text operator is shaped at run time.");

    protected static StringBuffer ReadInput(in OpRun run, int i, NodeInfo info, out Shape shape)
    {
        Tensor x = run.Inputs[i];
        if (x.IsEmpty || !PackedStrings.IsStrings(x))
        {
            throw new SessionException(SessionErrorKind.InvalidInput, $"{info.Describe()}: input {i} must be a string tensor.", info.Name);
        }

        return StringBuffer.Read(x, out shape);
    }
}

/// <summary>StringConcat (opset 20): element-wise concatenation with NumPy broadcasting.</summary>
internal sealed class StringConcatOp : TextKernel
{
    public static readonly OpDef Def = new("StringConcat", 20, int.MaxValue, static n => new StringConcatOp(n));

    private readonly NodeInfo _info;

    private StringConcatOp(NodeInfo info) => _info = info;

    public override bool OutputIsText(int output) => true;

    public override void Run(in OpRun run)
    {
        StringBuffer a = ReadInput(run, 0, _info, out Shape sa), b = ReadInput(run, 1, _info, out Shape sb);
        if (!Shape.TryBroadcast(sa, sb, out Shape so))
        {
            throw new SessionException(SessionErrorKind.InvalidInput, $"{_info.Describe()}: shapes {sa} and {sb} cannot be broadcast together.", _info.Name);
        }

        var result = new StringBuffer(so.Length);
        int rank = so.Rank;
        int[] strideA = new int[Shape.MaxRank], strideB = new int[Shape.MaxRank], idx = new int[Shape.MaxRank];
        BroadcastStrides(sa, rank, strideA);
        BroadcastStrides(sb, rank, strideB);
        int total = so.Length;
        byte[] joined = [];
        for (int k = 0; k < total; k++)
        {
            int oa = 0, ob = 0;
            for (int d = 0; d < rank; d++)
            {
                oa += idx[d] * strideA[d];
                ob += idx[d] * strideB[d];
            }

            ReadOnlySpan<byte> x = a[oa], y = b[ob];
            if ((long)x.Length + y.Length > int.MaxValue)
            {
                throw new SessionException(SessionErrorKind.InvalidInput, $"{_info.Describe()}: a result string would take more than 2 GiB.", _info.Name);
            }

            if (joined.Length < x.Length + y.Length)
            {
                joined = new byte[x.Length + y.Length];
            }

            x.CopyTo(joined);
            y.CopyTo(joined.AsSpan(x.Length));
            result.Add(joined.AsSpan(0, x.Length + y.Length));
            for (int d = rank - 1; d >= 0; d--)
            {
                if (++idx[d] < so[d])
                {
                    break;
                }

                idx[d] = 0;
            }
        }

        result.Emit(run, 0, so);
    }

    // Strides (in elements) of an input read through the output's shape: 0 along broadcast axes.
    private static void BroadcastStrides(Shape s, int outRank, int[] strides)
    {
        int stride = 1;
        for (int d = outRank - 1; d >= 0; d--)
        {
            int sd = d - (outRank - s.Rank);
            if (sd < 0)
            {
                strides[d] = 0;
            }
            else
            {
                strides[d] = s[sd] == 1 ? 0 : stride;
                stride *= s[sd];
            }
        }
    }
}

/// <summary>StringNormalizer (opset 10): removes stop words, then changes case.</summary>
internal sealed class StringNormalizerOp : TextKernel
{
    public static readonly OpDef Def = new("StringNormalizer", 10, int.MaxValue, static n => new StringNormalizerOp(n));

    private readonly NodeInfo _info;
    private readonly HashSet<string> _stop;
    private readonly bool _caseSensitive;
    private readonly int _action; // 0 none, 1 lower, 2 upper

    private StringNormalizerOp(NodeInfo n)
    {
        _info = n;
        _caseSensitive = n.GetInt("is_case_sensitive", 0) != 0;
        string act = n.GetString("case_change_action", "NONE");
        _action = act switch
        {
            "NONE" => 0,
            "LOWER" => 1,
            "UPPER" => 2,
            _ => throw n.Error($"case_change_action '{act}' is not one of NONE, LOWER, UPPER"),
        };

        _stop = new HashSet<string>(StringComparer.Ordinal);
        if (n.Find("stopwords") is { } a)
        {
            if (a.Type != IrAttributeType.Texts)
            {
                throw n.Error("attribute 'stopwords' must be a list of strings");
            }

            foreach (ReadOnlyMemory<byte> w in a.Texts)
            {
                _stop.Add(Key(Encoding.UTF8.GetString(w.Span)));
            }
        }
    }

    public override bool OutputIsText(int output) => true;

    private string Key(string s) => _caseSensitive ? s : s.ToLowerInvariant();

    public override void Run(in OpRun run)
    {
        StringBuffer x = ReadInput(run, 0, _info, out Shape shape);
        if (shape.Rank is not (1 or 2) || (shape.Rank == 2 && shape[0] != 1))
        {
            throw new SessionException(SessionErrorKind.InvalidInput, $"{_info.Describe()}: the input {shape} must be [C] or [1, C].", _info.Name);
        }

        var result = new StringBuffer(x.Count);
        for (int i = 0; i < x.Count; i++)
        {
            ReadOnlySpan<byte> s = x[i];
            if (_stop.Count > 0 && _stop.Contains(Key(Encoding.UTF8.GetString(s))))
            {
                continue;
            }

            if (_action == 0)
            {
                result.Add(s);
            }
            else
            {
                string t = Encoding.UTF8.GetString(s);
                result.Add(_action == 1 ? t.ToLowerInvariant() : t.ToUpperInvariant());
            }
        }

        // A tensor with every element dropped is one empty string, in the rank of the input.
        Shape outShape;
        if (result.Count == 0)
        {
            result.AddEmpty();
            outShape = shape.Rank == 1 ? Shape.Create(1) : Shape.Create(1, 1);
        }
        else
        {
            outShape = shape.Rank == 1 ? Shape.Create(result.Count) : Shape.Create(1, result.Count);
        }

        result.Emit(run, 0, outShape);
    }
}

/// <summary>StringSplit (opset 20): splits every string on a delimiter, padding rows with empty strings.</summary>
internal sealed class StringSplitOp : TextKernel
{
    public static readonly OpDef Def = new("StringSplit", 20, int.MaxValue, static n => new StringSplitOp(n));

    private readonly NodeInfo _info;
    private readonly byte[] _delimiter;
    private readonly long _maxSplit;

    private StringSplitOp(NodeInfo n)
    {
        _info = n;
        _delimiter = Encoding.UTF8.GetBytes(n.GetString("delimiter", ""));
        _maxSplit = n.Has("maxsplit") ? n.GetInt("maxsplit", -1) : -1;
    }

    public override bool OutputIsText(int output) => output == 0;

    public override void Run(in OpRun run)
    {
        StringBuffer x = ReadInput(run, 0, _info, out Shape shape);
        var pieces = new List<(int Row, int Start, int Length)>();
        var counts = new int[x.Count];
        int maxCount = 0;
        for (int i = 0; i < x.Count; i++)
        {
            int before = pieces.Count;
            Split(x[i], i, pieces);
            counts[i] = pieces.Count - before;
            maxCount = Math.Max(maxCount, counts[i]);
        }

        // Rows are padded to the longest; an empty input tensor has nothing to pad to.
        long total = (long)x.Count * maxCount;
        if (total > int.MaxValue / 4)
        {
            throw new SessionException(SessionErrorKind.InvalidInput, $"{_info.Describe()}: the result has too many elements.", _info.Name);
        }

        var result = new StringBuffer((int)total);
        int p = 0;
        for (int i = 0; i < x.Count; i++)
        {
            ReadOnlySpan<byte> s = x[i];
            for (int j = 0; j < maxCount; j++)
            {
                if (j < counts[i])
                {
                    (_, int start, int len) = pieces[p++];
                    result.Add(s.Slice(start, len));
                }
                else
                {
                    result.AddEmpty();
                }
            }
        }

        int[] dims = new int[shape.Rank + 1];
        shape.Dimensions.CopyTo(dims);
        dims[shape.Rank] = maxCount;
        result.Emit(run, 0, Shape.Create(dims));
        Tensor z = run.AllocateOutput(1, DType.I64, shape);
        Span<long> zd = z.MutableData<long>();
        for (int i = 0; i < zd.Length; i++)
        {
            zd[i] = counts[i];
        }
    }

    private void Split(ReadOnlySpan<byte> s, int row, List<(int, int, int)> pieces)
    {
        long splits = 0;
        if (s.Length == 0)
        {
            // An empty string has no pieces at all, so its count is 0 (ONNX Runtime's behaviour; the spec is silent).
            return;
        }

        if (_delimiter.Length == 0)
        {
            // Runs of spaces separate (only the space character: tabs and newlines stay inside a piece, as ONNX Runtime does);
            // leading and trailing spaces are dropped, including those of a remainder left by maxsplit.
            int i = 0;
            while (true)
            {
                while (i < s.Length && IsSpace(s[i]))
                {
                    i++;
                }

                if (i >= s.Length)
                {
                    return;
                }

                if (_maxSplit >= 0 && splits >= _maxSplit)
                {
                    int end = s.Length;
                    while (end > i && s[end - 1] == (byte)' ')
                    {
                        end--;
                    }

                    pieces.Add((row, i, end - i));
                    return;
                }

                int start = i;
                while (i < s.Length && !IsSpace(s[i]))
                {
                    i++;
                }

                pieces.Add((row, start, i - start));
                splits++;
            }
        }

        int at = 0;
        while (true)
        {
            if (_maxSplit >= 0 && splits >= _maxSplit)
            {
                pieces.Add((row, at, s.Length - at));
                return;
            }

            int k = s.Slice(at).IndexOf(_delimiter);
            if (k < 0)
            {
                pieces.Add((row, at, s.Length - at));
                return;
            }

            pieces.Add((row, at, k));
            at += k + _delimiter.Length;
            splits++;
        }
    }

    private static bool IsSpace(byte c) => c == (byte)' ';
}

/// <summary>RegexFullMatch (opset 20): true where the whole string matches the pattern (RE2 syntax, see <see cref="Re2"/>).</summary>
internal sealed class RegexFullMatchOp : TextKernel
{
    public static readonly OpDef Def = new("RegexFullMatch", 20, int.MaxValue, static n => new RegexFullMatchOp(n));

    private readonly NodeInfo _info;
    private readonly Regex _regex;

    private RegexFullMatchOp(NodeInfo n)
    {
        _info = n;
        if (!n.Has("pattern"))
        {
            throw n.Error("missing attribute 'pattern'");
        }

        _regex = Re2.Compile(n, n.GetString("pattern", ""), Re2.Mode.FullMatch);
    }

    public override void Run(in OpRun run)
    {
        StringBuffer x = ReadInput(run, 0, _info, out Shape shape);
        Tensor y = run.AllocateOutput(0, DType.Bool, shape);
        Span<bool> d = y.MutableData<bool>();
        for (int i = 0; i < d.Length; i++)
        {
            d[i] = _regex.IsMatch(Encoding.UTF8.GetString(x[i]));
        }
    }
}
