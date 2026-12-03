using System;
using System.Globalization;
using System.Text;
using RecursiveAI.OneModel.Graph.Runtime;
using RecursiveAI.OneModel.Tensors;

namespace RecursiveAI.OneModel.Graph.Operators.Text;

/// <summary>
/// Cast between strings and numbers. Strings become numbers the way C's <c>strtod</c>, <c>strtoll</c> and <c>strtoull</c> read them
/// (leading white space skipped, the longest valid prefix used, trailing text ignored); numbers become strings in the "%.8g" style.
/// Both rules were settled by black-box output of ONNX Runtime 1.31.1 (docs/ops-strings.md), because Operators.md leaves the
/// text form open.
/// </summary>
internal sealed class TextCastKernel : OpKernel
{
    private readonly DType _to;
    private readonly bool _toString;
    private readonly NodeInfo _info;

    public TextCastKernel(NodeInfo info)
    {
        _info = info;
        if (!info.Has("to"))
        {
            throw info.Error("missing attribute 'to'");
        }

        long code = info.GetInt("to", 0);
        if (code == 8)
        {
            _toString = true;
        }
        else if (code < 0 || code > int.MaxValue || !DTypes.TryFromOnnx((int)code, out _to))
        {
            throw info.Unsupported($"cast to ONNX element type {DTypes.OnnxName((int)Math.Clamp(code, 0, int.MaxValue))} is not supported");
        }
    }

    public override bool SupportsExact => true;

    public override bool OutputsDataDependent => true;

    public override bool AcceptsText => true;

    public override bool OutputIsText(int output) => _toString;

    public override void Infer(InferContext ctx) => throw new InvalidOperationException("A text cast is shaped at run time.");

    public override void Run(in OpRun run)
    {
        Tensor x = run.Inputs[0];
        if (PackedStrings.IsStrings(x))
        {
            StringBuffer src = StringBuffer.Read(x, out Shape shape);
            if (_toString)
            {
                src.Emit(run, 0, shape);
            }
            else
            {
                ParseInto(src, run.AllocateOutput(0, _to, shape), _info);
            }

            return;
        }

        if (!_toString)
        {
            throw new SessionException(SessionErrorKind.InvalidModel, $"{_info.Describe()}: this cast takes strings or produces them.", _info.Name);
        }

        var result = new StringBuffer(x.Shape.Length);
        FormatAll(x, result);
        result.Emit(run, 0, x.Shape);
    }

    // ---- numbers to strings -------------------------------------------------------------------------------------------------

    private void FormatAll(Tensor x, StringBuffer result)
    {
        switch (x.DType)
        {
            case DType.F32: foreach (float v in x.ToArray<float>()) { result.Add(FormatG8(v)); } break;
            case DType.F64: foreach (double v in x.ToArray<double>()) { result.Add(FormatG8(v)); } break;
            case DType.F16: foreach (Half v in x.ToArray<Half>()) { result.Add(FormatG8((float)v)); } break;
            case DType.BF16: foreach (BFloat16 v in x.ToArray<BFloat16>()) { result.Add(FormatG8((float)v)); } break;
            case DType.I8: foreach (sbyte v in x.ToArray<sbyte>()) { result.Add(v.ToString(CultureInfo.InvariantCulture)); } break;
            case DType.I16: foreach (short v in x.ToArray<short>()) { result.Add(v.ToString(CultureInfo.InvariantCulture)); } break;
            case DType.I32: foreach (int v in x.ToArray<int>()) { result.Add(v.ToString(CultureInfo.InvariantCulture)); } break;
            case DType.I64: foreach (long v in x.ToArray<long>()) { result.Add(v.ToString(CultureInfo.InvariantCulture)); } break;
            case DType.U8: foreach (byte v in x.ToArray<byte>()) { result.Add(v.ToString(CultureInfo.InvariantCulture)); } break;
            case DType.U16: foreach (ushort v in x.ToArray<ushort>()) { result.Add(v.ToString(CultureInfo.InvariantCulture)); } break;
            case DType.U32: foreach (uint v in x.ToArray<uint>()) { result.Add(v.ToString(CultureInfo.InvariantCulture)); } break;
            case DType.U64: foreach (ulong v in x.ToArray<ulong>()) { result.Add(v.ToString(CultureInfo.InvariantCulture)); } break;
            case DType.Bool: foreach (bool v in x.ToArray<bool>()) { result.Add(v ? "1" : "0"); } break;
            default:
                throw new SessionException(SessionErrorKind.Unsupported, $"{_info.Describe()}: cast from {x.DType} to string is not supported.", _info.Name);
        }
    }

    /// <summary>C's "%.8g": eight significant digits, trailing zeros dropped, scientific form below 1e-4 and from 1e8; NaN, INF and -INF as ONNX Runtime writes them.</summary>
    internal static string FormatG8(double v)
    {
        if (double.IsNaN(v))
        {
            return "NaN";
        }

        if (double.IsInfinity(v))
        {
            return v > 0 ? "INF" : "-INF";
        }

        if (v == 0)
        {
            return double.IsNegative(v) ? "-0" : "0";
        }

        // "E7" is correctly rounded to eight significant digits: d.ddddddde+XXX.
        string e = Math.Abs(v).ToString("E7", CultureInfo.InvariantCulture);
        int epos = e.IndexOf('E', StringComparison.Ordinal);
        int exp = int.Parse(e.AsSpan(epos + 1), NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture);
        string digits = string.Concat(e.AsSpan(0, 1), e.AsSpan(2, epos - 2)).TrimEnd('0');
        if (digits.Length == 0)
        {
            digits = "0";
        }

        var sb = new StringBuilder();
        if (v < 0)
        {
            sb.Append('-');
        }

        if (exp < -4 || exp >= 8)
        {
            sb.Append(digits[0]);
            if (digits.Length > 1)
            {
                sb.Append('.').Append(digits, 1, digits.Length - 1);
            }

            sb.Append('e').Append(exp < 0 ? '-' : '+');
            int a = Math.Abs(exp);
            if (a < 10)
            {
                sb.Append('0');
            }

            sb.Append(a.ToString(CultureInfo.InvariantCulture));
        }
        else if (exp >= 0)
        {
            if (digits.Length <= exp + 1)
            {
                sb.Append(digits).Append('0', exp + 1 - digits.Length);
            }
            else
            {
                sb.Append(digits, 0, exp + 1).Append('.').Append(digits, exp + 1, digits.Length - exp - 1);
            }
        }
        else
        {
            sb.Append("0.").Append('0', -exp - 1).Append(digits);
        }

        return sb.ToString();
    }

    // ---- strings to numbers -------------------------------------------------------------------------------------------------

    private static void ParseInto(StringBuffer src, Tensor y, NodeInfo info)
    {
        int n = src.Count;
        try
        {
            switch (y.DType)
            {
                case DType.F32: { Span<float> d = y.MutableData<float>(); for (int i = 0; i < n; i++) { d[i] = (float)ParseDouble(src[i]); } break; }
                case DType.F64: { Span<double> d = y.MutableData<double>(); for (int i = 0; i < n; i++) { d[i] = ParseDouble(src[i]); } break; }
                case DType.F16: { Span<Half> d = y.MutableData<Half>(); for (int i = 0; i < n; i++) { d[i] = (Half)(float)ParseDouble(src[i]); } break; }
                case DType.BF16: { Span<BFloat16> d = y.MutableData<BFloat16>(); for (int i = 0; i < n; i++) { d[i] = (BFloat16)(float)ParseDouble(src[i]); } break; }
                case DType.I8: { Span<sbyte> d = y.MutableData<sbyte>(); for (int i = 0; i < n; i++) { d[i] = (sbyte)ParseSigned(src[i]); } break; }
                case DType.I16: { Span<short> d = y.MutableData<short>(); for (int i = 0; i < n; i++) { d[i] = (short)ParseSigned(src[i]); } break; }
                case DType.I32: { Span<int> d = y.MutableData<int>(); for (int i = 0; i < n; i++) { d[i] = (int)ParseSigned(src[i]); } break; }
                case DType.I64: { Span<long> d = y.MutableData<long>(); for (int i = 0; i < n; i++) { d[i] = ParseSigned(src[i]); } break; }
                case DType.U8: { Span<byte> d = y.MutableData<byte>(); for (int i = 0; i < n; i++) { d[i] = (byte)ParseUnsigned(src[i]); } break; }
                case DType.U16: { Span<ushort> d = y.MutableData<ushort>(); for (int i = 0; i < n; i++) { d[i] = (ushort)ParseUnsigned(src[i]); } break; }
                case DType.U32: { Span<uint> d = y.MutableData<uint>(); for (int i = 0; i < n; i++) { d[i] = (uint)ParseUnsigned(src[i]); } break; }
                case DType.U64: { Span<ulong> d = y.MutableData<ulong>(); for (int i = 0; i < n; i++) { d[i] = ParseUnsigned(src[i]); } break; }
                case DType.Bool: { Span<bool> d = y.MutableData<bool>(); for (int i = 0; i < n; i++) { d[i] = ParseUnsigned(src[i]) != 0; } break; }
                default:
                    throw new SessionException(SessionErrorKind.Unsupported, $"{info.Describe()}: cast from string to {y.DType} is not supported.", info.Name);
            }
        }
        catch (FormatException e)
        {
            throw new SessionException(SessionErrorKind.InvalidInput, $"{info.Describe()}: {e.Message}", info.Name);
        }
    }

    private static bool IsSpace(byte c) => c is (byte)' ' or (byte)'\t' or (byte)'\n' or 0x0B or 0x0C or (byte)'\r';

    private static string Show(ReadOnlySpan<byte> s) => Encoding.UTF8.GetString(s.Slice(0, Math.Min(s.Length, 32)));

    /// <summary>strtoll-style: optional white space and sign, then decimal digits; the rest is ignored; no digits or an overflow is an error.</summary>
    internal static long ParseSigned(ReadOnlySpan<byte> s)
    {
        int at = 0;
        while (at < s.Length && IsSpace(s[at]))
        {
            at++;
        }

        bool neg = false;
        if (at < s.Length && (s[at] == '+' || s[at] == '-'))
        {
            neg = s[at] == '-';
            at++;
        }

        int digits = 0;
        ulong v = 0;
        while (at < s.Length && s[at] is >= (byte)'0' and <= (byte)'9')
        {
            ulong d = (ulong)(s[at] - '0');
            if (v > (ulong.MaxValue - d) / 10 || (neg ? v * 10 + d > 9223372036854775808UL : v * 10 + d > long.MaxValue))
            {
                throw new FormatException($"the string '{Show(s)}' does not fit a 64-bit integer");
            }

            v = (v * 10) + d;
            digits++;
            at++;
        }

        if (digits == 0)
        {
            throw new FormatException($"the string '{Show(s)}' is not a number");
        }

        return neg ? (long)(0UL - v) : (long)v;
    }

    /// <summary>strtoull-style: as <see cref="ParseSigned"/>, but a minus sign negates modulo 2^64 and the range is that of unsigned 64-bit.</summary>
    internal static ulong ParseUnsigned(ReadOnlySpan<byte> s)
    {
        int at = 0;
        while (at < s.Length && IsSpace(s[at]))
        {
            at++;
        }

        bool neg = false;
        if (at < s.Length && (s[at] == '+' || s[at] == '-'))
        {
            neg = s[at] == '-';
            at++;
        }

        int digits = 0;
        ulong v = 0;
        while (at < s.Length && s[at] is >= (byte)'0' and <= (byte)'9')
        {
            ulong d = (ulong)(s[at] - '0');
            if (v > (ulong.MaxValue - d) / 10)
            {
                throw new FormatException($"the string '{Show(s)}' does not fit a 64-bit integer");
            }

            v = (v * 10) + d;
            digits++;
            at++;
        }

        if (digits == 0)
        {
            throw new FormatException($"the string '{Show(s)}' is not a number");
        }

        return neg ? 0UL - v : v;
    }

    /// <summary>strtod-style: white space, sign, then a decimal or hexadecimal number, "inf", "infinity" or "nan" in any case; the rest is ignored.</summary>
    internal static double ParseDouble(ReadOnlySpan<byte> s)
    {
        int at = 0;
        while (at < s.Length && IsSpace(s[at]))
        {
            at++;
        }

        bool neg = false;
        if (at < s.Length && (s[at] == '+' || s[at] == '-'))
        {
            neg = s[at] == '-';
            at++;
        }

        ReadOnlySpan<byte> rest = s.Slice(at);
        if (StartsWithNoCase(rest, "infinity") || StartsWithNoCase(rest, "inf"))
        {
            return neg ? double.NegativeInfinity : double.PositiveInfinity;
        }

        if (StartsWithNoCase(rest, "nan"))
        {
            return double.NaN;
        }

        double result;
        if (rest.Length > 2 && rest[0] == '0' && (rest[1] | 0x20) == 'x' && IsHex(rest[2]))
        {
            result = ParseHex(rest.Slice(2));
        }
        else
        {
            int p = 0, intDigits = 0, fracDigits = 0;
            while (p < rest.Length && rest[p] is >= (byte)'0' and <= (byte)'9')
            {
                p++;
                intDigits++;
            }

            if (p < rest.Length && rest[p] == '.')
            {
                p++;
                while (p < rest.Length && rest[p] is >= (byte)'0' and <= (byte)'9')
                {
                    p++;
                    fracDigits++;
                }
            }

            if (intDigits + fracDigits == 0)
            {
                throw new FormatException($"the string '{Show(s)}' is not a number");
            }

            if (p < rest.Length && (rest[p] | 0x20) == 'e')
            {
                int q = p + 1;
                if (q < rest.Length && (rest[q] == '+' || rest[q] == '-'))
                {
                    q++;
                }

                int ed = q;
                while (q < rest.Length && rest[q] is >= (byte)'0' and <= (byte)'9')
                {
                    q++;
                }

                if (q > ed)
                {
                    p = q;
                }
            }

            result = double.Parse(Encoding.ASCII.GetString(rest.Slice(0, p)), NumberStyles.Float, CultureInfo.InvariantCulture);
            if (double.IsInfinity(result))
            {
                throw new FormatException($"the string '{Show(s)}' is out of range");
            }
        }

        return neg ? -result : result;
    }

    private static bool StartsWithNoCase(ReadOnlySpan<byte> s, string word)
    {
        if (s.Length < word.Length)
        {
            return false;
        }

        for (int i = 0; i < word.Length; i++)
        {
            if ((s[i] | 0x20) != word[i])
            {
                return false;
            }
        }

        return true;
    }

    private static bool IsHex(byte c) => c is (>= (byte)'0' and <= (byte)'9') or (>= (byte)'a' and <= (byte)'f') or (>= (byte)'A' and <= (byte)'F');

    private static int HexValue(byte c) => c <= '9' ? c - '0' : (c | 0x20) - 'a' + 10;

    // 0x1.8p3 style: hex digits, optional fraction, optional binary exponent. Digits beyond 16 only scale the value.
    private static double ParseHex(ReadOnlySpan<byte> s)
    {
        double v = 0;
        int p = 0, exp = 0;
        while (p < s.Length && IsHex(s[p]))
        {
            v = (v * 16) + HexValue(s[p++]);
        }

        if (p < s.Length && s[p] == '.')
        {
            p++;
            while (p < s.Length && IsHex(s[p]))
            {
                v = (v * 16) + HexValue(s[p++]);
                exp -= 4;
            }
        }

        if (p < s.Length && (s[p] | 0x20) == 'p')
        {
            int q = p + 1;
            bool eneg = false;
            if (q < s.Length && (s[q] == '+' || s[q] == '-'))
            {
                eneg = s[q] == '-';
                q++;
            }

            int e = 0, ed = q;
            while (q < s.Length && s[q] is >= (byte)'0' and <= (byte)'9')
            {
                e = Math.Min(e * 10 + (s[q++] - '0'), 100000);
            }

            if (q > ed)
            {
                exp += eneg ? -e : e;
            }
        }

        return Math.ScaleB(v, exp);
    }
}
