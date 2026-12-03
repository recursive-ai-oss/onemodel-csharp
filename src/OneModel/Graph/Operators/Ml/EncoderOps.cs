using System;
using System.Collections.Generic;
using System.Collections.Immutable;
using System.Text;
using RecursiveAI.OneModel.Graph.Runtime;
using RecursiveAI.OneModel.Tensors;

namespace RecursiveAI.OneModel.Graph.Operators.Ml;

// ai.onnx.ml encoders: OneHotEncoder, LabelEncoder (opsets 1, 2 and 4), CategoryMapper and ArrayFeatureExtractor. docs/ops-ml.md,
// "Preprocessing and encoders", is the normative text.
//
// They look values up or move them; none does arithmetic on floats, so they are exact. A kernel that reads or writes strings cannot
// know its output shapes without the packed input (the plan sees only bytes), so it allocates its outputs when it runs.

/// <summary>Room for the extents of a shape, on the stack and without unsafe code.</summary>
[System.Runtime.CompilerServices.InlineArray(Shape.MaxRank)]
internal struct DimBuffer
{
    private int _first;
}

internal static class EncoderUtil
{
    public const int MaxEntries = 1 << 26;

    public static ReadOnlyMemory<byte> Utf8(string s) => Encoding.UTF8.GetBytes(s);

    /// <summary>The shape of <paramref name="s"/> with one more dimension at the end.</summary>
    public static Shape Append(Shape s, int extent, string who, string? node)
    {
        if (s.Rank >= Shape.MaxRank)
        {
            throw MlErrors.Input(who, node, $"the input {s} already has the most dimensions a tensor may have");
        }

        DimBuffer buf = default;
        Span<int> d = buf;
        s.Dimensions.CopyTo(d);
        d[s.Rank] = extent;
        return Shape.Create(d.Slice(0, s.Rank + 1));
    }
}

/// <summary>OneHotEncoder: every input element becomes a row of 0s with a 1 at its category's position, float32.</summary>
internal sealed class OneHotEncoderKernel : OpKernel
{
    private readonly Dictionary<long, int>? _ints;
    private readonly ByteTable? _strings;
    private readonly int _categories;
    private readonly bool _zeros;
    private readonly string _who;
    private readonly string _name;

    public OneHotEncoderKernel(NodeInfo node)
    {
        _who = node.Describe();
        _name = node.Name;
        ImmutableArray<long> ints = PreprocessOps.Ints(node, "cats_int64s");
        IrAttr? strs = node.Find("cats_strings");
        bool hasInts = !ints.IsDefaultOrEmpty, hasStrs = strs is not null && strs.Texts.Length > 0;
        if (hasInts == hasStrs)
        {
            throw node.Error("exactly one of 'cats_int64s' and 'cats_strings' is required, and it must not be empty");
        }

        _zeros = node.GetInt("zeros", 1) != 0;
        if (hasInts)
        {
            _categories = Limit(node, ints.Length);
            _ints = new Dictionary<long, int>(ints.Length);
            for (int i = 0; i < ints.Length; i++)
            {
                _ints[ints[i]] = i;
            }
        }
        else
        {
            ImmutableArray<ReadOnlyMemory<byte>> texts = strs!.Texts;
            _categories = Limit(node, texts.Length);
            _strings = new ByteTable(texts.Length);
            for (int i = 0; i < texts.Length; i++)
            {
                _strings.Set(texts[i], i, overwrite: true);
            }
        }
    }

    private static int Limit(NodeInfo node, int n) =>
        n <= EncoderUtil.MaxEntries ? n : throw node.Error($"{n} categories; the limit is {EncoderUtil.MaxEntries}");

    public override bool SupportsExact => true;

    public override bool AcceptsText => _strings is not null;

    public override bool OutputsDataDependent => _strings is not null;

    public override void Infer(InferContext ctx)
    {
        if (_strings is not null)
        {
            throw new InvalidOperationException("A OneHotEncoder with string categories is shaped when it runs.");
        }

        if (!ctx.HasInput(0) || ctx.InputType(0) is not (DType.F32 or DType.F64 or DType.I64 or DType.I32))
        {
            throw ctx.Unsupported($"the input is {(ctx.HasInput(0) ? ctx.InputType(0) : DType.Undefined)}; with 'cats_int64s' it takes float32, float64, int64 or int32 " +
                "(strings need 'cats_strings')");
        }

        Shape s = ctx.InputShape(0);
        if (s.Rank >= Shape.MaxRank)
        {
            throw ctx.Fail($"the input {s} has too many dimensions to add one");
        }

        if ((long)s.Length * _categories > int.MaxValue)
        {
            throw ctx.Fail($"the output would hold {(long)s.Length * _categories} values for the input {s}; the limit is {int.MaxValue}");
        }

        ctx.SetOutput(0, DType.F32, EncoderUtil.Append(s, _categories, _who, _name));
    }

    public override void Run(in OpRun run)
    {
        Tensor x = run.Inputs[0];
        if (_strings is not null)
        {
            RunStrings(run, x);
            return;
        }

        Span<float> y = run.Outputs[0].MutableData<float>();
        y.Clear();
        int n = x.Length;
        for (int i = 0; i < n; i++)
        {
            long key = x.DType switch
            {
                DType.F32 => PreprocessOps.TruncateToInt64(x.Data<float>()[i]),
                DType.F64 => PreprocessOps.TruncateToInt64(x.Data<double>()[i]),
                DType.I64 => x.Data<long>()[i],
                _ => x.Data<int>()[i],
            };
            if (_ints!.TryGetValue(key, out int c))
            {
                y[(i * _categories) + c] = 1f;
            }
            else if (!_zeros)
            {
                throw Unknown(key.ToString(System.Globalization.CultureInfo.InvariantCulture));
            }
        }
    }

    private void RunStrings(in OpRun run, Tensor x)
    {
        StringCursor cur = StringCursor.Open(x, _who, _name, out StringLayout l);
        Shape os = EncoderUtil.Append(l.Shape, _categories, _who, _name);
        if ((long)l.Count * _categories > int.MaxValue)
        {
            throw MlErrors.Input(_who, _name, $"the output would hold {(long)l.Count * _categories} values; the limit is {int.MaxValue}");
        }

        Span<float> y = run.AllocateOutput(0, DType.F32, os).MutableData<float>();
        y.Clear();
        for (int i = 0; i < l.Count; i++)
        {
            ReadOnlySpan<byte> s = cur.Next();
            int c = _strings!.Find(s);
            if (c >= 0)
            {
                y[(i * _categories) + c] = 1f;
            }
            else if (!_zeros)
            {
                throw Unknown(Encoding.UTF8.GetString(s));
            }
        }
    }

    private SessionException Unknown(string category) =>
        MlErrors.Input(_who, _name, $"the category '{category}' is not in the node's list and 'zeros' is 0");
}

/// <summary>CategoryMapper, and LabelEncoder opset 1 (which is a CategoryMapper over a list of labels): strings to integers and back.</summary>
internal sealed class CategoryMapperKernel : OpKernel
{
    private readonly ByteTable _byString;
    private readonly Dictionary<long, int> _byInt;
    private readonly ReadOnlyMemory<byte>[] _strings;
    private readonly long _defaultInt;
    private readonly ReadOnlyMemory<byte> _defaultString;
    private readonly string _who;
    private readonly string _name;

    public CategoryMapperKernel(NodeInfo node, bool labelEncoder1)
    {
        _who = node.Describe();
        _name = node.Name;
        IrAttr? strs = node.Find(labelEncoder1 ? "classes_strings" : "cats_strings");
        if (strs is null || strs.Type != IrAttributeType.Texts)
        {
            throw node.Error($"attribute '{(labelEncoder1 ? "classes_strings" : "cats_strings")}' is required and must be a list of strings");
        }

        _strings = [.. strs.Texts];
        long[] ints;
        if (labelEncoder1)
        {
            ints = new long[_strings.Length];
            for (int i = 0; i < ints.Length; i++)
            {
                ints[i] = i;
            }
        }
        else
        {
            ImmutableArray<long> a = PreprocessOps.Ints(node, "cats_int64s");
            if (node.Find("cats_int64s") is null)
            {
                throw node.Error("attribute 'cats_int64s' is required");
            }

            ints = [.. a];
        }

        if (ints.Length != _strings.Length)
        {
            throw node.Error($"'{(labelEncoder1 ? "classes_strings" : "cats_strings")}' has {_strings.Length} entries but 'cats_int64s' has {ints.Length}; they must be the same length");
        }

        if (_strings.Length > EncoderUtil.MaxEntries)
        {
            throw node.Error($"{_strings.Length} entries; the limit is {EncoderUtil.MaxEntries}");
        }

        // The last of two equal entries wins, as in the reference implementation's behaviour.
        _byString = new ByteTable(_strings.Length);
        _byInt = new Dictionary<long, int>(ints.Length);
        for (int i = 0; i < ints.Length; i++)
        {
            _byString.Set(_strings[i], i, overwrite: true);
            _byInt[ints[i]] = i;
        }

        _ints = ints;
        _defaultInt = node.GetInt("default_int64", -1);
        _defaultString = node.Find("default_string") is { } d ? d.Text : EncoderUtil.Utf8("_Unused");
    }

    private readonly long[] _ints;

    public override bool SupportsExact => true;

    public override bool AcceptsText => true;

    public override bool OutputsDataDependent => true;

    // Strings in, integers out; integers in, strings out.
    public override bool OutputIsText(int output, bool inputsHaveStrings) => !inputsHaveStrings;

    public override void Infer(InferContext ctx) =>
        throw new InvalidOperationException("A category mapper is shaped when it runs.");

    public override void Run(in OpRun run)
    {
        Tensor x = run.Inputs[0];
        if (PackedStrings.IsStrings(x))
        {
            StringCursor cur = StringCursor.Open(x, _who, _name, out StringLayout l);
            Span<long> y = run.AllocateOutput(0, DType.I64, l.Shape).MutableData<long>();
            for (int i = 0; i < y.Length; i++)
            {
                int k = _byString.Find(cur.Next());
                y[i] = k >= 0 ? _ints[k] : _defaultInt;
            }

            return;
        }

        if (x.DType != DType.I64)
        {
            throw MlErrors.Input(_who, _name, $"the input is {x.DType}; it must be a tensor of strings or int64");
        }

        ReadOnlySpan<long> xs = x.Data<long>();
        long bytes = 0;
        Tensor pick = run.Scratch(DType.I32, Shape.Create(xs.Length));
        Span<int> idx = pick.MutableData<int>();
        for (int i = 0; i < xs.Length; i++)
        {
            int k = _byInt.TryGetValue(xs[i], out int v) ? v : -1;
            idx[i] = k;
            bytes += k >= 0 ? _strings[k].Length : _defaultString.Length;
        }

        StringSink sink = StringSink.Create(run, 0, x.Shape, bytes, _who, _name);
        for (int i = 0; i < idx.Length; i++)
        {
            sink.Add(idx[i] >= 0 ? _strings[idx[i]].Span : _defaultString.Span);
        }
    }
}

/// <summary>LabelEncoder opsets 2 and 4: maps each element through parallel keys and values, whose types are any of string, int64, int32, int16, float32 and float64 (opset 2: string, int64, float32).</summary>
internal sealed class LabelEncoderKernel : OpKernel
{
    private enum Elem
    {
        Str,
        F32,
        F64,
        I64,
        I32,
        I16,
    }

    // A list read from attributes: ints (any integer type) in Ints, floats and doubles in Reals, strings in Strs.
    private sealed class Column
    {
        public Elem Type;
        public int Count;
        public long[] Ints = [];
        public double[] Reals = [];
        public ReadOnlyMemory<byte>[] Strs = [];
    }

    private readonly Elem _keyType, _valueType;
    private readonly Dictionary<long, int>? _intKeys;
    private readonly Dictionary<double, int>? _realKeys;
    private readonly ByteTable? _strKeys;
    private int _nanKey = -1;
    private readonly Column _values;
    private readonly long _defaultInt;
    private readonly double _defaultReal;
    private readonly ReadOnlyMemory<byte> _defaultStr;
    private readonly string _who;
    private readonly string _name;

    public LabelEncoderKernel(NodeInfo node)
    {
        _who = node.Describe();
        _name = node.Name;
        bool tensors = node.Opset >= 4;
        bool lastWins = node.Opset >= 4;
        Column keys = Read(node, "keys", tensors);
        _values = Read(node, "values", tensors);
        _keyType = keys.Type;
        _valueType = _values.Type;
        if (keys.Count != _values.Count)
        {
            throw node.Error($"'keys_*' has {keys.Count} entries but 'values_*' has {_values.Count}; they must be the same length");
        }

        // Defaults: the tensor (opset 4) wins, else the attribute of the values' kind.
        _defaultInt = -1;
        _defaultReal = -0.0;
        _defaultStr = EncoderUtil.Utf8("_Unused");
        IrAttr? dt = node.Find("default_tensor");
        if (dt is not null)
        {
            if (!tensors)
            {
                throw node.Error("attribute 'default_tensor' needs ai.onnx.ml opset 4");
            }

            Column d = FromTensor(node, "default_tensor", dt.Tensor);
            if (d.Type != _valueType || d.Count != 1)
            {
                throw node.Error($"'default_tensor' must hold exactly one value of the values' type ({_valueType}); it has {d.Count} of {d.Type}");
            }

            _defaultInt = d.Ints.Length > 0 ? d.Ints[0] : 0;
            _defaultReal = d.Reals.Length > 0 ? d.Reals[0] : 0;
            _defaultStr = d.Strs.Length > 0 ? d.Strs[0] : default;
        }
        else
        {
            switch (_valueType)
            {
                case Elem.Str:
                    if (node.Find("default_string") is { } ds)
                    {
                        _defaultStr = ds.Text;
                    }

                    break;
                case Elem.F32:
                case Elem.F64:
                    _defaultReal = node.GetFloat("default_float", -0.0f);
                    break;
                default:
                    _defaultInt = node.GetInt("default_int64", -1);
                    if ((_valueType == Elem.I32 && _defaultInt is < int.MinValue or > int.MaxValue) ||
                        (_valueType == Elem.I16 && _defaultInt is < short.MinValue or > short.MaxValue))
                    {
                        throw node.Error($"'default_int64' {_defaultInt} does not fit the values' type {_valueType}");
                    }

                    break;
            }
        }

        switch (_keyType)
        {
            case Elem.Str:
                _strKeys = new ByteTable(keys.Count);
                for (int i = 0; i < keys.Count; i++)
                {
                    _strKeys.Set(keys.Strs[i], i, overwrite: lastWins);
                }

                break;
            case Elem.F32:
            case Elem.F64:
                _realKeys = new Dictionary<double, int>(keys.Count);
                for (int i = 0; i < keys.Count; i++)
                {
                    double k = keys.Reals[i];
                    if (double.IsNaN(k))
                    {
                        // Every NaN is the same key, whatever its bits.
                        if (_nanKey < 0 || lastWins)
                        {
                            _nanKey = i;
                        }
                    }
                    else if (lastWins)
                    {
                        _realKeys[Norm(k)] = i;
                    }
                    else
                    {
                        _realKeys.TryAdd(Norm(k), i);
                    }
                }

                break;
            default:
                _intKeys = new Dictionary<long, int>(keys.Count);
                for (int i = 0; i < keys.Count; i++)
                {
                    if (lastWins)
                    {
                        _intKeys[keys.Ints[i]] = i;
                    }
                    else
                    {
                        _intKeys.TryAdd(keys.Ints[i], i);
                    }
                }

                break;
        }
    }

    // -0 and +0 are one key.
    private static double Norm(double v) => v == 0 ? 0.0 : v;

    private static Elem OfOnnx(int code) => code switch
    {
        1 => Elem.F32,
        11 => Elem.F64,
        7 => Elem.I64,
        6 => Elem.I32,
        5 => Elem.I16,
        8 => Elem.Str,
        _ => throw new FormatException(),
    };

    private static DType DTypeOf(Elem e) => e switch
    {
        Elem.F32 => DType.F32,
        Elem.F64 => DType.F64,
        Elem.I64 => DType.I64,
        Elem.I32 => DType.I32,
        Elem.I16 => DType.I16,
        _ => DType.U8,
    };

    private static Column Read(NodeInfo node, string prefix, bool tensors)
    {
        Column? found = null;
        int present = 0;
        foreach (string suffix in new[] { "floats", "int64s", "strings", "tensor" })
        {
            string name = prefix + "_" + suffix;
            IrAttr? a = node.Find(name);
            if (a is null)
            {
                continue;
            }

            present++;
            if (suffix == "tensor" && !tensors)
            {
                throw node.Error($"attribute '{name}' needs ai.onnx.ml opset 4");
            }

            switch (suffix)
            {
                case "floats":
                {
                    ImmutableArray<float> f = node.GetFloats(name);
                    var c = new Column { Type = Elem.F32, Count = f.Length, Reals = new double[f.Length] };
                    for (int i = 0; i < f.Length; i++)
                    {
                        c.Reals[i] = f[i];
                    }

                    found = c;
                    break;
                }

                case "int64s":
                {
                    ImmutableArray<long> v = node.GetInts(name);
                    found = new Column { Type = Elem.I64, Count = v.Length, Ints = [.. v] };
                    break;
                }

                case "strings":
                    if (a.Type != IrAttributeType.Texts)
                    {
                        throw node.Error($"attribute '{name}' is {a.Type}, expected a list of strings");
                    }

                    found = new Column { Type = Elem.Str, Count = a.Texts.Length, Strs = [.. a.Texts] };
                    break;
                default:
                    found = FromTensor(node, name, a.Tensor);
                    break;
            }
        }

        if (present != 1)
        {
            throw node.Error($"exactly one '{prefix}_*' attribute is required; {(present == 0 ? "none is" : $"{present} are")} present");
        }

        if (found!.Count > EncoderUtil.MaxEntries)
        {
            throw node.Error($"'{prefix}_*' has {found.Count} entries; the limit is {EncoderUtil.MaxEntries}");
        }

        return found;
    }

    private static Column FromTensor(NodeInfo node, string name, TensorData t)
    {
        Elem e;
        try
        {
            e = OfOnnx(t.DataType);
        }
        catch (FormatException)
        {
            throw node.Error($"tensor attribute '{name}' has element type {DTypes.OnnxName(t.DataType)}; it must be string, int64, int32, int16, float or double");
        }

        if (t.Dims.Length != 1)
        {
            throw node.Error($"tensor attribute '{name}' has {t.Dims.Length} dimensions; it must be 1-D");
        }

        if (t.ElementCount > EncoderUtil.MaxEntries)
        {
            throw node.Error($"tensor attribute '{name}' has {t.ElementCount} entries; the limit is {EncoderUtil.MaxEntries}");
        }

        int n = (int)t.ElementCount;
        var c = new Column { Type = e, Count = n };
        if (e == Elem.Str)
        {
            c.Strs = [.. t.Strings];
            if (c.Strs.Length != n)
            {
                throw node.Error($"tensor attribute '{name}' holds {c.Strs.Length} strings but declares {n}");
            }

            return c;
        }

        using Tensor tt = t.ToTensor();
        switch (e)
        {
            case Elem.F32:
                c.Reals = new double[n];
                for (int i = 0; i < n; i++)
                {
                    c.Reals[i] = tt.Data<float>()[i];
                }

                break;
            case Elem.F64:
                c.Reals = [.. tt.Data<double>()];
                break;
            case Elem.I64:
                c.Ints = [.. tt.Data<long>()];
                break;
            case Elem.I32:
                c.Ints = new long[n];
                for (int i = 0; i < n; i++)
                {
                    c.Ints[i] = tt.Data<int>()[i];
                }

                break;
            default:
                c.Ints = new long[n];
                for (int i = 0; i < n; i++)
                {
                    c.Ints[i] = tt.Data<short>()[i];
                }

                break;
        }

        return c;
    }

    public override bool SupportsExact => true;

    private bool TextIn => _keyType == Elem.Str;

    private bool TextOut => _valueType == Elem.Str;

    public override bool AcceptsText => TextIn || TextOut;

    public override bool OutputsDataDependent => TextIn || TextOut;

    public override bool OutputIsText(int output) => TextOut;

    public override void Infer(InferContext ctx)
    {
        if (TextIn || TextOut)
        {
            throw new InvalidOperationException("A LabelEncoder over strings is shaped when it runs.");
        }

        if (!ctx.HasInput(0) || ctx.InputType(0) != DTypeOf(_keyType))
        {
            throw ctx.Fail($"the input is {(ctx.HasInput(0) ? ctx.InputType(0) : DType.Undefined)} but the keys are {_keyType}; the input must have the keys' element type");
        }

        ctx.SetOutput(0, DTypeOf(_valueType), ctx.InputShape(0));
    }

    // The index of the key an input element equals, or -1.
    private int Find(Tensor x, int i)
    {
        switch (_keyType)
        {
            case Elem.F32:
            case Elem.F64:
            {
                double v = _keyType == Elem.F32 ? x.Data<float>()[i] : x.Data<double>()[i];
                return double.IsNaN(v) ? _nanKey : _realKeys!.TryGetValue(Norm(v), out int k) ? k : -1;
            }

            default:
            {
                long v = _keyType switch
                {
                    Elem.I64 => x.Data<long>()[i],
                    Elem.I32 => x.Data<int>()[i],
                    _ => x.Data<short>()[i],
                };
                return _intKeys!.TryGetValue(v, out int k) ? k : -1;
            }
        }
    }

    private void Write(Tensor y, int i, int k)
    {
        switch (_valueType)
        {
            case Elem.F32: y.MutableData<float>()[i] = (float)(k >= 0 ? _values.Reals[k] : _defaultReal); break;
            case Elem.F64: y.MutableData<double>()[i] = k >= 0 ? _values.Reals[k] : _defaultReal; break;
            case Elem.I64: y.MutableData<long>()[i] = k >= 0 ? _values.Ints[k] : _defaultInt; break;
            case Elem.I32: y.MutableData<int>()[i] = (int)(k >= 0 ? _values.Ints[k] : _defaultInt); break;
            default: y.MutableData<short>()[i] = (short)(k >= 0 ? _values.Ints[k] : _defaultInt); break;
        }
    }

    public override void Run(in OpRun run)
    {
        Tensor x = run.Inputs[0];
        if (!TextIn && !TextOut)
        {
            // Numbers to numbers: one pass, nothing allocated.
            Tensor y0 = run.Outputs[0];
            for (int i = 0; i < x.Length; i++)
            {
                Write(y0, i, Find(x, i));
            }

            return;
        }

        Shape shape;
        Tensor idx;
        int n;
        if (TextIn)
        {
            StringCursor cur = StringCursor.Open(x, _who, _name, out StringLayout l);
            shape = l.Shape;
            n = l.Count;
            idx = run.Scratch(DType.I32, Shape.Create(n));
            Span<int> ix = idx.MutableData<int>();
            for (int i = 0; i < n; i++)
            {
                ix[i] = _strKeys!.Find(cur.Next());
            }
        }
        else
        {
            if (x.DType != DTypeOf(_keyType))
            {
                throw MlErrors.Input(_who, _name, $"the input is {x.DType} but the keys are {_keyType}");
            }

            shape = x.Shape;
            n = x.Length;
            idx = run.Scratch(DType.I32, Shape.Create(n));
            Span<int> ix = idx.MutableData<int>();
            for (int i = 0; i < n; i++)
            {
                ix[i] = Find(x, i);
            }
        }

        ReadOnlySpan<int> pick = idx.Data<int>();
        if (TextOut)
        {
            long bytes = 0;
            foreach (int k in pick)
            {
                bytes += k >= 0 ? _values.Strs[k].Length : _defaultStr.Length;
            }

            StringSink sink = StringSink.Create(run, 0, shape, bytes, _who, _name);
            foreach (int k in pick)
            {
                sink.Add(k >= 0 ? _values.Strs[k].Span : _defaultStr.Span);
            }

            return;
        }

        Tensor y = run.AllocateOutput(0, DTypeOf(_valueType), shape);
        for (int i = 0; i < n; i++)
        {
            Write(y, i, pick[i]);
        }
    }
}

/// <summary>ArrayFeatureExtractor: selects entries along the last axis by index.</summary>
internal sealed class ArrayFeatureExtractorKernel : OpKernel
{
    private readonly string _who;
    private readonly string _name;

    public ArrayFeatureExtractorKernel(NodeInfo node)
    {
        _who = node.Describe();
        _name = node.Name;
    }

    public override bool SupportsExact => true;

    public override bool AcceptsText => true;

    public override bool OutputsDataDependent => true;

    public override bool OutputIsText(int output, bool inputsHaveStrings) => inputsHaveStrings;

    public override void Infer(InferContext ctx) =>
        throw new InvalidOperationException("ArrayFeatureExtractor is shaped when it runs.");

    public override void Run(in OpRun run)
    {
        Tensor x = run.Inputs[0], ind = run.Inputs[1];
        if (ind.IsEmpty || ind.DType != DType.I64)
        {
            throw MlErrors.Input(_who, _name, "the second input (the indices) must be an int64 tensor");
        }

        ReadOnlySpan<long> idx = ind.Data<long>();
        if (idx.Length == 0)
        {
            throw MlErrors.Input(_who, _name, "the indices are empty");
        }

        bool strings = PackedStrings.IsStrings(x);
        Shape xs;
        StringLayout layout = default;
        if (strings)
        {
            _ = StringCursor.Open(x, _who, _name, out layout);
            xs = layout.Shape;
        }
        else
        {
            if (x.DType is not (DType.F32 or DType.F64 or DType.I64 or DType.I32))
            {
                throw MlErrors.Input(_who, _name, $"the input is {x.DType}; it must be float32, float64, int64, int32 or strings");
            }

            xs = x.Shape;
        }

        if (xs.Rank == 0)
        {
            throw MlErrors.Input(_who, _name, "the input is a scalar; it needs at least one dimension");
        }

        int f = xs[xs.Rank - 1];
        foreach (long i in idx)
        {
            if (i < 0 || i >= f)
            {
                throw MlErrors.Input(_who, _name, $"the index {i} is outside the last axis of the input {xs}, which has {f} entries");
            }
        }

        int k = idx.Length;
        int rows = f == 0 ? 0 : xs.Length / f;
        DimBuffer odBuf = default;
        Span<int> od = odBuf;
        int orank;
        if (xs.Rank == 1)
        {
            od[0] = 1;
            od[1] = k;
            orank = 2;
        }
        else
        {
            xs.Dimensions.CopyTo(od);
            od[xs.Rank - 1] = k;
            orank = xs.Rank;
        }

        if ((long)rows * k > int.MaxValue)
        {
            throw MlErrors.Input(_who, _name, $"the output would hold {(long)rows * k} values; the limit is {int.MaxValue}");
        }

        Shape os = Shape.Create(od.Slice(0, orank));
        if (strings)
        {
            ExtractStrings(run, x, layout, os, idx, rows, f);
            return;
        }

        Tensor y = run.AllocateOutput(0, x.DType, os);
        switch (x.DType)
        {
            case DType.F32: Gather(x.Data<float>(), y.MutableData<float>(), idx, rows, f); break;
            case DType.F64: Gather(x.Data<double>(), y.MutableData<double>(), idx, rows, f); break;
            case DType.I64: Gather(x.Data<long>(), y.MutableData<long>(), idx, rows, f); break;
            default: Gather(x.Data<int>(), y.MutableData<int>(), idx, rows, f); break;
        }
    }

    private static void Gather<T>(ReadOnlySpan<T> x, Span<T> y, ReadOnlySpan<long> idx, int rows, int f)
        where T : unmanaged
    {
        int k = idx.Length;
        for (int r = 0; r < rows; r++)
        {
            for (int j = 0; j < k; j++)
            {
                y[(r * k) + j] = x[(r * f) + (int)idx[j]];
            }
        }
    }

    private void ExtractStrings(in OpRun run, Tensor x, StringLayout l, Shape os, ReadOnlySpan<long> idx, int rows, int f)
    {
        ReadOnlySpan<byte> b = x.Data<byte>();
        // Where each string starts, so a string can be read by its position.
        Tensor starts = run.Scratch(DType.I32, Shape.Create(l.Count + 1));
        Span<int> st = starts.MutableData<int>();
        int at = 0;
        for (int i = 0; i < l.Count; i++)
        {
            st[i] = at;
            at += System.Buffers.Binary.BinaryPrimitives.ReadInt32LittleEndian(b.Slice(l.LengthsAt + (4 * i)));
        }

        st[l.Count] = at;
        long bytes = 0;
        for (int r = 0; r < rows; r++)
        {
            foreach (long j in idx)
            {
                int e = (r * f) + (int)j;
                bytes += st[e + 1] - st[e];
            }
        }

        StringSink sink = StringSink.Create(run, 0, os, bytes, _who, _name);
        for (int r = 0; r < rows; r++)
        {
            foreach (long j in idx)
            {
                int e = (r * f) + (int)j;
                sink.Add(b.Slice(l.DataAt + st[e], st[e + 1] - st[e]));
            }
        }
    }
}
