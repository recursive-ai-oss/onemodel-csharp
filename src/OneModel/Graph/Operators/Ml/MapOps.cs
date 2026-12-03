using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.Collections.Immutable;
using System.Globalization;
using System.Text;
using RecursiveAI.OneModel.Graph.Runtime;
using RecursiveAI.OneModel.Tensors;

namespace RecursiveAI.OneModel.Graph.Operators.Ml;

// ai.onnx.ml operators that take a map as input: DictVectorizer and CastMap. A map reaches a session as a packed value
// (ModelValues.Map, PackedMaps); the kernels read it where it lies. The output's element type is the map's value type, which the
// plan does not know, so these kernels allocate their outputs when they run.

/// <summary>DictVectorizer: a map becomes the 1-D (shape [1, C]) tensor of its values at the vocabulary positions of their keys.</summary>
internal sealed class DictVectorizerKernel : OpKernel
{
    private readonly ByteTable? _byString;
    private readonly Dictionary<long, int>? _byInt;
    private readonly int[] _next;     // the next vocabulary position with the same key, or -1 (a repeated vocabulary entry fills every position)
    private readonly int _size;
    private readonly string _who;
    private readonly string _name;

    public DictVectorizerKernel(NodeInfo node)
    {
        _who = node.Describe();
        _name = node.Name;
        IrAttr? strs = node.Find("string_vocabulary");
        ImmutableArray<long> ints = PreprocessOps.Ints(node, "int64_vocabulary");
        bool hasStr = strs is not null && strs.Texts.Length > 0, hasInt = !ints.IsDefaultOrEmpty;
        if (hasStr == hasInt)
        {
            throw node.Error("exactly one of 'string_vocabulary' and 'int64_vocabulary' is required, and it must not be empty");
        }

        if (hasStr)
        {
            ImmutableArray<ReadOnlyMemory<byte>> t = strs!.Texts;
            _size = Limit(node, t.Length);
            _next = new int[_size];
            _byString = new ByteTable(_size);
            for (int i = 0; i < _size; i++)
            {
                _next[i] = _byString.Set(t[i], i, overwrite: true);
            }
        }
        else
        {
            _size = Limit(node, ints.Length);
            _next = new int[_size];
            _byInt = new Dictionary<long, int>(_size);
            for (int i = 0; i < _size; i++)
            {
                _next[i] = _byInt.TryGetValue(ints[i], out int old) ? old : -1;
                _byInt[ints[i]] = i;
            }
        }
    }

    private static int Limit(NodeInfo node, int n) =>
        n <= EncoderUtil.MaxEntries ? n : throw node.Error($"the vocabulary has {n} entries; the limit is {EncoderUtil.MaxEntries}");

    public override bool SupportsExact => true;

    public override bool AcceptsText => true;

    public override bool OutputsDataDependent => true;

    // The values of the map decide the output's type: strings out only for a map of strings.
    public override bool OutputIsText(int output, bool inputsHaveStrings) => inputsHaveStrings;

    public override void Infer(InferContext ctx) =>
        throw new InvalidOperationException("DictVectorizer is shaped when it runs.");

    public override void Run(in OpRun run)
    {
        Tensor x = run.Inputs[0];
        if (!PackedMaps.IsMap(x))
        {
            throw MlErrors.Input(_who, _name, "the input is not a map (make one with ModelValues.Map)");
        }

        ReadOnlySpan<byte> b = x.Data<byte>();
        MapRecord m;
        try
        {
            m = PackedMaps.Parse(b);
        }
        catch (FormatException e)
        {
            throw MlErrors.Input(_who, _name, "the map is damaged: " + e.Message);
        }

        if (m.StringKeys != (_byString is not null))
        {
            throw MlErrors.Input(_who, _name, $"the map has {(m.StringKeys ? "string" : "int64")} keys but the node's vocabulary is {(_byString is not null ? "strings" : "int64s")}");
        }

        Shape os = Shape.Create(1, _size);
        if (m.StringValues)
        {
            RunStrings(run, b, m, os);
            return;
        }

        Tensor y = run.AllocateOutput(0, m.ValueType, os);
        switch (m.ValueType)
        {
            case DType.F32: y.MutableData<float>().Clear(); break;
            case DType.F64: y.MutableData<double>().Clear(); break;
            default: y.MutableData<long>().Clear(); break;
        }

        int kd = m.KeyDataAt;
        for (int i = 0; i < m.Count; i++)
        {
            int head = HeadOf(b, m, i, ref kd);
            for (int p = head; p >= 0; p = _next[p])
            {
                switch (m.ValueType)
                {
                    case DType.F32: y.MutableData<float>()[p] = BinaryPrimitives.ReadSingleLittleEndian(b.Slice(m.ValuesAt + (4 * i))); break;
                    case DType.F64: y.MutableData<double>()[p] = BinaryPrimitives.ReadDoubleLittleEndian(b.Slice(m.ValuesAt + (8 * i))); break;
                    default: y.MutableData<long>()[p] = BinaryPrimitives.ReadInt64LittleEndian(b.Slice(m.ValuesAt + (8 * i))); break;
                }
            }
        }
    }

    // The first vocabulary position of the i-th entry's key, or -1; `kd` walks the key bytes of string keys.
    private int HeadOf(ReadOnlySpan<byte> b, MapRecord m, int i, ref int kd)
    {
        if (m.StringKeys)
        {
            int n = BinaryPrimitives.ReadInt32LittleEndian(b.Slice(m.KeysAt + (4 * i)));
            ReadOnlySpan<byte> key = b.Slice(kd, n);
            kd += n;
            return _byString!.Find(key);
        }

        return _byInt!.TryGetValue(BinaryPrimitives.ReadInt64LittleEndian(b.Slice(m.KeysAt + (8 * i))), out int h) ? h : -1;
    }

    private void RunStrings(in OpRun run, ReadOnlySpan<byte> b, MapRecord m, Shape os)
    {
        // Where each entry's value starts, then which entry fills each vocabulary position (a later entry for a key wins).
        Tensor startT = run.Scratch(DType.I32, Shape.Create(m.Count + 1));
        Span<int> start = startT.MutableData<int>();
        int at = 0;
        for (int i = 0; i < m.Count; i++)
        {
            start[i] = at;
            at += BinaryPrimitives.ReadInt32LittleEndian(b.Slice(m.ValuesAt + (4 * i)));
        }

        start[m.Count] = at;
        Tensor pickT = run.Scratch(DType.I32, Shape.Create(_size));
        Span<int> pick = pickT.MutableData<int>();
        pick.Fill(-1);
        int kd = m.KeyDataAt;
        for (int i = 0; i < m.Count; i++)
        {
            for (int p = HeadOf(b, m, i, ref kd); p >= 0; p = _next[p])
            {
                pick[p] = i;
            }
        }

        long bytes = 0;
        foreach (int e in pick)
        {
            bytes += e >= 0 ? start[e + 1] - start[e] : 0;
        }

        StringSink sink = StringSink.Create(run, 0, os, bytes, _who, _name);
        foreach (int e in pick)
        {
            sink.Add(e >= 0 ? b.Slice(m.ValueDataAt + start[e], start[e + 1] - start[e]) : default);
        }
    }
}

/// <summary>CastMap: a map from int64 keys becomes a tensor of its values in key order (dense) or placed by key (sparse).</summary>
internal sealed class CastMapKernel : OpKernel
{
    private enum To
    {
        Float,
        String,
        Int64,
    }

    private static readonly byte[] SparseFill = "0.f"u8.ToArray();

    private readonly To _to;
    private readonly bool _sparse;
    private readonly int _maxMap;
    private readonly string _who;
    private readonly string _name;

    public CastMapKernel(NodeInfo node)
    {
        _who = node.Describe();
        _name = node.Name;
        string cast = node.GetString("cast_to", "TO_FLOAT");
        _to = cast switch
        {
            "TO_FLOAT" => To.Float,
            "TO_STRING" => To.String,
            "TO_INT64" => To.Int64,
            _ => throw node.Error($"attribute 'cast_to' is '{cast}', expected TO_FLOAT, TO_STRING or TO_INT64"),
        };
        string form = node.GetString("map_form", "DENSE");
        _sparse = form switch
        {
            "DENSE" => false,
            "SPARSE" => true,
            _ => throw node.Error($"attribute 'map_form' is '{form}', expected DENSE or SPARSE"),
        };
        long max = node.GetInt("max_map", 1);
        if (_sparse && (max < 1 || max > EncoderUtil.MaxEntries))
        {
            throw node.Error($"attribute 'max_map' is {max}; a sparse map needs between 1 and {EncoderUtil.MaxEntries}");
        }

        _maxMap = (int)Math.Clamp(max, 1, EncoderUtil.MaxEntries);
    }

    public override bool SupportsExact => true;

    public override bool AcceptsText => true;

    public override bool OutputsDataDependent => true;

    public override bool OutputIsText(int output) => _to == To.String;

    public override void Infer(InferContext ctx) =>
        throw new InvalidOperationException("CastMap is shaped when it runs.");

    public override void Run(in OpRun run)
    {
        Tensor x = run.Inputs[0];
        if (!PackedMaps.IsMap(x))
        {
            throw MlErrors.Input(_who, _name, "the input is not a map (make one with ModelValues.Map)");
        }

        ReadOnlySpan<byte> b = x.Data<byte>();
        MapRecord m;
        try
        {
            m = PackedMaps.Parse(b);
        }
        catch (FormatException e)
        {
            throw MlErrors.Input(_who, _name, "the map is damaged: " + e.Message);
        }

        if (m.StringKeys)
        {
            throw MlErrors.Input(_who, _name, "the map has string keys; CastMap takes int64 keys");
        }

        if (m.ValueType is not (DType.F32 or DType.U8))
        {
            throw MlErrors.Input(_who, _name, $"the map's values are {(m.ValueType == DType.U8 ? "strings" : m.ValueType.ToString())}; CastMap takes float or string values");
        }

        // Entries in ascending key order; for a repeated key the later entry wins.
        var keys = new long[m.Count];
        for (int i = 0; i < keys.Length; i++)
        {
            keys[i] = BinaryPrimitives.ReadInt64LittleEndian(b.Slice(m.KeysAt + (8 * i)));
        }

        int[] order = new int[m.Count];
        for (int i = 0; i < order.Length; i++)
        {
            order[i] = i;
        }

        Array.Sort(order, (p, q) => keys[p] != keys[q] ? keys[p].CompareTo(keys[q]) : p.CompareTo(q));

        // The value of every entry, converted: texts for TO_STRING, numbers otherwise.
        int[] vstart = [];
        if (m.StringValues)
        {
            vstart = new int[m.Count + 1];
            int at = 0;
            for (int i = 0; i < m.Count; i++)
            {
                vstart[i] = at;
                at += BinaryPrimitives.ReadInt32LittleEndian(b.Slice(m.ValuesAt + (4 * i)));
            }

            vstart[m.Count] = at;
        }

        // The entry that fills each output position: dense takes the sorted distinct keys, sparse the keys that fit.
        List<int> picked = [];
        List<long> positions = [];
        for (int j = 0; j < order.Length; j++)
        {
            int e = order[j];
            bool lastOfKey = j + 1 == order.Length || keys[order[j + 1]] != keys[e];
            if (!lastOfKey)
            {
                continue;
            }

            if (_sparse)
            {
                if (keys[e] < 0)
                {
                    throw MlErrors.Input(_who, _name, $"the key {keys[e]} is negative; a sparse CastMap places values by key");
                }

                if (keys[e] >= _maxMap)
                {
                    continue;
                }
            }

            picked.Add(e);
            positions.Add(keys[e]);
        }

        int outLen = _sparse ? _maxMap : picked.Count;
        Shape os = Shape.Create(1, outLen);
        switch (_to)
        {
            case To.Float:
            {
                Span<float> y = run.AllocateOutput(0, DType.F32, os).MutableData<float>();
                y.Clear();
                for (int j = 0; j < picked.Count; j++)
                {
                    y[_sparse ? (int)positions[j] : j] = FloatOf(b, m, vstart, picked[j]);
                }

                break;
            }

            case To.Int64:
            {
                Span<long> y = run.AllocateOutput(0, DType.I64, os).MutableData<long>();
                y.Clear();
                for (int j = 0; j < picked.Count; j++)
                {
                    y[_sparse ? (int)positions[j] : j] = Int64Of(b, m, vstart, picked[j]);
                }

                break;
            }

            default:
            {
                var texts = new byte[outLen][];
                long bytes = 0;
                for (int j = 0; j < picked.Count; j++)
                {
                    texts[_sparse ? (int)positions[j] : j] = TextOf(b, m, vstart, picked[j]);
                }

                for (int j = 0; j < texts.Length; j++)
                {
                    // A sparse position no key filled holds "0.f", which is what ONNX Runtime writes there.
                    texts[j] ??= SparseFill;
                    bytes += texts[j].Length;
                }

                StringSink sink = StringSink.Create(run, 0, os, bytes, _who, _name);
                foreach (byte[] t in texts)
                {
                    sink.Add(t);
                }

                break;
            }
        }
    }

    private static ReadOnlySpan<byte> StringValue(ReadOnlySpan<byte> b, MapRecord m, int[] vstart, int e) =>
        b.Slice(m.ValueDataAt + vstart[e], vstart[e + 1] - vstart[e]);

    private float FloatOf(ReadOnlySpan<byte> b, MapRecord m, int[] vstart, int e)
    {
        if (!m.StringValues)
        {
            return BinaryPrimitives.ReadSingleLittleEndian(b.Slice(m.ValuesAt + (4 * e)));
        }

        string s = Encoding.UTF8.GetString(StringValue(b, m, vstart, e));
        return float.TryParse(s, NumberStyles.Float, CultureInfo.InvariantCulture, out float f)
            ? f
            : throw MlErrors.Input(_who, _name, $"the string '{s}' is not a number");
    }

    private long Int64Of(ReadOnlySpan<byte> b, MapRecord m, int[] vstart, int e)
    {
        if (!m.StringValues)
        {
            // Truncation toward zero; NaN and out-of-range values give the smallest int64 on every machine.
            return PreprocessOps.TruncateToInt64(BinaryPrimitives.ReadSingleLittleEndian(b.Slice(m.ValuesAt + (4 * e))));
        }

        string s = Encoding.UTF8.GetString(StringValue(b, m, vstart, e));
        return long.TryParse(s, NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out long v)
            ? v
            : throw MlErrors.Input(_who, _name, $"the string '{s}' is not an integer");
    }

    private static byte[] TextOf(ReadOnlySpan<byte> b, MapRecord m, int[] vstart, int e) =>
        m.StringValues ? StringValue(b, m, vstart, e).ToArray() : Encoding.UTF8.GetBytes(Fixed6(BinaryPrimitives.ReadSingleLittleEndian(b.Slice(m.ValuesAt + (4 * e)))));

    /// <summary>A float32 as six decimals ("%f"): the exact value of the float, rounded to six places; nan (whatever its sign bit), inf and -inf as such.</summary>
    internal static string Fixed6(float v)
    {
        if (float.IsNaN(v))
        {
            return "nan";
        }

        if (float.IsInfinity(v))
        {
            return v < 0 ? "-inf" : "inf";
        }

        return ((double)v).ToString("F6", CultureInfo.InvariantCulture);
    }
}
