using System.Buffers.Binary;
using System.Text;

namespace RecursiveAI.OneModel.Tests.Graph;

/// <summary>Writes small ONNX models as protobuf bytes (field numbers from onnx.proto), so tests can build exactly the graph they need.</summary>
internal sealed class ModelBuilder
{
    private readonly List<byte[]> _nodes = [];
    private readonly List<byte[]> _inits = [];
    private readonly List<byte[]> _inputs = [];
    private readonly List<byte[]> _outputs = [];
    private readonly int _opset;
    private readonly List<(string Domain, int Version)> _extraOpsets = [];

    public ModelBuilder(int opset = 17)
    {
        _opset = opset;
    }

    public ModelBuilder Input(string name, int elemType, params object[] dims)
    {
        _inputs.Add(ValueInfo(name, elemType, dims));
        return this;
    }

    public ModelBuilder Output(string name, int elemType, params object[] dims)
    {
        _outputs.Add(ValueInfo(name, elemType, dims));
        return this;
    }

    /// <summary>Declares a graph output that is a sequence of maps from <paramref name="keyType"/> (7 int64, 8 string) to float32, as ZipMap produces.</summary>
    public ModelBuilder SequenceOfMapsOutput(string name, int keyType)
    {
        var value = new Msg();
        var valueTensor = new Msg();
        valueTensor.Varint(1, 1);
        value.Bytes(1, valueTensor.ToArray());
        var map = new Msg();
        map.Varint(1, (ulong)keyType);
        map.Bytes(2, value.ToArray());
        var elem = new Msg();
        elem.Bytes(5, map.ToArray());
        var seq = new Msg();
        seq.Bytes(1, elem.ToArray());
        var type = new Msg();
        type.Bytes(4, seq.ToArray());
        var vi = new Msg();
        vi.String(1, name);
        vi.Bytes(2, type.ToArray());
        _outputs.Add(vi.ToArray());
        return this;
    }

    /// <summary>Declares a graph input that is a map from <paramref name="keyType"/> (7 int64, 8 string) to a tensor of <paramref name="valueType"/>, as scikit-learn's DictVectorizer exports it.</summary>
    public ModelBuilder MapInput(string name, int keyType, int valueType)
    {
        var value = new Msg();
        var valueTensor = new Msg();
        valueTensor.Varint(1, (ulong)valueType);
        value.Bytes(1, valueTensor.ToArray());
        var map = new Msg();
        map.Varint(1, (ulong)keyType);
        map.Bytes(2, value.ToArray());
        var type = new Msg();
        type.Bytes(5, map.ToArray());
        var vi = new Msg();
        vi.String(1, name);
        vi.Bytes(2, type.ToArray());
        _inputs.Add(vi.ToArray());
        return this;
    }

    /// <summary>Adds a string initializer (UTF-8 elements in string_data).</summary>
    public ModelBuilder StringInitializer(string name, string[] values, params long[] dims)
    {
        var t = new Msg();
        foreach (long d in dims)
        {
            t.Varint(1, (ulong)d);
        }

        t.Varint(2, 8);
        foreach (string v in values)
        {
            t.String(6, v);
        }

        t.String(8, name);
        _inits.Add(t.ToArray());
        return this;
    }

    public ModelBuilder Initializer(string name, float[] values, params long[] dims)
    {
        byte[] raw = new byte[values.Length * 4];
        for (int i = 0; i < values.Length; i++)
        {
            BinaryPrimitives.WriteSingleLittleEndian(raw.AsSpan(i * 4), values[i]);
        }

        _inits.Add(Tensor(name, 1, dims, raw));
        return this;
    }

    public ModelBuilder Initializer(string name, long[] values, params long[] dims)
    {
        byte[] raw = new byte[values.Length * 8];
        for (int i = 0; i < values.Length; i++)
        {
            BinaryPrimitives.WriteInt64LittleEndian(raw.AsSpan(i * 8), values[i]);
        }

        _inits.Add(Tensor(name, 7, dims, raw));
        return this;
    }

    /// <summary>Adds an initializer of any element type from its little-endian bytes.</summary>
    public ModelBuilder RawInitializer(string name, int elemType, long[] dims, byte[] raw)
    {
        _inits.Add(Tensor(name, elemType, dims, raw));
        return this;
    }

    /// <summary>Adds a node. Attributes are (name, value) pairs where value is long, float, string, long[], float[], string[] or a tensor message from <see cref="TensorValue"/>.</summary>
    public ModelBuilder Node(string opType, string[] inputs, string[] outputs, params (string Name, object Value)[] attributes) =>
        DomainNode("", opType, inputs, outputs, attributes);

    /// <summary>Imports another operator set (for example <c>ai.onnx.ml</c>).</summary>
    public ModelBuilder ExtraOpset(string domain, int version)
    {
        _extraOpsets.Add((domain, version));
        return this;
    }

    /// <summary>Adds a node of an operator in <paramref name="domain"/>; see <see cref="Node"/>.</summary>
    public ModelBuilder DomainNode(string domain, string opType, string[] inputs, string[] outputs, params (string Name, object Value)[] attributes)
    {
        var w = new Msg();
        foreach (string i in inputs)
        {
            w.String(1, i);
        }

        foreach (string o in outputs)
        {
            w.String(2, o);
        }

        w.String(3, opType + "_" + _nodes.Count);
        w.String(4, opType);
        if (domain.Length > 0)
        {
            w.String(7, domain);
        }
        foreach ((string name, object value) in attributes)
        {
            var a = new Msg();
            a.String(1, name);
            switch (value)
            {
                case long l:
                    a.Varint(3, (ulong)l);
                    a.Varint(20, 2);
                    break;
                case int i32:
                    a.Varint(3, (ulong)i32);
                    a.Varint(20, 2);
                    break;
                case float f:
                    a.Fixed32(2, BitConverter.SingleToUInt32Bits(f));
                    a.Varint(20, 1);
                    break;
                case string str:
                    a.Bytes(4, Encoding.UTF8.GetBytes(str));
                    a.Varint(20, 3);
                    break;
                case long[] ls:
                    foreach (long l in ls)
                    {
                        a.Varint(8, (ulong)l);
                    }

                    a.Varint(20, 7);
                    break;
                case float[] fs:
                    foreach (float f in fs)
                    {
                        a.Fixed32(7, BitConverter.SingleToUInt32Bits(f));
                    }

                    a.Varint(20, 6);
                    break;
                case string[] strs:
                    foreach (string str in strs)
                    {
                        a.Bytes(9, Encoding.UTF8.GetBytes(str));
                    }

                    a.Varint(20, 8);
                    break;
                case TensorValue t:
                    a.Bytes(5, t.Bytes);
                    a.Varint(20, 4);
                    break;
                default:
                    throw new ArgumentException("unsupported attribute value");
            }

            w.Bytes(5, a.ToArray());
        }

        _nodes.Add(w.ToArray());
        return this;
    }

    public sealed record TensorValue(byte[] Bytes);

    public static TensorValue FloatTensor(string name, float[] values, params long[] dims)
    {
        byte[] raw = new byte[values.Length * 4];
        for (int i = 0; i < values.Length; i++)
        {
            BinaryPrimitives.WriteSingleLittleEndian(raw.AsSpan(i * 4), values[i]);
        }

        return new TensorValue(Tensor(name, 1, dims, raw));
    }

    public static TensorValue UInt8Tensor(string name, byte[] values) => new(Tensor(name, 2, [values.Length], values));

    public static TensorValue DoubleTensor(string name, double[] values)
    {
        byte[] raw = new byte[values.Length * 8];
        for (int i = 0; i < values.Length; i++)
        {
            BinaryPrimitives.WriteDoubleLittleEndian(raw.AsSpan(i * 8), values[i]);
        }

        return new TensorValue(Tensor(name, 11, [values.Length], raw));
    }

    public static TensorValue Int64Tensor(string name, long[] values, params long[] dims)
    {
        byte[] raw = new byte[values.Length * 8];
        for (int i = 0; i < values.Length; i++)
        {
            BinaryPrimitives.WriteInt64LittleEndian(raw.AsSpan(i * 8), values[i]);
        }

        return new TensorValue(Tensor(name, 7, dims, raw));
    }

    /// <summary>A 1-D tensor attribute value of any numeric element type from its little-endian bytes.</summary>
    public static TensorValue RawTensor(string name, int elemType, long[] dims, byte[] raw) => new(Tensor(name, elemType, dims, raw));

    /// <summary>A 1-D string tensor attribute value.</summary>
    public static TensorValue StringTensor(string name, string[] values)
    {
        var t = new Msg();
        t.Varint(1, (ulong)values.Length);
        t.Varint(2, 8);
        foreach (string v in values)
        {
            t.String(6, v);
        }

        t.String(8, name);
        return new TensorValue(t.ToArray());
    }

    public byte[] Build()
    {
        var g = new Msg();
        foreach (byte[] n in _nodes)
        {
            g.Bytes(1, n);
        }

        g.String(2, "test");
        foreach (byte[] t in _inits)
        {
            g.Bytes(5, t);
        }

        foreach (byte[] i in _inputs)
        {
            g.Bytes(11, i);
        }

        foreach (byte[] o in _outputs)
        {
            g.Bytes(12, o);
        }

        var opset = new Msg();
        opset.String(1, "");
        opset.Varint(2, (ulong)_opset);
        var m = new Msg();
        m.Varint(1, 8);
        m.Bytes(8, opset.ToArray());
        foreach ((string domain, int version) in _extraOpsets)
        {
            var extra = new Msg();
            extra.String(1, domain);
            extra.Varint(2, (ulong)version);
            m.Bytes(8, extra.ToArray());
        }

        m.Bytes(7, g.ToArray());
        return m.ToArray();
    }

    private static byte[] Tensor(string name, int dataType, long[] dims, byte[] raw)
    {
        var t = new Msg();
        foreach (long d in dims)
        {
            t.Varint(1, (ulong)d);
        }

        t.Varint(2, (ulong)dataType);
        t.String(8, name);
        t.Bytes(9, raw);
        return t.ToArray();
    }

    private static byte[] ValueInfo(string name, int elemType, object[] dims)
    {
        var shape = new Msg();
        foreach (object d in dims)
        {
            var dim = new Msg();
            if (d is string s)
            {
                dim.String(2, s);
            }
            else
            {
                dim.Varint(1, (ulong)Convert.ToInt64(d));
            }

            shape.Bytes(1, dim.ToArray());
        }

        var tensor = new Msg();
        tensor.Varint(1, (ulong)elemType);
        tensor.Bytes(2, shape.ToArray());
        var type = new Msg();
        type.Bytes(1, tensor.ToArray());
        var vi = new Msg();
        vi.String(1, name);
        vi.Bytes(2, type.ToArray());
        return vi.ToArray();
    }

    private sealed class Msg
    {
        private readonly List<byte> _s = [];

        public void Varint(int field, ulong value)
        {
            Raw((ulong)(field << 3));
            Raw(value);
        }

        public void Fixed32(int field, uint value)
        {
            Raw((ulong)((field << 3) | 5));
            Span<byte> b = stackalloc byte[4];
            BinaryPrimitives.WriteUInt32LittleEndian(b, value);
            _s.AddRange(b.ToArray());
        }

        public void Bytes(int field, byte[] data)
        {
            Raw((ulong)((field << 3) | 2));
            Raw((ulong)data.Length);
            _s.AddRange(data);
        }

        public void String(int field, string text) => Bytes(field, Encoding.UTF8.GetBytes(text));

        public byte[] ToArray() => [.. _s];

        private void Raw(ulong v)
        {
            while (v >= 0x80)
            {
                _s.Add((byte)(v | 0x80));
                v >>= 7;
            }

            _s.Add((byte)v);
        }
    }
}
