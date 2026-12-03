using System;
using System.Buffers.Binary;
using RecursiveAI.OneModel.Graph.Runtime;
using RecursiveAI.OneModel.Tensors;

namespace RecursiveAI.OneModel.Graph.Operators.Ml;

// Helpers the string-reading ai.onnx.ml operators share: a byte-string lookup table, the reader and writer of packed string tensors,
// and the typed error the kernels raise for a bad value at run time.

/// <summary>A table from byte strings to integers: open addressing over a power-of-two array, so a lookup by span allocates nothing.</summary>
internal sealed class ByteTable
{
    private readonly ReadOnlyMemory<byte>[] _keys;
    private readonly int[] _values;
    private readonly int[] _slots;
    private readonly int _mask;
    private int _count;

    public ByteTable(int capacity)
    {
        _keys = new ReadOnlyMemory<byte>[capacity];
        _values = new int[capacity];
        int size = 8;
        while (size < (long)capacity * 2)
        {
            size <<= 1;
        }

        _slots = new int[size];
        _mask = size - 1;
    }

    public int Count => _count;

    // FNV-1a over the bytes: a fixed function, so the table behaves the same on every machine.
    private static uint Hash(ReadOnlySpan<byte> s)
    {
        uint h = 2166136261;
        foreach (byte b in s)
        {
            h = (h ^ b) * 16777619;
        }

        return h;
    }

    /// <summary>Adds a key, or when it exists replaces its value (<paramref name="overwrite"/>) or leaves it. Returns the previous value or -1.</summary>
    public int Set(ReadOnlyMemory<byte> key, int value, bool overwrite)
    {
        int slot = (int)(Hash(key.Span) & (uint)_mask);
        while (true)
        {
            int e = _slots[slot];
            if (e == 0)
            {
                _keys[_count] = key;
                _values[_count] = value;
                _slots[slot] = ++_count;
                return -1;
            }

            if (_keys[e - 1].Span.SequenceEqual(key.Span))
            {
                int old = _values[e - 1];
                if (overwrite)
                {
                    _values[e - 1] = value;
                }

                return old;
            }

            slot = (slot + 1) & _mask;
        }
    }

    /// <summary>The value stored for the key, or -1.</summary>
    public int Find(ReadOnlySpan<byte> key)
    {
        int slot = (int)(Hash(key) & (uint)_mask);
        while (true)
        {
            int e = _slots[slot];
            if (e == 0)
            {
                return -1;
            }

            if (_keys[e - 1].Span.SequenceEqual(key))
            {
                return _values[e - 1];
            }

            slot = (slot + 1) & _mask;
        }
    }
}

/// <summary>Reads the strings of a packed string tensor one after the other.</summary>
internal ref struct StringCursor
{
    private readonly ReadOnlySpan<byte> _b;
    private readonly StringLayout _l;
    private int _i;
    private int _at;

    public StringCursor(ReadOnlySpan<byte> bytes, StringLayout layout)
    {
        _b = bytes;
        _l = layout;
        _i = 0;
        _at = layout.DataAt;
    }

    public static StringCursor Open(Tensor value, string who, string? node, out StringLayout layout)
    {
        if (!PackedStrings.IsStrings(value))
        {
            throw MlErrors.Input(who, node, "the input is not a tensor of strings (make one with ModelValues.Strings)");
        }

        ReadOnlySpan<byte> b = value.Data<byte>();
        try
        {
            layout = PackedStrings.ParseStrings(b);
        }
        catch (FormatException e)
        {
            throw MlErrors.Input(who, node, "the string tensor is damaged: " + e.Message);
        }

        return new StringCursor(b, layout);
    }

    /// <summary>The next string's bytes.</summary>
    public ReadOnlySpan<byte> Next()
    {
        int n = BinaryPrimitives.ReadInt32LittleEndian(_b.Slice(_l.LengthsAt + (4 * _i++)));
        ReadOnlySpan<byte> s = _b.Slice(_at, n);
        _at += n;
        return s;
    }
}

/// <summary>Writes a packed string tensor of a known shape and total byte length, string by string.</summary>
internal ref struct StringSink
{
    private readonly Span<byte> _b;
    private readonly StringLayout _l;
    private int _i;
    private int _at;

    private StringSink(Span<byte> b, StringLayout l)
    {
        _b = b;
        _l = l;
        _i = 0;
        _at = l.DataAt;
    }

    /// <summary>Allocates output <paramref name="output"/> for <paramref name="shape"/> and <paramref name="dataBytes"/> bytes of strings.</summary>
    public static StringSink Create(in OpRun run, int output, Shape shape, long dataBytes, string who, string? node)
    {
        if (dataBytes > int.MaxValue / 2 || (long)shape.Length * 4 > int.MaxValue / 2)
        {
            throw MlErrors.Input(who, node, $"the result would hold {shape.Length} strings and {dataBytes} bytes, more than a result may take");
        }

        Tensor t = run.AllocateOutput(output, DType.U8, Shape.Create(PackedStrings.StringTensorSize(shape, dataBytes)));
        Span<byte> b = t.MutableData<byte>();
        return new StringSink(b, PackedStrings.WriteStringHeader(b, shape, (int)dataBytes));
    }

    public void Add(ReadOnlySpan<byte> s)
    {
        BinaryPrimitives.WriteInt32LittleEndian(_b.Slice(_l.LengthsAt + (4 * _i++)), s.Length);
        s.CopyTo(_b.Slice(_at));
        _at += s.Length;
    }
}

internal static class MlErrors
{
    /// <summary>A bad input value found while running: a typed error that names the operator.</summary>
    public static SessionException Input(string who, string? node, string message) =>
        new(SessionErrorKind.InvalidInput, $"{who}: {message}", node);
}
