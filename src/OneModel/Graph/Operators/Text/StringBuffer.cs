using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using RecursiveAI.OneModel.Graph.Runtime;
using RecursiveAI.OneModel.Tensors;

namespace RecursiveAI.OneModel.Graph.Operators.Text;

// Strings in a plan are packed byte tensors (PackedStrings). An operator that works on them reads a packed tensor into a StringBuffer
// (one byte array and a table of start offsets, so any string is a slice), builds its result in another StringBuffer and packs that
// into its output. Text work is at the edges of a model, so it allocates managed memory on every run; sizes are checked before each
// growth, and a string tensor never takes more than 2 GiB (the limit of a packed value).

/// <summary>A growable list of byte strings in one array.</summary>
internal sealed class StringBuffer
{
    private byte[] _data;
    private int _length;
    private int[] _starts;
    private int _count;

    public StringBuffer(int capacityStrings = 0, int capacityBytes = 0)
    {
        _data = capacityBytes > 0 ? new byte[capacityBytes] : [];
        _starts = new int[Math.Max(capacityStrings, 4) + 1];
    }

    /// <summary>The number of strings.</summary>
    public int Count => _count;

    /// <summary>The total length of the strings in bytes.</summary>
    public int ByteCount => _length;

    /// <summary>The bytes of string <paramref name="i"/>.</summary>
    public ReadOnlySpan<byte> this[int i] => _data.AsSpan(_starts[i], _starts[i + 1] - _starts[i]);

    /// <summary>Appends a string.</summary>
    public void Add(ReadOnlySpan<byte> s)
    {
        if (s.Length > int.MaxValue - _length)
        {
            throw new SessionException(SessionErrorKind.InvalidInput, "The strings take more than 2 GiB.");
        }

        if (_data.Length - _length < s.Length)
        {
            Array.Resize(ref _data, (int)Math.Min(int.MaxValue - 64L, Math.Max(_length + (long)s.Length, _data.Length * 2L)));
        }

        if (_count + 2 > _starts.Length)
        {
            Array.Resize(ref _starts, _starts.Length * 2);
        }

        s.CopyTo(_data.AsSpan(_length));
        _length += s.Length;
        _starts[++_count] = _length;
    }

    /// <summary>Appends a string given as text (UTF-8).</summary>
    public void Add(string s) => Add(System.Text.Encoding.UTF8.GetBytes(s));

    /// <summary>Appends an empty string.</summary>
    public void AddEmpty() => Add(default(ReadOnlySpan<byte>));

    /// <summary>Reads the packed string tensor <paramref name="value"/> into a buffer and reports its shape.</summary>
    /// <exception cref="SessionException">The value is not a well-formed packed string tensor.</exception>
    public static StringBuffer Read(Tensor value, out Shape shape)
    {
        try
        {
            ReadOnlySpan<byte> b = value.IsEmpty || value.DType != DType.U8 || value.Rank != 1 ? default : value.Data<byte>();
            StringLayout l = PackedStrings.ParseStrings(b);
            shape = l.Shape;
            var buf = new StringBuffer(l.Count, l.DataLength);
            int at = l.DataAt;
            for (int i = 0; i < l.Count; i++)
            {
                int n = BinaryPrimitives.ReadInt32LittleEndian(b.Slice(l.LengthsAt + (4 * i)));
                buf.Add(b.Slice(at, n));
                at += n;
            }

            return buf;
        }
        catch (Exception e) when (e is FormatException or ArgumentException)
        {
            throw new SessionException(SessionErrorKind.InvalidInput, "A string input is not a valid string tensor: " + e.Message);
        }
    }

    /// <summary>Packs the strings as a string tensor of <paramref name="shape"/> into output <paramref name="output"/> of the run.</summary>
    public void Emit(in OpRun run, int output, Shape shape)
    {
        if (shape.Length != _count)
        {
            throw new InvalidOperationException($"The shape {shape} holds {shape.Length} strings but the buffer has {_count}.");
        }

        int size;
        try
        {
            size = PackedStrings.StringTensorSize(shape, _length);
        }
        catch (ArgumentException e)
        {
            throw new SessionException(SessionErrorKind.InvalidInput, e.Message);
        }

        Tensor t = run.AllocateOutput(output, DType.U8, Shape.Create(size));
        Span<byte> b = t.MutableData<byte>();
        StringLayout l = PackedStrings.WriteStringHeader(b, shape, _length);
        for (int i = 0; i < _count; i++)
        {
            BinaryPrimitives.WriteInt32LittleEndian(b.Slice(l.LengthsAt + (4 * i)), _starts[i + 1] - _starts[i]);
        }

        _data.AsSpan(0, _length).CopyTo(b.Slice(l.DataAt));
    }

    /// <summary>Gives every distinct string (by its bytes) a number, equal strings the same one, in order of first appearance.</summary>
    public int[] Canonical()
    {
        var ids = new Dictionary<string, int>(StringComparer.Ordinal);
        var result = new int[_count];
        for (int i = 0; i < _count; i++)
        {
            // Latin-1 maps every byte to one char and back, so two byte strings are equal exactly when their keys are.
            string key = System.Text.Encoding.Latin1.GetString(this[i]);
            if (!ids.TryGetValue(key, out int id))
            {
                id = ids.Count;
                ids[key] = id;
            }

            result[i] = id;
        }

        return result;
    }
}
