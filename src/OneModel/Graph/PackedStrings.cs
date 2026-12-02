using System;
using System.Buffers.Binary;
using System.Text;
using RecursiveAI.OneModel.Tensors;

namespace RecursiveAI.OneModel.Graph;

// String tensors and sequences of maps travel through a plan as rank-1 U8 tensors in the PackedValue family (tags 4 and 5; the layout
// is described on PackedValue). Strings and maps appear only at the edges of a model (a classifier's labels and ZipMap's output), so
// they are bytes in an arena tensor like every other value and no numeric kernel sees them.
//
// Every parse checks lengths against the bytes that remain before it allocates or slices, and fails with FormatException; the sizes
// that go into a header are checked against int.MaxValue first.

/// <summary>Where the parts of a packed string tensor are inside its bytes.</summary>
internal readonly record struct StringLayout(Shape Shape, int Count, int LengthsAt, int DataAt, int DataLength);

/// <summary>Where the parts of a packed map sequence are inside its bytes.</summary>
internal readonly record struct MapLayout(bool StringKeys, int Rows, int Keys, int KeysAt, int KeyDataAt, int KeyDataLength, int ValuesAt);

internal static class PackedStrings
{
    private static ReadOnlySpan<byte> Magic => "OMV1"u8;

    /// <summary>The most elements one string tensor may have: one length word each must fit the 2 GiB value.</summary>
    private const long MaxElements = int.MaxValue / 4;

    // ---- string tensors -------------------------------------------------------------------------------------------------

    /// <summary>The bytes a packed string tensor of this shape and total UTF-8 length takes.</summary>
    public static int StringTensorSize(Shape shape, long dataBytes)
    {
        long count = shape.Length;
        long size = 5 + 1 + (4L * shape.Rank) + (4 * count) + dataBytes;
        if (count > MaxElements || size > int.MaxValue)
        {
            throw new ArgumentException("The strings take more than 2 GiB.");
        }

        return (int)size;
    }

    /// <summary>Writes the header of a string tensor into <paramref name="b"/> (sized by <see cref="StringTensorSize"/>) and says where the lengths and the data go.</summary>
    public static StringLayout WriteStringHeader(Span<byte> b, Shape shape, int dataBytes)
    {
        Magic.CopyTo(b);
        b[4] = (byte)PackedKind.StringTensor;
        int at = 5;
        b[at++] = (byte)shape.Rank;
        for (int d = 0; d < shape.Rank; d++)
        {
            BinaryPrimitives.WriteInt32LittleEndian(b.Slice(at), shape[d]);
            at += 4;
        }

        int count = shape.Length;
        return new StringLayout(shape, count, at, at + (4 * count), dataBytes);
    }

    /// <summary>Packs strings (as UTF-8) into a new tensor the caller disposes.</summary>
    public static Tensor PackStrings(ReadOnlySpan<string> values, Shape shape)
    {
        if (shape.Length != values.Length)
        {
            throw new ArgumentException($"The shape {shape} holds {shape.Length} strings but {values.Length} were given.");
        }

        long total = 0;
        foreach (string s in values)
        {
            total += Encoding.UTF8.GetByteCount(s ?? throw new ArgumentException("A string is null."));
            if (total > int.MaxValue)
            {
                throw new ArgumentException("The strings take more than 2 GiB.");
            }
        }

        Tensor t = Tensor.Create(DType.U8, Shape.Create(StringTensorSize(shape, total)));
        try
        {
            Span<byte> b = t.MutableData<byte>();
            StringLayout l = WriteStringHeader(b, shape, (int)total);
            int data = l.DataAt;
            for (int i = 0; i < values.Length; i++)
            {
                int n = Encoding.UTF8.GetBytes(values[i], b.Slice(data));
                BinaryPrimitives.WriteInt32LittleEndian(b.Slice(l.LengthsAt + (4 * i)), n);
                data += n;
            }

            return t;
        }
        catch
        {
            t.Dispose();
            throw;
        }
    }

    /// <summary>Packs strings given as raw bytes (an initializer or attribute keeps them exactly as the model wrote them).</summary>
    public static Tensor PackStringBytes(System.Collections.Immutable.ImmutableArray<ReadOnlyMemory<byte>> values, Shape shape)
    {
        if (shape.Length != values.Length)
        {
            throw new ArgumentException($"The shape {shape} holds {shape.Length} strings but {values.Length} were given.");
        }

        long total = 0;
        foreach (ReadOnlyMemory<byte> s in values)
        {
            total += s.Length;
        }

        Tensor t = Tensor.Create(DType.U8, Shape.Create(StringTensorSize(shape, total)));
        try
        {
            Span<byte> b = t.MutableData<byte>();
            StringLayout l = WriteStringHeader(b, shape, (int)total);
            int data = l.DataAt;
            for (int i = 0; i < values.Length; i++)
            {
                values[i].Span.CopyTo(b.Slice(data));
                BinaryPrimitives.WriteInt32LittleEndian(b.Slice(l.LengthsAt + (4 * i)), values[i].Length);
                data += values[i].Length;
            }

            return t;
        }
        catch
        {
            t.Dispose();
            throw;
        }
    }

    /// <summary>True when the tensor is a packed string tensor.</summary>
    public static bool IsStrings(Tensor value) => PackedValue.IsPacked(value) && PackedValue.Kind(value) == PackedKind.StringTensor;

    /// <summary>Reads and checks the header of a packed string tensor.</summary>
    /// <exception cref="ArgumentException">The tensor is not a packed string tensor.</exception>
    /// <exception cref="FormatException">The bytes are cut short or inconsistent.</exception>
    public static StringLayout ParseStrings(ReadOnlySpan<byte> b)
    {
        if (b.Length < 6 || !b.Slice(0, 4).SequenceEqual(Magic) || b[4] != (byte)PackedKind.StringTensor)
        {
            throw new ArgumentException("The tensor is not a packed string tensor.");
        }

        int at = 5;
        int rank = b[at++];
        if (rank > Shape.MaxRank || b.Length < at + (4 * rank))
        {
            throw new FormatException("The string tensor has a bad shape header.");
        }

        int[] dims = new int[rank];
        long count = 1;
        for (int d = 0; d < rank; d++)
        {
            dims[d] = BinaryPrimitives.ReadInt32LittleEndian(b.Slice(at));
            at += 4;
            if (dims[d] < 0)
            {
                throw new FormatException("The string tensor has a negative extent.");
            }

            count *= dims[d];
            if (count > MaxElements)
            {
                throw new FormatException("The string tensor has an impossible element count.");
            }
        }

        if (b.Length - at < 4 * count)
        {
            throw new FormatException("The string tensor is cut short.");
        }

        int lengthsAt = at, dataAt = at + (4 * (int)count);
        long sum = 0;
        for (int i = 0; i < count; i++)
        {
            int n = BinaryPrimitives.ReadInt32LittleEndian(b.Slice(lengthsAt + (4 * i)));
            if (n < 0)
            {
                throw new FormatException("The string tensor has a negative string length.");
            }

            sum += n;
            if (sum > b.Length - dataAt)
            {
                throw new FormatException("The string tensor is cut short.");
            }
        }

        if (sum != b.Length - dataAt)
        {
            throw new FormatException("The string tensor has bytes after its last string.");
        }

        return new StringLayout(Shape.Create(dims), (int)count, lengthsAt, dataAt, (int)sum);
    }

    /// <summary>Decodes every string of a packed string tensor (UTF-8, invalid bytes become U+FFFD).</summary>
    public static string[] ReadStrings(Tensor value, out Shape shape)
    {
        ReadOnlySpan<byte> b = value.IsEmpty || value.DType != DType.U8 || value.Rank != 1 ? default : value.Data<byte>();
        StringLayout l = ParseStrings(b);
        shape = l.Shape;
        var result = new string[l.Count];
        int at = l.DataAt;
        for (int i = 0; i < result.Length; i++)
        {
            int n = BinaryPrimitives.ReadInt32LittleEndian(b.Slice(l.LengthsAt + (4 * i)));
            result[i] = Encoding.UTF8.GetString(b.Slice(at, n));
            at += n;
        }

        return result;
    }

    // ---- sequences of maps ----------------------------------------------------------------------------------------------

    /// <summary>The bytes a map sequence takes: <paramref name="keyBytes"/> is 8 per key for int64 keys, or 4 per key plus the UTF-8 bytes for strings.</summary>
    public static int MapSequenceSize(int rows, int keys, long keyBytes)
    {
        long cells = (long)rows * keys;
        long size = 5 + 1 + 4 + 4 + keyBytes + (4 * cells);
        if (cells > int.MaxValue / 4 || size > int.MaxValue)
        {
            throw new ArgumentException("The probabilities take more than 2 GiB.");
        }

        return (int)size;
    }

    /// <summary>Writes the header of a map sequence and says where the keys and the values go; the caller writes both.</summary>
    public static MapLayout WriteMapHeader(Span<byte> b, bool stringKeys, int rows, int keys, int keyDataLength)
    {
        Magic.CopyTo(b);
        b[4] = (byte)PackedKind.MapSequence;
        b[5] = stringKeys ? (byte)8 : (byte)7;
        BinaryPrimitives.WriteInt32LittleEndian(b.Slice(6), rows);
        BinaryPrimitives.WriteInt32LittleEndian(b.Slice(10), keys);
        int keysAt = 14;
        int keyDataAt = keysAt + (stringKeys ? 4 * keys : 8 * keys);
        return new MapLayout(stringKeys, rows, keys, keysAt, keyDataAt, keyDataLength, keyDataAt + (stringKeys ? keyDataLength : 0));
    }

    /// <summary>True when the tensor is a packed sequence of maps.</summary>
    public static bool IsMaps(Tensor value) => PackedValue.IsPacked(value) && PackedValue.Kind(value) == PackedKind.MapSequence;

    /// <summary>Reads and checks the header of a packed map sequence.</summary>
    /// <exception cref="ArgumentException">The tensor is not a packed map sequence.</exception>
    /// <exception cref="FormatException">The bytes are cut short or inconsistent.</exception>
    public static MapLayout ParseMaps(ReadOnlySpan<byte> b)
    {
        if (b.Length < 14 || !b.Slice(0, 4).SequenceEqual(Magic) || b[4] != (byte)PackedKind.MapSequence)
        {
            throw new ArgumentException("The tensor is not a packed sequence of maps.");
        }

        bool stringKeys = b[5] == 8;
        if (b[5] != 7 && !stringKeys)
        {
            throw new FormatException("The sequence of maps has an unknown key type.");
        }

        int rows = BinaryPrimitives.ReadInt32LittleEndian(b.Slice(6)), keys = BinaryPrimitives.ReadInt32LittleEndian(b.Slice(10));
        if (rows < 0 || keys < 0)
        {
            throw new FormatException("The sequence of maps has a negative size.");
        }

        // Every map has the same keys, and a ZipMap always has at least one, so a row costs at least four bytes. Without this a claim of
        // 2^28 rows of no keys would need no bytes at all and would still ask for 2^28 maps.
        if (keys == 0)
        {
            throw new FormatException("The sequence of maps has no keys.");
        }

        int keysAt = 14;
        long keyWords = (stringKeys ? 4L : 8L) * keys;
        if (keyWords > b.Length - keysAt)
        {
            throw new FormatException("The sequence of maps is cut short.");
        }

        int keyDataAt = keysAt + (int)keyWords;
        long keyData = 0;
        if (stringKeys)
        {
            for (int i = 0; i < keys; i++)
            {
                int n = BinaryPrimitives.ReadInt32LittleEndian(b.Slice(keysAt + (4 * i)));
                if (n < 0)
                {
                    throw new FormatException("The sequence of maps has a negative key length.");
                }

                keyData += n;
                if (keyData > b.Length - keyDataAt)
                {
                    throw new FormatException("The sequence of maps is cut short.");
                }
            }
        }

        long valuesAt = keyDataAt + keyData;
        long cells = (long)rows * keys;
        if (cells > int.MaxValue / 4 || 4 * cells != b.Length - valuesAt)
        {
            throw new FormatException("The sequence of maps does not have the bytes its sizes need.");
        }

        return new MapLayout(stringKeys, rows, keys, keysAt, keyDataAt, (int)keyData, (int)valuesAt);
    }

    /// <summary>The keys of a packed map sequence, as int64s (the sequence must have int64 keys).</summary>
    public static long[] ReadInt64Keys(ReadOnlySpan<byte> b, MapLayout l)
    {
        var keys = new long[l.Keys];
        for (int i = 0; i < keys.Length; i++)
        {
            keys[i] = BinaryPrimitives.ReadInt64LittleEndian(b.Slice(l.KeysAt + (8 * i)));
        }

        return keys;
    }

    /// <summary>The keys of a packed map sequence, as strings (the sequence must have string keys).</summary>
    public static string[] ReadStringKeys(ReadOnlySpan<byte> b, MapLayout l)
    {
        var keys = new string[l.Keys];
        int at = l.KeyDataAt;
        for (int i = 0; i < keys.Length; i++)
        {
            int n = BinaryPrimitives.ReadInt32LittleEndian(b.Slice(l.KeysAt + (4 * i)));
            keys[i] = Encoding.UTF8.GetString(b.Slice(at, n));
            at += n;
        }

        return keys;
    }

    /// <summary>The values of a packed map sequence, row-major.</summary>
    public static float[] ReadValues(ReadOnlySpan<byte> b, MapLayout l)
    {
        var v = new float[checked(l.Rows * l.Keys)];
        for (int i = 0; i < v.Length; i++)
        {
            v[i] = BinaryPrimitives.ReadSingleLittleEndian(b.Slice(l.ValuesAt + (4 * i)));
        }

        return v;
    }
}
