using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.Text;
using RecursiveAI.OneModel.Tensors;

namespace RecursiveAI.OneModel.Graph;

// One map (a dictionary) as a graph input: the packed value of tag 6 (PackedKind.Map). DictVectorizer and CastMap are the operators
// that take one. It is kept apart from the sequence of maps that ZipMap makes (tag 5), whose maps all share their keys.
//
// Layout, little-endian after the magic and tag: one byte of key type (7 int64, 8 string), one byte of value type (1 float32, 11 float64,
// 7 int64, 8 string), an int32 entry count N, then the keys (N int64s, or N int32 lengths followed by the UTF-8 bytes) and the values
// (N float32/float64/int64s, or N int32 lengths followed by the bytes). Every length is checked against the bytes that remain before
// anything is sliced or allocated.

/// <summary>Where the parts of a packed map are inside its bytes.</summary>
internal readonly record struct MapRecord(bool StringKeys, DType ValueType, bool StringValues, int Count, int KeysAt, int KeyDataAt, int ValuesAt, int ValueDataAt);

internal static class PackedMaps
{
    private const int HeaderSize = 5 + 1 + 1 + 4;

    private static ReadOnlySpan<byte> Magic => "OMV1"u8;

    /// <summary>The element type code a map value type is stored with: 1, 11, 7 or 8 (string).</summary>
    private static byte ValueCode<TValue>()
    {
        if (typeof(TValue) == typeof(float))
        {
            return 1;
        }

        if (typeof(TValue) == typeof(double))
        {
            return 11;
        }

        if (typeof(TValue) == typeof(long))
        {
            return 7;
        }

        if (typeof(TValue) == typeof(string))
        {
            return 8;
        }

        throw new ArgumentException($"Map values of type {typeof(TValue).Name} are not supported; use float, double, long or string.");
    }

    /// <summary>Packs a dictionary; keys are long or string, values float, double, long or string.</summary>
    public static Tensor Pack<TKey, TValue>(IEnumerable<KeyValuePair<TKey, TValue>> entries)
        where TKey : notnull
    {
        bool stringKeys;
        if (typeof(TKey) == typeof(string))
        {
            stringKeys = true;
        }
        else if (typeof(TKey) == typeof(long))
        {
            stringKeys = false;
        }
        else
        {
            throw new ArgumentException($"Map keys of type {typeof(TKey).Name} are not supported; use long or string.");
        }

        byte valueCode = ValueCode<TValue>();
        bool stringValues = valueCode == 8;
        List<KeyValuePair<TKey, TValue>> list = [.. entries];
        long size = HeaderSize;
        foreach (KeyValuePair<TKey, TValue> kv in list)
        {
            size += stringKeys ? 4L + Encoding.UTF8.GetByteCount(RequireString(kv.Key)) : 8;
            size += stringValues ? 4L + Encoding.UTF8.GetByteCount(RequireString(kv.Value)) : valueCode == 1 ? 4 : 8;
        }

        if (size > int.MaxValue)
        {
            throw new ArgumentException("The map takes more than 2 GiB.");
        }

        Tensor t = Tensor.Create(DType.U8, Shape.Create((int)size));
        try
        {
            Span<byte> b = t.MutableData<byte>();
            Magic.CopyTo(b);
            b[4] = (byte)PackedKind.Map;
            b[5] = (byte)(stringKeys ? 8 : 7);
            b[6] = valueCode;
            BinaryPrimitives.WriteInt32LittleEndian(b.Slice(7), list.Count);
            int keysAt = HeaderSize;
            int keyDataAt = keysAt + ((stringKeys ? 4 : 8) * list.Count);
            int valuesAt = keyDataAt;
            if (stringKeys)
            {
                foreach (KeyValuePair<TKey, TValue> kv in list)
                {
                    valuesAt += Encoding.UTF8.GetByteCount((string)(object)kv.Key);
                }
            }

            int valueDataAt = valuesAt + ((stringValues ? 4 : valueCode == 1 ? 4 : 8) * list.Count);
            int ki = 0, kd = keyDataAt, vd = valueDataAt;
            for (int i = 0; i < list.Count; i++)
            {
                KeyValuePair<TKey, TValue> kv = list[i];
                if (stringKeys)
                {
                    int n = Encoding.UTF8.GetBytes((string)(object)kv.Key, b.Slice(kd));
                    BinaryPrimitives.WriteInt32LittleEndian(b.Slice(keysAt + (4 * ki++)), n);
                    kd += n;
                }
                else
                {
                    BinaryPrimitives.WriteInt64LittleEndian(b.Slice(keysAt + (8 * i)), (long)(object)kv.Key);
                }

                switch (valueCode)
                {
                    case 1: BinaryPrimitives.WriteSingleLittleEndian(b.Slice(valuesAt + (4 * i)), (float)(object)kv.Value!); break;
                    case 11: BinaryPrimitives.WriteDoubleLittleEndian(b.Slice(valuesAt + (8 * i)), (double)(object)kv.Value!); break;
                    case 7: BinaryPrimitives.WriteInt64LittleEndian(b.Slice(valuesAt + (8 * i)), (long)(object)kv.Value!); break;
                    default:
                        int m = Encoding.UTF8.GetBytes((string)(object)kv.Value!, b.Slice(vd));
                        BinaryPrimitives.WriteInt32LittleEndian(b.Slice(valuesAt + (4 * i)), m);
                        vd += m;
                        break;
                }
            }

            return t;
        }
        catch
        {
            t.Dispose();
            throw;
        }
    }

    private static string RequireString<T>(T value) =>
        value is string s ? s : throw new ArgumentException("A map key or value is null.");

    /// <summary>True when the tensor is a packed single map.</summary>
    public static bool IsMap(Tensor value) => PackedValue.IsPacked(value) && PackedValue.Kind(value) == PackedKind.Map;

    /// <summary>Checks the sizes of a packed map against its bytes and says where its parts are.</summary>
    /// <exception cref="ArgumentException">The bytes are not a packed map.</exception>
    /// <exception cref="FormatException">The bytes are cut short or inconsistent.</exception>
    public static MapRecord Parse(ReadOnlySpan<byte> b)
    {
        if (b.Length < 5 || !b.Slice(0, 4).SequenceEqual(Magic) || b[4] != (byte)PackedKind.Map)
        {
            throw new ArgumentException("The tensor is not a packed map.");
        }

        if (b.Length < HeaderSize)
        {
            throw new FormatException("The map is cut short.");
        }

        bool stringKeys = b[5] == 8;
        if (b[5] is not (7 or 8))
        {
            throw new FormatException("The map has an unknown key type.");
        }

        DType valueType;
        bool stringValues = false;
        int valueWidth;
        switch (b[6])
        {
            case 1: valueType = DType.F32; valueWidth = 4; break;
            case 11: valueType = DType.F64; valueWidth = 8; break;
            case 7: valueType = DType.I64; valueWidth = 8; break;
            case 8: valueType = DType.U8; valueWidth = 4; stringValues = true; break;
            default: throw new FormatException("The map has an unknown value type.");
        }

        int count = BinaryPrimitives.ReadInt32LittleEndian(b.Slice(7));
        long keyWidth = stringKeys ? 4 : 8;
        if (count < 0 || (keyWidth + valueWidth) * (long)count > b.Length - HeaderSize)
        {
            throw new FormatException("The map is cut short or has an impossible entry count.");
        }

        int keysAt = HeaderSize;
        int keyDataAt = keysAt + (int)(keyWidth * count);
        long keyData = SumLengths(b, keysAt, count, stringKeys, keyDataAt);
        int valuesAt = keyDataAt + (int)keyData;
        int valueDataAt = valuesAt + (valueWidth * count);
        if (valueDataAt > b.Length)
        {
            throw new FormatException("The map is cut short.");
        }

        long valueData = SumLengths(b, valuesAt, count, stringValues, valueDataAt);
        if (valueData != b.Length - valueDataAt)
        {
            throw new FormatException("The map does not have the bytes its sizes need.");
        }

        return new MapRecord(stringKeys, valueType, stringValues, count, keysAt, keyDataAt, valuesAt, valueDataAt);
    }

    // The sum of the int32 lengths at `at`, each checked so the running total stays inside the bytes after `dataAt`; 0 when not strings.
    private static long SumLengths(ReadOnlySpan<byte> b, int at, int count, bool strings, int dataAt)
    {
        if (!strings)
        {
            return 0;
        }

        long sum = 0;
        for (int i = 0; i < count; i++)
        {
            int n = BinaryPrimitives.ReadInt32LittleEndian(b.Slice(at + (4 * i)));
            if (n < 0)
            {
                throw new FormatException("The map has a negative string length.");
            }

            sum += n;
            if (sum > b.Length - dataAt)
            {
                throw new FormatException("The map is cut short.");
            }
        }

        return sum;
    }

    /// <summary>Reads a packed map into a dictionary of the requested types.</summary>
    /// <exception cref="ArgumentException">The tensor is not a map, or its key or value type differs from the one asked for.</exception>
    public static Dictionary<TKey, TValue> Read<TKey, TValue>(Tensor value)
        where TKey : notnull
    {
        if (value.IsEmpty || value.DType != DType.U8 || value.Rank != 1)
        {
            throw new ArgumentException("The tensor is not a packed map.", nameof(value));
        }

        ReadOnlySpan<byte> b = value.Data<byte>();
        MapRecord m = Parse(b);
        if (m.StringKeys != (typeof(TKey) == typeof(string)) || (!m.StringKeys && typeof(TKey) != typeof(long)))
        {
            throw new ArgumentException($"The map has {(m.StringKeys ? "string" : "int64")} keys, not {typeof(TKey).Name}.", nameof(value));
        }

        byte code = ValueCode<TValue>();
        if ((code == 8) != m.StringValues || (!m.StringValues && DTypeOf(code) != m.ValueType))
        {
            throw new ArgumentException($"The map's values are not of type {typeof(TValue).Name}.", nameof(value));
        }

        var result = new Dictionary<TKey, TValue>(m.Count);
        int kd = m.KeyDataAt, vd = m.ValueDataAt;
        for (int i = 0; i < m.Count; i++)
        {
            object key;
            if (m.StringKeys)
            {
                int n = BinaryPrimitives.ReadInt32LittleEndian(b.Slice(m.KeysAt + (4 * i)));
                key = Encoding.UTF8.GetString(b.Slice(kd, n));
                kd += n;
            }
            else
            {
                key = BinaryPrimitives.ReadInt64LittleEndian(b.Slice(m.KeysAt + (8 * i)));
            }

            object val;
            switch (code)
            {
                case 1: val = BinaryPrimitives.ReadSingleLittleEndian(b.Slice(m.ValuesAt + (4 * i))); break;
                case 11: val = BinaryPrimitives.ReadDoubleLittleEndian(b.Slice(m.ValuesAt + (8 * i))); break;
                case 7: val = BinaryPrimitives.ReadInt64LittleEndian(b.Slice(m.ValuesAt + (8 * i))); break;
                default:
                    int n = BinaryPrimitives.ReadInt32LittleEndian(b.Slice(m.ValuesAt + (4 * i)));
                    val = Encoding.UTF8.GetString(b.Slice(vd, n));
                    vd += n;
                    break;
            }

            result[(TKey)key] = (TValue)val;
        }

        return result;
    }

    private static DType DTypeOf(byte code) => code switch { 1 => DType.F32, 11 => DType.F64, _ => DType.I64 };
}
