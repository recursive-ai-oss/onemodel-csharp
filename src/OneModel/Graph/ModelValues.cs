using System;
using System.Collections;
using System.Collections.Generic;
using RecursiveAI.OneModel.Tensors;

namespace RecursiveAI.OneModel.Graph;

/// <summary>
/// Strings and maps as a session takes and returns them. Tensors of strings and the sequences of maps that <c>ZipMap</c> makes (what
/// scikit-learn's and LightGBM's classifier exports end in) have no element type of their own in the tensor layer: a session passes
/// them as one opaque rank-1 <see cref="DType.U8"/> tensor (<see cref="TensorInfo.Kind"/> says which), and this class makes and reads
/// those tensors.
/// </summary>
/// <remarks>
/// Strings are UTF-8 on the wire; invalid bytes read back as U+FFFD. The tensor holds its own copy of the data, so it is disposed like
/// any other tensor. A string tensor passed to a session as an input keeps its own shape (any rank up to 8); the extents the model
/// declares are not checked.
/// </remarks>
public static class ModelValues
{
    /// <summary>Makes a tensor of strings to pass as a session input.</summary>
    /// <param name="values">The strings in row-major order. None may be null; the total UTF-8 size must stay under 2 GiB.</param>
    /// <param name="shape">The shape; empty (the default) makes a 1-D tensor of <c>values.Length</c> strings. Its element count must equal <c>values.Length</c>.</param>
    /// <returns>A new tensor the caller disposes.</returns>
    /// <exception cref="ArgumentException">A string is null, the shape does not fit the count, or the strings are too large.</exception>
    public static Tensor Strings(ReadOnlySpan<string> values, ReadOnlySpan<int> shape = default) =>
        PackedStrings.PackStrings(values, shape.IsEmpty ? Shape.Create(values.Length) : Shape.Create(shape));

    /// <summary>True when <paramref name="value"/> is a tensor of strings made by this class or returned by a session.</summary>
    public static bool IsStrings(Tensor value) => PackedStrings.IsStrings(value);

    /// <summary>True when <paramref name="value"/> is a sequence of maps (what <c>ZipMap</c> returns).</summary>
    public static bool IsMaps(Tensor value) => PackedStrings.IsMaps(value);

    /// <summary>
    /// Makes a map (a dictionary) to pass as a session input whose type is <c>map(...)</c>: what <c>DictVectorizer</c> and <c>CastMap</c>
    /// take (scikit-learn's <c>DictVectorizer</c> exports one).
    /// </summary>
    /// <typeparam name="TKey"><see cref="string"/> or <see cref="long"/>.</typeparam>
    /// <typeparam name="TValue"><see cref="float"/>, <see cref="double"/>, <see cref="long"/> or <see cref="string"/>; it must be the value type the model's input declares.</typeparam>
    /// <param name="entries">The key-value pairs, in any order. Strings may not be null; a key should appear once.</param>
    /// <returns>A new tensor the caller disposes.</returns>
    /// <exception cref="ArgumentException">A key or value type is not supported, a string is null, or the map takes more than 2 GiB.</exception>
    public static Tensor Map<TKey, TValue>(IEnumerable<KeyValuePair<TKey, TValue>> entries)
        where TKey : notnull =>
        PackedMaps.Pack(entries ?? throw new ArgumentNullException(nameof(entries)));

    /// <summary>True when <paramref name="value"/> is a single map made by <see cref="Map{TKey, TValue}"/>.</summary>
    public static bool IsMap(Tensor value) => PackedMaps.IsMap(value);

    /// <summary>Reads a single map made by <see cref="Map{TKey, TValue}"/>.</summary>
    /// <typeparam name="TKey"><see cref="string"/> or <see cref="long"/>, the map's key type.</typeparam>
    /// <typeparam name="TValue"><see cref="float"/>, <see cref="double"/>, <see cref="long"/> or <see cref="string"/>, the map's value type.</typeparam>
    /// <param name="value">A map.</param>
    /// <returns>A new dictionary.</returns>
    /// <exception cref="ArgumentException">The tensor is not a map, or its key or value type differs from the one asked for.</exception>
    /// <exception cref="FormatException">The bytes are cut short or inconsistent.</exception>
    public static Dictionary<TKey, TValue> ReadMap<TKey, TValue>(Tensor value)
        where TKey : notnull =>
        PackedMaps.Read<TKey, TValue>(value);

    /// <summary>Reads a tensor of strings.</summary>
    /// <param name="value">A string tensor.</param>
    /// <returns>The strings in row-major order.</returns>
    /// <exception cref="ArgumentException">The tensor is not a string tensor.</exception>
    /// <exception cref="FormatException">The bytes are cut short or inconsistent.</exception>
    public static string[] ReadStrings(Tensor value) => PackedStrings.ReadStrings(value, out _);

    /// <summary>Reads a tensor of strings and its shape.</summary>
    /// <param name="value">A string tensor.</param>
    /// <param name="shape">The tensor's shape.</param>
    /// <returns>The strings in row-major order.</returns>
    /// <exception cref="ArgumentException">The tensor is not a string tensor.</exception>
    /// <exception cref="FormatException">The bytes are cut short or inconsistent.</exception>
    public static string[] ReadStrings(Tensor value, out Shape shape) => PackedStrings.ReadStrings(value, out shape);

    /// <summary>
    /// Reads a sequence of maps from int64 keys to float32 values, one map per row (a classifier exported with integer class labels
    /// and ZipMap). Every map has the same keys, in the order the model lists its classes.
    /// </summary>
    /// <param name="value">A sequence of maps with int64 keys.</param>
    /// <returns>One read-only dictionary per row; enumeration follows the model's class order.</returns>
    /// <exception cref="ArgumentException">The tensor is not a sequence of maps, or its keys are strings.</exception>
    /// <exception cref="FormatException">The bytes are cut short or inconsistent.</exception>
    public static IReadOnlyList<IReadOnlyDictionary<long, float>> ReadInt64Maps(Tensor value)
    {
        ReadOnlySpan<byte> b = Bytes(value);
        MapLayout l = PackedStrings.ParseMaps(b);
        if (l.StringKeys)
        {
            throw new ArgumentException("The maps have string keys; use ReadStringMaps.", nameof(value));
        }

        return Build(PackedStrings.ReadInt64Keys(b, l), PackedStrings.ReadValues(b, l), l.Rows);
    }

    /// <summary>
    /// Reads a sequence of maps from string keys to float32 values, one map per row (a classifier exported with string class labels and
    /// ZipMap). Every map has the same keys, in the order the model lists its classes.
    /// </summary>
    /// <param name="value">A sequence of maps with string keys.</param>
    /// <returns>One read-only dictionary per row; enumeration follows the model's class order.</returns>
    /// <exception cref="ArgumentException">The tensor is not a sequence of maps, or its keys are integers.</exception>
    /// <exception cref="FormatException">The bytes are cut short or inconsistent.</exception>
    public static IReadOnlyList<IReadOnlyDictionary<string, float>> ReadStringMaps(Tensor value)
    {
        ReadOnlySpan<byte> b = Bytes(value);
        MapLayout l = PackedStrings.ParseMaps(b);
        if (!l.StringKeys)
        {
            throw new ArgumentException("The maps have int64 keys; use ReadInt64Maps.", nameof(value));
        }

        return Build(PackedStrings.ReadStringKeys(b, l), PackedStrings.ReadValues(b, l), l.Rows);
    }

    private static ReadOnlySpan<byte> Bytes(Tensor value) =>
        value.IsEmpty || value.DType != DType.U8 || value.Rank != 1 ? throw new ArgumentException("The tensor is not a packed value.", nameof(value)) : value.Data<byte>();

    private static IReadOnlyDictionary<TKey, float>[] Build<TKey>(TKey[] keys, float[] values, int rows)
        where TKey : notnull
    {
        var index = new Dictionary<TKey, int>(keys.Length);
        for (int i = 0; i < keys.Length; i++)
        {
            index.TryAdd(keys[i], i);
        }

        var maps = new IReadOnlyDictionary<TKey, float>[rows];
        for (int r = 0; r < rows; r++)
        {
            maps[r] = new SharedKeyMap<TKey>(keys, index, values, r * keys.Length);
        }

        return maps;
    }
}

/// <summary>One row of a ZipMap result: the keys and the key-to-position table are shared by every row, the values are a slice.</summary>
internal sealed class SharedKeyMap<TKey> : IReadOnlyDictionary<TKey, float>
    where TKey : notnull
{
    private readonly TKey[] _keys;
    private readonly Dictionary<TKey, int> _index;
    private readonly float[] _values;
    private readonly int _offset;

    public SharedKeyMap(TKey[] keys, Dictionary<TKey, int> index, float[] values, int offset)
    {
        _keys = keys;
        _index = index;
        _values = values;
        _offset = offset;
    }

    public int Count => _keys.Length;

    public IEnumerable<TKey> Keys => _keys;

    public IEnumerable<float> Values
    {
        get
        {
            for (int i = 0; i < _keys.Length; i++)
            {
                yield return _values[_offset + i];
            }
        }
    }

    public float this[TKey key] => _index.TryGetValue(key, out int i) ? _values[_offset + i] : throw new KeyNotFoundException($"The map has no key '{key}'.");

    public bool ContainsKey(TKey key) => _index.ContainsKey(key);

    public bool TryGetValue(TKey key, out float value)
    {
        if (_index.TryGetValue(key, out int i))
        {
            value = _values[_offset + i];
            return true;
        }

        value = 0;
        return false;
    }

    public IEnumerator<KeyValuePair<TKey, float>> GetEnumerator()
    {
        for (int i = 0; i < _keys.Length; i++)
        {
            yield return new KeyValuePair<TKey, float>(_keys[i], _values[_offset + i]);
        }
    }

    IEnumerator IEnumerable.GetEnumerator() => GetEnumerator();
}
