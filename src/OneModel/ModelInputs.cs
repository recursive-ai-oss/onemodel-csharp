using System;
using System.Collections.Generic;
using System.Collections.Immutable;
using RecursiveAI.OneModel.Graph;
using RecursiveAI.OneModel.Tensors;

namespace RecursiveAI.OneModel;

/// <summary>
/// The named inputs of a model that takes several, of mixed kinds: numbers, integers, booleans and strings. A scikit-learn
/// <c>ColumnTransformer</c> exported with skl2onnx is the usual case, one input per column group.
/// </summary>
/// <remarks>
/// <para>Add each input by name with its values in row-major order, then pass the object to <see cref="Model.Run(ModelInputs, IReadOnlyList{string}?)"/>.
/// Values are copied when added, so the arrays can be reused at once. Where no shape is given it is worked out from the model's
/// declaration, exactly as for <see cref="Model.Run(float[])"/>: a model input declared <c>[N, 1]</c> takes <c>N</c> values.</para>
/// <para>The object owns the copies: dispose it (<c>using</c>) when the run is over. It is not safe to share between threads.</para>
/// </remarks>
public sealed class ModelInputs : IDisposable
{
    private readonly List<(string Name, Tensor Values, string[]? Strings, int[] Shape)> _items = [];

    /// <summary>The number of inputs added.</summary>
    public int Count => _items.Count;

    /// <summary>Adds a numeric or boolean input.</summary>
    /// <typeparam name="T">The input's element type: <see cref="float"/>, <see cref="double"/>, <see cref="int"/>, <see cref="long"/>, <see cref="bool"/>, ...</typeparam>
    /// <param name="name">The input's name in the model.</param>
    /// <param name="values">The values, row-major.</param>
    /// <param name="shape">The shape; empty takes it from the model.</param>
    /// <returns>This object, for chaining.</returns>
    /// <exception cref="ArgumentException">The name was already added, or <typeparamref name="T"/> is not a tensor element type.</exception>
    /// <exception cref="ArgumentNullException"><paramref name="name"/> is null.</exception>
    public ModelInputs Add<T>(string name, ReadOnlySpan<T> values, ReadOnlySpan<int> shape = default)
        where T : unmanaged
    {
        CheckName(name);
        Tensor t = Tensor.FromSpan(values, Shape.Create(values.Length));
        _items.Add((name, t, null, shape.ToArray()));
        return this;
    }

    /// <summary>Adds a string input (one string per element).</summary>
    /// <param name="name">The input's name in the model.</param>
    /// <param name="values">The strings, row-major; none may be null.</param>
    /// <param name="shape">The shape; empty takes it from the model's declaration, or <c>[N]</c> if it declares none.</param>
    /// <returns>This object, for chaining.</returns>
    /// <exception cref="ArgumentException">The name was already added or a string is null.</exception>
    /// <exception cref="ArgumentNullException"><paramref name="name"/> is null.</exception>
    public ModelInputs Add(string name, ReadOnlySpan<string> values, ReadOnlySpan<int> shape = default)
    {
        CheckName(name);
        foreach (string s in values)
        {
            ArgumentNullException.ThrowIfNull(s, nameof(values));
        }

        _items.Add((name, default, values.ToArray(), shape.ToArray()));
        return this;
    }

    private void CheckName(string name)
    {
        ArgumentNullException.ThrowIfNull(name);
        foreach (var item in _items)
        {
            if (item.Name == name)
            {
                throw new ArgumentException($"The input '{name}' was already added.", nameof(name));
            }
        }
    }

    /// <summary>Builds the tensors for one run, shaped from the model's declarations; the caller disposes them.</summary>
    internal Dictionary<string, Tensor> Build(ImmutableArray<TensorInfo> declared, List<Tensor> created)
    {
        var result = new Dictionary<string, Tensor>(_items.Count, StringComparer.Ordinal);
        {
            foreach ((string name, Tensor values, string[]? strings, int[] given) in _items)
            {
                TensorInfo? info = null;
                foreach (TensorInfo d in declared)
                {
                    if (d.Name == name)
                    {
                        info = d;
                    }
                }

                if (info is null)
                {
                    string names = string.Join(", ", System.Linq.Enumerable.Select(declared, d => "'" + d.Name + "'"));
                    throw new SessionException(SessionErrorKind.InvalidInput, $"The model has no input named '{name}'; its inputs are {names}.");
                }

                int length = strings?.Length ?? values.Shape.Length;
                Shape shape = Resolve(info, length, given);
                if (strings is not null)
                {
                    Tensor packed = ModelValues.Strings(strings, shape.Dimensions);
                    created.Add(packed);
                    result[name] = packed;
                }
                else
                {
                    result[name] = values.Reshape(shape);
                }
            }

            return result;
        }
    }

    // Same rule as the single-input overloads: the declared extents give the shape, with one open extent taking what is left.
    private static Shape Resolve(TensorInfo info, int length, int[] given)
    {
        if (given.Length > 0)
        {
            return Shape.Create(given);
        }

        bool isString = info.Kind == TensorInfoKind.StringTensor;
        bool has = isString ? info.HasStringShape : info.HasShape;
        ImmutableArray<IrDim> dims = isString ? info.StringDims : info.Dims;
        if (!has)
        {
            return Shape.Create(length);
        }

        if (dims.Length > Shape.MaxRank)
        {
            throw new SessionException(SessionErrorKind.Unsupported, $"Input '{info.Name}' has {dims.Length} dimensions; the limit is {Shape.MaxRank}.");
        }

        var d = new int[dims.Length];
        long known = 1;
        int open = 0, openAt = -1;
        for (int i = 0; i < dims.Length; i++)
        {
            if (dims[i].IsFixed)
            {
                d[i] = checked((int)dims[i].Value);
                known *= d[i];
            }
            else
            {
                open++;
                openAt = i;
            }
        }

        if (open > 1)
        {
            throw new SessionException(SessionErrorKind.InvalidInput,
                $"Input '{info.Name}' is declared [{string.Join(", ", dims)}], which leaves {open} extents open; pass the shape to Add.");
        }

        if (open == 1)
        {
            if (known == 0 || length % known != 0)
            {
                throw new SessionException(SessionErrorKind.InvalidInput,
                    $"Input '{info.Name}' is declared [{string.Join(", ", dims)}] and cannot take {length} values.");
            }

            d[openAt] = checked((int)(length / known));
        }
        else if (known != length)
        {
            throw new SessionException(SessionErrorKind.InvalidInput,
                $"Input '{info.Name}' is declared [{string.Join(", ", dims)}] ({known} values) but {length} were given.");
        }

        return Shape.Create(d);
    }

    /// <summary>Releases the copies of the numeric inputs. Safe to call more than once.</summary>
    public void Dispose()
    {
        foreach (var item in _items)
        {
            if (item.Strings is null && !item.Values.IsEmpty)
            {
                item.Values.Dispose();
            }
        }

        _items.Clear();
    }
}

/// <summary>
/// The outputs of <see cref="Model.Run(ModelInputs, IReadOnlyList{string}?)"/>, read by name as arrays, strings or maps. Owns the output
/// storage: dispose it when the values have been read.
/// </summary>
public sealed class ModelOutputs : IDisposable
{
    private readonly SessionOutputs _outputs;

    internal ModelOutputs(SessionOutputs outputs) => _outputs = outputs;

    /// <summary>The names of the outputs, in the order they were asked for.</summary>
    public IReadOnlyList<string> Names => _outputs.Names;

    /// <summary>The output tensor with a name (a handle to storage this object owns; see <see cref="SessionOutputs"/>).</summary>
    /// <exception cref="KeyNotFoundException">No output has that name.</exception>
    public Tensor this[string name] => _outputs[name];

    /// <summary>The shape of a numeric output, or of the strings of a string output.</summary>
    /// <exception cref="KeyNotFoundException">No output has that name.</exception>
    /// <exception cref="SessionException">The output is a sequence of maps, which has no shape.</exception>
    public Shape ShapeOf(string name)
    {
        Tensor t = _outputs[name];
        if (ModelValues.IsStrings(t))
        {
            ModelValues.ReadStrings(t, out Shape s);
            return s;
        }

        if (PackedValue.IsPacked(t))
        {
            throw new SessionException(SessionErrorKind.InvalidInput, $"Output '{name}' is a sequence or map and has no shape.");
        }

        return t.Shape;
    }

    /// <summary>The values of a numeric output as an array of <typeparamref name="T"/> (which must be the output's element type), row-major.</summary>
    /// <exception cref="KeyNotFoundException">No output has that name.</exception>
    /// <exception cref="SessionException">The output is not a numeric tensor of that type.</exception>
    public T[] Values<T>(string name)
        where T : unmanaged
    {
        Tensor t = _outputs[name];
        if (PackedValue.IsPacked(t))
        {
            throw new SessionException(SessionErrorKind.InvalidInput, $"Output '{name}' holds strings, maps or a sequence; read it with Strings, Int64Maps or StringMaps.");
        }

        try
        {
            return t.ToArray<T>();
        }
        catch (ArgumentException e)
        {
            throw new SessionException(SessionErrorKind.InvalidInput, $"Output '{name}' is {t.DType}, not {typeof(T).Name}: {e.Message}");
        }
    }

    /// <summary>A float32 output as an array.</summary>
    /// <exception cref="SessionException">The output is not float32.</exception>
    public float[] Floats(string name) => Values<float>(name);

    /// <summary>An int64 output as an array (a classifier's integer labels, for one).</summary>
    /// <exception cref="SessionException">The output is not int64.</exception>
    public long[] Int64s(string name) => Values<long>(name);

    /// <summary>A string output (a classifier's labels when it was trained on strings) as an array of strings, row-major.</summary>
    /// <exception cref="SessionException">The output is not a string tensor.</exception>
    public string[] Strings(string name)
    {
        Tensor t = _outputs[name];
        if (!ModelValues.IsStrings(t))
        {
            throw new SessionException(SessionErrorKind.InvalidInput, $"Output '{name}' is not a string tensor.");
        }

        return ModelValues.ReadStrings(t);
    }

    /// <summary>A sequence of maps from integer class labels to probabilities (a classifier's ZipMap output), one per row.</summary>
    /// <exception cref="SessionException">The output is not a sequence of int64-keyed maps.</exception>
    public IReadOnlyList<IReadOnlyDictionary<long, float>> Int64Maps(string name)
    {
        try
        {
            return ModelValues.ReadInt64Maps(_outputs[name]);
        }
        catch (ArgumentException e)
        {
            throw new SessionException(SessionErrorKind.InvalidInput, $"Output '{name}': {e.Message}");
        }
    }

    /// <summary>A sequence of maps from string class labels to probabilities, one per row.</summary>
    /// <exception cref="SessionException">The output is not a sequence of string-keyed maps.</exception>
    public IReadOnlyList<IReadOnlyDictionary<string, float>> StringMaps(string name)
    {
        try
        {
            return ModelValues.ReadStringMaps(_outputs[name]);
        }
        catch (ArgumentException e)
        {
            throw new SessionException(SessionErrorKind.InvalidInput, $"Output '{name}': {e.Message}");
        }
    }

    /// <summary>Releases the output storage. Safe to call more than once.</summary>
    public void Dispose() => _outputs.Dispose();
}
