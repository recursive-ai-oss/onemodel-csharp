using System;
using System.Collections.Generic;
using System.Collections.Immutable;
using System.IO;
using System.Linq;
using System.Threading;
using RecursiveAI.OneModel.Graph;
using RecursiveAI.OneModel.Tensors;

namespace RecursiveAI.OneModel;

/// <summary>
/// The one-line way to run a model: <c>using var m = Model.Load("model.onnx"); float[] v = m.Run(tokens);</c>.
/// </summary>
/// <remarks>
/// <para>A model's input and output names, layouts and shapes are worked out from the file; callers pass arrays or spans of values in
/// row-major order. Threading is chosen for you (one thread per core inside an operator) and results do not depend on it. The
/// <c>Run</c> methods are safe to call from any number of threads at once. For several inputs or outputs, named access, tensors,
/// exact mode or a thread limit, use <see cref="Session"/> (reachable through <see cref="Session"/>) with
/// <see cref="ModelOptions"/>.</para>
/// <para>The typed <c>Run</c> overloads need a model with exactly one output and one input that carries the values. A text encoder
/// with the usual three inputs also works: the values feed input 0 (the token ids), an input named <c>attention_mask</c> is filled
/// with ones (nothing is padding) and one named <c>token_type_ids</c> with zeros, both shaped like the ids. Any other extra input
/// makes the typed overloads fail; use <see cref="Session"/> with named tensors then.</para>
/// <para>Disposing the model more than once is harmless; running it afterwards throws <see cref="ObjectDisposedException"/>.</para>
/// </remarks>
public sealed class Model : IDisposable
{
    private const int StackDims = Shape.MaxRank;

    private Model(Session session)
    {
        Session = session;
    }

    /// <summary>The graph-layer session underneath, for anything the typed overloads do not cover.</summary>
    public Session Session { get; }

    /// <summary>Loads an ONNX model from a file, or a model saved in the OneModel format (see <see cref="Format.ModelFormat"/>); weights stored in ONNX external data files next to it are read too.</summary>
    /// <param name="path">The <c>.onnx</c> file.</param>
    /// <param name="options">Defaults to fast mode and one thread per core. Pass options for exact mode or a thread limit.</param>
    /// <param name="loadOptions">Limits for reading the file (size, nesting, memory mapping, external-data directory); pass tighter ones for files you do not trust. Defaults when null.</param>
    /// <param name="cancellationToken">Cancels loading.</param>
    /// <exception cref="IOException">The file is missing or cannot be read (<see cref="FileNotFoundException"/>, ...); <see cref="UnauthorizedAccessException"/> when access is denied. The library does not wrap these.</exception>
    /// <exception cref="Onnx.OnnxImportException">The file is not a valid ONNX model.</exception>
    /// <exception cref="Format.ModelFormatException">The file is in the OneModel format and is truncated, corrupt or unsupported.</exception>
    /// <exception cref="SessionException">The model uses an operator this library does not implement (the exception lists all of them), or exact mode was requested and an operator is not exact.</exception>
    /// <exception cref="OperationCanceledException">Cancelled.</exception>
    public static Model Load(string path, ModelOptions? options = null, ModelLoadOptions? loadOptions = null, CancellationToken cancellationToken = default) =>
        new(Session.Load(path, options, loadOptions, cancellationToken));

    /// <summary>
    /// Loads an ONNX model, or a model in the OneModel format (chosen by the first eight bytes), from a stream. Inputs exceeding
    /// <see cref="ModelLoadOptions.MaxModelBytes"/> are refused (up to eight discriminator bytes may be read first). External data requires <see cref="ModelLoadOptions.ExternalDataDirectory"/>.
    /// UnmanagedMemoryStream inputs exposing a pointer are viewed in place; keep their storage unchanged and the stream open while the model lives.
    /// Other streams are buffered. The stream is left open.
    /// </summary>
    /// <inheritdoc cref="Load(string, ModelOptions?, ModelLoadOptions?, CancellationToken)"/>
    public static Model Load(Stream stream, ModelOptions? options = null, ModelLoadOptions? loadOptions = null, CancellationToken cancellationToken = default) =>
        new(Session.Load(stream, options, loadOptions, cancellationToken));

    /// <summary>Loads caller-owned ONNX or OneModel bytes without copying the serialized file. Keep the bytes valid and unchanged while the model lives.
    /// Prepared tensor and packed weights are owned by the session, as with path loads.</summary>
    /// <param name="data">The complete model file.</param>
    /// <param name="options">Execution options; defaults when null.</param>
    /// <param name="loadOptions">Limits and optional external-data base directory; defaults when null.</param>
    /// <param name="cancellationToken">Checked while importing and preparing operators.</param>
    /// <returns>The runnable model.</returns>
    /// <exception cref="Onnx.OnnxImportException">The ONNX bytes are invalid or unsupported.</exception>
    /// <exception cref="Format.ModelFormatException">The OneModel bytes are invalid or unsupported.</exception>
    /// <exception cref="SessionException">The graph cannot be prepared.</exception>
    /// <exception cref="OperationCanceledException">Cancelled.</exception>
    public static Model Load(ReadOnlyMemory<byte> data, ModelOptions? options = null, ModelLoadOptions? loadOptions = null, CancellationToken cancellationToken = default) =>
        new(Session.Load(data, options, loadOptions, cancellationToken));

    /// <summary>Runs the model on float values. The input's shape comes from the model's declared shape (see <see cref="Run{TIn, TOut}(ReadOnlySpan{TIn}, ReadOnlySpan{int})"/>).</summary>
    /// <param name="input">The values in row-major order.</param>
    /// <returns>The output as a new array, in row-major order.</returns>
    /// <exception cref="SessionException">The model does not have exactly one input and one output of these types, the length does not fit the declared shape, or an operator cannot handle the shape.</exception>
    public float[] Run(float[] input) => Run<float, float>(input, default);

    /// <summary>Runs the model on int64 values (token ids, for example).</summary>
    /// <inheritdoc cref="Run(float[])"/>
    public float[] Run(long[] input) => Run<long, float>(input, default);

    /// <summary>Runs the model on int32 values.</summary>
    /// <inheritdoc cref="Run(float[])"/>
    public float[] Run(int[] input) => Run<int, float>(input, default);

    /// <summary>Runs the model on float values of an explicit shape.</summary>
    /// <param name="input">The values in row-major order.</param>
    /// <param name="shape">The input's shape, for example <c>[1, 3, 224, 224]</c>; its product must equal the input length.</param>
    /// <inheritdoc cref="Run(float[])"/>
    public float[] Run(float[] input, ReadOnlySpan<int> shape) => Run<float, float>(input, shape);

    /// <summary>Runs the model on int64 values of an explicit shape.</summary>
    /// <inheritdoc cref="Run(float[], ReadOnlySpan{int})"/>
    public float[] Run(long[] input, ReadOnlySpan<int> shape) => Run<long, float>(input, shape);

    /// <summary>Runs the model on int32 values of an explicit shape.</summary>
    /// <inheritdoc cref="Run(float[], ReadOnlySpan{int})"/>
    public float[] Run(int[] input, ReadOnlySpan<int> shape) => Run<int, float>(input, shape);

    /// <summary>
    /// Runs the model on values of any supported element type and returns the output as an array of any supported element type.
    /// </summary>
    /// <typeparam name="TIn">Must match the model input's element type.</typeparam>
    /// <typeparam name="TOut">Must match the model output's element type.</typeparam>
    /// <param name="input">The values in row-major order.</param>
    /// <param name="shape">The input's shape. Empty (the default) takes it from the model: a declared shape with at most one symbolic or
    /// unknown extent is completed from the input length (a batch size, say); a model that declares no shape takes a 1-D input.</param>
    /// <exception cref="SessionException">As <see cref="Run(float[])"/>; also if the shape is ambiguous and none was given.</exception>
    public TOut[] Run<TIn, TOut>(ReadOnlySpan<TIn> input, ReadOnlySpan<int> shape = default)
        where TIn : unmanaged
        where TOut : unmanaged => Run<TIn, TOut>(input, shape, out _);

    /// <summary>As <see cref="Run{TIn, TOut}(ReadOnlySpan{TIn}, ReadOnlySpan{int})"/>, also reporting the output's shape.</summary>
    /// <param name="input">The values in row-major order.</param>
    /// <param name="shape">The input's shape; empty takes it from the model.</param>
    /// <param name="outputShape">The shape of the returned values, for example <c>[1, 2, 4]</c>.</param>
    /// <exception cref="SessionException">As <see cref="Run(float[])"/>.</exception>
    public TOut[] Run<TIn, TOut>(ReadOnlySpan<TIn> input, ReadOnlySpan<int> shape, out Shape outputShape)
        where TIn : unmanaged
        where TOut : unmanaged => RunNamed<TIn, TOut>(input, shape, SingleOutput(), out outputShape);

    /// <summary>
    /// Runs a model that has several outputs and returns one of them, chosen by name. A tree classifier exported from scikit-learn or
    /// XGBoost has two: the predicted labels (int64) and the class probabilities (float32).
    /// </summary>
    /// <typeparam name="TIn">Must match the model input's element type.</typeparam>
    /// <typeparam name="TOut">Must match the chosen output's element type.</typeparam>
    /// <param name="input">The values in row-major order.</param>
    /// <param name="shape">The input's shape; empty takes it from the model as in <see cref="Run{TIn, TOut}(ReadOnlySpan{TIn}, ReadOnlySpan{int})"/>.</param>
    /// <param name="outputName">The name of the output to return; <see cref="Session.Outputs"/> lists them.</param>
    /// <exception cref="SessionException">As <see cref="Run(float[])"/>; also if the model has no output with that name or it holds another element type than <typeparamref name="TOut"/>.</exception>
    public TOut[] Run<TIn, TOut>(ReadOnlySpan<TIn> input, ReadOnlySpan<int> shape, string outputName)
        where TIn : unmanaged
        where TOut : unmanaged => RunNamed<TIn, TOut>(input, shape, outputName, out _);

    /// <summary>As <see cref="Run{TIn, TOut}(ReadOnlySpan{TIn}, ReadOnlySpan{int}, string)"/>, also reporting the output's shape.</summary>
    /// <param name="input">The values in row-major order.</param>
    /// <param name="shape">The input's shape; empty takes it from the model.</param>
    /// <param name="outputName">The name of the output to return.</param>
    /// <param name="outputShape">The shape of the returned values.</param>
    /// <exception cref="SessionException">As <see cref="Run{TIn, TOut}(ReadOnlySpan{TIn}, ReadOnlySpan{int}, string)"/>.</exception>
    public TOut[] Run<TIn, TOut>(ReadOnlySpan<TIn> input, ReadOnlySpan<int> shape, string outputName, out Shape outputShape)
        where TIn : unmanaged
        where TOut : unmanaged => RunNamed<TIn, TOut>(input, shape, outputName, out outputShape);

    /// <summary>
    /// Runs the model and returns one output that holds strings: a classifier's labels when it was exported with string class labels
    /// (scikit-learn does this when <c>y</c> holds strings).
    /// </summary>
    /// <typeparam name="TIn">Must match the model input's element type.</typeparam>
    /// <param name="input">The values in row-major order.</param>
    /// <param name="shape">The input's shape; empty takes it from the model as in <see cref="Run{TIn, TOut}(ReadOnlySpan{TIn}, ReadOnlySpan{int})"/>.</param>
    /// <param name="outputName">The name of the output to return; <see cref="Session.Outputs"/> lists them.</param>
    /// <returns>One string per element, row-major.</returns>
    /// <exception cref="SessionException">As <see cref="Run(float[])"/>; also if the model has no output with that name or it does not hold strings.</exception>
    public string[] RunStrings<TIn>(ReadOnlySpan<TIn> input, ReadOnlySpan<int> shape, string outputName)
        where TIn : unmanaged
    {
        using Tensor outT = RunOwned(input, shape, outputName, TensorInfoKind.StringTensor);
        return ModelValues.ReadStrings(outT);
    }

    /// <summary>
    /// Runs the model and returns one output that is a sequence of maps from integer class labels to probabilities: what a classifier
    /// exported with integer labels and <c>ZipMap</c> (the default of scikit-learn and LightGBM exports) produces.
    /// </summary>
    /// <typeparam name="TIn">Must match the model input's element type.</typeparam>
    /// <param name="input">The values in row-major order.</param>
    /// <param name="shape">The input's shape; empty takes it from the model.</param>
    /// <param name="outputName">The name of the output to return.</param>
    /// <returns>One read-only dictionary per row, keyed by class label in the model's class order.</returns>
    /// <exception cref="SessionException">As <see cref="RunStrings{TIn}"/>; also if the maps are keyed by strings.</exception>
    public IReadOnlyList<IReadOnlyDictionary<long, float>> RunInt64Maps<TIn>(ReadOnlySpan<TIn> input, ReadOnlySpan<int> shape, string outputName)
        where TIn : unmanaged
    {
        using Tensor outT = RunOwned(input, shape, outputName, TensorInfoKind.SequenceOfMaps);
        try
        {
            return ModelValues.ReadInt64Maps(outT);
        }
        catch (ArgumentException e)
        {
            throw new SessionException(SessionErrorKind.InvalidInput, $"Output '{outputName}': {e.Message}");
        }
    }

    /// <summary>
    /// As <see cref="RunInt64Maps{TIn}"/> for a classifier exported with string class labels: one dictionary per row keyed by the label.
    /// </summary>
    /// <typeparam name="TIn">Must match the model input's element type.</typeparam>
    /// <param name="input">The values in row-major order.</param>
    /// <param name="shape">The input's shape; empty takes it from the model.</param>
    /// <param name="outputName">The name of the output to return.</param>
    /// <returns>One read-only dictionary per row, keyed by class label in the model's class order.</returns>
    /// <exception cref="SessionException">As <see cref="RunStrings{TIn}"/>; also if the maps are keyed by integers.</exception>
    public IReadOnlyList<IReadOnlyDictionary<string, float>> RunStringMaps<TIn>(ReadOnlySpan<TIn> input, ReadOnlySpan<int> shape, string outputName)
        where TIn : unmanaged
    {
        using Tensor outT = RunOwned(input, shape, outputName, TensorInfoKind.SequenceOfMaps);
        try
        {
            return ModelValues.ReadStringMaps(outT);
        }
        catch (ArgumentException e)
        {
            throw new SessionException(SessionErrorKind.InvalidInput, $"Output '{outputName}': {e.Message}");
        }
    }

    private TOut[] RunNamed<TIn, TOut>(ReadOnlySpan<TIn> input, ReadOnlySpan<int> shape, string outName, out Shape outputShape)
        where TIn : unmanaged
        where TOut : unmanaged
    {
        using Tensor outT = RunOwned(input, shape, outName, TensorInfoKind.Tensor);
        if (outT.DType != DTypes.Of<TOut>())
        {
            throw new SessionException(SessionErrorKind.InvalidInput, $"Output '{outName}' holds {outT.DType}, not {DTypes.Of<TOut>()}.");
        }

        outputShape = outT.Shape;
        return outT.ToArray<TOut>();
    }

    // Runs the model for one named output of the given kind and returns it, owned by the caller.
    private Tensor RunOwned<TIn>(ReadOnlySpan<TIn> input, ReadOnlySpan<int> shape, string outName, TensorInfoKind wanted)
        where TIn : unmanaged
    {
        int primary = PrimaryInput();
        TensorInfo? found = null;
        foreach (TensorInfo o in Session.Outputs)
        {
            if (o.Name == outName)
            {
                found = o;
            }
        }

        if (found is null)
        {
            string names = string.Join(", ", Session.Outputs.Select(o => "'" + o.Name + "'"));
            throw new SessionException(SessionErrorKind.InvalidInput, $"The model has no output named '{outName}'; its outputs are {names}.");
        }

        if (found.Kind != wanted)
        {
            string how = found.Kind switch
            {
                TensorInfoKind.StringTensor => "RunStrings",
                TensorInfoKind.SequenceOfMaps => "RunInt64Maps or RunStringMaps",
                _ => "Model.Session.Run and PackedValue",
            };
            throw new SessionException(SessionErrorKind.InvalidInput, $"Output '{outName}' is {(found.Kind == TensorInfoKind.Tensor ? "a tensor" : found.Kind.ToString())}; read it with {(found.Kind == TensorInfoKind.Tensor ? "Run<TIn, TOut>" : how)}.");
        }

        Span<int> resolved = stackalloc int[StackDims];
        Shape s = ResolveShape(primary, input.Length, shape, resolved);
        using Tensor inT = Tensor.FromSpan(input, s);
        ImmutableArray<TensorInfo> all = Session.Inputs;
        string[] inNames = new string[all.Length];
        Tensor[] ins = new Tensor[all.Length];
        try
        {
            for (int i = 0; i < all.Length; i++)
            {
                inNames[i] = all[i].Name;
                ins[i] = i == primary ? inT : AuxiliaryInput(all[i], s);
            }

            Span<string> outNames = [outName];
            Span<Tensor> outs = [default];
            Session.Run(inNames, ins, outNames, outs);
            return outs[0];
        }
        finally
        {
            for (int i = 0; i < ins.Length; i++)
            {
                if (i != primary && !ins[i].IsEmpty)
                {
                    ins[i].Dispose();
                }
            }
        }
    }

    /// <summary>
    /// Runs the model and writes the output into a caller-provided buffer. Allocates nothing once the model has run once with this shape.
    /// </summary>
    /// <param name="input">The values in row-major order.</param>
    /// <param name="shape">The input's shape; empty takes it from the model as in <see cref="Run{TIn, TOut}(ReadOnlySpan{TIn}, ReadOnlySpan{int})"/>.</param>
    /// <param name="output">Receives the output in row-major order.</param>
    /// <returns>The number of values written.</returns>
    /// <exception cref="SessionException">As <see cref="Run(float[])"/>; also if <paramref name="output"/> is too short (the message gives the length needed).</exception>
    public int Run<TIn, TOut>(ReadOnlySpan<TIn> input, ReadOnlySpan<int> shape, Span<TOut> output)
        where TIn : unmanaged
        where TOut : unmanaged
    {
        if (Session.Inputs.Length != 1)
        {
            throw new SessionException(SessionErrorKind.InvalidInput,
                $"This model has {Session.Inputs.Length} inputs; the span-output overload needs exactly one. Use the array overloads or Model.Session.Run with named tensors.");
        }

        string inName = Session.Inputs[0].Name, outName = SingleOutput();
        Span<int> resolved = stackalloc int[StackDims];
        Shape s = ResolveShape(0, input.Length, shape, resolved);
        return Session.Run(inName, input, s.Dimensions, outName, output).Length;
    }

    /// <summary>Runs the model on float values and writes the float output into <paramref name="output"/>; the shape comes from the model.</summary>
    /// <returns>The number of values written.</returns>
    /// <inheritdoc cref="Run{TIn, TOut}(ReadOnlySpan{TIn}, ReadOnlySpan{int}, Span{TOut})"/>
    public int Run(ReadOnlySpan<float> input, Span<float> output) => Run<float, float>(input, default, output);

    /// <summary>
    /// Checks that the model can be run from one array of values. A model with several inputs (a text encoder's ids, mask and segment
    /// ids) still works when every input after the first is a mask or segment-id input that can be filled from the ids' shape:
    /// <c>attention_mask</c> is all ones (nothing is padding) and <c>token_type_ids</c> is all zeros. The values feed input 0.
    /// </summary>
    private int PrimaryInput()
    {
        ImmutableArray<TensorInfo> ins = Session.Inputs;
        for (int i = 1; i < ins.Length; i++)
        {
            if (AuxiliaryKind(ins[i]) == 0)
            {
                throw new SessionException(SessionErrorKind.InvalidInput,
                    $"This model has {ins.Length} inputs and '{ins[i].Name}' cannot be filled in for you; the typed Run overloads need one input (or token ids plus attention_mask and token_type_ids). Use Model.Session.Run with named tensors.");
            }
        }

        return 0;
    }

    // 1 = ones (attention mask), 2 = zeros (segment ids), 0 = not an auxiliary input.
    private static int AuxiliaryKind(TensorInfo i)
    {
        if (i.DType is not (DType.I64 or DType.I32))
        {
            return 0;
        }

        if (i.Name.Contains("attention_mask", StringComparison.Ordinal))
        {
            return 1;
        }

        return i.Name.Contains("token_type_ids", StringComparison.Ordinal) ? 2 : 0;
    }

    private static Tensor AuxiliaryInput(TensorInfo info, Shape like)
    {
        Tensor t = Tensor.Create(info.DType, like, zero: true);
        if (AuxiliaryKind(info) == 1)
        {
            if (info.DType == DType.I64)
            {
                t.MutableData<long>().Fill(1);
            }
            else
            {
                t.MutableData<int>().Fill(1);
            }
        }

        return t;
    }

    private string SingleOutput() =>
        Session.Outputs.Length == 1
            ? Session.Outputs[0].Name
            : throw new SessionException(SessionErrorKind.InvalidInput,
                $"This model has {Session.Outputs.Length} outputs; the typed Run overloads need exactly one. Use Model.Session.Run with named tensors.");

    private Shape ResolveShape(int inputIndex, int length, ReadOnlySpan<int> given, Span<int> scratch)
    {
        TensorInfo info = Session.Inputs[inputIndex];
        if (!given.IsEmpty)
        {
            return CreateShape(given, info);
        }

        if (!info.HasShape)
        {
            scratch[0] = length;
            return Shape.Create(scratch.Slice(0, 1));
        }

        if (info.Dims.Length > scratch.Length)
        {
            throw new SessionException(SessionErrorKind.Unsupported, $"Input '{info.Name}' has {info.Dims.Length} dimensions; the limit is {Shape.MaxRank}.");
        }

        long known = 1;
        int unknown = -1, unknownCount = 0;
        for (int i = 0; i < info.Dims.Length; i++)
        {
            if (info.Dims[i].IsFixed)
            {
                scratch[i] = checked((int)info.Dims[i].Value);
                known *= scratch[i];
            }
            else
            {
                unknown = i;
                unknownCount++;
            }
        }

        // Token ids are [batch, sequence]: with both open and no shape given, the values are one sequence.
        if (unknownCount == 2 && unknown > 0 && !info.Dims[0].IsFixed && info.Dims.Length == 2 && info.DType is DType.I64 or DType.I32)
        {
            scratch[0] = 1;
            unknownCount = 1;
        }

        if (unknownCount > 1)
        {
            throw new SessionException(SessionErrorKind.InvalidInput,
                $"Input '{info.Name}' is declared [{string.Join(", ", info.Dims)}], which leaves {unknownCount} extents open; pass the shape: Run(values, [..]).");
        }

        if (unknownCount == 1)
        {
            if (known == 0 || length % known != 0)
            {
                throw new SessionException(SessionErrorKind.InvalidInput,
                    $"Input '{info.Name}' is declared [{string.Join(", ", info.Dims)}] but {length} values do not divide into whole rows of {known}.");
            }

            scratch[unknown] = checked((int)(length / known));
        }
        else if (known != length)
        {
            throw new SessionException(SessionErrorKind.InvalidInput,
                $"Input '{info.Name}' is declared [{string.Join(", ", info.Dims)}] ({known} values) but {length} were supplied.");
        }

        return Shape.Create(scratch.Slice(0, info.Dims.Length));
    }

    private static Shape CreateShape(ReadOnlySpan<int> dims, TensorInfo info)
    {
        try
        {
            return Shape.Create(dims);
        }
        catch (TensorShapeException e)
        {
            throw new SessionException(SessionErrorKind.InvalidInput, $"Input '{info.Name}': {e.Message}");
        }
    }

    /// <summary>
    /// Runs a model that has several inputs, possibly of mixed kinds (numbers, integers, strings): the route for a scikit-learn
    /// <c>ColumnTransformer</c> pipeline exported with one input per column group. The outputs are read by name from the result.
    /// </summary>
    /// <param name="inputs">Every model input by name; see <see cref="ModelInputs"/>. Read, not kept.</param>
    /// <param name="outputNames">The outputs wanted; null (the default) asks for all of them in graph order.</param>
    /// <returns>The outputs, owned by the returned object; dispose it when the values have been read.</returns>
    /// <exception cref="SessionException">An input is missing, unknown, of the wrong type or shape (<see cref="SessionErrorKind.InvalidInput"/>), or an operator cannot handle these shapes.</exception>
    /// <exception cref="ArgumentNullException"><paramref name="inputs"/> is null.</exception>
    /// <exception cref="ObjectDisposedException">The model was disposed.</exception>
    public ModelOutputs Run(ModelInputs inputs, IReadOnlyList<string>? outputNames = null)
    {
        ArgumentNullException.ThrowIfNull(inputs);
        var created = new List<Tensor>();
        try
        {
            Dictionary<string, Tensor> named = inputs.Build(Session.Inputs, created);
            return new ModelOutputs(Session.Run(named, outputNames));
        }
        finally
        {
            foreach (Tensor t in created)
            {
                t.Dispose();
            }
        }
    }

    /// <summary>
    /// Runs a model whose one input is a map (scikit-learn's <c>DictVectorizer</c> exports one) and returns its one output.
    /// </summary>
    /// <typeparam name="TKey"><see cref="string"/> or <see cref="long"/>, the map's key type.</typeparam>
    /// <typeparam name="TValue"><see cref="float"/>, <see cref="double"/>, <see cref="long"/> or <see cref="string"/>, the map's value type as the model declares it.</typeparam>
    /// <typeparam name="TOut">Must match the model output's element type.</typeparam>
    /// <param name="map">The key-value pairs.</param>
    /// <param name="outputShape">The shape of the returned values.</param>
    /// <returns>The output's values in row-major order.</returns>
    /// <exception cref="SessionException">The model does not have exactly one input and one output, its input is not a map, the map's types differ from the input's, or the output holds another element type than <typeparamref name="TOut"/>.</exception>
    /// <exception cref="ArgumentException">A key or value type is not supported.</exception>
    public TOut[] RunMap<TKey, TValue, TOut>(IEnumerable<KeyValuePair<TKey, TValue>> map, out Shape outputShape)
        where TKey : notnull
        where TOut : unmanaged
    {
        if (Session.Inputs.Length != 1 || Session.Inputs[0].Kind != TensorInfoKind.Map)
        {
            throw new SessionException(SessionErrorKind.InvalidInput,
                $"RunMap needs a model with one input that is a map; this model's inputs are {string.Join(", ", Session.Inputs.Select(i => i.ToString()))}.");
        }

        string outName = SingleOutput();
        using Tensor input = ModelValues.Map(map);
        using SessionOutputs outs = Session.Run(new Dictionary<string, Tensor> { [Session.Inputs[0].Name] = input }, [outName]);
        Tensor o = outs[outName];
        if (o.DType != DTypes.Of<TOut>() || Session.Outputs[0].Kind != TensorInfoKind.Tensor)
        {
            throw new SessionException(SessionErrorKind.InvalidInput, $"Output '{outName}' holds {o.DType}, not {DTypes.Of<TOut>()}.");
        }

        outputShape = o.Shape;
        return o.ToArray<TOut>();
    }

    /// <summary>As <see cref="RunMap{TKey, TValue, TOut}(IEnumerable{KeyValuePair{TKey, TValue}}, out Shape)"/> without the shape.</summary>
    /// <typeparam name="TKey"><see cref="string"/> or <see cref="long"/>.</typeparam>
    /// <typeparam name="TValue">The map's value type.</typeparam>
    /// <typeparam name="TOut">The output's element type.</typeparam>
    /// <param name="map">The key-value pairs.</param>
    /// <returns>The output's values in row-major order.</returns>
    /// <exception cref="SessionException">As for the overload with the shape.</exception>
    public TOut[] RunMap<TKey, TValue, TOut>(IEnumerable<KeyValuePair<TKey, TValue>> map)
        where TKey : notnull
        where TOut : unmanaged => RunMap<TKey, TValue, TOut>(map, out _);

    /// <summary>Releases the model's weights once every run in progress has finished.</summary>
    public void Dispose() => Session.Dispose();
}
