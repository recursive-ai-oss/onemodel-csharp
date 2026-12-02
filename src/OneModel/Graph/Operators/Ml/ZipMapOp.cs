using System;
using System.Buffers.Binary;
using RecursiveAI.OneModel.Graph.Runtime;
using RecursiveAI.OneModel.Tensors;

namespace RecursiveAI.OneModel.Graph.Operators.Ml;

// ai.onnx.ml.ZipMap (opset 1): turns a float32 [N, C] score tensor into a sequence of N maps from the C class labels (int64 or
// string, one attribute or the other) to the row's scores. Every map has the same keys in the same order, so the result is held as
// one packed value: the keys once, then the N x C scores (see PackedValue). It moves bits and does no arithmetic, so it is exact.

internal sealed class ZipMapKernel : OpKernel
{
    private readonly long[]? _intLabels;
    private readonly ReadOnlyMemory<byte>[]? _stringLabels;
    private readonly int _keys;
    private readonly long _keyBytes;

    public ZipMapKernel(NodeInfo node)
    {
        IrAttr? ints = node.Find("classlabels_int64s"), strings = node.Find("classlabels_strings");
        if ((ints is null) == (strings is null))
        {
            throw node.Error(ints is null
                ? "one of 'classlabels_int64s' and 'classlabels_strings' is required"
                : "both 'classlabels_int64s' and 'classlabels_strings' are present; a ZipMap has one kind of key");
        }

        if (ints is not null)
        {
            if (ints.Type != IrAttributeType.Wholes)
            {
                throw node.Error($"attribute 'classlabels_int64s' is {ints.Type}, expected a list of integers");
            }

            _intLabels = ints.Wholes.AsSpan().ToArray();
            _keys = _intLabels.Length;
            _keyBytes = 8L * _keys;
        }
        else
        {
            if (strings!.Type != IrAttributeType.Texts)
            {
                throw node.Error($"attribute 'classlabels_strings' is {strings.Type}, expected a list of strings");
            }

            _stringLabels = strings.Texts.AsSpan().ToArray();
            _keys = _stringLabels.Length;
            _keyBytes = 4L * _keys;
            foreach (ReadOnlyMemory<byte> s in _stringLabels)
            {
                _keyBytes += s.Length;
            }
        }

        if (_keys == 0 || _keys > TreeEnsembleModel.MaxTargets)
        {
            throw node.Error($"the class labels have {_keys} entries; a ZipMap needs between 1 and {TreeEnsembleModel.MaxTargets}");
        }
    }

    public override bool SupportsExact => true;

    public override bool OutputIsText(int output) => output == 0;

    public override void Infer(InferContext ctx)
    {
        if (!ctx.HasInput(0))
        {
            throw ctx.Fail("expects one input of class scores");
        }

        if (ctx.InputType(0) != DType.F32)
        {
            throw ctx.Unsupported($"the input is {ctx.InputType(0)}; ZipMap takes float32 scores");
        }

        Shape s = ctx.InputShape(0);
        if (s.Rank != 2)
        {
            throw ctx.Fail($"the input {s} must be 2-D [N, C]");
        }

        if (s[1] != _keys)
        {
            throw ctx.Fail($"the node lists {_keys} class labels but the input {s} has {s[1]} columns");
        }

        ctx.SetOutput(0, DType.U8, Shape.Create(PackedStrings.MapSequenceSize(s[0], _keys, _keyBytes)));
    }

    public override void Run(in OpRun run)
    {
        Tensor x = run.Inputs[0];
        int rows = x.Shape[0];
        Span<byte> b = run.Outputs[0].MutableData<byte>();
        bool strings = _stringLabels is not null;
        MapLayout l = PackedStrings.WriteMapHeader(b, strings, rows, _keys, strings ? checked((int)(_keyBytes - (4L * _keys))) : 0);
        if (strings)
        {
            int at = l.KeyDataAt;
            for (int i = 0; i < _keys; i++)
            {
                ReadOnlyMemory<byte> k = _stringLabels![i];
                BinaryPrimitives.WriteInt32LittleEndian(b.Slice(l.KeysAt + (4 * i)), k.Length);
                k.Span.CopyTo(b.Slice(at));
                at += k.Length;
            }
        }
        else
        {
            for (int i = 0; i < _keys; i++)
            {
                BinaryPrimitives.WriteInt64LittleEndian(b.Slice(l.KeysAt + (8 * i)), _intLabels![i]);
            }
        }

        ReadOnlySpan<float> scores = x.Data<float>();
        int v = l.ValuesAt;
        for (int i = 0; i < scores.Length; i++)
        {
            BinaryPrimitives.WriteSingleLittleEndian(b.Slice(v + (4 * i)), scores[i]);
        }
    }
}
