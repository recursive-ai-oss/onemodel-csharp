using System;
using RecursiveAI.OneModel.Graph.Runtime;
using RecursiveAI.OneModel.Tensors;

namespace RecursiveAI.OneModel.Graph.Operators.Text;

/// <summary>What a text operator does with the strings it receives.</summary>
internal enum TextRole
{
    /// <summary>The operator only moves, selects or copies elements (Reshape, Gather, Concat, Where, ...): its outputs are strings.</summary>
    Move,

    /// <summary>The operator compares or measures elements (Equal, Shape, Size): its outputs are numbers or booleans.</summary>
    Compare,
}

/// <summary>
/// Runs an operator that treats its data elements as opaque (Reshape, Concat, Gather, Slice, Where, Equal, ...) on string tensors.
/// </summary>
/// <remarks>
/// The strings of every text input are numbered, and the operator's own kernel runs on int32 tensors of those numbers in place of the
/// strings: whatever elements it moves, repeats, selects or compares, it does so by number, and the result is mapped back. For
/// <see cref="TextRole.Move"/> the number is the string's position (an output element is then a copy of the string it names); for
/// <see cref="TextRole.Compare"/> equal strings get equal numbers, so Equal means byte-for-byte equality. Nothing about the operator
/// is written twice, so broadcasting, negative axes, steps and error messages are exactly the numeric kernel's.
/// </remarks>
internal sealed class TextMoveKernel : OpKernel
{
    private readonly OpKernel _inner;
    private readonly NodeInfo _info;
    private readonly bool[] _text;
    private readonly TextRole _role;

    public TextMoveKernel(OpKernel inner, NodeInfo info, bool[] textInputs, TextRole role)
    {
        _inner = inner;
        _info = info;
        _text = textInputs;
        _role = role;
    }

    public override bool SupportsExact => true;

    public override bool OutputsDataDependent => true;

    public override bool AcceptsText => true;

    public override bool OutputIsText(int output) => _role == TextRole.Move;

    public override void Infer(InferContext ctx) =>
        throw new InvalidOperationException("A text operator is shaped at run time.");

    public override void Run(in OpRun run)
    {
        int n = run.Inputs.Length;
        var ins = new Tensor[n];
        var bufs = new StringBuffer?[n];
        var shapes = new Shape[n];
        var bases = new int[n];
        var all = new StringBuffer();
        for (int i = 0; i < n; i++)
        {
            Tensor x = run.Inputs[i];
            if (x.IsEmpty)
            {
                continue;
            }

            if (i < _text.Length && _text[i])
            {
                StringBuffer b = StringBuffer.Read(x, out shapes[i]);
                bufs[i] = b;
                bases[i] = all.Count;
                for (int j = 0; j < b.Count; j++)
                {
                    all.Add(b[j]);
                }
            }
            else
            {
                ins[i] = x;
            }
        }

        int[]? ids = _role == TextRole.Compare ? all.Canonical() : null;
        for (int i = 0; i < n; i++)
        {
            if (bufs[i] is not { } b)
            {
                continue;
            }

            Tensor t = run.Scratch(DType.I32, shapes[i]);
            Span<int> d = t.MutableData<int>();
            for (int j = 0; j < d.Length; j++)
            {
                d[j] = ids is null ? bases[i] + j : ids[bases[i] + j];
            }

            ins[i] = t;
        }

        int nOut = run.Outputs.Length;
        var outs = new Tensor[nOut];
        var ictx = new InferContext();
        if (!_inner.OutputsDataDependent)
        {
            ictx.Begin(_info, n, nOut);
            for (int i = 0; i < n; i++)
            {
                if (!ins[i].IsEmpty)
                {
                    ictx.SetInput(i, ins[i].DType, ins[i].Shape, ins[i]);
                }
            }

            try
            {
                _inner.Infer(ictx);
            }
            catch (Exception e) when (e is ArgumentException or InvalidOperationException)
            {
                throw new SessionException(SessionErrorKind.InvalidModel, $"{_info.Describe()}: {e.Message}", _info.Name, default, e);
            }

            for (int o = 0; o < nOut; o++)
            {
                if (!ictx.OutputIsSet(o))
                {
                    continue;
                }

                Tensor c = ictx.OutputConstant(o);
                if (!c.IsEmpty)
                {
                    // Shape and Size know their result without running.
                    Tensor copy = run.AllocateOutput(o, c.DType, c.Shape);
                    copy.CopyFrom(c);
                    if (ictx.OutputConstantOwned(o))
                    {
                        c.Dispose();
                    }
                }
                else if (_inner.ViewOfInput >= 0 && o == 0)
                {
                    outs[o] = ins[_inner.ViewOfInput].Reshape(ictx.OutputShape(0));
                }
                else
                {
                    outs[o] = run.Scratch(ictx.OutputType(o), ictx.OutputShape(o));
                }
            }
        }

        if (_inner.ViewOfInput < 0)
        {
            bool allConst = nOut > 0;
            for (int o = 0; o < nOut; o++)
            {
                allConst &= !run.Outputs[o].IsEmpty;
            }

            if (!allConst)
            {
                _inner.Run(run.With(ins, outs, null));
            }
        }

        for (int o = 0; o < nOut; o++)
        {
            if (!run.Outputs[o].IsEmpty && outs[o].IsEmpty)
            {
                continue;
            }

            Tensor r = outs[o];
            if (r.IsEmpty)
            {
                continue;
            }

            if (_role == TextRole.Move)
            {
                if (r.DType != DType.I32)
                {
                    throw new SessionException(SessionErrorKind.InvalidModel, $"{_info.Describe()}: the operator produced {r.DType} where strings were expected.", _info.Name);
                }

                ReadOnlySpan<int> pick = r.Data<int>();
                var result = new StringBuffer(pick.Length);
                for (int j = 0; j < pick.Length; j++)
                {
                    if ((uint)pick[j] >= (uint)all.Count)
                    {
                        throw new SessionException(SessionErrorKind.InvalidModel, $"{_info.Describe()}: the operator produced an element that is not one of its string inputs.", _info.Name);
                    }

                    result.Add(all[pick[j]]);
                }

                result.Emit(run, o, r.Shape);
            }
            else
            {
                Tensor copy = run.AllocateOutput(o, r.DType, r.Shape);
                copy.CopyFrom(r);
            }
        }
    }
}
