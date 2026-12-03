using System;
using RecursiveAI.OneModel.Graph.Runtime;

namespace RecursiveAI.OneModel.Graph.Operators.Text;

/// <summary>
/// String operators and the table of default-domain operators that also accept string tensors. A string tensor is a packed value
/// (<see cref="PackedStrings"/>) whose shape is inside its bytes, so every node that touches one is shaped at run time.
/// </summary>
internal static class TextOps
{
    /// <summary>The operators that only exist for strings.</summary>
    public static readonly OpDef[] Defs =
    [
        StringConcatOp.Def,
        StringNormalizerOp.Def,
        StringSplitOp.Def,
        RegexFullMatchOp.Def,
        TfIdfVectorizerOp.Def,
        TokenizerOp.Def,
    ];

    // For each operator that treats its data elements as opaque: which input positions may hold strings (a bit per input; bit 31 set means
    // every input), and whether the result is strings (Move) or numbers (Compare).
    private static readonly (string Op, uint Inputs, TextRole Role)[] Table =
    [
        ("Reshape", 0b1, TextRole.Move),
        ("Flatten", 0b1, TextRole.Move),
        ("Squeeze", 0b1, TextRole.Move),
        ("Unsqueeze", 0b1, TextRole.Move),
        ("Concat", uint.MaxValue, TextRole.Move),
        ("Gather", 0b1, TextRole.Move),
        ("GatherElements", 0b1, TextRole.Move),
        ("GatherND", 0b1, TextRole.Move),
        ("Slice", 0b1, TextRole.Move),
        ("Split", 0b1, TextRole.Move),
        ("Transpose", 0b1, TextRole.Move),
        ("Expand", 0b1, TextRole.Move),
        ("Tile", 0b1, TextRole.Move),
        ("Where", 0b110, TextRole.Move),
        ("ScatterND", 0b101, TextRole.Move),
        ("ScatterElements", 0b101, TextRole.Move),
        ("Compress", 0b1, TextRole.Move),
        ("ReverseSequence", 0b1, TextRole.Move),
        ("DepthToSpace", 0b1, TextRole.Move),
        ("SpaceToDepth", 0b1, TextRole.Move),
        ("Equal", 0b11, TextRole.Compare),
        ("Shape", 0b1, TextRole.Compare),
        ("Size", 0b1, TextRole.Compare),
    ];

    /// <summary>
    /// The kernel to run a default-domain node in place of <paramref name="inner"/> when some of its inputs are strings (<paramref name="textInputs"/>)
    /// or it makes strings from numbers; null when the operator cannot take strings.
    /// </summary>
    public static OpKernel? Adapt(NodeInfo info, OpKernel inner, bool[] textInputs)
    {
        bool any = Array.IndexOf(textInputs, true) >= 0;
        if (info.OpType == "Cast")
        {
            // Cast to string from numbers, or from strings to anything. (A numeric cast to a number is the ordinary kernel.)
            return any || info.GetInt("to", 0) == 8 ? new TextCastKernel(info) : null;
        }

        if (!any)
        {
            return null;
        }

        foreach ((string op, uint inputs, TextRole role) in Table)
        {
            if (op != info.OpType)
            {
                continue;
            }

            for (int i = 0; i < textInputs.Length; i++)
            {
                if (textInputs[i] && (inputs != uint.MaxValue && (i >= 32 || (inputs & (1u << i)) == 0)))
                {
                    return null;
                }
            }

            return new TextMoveKernel(inner, info, textInputs, role);
        }

        return null;
    }
}
