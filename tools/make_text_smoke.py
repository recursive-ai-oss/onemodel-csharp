"""Writes testdata/ops-ml/text_smoke.onnx: string operators on one string input (the NativeAOT smoke app runs it).

Outputs: matches = RegexFullMatch, tokens = Tokenizer (com.microsoft, alternation, so the longest-match rule is exercised),
joined = StringConcat, upper = StringNormalizer, pieces = StringSplit, fixed = Reshape of the strings. Run with the oracle venv.
"""
import sys
import onnx
from onnx import TensorProto as T, helper, numpy_helper
import numpy as np

x = helper.make_tensor_value_info("x", T.STRING, [2])
nodes = [
    helper.make_node("RegexFullMatch", ["x"], ["matches"], pattern="[a-z]+(ab|a)?"),
    helper.make_node("Tokenizer", ["x"], ["tokens"], domain="com.microsoft", mark=0, mincharnum=1, pad_value="#", tokenexp="a|ab"),
    helper.make_node("StringConcat", ["x", "x"], ["joined"]),
    helper.make_node("StringNormalizer", ["x"], ["upper"], case_change_action="UPPER"),
    helper.make_node("StringSplit", ["x"], ["pieces", "counts"], delimiter="b"),
    helper.make_node("Reshape", ["x", "shape"], ["column"]),
]
outs = [helper.make_tensor_value_info(n, t, None) for n, t in [("matches", T.BOOL), ("tokens", T.STRING), ("joined", T.STRING), ("upper", T.STRING),
                                                              ("pieces", T.STRING), ("counts", T.INT64), ("column", T.STRING)]]
g = helper.make_graph(nodes, "text_smoke", [x], outs, initializer=[numpy_helper.from_array(np.array([2, 1], dtype=np.int64), "shape")])
m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)])
m.ir_version = 10
onnx.save(m, sys.argv[1] if len(sys.argv) > 1 else "testdata/ops-ml/text_smoke.onnx")
