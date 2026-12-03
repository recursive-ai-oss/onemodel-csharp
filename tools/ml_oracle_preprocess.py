#!/usr/bin/env python3
"""Generates the oracle cases for the ai.onnx.ml preprocessing and encoder operators: Scaler, Normalizer, Binarizer, Imputer,
FeatureVectorizer, ArrayFeatureExtractor, OneHotEncoder, LabelEncoder (opsets 1, 2 and 4), CategoryMapper, DictVectorizer and
CastMap. Small models, seeded inputs and the outputs ONNX Runtime gives for them. tests/OneModel.Tests/Graph/Operators/Ml/
PreprocessOracleTests.cs runs the same models through the library and compares. Output: testdata/ops-ml/preprocess.json.gz.

A case is {name, tol, model, inputs, outputs, ops}. Inputs and outputs are lists of tensors in graph order:
  numeric  {"dtype": "f32|f64|i32|i64", "shape": [...], "data": base64 little-endian}
  strings  {"dtype": "str", "shape": [...], "strings": [...]}
  map      {"dtype": "map", "keyType": "str|i64", "keys": [...], "values": [...]}   (inputs only; ONNX Runtime's Python API takes
                                                                                   maps of float values only)
"tol" is the scaled error allowed (max|ours-ref| / max|ref|; 0 means bit-equal); integers and strings must be equal. "ops" lists the
operators of the model as domain.name, so the test can tell a case that needs an operator this library handles elsewhere.

Models come from two kinds of source, both used as black boxes through their public APIs:
  * hand-built graphs (onnx.helper) that cover every attribute form of the operators at every opset they have;
  * scikit-learn transformers exported by skl2onnx with the exporter's default options. The training data is synthetic (seeded
    normals, integers and short strings), so every model and its numbers are ours to redistribute.

Run with the oracle venv (tools/requirements-oracles.txt):

    python tools/ml_oracle_preprocess.py [out_dir]

A case ONNX Runtime refuses is skipped and named on stderr.
"""
import base64
import gzip
import json
import os
import sys
import warnings

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh

warnings.filterwarnings("ignore")
rng = np.random.default_rng(20261203)
cases = []
versions = {"onnxruntime": ort.__version__, "onnx": onnx.__version__, "numpy": np.__version__}
F, D, I64, I32, S = T.FLOAT, T.DOUBLE, T.INT64, T.INT32, T.STRING
NP = {"f32": np.float32, "f64": np.float64, "i32": np.int32, "i64": np.int64}
nan = float("nan")


def enc(a):
    a = np.asarray(a)
    if a.dtype.kind in "OU":
        return {"dtype": "str", "shape": list(a.shape), "strings": [str(v) for v in a.reshape(-1)]}
    name = [k for k, v in NP.items() if np.dtype(v) == a.dtype][0]
    return {"dtype": name, "shape": list(a.shape),
            "data": base64.b64encode(np.ascontiguousarray(a).astype(a.dtype.newbyteorder("<")).tobytes()).decode()}


def fl(x):
    """A JSON number, or the strings nan, inf and -inf, which JSON has no numbers for."""
    x = float(x)
    return x if np.isfinite(x) else str(x)


def enc_in(v):
    if isinstance(v, dict):
        ks = list(v.keys())
        kt = "str" if isinstance(ks[0], str) else "i64"
        return {"dtype": "map", "keyType": kt, "keys": ks if kt == "str" else [int(k) for k in ks], "values": [fl(v[k]) for k in ks]}
    return enc(v)


def ort_run(model, feeds):
    o = ort.SessionOptions()
    o.intra_op_num_threads = 1
    o.inter_op_num_threads = 1
    o.log_severity_level = 4
    s = ort.InferenceSession(model.SerializeToString(), sess_options=o, providers=["CPUExecutionProvider"])
    return s.run(None, dict(zip([i.name for i in s.get_inputs()], feeds)))


def opnames(model):
    return sorted({(n.domain + "." + n.op_type).lstrip(".") for n in model.graph.node})


def add(name, model, feeds, tol=0.0):
    if any(not o.startswith("ai.onnx.ml.") for o in opnames(model)) and tol == 0.0:
        tol = 1e-5  # default-domain MatMul, Pow and the like are not ours to match bit for bit
    try:
        outs = ort_run(model, feeds)
    except Exception as e:
        print(f"skip {name}: {str(e).splitlines()[0][:140]}", file=sys.stderr)
        return False
    cases.append({"name": name, "tol": tol, "model": base64.b64encode(model.SerializeToString()).decode(),
                  "inputs": [enc_in(f) for f in feeds], "outputs": [enc(o) for o in outs], "ops": opnames(model)})
    return True


def vi(name, t, rank=None):
    return h.make_tensor_value_info(name, t, None if rank is None else [None] * rank)


def map_vi(name, key, val):
    tp = onnx.TypeProto()
    tp.map_type.key_type = key
    tp.map_type.value_type.tensor_type.elem_type = val
    return h.make_value_info(name, tp)


def model(op, ins, outs, attrs, opset=1, extra_nodes=()):
    """ins: [(name, elem type or value_info)]; outs: [(name, elem type)]. One ai.onnx.ml node."""
    node = h.make_node(op, [n for n, _ in ins], [n for n, _ in outs], domain="ai.onnx.ml", **attrs)
    iv = [t if not isinstance(t, int) else vi(n, t) for n, t in ins]
    g = h.make_graph([node], "g", iv, [vi(n, t) for n, t in outs])
    m = h.make_model(g, opset_imports=[h.make_operatorsetid("", 17), h.make_operatorsetid("ai.onnx.ml", opset)])
    m.ir_version = 9
    return m


def obj(l):
    return np.array(l, dtype=object)


def feats(n, f, dt=np.float32, nanp=0.0, scale=10.0):
    x = (rng.standard_normal((n, f)) * scale).astype(dt)
    if nanp:
        x[rng.random(x.shape) < nanp] = np.nan
    return x


# ---------------------------------------------------------------------------------------------------------------------------
def scaler_cases():
    for dt, et in (("f32", F), ("f64", D), ("i64", I64), ("i32", I32)):
        x = (feats(6, 5) if dt[0] == "f" else rng.integers(-1000, 1000, (6, 5))).astype(NP[dt])
        off = rng.standard_normal(5).astype(np.float32).tolist()
        sc = (rng.standard_normal(5) * 3).astype(np.float32).tolist()
        add(f"scaler_{dt}_perfeature", model("Scaler", [("X", et)], [("Y", F)], dict(offset=off, scale=sc)), [x])
        add(f"scaler_{dt}_broadcast", model("Scaler", [("X", et)], [("Y", F)], dict(offset=[0.37], scale=[1.91])), [x])
    x = feats(4, 3)
    x[1, 1] = np.inf
    x[2, 0] = np.nan
    x[3, 2] = -np.inf
    add("scaler_f32_nan_inf", model("Scaler", [("X", F)], [("Y", F)], dict(offset=[1.0, 2.0, 3.0], scale=[0.5, 2.0, 1.0])), [x])
    add("scaler_f32_1d", model("Scaler", [("X", F)], [("Y", F)], dict(offset=[1.0, 2.0, 3.0], scale=[0.5, 2.0, 1.0])), [feats(1, 3)[0]])
    add("scaler_f32_3d_broadcast", model("Scaler", [("X", F)], [("Y", F)], dict(offset=[0.5], scale=[3.0])), [feats(6, 4).reshape(2, 3, 4)])
    add("scaler_f32_empty", model("Scaler", [("X", F)], [("Y", F)], dict(offset=[0.5], scale=[3.0])), [np.zeros((0, 3), np.float32)])
    add("scaler_f32_rounding", model("Scaler", [("X", F)], [("Y", F)], dict(offset=[0.1], scale=[3.0])), [np.array([[0.7, 1e8, 3.3]], np.float32)])


def normalizer_cases():
    for dt, et in (("f32", F), ("f64", D), ("i64", I64), ("i32", I32)):
        for norm in ("MAX", "L1", "L2"):
            x = (feats(6, 5) if dt[0] == "f" else rng.integers(-1000, 1000, (6, 5))).astype(NP[dt])
            x[2] = 0
            add(f"normalizer_{norm}_{dt}", model("Normalizer", [("X", et)], [("Y", F)], dict(norm=norm)), [x])
    for norm in ("MAX", "L1", "L2"):
        x = feats(4, 7)
        x[0] = -np.abs(x[0]) - 1
        add(f"normalizer_{norm}_negative_rows", model("Normalizer", [("X", F)], [("Y", F)], dict(norm=norm)), [x])
        add(f"normalizer_{norm}_1d", model("Normalizer", [("X", F)], [("Y", F)], dict(norm=norm)), [feats(1, 9)[0]])
        add(f"normalizer_{norm}_nan", model("Normalizer", [("X", F)], [("Y", F)], dict(norm=norm)), [np.array([[nan, 1.0, 2.0], [1.0, -2.0, nan]], np.float32)])
        add(f"normalizer_{norm}_long_row", model("Normalizer", [("X", F)], [("Y", F)], dict(norm=norm)), [(rng.random((2, 2000)) * 1000 + 0.1).astype(np.float32)])
        add(f"normalizer_{norm}_overflow", model("Normalizer", [("X", F)], [("Y", F)], dict(norm=norm)), [np.array([[1e30, 1e30, -1e30]], np.float32)])
        add(f"normalizer_{norm}_inf", model("Normalizer", [("X", F)], [("Y", F)], dict(norm=norm)), [np.array([[np.inf, 1.0]], np.float32)])
    add("normalizer_default_norm", model("Normalizer", [("X", F)], [("Y", F)], {}), [feats(3, 4)])


def binarizer_cases():
    x = feats(5, 6, scale=2.0)
    x[0, 0] = 1.0
    add("binarizer_f32", model("Binarizer", [("X", F)], [("Y", F)], dict(threshold=1.0)), [x])
    add("binarizer_f32_default", model("Binarizer", [("X", F)], [("Y", F)], {}), [x])
    add("binarizer_f32_3d", model("Binarizer", [("X", F)], [("Y", F)], dict(threshold=-0.25)), [feats(6, 4).reshape(2, 3, 4)])
    add("binarizer_f32_inf", model("Binarizer", [("X", F)], [("Y", F)], dict(threshold=0.5)), [np.array([[np.inf, -np.inf, 0.5, 0.5000001]], np.float32)])
    add("binarizer_f64", model("Binarizer", [("X", D)], [("Y", D)], dict(threshold=0.1)), [np.array([[0.1, 0.1000000001, -3]])])
    add("binarizer_i64", model("Binarizer", [("X", I64)], [("Y", I64)], dict(threshold=2.5)), [np.array([[1, 2, 3, 4]], np.int64)])
    add("binarizer_i32", model("Binarizer", [("X", I32)], [("Y", I32)], dict(threshold=2.5)), [np.array([[1, 2, 3, 4]], np.int32)])


def imputer_cases():
    x = feats(6, 4, nanp=0.3)
    add("imputer_f32_nan_perfeature", model("Imputer", [("X", F)], [("Y", F)], dict(imputed_value_floats=[1.5, -2.0, 3.25, 0.0], replaced_value_float=nan)), [x])
    add("imputer_f32_nan_broadcast", model("Imputer", [("X", F)], [("Y", F)], dict(imputed_value_floats=[7.0], replaced_value_float=nan)), [x])
    y = np.round(feats(6, 4)).astype(np.float32)
    add("imputer_f32_value", model("Imputer", [("X", F)], [("Y", F)], dict(imputed_value_floats=[9.0, 8.0, 7.0, 6.0], replaced_value_float=0.0)), [y])
    add("imputer_f32_default_replaced", model("Imputer", [("X", F)], [("Y", F)], dict(imputed_value_floats=[9.0])), [y])
    add("imputer_f32_inf", model("Imputer", [("X", F)], [("Y", F)], dict(imputed_value_floats=[1.0], replaced_value_float=float("inf"))), [np.array([[np.inf, -np.inf, 0.0, -0.0]], np.float32)])
    add("imputer_f32_1d", model("Imputer", [("X", F)], [("Y", F)], dict(imputed_value_floats=[1.0, 2.0, 3.0, 4.0], replaced_value_float=nan)), [x[0]])
    add("imputer_f32_3d", model("Imputer", [("X", F)], [("Y", F)], dict(imputed_value_floats=[5.0], replaced_value_float=nan)), [x.reshape(2, 3, 4)[:, :2].copy()])
    xi = rng.integers(-3, 4, (6, 4)).astype(np.int64)
    add("imputer_i64_perfeature", model("Imputer", [("X", I64)], [("Y", I64)], dict(imputed_value_int64s=[10, 20, 30, 40], replaced_value_int64=-1)), [xi])
    add("imputer_i64_broadcast", model("Imputer", [("X", I64)], [("Y", I64)], dict(imputed_value_int64s=[99], replaced_value_int64=0)), [xi])
    add("imputer_i64_default_replaced", model("Imputer", [("X", I64)], [("Y", I64)], dict(imputed_value_int64s=[5])), [xi])


def afe_cases():
    x = np.arange(60, dtype=np.float32).reshape(3, 4, 5)
    for dt in ("f32", "f64", "i64", "i32"):
        et = {"f32": F, "f64": D, "i64": I64, "i32": I32}[dt]
        a = x.astype(NP[dt])
        m = lambda: model("ArrayFeatureExtractor", [("X", et), ("Y", I64)], [("Z", et)], {})
        add(f"afe_{dt}_2d", m(), [a[0], np.array([0, 3, 1], np.int64)])
        add(f"afe_{dt}_3d", m(), [a, np.array([4, 0], np.int64)])
        add(f"afe_{dt}_1d", m(), [a[0, 0], np.array([2, 2, 0], np.int64)])
        add(f"afe_{dt}_index_2d", m(), [a[0], np.array([[0, 1], [2, 3]], np.int64)])
        add(f"afe_{dt}_index_scalar", m(), [a[0], np.array(2, np.int64)])
    add("afe_f32_empty_rows", model("ArrayFeatureExtractor", [("X", F), ("Y", I64)], [("Z", F)], {}), [np.zeros((0, 4), np.float32), np.array([1], np.int64)])
    ms = lambda: model("ArrayFeatureExtractor", [("X", S), ("Y", I64)], [("Z", S)], {})
    add("afe_str_2d", ms(), [obj([["a", "bb", "", "dddd"], ["é", "f", "g", "h"]]), np.array([3, 0], np.int64)])
    add("afe_str_1d", ms(), [obj(["a", "bb", "ccc"]), np.array([2, 0, 0], np.int64)])
    add("afe_str_3d", ms(), [obj(list("abcdefghijkl")).reshape(2, 3, 2), np.array([1], np.int64)])


def fv_cases():
    a, b, c = feats(4, 3), feats(4, 2), feats(4, 5)
    mk = lambda dims, k, et=F: model("FeatureVectorizer", [(n, et) for n in "abc"[:k]], [("Y", F)], dict(inputdimensions=dims))
    add("fv_two", mk([3, 2], 2), [a, b])
    add("fv_three", mk([3, 2, 5], 3), [a, b, c])
    add("fv_truncate", mk([2, 1, 3], 3), [a, b, c])
    add("fv_pad", mk([4, 3], 2), [a, b])
    add("fv_single", mk([3], 1), [a])
    add("fv_1d", mk([3, 2], 2), [a[0], b[0]])
    add("fv_3d", mk([4], 1), [feats(4, 2).reshape(2, 2, 2)])
    add("fv_zero_width", mk([0, 2], 2), [a, b])
    for dt, et in (("f64", D), ("i64", I64), ("i32", I32)):
        add(f"fv_{dt}", mk([3, 2], 2, et), [a.astype(NP[dt]), b.astype(NP[dt])])


def onehot_cases():
    mk = lambda et, **at: model("OneHotEncoder", [("X", et)], [("Y", F)], at)
    xi = rng.integers(0, 6, (5, 3)).astype(np.int64)
    add("onehot_i64_2d", mk(I64, cats_int64s=[0, 2, 3, 5]), [xi])
    add("onehot_i64_1d", mk(I64, cats_int64s=[5, 0, 2]), [xi[0]])
    add("onehot_i64_col", mk(I64, cats_int64s=[0, 1, 2, 3, 4, 5]), [xi[:, :1].copy()])
    add("onehot_i64_3d", mk(I64, cats_int64s=[1, 3]), [xi.reshape(5, 3, 1)])
    add("onehot_i64_scalar", mk(I64, cats_int64s=[1, 3]), [np.array(3, np.int64)])
    add("onehot_i64_zeros0_all_known", mk(I64, cats_int64s=[0, 1, 2, 3, 4, 5], zeros=0), [xi])
    add("onehot_i64_zeros0_unknown_ok_for_zeros1", mk(I64, cats_int64s=[0, 1], zeros=1), [xi])
    add("onehot_i64_duplicate_cats", mk(I64, cats_int64s=[1, 1, 3]), [np.array([[1, 3, 4]], np.int64)])
    add("onehot_i64_negative_cats", mk(I64, cats_int64s=[-5, 0, 7]), [np.array([[-5, 7, 8]], np.int64)])
    add("onehot_i64_empty", mk(I64, cats_int64s=[1, 3]), [np.zeros((0, 2), np.int64)])
    add("onehot_f32", mk(F, cats_int64s=[1, 3, 0]), [np.array([[1.9, 3.0, -0.5, nan, 1e30, 0.0]], np.float32)])
    add("onehot_f64", mk(D, cats_int64s=[1, 3, 0]), [np.array([[1.9, 3.0, -0.5, nan, 1e300, 0.0]])])
    cats = ["red", "green", "blue", "é", ""]
    xs = obj([[cats[i] for i in rng.integers(0, 5, 3)] for _ in range(4)] + [["zz", "red", "blue"]])
    add("onehot_str_2d", mk(S, cats_strings=cats), [xs])
    add("onehot_str_1d", mk(S, cats_strings=cats), [xs[0]])
    add("onehot_str_zeros0_known", mk(S, cats_strings=cats, zeros=0), [xs[:4]])
    add("onehot_str_duplicate_cats", mk(S, cats_strings=["a", "a", "b"]), [obj([["a", "b", "c"]])])


def labelenc_cases():
    xs = obj(["Amy", "Sally", "Dori", "Amy", "é", ""])
    for opset in (2, 4):
        mk = lambda it, ot, **at: model("LabelEncoder", [("X", it)], [("Y", ot)], at, opset=opset)
        t = f"op{opset}"
        add(f"labelenc_{t}_s2i", mk(S, I64, keys_strings=["Amy", "Sally", "é"], values_int64s=[5, 6, 7], default_int64=-9), [xs])
        add(f"labelenc_{t}_s2i_default", mk(S, I64, keys_strings=["Amy", "Sally"], values_int64s=[5, 6]), [xs])
        add(f"labelenc_{t}_s2s", mk(S, S, keys_strings=["Amy", "Sally"], values_strings=["a", "sss"], default_string="?"), [xs])
        add(f"labelenc_{t}_s2s_default", mk(S, S, keys_strings=["Amy"], values_strings=["a"]), [xs])
        add(f"labelenc_{t}_s2f", mk(S, F, keys_strings=["Amy", "Sally"], values_floats=[1.5, -2.5], default_float=9.5), [xs])
        add(f"labelenc_{t}_s2f_default", mk(S, F, keys_strings=["Amy"], values_floats=[1.5]), [xs])
        add(f"labelenc_{t}_s2_2d", mk(S, I64, keys_strings=["Amy", "Sally"], values_int64s=[5, 6]), [xs.reshape(2, 3)])
        add(f"labelenc_{t}_s2_scalar", mk(S, I64, keys_strings=["Amy"], values_int64s=[5]), [obj("Amy")])
        add(f"labelenc_{t}_s2_empty", mk(S, I64, keys_strings=["Amy"], values_int64s=[5]), [np.zeros((0,), dtype=object)])
        xi = np.array([1, 2, 3, -1, 2, 99], np.int64)
        add(f"labelenc_{t}_i2s", mk(I64, S, keys_int64s=[1, 2, -1], values_strings=["one", "two", "minus"], default_string="none"), [xi])
        add(f"labelenc_{t}_i2s_default", mk(I64, S, keys_int64s=[1], values_strings=["one"]), [xi])
        add(f"labelenc_{t}_i2i", mk(I64, I64, keys_int64s=[1, 2, -1], values_int64s=[10, 20, 30], default_int64=7), [xi])
        add(f"labelenc_{t}_i2i_default", mk(I64, I64, keys_int64s=[1], values_int64s=[10]), [xi])
        add(f"labelenc_{t}_i2f", mk(I64, F, keys_int64s=[1, 2], values_floats=[0.25, 0.5], default_float=-1.0), [xi])
        xf = np.array([1.0, 2.5, 3.0, 0.0, -0.0, 99.0], np.float32)
        add(f"labelenc_{t}_f2f", mk(F, F, keys_floats=[1.0, 2.5, 0.0], values_floats=[10.0, 25.0, 100.0], default_float=-3.0), [xf])
        add(f"labelenc_{t}_f2f_default", mk(F, F, keys_floats=[1.0], values_floats=[10.0]), [xf])
        add(f"labelenc_{t}_f2i", mk(F, I64, keys_floats=[1.0, 2.5], values_int64s=[1, 2], default_int64=0), [xf])
        add(f"labelenc_{t}_f2s", mk(F, S, keys_floats=[1.0, 2.5], values_strings=["a", "b"], default_string="z"), [xf])
        if opset == 2:  # opset 4 says the last of two equal keys wins and ONNX Runtime takes the first: not a case (tests/.../PreprocessEdgeTests)
            add(f"labelenc_{t}_duplicate_keys", mk(I64, I64, keys_int64s=[1, 1, 2], values_int64s=[10, 11, 12]), [xi])
            add(f"labelenc_{t}_duplicate_string_keys", mk(S, I64, keys_strings=["Amy", "Amy"], values_int64s=[1, 2]), [xs])
    # opset 1
    mk1 = lambda it, ot, **at: model("LabelEncoder", [("X", it)], [("Y", ot)], at, opset=1)
    add("labelenc_op1_s2i", mk1(S, I64, classes_strings=["a", "b", "c"], default_int64=-9), [obj(["a", "c", "zz", "b"])])
    add("labelenc_op1_s2i_default", mk1(S, I64, classes_strings=["a", "b", "c"]), [obj(["a", "c", "zz", "b"])])
    add("labelenc_op1_s2i_2d", mk1(S, I64, classes_strings=["a", "b"]), [obj([["a", "b"], ["b", "q"]])])
    add("labelenc_op1_i2s", mk1(I64, S, classes_strings=["a", "b", "c"], default_string="dd"), [np.array([0, 2, 5, -1, 1], np.int64)])
    add("labelenc_op1_i2s_default", mk1(I64, S, classes_strings=["a", "b", "c"]), [np.array([0, 2, 5, -1, 1], np.int64)])
    add("labelenc_op1_duplicate_classes", mk1(S, I64, classes_strings=["a", "a", "b"]), [obj(["a", "b"])])
    # opset 4: tensor attributes
    mk4 = lambda it, ot, **at: model("LabelEncoder", [("X", it)], [("Y", ot)], at, opset=4)
    tn = lambda dt, v: nh.from_array(np.array(v, dtype=dt), "t")
    ts = lambda v: nh.from_array(np.array(v, dtype=object), "t")
    xi = np.array([1, 2, 3, 5], np.int64)
    add("labelenc_op4_tensor_i2i", mk4(I64, I64, keys_tensor=tn(np.int64, [1, 2, 5]), values_tensor=tn(np.int64, [10, 20, 50]), default_tensor=tn(np.int64, [-7])), [xi])
    add("labelenc_op4_tensor_i2i_default", mk4(I64, I64, keys_tensor=tn(np.int64, [1, 2, 5]), values_tensor=tn(np.int64, [10, 20, 50])), [xi])
    add("labelenc_op4_tensor_f2f", mk4(F, F, keys_tensor=tn(np.float32, [1, 2.5]), values_tensor=tn(np.float32, [10, 25]), default_tensor=tn(np.float32, [-1])), [np.array([1, 2.5, 3], np.float32)])
    add("labelenc_op4_tensor_d2d", mk4(D, D, keys_tensor=tn(np.float64, [1, 2.5]), values_tensor=tn(np.float64, [10, 25]), default_tensor=tn(np.float64, [-1])), [np.array([1, 2.5, 3])])
    add("labelenc_op4_tensor_d2d_default", mk4(D, D, keys_tensor=tn(np.float64, [1, 2.5]), values_tensor=tn(np.float64, [10, 25])), [np.array([1, 2.5, 3])])
    add("labelenc_op4_tensor_s2s", mk4(S, S, keys_tensor=ts(["a", "b"]), values_tensor=ts(["A", "B"]), default_tensor=ts(["?"])), [obj(["a", "b", "c"])])
    add("labelenc_op4_tensor_s2i", mk4(S, I64, keys_tensor=ts(["a", "b"]), values_int64s=[3, 4]), [obj(["a", "b", "c"])])
    add("labelenc_op4_tensor_i2s", mk4(I64, S, keys_tensor=tn(np.int64, [1, 2]), values_strings=["p", "q"]), [np.array([1, 2, 3], np.int64)])
    add("labelenc_op4_tensor_s2d", mk4(S, D, keys_strings=["a"], values_tensor=tn(np.float64, [2.5]), default_tensor=tn(np.float64, [8.5])), [obj(["a", "c"])])


def categorymapper_cases():
    mk = lambda it, ot, **at: model("CategoryMapper", [("X", it)], [("Y", ot)], at)
    xs = obj(["a", "b", "zz", "é", ""])
    add("catmap_s2i", mk(S, I64, cats_strings=["a", "b", "é", ""], cats_int64s=[5, 6, 7, 8], default_int64=-3), [xs])
    add("catmap_s2i_default", mk(S, I64, cats_strings=["a", "b"], cats_int64s=[5, 6]), [xs])
    add("catmap_s2i_2d", mk(S, I64, cats_strings=["a", "b"], cats_int64s=[5, 6]), [obj([["a", "b"], ["b", "q"]])])
    add("catmap_s2i_scalar", mk(S, I64, cats_strings=["a", "b"], cats_int64s=[5, 6]), [obj("b")])
    xi = np.array([5, 6, 7, -1], np.int64)
    add("catmap_i2s", mk(I64, S, cats_strings=["a", "b", "neg"], cats_int64s=[5, 6, -1], default_string="dd"), [xi])
    add("catmap_i2s_default", mk(I64, S, cats_strings=["a", "b"], cats_int64s=[5, 6]), [xi])
    add("catmap_i2s_both_defaults", mk(I64, S, cats_strings=["a", "b"], cats_int64s=[5, 6], default_string="dd", default_int64=-3), [xi])
    add("catmap_duplicate_strings", mk(S, I64, cats_strings=["a", "a"], cats_int64s=[5, 6]), [obj(["a"])])
    add("catmap_duplicate_ints", mk(I64, S, cats_strings=["a", "b"], cats_int64s=[5, 5]), [np.array([5], np.int64)])


def dictvec_cases():
    mk = lambda key, **at: model("DictVectorizer", [("X", map_vi("X", key, F))], [("Y", F)], at)
    add("dictvec_str", mk(S, string_vocabulary=["a", "b", "c", "é"]), [{"a": 4.0, "c": 8.0, "é": -1.5}])
    add("dictvec_str_unknown_key", mk(S, string_vocabulary=["a", "b", "c"]), [{"a": 4.0, "q": 8.0}])
    add("dictvec_str_duplicate_vocab", mk(S, string_vocabulary=["a", "a", "c"]), [{"a": 4.0}])
    add("dictvec_str_all", mk(S, string_vocabulary=["a", "b"]), [{"b": 1.0, "a": 2.0}])
    add("dictvec_i64", mk(I64, int64_vocabulary=[3, 2, 1, -4]), [{1: 4.0, 3: 8.0, -4: 0.5}])
    add("dictvec_i64_unknown_key", mk(I64, int64_vocabulary=[3, 2, 1]), [{9: 4.0, 3: 8.0}])
    add("dictvec_i64_duplicate_vocab", mk(I64, int64_vocabulary=[1, 1]), [{1: 4.0}])


def castmap_cases():
    mk = lambda **at: model("CastMap", [("X", map_vi("X", I64, F))], [("Y", {"TO_FLOAT": F, "TO_INT64": I64, "TO_STRING": S}[at.get("cast_to", "TO_FLOAT")])], at)
    m = {3: 1.5, 1: 2.5, 2: -3.5, 10: 1e10}
    add("castmap_dense_float", mk(), [m])
    add("castmap_dense_int64", mk(cast_to="TO_INT64"), [{3: 1.5, 1: 2.5, 2: -3.5, 7: 1e30, 8: nan}])
    add("castmap_dense_string", mk(cast_to="TO_STRING"), [{3: 1.5, 1: 2.25, 2: 3.0, 4: 1e-5, 5: 123456789.0, 6: -0.0, 7: nan, 8: float("inf"), 9: 0.3, 10: 3.4e38}])
    add("castmap_sparse_float", mk(map_form="SPARSE", max_map=6), [{3: 1.5, 1: 2.5}])
    add("castmap_sparse_float_key_too_big", mk(map_form="SPARSE", max_map=5), [{3: 1.5, 7: 2.5}])
    add("castmap_sparse_int64", mk(map_form="SPARSE", max_map=4, cast_to="TO_INT64"), [{3: 1.5, 1: -2.5}])
    add("castmap_sparse_string", mk(map_form="SPARSE", max_map=4, cast_to="TO_STRING"), [{3: 1.5, 1: 2.5}])
    add("castmap_sparse_default_max_map", mk(map_form="SPARSE"), [{0: 1.5}])
    add("castmap_dense_float_single", mk(), [{5: 1.0}])


# ---------------------------------------------------------------------------------------------------------------------------
def exporters():
    from sklearn import compose, decomposition, feature_extraction, feature_selection, impute, pipeline, preprocessing
    from skl2onnx import to_onnx
    from skl2onnx.common.data_types import (DictionaryType, FloatTensorType, Int64TensorType, StringTensorType)

    n = 40
    X = (rng.standard_normal((n, 5)) * 3 + 1).astype(np.float32)
    Xn = X.copy()
    Xn[rng.random(Xn.shape) < 0.15] = np.nan
    Xi = rng.integers(0, 5, (n, 3)).astype(np.int64)
    words = np.array(["red", "green", "blue", "yellow", "é"])
    Xs = words[rng.integers(0, 5, (n, 3))]
    Xs[:, 1] = np.array(["x", "y", "z"])[rng.integers(0, 3, n)]
    probe = lambda a, k=8: a[:k]

    def export(name, t, fit_x, feed, fit=True, ml=None, init=None, tol=0.0, y=None, **kw):
        try:
            if fit:
                t.fit(fit_x) if y is None else t.fit(fit_x, y)
            tgt = None if ml is None else {"": 17, "ai.onnx.ml": ml}
            m = to_onnx(t, init if init is not None else fit_x[:1], target_opset=tgt, **kw)
        except Exception as e:
            print(f"skip export {name}: {str(e).splitlines()[0][:140]}", file=sys.stderr)
            return
        add("skl_" + name, m, [feed], tol)

    P = preprocessing
    for nm, t in (("StandardScaler", P.StandardScaler()), ("MinMaxScaler", P.MinMaxScaler()), ("MaxAbsScaler", P.MaxAbsScaler()),
                  ("RobustScaler", P.RobustScaler()), ("Normalizer_l2", P.Normalizer()), ("Normalizer_l1", P.Normalizer("l1")),
                  ("Normalizer_max", P.Normalizer("max")), ("Binarizer", P.Binarizer()), ("Binarizer_0.5", P.Binarizer(threshold=0.5)),
                  ("StandardScaler_nomean", P.StandardScaler(with_mean=False)), ("StandardScaler_nostd", P.StandardScaler(with_std=False)),
                  ("PowerTransformer", P.PowerTransformer()), ("KBinsDiscretizer_ordinal", P.KBinsDiscretizer(n_bins=4, encode="ordinal")),
                  ("PolynomialFeatures", P.PolynomialFeatures()), ("FunctionTransformer", P.FunctionTransformer()),
                  ("PCA", decomposition.PCA(3)), ("TruncatedSVD", decomposition.TruncatedSVD(3)),
                  ("VarianceThreshold", feature_selection.VarianceThreshold()), ("QuantileTransformer", P.QuantileTransformer(n_quantiles=10))):
        export(nm, t, X, probe(X))
        export(nm + "_ml2", t, X, probe(X), fit=False, ml=2)
    for nm, t in (("SimpleImputer_mean", impute.SimpleImputer()), ("SimpleImputer_median", impute.SimpleImputer(strategy="median")),
                  ("SimpleImputer_constant", impute.SimpleImputer(strategy="constant", fill_value=3.0)),
                  ("SimpleImputer_most_frequent", impute.SimpleImputer(strategy="most_frequent")),
                  ("SimpleImputer_indicator", impute.SimpleImputer(add_indicator=True))):
        export(nm, t, Xn, probe(Xn))
    export("Pipeline_imputer_scaler", pipeline.Pipeline([("i", impute.SimpleImputer()), ("s", P.StandardScaler())]), Xn, probe(Xn))
    export("Pipeline_scaler_normalizer", pipeline.Pipeline([("s", P.MinMaxScaler()), ("n", P.Normalizer())]), X, probe(X))
    export("FeatureUnion", pipeline.FeatureUnion([("a", P.StandardScaler()), ("b", decomposition.PCA(2))]), X, probe(X))
    ct = compose.ColumnTransformer([("n1", P.StandardScaler(), [0, 1]), ("n2", P.MinMaxScaler(), [2, 3, 4])])
    export("ColumnTransformer_numeric", ct, X, probe(X))
    ct = compose.ColumnTransformer([("a", P.StandardScaler(), [0, 1]), ("b", impute.SimpleImputer(), [2, 3]), ("c", P.Binarizer(), [4])])
    Xc = Xn.copy()
    Xc[:, [0, 1, 4]] = X[:, [0, 1, 4]]  # ONNX Runtime refuses NaN in a Binarizer's input
    export("ColumnTransformer_scale_impute_binarize", ct, X, probe(Xc))
    ct = compose.ColumnTransformer([("a", P.StandardScaler(), [0, 1])], remainder="passthrough")
    export("ColumnTransformer_passthrough", ct, X, probe(X))
    # integer categories
    for nm, t in (("OneHotEncoder_int", P.OneHotEncoder()), ("OneHotEncoder_int_ignore", P.OneHotEncoder(handle_unknown="ignore")),
                  ("OneHotEncoder_int_drop", P.OneHotEncoder(drop="first")), ("OrdinalEncoder_int", P.OrdinalEncoder())):
        export(nm, t, Xi, probe(Xi))
        export(nm + "_unknown_probe", t, Xi, np.array([[9, 1, 2], [0, 1, 4]], np.int64), fit=False)
    export("OrdinalEncoder_float", P.OrdinalEncoder(), Xi.astype(np.float32), probe(Xi).astype(np.float32))
    export("LabelEncoder_int", P.LabelEncoder(), Xi[:, 0], probe(Xi[:, 0]))
    # string categories
    for nm, t in (("OneHotEncoder_str", P.OneHotEncoder()), ("OneHotEncoder_str_ignore", P.OneHotEncoder(handle_unknown="ignore")),
                  ("OneHotEncoder_str_drop", P.OneHotEncoder(drop="first")), ("OrdinalEncoder_str", P.OrdinalEncoder())):
        export(nm, t, Xs, probe(Xs), init=[("X", StringTensorType([None, 3]))])
    export("LabelEncoder_str", P.LabelEncoder(), Xs[:, 0], probe(Xs[:, 0]), init=[("X", StringTensorType([None]))])
    for ml in (2, 4):
        export(f"LabelEncoder_str_ml{ml}", P.LabelEncoder().fit(Xs[:, 0]), Xs[:, 0], probe(Xs[:, 0]), fit=False, ml=ml, init=[("X", StringTensorType([None]))])
        export(f"LabelEncoder_int_ml{ml}", P.LabelEncoder().fit(Xi[:, 0]), Xi[:, 0], probe(Xi[:, 0]), fit=False, ml=ml)
    try:
        dv = feature_extraction.DictVectorizer(sparse=False).fit([{"a": 1.0, "b": 2.0}, {"c": 3.0, "é": 1.0}])
        m = to_onnx(dv, initial_types=[("X", DictionaryType(StringTensorType([1]), FloatTensorType([1])))])
        add("skl_DictVectorizer_str", m, [{"a": 4.0, "c": 8.0}])
        add("skl_DictVectorizer_str_unknown", m, [{"a": 4.0, "q": 8.0, "é": 2.0}])
        dv = feature_extraction.DictVectorizer(sparse=False).fit([{1: 1.0, 2: 2.0}, {3: 3.0}])
        m = to_onnx(dv, initial_types=[("X", DictionaryType(Int64TensorType([1]), FloatTensorType([1])))])
        add("skl_DictVectorizer_int", m, [{1: 4.0, 3: 8.0}])
    except Exception as e:
        print(f"skip DictVectorizer: {str(e).splitlines()[0][:140]}", file=sys.stderr)


def write_smoke(out):
    """A DictVectorizer followed by a StandardScaler (a pipeline scikit-learn users write), with its ONNX Runtime output, for the NativeAOT
    smoke app (tests/AotSmoke): the map goes in through Model.RunMap."""
    from sklearn import feature_extraction, pipeline, preprocessing
    from skl2onnx import to_onnx
    from skl2onnx.common.data_types import DictionaryType, FloatTensorType, StringTensorType
    data = [{"a": 1.0, "b": 2.0}, {"a": 3.0, "c": 5.0}, {"b": -1.0, "c": 0.5}, {"a": 0.0}]
    pipe = pipeline.Pipeline([("v", feature_extraction.DictVectorizer(sparse=False)), ("s", preprocessing.StandardScaler())]).fit(data)
    m = to_onnx(pipe, initial_types=[("X", DictionaryType(StringTensorType([1]), FloatTensorType([1])))])
    feed = {"a": 2.0, "c": 4.0}
    (y,) = ort_run(m, [feed])
    with open(os.path.join(out, "preprocess_smoke.onnx"), "wb") as f:
        f.write(m.SerializeToString())
    with open(os.path.join(out, "preprocess_smoke.json"), "w") as f:
        json.dump({"keys": list(feed), "values": list(feed.values()), "shape": list(y.shape), "output": [float(v) for v in y.reshape(-1)],
                   "note": f"synthetic data; output from ONNX Runtime {ort.__version__}"}, f)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "testdata", "ops-ml")
    os.makedirs(out, exist_ok=True)
    for fn in (scaler_cases, normalizer_cases, binarizer_cases, imputer_cases, afe_cases, fv_cases, onehot_cases, labelenc_cases,
               categorymapper_cases, dictvec_cases, castmap_cases, exporters):
        fn()
    write_smoke(out)
    path = os.path.join(out, "preprocess.json.gz")
    with open(path, "wb") as fh:
        with gzip.GzipFile(fileobj=fh, mode="wb", mtime=0) as f:
            f.write(json.dumps({"oracle": versions, "cases": cases}, separators=(",", ":")).encode())
    print(f"{len(cases)} cases, {os.path.getsize(path)} bytes -> {path}", file=sys.stderr)


if __name__ == "__main__":
    main()
