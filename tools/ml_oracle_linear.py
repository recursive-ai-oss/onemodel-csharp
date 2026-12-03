#!/usr/bin/env python3
"""Generates the oracle cases for the ai.onnx.ml linear models and support vector machines (LinearRegressor, LinearClassifier,
SVMClassifier, SVMRegressor): small models, seeded inputs and the outputs ONNX Runtime gives for them.
tests/OneModel.Tests/Graph/Operators/Ml/LinearSvmOracleTests.cs runs the same models through the library and compares. Output:
testdata/ops-ml/linear-svm.json.gz, in the format of tools/ml_oracle.py with two additions per case: "ops", the operator types of
the model, and "oracle", "ort" for outputs ONNX Runtime gave and "spec" for outputs computed here from the operator specification
(used where ONNX Runtime ignores an attribute the specification defines; see docs/ops-ml.md).

Models come from two kinds of source, both used as black boxes through their public APIs:
  * exporters: scikit-learn linear models and SVMs through skl2onnx with the exporters' default options (ZipMap on for classifiers,
    string class labels where the labels are strings) and with ZipMap off. The training data is synthetic (seeded normals), so every
    model and its numbers are ours to redistribute. Each export is also run as "core" case: only the ai.onnx.ml operator node of
    the model, with the model's input and the node's outputs, so the operator is checked even where the rest of the pipeline needs
    other operators.
  * hand-built graphs (onnx.helper) that cover every attribute, kernel, post transform, label kind and input type.

Run with the oracle venv (tools/requirements-oracles.txt):

    python tools/ml_oracle_linear.py [out_dir]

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
from onnx import TensorProto, helper

warnings.filterwarnings("ignore")
rng = np.random.default_rng(20261203)
cases = []
versions = {"onnxruntime": ort.__version__, "onnx": onnx.__version__, "numpy": np.__version__}
MINE = {"LinearRegressor", "LinearClassifier", "SVMClassifier", "SVMRegressor"}

NP = {
    "f32": (np.float32, TensorProto.FLOAT), "f64": (np.float64, TensorProto.DOUBLE), "i32": (np.int32, TensorProto.INT32),
    "i64": (np.int64, TensorProto.INT64),
}


def tensor(a):
    a = np.asarray(a, order="C")
    dt = [k for k, v in NP.items() if np.dtype(v[0]) == a.dtype][0]
    return {"dtype": dt, "shape": list(a.shape), "data": base64.b64encode(a.astype(a.dtype.newbyteorder("<")).tobytes()).decode()}


def encode_output(o):
    """A tensor, a tensor of strings, or the list of dicts ZipMap gives; the maps share their keys, in ONNX Runtime's order."""
    if isinstance(o, list):
        keys = list(o[0].keys()) if o else []
        for d in o:
            assert list(d.keys()) == keys, "the maps of one output must have the same keys in the same order"
        kt = "str" if keys and isinstance(keys[0], str) else "i64"
        return {"dtype": "maps", "keyType": kt, "rows": len(o), "keys": [k if kt == "str" else int(k) for k in keys],
                "values": [float(d[k]) for d in o for k in keys]}
    o = np.asarray(o)
    if o.dtype.kind in "OU":
        return {"dtype": "str", "shape": list(o.shape), "strings": [str(v) for v in o.reshape(-1)]}
    return tensor(o)


def ort_run(model, x):
    o = ort.SessionOptions()
    o.intra_op_num_threads = 1
    o.inter_op_num_threads = 1
    o.log_severity_level = 4
    s = ort.InferenceSession(model.SerializeToString(), sess_options=o, providers=["CPUExecutionProvider"])
    return s.run(None, {s.get_inputs()[0].name: x})


def with_ml_opset(model, v):
    m = onnx.ModelProto()
    m.CopyFrom(model)
    for o in m.opset_import:
        if o.domain == "ai.onnx.ml":
            o.version = v
    return m


def ops_of(model):
    return sorted({(n.domain + "::" if n.domain else "") + n.op_type for n in model.graph.node})


def record(name, model, x, outs, tol, source, notes, oracle):
    ml = [o.version for o in model.opset_import if o.domain == "ai.onnx.ml"]
    cases.append({
        "name": name, "source": source, "mlOpset": ml[0] if ml else 0, "tol": tol, "notes": notes, "oracle": oracle, "ops": ops_of(model),
        "model": base64.b64encode(model.SerializeToString()).decode(), "inputs": [tensor(x)], "outputs": [encode_output(o) for o in outs],
    })


def add(name, model, x, tol=1e-5, source="hand-built", notes="", oracle_model=None, oracle_x=None, variants=(1,)):
    """Runs ONNX Runtime on the model (or oracle_model, with oracle_x) and records the case at each ml opset in variants.
    The operators are the same in every ai.onnx.ml opset, so most cases run at opset 1 only and a few at 1 and 3."""
    ok = False
    for v in variants:
        m = with_ml_opset(model, v)
        om = with_ml_opset(oracle_model, v) if oracle_model is not None else m
        try:
            outs = ort_run(om, x if oracle_x is None else oracle_x)
        except Exception as e:  # not supported by ONNX Runtime: not a case
            print(f"skip {name} ml{v}: {str(e).splitlines()[0][:140]}", file=sys.stderr)
            continue
        record(f"{name}_ml{v}", m, x, outs, tol, source, notes, "ort")
        ok = True
    return ok


def add_spec(name, model, x, expected, tol=1e-5, notes=""):
    """A case whose expected outputs were computed here from the specification, not by ONNX Runtime."""
    record(f"{name}_ml1", model, x, expected, tol, "hand-built", notes, "spec")


# ---- model builders --------------------------------------------------------------------------------------------------------

def f32(v):
    return [float(np.float32(a)) for a in np.asarray(v, np.float32).ravel()]


def graph_model(node, xtype, outs, opset=1):
    g = helper.make_graph([node], "g", [helper.make_tensor_value_info("X", xtype, None)],
                          [helper.make_tensor_value_info(n, t, None) for n, t in outs])
    return helper.make_model(g, opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("ai.onnx.ml", opset)], ir_version=10)


def lin_reg(coef, icpt, targets, post="NONE", xt=TensorProto.FLOAT):
    at = dict(coefficients=f32(coef), targets=targets, post_transform=post)
    if icpt is not None:
        at["intercepts"] = f32(icpt)
    return graph_model(helper.make_node("LinearRegressor", ["X"], ["Y"], domain="ai.onnx.ml", **at), xt, [("Y", TensorProto.FLOAT)])


def lin_cls(coef, icpt, labels, post="NONE", multi=0, xt=TensorProto.FLOAT):
    at = dict(coefficients=f32(coef), post_transform=post, multi_class=multi)
    if icpt is not None:
        at["intercepts"] = f32(icpt)
    strs = isinstance(labels[0], str)
    at["classlabels_strings" if strs else "classlabels_ints"] = labels
    y = TensorProto.STRING if strs else TensorProto.INT64
    return graph_model(helper.make_node("LinearClassifier", ["X"], ["Y", "Z"], domain="ai.onnx.ml", **at), xt, [("Y", y), ("Z", TensorProto.FLOAT)])


def svm_cls(sv, coef, vpc, rho, labels, kernel="RBF", kp=(0.5, 0.0, 3.0), pa=None, pb=None, post="NONE", xt=TensorProto.FLOAT):
    at = dict(support_vectors=f32(sv), coefficients=f32(coef), vectors_per_class=[int(v) for v in vpc], rho=f32(rho), kernel_type=kernel,
              kernel_params=f32(kp), post_transform=post)
    if pa is not None:
        at["prob_a"], at["prob_b"] = f32(pa), f32(pb)
    strs = isinstance(labels[0], str)
    at["classlabels_strings" if strs else "classlabels_ints"] = labels
    y = TensorProto.STRING if strs else TensorProto.INT64
    return graph_model(helper.make_node("SVMClassifier", ["X"], ["Y", "Z"], domain="ai.onnx.ml", **at), xt, [("Y", y), ("Z", TensorProto.FLOAT)])


def svm_reg(sv, coef, rho, kernel="RBF", kp=(0.5, 0.0, 3.0), post="NONE", one_class=0, xt=TensorProto.FLOAT):
    at = dict(support_vectors=f32(sv), coefficients=f32(coef), rho=f32(rho), n_supports=len(coef), kernel_type=kernel, kernel_params=f32(kp),
              post_transform=post, one_class=one_class)
    return graph_model(helper.make_node("SVMRegressor", ["X"], ["Y"], domain="ai.onnx.ml", **at), xt, [("Y", TensorProto.FLOAT)])


def inputs(n, F, nan=0.0, dt=np.float32, scale=1.0):
    x = (rng.normal(size=(n, F)) * scale).astype(dt)
    if nan:
        x[rng.random(x.shape) < nan] = np.nan
    return x


def edge_rows(F, dt=np.float32):
    r = np.zeros((6, F), dt)
    r[1, :] = np.nan
    r[2, 0] = np.inf
    r[3, 0] = -np.inf
    r[4, :] = 1e30
    r[5, :] = np.float32(-0.0)
    return r


# ---- linear regressor ------------------------------------------------------------------------------------------------------

def linear_regressor_cases():
    for F in (1, 2, 5, 17, 70):
        for targets in (1, 2, 3, 7):
            W = rng.normal(size=(targets, F)) / np.sqrt(F)
            b = rng.normal(size=targets) * 0.3
            x = inputs(21, F)
            add(f"linreg_F{F}_T{targets}", lin_reg(W, b, targets), x, variants=(1, 3) if F == 5 or F == 4 or F == 3 else (1,))
    # no intercepts, one intercept per target given as zeros, large magnitudes (float accumulation order matters little at 1e-5)
    W = rng.normal(size=(3, 9))
    x = inputs(13, 9)
    add("linreg_nointercept", lin_reg(W, None, 3), x)
    add("linreg_1d_input", lin_reg(W[:1], [0.5], 1), x[0])
    add("linreg_empty_batch", lin_reg(W[:1], [0.5], 1), np.zeros((0, 9), np.float32))
    add("linreg_large_values", lin_reg(W * 1e3, [1e4, -1e4, 0.0], 3), x * 1e3, tol=1e-5)
    add("linreg_edge_rows", lin_reg(W, [0.1, 0.2, 0.3], 3), edge_rows(9))
    # post transforms over the targets of a row (ONNX Runtime applies them when there are two or more targets)
    for pt in ("LOGISTIC", "SOFTMAX", "SOFTMAX_ZERO", "PROBIT"):
        Wp = rng.normal(size=(3, 6)) * 0.3
        xp = inputs(15, 6) * 0.5
        add(f"linreg_post_{pt}", lin_reg(Wp, [0.3, 0.5, 0.6], 3, pt), xp, tol=5e-3 if pt == "PROBIT" else 1e-5)
    # SOFTMAX_ZERO with exact zeros: a target whose coefficients and intercept are zero
    Wz = np.vstack([rng.normal(size=(1, 4)), np.zeros((1, 4)), rng.normal(size=(1, 4))])
    add("linreg_post_SOFTMAX_ZERO_zeros", lin_reg(Wz, [0.2, 0.0, -0.1], 3, "SOFTMAX_ZERO"), inputs(12, 4))
    add("linreg_post_SOFTMAX_ZERO_allzero", lin_reg(np.zeros((2, 4)), [0.0, 0.0], 2, "SOFTMAX_ZERO"), inputs(3, 4))
    # input types: ONNX Runtime has no double or integer kernel for the regressor, so its reference is the float32 model on the same
    # values (small integers and float-representable doubles convert exactly)
    Wt = rng.normal(size=(2, 5))
    bt = [0.25, -0.5]
    xi = rng.integers(-5, 6, size=(11, 5))
    base = lin_reg(Wt, bt, 2)
    add("linreg_int32_input", lin_reg(Wt, bt, 2, xt=TensorProto.INT32), xi.astype(np.int32), oracle_model=base, oracle_x=xi.astype(np.float32))
    add("linreg_int64_input", lin_reg(Wt, bt, 2, xt=TensorProto.INT64), xi.astype(np.int64), oracle_model=base, oracle_x=xi.astype(np.float32))
    xd = inputs(11, 5).astype(np.float64)
    add("linreg_double_input", lin_reg(Wt, bt, 2, xt=TensorProto.DOUBLE), xd, oracle_model=base, oracle_x=xd.astype(np.float32))
    # one target with a post transform: ONNX Runtime ignores LOGISTIC, SOFTMAX and SOFTMAX_ZERO there (it applies PROBIT);
    # the specification applies them, so the expected values are computed here.
    W1 = rng.normal(size=(1, 4)) * 0.4
    x1 = inputs(9, 4) * 0.5
    s = (x1.astype(np.float64) @ np.asarray(f32(W1)).astype(np.float64).reshape(1, 4).T + float(np.float32(0.1))).astype(np.float32)
    add_spec("linreg_spec_one_target_LOGISTIC", lin_reg(W1, [0.1], 1, "LOGISTIC"), x1, [(1 / (1 + np.exp(-s.astype(np.float64)))).astype(np.float32)])
    add_spec("linreg_spec_one_target_SOFTMAX", lin_reg(W1, [0.1], 1, "SOFTMAX"), x1, [np.ones_like(s)])
    add("linreg_one_target_PROBIT", lin_reg(np.abs(W1) * 0.2, [0.4], 1, "PROBIT"), np.abs(x1) * 0.3, tol=5e-3)


# ---- linear classifier -----------------------------------------------------------------------------------------------------

def linear_classifier_cases():
    for F in (1, 3, 8, 40):
        for C in (2, 3, 5, 12):
            for rows1 in ((False, True) if C == 2 else (False,)):
                E = 1 if rows1 else C
                W = rng.normal(size=(E, F)) / np.sqrt(F)
                b = rng.normal(size=E) * 0.4
                x = inputs(23, F)
                labels = [int(v) for v in rng.permutation(C) * 3 - 4]
                tag = f"F{F}_C{C}{'_onerow' if rows1 else ''}"
                add(f"lincls_{tag}", lin_cls(W, b, labels), x, variants=(1, 3) if F == 5 or F == 4 or F == 3 else (1,))
    # post transforms for each form
    for pt in ("NONE", "LOGISTIC", "SOFTMAX", "SOFTMAX_ZERO", "PROBIT"):
        for C, rows1 in ((2, False), (3, False), (6, False), (2, True)):
            if pt == "PROBIT" and rows1:
                continue  # ONNX Runtime leaves part of a one-row binary PROBIT result unset; no oracle
            E = 1 if rows1 else C
            W = rng.normal(size=(E, 6)) * 0.25
            b = rng.uniform(0.2, 0.6, size=E)
            x = (rng.uniform(0.0, 0.6, size=(17, 6))).astype(np.float32)  # scores mostly in (0, 1): PROBIT is defined there
            add(f"lincls_post_{pt}_C{C}{'_onerow' if rows1 else ''}", lin_cls(W, b, list(range(C)), pt), x, tol=5e-3 if pt == "PROBIT" else 1e-5)
    # string labels
    for C, rows1 in ((2, True), (2, False), (4, False)):
        E = 1 if rows1 else C
        W = rng.normal(size=(E, 5))
        add(f"lincls_strings_C{C}{'_onerow' if rows1 else ''}", lin_cls(W, rng.normal(size=E), ["alpha", "βeta", "gamma delta", "", "ε"][:C]), inputs(14, 5))
    # multi_class has no effect on the scores (measured)
    W = rng.normal(size=(3, 4))
    add("lincls_multi_class_1", lin_cls(W, [0.1, 0.2, 0.3], [4, 5, 6], multi=1), inputs(9, 4))
    # input types
    for nm, dt, xt in (("double", np.float64, TensorProto.DOUBLE), ("int32", np.int32, TensorProto.INT32), ("int64", np.int64, TensorProto.INT64)):
        x = rng.integers(-4, 5, size=(15, 6)).astype(dt) if nm != "double" else inputs(15, 6).astype(np.float64)
        W = rng.normal(size=(3, 6))
        add(f"lincls_{nm}_input", lin_cls(W, [0.5, -0.5, 0.0], [0, 1, 2], xt=xt), x)
    # 1-D input, empty batch, edge rows, ties (the first of equal scores wins), exact zero scores
    W = rng.normal(size=(3, 4))
    add("lincls_1d_input", lin_cls(W, [0.1, 0.2, 0.3], [7, 8, 9]), inputs(1, 4)[0])
    add("lincls_empty_batch", lin_cls(W, [0.1, 0.2, 0.3], [7, 8, 9]), np.zeros((0, 4), np.float32))
    add("lincls_edge_rows", lin_cls(W, [0.1, 0.2, 0.3], [7, 8, 9]), edge_rows(4))
    add("lincls_edge_rows_onerow", lin_cls(W[:1], [0.1], [7, 8]), edge_rows(4))
    add("lincls_edge_rows_softmax", lin_cls(W, [0.1, 0.2, 0.3], [7, 8, 9], "SOFTMAX"), edge_rows(4))
    add("lincls_ties", lin_cls(np.vstack([W[0], W[0], W[1]]), [0.0, 0.0, -9.0], [1, 2, 3]), inputs(8, 4))
    add("lincls_zero_score_onerow", lin_cls(np.zeros((1, 4)), [0.0], [0, 1]), inputs(3, 4))
    # SOFTMAX_ZERO with zero scores, near-zero scores and a whole row of zeros
    Wz = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0]], np.float32)
    xz = np.array([[0.5, 0, 0, 0], [0, 0, 0, 0], [1e-8, 0, 0, 0], [2e-7, 0, 0, 0], [-1, -2, 0, 0], [3, 1, 0, 0], [-1e30, 0, 0, 0], [1e30, 0, 0, 0]], np.float32)
    add("lincls_softmax_zero_edges", lin_cls(Wz, [0.0, 0.0, 0.0], [0, 1, 2], "SOFTMAX_ZERO"), xz)
    # a larger problem
    W = rng.normal(size=(10, 150)) / 12
    add("lincls_wide", lin_cls(W, rng.normal(size=10) * 0.1, list(range(10)), "SOFTMAX"), inputs(20, 150))


# ---- SVM -------------------------------------------------------------------------------------------------------------------

def rand_svm(C, F, vpc=None, scale=1.0):
    vpc = list(vpc) if vpc is not None else [int(v) for v in rng.integers(1, 6, size=C)]
    T = sum(vpc)
    sv = rng.normal(size=(T, F))
    coef = rng.normal(size=(C - 1) * T) * scale / np.sqrt(T)
    rho = rng.normal(size=C * (C - 1) // 2) * 0.3
    return sv, coef, vpc, rho


def params(kernel, F):
    return {"LINEAR": (0.0, 0.0, 0.0), "RBF": (0.7 / F, 0.0, 0.0), "POLY": (0.5 / F, 0.5, 3.0), "SIGMOID": (0.5 / F, 0.1, 0.0)}[kernel]


def svm_classifier_cases():
    for kernel in ("LINEAR", "POLY", "RBF", "SIGMOID"):
        for C in (2, 3, 4, 7):
            for F in (1, 4, 19):
                sv, coef, vpc, rho = rand_svm(C, F)
                x = inputs(19, F)
                kp = params(kernel, F)
                add(f"svmcls_{kernel}_C{C}_F{F}", svm_cls(sv, coef, vpc, rho, list(range(C)), kernel, kp), x, variants=(1, 3) if F == 5 or F == 4 or F == 3 else (1,))
                if F == 4:
                    P = C * (C - 1) // 2
                    pa = -rng.uniform(0.5, 3.0, size=P)
                    pb = rng.normal(size=P) * 0.3
                    # ONNX Runtime's probability for two classes is not accurate (up to 5e-3 absolute, measured against the exact
                    # logistic); for more classes it matches LIBSVM's coupling to 1e-7.
                    add(f"svmcls_{kernel}_C{C}_prob", svm_cls(sv, coef, vpc, rho, [3 * i + 1 for i in range(C)], kernel, kp, pa, pb), x,
                        tol=1e-2 if C == 2 else 1e-5)
    # poly degrees
    for deg in (1.0, 2.0, 3.0, 5.0, 0.0, -1.0, 2.5):
        sv, coef, vpc, rho = rand_svm(3, 4)
        add(f"svmcls_POLY_degree_{deg}", svm_cls(sv, coef, vpc, rho, [0, 1, 2], "POLY", (0.3, 0.5, deg)), np.abs(inputs(15, 4)) + 0.5)
    # post transforms
    for pt in ("LOGISTIC", "SOFTMAX", "SOFTMAX_ZERO", "PROBIT"):
        for C in (2, 4):
            sv, coef, vpc, rho = rand_svm(C, 3)
            x = inputs(13, 3)
            P = C * (C - 1) // 2
            pa, pb = -rng.uniform(0.5, 2.0, size=P), rng.normal(size=P) * 0.2
            tol = 5e-3 if pt == "PROBIT" else 1e-5
            if pt == "PROBIT" and C == 2:
                continue  # ONNX Runtime leaves part of a two-class PROBIT result unset
            add(f"svmcls_post_{pt}_C{C}", svm_cls(sv, coef, vpc, rho, list(range(C)), "RBF", (0.4, 0, 0), None, None, pt), x, tol=tol)
            add(f"svmcls_post_{pt}_C{C}_prob", svm_cls(sv, coef, vpc, rho, list(range(C)), "RBF", (0.4, 0, 0), pa, pb, pt), x,
                tol=1e-2 if C == 2 else 5e-3 if pt == "PROBIT" else 1e-5)
    # string labels
    for C in (2, 3, 5):
        sv, coef, vpc, rho = rand_svm(C, 4)
        add(f"svmcls_strings_C{C}", svm_cls(sv, coef, vpc, rho, ["één", "two", "drei", "", "cinq"][:C], "RBF", (0.3, 0, 0)), inputs(12, 4))
    # a class without support vectors
    sv, coef, vpc, rho = rand_svm(4, 3, vpc=[3, 0, 2, 4])
    add("svmcls_empty_class", svm_cls(sv, coef, vpc, rho, [0, 1, 2, 3], "RBF", (0.3, 0, 0)), inputs(14, 3))
    sv, coef, vpc, rho = rand_svm(2, 3, vpc=[3, 0])
    add("svmcls_empty_class_binary", svm_cls(sv, coef, vpc, rho, [0, 1], "LINEAR"), inputs(14, 3))
    # input types
    sv, coef, vpc, rho = rand_svm(3, 5)
    for nm, dt, xt in (("double", np.float64, TensorProto.DOUBLE), ("int32", np.int32, TensorProto.INT32), ("int64", np.int64, TensorProto.INT64)):
        x = rng.integers(-3, 4, size=(11, 5)).astype(dt) if nm != "double" else inputs(11, 5).astype(np.float64)
        add(f"svmcls_{nm}_input", svm_cls(sv, coef, vpc, rho, [0, 1, 2], "RBF", (0.1, 0, 0), xt=xt), x)
    add("svmcls_1d_input", svm_cls(sv, coef, vpc, rho, [0, 1, 2], "RBF", (0.1, 0, 0)), inputs(1, 5)[0])
    add("svmcls_empty_batch", svm_cls(sv, coef, vpc, rho, [0, 1, 2], "RBF", (0.1, 0, 0)), np.zeros((0, 5), np.float32))
    for kernel in ("LINEAR", "RBF", "POLY", "SIGMOID"):
        add(f"svmcls_edge_rows_{kernel}", svm_cls(sv, coef, vpc, rho, [0, 1, 2], kernel, params(kernel, 5)), edge_rows(5))
    # boundary: a score of exactly zero is class 1 of the pair (one support vector per class, linear kernel)
    add("svmcls_zero_score", svm_cls([1.0, 3.0], [2.0, 5.0], [1, 1], [0.0], [10, 20], "LINEAR", (0, 0, 0)), np.array([[0.0], [1.0], [-1.0]], np.float32))
    # a larger model: 300 support vectors, 12 features, 3 classes, probabilities
    sv, coef, vpc, rho = rand_svm(3, 12, vpc=[120, 100, 80])
    P = 3
    add("svmcls_large_prob", svm_cls(sv, coef, vpc, rho, [0, 1, 2], "RBF", (0.05, 0, 0), -rng.uniform(1, 3, size=P), rng.normal(size=P) * 0.2),
        inputs(30, 12))


def svm_regressor_cases():
    for kernel in ("LINEAR", "POLY", "RBF", "SIGMOID"):
        for T, F in ((1, 1), (7, 3), (60, 12), (200, 5)):
            sv = rng.normal(size=(T, F))
            coef = rng.normal(size=T) / np.sqrt(T)
            add(f"svmreg_{kernel}_T{T}_F{F}", svm_reg(sv, coef, [0.2], kernel, params(kernel, F)), inputs(17, F), variants=(1, 3) if F == 5 or F == 4 or F == 3 else (1,))
    sv = rng.normal(size=(30, 4))
    coef = rng.normal(size=30) / 5
    for kernel in ("LINEAR", "RBF", "POLY", "SIGMOID"):
        add(f"svmreg_oneclass_{kernel}", svm_reg(sv, coef, [-0.1], kernel, params(kernel, 4), one_class=1), inputs(25, 4))
        add(f"svmreg_edge_rows_{kernel}", svm_reg(sv, coef, [0.1], kernel, params(kernel, 4)), edge_rows(4))
        add(f"svmreg_oneclass_edge_rows_{kernel}", svm_reg(sv, coef, [0.1], kernel, params(kernel, 4), one_class=1), edge_rows(4))
    add("svmreg_oneclass_zero_score", svm_reg([1.0, 3.0], [2.0, 5.0], [0.0], "LINEAR", (0, 0, 0), one_class=1), np.array([[0.0], [1.0], [-1.0]], np.float32))
    add("svmreg_1d_input", svm_reg(sv, coef, [0.1], "RBF", (0.2, 0, 0)), inputs(1, 4)[0])
    add("svmreg_empty_batch", svm_reg(sv, coef, [0.1], "RBF", (0.2, 0, 0)), np.zeros((0, 4), np.float32))
    for deg in (2.0, 3.0, 2.5, -1.0):
        add(f"svmreg_POLY_degree_{deg}", svm_reg(sv, coef, [0.1], "POLY", (0.3, 0.5, deg)), np.abs(inputs(9, 4)) + 0.5)
    base = svm_reg(sv, coef, [0.1], "RBF", (0.2, 0, 0))
    x = rng.integers(-3, 4, size=(9, 4))
    add("svmreg_int64_input", svm_reg(sv, coef, [0.1], "RBF", (0.2, 0, 0), xt=TensorProto.INT64), x.astype(np.int64), oracle_model=base, oracle_x=x.astype(np.float32))
    add("svmreg_int32_input", svm_reg(sv, coef, [0.1], "RBF", (0.2, 0, 0), xt=TensorProto.INT32), x.astype(np.int32), oracle_model=base, oracle_x=x.astype(np.float32))
    xd = inputs(9, 4).astype(np.float64)
    add("svmreg_double_input", svm_reg(sv, coef, [0.1], "RBF", (0.2, 0, 0), xt=TensorProto.DOUBLE), xd, oracle_model=base, oracle_x=xd.astype(np.float32))
    # post transforms: ONNX Runtime ignores them; the specification applies them to the score
    xs = inputs(9, 4)
    s = ort_run(svm_reg(sv, coef, [0.1], "RBF", (0.2, 0, 0)), xs)[0].astype(np.float64)
    add_spec("svmreg_spec_LOGISTIC", svm_reg(sv, coef, [0.1], "RBF", (0.2, 0, 0), "LOGISTIC"), xs, [(1 / (1 + np.exp(-s))).astype(np.float32)], tol=1e-5)
    add_spec("svmreg_spec_SOFTMAX", svm_reg(sv, coef, [0.1], "RBF", (0.2, 0, 0), "SOFTMAX"), xs, [np.ones_like(s, dtype=np.float32)])


# ---- exporter models -------------------------------------------------------------------------------------------------------

def core_model(onx, node):
    """The model of one operator node of an export, with the model's input and the node's outputs."""
    gin = {i.name: i for i in onx.graph.input}
    if node.input[0] not in gin:
        return None
    vi = gin[node.input[0]]
    kinds = {"Y": None}
    outs = []
    for i, name in enumerate(node.output):
        if node.op_type in ("LinearClassifier", "SVMClassifier"):
            strs = any(a.name == "classlabels_strings" for a in node.attribute)
            t = (TensorProto.STRING if strs else TensorProto.INT64) if i == 0 else TensorProto.FLOAT
        else:
            t = TensorProto.FLOAT
        outs.append(helper.make_tensor_value_info(name, t, None))
    n = onnx.NodeProto()
    n.CopyFrom(node)
    g = helper.make_graph([n], "core", [helper.make_tensor_value_info(node.input[0], vi.type.tensor_type.elem_type, None)], outs)
    return helper.make_model(g, opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("ai.onnx.ml", 1)], ir_version=10)


def exporters():
    import sklearn
    import skl2onnx
    from sklearn import linear_model as lm
    from sklearn import svm
    from sklearn.multiclass import OneVsRestClassifier
    versions["scikit-learn"] = sklearn.__version__
    versions["skl2onnx"] = skl2onnx.__version__
    src = f"skl2onnx {skl2onnx.__version__}, scikit-learn {sklearn.__version__}"
    F = 6
    X = rng.normal(size=(240, F)).astype(np.float32)
    ybin = ((X[:, 0] + X[:, 1] * X[:, 2]) > 0.2).astype(int)
    ymul = (X[:, 0] > 0.4).astype(int) + (X[:, 1] > 0.1).astype(int)
    yreg = (X[:, 0] * 2 - X[:, 1] + 0.3 * X[:, 2] * X[:, 3]).astype(np.float32)
    yreg2 = np.stack([yreg, X[:, 4] - X[:, 0]], axis=1).astype(np.float32)
    names = np.array(["setosa", "versicolor", "virginica"])
    xin = inputs(40, F)

    clf = [
        ("LogisticRegression", lambda: lm.LogisticRegression(max_iter=200)),
        ("LogisticRegressionCV", lambda: lm.LogisticRegressionCV(max_iter=200, cv=3)),
        ("OneVsRest_LogisticRegression", lambda: OneVsRestClassifier(lm.LogisticRegression(max_iter=200))),
        ("SGDClassifier", lambda: lm.SGDClassifier(random_state=1)),
        ("SGDClassifier_log", lambda: lm.SGDClassifier(loss="log_loss", random_state=1)),
        ("Perceptron", lambda: lm.Perceptron(random_state=1)),
        ("PassiveAggressiveClassifier", lambda: lm.PassiveAggressiveClassifier(random_state=1)),
        ("RidgeClassifier", lambda: lm.RidgeClassifier()),
        ("RidgeClassifierCV", lambda: lm.RidgeClassifierCV()),
        ("LinearSVC", lambda: svm.LinearSVC(max_iter=2000)),
        ("SVC_rbf", lambda: svm.SVC(random_state=1)),
        ("SVC_rbf_prob", lambda: svm.SVC(probability=True, random_state=1)),
        ("SVC_linear", lambda: svm.SVC(kernel="linear", random_state=1)),
        ("SVC_linear_prob", lambda: svm.SVC(kernel="linear", probability=True, random_state=1)),
        ("SVC_poly", lambda: svm.SVC(kernel="poly", random_state=1)),
        ("SVC_poly_prob", lambda: svm.SVC(kernel="poly", probability=True, random_state=1)),
        ("SVC_sigmoid", lambda: svm.SVC(kernel="sigmoid", random_state=1)),
        ("SVC_sigmoid_prob", lambda: svm.SVC(kernel="sigmoid", probability=True, random_state=1)),
        ("NuSVC", lambda: svm.NuSVC(nu=0.1, random_state=1)),
        ("NuSVC_prob", lambda: svm.NuSVC(nu=0.1, probability=True, random_state=1)),
    ]
    reg = [
        ("LinearRegression", lambda: lm.LinearRegression()), ("Ridge", lambda: lm.Ridge()), ("RidgeCV", lambda: lm.RidgeCV()),
        ("Lasso", lambda: lm.Lasso(alpha=0.01)), ("ElasticNet", lambda: lm.ElasticNet(alpha=0.01)), ("SGDRegressor", lambda: lm.SGDRegressor(random_state=1)),
        ("PassiveAggressiveRegressor", lambda: lm.PassiveAggressiveRegressor(random_state=1)), ("BayesianRidge", lambda: lm.BayesianRidge()),
        ("ARDRegression", lambda: lm.ARDRegression()), ("HuberRegressor", lambda: lm.HuberRegressor()), ("Lars", lambda: lm.Lars()),
        ("LassoLars", lambda: lm.LassoLars(alpha=0.01)), ("OrthogonalMatchingPursuit", lambda: lm.OrthogonalMatchingPursuit()),
        ("TheilSenRegressor", lambda: lm.TheilSenRegressor(random_state=1)), ("RANSACRegressor", lambda: lm.RANSACRegressor(random_state=1)),
        ("QuantileRegressor", lambda: lm.QuantileRegressor(alpha=0.001)), ("LinearSVR", lambda: svm.LinearSVR(max_iter=5000, random_state=1)),
        ("SVR_rbf", lambda: svm.SVR()), ("SVR_linear", lambda: svm.SVR(kernel="linear")), ("SVR_poly", lambda: svm.SVR(kernel="poly")),
        ("SVR_sigmoid", lambda: svm.SVR(kernel="sigmoid")), ("NuSVR", lambda: svm.NuSVR()),
    ]

    def convert(m, zipmap, ml):
        options = {id(m): {"zipmap": False}} if (not zipmap and hasattr(m, "predict_proba")) else None
        return skl2onnx.to_onnx(m, X[:1], options=options, target_opset={"": 17, "ai.onnx.ml": ml})

    def emit(tag, onx, x, core=True):
        if not any(n.op_type in MINE for n in onx.graph.node):
            return  # an export built from MatMul, Add and ArgMax uses none of these operators
        # the whole export, and each of my operators alone on the model's input
        # Binary probabilities: ONNX Runtime's logistic is only good to 5e-3 there. A linear one-class SVM scores near zero by cancelling
        # large terms, and ONNX Runtime sums them in float32 (errors of 2e-6 on scores of 5e-4); the library sums in double.
        tol = 1e-2 if ("SVC" in tag and "prob" in tag and "multi" not in tag) or "OneClassSVM_linear" in tag else 1e-5
        add(tag, onx, x, tol=tol, source=src, variants=(1,))
        for n in onx.graph.node if core else []:
            if n.op_type in MINE and n.domain == "ai.onnx.ml":
                core = core_model(onx, n)
                if core is not None:
                    add(f"core_{tag}_{n.op_type}", core, x, tol=tol, source=src, variants=(1,))

    for name, make in clf:
        for kind, y in (("bin", ybin), ("multi", ymul)):
            for lab in ("int", "str"):
                if lab == "str" and name not in ("LogisticRegression", "OneVsRest_LogisticRegression", "RidgeClassifier", "LinearSVC", "SVC_rbf", "SVC_rbf_prob"):
                    continue
                yy = y if lab == "int" else names[y]
                try:
                    m = make().fit(*((X[:100], yy[:100]) if "SV" in name else (X, yy)))
                except Exception as e:
                    print(f"skip fit {name} {kind}: {str(e).splitlines()[0][:100]}", file=sys.stderr)
                    continue
                for zipmap in (True, False):
                    tag = f"skl_{name}_{kind}_{lab}{'' if zipmap else '_nozipmap'}"
                    try:
                        onx = convert(m, zipmap, 1)
                    except Exception as e:
                        print(f"skip {tag}: {str(e).splitlines()[0][:100]}", file=sys.stderr)
                        continue
                    # the operator alone on the model's input: with ZipMap on (the default), and for strings only for a few estimators
                    emit(tag, onx, xin, core=zipmap and (lab == "int" or name in ("LogisticRegression", "LinearSVC", "SVC_rbf_prob")))
    for name, make in reg:
        for kind, y in (("1t", yreg), ("2t", yreg2)):
            if kind == "2t" and name not in ("LinearRegression", "Ridge", "Lasso", "ElasticNet", "RidgeCV", "LinearSVR_x"):
                continue
            try:
                m = make().fit(*((X[:100], y[:100]) if "SV" in name else (X, y)))
            except Exception as e:
                print(f"skip fit {name} {kind}: {str(e).splitlines()[0][:100]}", file=sys.stderr)
                continue
            tag = f"skl_{name}_{kind}"
            try:
                onx = convert(m, True, 1)
            except Exception as e:
                print(f"skip {tag}: {str(e).splitlines()[0][:100]}", file=sys.stderr)
                continue
            emit(tag, onx, xin)
    for name, m in (("OneClassSVM_rbf", svm.OneClassSVM(nu=0.2)), ("OneClassSVM_linear", svm.OneClassSVM(kernel="linear", nu=0.2)),
                    ("OneClassSVM_poly", svm.OneClassSVM(kernel="poly", nu=0.2)), ("OneClassSVM_sigmoid", svm.OneClassSVM(kernel="sigmoid", nu=0.2))):
        m.fit(X[:100])
        tag = f"skl_{name}"
        try:
            emit(tag, convert(m, True, 1), xin)
        except Exception as e:
            print(f"skip {tag}: {str(e).splitlines()[0][:100]}", file=sys.stderr)


def write_smoke(out):
    """Two small core models with their ONNX Runtime outputs for the NativeAOT and browser smoke apps (tests/AotSmoke): a support vector
    classifier with probabilities, and a linear classifier with string labels."""
    import struct
    by_name = {c["name"]: c for c in cases}
    for name, stem in (("core_skl_SVC_rbf_prob_multi_int_SVMClassifier_ml1", "svm_classifier"),
                       ("core_skl_LogisticRegression_multi_str_LinearClassifier_ml1", "linear_classifier_string")):
        c = by_name[name]
        raw = base64.b64decode(c["inputs"][0]["data"])
        doc = {"shape": c["inputs"][0]["shape"], "input": list(struct.unpack("<%df" % (len(raw) // 4), raw)),
               "note": f"{c['source']}; synthetic data; outputs from ONNX Runtime {ort.__version__}"}
        o0, o1 = c["outputs"]
        if o0["dtype"] == "str":
            doc["labels"] = o0["strings"]
        else:
            r0 = base64.b64decode(o0["data"])
            doc["labels"] = list(struct.unpack("<%dq" % (len(r0) // 8), r0))
        r1 = base64.b64decode(o1["data"])
        doc["scores"] = list(struct.unpack("<%df" % (len(r1) // 4), r1))
        doc["scoreShape"] = o1["shape"]
        with open(os.path.join(out, stem + ".onnx"), "wb") as f:
            f.write(base64.b64decode(c["model"]))
        with open(os.path.join(out, stem + ".json"), "w") as f:
            json.dump(doc, f)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "testdata", "ops-ml")
    os.makedirs(out, exist_ok=True)
    linear_regressor_cases()
    linear_classifier_cases()
    svm_classifier_cases()
    svm_regressor_cases()
    exporters()
    write_smoke(out)
    path = os.path.join(out, "linear-svm.json.gz")
    with gzip.GzipFile(path, "wb", mtime=0) as f:
        f.write(json.dumps({"oracle": versions, "cases": cases}, separators=(",", ":")).encode())
    print(f"{len(cases)} cases, {os.path.getsize(path)} bytes -> {path}; {versions}")


if __name__ == "__main__":
    main()
