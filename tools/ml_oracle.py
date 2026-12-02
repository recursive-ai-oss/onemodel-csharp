#!/usr/bin/env python3
"""Generates the oracle cases for the ai.onnx.ml tree-ensemble operators: small models, seeded inputs and the outputs ONNX Runtime
gives for them. tests/OneModel.Tests/Graph/Operators/Ml runs the same models through the library and compares. Output:
testdata/ops-ml/cases.json.gz, in the format of tools/ops_coverage_oracle.py but with a list of outputs per case ("tol" is the
scaled error allowed, max|ours-ref| / max|ref|, 0 = bit-equal; integer outputs must be equal).

Models come from two kinds of source, both used as black boxes through their public APIs:
  * exporters: scikit-learn trees, forests and gradient boosting through skl2onnx; XGBoost and LightGBM through onnxmltools. The
    training data is synthetic (seeded normals), so every model and its numbers are ours to redistribute.
  * hand-built graphs (onnx.helper) that cover every attribute, node mode, aggregate function and post transform.

Run with the oracle venv (tools/requirements-oracles.txt):

    python tools/ml_oracle.py [out_dir]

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
rng = np.random.default_rng(20261202)
cases = []
versions = {"onnxruntime": ort.__version__, "onnx": onnx.__version__, "numpy": np.__version__}

NP = {
    "f32": (np.float32, TensorProto.FLOAT), "f64": (np.float64, TensorProto.DOUBLE), "i32": (np.int32, TensorProto.INT32),
    "i64": (np.int64, TensorProto.INT64),
}
ETYPE = {np.dtype(v[0]): v[1] for v in NP.values()}


def tensor(a):
    a = np.asarray(a, order="C")
    dt = [k for k, v in NP.items() if np.dtype(v[0]) == a.dtype][0]
    return {"dtype": dt, "shape": list(a.shape), "data": base64.b64encode(a.astype(a.dtype.newbyteorder("<")).tobytes()).decode()}


def ort_run(model, x):
    o = ort.SessionOptions()
    o.intra_op_num_threads = 1
    o.inter_op_num_threads = 1
    o.log_severity_level = 4
    s = ort.InferenceSession(model.SerializeToString(), sess_options=o, providers=["CPUExecutionProvider"])
    return s.run(None, {s.get_inputs()[0].name: x})


def add(name, model, x, tol=1e-6, source="hand-built", notes="", oracle_model=None):
    """Runs ONNX Runtime on the model and records the case. Skips (and says so) when ONNX Runtime refuses it."""
    try:
        outs = ort_run(oracle_model or model, x)
    except Exception as e:  # not supported by ONNX Runtime: not a case
        print(f"skip {name}: {str(e).splitlines()[0][:120]}", file=sys.stderr)
        return False
    ml = [o.version for o in model.opset_import if o.domain == "ai.onnx.ml"]
    if "probit" in name.lower():
        # ONNX Runtime's PROBIT is an approximation with up to 0.2% relative error in the tails (measured against the exact
        # inverse normal distribution); ours is accurate to 1e-15, so the tolerance is that of ONNX Runtime's approximation.
        tol = max(tol, 5e-3)
        notes = notes or "probit: tolerance is ONNX Runtime's approximation error"
    if source != "hand-built" and ml == [1]:
        m3 = onnx.ModelProto()
        m3.CopyFrom(model)
        for o in m3.opset_import:
            if o.domain == "ai.onnx.ml":
                o.version = 3
        add(name + "_ml3", m3, x, tol, source, notes, oracle_model=m3)
    cases.append({
        "name": name, "source": source, "mlOpset": ml[0] if ml else 0, "tol": tol, "notes": notes,
        "model": base64.b64encode(model.SerializeToString()).decode(), "inputs": [tensor(x)], "outputs": [tensor(o) for o in outs],
    })
    return True


# ---- hand-built trees -------------------------------------------------------------------------------------------------------
# A tree is nested tuples: ('n', feature, mode, threshold, true_subtree, false_subtree, missing_tracks_true) or ('l', [(target, weight)]).

def N(feat, mode, thr, t, f, mv=0):
    return ("n", feat, mode, thr, t, f, mv)


def L(*votes):
    return ("l", list(votes))


def flat(trees):
    A = {k: [] for k in ["treeids", "nodeids", "featureids", "modes", "values", "truenodeids", "falsenodeids", "mv"]}
    votes = []
    for ti, tr in enumerate(trees):
        nid = [0]

        def build(n):
            my = nid[0]
            nid[0] += 1
            i = len(A["nodeids"])
            A["treeids"].append(ti)
            A["nodeids"].append(my)
            if n[0] == "l":
                A["featureids"].append(0); A["modes"].append("LEAF"); A["values"].append(0.0)
                A["truenodeids"].append(0); A["falsenodeids"].append(0); A["mv"].append(0)
                for (c, w) in n[1]:
                    votes.append((ti, my, c, float(w)))
            else:
                _, feat, mode, thr, t, f, mv = n
                A["featureids"].append(feat); A["modes"].append(mode); A["values"].append(float(thr))
                A["truenodeids"].append(-1); A["falsenodeids"].append(-1); A["mv"].append(mv)
                tid = build(t)
                fid = build(f)
                A["truenodeids"][i] = tid
                A["falsenodeids"][i] = fid
            return my

        build(tr)
    return A, votes


def legacy_model(kind, trees, xshape, xtype=TensorProto.FLOAT, opset=1, n_targets=1, labels=None, attrs=None, as_tensor=False):
    A, votes = flat(trees)
    at = dict(nodes_treeids=A["treeids"], nodes_nodeids=A["nodeids"], nodes_featureids=A["featureids"], nodes_modes=A["modes"],
              nodes_truenodeids=A["truenodeids"], nodes_falsenodeids=A["falsenodeids"], nodes_missing_value_tracks_true=A["mv"])
    tt = TensorProto.FLOAT if as_tensor == "float" else TensorProto.DOUBLE
    ndt = np.float32 if as_tensor == "float" else np.float64
    if as_tensor:
        at["nodes_values_as_tensor"] = helper.make_tensor("nv", tt, [len(A["values"])], np.array(A["values"], ndt))
    else:
        at["nodes_values"] = [float(np.float32(v)) for v in A["values"]]
    pre = "target" if kind == "reg" else "class"
    at[pre + "_treeids"] = [v[0] for v in votes]
    at[pre + "_nodeids"] = [v[1] for v in votes]
    at[pre + "_ids"] = [v[2] for v in votes]
    if as_tensor:
        at[pre + "_weights_as_tensor"] = helper.make_tensor("w", tt, [len(votes)], np.array([v[3] for v in votes], ndt))
    else:
        at[pre + "_weights"] = [float(np.float32(v[3])) for v in votes]
    if kind == "reg":
        at["n_targets"] = n_targets
        op, outs = "TreeEnsembleRegressor", ["Y"]
        oinfo = [helper.make_tensor_value_info("Y", TensorProto.FLOAT, None)]
    else:
        at["classlabels_int64s"] = labels
        op, outs = "TreeEnsembleClassifier", ["Y", "Z"]
        oinfo = [helper.make_tensor_value_info("Y", TensorProto.INT64, None), helper.make_tensor_value_info("Z", TensorProto.FLOAT, None)]
    for k, v in (attrs or {}).items():
        if v is not None:
            at[k] = v
    node = helper.make_node(op, ["X"], outs, domain="ai.onnx.ml", **at)
    g = helper.make_graph([node], "g", [helper.make_tensor_value_info("X", xtype, list(xshape))], oinfo)
    return helper.make_model(g, opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("ai.onnx.ml", opset)], ir_version=10)


def rtree(depth, nclass, F, classes, nvotes, wsign, modes=("BRANCH_LEQ", "BRANCH_LT", "BRANCH_GTE", "BRANCH_GT"), mvprob=0.0):
    if depth == 0 or rng.random() < 0.25:
        return L(*[(int(rng.choice(classes)), float(np.float32(rng.uniform(0 if wsign == "pos" else -1, 1)))) for _ in range(nvotes)])
    return N(int(rng.integers(F)), str(rng.choice(modes)), float(np.float32(rng.normal())),
             rtree(depth - 1, nclass, F, classes, nvotes, wsign, modes, mvprob), rtree(depth - 1, nclass, F, classes, nvotes, wsign, modes, mvprob),
             int(rng.random() < mvprob))


def inputs(n, F, nan=0.08, dt=np.float32):
    x = rng.normal(size=(n, F)).astype(dt)
    x[rng.random(x.shape) < nan] = np.nan
    return x


# ---- exporter models -------------------------------------------------------------------------------------------------------

def exporters():
    from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor)
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
    import skl2onnx
    import sklearn
    versions["scikit-learn"] = sklearn.__version__
    versions["skl2onnx"] = skl2onnx.__version__
    X = rng.normal(size=(300, 6)).astype(np.float32)
    X[:, 3] = np.round(X[:, 3] * 2) / 2
    ybin = ((X[:, 0] + X[:, 1] * X[:, 2]) > 0.2).astype(int)
    ymul = (X[:, 0] > 0.4).astype(int) + (X[:, 1] > 0.1).astype(int)
    yreg = (X[:, 0] * 2 - X[:, 1] + 0.3 * X[:, 2] * X[:, 3]).astype(np.float32)
    yreg2 = np.stack([yreg, X[:, 4] - X[:, 0]], axis=1).astype(np.float32)
    xin = inputs(48, 6)
    xin_clean = inputs(48, 6, nan=0.0)
    models = [
        ("DecisionTreeRegressor", DecisionTreeRegressor(max_depth=5, random_state=1), yreg),
        ("DecisionTreeRegressor_2targets", DecisionTreeRegressor(max_depth=4, random_state=1), yreg2),
        ("RandomForestRegressor", RandomForestRegressor(n_estimators=8, max_depth=4, random_state=1), yreg),
        ("RandomForestRegressor_2targets", RandomForestRegressor(n_estimators=6, max_depth=4, random_state=1), yreg2),
        ("GradientBoostingRegressor", GradientBoostingRegressor(n_estimators=10, max_depth=3, random_state=1), yreg),
        ("DecisionTreeClassifier_binary", DecisionTreeClassifier(max_depth=4, random_state=1), ybin),
        ("DecisionTreeClassifier_multi", DecisionTreeClassifier(max_depth=4, random_state=1), ymul),
        ("RandomForestClassifier_binary", RandomForestClassifier(n_estimators=8, max_depth=4, random_state=1), ybin),
        ("RandomForestClassifier_multi", RandomForestClassifier(n_estimators=8, max_depth=4, random_state=1), ymul),
        ("GradientBoostingClassifier_binary", GradientBoostingClassifier(n_estimators=8, max_depth=3, random_state=1), ybin),
        ("GradientBoostingClassifier_multi", GradientBoostingClassifier(n_estimators=6, max_depth=3, random_state=1), ymul),
    ]
    Xtrain = np.nan_to_num(X)
    for name, m, y in models:
        m.fit(Xtrain, y)
        for ml in (1, 3):
            options = {id(m): {"zipmap": False}} if hasattr(m, "predict_proba") else None
            try:
                onx = skl2onnx.to_onnx(m, Xtrain[:1], options=options, target_opset={"": 17, "ai.onnx.ml": ml})
            except Exception as e:
                print(f"skip {name} ml{ml}: {str(e).splitlines()[0][:100]}", file=sys.stderr)
                continue
            got = [o.version for o in onx.opset_import if o.domain == "ai.onnx.ml"]
            tag = f"skl2onnx_{name}_ml{got[0] if got else ml}"
            if any(c["name"] == tag for c in cases):
                continue
            # skl2onnx sends NaN through the trees as "missing"; ONNX Runtime is the oracle for what that does, so NaN rows are included.
            add(tag, onx, xin, 1e-5, source=f"skl2onnx {skl2onnx.__version__}, scikit-learn {sklearn.__version__}")
            add(tag + "_nonan", onx, xin_clean, 1e-5, source=f"skl2onnx {skl2onnx.__version__}, scikit-learn {sklearn.__version__}")

    try:
        import xgboost as xgb
        from onnxmltools import convert_xgboost
        from onnxmltools.convert.common.data_types import FloatTensorType
        import onnxmltools
        versions["xgboost"] = xgb.__version__
        versions["onnxmltools"] = onnxmltools.__version__
        src = f"onnxmltools {onnxmltools.__version__}, xgboost {xgb.__version__}"
        for name, m, y in [
            ("XGBRegressor", xgb.XGBRegressor(n_estimators=12, max_depth=3, random_state=1), yreg),
            ("XGBClassifier_binary", xgb.XGBClassifier(n_estimators=12, max_depth=3, random_state=1), ybin),
            ("XGBClassifier_multi", xgb.XGBClassifier(n_estimators=8, max_depth=3, random_state=1), ymul),
            ("XGBRegressor_gamma_base", xgb.XGBRegressor(n_estimators=6, max_depth=3, random_state=1, base_score=0.7), yreg),
        ]:
            m.fit(X, y)  # XGBoost trains on the NaN rows itself
            onx = convert_xgboost(m, initial_types=[("input", FloatTensorType([None, 6]))], target_opset=15)
            add(f"onnxmltools_{name}", onx, xin, 1e-5, source=src)
            add(f"onnxmltools_{name}_nonan", onx, xin_clean, 1e-5, source=src)
    except Exception as e:
        print(f"skip xgboost cases: {e}", file=sys.stderr)

    try:
        import lightgbm as lgb
        from onnxmltools import convert_lightgbm
        from onnxmltools.convert.common.data_types import FloatTensorType
        import onnxmltools
        versions["lightgbm"] = lgb.__version__
        src = f"onnxmltools {onnxmltools.__version__}, lightgbm {lgb.__version__}"
        for name, m, y in [
            ("LGBMRegressor", lgb.LGBMRegressor(n_estimators=10, num_leaves=8, verbose=-1, random_state=1), yreg),
            ("LGBMClassifier_binary", lgb.LGBMClassifier(n_estimators=10, num_leaves=8, verbose=-1, random_state=1), ybin),
            ("LGBMClassifier_multi", lgb.LGBMClassifier(n_estimators=6, num_leaves=6, verbose=-1, random_state=1), ymul),
        ]:
            m.fit(X, y)
            onx = convert_lightgbm(m, initial_types=[("input", FloatTensorType([None, 6]))], target_opset=15, zipmap=False)
            add(f"onnxmltools_{name}", onx, xin, 1e-5, source=src)
            add(f"onnxmltools_{name}_nonan", onx, xin_clean, 1e-5, source=src)
    except Exception as e:
        print(f"skip lightgbm cases: {e}", file=sys.stderr)


# ---- hand-built cases ------------------------------------------------------------------------------------------------------

def legacy_cases():
    F = 3
    # Node modes and missing values: one split per mode on a column with NaN, with and without missing_value_tracks_true.
    xs = np.array([[np.nan], [-1.0], [0.0], [0.5], [1.0], [1.5]], np.float32)
    for mode in ["BRANCH_LEQ", "BRANCH_LT", "BRANCH_GTE", "BRANCH_GT", "BRANCH_EQ", "BRANCH_NEQ"]:
        for mv in (0, 1):
            tree = N(0, mode, 1.0, L((0, 1.0)), L((0, 2.0)), mv)
            add(f"reg_mode_{mode}_mv{mv}", legacy_model("reg", [tree], xs.shape), xs, 0.0)
    # aggregate functions over several trees with several targets, base values, targets nobody votes for
    for agg in ["SUM", "AVERAGE", "MIN", "MAX"]:
        for nt, bv in [(1, None), (1, [0.5]), (2, [0.5, 0.25]), (3, [0.5, 0.25, 0.125]), (3, None)]:
            trees = [rtree(3, nt, F, list(range(min(nt, 2))), 1, "mix") for _ in range(5)]
            x = inputs(40, F)
            add(f"reg_{agg}_t{nt}_{'bv' if bv else 'nobv'}", legacy_model("reg", trees, x.shape, n_targets=nt,
                                                                              attrs={"aggregate_function": agg, "base_values": bv}), x, 1e-6)
    # post transforms on regressors (applied to the targets of a row)
    for pt in ["NONE", "LOGISTIC", "SOFTMAX", "SOFTMAX_ZERO", "PROBIT"]:
        trees = [rtree(3, 3, F, [0, 1, 2], 1, "pos") for _ in range(4)]
        x = inputs(30, F)
        trees = [N(0, "BRANCH_LT", 0.0, L((0, 0.25), (1, 0.5), (2, 0.0)), L((0, 0.75), (1, 0.125), (2, 0.5)))] + trees
        add(f"reg_post_{pt}", legacy_model("reg", trees, x.shape, n_targets=3, attrs={"post_transform": pt}), x, 1e-5)
    # input types: double (compared in double), integers (int models: ONNX Runtime refuses them, so none here)
    x = inputs(30, F, dt=np.float64)
    tr = [rtree(3, 1, F, [0], 1, "mix") for _ in range(4)]
    add("reg_double_input", legacy_model("reg", tr, x.shape, xtype=TensorProto.DOUBLE), x, 1e-6)
    add("reg_double_as_tensor", legacy_model("reg", tr, x.shape, xtype=TensorProto.DOUBLE, opset=3, as_tensor="double"), x, 1e-6)
    xf = inputs(30, F)
    trf = [rtree(3, 1, F, [0], 1, "mix") for _ in range(4)]
    add("reg_float_as_tensor", legacy_model("reg", trf, xf.shape, opset=3, as_tensor="float", attrs={"base_values_as_tensor": helper.make_tensor("b", TensorProto.FLOAT, [1], np.array([0.25], np.float32))}), xf, 1e-6)
    trc = [rtree(3, 3, F, [0, 1, 2], 2, "pos") for _ in range(4)] + [L((0, 0.125))]
    add("cls_float_as_tensor", legacy_model("cls", trc, xf.shape, opset=3, as_tensor="float", labels=[0, 1, 2], attrs={"post_transform": "SOFTMAX"}), xf, 1e-5)
    add("cls_double_as_tensor", legacy_model("cls", trc, x.shape, xtype=TensorProto.DOUBLE, opset=3, as_tensor="double", labels=[0, 1, 2], attrs={"post_transform": "LOGISTIC"}), x, 1e-5)
    # a double input meeting a float threshold of 0.1: compared as doubles
    thr = float(np.float32(0.1))
    xd = np.array([[0.1], [thr], [0.2]], np.float64)
    for mode in ["BRANCH_LT", "BRANCH_LEQ"]:
        add(f"reg_double_threshold_{mode}", legacy_model("reg", [N(0, mode, thr, L((0, 1.0)), L((0, 2.0)))], xd.shape, xtype=TensorProto.DOUBLE), xd, 0.0)
    # float32 accumulation order: 1e8 + 1 - 1e8 in tree order
    x1 = np.zeros((2, 1), np.float32)
    for order in ([1e8, 1.0, -1e8], [1.0, 1e8, -1e8], [-1e8, 1e8, 1.0]):
        add(f"reg_accumulation_{'_'.join(str(int(v)) for v in order)}", legacy_model("reg", [L((0, v)) for v in order], x1.shape), x1, 0.0)
    # a tree that is a single leaf, a 1-D input, an empty batch, a tree whose nodes are listed in preorder with larger ids
    add("reg_leaf_only_tree", legacy_model("reg", [L((0, 3.0)), L((0, 4.0))], (2, 1)), x1, 0.0)
    add("reg_input_1d", legacy_model("reg", [N(0, "BRANCH_LT", 0.0, L((0, 1.0)), L((0, 2.0)))], (3,)), np.array([-1, 0, 1], np.float32)[:3], 0.0)
    add("reg_empty_batch", legacy_model("reg", [N(0, "BRANCH_LT", 0.0, L((0, 1.0)), L((0, 2.0)))], (0, 1)), np.zeros((0, 1), np.float32), 0.0)

    # classifiers
    for C in (3, 5):
        for pt in ["NONE", "LOGISTIC", "SOFTMAX", "SOFTMAX_ZERO", "PROBIT"]:
            for bvk in ("none", "full"):
                for ws in ("pos", "mix"):
                    trees = [rtree(3, C, F, list(range(C)), 2, ws) for _ in range(4)]
                    bv = None if bvk == "none" else [float(np.float32(rng.normal() * 0.3)) for _ in range(C)]
                    labels = [int(v) for v in rng.permutation(C) + 3] if ws == "mix" else list(range(C))
                    x = inputs(30, F)
                    # every row must score some class: with no base values give the root path a vote for class 0 in every leaf
                    if bv is None:
                        trees.append(L((0, 0.125)))
                    add(f"cls_C{C}_{pt}_{bvk}_{ws}", legacy_model("cls", trees, x.shape, labels=labels, attrs={"post_transform": pt, "base_values": bv}), x, 1e-5)
    # the binary form the exporters write: one score per leaf for class 0
    # (PROBIT is left out here: ONNX Runtime leaves the second score of a binary PROBIT classifier unset.)
    for pt in ["NONE", "LOGISTIC", "SOFTMAX", "SOFTMAX_ZERO"]:
        for ws in ("pos", "mix"):
            for bvk in ("none", "one"):
                trees = [rtree(3, 2, F, [0], 1, ws) for _ in range(4)]
                bv = [0.2] if bvk == "one" else None
                x = inputs(30, F)
                add(f"cls_binary_{pt}_{ws}_{bvk}", legacy_model("cls", trees, x.shape, labels=[0, 1] if ws == "pos" else [-5, 9],
                                                                  attrs={"post_transform": pt, "base_values": bv}), x, 1e-5)
    # thresholds on the second class's score for the label (0.5 for probabilities, 0 otherwise), with scores right on them
    xs = np.arange(9, dtype=np.float32).reshape(-1, 1)

    def chain(vals):
        t = L((0, vals[-1]))
        for k in range(len(vals) - 2, -1, -1):
            t = N(0, "BRANCH_LT", k + 0.5, L((0, vals[k])), t)
        return [t]

    add("cls_binary_threshold_mixed", legacy_model("cls", chain([-0.5, -0.25, 0.0, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5]), xs.shape, labels=[0, 1]), xs, 1e-6)
    add("cls_binary_threshold_pos", legacy_model("cls", chain([0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 0.1, 0.4, 0.6]), xs.shape, labels=[0, 1]), xs, 1e-6)
    # a row where a leaf has no votes: the base value is not added to a class that got none
    x2 = np.array([[0.0], [1.0]], np.float32)
    add("cls_binary_empty_leaf_bv", legacy_model("cls", [N(0, "BRANCH_LT", 1.0, L((0, 0.2)), L())], x2.shape, labels=[0, 1],
                                                 attrs={"base_values": [0.3]}), x2, 1e-6)
    # classes that no leaf votes for in a given row are not candidates for the label (unless base values score them all)
    t = N(0, "BRANCH_LT", 1.0, L((0, -0.5), (1, -0.2)), N(0, "BRANCH_LT", 2.0, L((0, -0.5)), L((2, 0.3), (1, -0.1))))
    x3 = np.array([[0.0], [1.0], [2.0]], np.float32)
    for pt in ["NONE", "SOFTMAX", "LOGISTIC", "SOFTMAX_ZERO"]:
        for bv in (None, [0.0, 0.0, 0.0], [0.1, 0.1, 0.1]):
            add(f"cls_unvoted_{pt}_{'bv' + str(bv[0]) if bv else 'nobv'}", legacy_model("cls", [t], x3.shape, labels=[0, 1, 2],
                                                                                          attrs={"post_transform": pt, "base_values": bv}), x3, 1e-5)
    # integer and double inputs
    for xt, dt, nm in [(TensorProto.DOUBLE, np.float64, "double"), (TensorProto.INT64, np.int64, "int64"), (TensorProto.INT32, np.int32, "int32")]:
        xi = rng.integers(-3, 4, size=(20, F)).astype(dt)
        trees = [rtree(3, 3, F, [0, 1, 2], 1, "pos", modes=("BRANCH_LEQ", "BRANCH_LT", "BRANCH_GTE", "BRANCH_GT", "BRANCH_EQ", "BRANCH_NEQ")) for _ in range(4)]
        trees.append(L((0, 0.125)))
        add(f"cls_{nm}_input", legacy_model("cls", trees, xi.shape, xtype=xt, labels=[0, 1, 2]), xi, 1e-5)
    # a deeper forest with many features and many rows (a realistic size)
    F2 = 12
    trees = [rtree(6, 4, F2, [0, 1, 2, 3], 1, "pos", mvprob=0.3) for _ in range(40)] + [L((0, 0.0625))]
    x = inputs(200, F2)
    add("cls_forest_C4", legacy_model("cls", trees, x.shape, labels=[0, 1, 2, 3], attrs={"post_transform": "SOFTMAX"}), x, 1e-5)
    trees = [rtree(6, 1, F2, [0], 1, "mix", mvprob=0.3) for _ in range(40)]
    add("reg_forest", legacy_model("reg", trees, x.shape, attrs={"aggregate_function": "AVERAGE", "base_values": [0.1]}), x, 1e-5)


def v5_model(trees_v5, xtype, n_targets, agg=1, post=0, members=None, mv=None, xshape=(None, 4), dtype=None):
    """trees_v5: dict of lists nodes (mode, feature, split, true_ref, false_ref) where ref = ('n', idx) or ('l', idx), roots, leaves [(target, weight)]."""
    dt = dtype or (np.float32 if xtype == TensorProto.FLOAT else np.float64)
    nodes, roots, leaves = trees_v5["nodes"], trees_v5["roots"], trees_v5["leaves"]
    at = dict(
        n_targets=n_targets, aggregate_function=agg, post_transform=post, tree_roots=roots,
        nodes_modes=helper.make_tensor("nodes_modes", TensorProto.UINT8, [len(nodes)], np.array([n[0] for n in nodes], np.uint8)),
        nodes_featureids=[n[1] for n in nodes],
        nodes_splits=helper.make_tensor("nodes_splits", xtype, [len(nodes)], np.array([n[2] for n in nodes], dt)),
        nodes_trueleafs=[1 if n[3][0] == "l" else 0 for n in nodes], nodes_truenodeids=[n[3][1] for n in nodes],
        nodes_falseleafs=[1 if n[4][0] == "l" else 0 for n in nodes], nodes_falsenodeids=[n[4][1] for n in nodes],
        leaf_targetids=[l[0] for l in leaves],
        leaf_weights=helper.make_tensor("leaf_weights", xtype, [len(leaves)], np.array([l[1] for l in leaves], dt)),
    )
    if mv is not None:
        at["nodes_missing_value_tracks_true"] = mv
    if members is not None:
        at["membership_values"] = helper.make_tensor("membership_values", xtype, [len(members)], np.array(members, dt))
    node = helper.make_node("TreeEnsemble", ["X"], ["Y"], domain="ai.onnx.ml", **at)
    g = helper.make_graph([node], "g", [helper.make_tensor_value_info("X", xtype, list(xshape))], [helper.make_tensor_value_info("Y", xtype, None)])
    return helper.make_model(g, opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("ai.onnx.ml", 5)], ir_version=10)


def v5_random(F, ntrees, depth, n_targets, mvprob=0.0, member_prob=0.0, dt=np.float32):
    """A random opset-5 ensemble: every leaf is one vote."""
    nodes, leaves, roots, members = [], [], [], []

    def build(d):
        if d == 0 or rng.random() < 0.2:
            leaves.append((int(rng.integers(n_targets)), float(dt(rng.uniform(-1, 1)))))
            return ("l", len(leaves) - 1)
        i = len(nodes)
        nodes.append(None)
        if rng.random() < member_prob:
            mode, split = 6, float("nan")
            k = int(rng.integers(1, 4))
            vals = [float(int(rng.integers(-2, 3))) for _ in range(k)]  # ONNX Runtime accepts integral members only
            members.extend(vals + [float("nan")])
        else:
            mode, split = int(rng.integers(0, 6)), float(dt(round(rng.normal(), 1)))
        t = build(d - 1)
        f = build(d - 1)
        nodes[i] = (mode, int(rng.integers(F)), split, t, f)
        return ("n", i)

    for _ in range(ntrees):
        r = build(depth)
        if r[0] == "l":  # a tree that is one leaf is a node whose branches both point at it
            nodes.append((0, 0, 0.0, r, r))
            r = ("n", len(nodes) - 1)
        roots.append(r[1])
    mvs = [int(rng.random() < mvprob) for _ in nodes]
    return {"nodes": nodes, "roots": roots, "leaves": leaves}, members, mvs


def v5_cases():
    F = 4
    for dtn, xt, dt in [("f32", TensorProto.FLOAT, np.float32), ("f64", TensorProto.DOUBLE, np.float64)]:
        for agg, aname in enumerate(["average", "sum", "min", "max"]):
            for nt in (1, 3):
                tr, members, mvs = v5_random(F, 6, 3, nt, mvprob=0.3, dt=dt)
                x = inputs(40, F, dt=dt)
                add(f"v5_{dtn}_{aname}_t{nt}", v5_model(tr, xt, nt, agg=agg, mv=mvs), x, 1e-6)
        for post, pname in enumerate(["none", "softmax", "logistic", "softmax_zero", "probit"]):
            tr, members, mvs = v5_random(F, 5, 3, 3, dt=dt)
            x = inputs(30, F, dt=dt)
            # The model carries the numbering opset 5 defines (SOFTMAX 1, LOGISTIC 2). ONNX Runtime 1.31.1 reads 1 as LOGISTIC and 2 as
            # SOFTMAX (measured), so its outputs come from the same model with those two codes exchanged.
            ort_post = {1: 2, 2: 1}.get(post, post)
            add(f"v5_{dtn}_post_{pname}", v5_model(tr, xt, 3, post=post), x, 1e-5, oracle_model=v5_model(tr, xt, 3, post=ort_post),
                notes="oracle outputs from the model with post_transform codes 1 and 2 exchanged")
        tr, members, mvs = v5_random(F, 6, 3, 2, mvprob=0.3, member_prob=0.5, dt=dt)
        x = rng.integers(-3, 4, size=(60, F)).astype(dt)
        x[rng.random(x.shape) < 0.1] = np.nan
        add(f"v5_{dtn}_membership", v5_model(tr, xt, 2, mv=mvs, members=members if members else None), x, 1e-6)
    # the two cases in onnx/backend/test (reproduced here so the exporter-independent path is covered with ONNX Runtime's outputs too)
    tr = {"nodes": [(0, 0, 11.0, ("n", 1), ("l", 2)), (6, 0, float("nan"), ("l", 0), ("n", 2)), (6, 0, float("nan"), ("l", 1), ("l", 3))],
          "roots": [0], "leaves": [(0, 1.0), (1, 10.0), (2, 1000.0), (3, 100.0)]}
    x = np.array([1.2, 3.4, -0.12, np.nan, 12, 7], np.float32).reshape(-1, 1)
    add("v5_set_membership", v5_model(tr, TensorProto.FLOAT, 4, members=[1.2, 3.7, 8, 9, np.nan, 12, 7, np.nan], xshape=(None, 1)), x, 0.0)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "testdata", "ops-ml")
    os.makedirs(out, exist_ok=True)
    exporters()
    legacy_cases()
    v5_cases()
    doc = {"oracle": versions, "cases": cases}
    path = os.path.join(out, "cases.json.gz")
    with gzip.GzipFile(path, "wb", mtime=0) as f:
        f.write(json.dumps(doc, separators=(",", ":")).encode())
    print(f"{len(cases)} cases, {os.path.getsize(path)} bytes -> {path}; {versions}")


if __name__ == "__main__":
    main()
