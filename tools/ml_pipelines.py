#!/usr/bin/env python3
"""Generates the pipeline matrix: scikit-learn pipelines (with XGBoost and LightGBM steps) exported with the exporters' default options,
the outputs ONNX Runtime gives for them, and the operators each export uses. tests/OneModel.Tests/Graph/Operators/Ml/PipelineTests.cs
loads every model through Model.Load, runs it with named inputs of mixed kinds and compares.

Output: testdata/ops-ml/pipelines.json.gz, one entry per pipeline:
  name, group, source (exporter versions), ops ("domain.OpType" list), model (base64), inputs {name: tensor}, outputs {name: tensor},
  tol (scaled error allowed for float outputs), status ("ok", or "exporter-refused" / "ort-refused" with the reason and no model).

Tensors are {"dtype": f32|f64|i64|str, "shape": [...], "data": base64 little-endian | "strings": [...]}; a zipmap output is
{"dtype": "maps", "keyType": "str"|"i64", "rows": N, "keys": [...], "values": [...]} as in tools/ml_oracle.py.

The training data is synthetic (seeded), so every model and number is ours to redistribute. Run with the oracle venv:

    python tools/ml_pipelines.py [out_file]
"""
import base64
import collections
import gzip
import json
import sys
import warnings

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd

warnings.filterwarnings("ignore")

SEED = 20261203
rng = np.random.default_rng(SEED)
N_TRAIN, N_TEST = 240, 24
entries = []
src_versions = {}


def versions():
    import lightgbm, onnxmltools, sklearn, skl2onnx, xgboost
    return (f"scikit-learn {sklearn.__version__}, skl2onnx {skl2onnx.__version__}, onnxmltools {onnxmltools.__version__}, "
            f"xgboost {xgboost.__version__}, lightgbm {lightgbm.__version__}, onnx {onnx.__version__}, onnxruntime {ort.__version__}")


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).astype(a.dtype.newbyteorder("<")).tobytes()).decode()


def tensor(a):
    a = np.asarray(a)
    if a.dtype.kind in "OU":
        return {"dtype": "str", "shape": list(a.shape), "strings": [str(v) for v in a.reshape(-1)]}
    name = {np.dtype(np.float32): "f32", np.dtype(np.float64): "f64", np.dtype(np.int64): "i64", np.dtype(np.int32): "i32", np.dtype(np.bool_): "bool"}[a.dtype]
    return {"dtype": name, "shape": list(a.shape), "data": b64(a)}


def encode_output(o):
    if isinstance(o, list):
        keys = list(o[0].keys()) if o else []
        for d in o:
            assert list(d.keys()) == keys
        kt = "str" if keys and isinstance(keys[0], str) else "i64"
        return {"dtype": "maps", "keyType": kt, "rows": len(o), "keys": [k if kt == "str" else int(k) for k in keys],
                "values": [float(d[k]) for d in o for k in keys]}
    return tensor(np.asarray(o))


def ops_of(model):
    c = collections.Counter(((n.domain or "ai.onnx") + "." + n.op_type) for n in model.graph.node)
    return sorted(c)


def ort_session(model):
    o = ort.SessionOptions()
    o.intra_op_num_threads = 1
    o.log_severity_level = 4
    return ort.InferenceSession(model.SerializeToString(), sess_options=o, providers=["CPUExecutionProvider"])


def record(name, group, build, make_inputs, tol=1e-5, note=""):
    """build() returns the onnx model; make_inputs() the {input name: ndarray} for the test rows."""
    entry = {"name": name, "group": group, "note": note, "tol": tol}
    try:
        model = build()
    except Exception as e:
        entry.update(status="exporter-refused", reason=str(e).splitlines()[0][:200])
        entries.append(entry)
        print(f"exporter refused {name}: {entry['reason']}", file=sys.stderr)
        return
    entry["ops"] = ops_of(model)
    try:
        inputs = make_inputs()
        sess = ort_session(model)
        outs = sess.run(None, inputs)
        names = [o.name for o in sess.get_outputs()]
    except Exception as e:
        entry.update(status="ort-refused", reason=str(e).splitlines()[0][:200])
        entries.append(entry)
        print(f"ORT refused {name}: {entry['reason']}", file=sys.stderr)
        return
    entry.update(status="ok", model=base64.b64encode(model.SerializeToString()).decode(),
                 inputs={k: tensor(v) for k, v in inputs.items()}, outputs={n: encode_output(o) for n, o in zip(names, outs)})
    entries.append(entry)


# ---- data ------------------------------------------------------------------------------------------------------------------------

CITIES = ["paris", "rome", "oslo", "lima"]
KINDS = ["red", "green", "blue"]


def frame(n, nan=True, unseen=False, missing=True):
    df = pd.DataFrame({
        "age": rng.normal(40, 12, n).astype(np.float32),
        "income": np.abs(rng.normal(50, 20, n)).astype(np.float32),
        "visits": rng.integers(0, 9, n).astype(np.int64),
        "city": rng.choice(CITIES, n),
        "kind": rng.choice(KINDS, n),
    })
    if nan:
        df.loc[df.index % 7 == 3, "age"] = np.nan
        df.loc[df.index % 11 == 5, "income"] = np.nan
    if missing:
        df.loc[df.index % 9 == 4, "city"] = ""
    if unseen:
        df.loc[df.index % 6 == 1, "kind"] = "purple"
    return df


def target(df, kind):
    s = df.age.fillna(40) / 12 + df.income.fillna(50) / 40 + (df.city == "paris") * 1.2 + (df.kind == "red") * 0.8 + df.visits * 0.2
    s = s + rng.normal(0, 0.4, len(df))
    if kind == "reg":
        return s.to_numpy().astype(np.float32)
    if kind == "bin":
        return (s > np.median(s)).astype(int).to_numpy()
    if kind == "bin_str":
        return np.where(s > np.median(s), "yes", "no")
    q = np.quantile(s, [1 / 3, 2 / 3])
    if kind == "multi":
        return np.digitize(s, q)
    return np.array(["low", "mid", "high"])[np.digitize(s, q)]


def initial_types(df):
    from skl2onnx.common.data_types import FloatTensorType, Int64TensorType, StringTensorType
    out = []
    for c in df.columns:
        if df[c].dtype == np.float32:
            out.append((c, FloatTensorType([None, 1])))
        elif df[c].dtype == np.int64:
            out.append((c, Int64TensorType([None, 1])))
        else:
            out.append((c, StringTensorType([None, 1])))
    return out


def feeds(df):
    d = {}
    for c in df.columns:
        v = df[c].to_numpy().reshape(-1, 1)
        d[c] = v.astype(object) if v.dtype.kind in "OU" else v
    return d


def convert(pipe, df, **kw):
    from skl2onnx import to_onnx
    # skl2onnx 1.20 hands booleans to an integer-list attribute when it converts HistGradientBoosting*; the same models with the
    # booleans as 0/1 are what it means to write, so the conversion runs with a wrapper that does that.
    orig = onnx.helper.make_attribute

    def make_attribute(key, value, *a, **k):
        if isinstance(value, (list, tuple)) and any(isinstance(v, (bool, np.bool_)) for v in value):
            value = [int(b) for b in value]
        return orig(key, value, *a, **k)

    onnx.helper.make_attribute = make_attribute
    try:
        return to_onnx(pipe, initial_types=initial_types(df), target_opset={"": 17, "ai.onnx.ml": 3}, **kw)
    finally:
        onnx.helper.make_attribute = orig


# ---- the preprocessing blocks ------------------------------------------------------------------------------------------------------

def blocks():
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
    num = Pipeline([("imp", SimpleImputer(strategy="mean")), ("sc", StandardScaler())])
    cat = Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="missing", missing_values="")),
                    ("oh", OneHotEncoder(handle_unknown="ignore"))])
    ordinal = Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="missing", missing_values="")),
                        ("oe", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))])
    full = ColumnTransformer([("num", num, ["age", "income"]), ("cat", cat, ["city", "kind"])])
    return num, cat, ordinal, full


def register_boosters():
    """The documented way to use XGBoost and LightGBM inside a scikit-learn pipeline: register onnxmltools' converters with skl2onnx."""
    import lightgbm
    import xgboost
    from onnxmltools.convert.lightgbm.operator_converters.LightGbm import convert_lightgbm
    from onnxmltools.convert.xgboost.operator_converters.XGBoost import convert_xgboost
    from skl2onnx import update_registered_converter
    from skl2onnx.common.shape_calculator import calculate_linear_classifier_output_shapes, calculate_linear_regressor_output_shapes
    opts = {"nocl": [True, False], "zipmap": [True, False, "columns"]}
    update_registered_converter(xgboost.XGBClassifier, "XGBoostXGBClassifier", calculate_linear_classifier_output_shapes, convert_xgboost, options=opts)
    update_registered_converter(lightgbm.LGBMClassifier, "LightGbmLGBMClassifier", calculate_linear_classifier_output_shapes, convert_lightgbm, options=opts)
    update_registered_converter(xgboost.XGBRegressor, "XGBoostXGBRegressor", calculate_linear_regressor_output_shapes, convert_xgboost)
    update_registered_converter(lightgbm.LGBMRegressor, "LightGbmLGBMRegressor", calculate_linear_regressor_output_shapes, convert_lightgbm)


def pipeline_case(name, group, make_pipe, label="bin", frame_kw=None, tol=1e-5, note="", convert_kw=None, nozipmap=False):
    from sklearn.pipeline import Pipeline
    df = frame(N_TRAIN)
    y = target(df, label)
    pipe = make_pipe()
    pipe.fit(df, y)
    test = frame(N_TEST, unseen=True, **(frame_kw or {}))
    kw = dict(convert_kw or {})
    if nozipmap:
        kw["options"] = {id(pipe.steps[-1][1]): {"zipmap": False}}
    record(name, group, lambda: convert(pipe, df, **kw), lambda: feeds(test), tol, note)


def main(out):
    global src_versions
    from sklearn.pipeline import Pipeline
    register_boosters()
    src = versions()

    def full(est):
        return lambda: Pipeline([("pre", blocks()[3]), ("m", est())])

    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor, HistGradientBoostingClassifier, RandomForestClassifier,
                                  RandomForestRegressor, StackingClassifier, VotingClassifier)
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
    from sklearn.neural_network import MLPClassifier, MLPRegressor
    from sklearn.svm import SVC, LinearSVC
    from sklearn.tree import DecisionTreeClassifier
    import lightgbm as lgb
    import xgboost as xgb

    # column transformer (impute+scale numerics, impute+one-hot categoricals) into every estimator family
    est = [
        ("LogisticRegression_binary", lambda: LogisticRegression(max_iter=300), "bin"),
        ("LogisticRegression_multi", lambda: LogisticRegression(max_iter=300), "multi"),
        ("LogisticRegression_string_labels", lambda: LogisticRegression(max_iter=300), "multi_str"),
        ("RandomForestClassifier_binary", lambda: RandomForestClassifier(n_estimators=8, max_depth=4, random_state=1), "bin"),
        ("RandomForestClassifier_multi_str", lambda: RandomForestClassifier(n_estimators=8, max_depth=4, random_state=1), "multi_str"),
        ("HistGradientBoostingClassifier_binary", lambda: HistGradientBoostingClassifier(max_iter=8, max_depth=3, random_state=1), "bin"),
        ("GradientBoostingClassifier_multi", lambda: GradientBoostingClassifier(n_estimators=5, max_depth=3, random_state=1), "multi"),
        ("DecisionTreeClassifier_binary", lambda: DecisionTreeClassifier(max_depth=4, random_state=1), "bin"),
        ("Ridge", lambda: Ridge(), "reg"),
        ("RandomForestRegressor", lambda: RandomForestRegressor(n_estimators=6, max_depth=4, random_state=1), "reg"),
        ("GradientBoostingRegressor", lambda: GradientBoostingRegressor(n_estimators=5, max_depth=3, random_state=1), "reg"),
        ("XGBClassifier_binary", lambda: xgb.XGBClassifier(n_estimators=6, max_depth=3, random_state=1), "bin"),
        ("XGBClassifier_multi", lambda: xgb.XGBClassifier(n_estimators=6, max_depth=3, random_state=1), "multi"),
        ("XGBRegressor", lambda: xgb.XGBRegressor(n_estimators=6, max_depth=3, random_state=1), "reg"),
        ("LGBMClassifier_binary", lambda: lgb.LGBMClassifier(n_estimators=6, num_leaves=6, verbose=-1, random_state=1), "bin"),
        ("LGBMClassifier_multi", lambda: lgb.LGBMClassifier(n_estimators=6, num_leaves=6, verbose=-1, random_state=1), "multi"),
        ("LGBMRegressor", lambda: lgb.LGBMRegressor(n_estimators=6, num_leaves=6, verbose=-1, random_state=1), "reg"),
        ("KNeighborsClassifier", lambda: KNeighborsClassifier(n_neighbors=5), "multi"),
        ("KNeighborsRegressor", lambda: KNeighborsRegressor(n_neighbors=4), "reg"),
        ("MLPClassifier", lambda: MLPClassifier(hidden_layer_sizes=(8,), max_iter=300, random_state=1), "multi"),
        ("MLPRegressor", lambda: MLPRegressor(hidden_layer_sizes=(8,), max_iter=300, random_state=1), "reg"),
        ("GaussianNB", lambda: GaussianNB(), "multi"),
        ("SVC_binary", lambda: SVC(probability=True, random_state=1), "bin"),
        ("SVC_multi", lambda: SVC(probability=True, random_state=1), "multi"),
        ("LinearSVC", lambda: LinearSVC(max_iter=2000), "bin"),
        ("VotingClassifier", lambda: VotingClassifier([("lr", LogisticRegression(max_iter=300)), ("rf", RandomForestClassifier(n_estimators=5, max_depth=3, random_state=1))], voting="soft", flatten_transform=False), "multi"),
        ("StackingClassifier", lambda: StackingClassifier([("lr", LogisticRegression(max_iter=300)), ("rf", RandomForestClassifier(n_estimators=5, max_depth=3, random_state=1))], final_estimator=LogisticRegression(max_iter=300)), "multi"),
        ("CalibratedClassifierCV", lambda: CalibratedClassifierCV(LogisticRegression(max_iter=300), cv=3), "bin"),
    ]
    for name, make, label in est:
        tol = 1e-4 if name.startswith(("KNeighbors", "MLP", "SVC", "LinearSVC")) else 1e-5
        if name == "SVC_binary":
            tol = 5e-3  # ONNX Runtime's two-class SVM probability is itself inexact (docs/ops-ml.md, linear models and SVMs)
        pipeline_case(f"ct_{name}", "column-transformer", full(make), label, tol=tol)
        if name in ("LogisticRegression_binary", "RandomForestClassifier_binary", "XGBClassifier_binary", "LGBMClassifier_binary"):
            pipeline_case(f"ct_{name}_nozipmap", "column-transformer", full(make), label, tol=tol, nozipmap=True)

    # other preprocessing: ordinal encoding, remainder passthrough, feature unions, nesting, binning, polynomial features, PCA/SVD, naive Bayes
    from sklearn.compose import ColumnTransformer
    from sklearn.decomposition import PCA, TruncatedSVD
    from sklearn.impute import SimpleImputer
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.pipeline import FeatureUnion
    from sklearn.preprocessing import KBinsDiscretizer, OneHotEncoder, PolynomialFeatures, StandardScaler
    num, cat, ordinal, fullct = blocks()
    numct = lambda: ColumnTransformer([("num", blocks()[0], ["age", "income"])])
    pipeline_case("ct_ordinal_RandomForestClassifier", "preprocessing", lambda: Pipeline([("pre", ColumnTransformer([("o", blocks()[2], ["city", "kind"]), ("n", blocks()[0], ["age", "income"])])), ("m", RandomForestClassifier(n_estimators=6, max_depth=4, random_state=1))]), "multi")
    pipeline_case("ct_ordinal_LogisticRegression", "preprocessing", lambda: Pipeline([("pre", ColumnTransformer([("o", blocks()[2], ["city", "kind"]), ("n", blocks()[0], ["age", "income"])])), ("m", LogisticRegression(max_iter=300))]), "bin")
    pipeline_case("ct_remainder_passthrough", "preprocessing", lambda: Pipeline([("pre", ColumnTransformer([("num", blocks()[0], ["age", "income"]), ("cat", blocks()[1], ["city", "kind"])], remainder="passthrough")), ("m", LogisticRegression(max_iter=300))]), "bin")
    pipeline_case("ct_remainder_drop_default", "preprocessing", lambda: Pipeline([("pre", ColumnTransformer([("cat", blocks()[1], ["city"])])), ("m", LogisticRegression(max_iter=300))]), "bin")
    pipeline_case("featureunion_pca_poly", "preprocessing", lambda: Pipeline([("pre", numct()), ("fu", FeatureUnion([("pca", PCA(n_components=2)), ("poly", PolynomialFeatures(degree=2))])), ("m", LogisticRegression(max_iter=500))]), "bin")
    pipeline_case("nested_pipelines_svd", "preprocessing", lambda: Pipeline([("pre", Pipeline([("ct", blocks()[3]), ("svd", TruncatedSVD(n_components=3, random_state=1))])), ("m", LogisticRegression(max_iter=300))]), "multi")
    pipeline_case("kbins_onehot_dense", "preprocessing", lambda: Pipeline([("pre", ColumnTransformer([("k", Pipeline([("i", SimpleImputer()), ("b", KBinsDiscretizer(n_bins=4, encode="onehot-dense", strategy="uniform"))]), ["age", "income"])])), ("m", LogisticRegression(max_iter=300))]), "bin")
    pipeline_case("kbins_ordinal", "preprocessing", lambda: Pipeline([("pre", ColumnTransformer([("k", Pipeline([("i", SimpleImputer()), ("b", KBinsDiscretizer(n_bins=4, encode="ordinal", strategy="quantile"))]), ["age", "income"])])), ("m", Ridge())]), "reg")
    pipeline_case("polynomial_features_ridge", "preprocessing", lambda: Pipeline([("pre", numct()), ("p", PolynomialFeatures(degree=3)), ("m", Ridge())]), "reg", tol=1e-4)
    pipeline_case("pca_logistic", "preprocessing", lambda: Pipeline([("pre", numct()), ("p", PCA(n_components=2)), ("m", LogisticRegression())]), "bin")
    pipeline_case("multinomialnb_onehot", "preprocessing", lambda: Pipeline([("pre", ColumnTransformer([("cat", blocks()[1], ["city", "kind"])])), ("m", MultinomialNB())]), "multi")
    pipeline_case("standard_scaler_only_numeric_inputs", "preprocessing", lambda: Pipeline([("pre", ColumnTransformer([("num", blocks()[0], ["age", "income", "visits"])])), ("m", LogisticRegression(max_iter=300))]), "multi")

    text_cases()
    dict_cases()
    linear_svc_registered(full)
    write(out, src)


def dict_cases():
    """DictVectorizer pipelines: skl2onnx declares the input as a map (one map per run), so each pipeline is run on several single-map
    inputs; "runs" holds every run's inputs and the outputs ONNX Runtime gave."""
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from skl2onnx import to_onnx
    from skl2onnx.common.data_types import DictionaryType, FloatTensorType, Int64TensorType, StringTensorType
    names = ["a", "b", "c", "d"]

    def rows(n, keys, extra=None):
        out = []
        for i in range(n):
            ks = rng.choice(len(keys), int(rng.integers(1, 4)), replace=False)
            d = {keys[k]: float(np.round(rng.normal(1, 1), 3)) for k in ks}
            if extra and i % 5 == 0:
                d[extra] = 2.0
            out.append(d)
        return out

    def case(name, keys, key_type, est, label_names=False, sparse=True):
        train = rows(80, keys)
        y = np.array(["hi" if sum(d.values()) > 1.5 else "lo" for d in train]) if label_names else np.array([int(sum(d.values()) > 1.5) for d in train])
        pipe = Pipeline([("v", DictVectorizer(sparse=sparse)), ("m", est)]).fit(train, y)
        test = rows(8, keys, extra=keys[0] + "_unseen" if key_type == "str" else None)  # ONNX Runtime refuses an empty map
        kt = StringTensorType([1]) if key_type == "str" else Int64TensorType([1])
        entry_build = lambda: to_onnx(pipe, initial_types=[("X", DictionaryType(kt, FloatTensorType([1])))], target_opset={"": 17, "ai.onnx.ml": 3})
        record_runs(name, "dict-vectorizer", entry_build, [{"X": d} for d in test], key_type)

    case("dv_str_RandomForest", names, "str", RandomForestClassifier(n_estimators=4, max_depth=3, random_state=1))
    case("dv_str_RandomForest_str_labels", names, "str", RandomForestClassifier(n_estimators=4, max_depth=3, random_state=1), label_names=True)
    case("dv_str_GradientBoosting", names, "str", GradientBoostingClassifier(n_estimators=4, max_depth=2, random_state=1))
    case("dv_str_LogisticRegression", names, "str", LogisticRegression(max_iter=300))
    case("dv_str_LogisticRegression_str_labels", names, "str", LogisticRegression(max_iter=300), label_names=True)
    case("dv_int_RandomForest", [1, 2, 3, 4], "i64", RandomForestClassifier(n_estimators=4, max_depth=3, random_state=1))
    case("dv_int_LogisticRegression", [1, 2, 3, 4], "i64", LogisticRegression(max_iter=300))


def record_runs(name, group, build, runs, key_type):
    entry = {"name": name, "group": group, "note": "", "tol": 1e-5}
    try:
        model = build()
    except Exception as e:
        entry.update(status="exporter-refused", reason=str(e).splitlines()[0][:200])
        entries.append(entry)
        print(f"exporter refused {name}: {entry['reason']}", file=sys.stderr)
        return
    entry["ops"] = ops_of(model)
    try:
        sess = ort_session(model)
        names = [o.name for o in sess.get_outputs()]
        done = []
        for r in runs:
            outs = sess.run(None, r)
            done.append({"inputs": {k: {"dtype": "map", "keyType": key_type, "keys": [k2 for k2 in v.keys()], "values": [float(x) for x in v.values()]} for k, v in r.items()},
                         "outputs": {n: encode_output(o) for n, o in zip(names, outs)}})
    except Exception as e:
        entry.update(status="ort-refused", reason=str(e).splitlines()[0][:200])
        entries.append(entry)
        print(f"ORT refused {name}: {entry['reason']}", file=sys.stderr)
        return
    entry.update(status="ok", model=base64.b64encode(model.SerializeToString()).decode(), runs=done, inputs=done[0]["inputs"], outputs=done[0]["outputs"])
    entries.append(entry)


def linear_svc_registered(full):
    """skl2onnx 1.20.0 refuses LinearSVC as the last step of a Pipeline with its default options (the pipeline converter asks for a ZipMap
    option the LinearSVC converter does not declare, see the exporter-refused rows above). Declaring the option on the registered
    converter, the documented update_registered_converter route, makes it export; these rows are labelled non-default."""
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
    from sklearn.pipeline import Pipeline
    from sklearn.svm import LinearSVC
    from skl2onnx import to_onnx, update_registered_converter
    from skl2onnx.common.data_types import StringTensorType
    from skl2onnx.common.shape_calculator import calculate_linear_classifier_output_shapes
    from skl2onnx.operator_converters.linear_classifier import convert_sklearn_linear_classifier
    update_registered_converter(LinearSVC, "SklearnLinearSVC", calculate_linear_classifier_output_shapes, convert_sklearn_linear_classifier,
                                options={"zipmap": [True, False, "columns"], "nocl": [True, False], "output_class_labels": [False, True], "raw_scores": [True, False]})
    pipeline_case("ct_LinearSVC_registered_nozipmap", "non-default", full(lambda: LinearSVC(max_iter=2000)), "bin", tol=1e-4, nozipmap=True,
                  note="non-default: LinearSVC converter registered with the zipmap option, ZipMap off (the exported ZipMap of a binary LinearSVC is refused by ONNX Runtime)")
    words = ["cat", "dog", "mat", "sat", "the", "and", "friends", "Hello", "World", "quick", "fox", "lazy", "jumps", "over", "a", "is", "big", "red"]
    docs = np.array([" ".join(rng.choice(words, int(rng.integers(2, 9)))) for _ in range(120)])
    y = np.array([int("cat" in d or "fox" in d) for d in docs])
    test = np.array([" ".join(rng.choice(words + ["zebra"], int(rng.integers(1, 9)))) for _ in range(16)] + ["", "the"])
    for vname, mk in [("count", lambda: CountVectorizer()), ("tfidf", lambda: TfidfVectorizer(ngram_range=(1, 2)))]:
        pipe = Pipeline([("vec", mk()), ("m", LinearSVC())]).fit(docs, y)
        record(f"text_{vname}_LinearSVC_registered_nozipmap", "non-default",
               lambda pipe=pipe: to_onnx(pipe, initial_types=[("text", StringTensorType([None, 1]))], target_opset={"": 17, "ai.onnx.ml": 3},
                                         options={id(pipe.steps[-1][1]): {"zipmap": False}}),
               lambda: {"text": test.astype(object).reshape(-1, 1)}, 1e-4, "non-default: LinearSVC converter registered with the zipmap option, ZipMap off")


def text_cases():
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.pipeline import Pipeline
    from sklearn.svm import LinearSVC
    from skl2onnx import to_onnx
    from skl2onnx.common.data_types import StringTensorType
    words = ["cat", "dog", "mat", "sat", "the", "and", "friends", "Hello", "World", "quick", "fox", "lazy", "jumps", "over", "a", "is", "big", "red"]
    docs = np.array([" ".join(rng.choice(words, int(rng.integers(2, 9)))) for _ in range(120)])
    y = np.array([int("cat" in d or "fox" in d) for d in docs])
    ys = np.where(y == 1, "animal", "other")
    test = np.array([" ".join(rng.choice(words + ["zebra", "UPPER"], int(rng.integers(1, 9)))) for _ in range(16)] + ["", "the", "Hello hello HELLO"])
    for vname, mk in [("count", lambda: CountVectorizer()), ("tfidf", lambda: TfidfVectorizer()), ("tfidf_ngram12", lambda: TfidfVectorizer(ngram_range=(1, 2))),
                      ("count_stopwords_binary", lambda: CountVectorizer(stop_words=["the", "a"], binary=True)), ("count_char", lambda: CountVectorizer(analyzer="char", ngram_range=(2, 3)))]:
        for cname, mc, lab in [("LogisticRegression", lambda: LogisticRegression(max_iter=300), y), ("LogisticRegression_str", lambda: LogisticRegression(max_iter=300), ys),
                               ("LinearSVC", lambda: LinearSVC(), y), ("MultinomialNB", lambda: MultinomialNB(), y)]:
            pipe = Pipeline([("vec", mk()), ("m", mc())]).fit(docs, lab)
            name = f"text_{vname}_{cname}"
            record(name, "text", lambda pipe=pipe: to_onnx(pipe, initial_types=[("text", StringTensorType([None, 1]))], target_opset={"": 17, "ai.onnx.ml": 3}),
                   lambda: {"text": test.astype(object).reshape(-1, 1)}, 1e-5)


def write(out, src):
    doc = {"seed": SEED, "source": src, "pipelines": entries}
    with gzip.open(out, "wt", encoding="utf-8", compresslevel=9) as f:
        json.dump(doc, f, separators=(",", ":"))
    ok = [e for e in entries if e["status"] == "ok"]
    print(f"{len(ok)} pipelines ok of {len(entries)}; written {out}", file=sys.stderr)
    for e in entries:
        if e["status"] == "ok":
            print(f"  ok   {e['name']:50s} {','.join(o.replace('ai.onnx.ml.', 'ml.').replace('ai.onnx.', '') for o in e['ops'])}", file=sys.stderr)
        else:
            print(f"  {e['status']:16s} {e['name']:50s} {e['reason']}", file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "testdata/ops-ml/pipelines.json.gz")
