#!/usr/bin/env python3
"""Generates the oracle cases for string tensors: the default-domain string operators (StringConcat, StringNormalizer, StringSplit,
RegexFullMatch, TfIdfVectorizer), com.microsoft Tokenizer, Cast between strings and numbers, and the data-movement operators on string
tensors, with the outputs ONNX Runtime gives for each. tests/OneModel.Tests/Graph/Operators/Ml/StringOracleTests.cs runs the same
models through the library and compares (strings, booleans and integers exactly; floats within the case's scaled tolerance).

Output: testdata/ops-ml/strings.json.gz  {"source": ..., "cases": [{name, tol, model (base64), inputs {name: tensor}, outputs {name: tensor}}]}
Tensors: {"dtype": f32|f64|i32|i64|u8|i8|i16|u16|u32|u64|bool|str, "shape": [...], "data": base64 | "strings": [...]}.

A case ONNX Runtime refuses is skipped and named on stderr (those are listed in docs/ops-strings.md).

    python tools/ml_oracle_strings.py [out_file]
"""
import base64
import gzip
import json
import sys
import warnings

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto as T
from onnx import helper

warnings.filterwarnings("ignore")
rng = np.random.default_rng(20261203)
cases = []
TRACE = bool(__import__("os").environ.get("ORACLE_TRACE"))

DT = {np.dtype(np.float32): "f32", np.dtype(np.float64): "f64", np.dtype(np.int32): "i32", np.dtype(np.int64): "i64", np.dtype(np.uint8): "u8",
      np.dtype(np.int8): "i8", np.dtype(np.int16): "i16", np.dtype(np.uint16): "u16", np.dtype(np.uint32): "u32", np.dtype(np.uint64): "u64",
      np.dtype(np.bool_): "bool", np.dtype(np.float16): "f16"}
ET = {np.dtype(np.float32): T.FLOAT, np.dtype(np.float64): T.DOUBLE, np.dtype(np.int32): T.INT32, np.dtype(np.int64): T.INT64,
      np.dtype(np.uint8): T.UINT8, np.dtype(np.int8): T.INT8, np.dtype(np.int16): T.INT16, np.dtype(np.uint16): T.UINT16,
      np.dtype(np.uint32): T.UINT32, np.dtype(np.uint64): T.UINT64, np.dtype(np.bool_): T.BOOL, np.dtype(np.float16): T.FLOAT16}


def S(*rows):
    """A string tensor from nested lists."""
    return np.array(rows[0] if len(rows) == 1 else list(rows), dtype=object)


def tensor(a):
    a = np.asarray(a)
    if a.dtype.kind in "OU":
        return {"dtype": "str", "shape": list(a.shape), "strings": [str(v) for v in a.reshape(-1)]}
    return {"dtype": DT[a.dtype], "shape": list(a.shape),
            "data": base64.b64encode(np.ascontiguousarray(a).astype(a.dtype.newbyteorder("<")).tobytes()).decode()}


def etype(a):
    return T.STRING if np.asarray(a).dtype.kind in "OU" else ET[np.asarray(a).dtype]


def make(op, inputs, n_out=1, domain="", opset=21, init=None, **attrs):
    """A one-node model. inputs: dict name -> array (graph inputs); init: dict name -> array (initializers)."""
    init = init or {}
    outs = [f"y{i}" for i in range(n_out)]
    node = helper.make_node(op, list(inputs) + list(init), outs, domain=domain, **attrs)
    g = helper.make_graph(
        [node], "g", [helper.make_tensor_value_info(k, etype(v), [] if np.asarray(v).ndim == 0 else None) for k, v in inputs.items()],
        [helper.make_tensor_value_info(o, 0, None) for o in outs],
        initializer=[helper.make_tensor(k, etype(v), np.asarray(v).shape, [str(s) for s in np.asarray(v).reshape(-1)] if etype(v) == T.STRING else np.asarray(v).reshape(-1)) for k, v in init.items()])
    for i in g.input:
        if not i.type.tensor_type.HasField("shape") and np.asarray(inputs[i.name]).ndim == 0:
            i.type.tensor_type.shape.SetInParent()  # a scalar: a declared shape with no dimensions
    for o in g.output:
        o.type.Clear()
    ops = [helper.make_opsetid("", opset)]
    if domain:
        ops.append(helper.make_opsetid(domain, 1))
    m = helper.make_model(g, opset_imports=ops)
    m.ir_version = 10
    return m


def run(model, feeds):
    o = ort.SessionOptions()
    o.log_severity_level = 4
    o.intra_op_num_threads = 1
    s = ort.InferenceSession(model.SerializeToString(), sess_options=o, providers=["CPUExecutionProvider"])
    return [x.name for x in s.get_outputs()], s.run(None, feeds)


def add(name, model, feeds, tol=0.0):
    if TRACE:
        print("case", name, file=sys.stderr, flush=True)
    try:
        names, outs = run(model, feeds)
    except Exception as e:
        print(f"skip {name}: {str(e).splitlines()[0][-110:]}", file=sys.stderr)
        return False
    # Real exports type their outputs; declare what the reference runtime produced (element type only, no shape).
    for gout, arr in zip(model.graph.output, outs):
        gout.type.tensor_type.elem_type = etype(arr)
    cases.append({"name": name, "tol": tol, "model": base64.b64encode(model.SerializeToString()).decode(),
                  "inputs": {k: tensor(v) for k, v in feeds.items()}, "outputs": {n: tensor(o) for n, o in zip(names, outs)}})
    return True


def one(name, op, feeds, n_out=1, tol=0.0, domain="", init=None, **attrs):
    return add(name, make(op, feeds, n_out, domain, init=init, **attrs), feeds, tol)


# ---- StringConcat ----------------------------------------------------------------------------------------------------------
def concat_cases():
    one("StringConcat_basic", "StringConcat", {"a": S("abc", "def"), "b": S(".com", ".net")})
    one("StringConcat_broadcast_row", "StringConcat", {"a": S(["a", "b", "c"], ["d", "e", "f"]), "b": S(["1", "2", "3"])})
    one("StringConcat_broadcast_col", "StringConcat", {"a": S(["a"], ["b"]), "b": S(["x", "y", "z"])})
    one("StringConcat_empty_strings", "StringConcat", {"a": S("", "x", ""), "b": S("", "", "y")})
    one("StringConcat_utf8", "StringConcat", {"a": S("héllo ", "日本", "emoji \U0001F600"), "b": S("wörld", "語", "!")})
    one("StringConcat_scalar", "StringConcat", {"a": np.array("ab", dtype=object), "b": np.array("cd", dtype=object)})
    one("StringConcat_scalar_vs_vector", "StringConcat", {"a": np.array("pre-", dtype=object), "b": S("x", "y")})
    one("StringConcat_rank3", "StringConcat", {"a": S([["a", "b"], ["c", "d"]]), "b": S([["1"], ["2"]])})
    one("StringConcat_empty_tensor", "StringConcat", {"a": np.array([], dtype=object), "b": np.array([], dtype=object)})


# ---- StringNormalizer ------------------------------------------------------------------------------------------------------
def normalizer_cases():
    words = S("Monday", "tuesday", "Wednesday", "monday", "Thursday", "ÉCOLE", "straße")
    for action in ("NONE", "LOWER", "UPPER"):
        for sens in (0, 1):
            for stop in ([], ["monday"], ["Monday", "école"]):
                attrs = {"case_change_action": action, "is_case_sensitive": sens}
                if stop:
                    attrs["stopwords"] = stop
                one(f"StringNormalizer_{action}_cs{sens}_stop{len(stop)}", "StringNormalizer", {"x": words}, **attrs)
                one(f"StringNormalizer_{action}_cs{sens}_stop{len(stop)}_2d", "StringNormalizer", {"x": words.reshape(1, -1)}, **attrs)
    one("StringNormalizer_all_dropped_1d", "StringNormalizer", {"x": S("a", "a")}, stopwords=["a"], is_case_sensitive=1)
    one("StringNormalizer_all_dropped_2d", "StringNormalizer", {"x": S(["a", "a"])}, stopwords=["a"], is_case_sensitive=1)
    one("StringNormalizer_empty_strings", "StringNormalizer", {"x": S("", "a", "")}, case_change_action="UPPER")
    one("StringNormalizer_single", "StringNormalizer", {"x": S(["Hello World"])}, case_change_action="LOWER")


# ---- StringSplit -----------------------------------------------------------------------------------------------------------
def split_cases():
    x = S("abc.com", "def.net", "a.b.c.d", "", ".", "..x", "no-delimiter")
    for dl in (".", "..", "x", "-", "com"):
        one(f"StringSplit_delim_{dl}", "StringSplit", {"x": x}, 2, delimiter=dl)
        for ms in (0, 1, 2):
            one(f"StringSplit_delim_{dl}_max{ms}", "StringSplit", {"x": x}, 2, delimiter=dl, maxsplit=ms)
    ws = S("  leading", "trailing  ", "a  b   c", "tab\tsep\nnl", "", "   ", "single", "x y z w")
    one("StringSplit_whitespace_default", "StringSplit", {"x": ws}, 2)
    one("StringSplit_whitespace_empty_delim", "StringSplit", {"x": ws}, 2, delimiter="")
    for ms in (0, 1, 2, 3):
        one(f"StringSplit_whitespace_max{ms}", "StringSplit", {"x": ws}, 2, maxsplit=ms)
    one("StringSplit_2d", "StringSplit", {"x": S(["a b", "c d e"], ["f", ""])}, 2, delimiter=" ")
    one("StringSplit_empty_tensor", "StringSplit", {"x": np.array([], dtype=object)}, 2, delimiter=".")
    one("StringSplit_utf8", "StringSplit", {"x": S("日本|語", "é|à|ü")}, 2, delimiter="|")
    one("StringSplit_scalar", "StringSplit", {"x": np.array("a b", dtype=object)}, 2, delimiter=" ")


# ---- RegexFullMatch --------------------------------------------------------------------------------------------------------
PATTERNS = [
    r"www\.[\w.-]+\.\bcom\b", r"[a-z]+", r"[a-z]*", r"a|ab", r"(a|ab)(c|bcd)?", r"\d+", r"\d{2,3}", r"\w+@\w+\.\w+", r"\s*", r"\S+", r".*", r".",
    r"(?i)hello", r"(?i:HeLLo) world", r"(?s).*", r"(?m)^a$", r"^abc$", r"abc$", r"^abc", r"\Aabc\z", r"[[:alpha:]]+", r"[[:digit:][:space:]]+",
    r"[^a-c]+", r"[a-c-]+", r"[\]a]+", r"\pL+", r"\p{Lu}\p{Ll}*", r"\PL+", r"\x41+", r"\x{263A}", r"\Qa.b\E", r"a{0}", r"a{2}", r"a{1,}",
    r"(a+)+b", r"(?:ab)*", r"(?P<n>a)b", r"(?U)a+", r"é+", r"[é-ü]+", r"\.", r"a\|b", r"\t", r"\n", r"[\w.-]+", r"\b", r"\Bx", r"x*?", r"(x)(y)?z",
]
STRINGS = S("www.google.com", "www.bbc.co.uk", "abc", "ab", "a", "", "abc123", "123", "12", "1234", "HELLO", "hello world", "Hello World",
            "a\nb", "a\n", "abcabc", "aaa", "aaab", "é", "éé", "ñ", "ABC", "Abc", "x", "xyz", "xz", "☺", "a.b", "a|b", "\t", "\n", "foo bar", "user@host.org",
            "日本", "a-b", "]", "A", "AAA", "ab ab", "x y")


def regex_cases():
    for i, p in enumerate(PATTERNS):
        one(f"RegexFullMatch_{i:02d}", "RegexFullMatch", {"x": STRINGS}, pattern=p)
    one("RegexFullMatch_2d", "RegexFullMatch", {"x": STRINGS[:36].reshape(6, 6)}, pattern=r"[a-z]+")
    one("RegexFullMatch_scalar", "RegexFullMatch", {"x": np.array("abc", dtype=object)}, pattern=r"abc")
    one("RegexFullMatch_empty_tensor", "RegexFullMatch", {"x": np.array([], dtype=object)}, pattern=r"abc")


# ---- Tokenizer -------------------------------------------------------------------------------------------------------------
def tokenizer_cases():
    x = S(["hello world  foo", "a bb ccc"], ["", "x"])
    for mark in (0, 1):
        for mc in (0, 1, 2, 3):
            for pad in ("#", ""):
                one(f"Tokenizer_exp_m{mark}_mc{mc}_pad{len(pad)}", "Tokenizer", {"x": x}, domain="com.microsoft", mark=mark, mincharnum=mc, pad_value=pad, tokenexp="[a-zA-Z0-9_]+")
        one(f"Tokenizer_sep_m{mark}", "Tokenizer", {"x": x}, domain="com.microsoft", mark=mark, mincharnum=1, pad_value="#", separators=[" "])
        one(f"Tokenizer_sep2_m{mark}", "Tokenizer", {"x": x}, domain="com.microsoft", mark=mark, mincharnum=1, pad_value="#", separators=[" ", "o"])
        one(f"Tokenizer_char_m{mark}", "Tokenizer", {"x": x}, domain="com.microsoft", mark=mark, mincharnum=1, pad_value="#", separators=[""])
    for i, e in enumerate([r"\w+", r"a|ab", r"[a-z]+|[0-9]+", r"[^ ]+", r"(ab)+", r".", r"x*", r"[a-c]{2,}", r"é+", r"\d+"]):
        one(f"Tokenizer_pattern_{i}", "Tokenizer", {"x": S("ab abab abc 12 3 x éé cc", "")}, domain="com.microsoft", mark=0, mincharnum=1, pad_value="#", tokenexp=e)
    for i, sp in enumerate([[" "], [",", ";"], ["ab", "a"], [r"\s+"], ["[0-9]"], ["a|b"]]):
        one(f"Tokenizer_separators_{i}", "Tokenizer", {"x": S("a,b;c ab  d1e2f", "x  y", "")}, domain="com.microsoft", mark=0, mincharnum=1, pad_value="#", separators=sp)
    one("Tokenizer_1d", "Tokenizer", {"x": S("a b", "c d e")}, domain="com.microsoft", mark=0, mincharnum=1, pad_value="#", separators=[" "])
    one("Tokenizer_utf8_mincharnum", "Tokenizer", {"x": S(["héllo wörld ab 日本語"])}, domain="com.microsoft", mark=0, mincharnum=3, pad_value="#", separators=[" "])
    one("Tokenizer_empty_1d", "Tokenizer", {"x": np.array([], dtype=object)}, domain="com.microsoft", mark=0, mincharnum=1, pad_value="#", separators=[" "])
    one("Tokenizer_all_empty", "Tokenizer", {"x": S("", "")}, domain="com.microsoft", mark=0, mincharnum=1, pad_value="#", tokenexp="[a-z]+")


# ---- TfIdfVectorizer -------------------------------------------------------------------------------------------------------
def tfidf_cases():
    def pool_model(pool, counts, indexes, mode, mn, mx, skip, weights, strings, dtype):
        attrs = dict(mode=mode, min_gram_length=mn, max_gram_length=mx, max_skip_count=skip, ngram_counts=counts, ngram_indexes=indexes)
        if strings:
            attrs["pool_strings"] = pool
        else:
            attrs["pool_int64s"] = pool
        if weights is not None:
            attrs["weights"] = weights
        return attrs

    for dtype in (np.int32, np.int64):
        x = np.array([[1, 1, 3, 3, 3, 7], [8, 6, 7, 5, 6, 8], [1, 3, 7, 7, 1, 3]], dtype=dtype)
        pool = [2, 3, 5, 4, 5, 6, 7, 8, 6, 7]       # 1-grams: 2 3 5 4 5; 2-grams: (6,7) (8,6) ... counts says where 2-grams start
        for mode in ("TF", "IDF", "TFIDF"):
            for mn, mx, skip in [(1, 1, 0), (2, 2, 0), (1, 2, 0), (2, 2, 3), (1, 2, 5), (2, 3, 1)]:
                uni = [1, 3, 7, 8, 6]
                bi = [1, 1, 3, 3, 7, 7, 8, 6, 6, 7, 5, 6, 3, 7]
                tri = [1, 1, 3, 3, 3, 3, 1, 3, 7]
                p = uni + bi + tri
                counts = [0, len(uni), len(uni) + len(bi)]
                n_ng = len(uni) + len(bi) // 2 + len(tri) // 3
                idx = list(rng.permutation(n_ng).astype(int))
                w = list(np.round(rng.uniform(0.5, 2.0, n_ng), 3).astype(float))
                attrs = pool_model(p, counts[:mx] if False else counts, idx, mode, mn, mx, skip, w, False, dtype)
                one(f"TfIdfVectorizer_int_{np.dtype(dtype).name}_{mode}_{mn}_{mx}_s{skip}", "TfIdfVectorizer", {"x": x}, tol=1e-6, **attrs)
    words = S(["the", "cat", "sat", "on", "the", "mat"], ["a", "dog", "sat", "on", "the", "log"], ["the", "the", "the", "cat", "cat", "x"])
    uni = ["the", "cat", "sat", "dog", "mat"]
    bi = ["the", "cat", "cat", "sat", "on", "the", "the", "mat", "the", "the"]
    for mode in ("TF", "IDF", "TFIDF"):
        for mn, mx, skip in [(1, 1, 0), (1, 2, 0), (2, 2, 1), (1, 2, 4)]:
            p = uni + bi
            counts = [0, len(uni)]
            n_ng = len(uni) + len(bi) // 2
            idx = list(range(n_ng))[::-1]
            w = list(np.round(rng.uniform(0.5, 2.0, n_ng), 3).astype(float))
            one(f"TfIdfVectorizer_str_{mode}_{mn}_{mx}_s{skip}", "TfIdfVectorizer", {"x": words}, tol=1e-6,
                **pool_model(p, counts, idx, mode, mn, mx, skip, w, True, None))
    one("TfIdfVectorizer_str_1d", "TfIdfVectorizer", {"x": S("the", "cat", "the", "cat", "sat")}, tol=1e-6,
        **pool_model(["the", "cat", "sat", "the", "cat"], [0, 3], [2, 0, 1, 3], "TF", 1, 2, 0, None, True, None))
    one("TfIdfVectorizer_tf_no_weights", "TfIdfVectorizer", {"x": np.array([[1, 2, 1, 2]], dtype=np.int64)}, tol=1e-6,
        **pool_model([1, 2, 1, 2], [0, 2], [0, 1, 2], "TF", 1, 2, 0, None, False, None))
    # A zero-width input row is not generated: the reference runtime aborts the process on it (ours reports a typed error).
    one("TfIdfVectorizer_short_row", "TfIdfVectorizer", {"x": np.array([[1], [2]], dtype=np.int64)}, tol=1e-6,
        **pool_model([1, 2, 1, 2], [0, 2], [0, 1, 2], "TF", 1, 2, 3, None, False, None))


# ---- Cast ------------------------------------------------------------------------------------------------------------------
def cast_cases():
    f = np.array([0.47892547, 1e10, 1e-10, 3.0, -0.0, 0.0, np.nan, np.inf, -np.inf, 16777216, 1.5e38, 123456.789, 0.1, 1e-45, 100000000, -2.5, 99999.5, 0.0001, 0.00001234], np.float32)
    for to, name in [(T.STRING, "string")]:
        one("Cast_float32_to_string", "Cast", {"x": f}, to=to)
        one("Cast_float64_to_string", "Cast", {"x": np.array([0.1, 1e100, 1 / 3, 2.5, 1e-7, 123456789012345678.0, np.nan, -np.inf, 12345678.0, 123456789.0], np.float64)}, to=to)
        one("Cast_float16_to_string", "Cast", {"x": np.array([0.1, 65504, np.inf, 1e-5], np.float16)}, to=to)
        one("Cast_int64_to_string", "Cast", {"x": np.array([0, -5, 2 ** 62, -2 ** 63], np.int64)}, to=to)
        one("Cast_int32_to_string", "Cast", {"x": np.array([0, -5, 2 ** 31 - 1, -2 ** 31], np.int32)}, to=to)
        one("Cast_int8_to_string", "Cast", {"x": np.array([0, -5, 127, -128], np.int8)}, to=to)
        one("Cast_uint8_to_string", "Cast", {"x": np.array([0, 255], np.uint8)}, to=to)
        one("Cast_uint16_to_string", "Cast", {"x": np.array([0, 65535], np.uint16)}, to=to)
        one("Cast_uint32_to_string", "Cast", {"x": np.array([0, 4294967295], np.uint32)}, to=to)
        one("Cast_uint64_to_string", "Cast", {"x": np.array([0, 18446744073709551615], np.uint64)}, to=to)
        one("Cast_bool_to_string", "Cast", {"x": np.array([True, False])}, to=to)
        one("Cast_float32_2d_to_string", "Cast", {"x": f[:16].reshape(4, 4)}, to=to)
        one("Cast_empty_to_string", "Cast", {"x": np.zeros((0, 3), np.float32)}, to=to)
    valid = S("0.47892547", "NaN", "INF", "+INF", "-INF", "-0.0", "1e5", " 3", "3 ", "0x10", "1e50", "inf", "-inf", "nan", "+3", ".5", "5.", "1,5", "1e-50", "Infinity", "-Infinity", "12", "-5", "3.7", "007", "1e3", "0.1e1")
    for to in (T.FLOAT, T.DOUBLE, T.FLOAT16, T.BFLOAT16):
        one(f"Cast_string_to_{T.DataType.Name(to).lower()}", "Cast", {"x": valid}, to=to)
    ints = S("12", "-5", "+7", "0", "3.7", "1e3", " 4", "2147483648", "0x10", "-0", "9223372036854775807", "-9223372036854775808", "123abc", "300", "-1", "65536", "4294967296")
    for to in (T.INT8, T.INT16, T.INT32, T.INT64, T.UINT8, T.UINT16, T.UINT32, T.UINT64, T.BOOL):
        one(f"Cast_string_to_{T.DataType.Name(to).lower()}", "Cast", {"x": ints}, to=to)
    one("Cast_string_to_string", "Cast", {"x": S("a", "b")}, to=T.STRING)
    one("Cast_string_2d_to_float", "Cast", {"x": S(["1", "2"], ["3", "4"])}, to=T.FLOAT)
    one("Cast_string_empty_to_float", "Cast", {"x": np.array([], dtype=object)}, to=T.FLOAT)


# ---- data movement and comparison on strings ---------------------------------------------------------------------------------
def movement_cases():
    a = S(["a", "bb", "c"], ["dd", "e", "ff"])
    a3 = np.array([f"s{i}" for i in range(24)], dtype=object).reshape(2, 3, 4)
    I = lambda *v: np.array(v, dtype=np.int64)
    one("Identity_str", "Identity", {"x": a})
    one("Reshape_str", "Reshape", {"x": a3, "s": I(4, 6)})
    one("Reshape_str_minus1", "Reshape", {"x": a3, "s": I(-1, 2)})
    one("Reshape_str_zero", "Reshape", {"x": a3, "s": I(0, -1)})
    one("Reshape_str_const_shape", "Reshape", {"x": a3}, init={"s": I(6, 4)})
    one("Flatten_str", "Flatten", {"x": a3}, axis=2)
    one("Squeeze_str", "Squeeze", {"x": a.reshape(1, 2, 3, 1), "axes": I(0, 3)})
    one("Squeeze_str_noaxes", "Squeeze", {"x": a.reshape(1, 2, 3, 1)})
    one("Unsqueeze_str", "Unsqueeze", {"x": a, "axes": I(0, -1)})
    one("Concat_str_axis0", "Concat", {"a": a, "b": a, "c": a}, axis=0)
    one("Concat_str_axis1", "Concat", {"a": a, "b": a}, axis=1)
    one("Concat_str_axis_neg", "Concat", {"a": a3, "b": a3}, axis=-1)
    one("Concat_str_const", "Concat", {"a": a}, init={"b": S(["x", "y", "z"])}, axis=0)
    # Gather along axis 0 of a rank-3 string tensor is not generated: the reference runtime copies only the first string of each slice there
    # (the other strings come back empty), which contradicts the specification; our result follows the specification (see the tests).
    one("Gather_str_axis2_neg", "Gather", {"x": a3, "i": I(-1, 0)}, axis=2)
    one("Gather_str_2d_idx", "Gather", {"x": a3, "i": np.array([[0, 1], [2, 3]], dtype=np.int64)}, axis=2)
    one("Gather_str_scalar_idx", "Gather", {"x": a, "i": np.array(1, dtype=np.int64)}, axis=1)
    one("GatherElements_str", "GatherElements", {"x": a, "i": np.array([[0, 1, 2, 0], [2, 1, 0, 0]], dtype=np.int64)}, axis=1)
    one("GatherND_str", "GatherND", {"x": a3, "i": np.array([[0, 1], [1, 2]], dtype=np.int64)})
    one("Slice_str", "Slice", {"x": a3, "st": I(0, 1), "en": I(2, 4), "ax": I(0, 2), "sp": I(1, 2)})
    one("Slice_str_neg_step", "Slice", {"x": a3, "st": I(-1), "en": I(-5), "ax": I(2), "sp": I(-1)})
    one("Slice_str_empty", "Slice", {"x": a3, "st": I(1), "en": I(1), "ax": I(1)})
    one("Split_str", "Split", {"x": a3}, n_out=3, axis=1, num_outputs=3)
    one("Split_str_sizes", "Split", {"x": a3, "sp": I(1, 3)}, n_out=2, axis=2)
    one("Transpose_str", "Transpose", {"x": a3}, perm=[2, 0, 1])
    one("Expand_str", "Expand", {"x": S(["a"], ["b"]), "s": I(2, 3)})
    one("Tile_str", "Tile", {"x": a, "r": I(2, 2)})
    one("Where_str", "Where", {"c": np.array([[True, False, True], [False, False, True]]), "x": a, "y": a3[0, :2, :3] if False else S(["1", "2", "3"], ["4", "5", "6"])})
    one("Where_str_broadcast", "Where", {"c": np.array([True, False, True]), "x": a, "y": S("z")})
    one("Where_str_const", "Where", {"c": np.array([True, False, True]), "x": S("p", "q", "r")}, init={"y": S("-", "-", "-")})
    one("ScatterND_str", "ScatterND", {"x": S("a", "b", "c", "d"), "i": np.array([[1], [3]], dtype=np.int64), "u": S("X", "Y")})
    one("ScatterElements_str", "ScatterElements", {"x": a, "i": np.array([[1, 0]], dtype=np.int64), "u": S(["P", "Q"])}, axis=1)
    one("Compress_str", "Compress", {"x": a, "c": np.array([True, False, True])}, axis=1)
    one("ReverseSequence_str", "ReverseSequence", {"x": a3[:, :, :2].reshape(2, 6) if False else S(["a", "b", "c"], ["d", "e", "f"]), "l": I(2, 3)}, batch_axis=0, time_axis=1)
    one("Equal_str", "Equal", {"a": S("a", "b", "", "é"), "b": S("a", "c", "", "é")})
    one("Equal_str_broadcast", "Equal", {"a": a, "b": S("e")})
    one("Equal_str_scalar", "Equal", {"a": a, "b": np.array("dd", dtype=object)})
    one("Equal_str_empty", "Equal", {"a": np.array([], dtype=object), "b": np.array([], dtype=object)})
    one("Shape_str", "Shape", {"x": a3})
    one("Shape_str_slice", "Shape", {"x": a3}, start=1, end=-1)
    one("Size_str", "Size", {"x": a3})
    one("Size_str_empty", "Size", {"x": np.array([], dtype=object)})


# ---- vectorizer chains exported by skl2onnx (the same operators the pipeline matrix uses, without the model on top) ---------------
def vectorizer_cases():
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
    from skl2onnx import to_onnx
    from skl2onnx.common.data_types import StringTensorType
    words = ["cat", "dog", "mat", "sat", "the", "and", "friends", "Hello", "World", "quick", "fox", "lazy", "jumps", "over", "a", "is", "big", "red", "née", "été"]
    docs = np.array([" ".join(rng.choice(words, int(rng.integers(2, 9)))) for _ in range(80)])
    test = np.array([" ".join(rng.choice(words + ["zebra", "UPPER"], int(rng.integers(1, 9)))) for _ in range(12)] + ["", "the", "Hello hello HELLO", "x-y z_1 A1b2"])
    for name, vec in [("count", CountVectorizer()), ("count_binary_stop", CountVectorizer(stop_words=["the", "a"], binary=True)), ("count_ngram13", CountVectorizer(ngram_range=(1, 3))),
                      ("count_char23", CountVectorizer(analyzer="char", ngram_range=(2, 3))), ("count_nolower", CountVectorizer(lowercase=False)),
                      ("tfidf_nonorm", TfidfVectorizer(norm=None)), ("tfidf_ngram12_nonorm", TfidfVectorizer(ngram_range=(1, 2), norm=None)), ("count_maxfeatures", CountVectorizer(max_features=7))]:
        vec.fit(docs)
        m = to_onnx(vec, initial_types=[("text", StringTensorType([None, 1]))], target_opset={"": 17, "ai.onnx.ml": 3})
        add(f"vectorizer_{name}", m, {"text": test.astype(object).reshape(-1, 1)}, 1e-6)


def main(out):
    import skl2onnx, sklearn
    for fn in (concat_cases, normalizer_cases, split_cases, regex_cases, tokenizer_cases, tfidf_cases, cast_cases, movement_cases, vectorizer_cases):
        fn()
    doc = {"source": f"onnxruntime {ort.__version__}, onnx {onnx.__version__}, numpy {np.__version__}, scikit-learn {sklearn.__version__}, skl2onnx {skl2onnx.__version__}", "cases": cases}
    with gzip.open(out, "wt", encoding="utf-8", compresslevel=9) as f:
        json.dump(doc, f, separators=(",", ":"))
    print(f"{len(cases)} cases written to {out}", file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "testdata/ops-ml/strings.json.gz")
