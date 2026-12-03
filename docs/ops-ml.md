# Tree-ensemble operators (`ai.onnx.ml`)

`TreeEnsembleRegressor` and `TreeEnsembleClassifier` (domain `ai.onnx.ml`, opsets 1 to 3, including the `*_as_tensor` attributes of opset 3), `TreeEnsemble` (opset 5, with `BRANCH_MEMBER`) and `ZipMap` (opset 1). These are what scikit-learn (skl2onnx), XGBoost and LightGBM (onnxmltools) export, with their default options: string class labels and the ZipMap that ends a scikit-learn or LightGBM classifier are supported. A model's other operators in these exports are `Cast` and `Identity` (which already ran). The other operators of the domain (preprocessing, encoders, linear models and SVMs) have their own sections below, strings and the string operators are in [ops-strings.md](ops-strings.md), and [Pipelines](#pipelines) lists scikit-learn pipelines that use them together.

The text is normative for the kernels. Semantics the ONNX text (`Operators-ml.md`) leaves open were settled by ONNX Runtime 1.31.1's output on crafted models; where ONNX Runtime contradicts the specification, the specification is followed and the difference is listed under "Differences from ONNX Runtime".

## Inputs, outputs, types

- Input `X`: float32 or float64, 1-D (read as one row, `[1, F]`) or 2-D `[N, F]`. The classifier also takes int32 and int64; the legacy regressor takes them as well (ONNX Runtime does not). float16 is not supported. A feature id `>= F` is an error at the first run that sees `F`.
- Accumulation happens in the input's type: float32 for float32, float64 for float64 (int inputs use float32). Thresholds are compared as doubles.
- Legacy regressor: `Y` is float32 `[N, n_targets]`. Opset 5 `TreeEnsemble`: `Y` has the input's type.
- Legacy classifier: `Y` the labels `[N]` (int64 for `classlabels_int64s`, a string tensor for `classlabels_strings`), `Z` float32 scores `[N, C]`.
- Shapes, attribute lengths, node, tree and class ids and cycles are validated when the session is created, with sizes checked before anything is allocated; errors are `SessionException` naming the operator and the attribute. The number of targets is limited to 2^20.

## Trees

A tree's root is the first node listed for it. Children are found by node id within the tree. Node modes `BRANCH_LEQ`, `BRANCH_LT`, `BRANCH_GTE`, `BRANCH_GT`, `BRANCH_EQ`, `BRANCH_NEQ` and `LEAF` (opset 5 also `BRANCH_MEMBER`, true when the feature value is in the node's membership set). A NaN feature takes the true branch when `missing_value_tracks_true` is set for that node, and otherwise follows IEEE comparison (every comparison false except `BRANCH_NEQ`).

## Aggregation (regressor and opset 5)

For each target the leaf weights of the trees are combined in tree order, then vote order within a tree:

- `SUM`: running sum from 0; `AVERAGE`: the sum divided by the number of trees; `MIN`, `MAX`: over the leaf votes. A target that received no vote keeps 0.
- `base_values` (length `n_targets`, or absent) are added after aggregation, to a target only if it got a vote in that row, except that with one target they are always added.
- `post_transform` NONE, SOFTMAX, LOGISTIC, SOFTMAX_ZERO and PROBIT are applied elementwise over the targets of a row (softmax over the row).

## Classifier

C is the length of `classlabels_int64s`. Votes are summed per class in the same order.

- **Binary form** (C = 2 and every vote is for class 0): s is class 0's sum, plus `base_values[0]` if class 0 was voted. The scores are `[1-s, s]` when every leaf weight is non-negative and `[-s, s]` otherwise. LOGISTIC gives `[sigmoid(-s), sigmoid(s)]`; SOFTMAX and SOFTMAX_ZERO leave the scores as they are. The label is class 1 when `s > 0.5` (all weights non-negative) or `s > 0`.
- **Votes only for class 1** (C = 2): the label is class 1 when its score is above 0.5 (weights non-negative) or 0.
- **Otherwise**: per-class sums; `base_values` (length C) are added to all classes and mark them scored. The label is the first class with the largest score among scored classes; a row where no class is scored gets label 0. SOFTMAX runs over all classes; SOFTMAX_ZERO leaves classes whose score is exactly 0 out of the sum and outputs 0 for them; LOGISTIC and PROBIT are elementwise.
- With `classlabels_strings` the winning class is chosen as above and its string is written to `Y`; the scores are unchanged.

## ZipMap

`ZipMap` takes float32 scores `[N, C]` and the attribute `classlabels_int64s` or `classlabels_strings` (exactly one, 1 to 2^20 entries, C of them) and makes a sequence of N maps from label to score, in the order the attribute lists the labels. Every map has the same keys. It only moves bits, so it is exact. A score tensor whose column count differs from the label count, whose rank is not 2 or whose type is not float32 is an error when the plan is made.

## Strings and maps in a session

The tensor layer has no string type and no map type, and the numeric kernels never see them. A string tensor or a sequence of maps travels through a plan as one opaque rank-1 `U8` tensor (the packed-value family of `PackedValue`, kinds `StringTensor` and `MapSequence`; the layout is internal and may change). `TensorInfo.Kind` says which: `TensorInfoKind.StringTensor` or `TensorInfoKind.SequenceOfMaps`.

- **Where they come from.** A classifier with `classlabels_strings` (its output 0), ZipMap, a string graph input and a string initializer. A string initializer is held as a packed string tensor.
- **Where they go.** `Identity` (a view of its input), the data-movement and comparison operators of the default domain (Reshape, Concat, Gather, Slice, Where, Equal, Cast to and from strings, ... listed in [ops-strings.md](ops-strings.md)), the string operators, and the kernels of this domain that read strings. Any other operator that would receive one fails when the session is created with `SessionErrorKind.UnsupportedOperator`, naming the operator ("cannot take strings"), rather than reading garbage. The check follows the values from where they enter.
- **Size.** The output size of a string-label classifier depends on which labels win, so that kernel allocates its outputs when it runs, from the run's arena. Steady-state runs allocate nothing from the heap in the numeric path; reading the result into `string[]` and dictionaries allocates, as any managed result does.
- **Strings are UTF-8**; invalid bytes read back as U+FFFD. The readers check every length against the bytes that remain before allocating, refuse more than 2^29 strings or a key set of no keys, and throw `FormatException` for cut-short or inconsistent bytes and `ArgumentException` for a tensor that is not the kind asked for.

### Reading them

`ModelValues` (public) makes and reads the tensors: `Strings(values, shape)`, `IsStrings`, `IsMaps`, `ReadStrings(value[, out shape])`, `ReadInt64Maps(value)` and `ReadStringMaps(value)`. The maps come back as one `IReadOnlyDictionary<TKey, float>` per row, enumerating in the model's class order (the order of ONNX Runtime's dictionaries); the rows share the keys. On the happy path `Model.RunStrings<TIn>`, `RunInt64Maps<TIn>` and `RunStringMaps<TIn>` run the model and return one named output; `Run<TIn, TOut>(input, shape, outputName)` does the same for numeric outputs. A call that names an output of another kind throws a `SessionException` that says which method reads it. Example: [guide/tree-models.md](guide/tree-models.md).

## Post transforms

SOFTMAX and LOGISTIC use the library's own polynomials for float32 (`docs/exact-transcendentals.md`). PROBIT is the inverse normal CDF computed in double with the BCL's logarithm, accurate to about 1e-15. ONNX Runtime's PROBIT is an approximation with up to 0.2% relative error in the tails, so oracle cases with PROBIT use a tolerance of 5e-3.

## Exact mode and threads

Traversal is comparisons and sums in a fixed order, so fast and exact mode run the same code and give the same bits on every ISA, on one thread or many. Rows are processed in chunks of 32 (a constant), each chunk writing only its own rows. Exact mode refuses, at session creation and naming the operator, PROBIT (the BCL logarithm) and every opset 5 `post_transform` other than NONE (the opset 5 post transform has no float64 form that is the same everywhere). Steady-state runs allocate nothing.

## Not supported

- Map-typed graph inputs (`DictVectorizer` pipelines exported with a `map(string, float)` input).
- float16 inputs; more than 2^20 targets or classes.
- A string or map value consumed by an operator that is not in the list of [ops-strings.md](ops-strings.md) (above).
- The GPU package has no kernels for these operators; a session with `Device = Gpu` keeps them on the CPU, the node's reason being "not an ONNX-domain operator", and runs the same results. With `RequireGpu` it fails naming them.

## Differences from ONNX Runtime 1.31.1

Found by running crafted models; each is a place where we follow the specification or the intended meaning.

- **Opset 5 `post_transform` numbering.** The specification numbers it NONE 0, SOFTMAX 1, LOGISTIC 2, SOFTMAX_ZERO 3, PROBIT 4. ONNX Runtime applies LOGISTIC for 1 and SOFTMAX for 2. We follow the specification; the oracle cases feed ONNX Runtime the model with 1 and 2 exchanged.
- **Regressor with one target:** ONNX Runtime drops a second vote for the same target from one leaf; we sum all votes, as the specification says.
- **Binary PROBIT:** ONNX Runtime leaves the second score unset; we give `[probit(s), -probit(s)]`.
- **Two classes with votes for both:** ONNX Runtime labels 1 whenever class 1's score is positive, and some rows read uninitialised memory; we take the argmax.
- **No class scored:** ONNX Runtime reports an error; we give label 0.
- **Opset 5 attribute tensors:** ONNX Runtime wants them in the input's type, integral membership values and non-empty membership sets; we accept any numeric type and empty sets.

## Checks

`tools/ml_oracle.py` builds the cases and runs ONNX Runtime 1.31.1 on them: `testdata/ops-ml/cases.json.gz` (227 cases: scikit-learn trees, forests and gradient boosting through skl2onnx with ZipMap off; XGBoost and LightGBM through onnxmltools; hand-built graphs for every mode, aggregate, post transform and opset) and `testdata/ops-ml/default-exports.json.gz` (210 cases: every classifier and regressor of the matrix below exported with the exporters' default options). The matrix: scikit-learn `DecisionTree`, `RandomForest`, `ExtraTrees`, `GradientBoosting` and `HistGradientBoosting`, classifiers (binary and multi-class, integer and string labels, with ZipMap as the default and without) and regressors; XGBoost classifiers (binary, multi-class) and regressor; LightGBM classifiers (binary, multi-class, integer and string labels, with and without ZipMap) and regressor; all on synthetic data, each at ml opsets 1 and 3 and with and without NaN rows. `HistGradientBoosting*` needs one adaptation: skl2onnx 1.20.0 hands booleans to an integer-list attribute, which the onnx package refuses, so the generator converts those to 0/1 while exporting.

`MlOracleTests` runs each case in both modes on every kernel path and on 1 and 4 threads: labels and strings equal, map keys equal in order, scores within the case tolerance, exact results bit-identical across paths and threads. `EveryDefaultExportIsReadableThroughTheHappyPath` reads every output of every classifier case through `Model.Load` and the accessor for its kind. The operators seen in the default exports are `TreeEnsembleClassifier`, `TreeEnsembleRegressor`, `ZipMap`, `Cast` (int64 labels) and `Identity` (string labels, LightGBM's renamed outputs).

Errors against ONNX Runtime (fast mode, one thread; scaled = max abs error / max abs reference value, at least 1e-3) by case group. The probabilities of ZipMap cases are the map values:

| Case group | Cases | Max abs error | Max scaled error | Label outputs differing |
|---|---|---|---|---|
| cls_C3 | 16 | 7.45E-008 | 9.84E-008 | 0 |
| cls_C3 (PROBIT) | 4 | 4.16E-004 | 2.36E-004 | 0 |
| cls_C5 | 16 | 5.96E-008 | 7.65E-008 | 0 |
| cls_C5 (PROBIT) | 4 | 1.67E-003 | 7.65E-004 | 0 |
| cls_binary | 19 | 7.82E-008 | 8.07E-008 | 0 |
| cls_double | 2 | 5.96E-008 | 6.20E-008 | 0 |
| cls_float | 1 | 2.98E-008 | 3.52E-008 | 0 |
| cls_forest | 1 | 5.96E-008 | 6.01E-008 | 0 |
| cls_int32 | 1 | 0.00E+000 | 0.00E+000 | 0 |
| cls_int64 | 1 | 0.00E+000 | 0.00E+000 | 0 |
| cls_unvoted | 12 | 5.96E-008 | 1.04E-007 | 0 |
| onnxmltools_LGBMClassifier | 8 | 7.45E-008 | 8.90E-008 | 0 |
| onnxmltools_LGBMRegressor | 4 | 0.00E+000 | 0.00E+000 | 0 |
| onnxmltools_XGBClassifier | 8 | 1.19E-007 | 1.22E-007 | 0 |
| onnxmltools_XGBRegressor | 8 | 0.00E+000 | 0.00E+000 | 0 |
| onnxmltools_default_LGBMClassifier int labels, ZipMap | 8 | 5.96E-008 | 8.20E-008 | 0 |
| onnxmltools_default_LGBMClassifier int labels, no ZipMap | 8 | 5.96E-008 | 8.20E-008 | 0 |
| onnxmltools_default_LGBMClassifier string labels, ZipMap | 8 | 5.96E-008 | 8.20E-008 | 0 |
| onnxmltools_default_LGBMClassifier string labels, no ZipMap | 8 | 5.96E-008 | 8.20E-008 | 0 |
| onnxmltools_default_LGBMRegressor | 2 | 0.00E+000 | 0.00E+000 | 0 |
| onnxmltools_default_XGBClassifier int labels | 4 | 5.96E-008 | 6.56E-008 | 0 |
| onnxmltools_default_XGBRegressor | 2 | 0.00E+000 | 0.00E+000 | 0 |
| reg_AVERAGE | 5 | 0.00E+000 | 0.00E+000 | 0 |
| reg_MAX | 5 | 0.00E+000 | 0.00E+000 | 0 |
| reg_MIN | 5 | 0.00E+000 | 0.00E+000 | 0 |
| reg_SUM | 5 | 0.00E+000 | 0.00E+000 | 0 |
| reg_accumulation | 3 | 0.00E+000 | 0.00E+000 | 0 |
| reg_double | 4 | 0.00E+000 | 0.00E+000 | 0 |
| reg_empty | 1 | 0.00E+000 | 0.00E+000 | 0 |
| reg_float | 1 | 0.00E+000 | 0.00E+000 | 0 |
| reg_forest | 1 | 0.00E+000 | 0.00E+000 | 0 |
| reg_input | 1 | 0.00E+000 | 0.00E+000 | 0 |
| reg_leaf | 1 | 0.00E+000 | 0.00E+000 | 0 |
| reg_mode | 12 | 0.00E+000 | 0.00E+000 | 0 |
| reg_post | 4 | 5.96E-008 | 7.97E-008 | 0 |
| reg_post (PROBIT) | 1 | 3.76E-004 | 2.15E-004 | 0 |
| skl2onnx_DecisionTreeClassifier | 8 | 0.00E+000 | 0.00E+000 | 0 |
| skl2onnx_DecisionTreeRegressor | 8 | 0.00E+000 | 0.00E+000 | 0 |
| skl2onnx_GradientBoostingClassifier | 8 | 5.96E-008 | 7.79E-008 | 0 |
| skl2onnx_GradientBoostingRegressor | 4 | 0.00E+000 | 0.00E+000 | 0 |
| skl2onnx_RandomForestClassifier | 8 | 0.00E+000 | 0.00E+000 | 0 |
| skl2onnx_RandomForestRegressor | 8 | 0.00E+000 | 0.00E+000 | 0 |
| skl2onnx_default_DecisionTreeClassifier int labels, ZipMap | 8 | 0.00E+000 | 0.00E+000 | 0 |
| skl2onnx_default_DecisionTreeClassifier int labels, no ZipMap | 8 | 0.00E+000 | 0.00E+000 | 0 |
| skl2onnx_default_DecisionTreeClassifier string labels, ZipMap | 8 | 0.00E+000 | 0.00E+000 | 0 |
| skl2onnx_default_DecisionTreeClassifier string labels, no ZipMap | 8 | 0.00E+000 | 0.00E+000 | 0 |
| skl2onnx_default_DecisionTreeRegressor | 2 | 0.00E+000 | 0.00E+000 | 0 |
| skl2onnx_default_ExtraTreesClassifier int labels, ZipMap | 8 | 0.00E+000 | 0.00E+000 | 0 |
| skl2onnx_default_ExtraTreesClassifier int labels, no ZipMap | 8 | 0.00E+000 | 0.00E+000 | 0 |
| skl2onnx_default_ExtraTreesClassifier string labels, ZipMap | 8 | 0.00E+000 | 0.00E+000 | 0 |
| skl2onnx_default_ExtraTreesClassifier string labels, no ZipMap | 8 | 0.00E+000 | 0.00E+000 | 0 |
| skl2onnx_default_ExtraTreesRegressor | 2 | 0.00E+000 | 0.00E+000 | 0 |
| skl2onnx_default_GradientBoostingClassifier int labels, ZipMap | 8 | 5.96E-008 | 8.43E-008 | 0 |
| skl2onnx_default_GradientBoostingClassifier int labels, no ZipMap | 8 | 5.96E-008 | 8.43E-008 | 0 |
| skl2onnx_default_GradientBoostingClassifier string labels, ZipMap | 8 | 5.96E-008 | 8.43E-008 | 0 |
| skl2onnx_default_GradientBoostingClassifier string labels, no ZipMap | 8 | 5.96E-008 | 8.43E-008 | 0 |
| skl2onnx_default_GradientBoostingRegressor | 2 | 0.00E+000 | 0.00E+000 | 0 |
| skl2onnx_default_HistGradientBoostingClassifier int labels, ZipMap | 8 | 5.96E-008 | 8.10E-008 | 0 |
| skl2onnx_default_HistGradientBoostingClassifier int labels, no ZipMap | 8 | 5.96E-008 | 8.10E-008 | 0 |
| skl2onnx_default_HistGradientBoostingClassifier string labels, ZipMap | 8 | 5.96E-008 | 8.10E-008 | 0 |
| skl2onnx_default_HistGradientBoostingClassifier string labels, no ZipMap | 8 | 5.96E-008 | 8.10E-008 | 0 |
| skl2onnx_default_HistGradientBoostingRegressor | 2 | 0.00E+000 | 0.00E+000 | 0 |
| skl2onnx_default_RandomForestClassifier int labels, ZipMap | 8 | 0.00E+000 | 0.00E+000 | 0 |
| skl2onnx_default_RandomForestClassifier int labels, no ZipMap | 8 | 0.00E+000 | 0.00E+000 | 0 |
| skl2onnx_default_RandomForestClassifier string labels, ZipMap | 8 | 0.00E+000 | 0.00E+000 | 0 |
| skl2onnx_default_RandomForestClassifier string labels, no ZipMap | 8 | 0.00E+000 | 0.00E+000 | 0 |
| skl2onnx_default_RandomForestRegressor | 2 | 0.00E+000 | 0.00E+000 | 0 |
| v5_f32 | 13 | 5.96E-008 | 8.07E-008 | 0 |
| v5_f32 (PROBIT) | 1 | 2.37E-003 | 1.01E-003 | 0 |
| v5_f64 | 13 | 5.23E-008 | 8.39E-008 | 0 |
| v5_f64 (PROBIT) | 1 | 2.86E-003 | 1.16E-003 | 0 |
| v5_set | 1 | 0.00E+000 | 0.00E+000 | 0 |

The table is reproducible with `ONEMODEL_ML_REPORT=<file>` set while running `MlOracleTests`. The largest errors are the PROBIT groups (ONNX Runtime's approximation); the rest are float32 rounding or zero, and every label, string and key order is equal. The two backend cases `test_ai_onnx_ml_tree_ensemble_set_membership` and `_single_tree` pass in both modes (`docs/conformance.md`); the pinned backend data and the onnx 1.23.2 case generator have no case for `ZipMap`.

## Preprocessing and encoders

`Scaler`, `Normalizer`, `Binarizer`, `Imputer`, `FeatureVectorizer`, `ArrayFeatureExtractor`, `OneHotEncoder`, `LabelEncoder` (opsets 1, 2 and 4), `CategoryMapper`, `DictVectorizer` and `CastMap` (domain `ai.onnx.ml`). They are what scikit-learn's scalers, imputers and encoders export through skl2onnx with the default options, and what `ColumnTransformer` and `FeatureUnion` pipelines are made of. The element types are the specification's (`Operators-ml.md`), which is wider than ONNX Runtime's in places (int32 imputing, double binarizing, int16 and int32 label keys); where ONNX Runtime 1.31.1 was the reference for something the specification leaves open, it is listed below.

All of them are exact: every output element is one IEEE add, subtract, multiply, divide or square root in a stated type, or a table lookup or a copy, with no fused multiply-add and no transcendental. Fast and exact mode give the same bits on every kernel path and thread count. None of them threads (they are memory-bound), and numeric-only graphs allocate nothing in steady state.

### Arithmetic

- **Scaler**: `Y = (X - offset) * scale` as separate IEEE operations, float32 output. `offset` and `scale` are both required, of equal length, 1 or the last dimension of the input (a scalar input has one feature). The arithmetic is float32 for float32, int64 and int32 inputs (an integer is first rounded to float32), and float64 for a float64 input (the attribute values widened exactly, the result rounded to float32).
- **Normalizer**: each row (a 1-D input is one row; rank above 2 is an error) divided by its `MAX` (the largest value, not the largest magnitude, NaNs skipped), its `L1` norm (the sum of magnitudes) or its `L2` norm, computed in float32 whatever the input type, summing in increasing index order from +0. A row whose divisor is zero is copied. `L2` is `sqrt(x * x / sum)` with the sign of `x` restored (the specification's formula loses the sign; ONNX Runtime keeps it). Overflow of `x * x` gives NaN, as in ONNX Runtime.
- **Binarizer**: 1 where the value is greater than `threshold`, else 0, in the input's type (float32, float64, int64, int32). A NaN gives 0. The threshold is compared as a double for the types other than float32.
- **Imputer**: a value equal to the replaced value (a NaN replaced value matches NaNs; `-0` equals `0`) becomes the imputed value of its feature. The imputed list has 1 value or one per feature, and it must be the kind that fits the input: floats for float32 and float64, int64s for int64 and int32 (a value that does not fit int32 is an error).
- **FeatureVectorizer**: the inputs (1-D is `[1, C]`; higher ranks are flattened after the first dimension) are copied side by side into a float32 `[N, sum(inputdimensions)]`. Each input contributes exactly `inputdimensions[i]` columns: wider inputs are cut and narrower ones padded with zeros, as ONNX Runtime does. All inputs have the same element type and the same row count. float64 and int64 values are rounded to float32.

### Lookups and moves

- **ArrayFeatureExtractor**: picks entries of the last axis; a 1-D input gives `[1, K]`, an input of rank r gives its leading dimensions and K. The indices (int64, any shape, flattened) must be non-empty and inside the axis; repeated indices repeat. float32, float64, int64, int32 and string inputs.
- **OneHotEncoder**: the output shape is the input's shape plus the category count, float32. Numeric inputs are cut to int64 (toward zero; NaN and out-of-range values give the smallest int64, which no category equals, as on x86) and looked up in `cats_int64s`; strings in `cats_strings`. A category listed twice maps to its last position. An unknown value gives zeros, or, with `zeros` 0, an error naming it when the model runs. A string input needs `cats_strings` and a numeric one `cats_int64s`; the list must be non-empty.
- **LabelEncoder** opsets 2 and 4: one `keys_*` and one `values_*` attribute (`floats`, `int64s`, `strings`; opset 4 also `keys_tensor` and `values_tensor` of string, int64, int32, int16, float or double, 1-D), of equal length. The input has the keys' element type and the output the values'. A key not found gives the default: `default_tensor` (opset 4, one value of the values' type), else `default_string` (`_Unused`), `default_float` (`-0.0`) or `default_int64` (`-1`) by the values' type. The shape is preserved, scalars too. Float keys: `-0` and `0` are one key, and every NaN matches every NaN whatever its bits. For a key listed twice opset 2 takes the first (as ONNX Runtime does) and opset 4 the last (as the specification says; ONNX Runtime takes the first). Opset 1 is a `CategoryMapper` over `classes_strings`: a string gives the index of the last equal class (default `default_int64`, `-1`), an int64 gives `classes_strings[i]` (default `default_string`, `_Unused`); the direction follows the input type.
- **CategoryMapper**: `cats_strings` and `cats_int64s` of equal length. A string gives its int64 (default `default_int64`, `-1`), an int64 gives its string (default `default_string`, `_Unused`), by the input's type; the last of repeated entries wins.
- **DictVectorizer** and **CastMap** take a map, which reaches a session as a packed value (below). `DictVectorizer` gives the `[1, C]` tensor in which position i holds the value of the map's key `vocabulary[i]`, or zero (an empty string for string values) when the map has none. A vocabulary entry listed twice fills every position it occupies, and keys outside the vocabulary are ignored, as in ONNX Runtime. The output has the map's value type (float32, float64, int64 or string); the vocabulary (`string_vocabulary` xor `int64_vocabulary`) must match the key type. An empty map gives zeros. `CastMap` takes int64 keys and float32 or string values. The dense form gives `[1, N]` in ascending key order (for a repeated key, the later entry); the sparse form gives `[1, max_map]` with values placed by key (a key at or above `max_map` is ignored, a negative key is an error). `cast_to` is TO_FLOAT, TO_INT64 (toward zero; NaN and out of range give the smallest int64) or TO_STRING. Strings are parsed as invariant-culture numbers (an unparsable string is an error naming it), and floats are written as `%f` does: six decimals of the exact value, and `nan`, `inf`, `-inf`. A sparse position no key fills is `0` for numbers and the text `0.f` for TO_STRING, which is what ONNX Runtime writes.

### Strings and maps in a session

String tensors are the packed tensors of "Strings and maps in a session" above. These operators read them (`LabelEncoder`, `CategoryMapper`, `OneHotEncoder` and `ArrayFeatureExtractor` on strings) and write them (`LabelEncoder`, `CategoryMapper`, `ArrayFeatureExtractor`, `DictVectorizer` and `CastMap` to strings). A numeric operator after one that writes numbers from strings (a `Scaler` after an `OrdinalEncoder`'s `LabelEncoder`) runs normally; one that would receive the strings themselves is refused when the session is created. Their outputs are allocated when they run, because the plan sees only bytes, as a string-label classifier's are. The operators that read text are marked `AcceptsText` in the kernel contract.

A **map input** is one value. `ModelValues.Map(entries)` makes it from key-value pairs (keys `string` or `long`; values `float`, `double`, `long` or `string`, the type the model's input declares). `ModelValues.IsMap` and `ModelValues.ReadMap<TKey, TValue>` test and read it, `TensorInfoKind.Map` and `PackedKind.Map` name it, and `Session.Run` takes it like any other input. `Model.RunMap<TKey, TValue, TOut>(entries)` runs a model whose one input is a map and whose one output is a tensor. ONNX Runtime's Python API takes the same thing as a dict (not a list of dicts) and accepts only float32 values, so models with other value types are covered by hand-written cases. The packed layout is internal; every length in it is checked against the bytes that remain before anything is sliced, and damaged bytes give `SessionException` (`InvalidInput`).

### Limits and errors

- Attribute lists, tables and tensors may hold up to 2^26 entries; `inputdimensions` entries up to 2^24 and their sum up to 2^26; `max_map` up to 2^26. Attribute problems (one of an exclusive pair missing or both given, unequal lengths, a bad name, a default of the wrong type or count, a tensor attribute that is not 1-D) are `SessionException` (`InvalidModel`) when the session is created. Shape and type problems (a feature count that does not fit `offset`, an input of the wrong element type, an output that would hold more than 2^31 - 1 values) are the same error when the plan for those shapes is made. Bad values met while running (an index outside the axis, an unknown category with `zeros` 0, a damaged map) are `InvalidInput`.
- float16 inputs are not supported. A rank-0 string tensor cannot be made with `ModelValues.Strings`; one read from a model keeps its shape.
- The GPU package has no kernels for these operators; they stay on the CPU like the other `ai.onnx.ml` ones.

### Differences from ONNX Runtime 1.31.1

Where the specification is clear and ONNX Runtime does something else, we follow the specification; where it is silent, ONNX Runtime's output decided (crafted models, recorded in `tools/ml_oracle_preprocess.py`).

- Binarizer takes a NaN (0); ONNX Runtime refuses it. Binarizer, Imputer, Scaler and Normalizer take the specification's wider element types (ONNX Runtime has float32 only for Binarizer and Imputer, and no int32 or float64 Imputer).
- LabelEncoder opset 4: the last of repeated keys wins (the specification); ONNX Runtime keeps the first. Float NaN keys match every NaN in opsets 2 and 4 (ONNX Runtime's opset 2 never matches one).
- LabelEncoder opset 1 and CategoryMapper choose the direction from the input type; neither default attribute is required.
- Imputer and Scaler refuse an attribute length other than 1 or the feature count; ONNX Runtime ignores it or reads past it.
- OneHotEncoder with a string category list and a numeric input (or the reverse) is an error; ONNX Runtime returns zeros. int32 inputs are accepted.
- DictVectorizer with both vocabularies, or none, is an error; ONNX Runtime uses the string one.
- `nan` is written for every NaN whatever its sign bit (printf writes `-nan` for a negative one).

### Checks

`tools/ml_oracle_preprocess.py` builds 256 cases and runs ONNX Runtime 1.31.1 on them. They are hand-built graphs for every operator, opset and attribute form, and scikit-learn transformers exported by skl2onnx with default options (StandardScaler, MinMaxScaler, MaxAbsScaler, RobustScaler, Normalizer, Binarizer, SimpleImputer, OneHotEncoder, OrdinalEncoder, LabelEncoder, DictVectorizer, KBinsDiscretizer, PolynomialFeatures, PowerTransformer, QuantileTransformer, PCA, FeatureUnion, ColumnTransformer and pipelines), in `testdata/ops-ml/preprocess.json.gz`. `PreprocessOracleTests` runs each in both modes on every kernel path and on 1 and 4 threads: strings and integers equal, floats bit-equal for the cases that are all `ai.onnx.ml`, and within 1e-5 scaled where the export also has default-domain arithmetic (MatMul, Pow). Every case matches with zero error. A case whose export needs default-domain operators on strings (a string `OneHotEncoder`'s `Gather` and `Concat`) is reported as deferred until strings travel through those operators. `PreprocessEdgeTests` holds what ONNX Runtime cannot be the oracle for, the hostile attributes, damaged maps and the allocation check. The backend cases `test_ai_onnx_ml_array_feature_extractor`, `_binarizer` and the four `_label_encoder_*` cases pass in both modes.
