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
