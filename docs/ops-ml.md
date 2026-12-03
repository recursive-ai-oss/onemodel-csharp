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

## Linear models and SVMs

`LinearRegressor`, `LinearClassifier`, `SVMClassifier` and `SVMRegressor` (domain `ai.onnx.ml`, opset 1 and every later opset, which do not change them). They are what scikit-learn's linear models and support vector machines export through skl2onnx with the exporters' default options: `LinearRegression`, `Ridge`, `Lasso`, `ElasticNet`, `SGDRegressor`, `LinearSVR` and the other linear regressors; `LogisticRegression` (binary, multinomial, one-against-rest), `RidgeClassifier`, `LinearSVC`; `SVC` and `NuSVC` (every kernel, with and without `probability`); `SVR`, `NuSVR`, `OneClassSVM`. As with the tree operators, semantics the specification (`Operators-ml.md`) leaves open were settled by ONNX Runtime 1.31.1's output on crafted models, and where it contradicts the specification the specification is followed ("Differences from ONNX Runtime" below).

### Inputs, outputs, types

- Input `X`: float32, float64, int32 or int64, 1-D (one row) or 2-D `[N, F]`. Every value is converted to float32 first and all arithmetic is float32 (the sums of an SVM are in double, see below). ONNX Runtime has no float64 or integer kernel for the two regressors; the library takes them. float16 inputs go through the widening adapter like any other operator. The width `F` must equal the model's: the number of coefficients per output, or the number of values per support vector. A mismatch, a rank other than 1 or 2 and every inconsistent attribute length are `SessionException`s naming the operator and the attribute; sizes are checked before anything is allocated.
- `LinearRegressor`: `Y` float32 `[N, targets]`. `LinearClassifier` and `SVMClassifier`: `Y` the labels `[N]` (int64 for `classlabels_ints`, a string tensor for `classlabels_strings`, written as for the tree classifiers) and `Z` the float32 scores (columns below). `SVMRegressor`: `Y` float32 `[N, 1]`; with `one_class` the values are +1 and -1. `Z` is optional.
- A model with at most 2^20 targets or classes. Class labels need two or more entries.

### LinearRegressor

`coefficients` holds `targets` rows of `F` weights, row by row; `intercepts` has `targets` entries or none. `Y[n, t] = sum over f of X[n, f] * coefficients[t, f] + intercepts[t]`, then `post_transform` over the targets of a row (the same transforms as for the tree operators; `SOFTMAX` runs over the row).

### LinearClassifier

One row of `coefficients` per class. For two classes a single row (the score of the second class) is also allowed; `intercepts` then has one entry. `intercepts` is read as one per class when it is absent (ONNX Runtime refuses a model without intercepts; the library takes zeros). `multi_class` is read and has no effect, as in ONNX Runtime.

- **One row per class** (E >= 2 scores): `Z` is the E scores with `post_transform` applied over the row. `Y` is the label of the first of the largest scores, taken before the transform (NaN scores never win, and a row of NaN gives class 0).
- **A single row** (two classes, score s): the label is class 1 when `s > 0`, class 0 otherwise (zero and NaN included). `Z` has two columns: `[1 - s, s]` for NONE, SOFTMAX and SOFTMAX_ZERO; `[sigmoid(-s), sigmoid(s)]` for LOGISTIC; `[probit(1 - s), probit(s)]` for PROBIT. (ONNX Runtime leaves the PROBIT pair partly unset.)

### SVMClassifier

The layout is LIBSVM's one-against-one (Chang and Lin 2011) with ONNX Runtime's sign convention for `rho`. Support vectors are `vectors_per_class[c]` consecutive rows of `support_vectors` (`T` of them, `F` values each, so `F = len(support_vectors) / T`); `coefficients` has `classes - 1` rows of `T` entries; `rho`, `prob_a` and `prob_b` have one entry per pair of classes, pairs in the order (0,1), (0,2), ..., (1,2), ... . A class may have no support vectors.

For a row x let k[s] be the kernel value of support vector s. The score of the pair (i, j), i < j, is the sum of `coefficients[j-1, s] * k[s]` over the support vectors of class i, plus the sum of `coefficients[i, s] * k[s]` over those of class j, plus `rho[pair]` (added, not subtracted). Kernels (`kernel_params` = gamma, coef0, degree, all required except for LINEAR): LINEAR `dot(sv, x)`; POLY `(gamma * dot + coef0)^degree`; RBF `exp(-gamma * |sv - x|^2)`; SIGMOID `tanh(gamma * dot + coef0)`.

- **Label:** each pair votes for class i when its score is `> 0` and for class j otherwise; the class with the most votes wins, the first of equals. This holds with and without probabilities.
- **`Z`, no probabilities** (`prob_a` and `prob_b` absent): for more than two classes the pair scores (`C(C-1)/2` columns). For two classes, with s the pair score: `[-s, s]` for NONE; `[sigmoid(-s), sigmoid(s)]` for LOGISTIC; `[1 - s, s]` for SOFTMAX and SOFTMAX_ZERO; `[probit(1 - s), probit(s)]` for PROBIT.
- **`Z`, probabilities** (`prob_a` and `prob_b` given): Platt's sigmoid per pair, `r = 1 / (1 + exp(A * s + B))`, clipped to `[1e-7, 1 - 1e-7]`. Two classes: `Z = [r, 1 - r]`. More classes: the pairwise coupling of Wu, Lin and Weng (JMLR 2004, method 2, as in the appendix of the LIBSVM paper): minimise `p'Qp` with `sum p = 1` by their iteration, stopping when `max |(Qp)_t - p'Qp| < 0.005 / C` or after `max(100, C)` sweeps, in double. `Z` has one column per class and rows sum to 1. Then `post_transform` is applied over the row (on probabilities, as ONNX Runtime does).
- Other `post_transform` values apply over the row of `Z` as in the linear classifier. SOFTMAX_ZERO follows ONNX Runtime's measured rule: the maximum is taken over every entry, an entry within 1e-7 of zero is not exponentiated and not summed and is scaled by `exp(-max)`, and every entry is divided by the sum, so a row without an entry outside that band divides by zero (NaN for exact zeros).

### SVMRegressor

`n_supports` support vectors (when it is 0, as the specification defaults it, the number of coefficients), `coefficients` one per support vector, `rho` exactly one entry. The score is `sum of coefficients[s] * k[s] + rho[0]`. With `one_class` the output is +1 when the score is above 0 and -1 otherwise (zero and NaN: -1); otherwise `post_transform` is applied to the score as the specification says.

### Arithmetic and exactness

- **Linear models:** each output is `((((0 + x0 w0) + x1 w1) + ...) + intercept)` in float32, features in increasing index, the product and the sum each rounded (no fused multiply-add). Several outputs share one vector register and four rows are interleaved, but every output keeps its own chain, so the result is the scalar loop's bits on every kernel path.
- **SVMs:** the kernel values are computed in vector lanes across the support vectors, each lane with its own chain over the features in increasing index: `acc = acc + sv[f] * x[f]` (RBF: `acc + (sv[f] - x[f])^2`), then the kernel function: the library's `exp` and `tanh` polynomials (`docs/exact-transcendentals.md`) and, for POLY with an integer degree, `base^degree` by repeated squaring (binary digits of `|degree|` from the lowest; a negative degree is the reciprocal; at most 1e9 in magnitude). The coefficient sums are accumulated in double, support vectors in increasing order, class i's range before class j's, then `rho`, then rounded to float32. Platt's sigmoid is the library's float32 sigmoid; the coupling is IEEE double arithmetic.
- **Both modes run the same code**, and the results are bit-identical across kernel paths (scalar, 128-, 256- and 512-bit lanes), arithmetic modes and thread counts. Exact mode refuses at session creation, naming the operator: a `PROBIT` post transform (the BCL's logarithm) and, for SVM, a POLY kernel whose degree is not an integer (the BCL's `pow`); everything else in these four operators is exact. A one-class `SVMRegressor` ignores `post_transform`, so PROBIT does not stop it.
- **Chunks:** rows are split into chunks of 32 for the linear models, and for the SVMs of `clamp(65536 / (T * F padded to 32), 1, 32)` rows (the model's size only); each chunk writes only its own rows. Steady-state runs allocate nothing from the heap (string labels allocate their output from the run's arena, as for the trees).

### Not supported

- More than 2^20 classes or targets.
- The GPU package has no kernels for these operators; a session with `Device = Gpu` keeps them on the CPU.

### Differences from ONNX Runtime 1.31.1

Found by running crafted models; each is a place where we follow the specification or the intended meaning, or where ONNX Runtime is not accurate.

- **`post_transform` on a single score.** ONNX Runtime applies PROBIT but ignores LOGISTIC, SOFTMAX and SOFTMAX_ZERO for a one-target `LinearRegressor`, and ignores every `post_transform` of `SVMRegressor`. The specification says the transform is applied to the output; so do we (LOGISTIC gives `sigmoid(s)`, SOFTMAX gives 1, PROBIT `probit(s)`). The oracle cases for these are computed from the specification (`oracle: spec` in the data).
- **Binary PROBIT.** ONNX Runtime leaves part of the pair unset for a one-row `LinearClassifier` and a two-class `SVMClassifier` without probabilities; we give `[probit(1 - s), probit(s)]`.
- **Two-class probabilities.** ONNX Runtime's logistic for the two-class `SVMClassifier` is not accurate: measured against the exact function, up to 5e-3 absolute (for a score of -8 with `A = -1`, `B = 0` it returns 3e-7 where the exact value is 3.4e-4). For three or more classes it matches LIBSVM's coupling, computed independently in double precision, to 2.3e-7. We compute the exact function; the oracle tolerance for two-class probabilities is 1e-2 scaled.
- **Sums in double.** ONNX Runtime accumulates the coefficient-weighted kernel values in float32; a linear one-class SVM whose score is a small difference of large terms differs from ours by up to 2e-6 absolute (against a double-precision reference ours is the accurate one). The tolerance for those cases is 1e-2 scaled.
- **Attribute lengths.** ONNX Runtime refuses a `LinearClassifier` without `intercepts` and an `SVMRegressor` with `n_supports` 0 (at load or at the first run); we take zero intercepts and the number of coefficients. In the other direction it accepts models the specification does not describe: a `LinearRegressor` whose `intercepts` do not match `targets` (it uses none), a classifier whose `intercepts` and `classlabels` disagree, coefficients, `rho` or support-vector lists longer than the model needs, and an input narrower than the coefficient rows (it reads the first features of each row). We refuse all of those with a typed error naming the attribute.
- **Polynomial degree.** ONNX Runtime uses `pow` for every degree; we use repeated squaring for integer degrees, which differs in the last bit or two and is exact. Non-integer degrees use `Math.Pow` and are not exact; a negative base with a non-integer degree is NaN in both.

### Checks

`tools/ml_oracle_linear.py` builds the cases and runs ONNX Runtime 1.31.1 on them: `testdata/ops-ml/linear-svm.json.gz` (456 cases). Hand-built graphs cover every attribute and form: 1 to 70 features, 1 to 12 classes or targets, one-row and per-class linear classifiers, all four kernels, POLY degrees 0, 1, 2, 3, 5, -1 and 2.5, every post transform for each form, probabilities for 2 to 7 classes, a class without support vectors, string and integer labels, float64, int32 and int64 inputs, 1-D inputs, empty batches and rows of NaN, infinities, 1e30 and -0 (labels and non-finite scores equal), ties, zero scores, SOFTMAX_ZERO edges. scikit-learn exports through skl2onnx with the exporters' default options (ZipMap on, string labels where the labels are strings, and ZipMap off): `LogisticRegression`, `LogisticRegressionCV`, one-against-rest `LogisticRegression`, `RidgeClassifier`, `RidgeClassifierCV`, `LinearSVC`, `SVC` with the linear, RBF, polynomial and sigmoid kernels with and without `probability`, `NuSVC`; `LinearRegression`, `Ridge`, `RidgeCV`, `Lasso`, `ElasticNet`, `SGDRegressor`, `PassiveAggressiveRegressor`, `BayesianRidge`, `ARDRegression`, `HuberRegressor`, `Lars`, `LassoLars`, `OrthogonalMatchingPursuit`, `TheilSenRegressor`, `RANSACRegressor`, `QuantileRegressor`, `LinearSVR`, `SVR` (four kernels), `NuSVR`, and `OneClassSVM` (four kernels), binary and multi-class, one and two targets. `SGDClassifier`, `Perceptron` and `PassiveAggressiveClassifier` export as MatMul, Add and ArgMax and use none of these operators. Each export is a case twice: whole (the ZipMap, Cast, Normalizer and ArrayFeatureExtractor of the pipeline included) and as a "core" case, only the `ai.onnx.ml` node of these four on the model's input; a whole export whose other operators are missing from the library is reported as not run rather than passed. There are no `onnx/backend/test` cases for these four operators, in the frozen 1.22.0 data or in the 1.23.2 case generator.

`LinearSvmOracleTests` runs each case in both modes on every kernel path and on 1 and 4 threads: labels and strings equal, map keys equal in order, scores within the case tolerance, and the results bit-identical across paths, modes and thread counts. `LinearSvmErrorTests` has the hostile and the specification-only cases.

Errors against ONNX Runtime (fast mode, one thread; scaled = max abs error / max abs reference value, at least 1e-3) by case group; the "core" duplicates of the exports are not listed. The probability and one-class groups are the ones with the loose tolerances above. The table is reproducible with `ONEMODEL_ML_REPORT=<file>` set while running `LinearSvmOracleTests`.

| Case group | Cases | Max abs error | Max scaled error | Label outputs differing |
|---|---|---|---|---|
| ARDRegression | 1 | 2.38E-007 | 4.03E-008 | 0 |
| BayesianRidge | 1 | 2.38E-007 | 4.00E-008 | 0 |
| ElasticNet | 2 | 2.38E-007 | 4.04E-008 | 0 |
| HuberRegressor | 1 | 4.77E-007 | 8.08E-008 | 0 |
| Lars | 1 | 4.77E-007 | 7.99E-008 | 0 |
| Lasso | 2 | 2.38E-007 | 4.04E-008 | 0 |
| LassoLars | 1 | 2.38E-007 | 4.04E-008 | 0 |
| LinearRegression | 2 | 4.77E-007 | 7.99E-008 | 0 |
| LinearSVC | 4 | 4.77E-007 | 1.09E-007 | 0 |
| LinearSVR | 1 | 4.77E-007 | 7.71E-008 | 0 |
| LogisticRegression | 4 | 1.19E-007 | 1.20E-007 | 0 |
| LogisticRegressionCV | 2 | 5.96E-008 | 6.51E-008 | 0 |
| NuSVC | 2 | 1.19E-006 | 3.95E-007 | 0 |
| NuSVC_prob | 4 | 2.92E-003 | 2.92E-003 | 0 |
| NuSVR | 1 | 9.54E-007 | 3.28E-007 | 0 |
| OneClassSVM_linear_ml1 | 1 | 2.21E-006 | 2.21E-003 | 0 |
| OneClassSVM_poly_ml1 | 1 | 3.31E-007 | 3.46E-006 | 0 |
| OneClassSVM_rbf_ml1 | 1 | 8.34E-007 | 5.36E-007 | 0 |
| OneClassSVM_sigmoid_ml1 | 1 | 4.77E-007 | 4.23E-007 | 0 |
| OrthogonalMatchingPursuit | 1 | 0.00E+000 | 0.00E+000 | 0 |
| PassiveAggressiveRegressor | 1 | 2.38E-007 | 3.89E-008 | 0 |
| QuantileRegressor | 1 | 2.38E-007 | 4.03E-008 | 0 |
| RANSACRegressor | 1 | 1.19E-007 | 1.99E-008 | 0 |
| Ridge | 2 | 4.77E-007 | 8.03E-008 | 0 |
| RidgeCV | 2 | 4.77E-007 | 8.00E-008 | 0 |
| RidgeClassifier | 4 | 1.19E-007 | 7.45E-008 | 0 |
| RidgeClassifierCV | 2 | 1.19E-007 | 7.68E-008 | 0 |
| SGDRegressor | 1 | 4.77E-007 | 8.01E-008 | 0 |
| SVC_linear | 2 | 1.97E-006 | 5.35E-007 | 0 |
| SVC_linear_prob | 4 | 1.74E-003 | 1.79E-003 | 0 |
| SVC_poly | 2 | 5.96E-007 | 1.89E-007 | 0 |
| SVC_poly_prob | 4 | 3.24E-003 | 3.27E-003 | 0 |
| SVC_rbf | 4 | 1.19E-007 | 6.63E-008 | 0 |
| SVC_rbf_prob | 8 | 2.03E-003 | 2.04E-003 | 0 |
| SVC_sigmoid | 2 | 4.77E-007 | 1.50E-007 | 0 |
| SVC_sigmoid_prob | 4 | 3.29E-003 | 3.42E-003 | 0 |
| SVR_linear | 1 | 8.82E-006 | 1.43E-006 | 0 |
| SVR_poly | 1 | 1.91E-006 | 2.63E-007 | 0 |
| SVR_rbf | 1 | 9.54E-007 | 3.26E-007 | 0 |
| SVR_sigmoid | 1 | 1.91E-006 | 3.89E-007 | 0 |
| TheilSenRegressor | 1 | 2.38E-007 | 4.03E-008 | 0 |
| lincls_1d | 1 | 1.19E-007 | 3.34E-008 | 0 |
| lincls_F1 | 5 | 0.00E+000 | 0.00E+000 | 0 |
| lincls_F3 | 10 | 2.38E-007 | 9.03E-008 | 0 |
| lincls_F40 | 5 | 4.77E-007 | 1.55E-007 | 0 |
| lincls_F8 | 5 | 2.38E-007 | 9.31E-008 | 0 |
| lincls_double | 1 | 4.77E-007 | 9.21E-008 | 0 |
| lincls_empty | 1 | 0.00E+000 | 0.00E+000 | 0 |
| lincls_int32 | 1 | 9.54E-007 | 6.70E-008 | 0 |
| lincls_int64 | 1 | 9.54E-007 | 8.68E-008 | 0 |
| lincls_multi | 1 | 2.38E-007 | 3.88E-008 | 0 |
| lincls_post | 19 | 8.58E-004 | 4.42E-004 | 0 |
| lincls_strings | 3 | 4.77E-007 | 1.04E-007 | 0 |
| lincls_ties | 1 | 4.77E-007 | 3.76E-008 | 0 |
| lincls_wide | 1 | 1.19E-007 | 1.90E-007 | 0 |
| lincls_zero | 1 | 0.00E+000 | 0.00E+000 | 0 |
| linreg_1d | 1 | 2.38E-007 | 8.14E-008 | 0 |
| linreg_F1 | 4 | 0.00E+000 | 0.00E+000 | 0 |
| linreg_F17 | 4 | 2.38E-007 | 1.04E-007 | 0 |
| linreg_F2 | 4 | 2.38E-007 | 7.43E-008 | 0 |
| linreg_F5 | 8 | 4.77E-007 | 1.11E-007 | 0 |
| linreg_F70 | 4 | 4.17E-007 | 1.34E-007 | 0 |
| linreg_double | 1 | 2.38E-007 | 5.47E-008 | 0 |
| linreg_empty | 1 | 0.00E+000 | 0.00E+000 | 0 |
| linreg_int32 | 1 | 1.91E-006 | 1.16E-007 | 0 |
| linreg_int64 | 1 | 1.91E-006 | 1.16E-007 | 0 |
| linreg_nointercept | 1 | 4.77E-007 | 4.84E-008 | 0 |
| linreg_one | 1 | 1.31E-005 | 8.18E-005 | 0 |
| linreg_post | 6 | 1.23E-003 | 5.99E-004 | 0 |
| linreg_spec | 2 | 2.98E-008 | 3.60E-008 | 0 |
| svmcls_1d | 1 | 1.49E-008 | 2.18E-008 | 0 |
| svmcls_LINEAR | 20 | 3.71E-003 | 3.82E-003 | 0 |
| svmcls_POLY | 27 | 4.96E-003 | 8.75E-003 | 0 |
| svmcls_RBF | 20 | 2.14E-003 | 2.72E-003 | 0 |
| svmcls_SIGMOID | 20 | 3.44E-003 | 4.73E-003 | 0 |
| svmcls_double | 1 | 5.96E-008 | 5.52E-008 | 0 |
| svmcls_empty | 3 | 1.19E-007 | 1.03E-007 | 0 |
| svmcls_int32 | 1 | 2.98E-008 | 2.99E-008 | 0 |
| svmcls_int64 | 1 | 5.96E-008 | 6.35E-008 | 0 |
| svmcls_large | 1 | 1.19E-007 | 2.19E-007 | 0 |
| svmcls_post | 14 | 1.59E-003 | 2.54E-003 | 0 |
| svmcls_strings | 3 | 1.19E-007 | 8.89E-008 | 0 |
| svmcls_zero | 1 | 0.00E+000 | 0.00E+000 | 0 |
| svmreg_1d | 1 | 2.98E-008 | 9.49E-008 | 0 |
| svmreg_LINEAR | 6 | 9.54E-007 | 1.76E-007 | 0 |
| svmreg_POLY | 10 | 2.19E-005 | 1.58E-006 | 0 |
| svmreg_RBF | 6 | 1.66E-007 | 6.21E-007 | 0 |
| svmreg_SIGMOID | 6 | 1.79E-007 | 2.16E-007 | 0 |
| svmreg_double | 1 | 5.96E-008 | 1.90E-007 | 0 |
| svmreg_empty | 1 | 0.00E+000 | 0.00E+000 | 0 |
| svmreg_int32 | 1 | 2.24E-008 | 1.64E-007 | 0 |
| svmreg_int64 | 1 | 2.24E-008 | 1.64E-007 | 0 |
| svmreg_oneclass | 5 | 0.00E+000 | 0.00E+000 | 0 |
| svmreg_spec | 2 | 5.96E-008 | 1.00E-007 | 0 |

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

## Pipelines

scikit-learn pipelines exported with the exporters' default options (`tools/ml_pipelines.py`, scikit-learn 1.9.1, skl2onnx 1.20.0, onnxmltools 1.16.0, xgboost 3.4.1, lightgbm 4.7.0, onnx 1.23.2, onnxruntime 1.31.1; synthetic data, seeded) are loaded with `Model.Load`/`Session`, fed their named inputs of mixed kinds and compared with ONNX Runtime's outputs (`testdata/ops-ml/pipelines.json.gz`, `PipelineTests`). Every pipeline runs in fast and exact mode on every kernel path at one and four threads; labels, integers and strings are equal, probabilities and values are within the tolerance of the generator (1e-5 scaled; 1e-4 for KNN, MLP and SVC; 5e-3 for the two-class SVC, see below), and exact results are bit-identical across paths and thread counts.

**74 pipelines attempted: 6 refused by the exporter (not counted against us), 68 exported and run, 68 pass, 0 fail.** Pipelines with a map input (DictVectorizer) are run on eight single-map inputs each.

| Pipeline | Operators of the export | Max abs error | Max scaled error |
|---|---|---|---|
| `ct_LogisticRegression_binary` | Cast, Concat, Gather, Reshape, Where, ArrayFeatureExtractor, Imputer, LabelEncoder, LinearClassifier, OneHotEncoder, Scaler, ZipMap | 1.2e-07 | 1.2e-07 |
| `ct_LogisticRegression_binary_nozipmap` | Cast, Concat, Gather, Reshape, Where, ArrayFeatureExtractor, Imputer, LabelEncoder, LinearClassifier, OneHotEncoder, Scaler | 1.2e-07 | 1.2e-07 |
| `ct_LogisticRegression_multi` | Cast, Concat, Gather, Reshape, Where, ArrayFeatureExtractor, Imputer, LabelEncoder, LinearClassifier, Normalizer, OneHotEncoder, Scaler, ZipMap | 6.0e-08 | 6.1e-08 |
| `ct_LogisticRegression_string_labels` | Cast, Concat, Gather, Identity, Reshape, Where, ArrayFeatureExtractor, Imputer, LabelEncoder, LinearClassifier, Normalizer, OneHotEncoder, Scaler, ZipMap | 6.0e-08 | 6.0e-08 |
| `ct_RandomForestClassifier_binary` | Cast, Concat, Gather, Reshape, Where, ArrayFeatureExtractor, Imputer, LabelEncoder, OneHotEncoder, Scaler, TreeEnsembleClassifier, ZipMap | 0.0e+00 | 0.0e+00 |
| `ct_RandomForestClassifier_binary_nozipmap` | Cast, Concat, Gather, Reshape, Where, ArrayFeatureExtractor, Imputer, LabelEncoder, OneHotEncoder, Scaler, TreeEnsembleClassifier | 0.0e+00 | 0.0e+00 |
| `ct_RandomForestClassifier_multi_str` | Cast, Concat, Gather, Identity, Reshape, Where, ArrayFeatureExtractor, Imputer, LabelEncoder, OneHotEncoder, Scaler, TreeEnsembleClassifier, ZipMap | 0.0e+00 | 0.0e+00 |
| `ct_HistGradientBoostingClassifier_binary` | Cast, Concat, Gather, Reshape, Where, ArrayFeatureExtractor, Imputer, LabelEncoder, OneHotEncoder, Scaler, TreeEnsembleClassifier, ZipMap | 6.0e-08 | 7.7e-08 |
| `ct_GradientBoostingClassifier_multi` | Cast, Concat, Gather, Reshape, Where, ArrayFeatureExtractor, Imputer, LabelEncoder, OneHotEncoder, Scaler, TreeEnsembleClassifier, ZipMap | 6.0e-08 | 1.1e-07 |
| `ct_DecisionTreeClassifier_binary` | Cast, Concat, Gather, Reshape, Where, ArrayFeatureExtractor, Imputer, LabelEncoder, OneHotEncoder, Scaler, TreeEnsembleClassifier, ZipMap | 0.0e+00 | 0.0e+00 |
| `ct_Ridge` | Cast, Concat, Gather, Reshape, Where, ArrayFeatureExtractor, Imputer, LabelEncoder, LinearRegressor, OneHotEncoder, Scaler | 0.0e+00 | 0.0e+00 |
| `ct_RandomForestRegressor` | Cast, Concat, Gather, Reshape, Where, ArrayFeatureExtractor, Imputer, LabelEncoder, OneHotEncoder, Scaler, TreeEnsembleRegressor | 0.0e+00 | 0.0e+00 |
| `ct_GradientBoostingRegressor` | Cast, Concat, Gather, Reshape, Where, ArrayFeatureExtractor, Imputer, LabelEncoder, OneHotEncoder, Scaler, TreeEnsembleRegressor | 0.0e+00 | 0.0e+00 |
| `ct_XGBClassifier_binary` | Cast, Concat, Gather, Reshape, Where, ArrayFeatureExtractor, Imputer, LabelEncoder, OneHotEncoder, Scaler, TreeEnsembleClassifier, ZipMap | 6.0e-08 | 6.8e-08 |
| `ct_XGBClassifier_binary_nozipmap` | Cast, Concat, Gather, Reshape, Where, ArrayFeatureExtractor, Imputer, LabelEncoder, OneHotEncoder, Scaler, TreeEnsembleClassifier | 6.7e-08 | 7.4e-08 |
| `ct_XGBClassifier_multi` | Cast, Concat, Gather, Reshape, Where, ArrayFeatureExtractor, Imputer, LabelEncoder, OneHotEncoder, Scaler, TreeEnsembleClassifier, ZipMap | 6.0e-08 | 7.3e-08 |
| `ct_XGBRegressor` | Cast, Concat, Gather, Reshape, Where, ArrayFeatureExtractor, Imputer, LabelEncoder, OneHotEncoder, Scaler, TreeEnsembleRegressor | 0.0e+00 | 0.0e+00 |
| `ct_LGBMClassifier_binary` | Cast, Concat, Gather, Reshape, Where, ArrayFeatureExtractor, Imputer, LabelEncoder, OneHotEncoder, Scaler, TreeEnsembleClassifier, ZipMap | 6.0e-08 | 8.4e-08 |
| `ct_LGBMClassifier_binary_nozipmap` | Cast, Concat, Gather, Identity, Reshape, Where, ArrayFeatureExtractor, Imputer, LabelEncoder, OneHotEncoder, Scaler, TreeEnsembleClassifier | 6.0e-08 | 8.3e-08 |
| `ct_LGBMClassifier_multi` | Cast, Concat, Gather, Reshape, Where, ArrayFeatureExtractor, Imputer, LabelEncoder, OneHotEncoder, Scaler, TreeEnsembleClassifier, ZipMap | 6.0e-08 | 9.9e-08 |
| `ct_LGBMRegressor` | Cast, Concat, Gather, Identity, Reshape, Where, ArrayFeatureExtractor, Imputer, LabelEncoder, OneHotEncoder, Scaler, TreeEnsembleRegressor | 0.0e+00 | 0.0e+00 |
| `ct_KNeighborsClassifier` | ArgMax, Cast, Concat, Div, Equal, Flatten, Gather, ReduceSum, Reshape, Scan, Sqrt, TopK, Transpose, Where, ArrayFeatureExtractor, Imputer, LabelEncoder, OneHotEncoder, Scaler, ZipMap | 0.0e+00 | 0.0e+00 |
| `ct_KNeighborsRegressor` | Cast, Concat, Flatten, Gather, ReduceMean, Reshape, Scan, Sqrt, TopK, Transpose, Where, ArrayFeatureExtractor, Imputer, LabelEncoder, OneHotEncoder, Scaler | 0.0e+00 | 0.0e+00 |
| `ct_MLPClassifier` | Add, ArgMax, Cast, Concat, Gather, MatMul, Relu, Reshape, Softmax, Where, ArrayFeatureExtractor, Imputer, LabelEncoder, OneHotEncoder, Scaler, ZipMap | 8.9e-08 | 1.0e-07 |
| `ct_MLPRegressor` | Add, Cast, Concat, Gather, MatMul, Relu, Reshape, Where, ArrayFeatureExtractor, Imputer, LabelEncoder, OneHotEncoder, Scaler | 4.8e-07 | 6.1e-08 |
| `ct_GaussianNB` | Add, ArgMax, Cast, Concat, Div, Exp, Gather, Mul, Pow, ReduceLogSumExp, ReduceSum, Reshape, Sub, Where, ArrayFeatureExtractor, Imputer, LabelEncoder, OneHotEncoder, Scaler, ZipMap | 6.3e-07 | 6.3e-07 |
| `ct_SVC_binary` | Cast, Concat, Gather, Reshape, Where, ArrayFeatureExtractor, Imputer, LabelEncoder, OneHotEncoder, SVMClassifier, Scaler, ZipMap | 1.7e-03 | 1.7e-03 |
| `ct_SVC_multi` | Cast, Concat, Gather, Reshape, Where, ArrayFeatureExtractor, Imputer, LabelEncoder, OneHotEncoder, SVMClassifier, Scaler, ZipMap | 1.8e-07 | 1.9e-07 |
| `ct_VotingClassifier` | ArgMax, Cast, Concat, Gather, Mul, Reshape, Sum, Where, ArrayFeatureExtractor, Imputer, LabelEncoder, LinearClassifier, Normalizer, OneHotEncoder, Scaler, TreeEnsembleClassifier, ZipMap | 6.0e-08 | 6.6e-08 |
| `ct_StackingClassifier` | ArgMax, Cast, Concat, Gather, Reshape, Where, ArrayFeatureExtractor, Imputer, LabelEncoder, LinearClassifier, Normalizer, OneHotEncoder, Scaler, TreeEnsembleClassifier, ZipMap | 6.0e-08 | 6.6e-08 |
| `ct_CalibratedClassifierCV` | Add, ArgMax, Cast, Concat, Div, Exp, Gather, Mul, Reshape, Sub, Sum, Where, ArrayFeatureExtractor, Imputer, LabelEncoder, LinearClassifier, OneHotEncoder, Scaler, ZipMap | 6.0e-08 | 6.0e-08 |
| `ct_ordinal_RandomForestClassifier` | Cast, Concat, Reshape, Where, ArrayFeatureExtractor, Imputer, LabelEncoder, Scaler, TreeEnsembleClassifier, ZipMap | 0.0e+00 | 0.0e+00 |
| `ct_ordinal_LogisticRegression` | Cast, Concat, Reshape, Where, ArrayFeatureExtractor, Imputer, LabelEncoder, LinearClassifier, Scaler, ZipMap | 1.2e-07 | 1.2e-07 |
| `ct_remainder_passthrough` | Cast, Concat, Gather, Reshape, Where, ArrayFeatureExtractor, Imputer, LabelEncoder, LinearClassifier, OneHotEncoder, Scaler, ZipMap | 1.2e-07 | 1.2e-07 |
| `ct_remainder_drop_default` | Cast, Concat, Gather, Reshape, Where, ArrayFeatureExtractor, LabelEncoder, LinearClassifier, OneHotEncoder, ZipMap | 6.0e-08 | 8.0e-08 |
| `featureunion_pca_poly` | Cast, Concat, ConstantOfShape, MatMul, ReduceProd, Shape, Sub, ArrayFeatureExtractor, Imputer, LinearClassifier, Scaler, ZipMap | 6.0e-08 | 6.0e-08 |
| `nested_pipelines_svd` | Cast, Concat, Gather, MatMul, Reshape, Where, ArrayFeatureExtractor, Imputer, LabelEncoder, LinearClassifier, Normalizer, OneHotEncoder, Scaler, ZipMap | 1.2e-07 | 1.4e-07 |
| `kbins_onehot_dense` | Add, ArgMax, Cast, Concat, Less, Mul, Reshape, ArrayFeatureExtractor, Imputer, LinearClassifier, OneHotEncoder, ZipMap | 6.0e-08 | 6.7e-08 |
| `kbins_ordinal` | Add, ArgMax, Cast, Concat, Less, Mul, ArrayFeatureExtractor, Imputer, LinearRegressor | 0.0e+00 | 0.0e+00 |
| `polynomial_features_ridge` | Concat, ConstantOfShape, ReduceProd, Shape, ArrayFeatureExtractor, Imputer, LinearRegressor, Scaler | 0.0e+00 | 0.0e+00 |
| `pca_logistic` | Cast, Concat, MatMul, Sub, Imputer, LinearClassifier, Scaler, ZipMap | 6.0e-08 | 6.2e-08 |
| `multinomialnb_onehot` | Add, ArgMax, Cast, Concat, Exp, Gather, MatMul, ReduceLogSumExp, Reshape, Sub, Where, ArrayFeatureExtractor, LabelEncoder, OneHotEncoder, ZipMap | 3.6e-07 | 4.8e-07 |
| `standard_scaler_only_numeric_inputs` | Cast, Concat, Imputer, LinearClassifier, Normalizer, Scaler, ZipMap | 6.0e-08 | 6.0e-08 |
| `text_count_LogisticRegression` | Cast, Flatten, Reshape, StringNormalizer, TfIdfVectorizer, LinearClassifier, ZipMap, Tokenizer | 1.2e-07 | 1.2e-07 |
| `text_count_LogisticRegression_str` | Flatten, Identity, Reshape, StringNormalizer, TfIdfVectorizer, LinearClassifier, ZipMap, Tokenizer | 1.2e-07 | 1.2e-07 |
| `text_count_MultinomialNB` | Add, ArgMax, Cast, Exp, Flatten, MatMul, ReduceLogSumExp, Reshape, StringNormalizer, Sub, TfIdfVectorizer, ArrayFeatureExtractor, ZipMap, Tokenizer | 1.8e-07 | 1.8e-07 |
| `text_tfidf_LogisticRegression` | Cast, Flatten, Mul, Reshape, StringNormalizer, TfIdfVectorizer, LinearClassifier, Normalizer, ZipMap, Tokenizer | 6.0e-08 | 7.3e-08 |
| `text_tfidf_LogisticRegression_str` | Flatten, Identity, Mul, Reshape, StringNormalizer, TfIdfVectorizer, LinearClassifier, Normalizer, ZipMap, Tokenizer | 6.0e-08 | 7.3e-08 |
| `text_tfidf_MultinomialNB` | Add, ArgMax, Cast, Exp, Flatten, MatMul, Mul, ReduceLogSumExp, Reshape, StringNormalizer, Sub, TfIdfVectorizer, ArrayFeatureExtractor, Normalizer, ZipMap, Tokenizer | 3.0e-07 | 3.8e-07 |
| `text_tfidf_ngram12_LogisticRegression` | Cast, Flatten, Mul, Reshape, StringNormalizer, TfIdfVectorizer, LinearClassifier, Normalizer, ZipMap, Tokenizer | 6.0e-08 | 8.8e-08 |
| `text_tfidf_ngram12_LogisticRegression_str` | Flatten, Identity, Mul, Reshape, StringNormalizer, TfIdfVectorizer, LinearClassifier, Normalizer, ZipMap, Tokenizer | 6.0e-08 | 8.8e-08 |
| `text_tfidf_ngram12_MultinomialNB` | Add, ArgMax, Cast, Exp, Flatten, MatMul, Mul, ReduceLogSumExp, Reshape, StringNormalizer, Sub, TfIdfVectorizer, ArrayFeatureExtractor, Normalizer, ZipMap, Tokenizer | 6.9e-07 | 9.4e-07 |
| `text_count_stopwords_binary_LogisticRegression` | Cast, Flatten, Reshape, StringNormalizer, TfIdfVectorizer, LinearClassifier, ZipMap, Tokenizer | 1.2e-07 | 1.3e-07 |
| `text_count_stopwords_binary_LogisticRegression_str` | Cast, Flatten, Identity, Reshape, StringNormalizer, TfIdfVectorizer, LinearClassifier, ZipMap, Tokenizer | 1.2e-07 | 1.3e-07 |
| `text_count_stopwords_binary_MultinomialNB` | Add, ArgMax, Cast, Exp, Flatten, MatMul, ReduceLogSumExp, Reshape, StringNormalizer, Sub, TfIdfVectorizer, ArrayFeatureExtractor, ZipMap, Tokenizer | 6.0e-08 | 6.2e-08 |
| `text_count_char_LogisticRegression` | Cast, Flatten, Reshape, StringNormalizer, TfIdfVectorizer, LinearClassifier, ZipMap, Tokenizer | 6.3e-08 | 6.3e-08 |
| `text_count_char_LogisticRegression_str` | Flatten, Identity, Reshape, StringNormalizer, TfIdfVectorizer, LinearClassifier, ZipMap, Tokenizer | 6.3e-08 | 6.3e-08 |
| `text_count_char_MultinomialNB` | Add, ArgMax, Cast, Exp, Flatten, MatMul, ReduceLogSumExp, Reshape, StringNormalizer, Sub, TfIdfVectorizer, ArrayFeatureExtractor, ZipMap, Tokenizer | 3.0e-08 | 3.0e-08 |
| `dv_str_RandomForest` (x8 maps) | Cast, DictVectorizer, TreeEnsembleClassifier, ZipMap | 0.0e+00 | 0.0e+00 |
| `dv_str_RandomForest_str_labels` (x8 maps) | Identity, DictVectorizer, TreeEnsembleClassifier, ZipMap | 0.0e+00 | 0.0e+00 |
| `dv_str_GradientBoosting` (x8 maps) | Cast, DictVectorizer, TreeEnsembleClassifier, ZipMap | 6.0e-08 | 8.0e-08 |
| `dv_str_LogisticRegression` (x8 maps) | Cast, DictVectorizer, LinearClassifier, ZipMap | 6.0e-08 | 1.0e-07 |
| `dv_str_LogisticRegression_str_labels` (x8 maps) | Identity, DictVectorizer, LinearClassifier, ZipMap | 6.0e-08 | 8.9e-08 |
| `dv_int_RandomForest` (x8 maps) | Cast, DictVectorizer, TreeEnsembleClassifier, ZipMap | 0.0e+00 | 0.0e+00 |
| `dv_int_LogisticRegression` (x8 maps) | Cast, DictVectorizer, LinearClassifier, ZipMap | 6.0e-08 | 6.4e-08 |
| `ct_LinearSVC_registered_nozipmap` | Cast, Concat, Gather, Reshape, Where, ArrayFeatureExtractor, Imputer, LabelEncoder, LinearClassifier, OneHotEncoder, Scaler | 6.0e-08 | 3.1e-08 |
| `text_count_LinearSVC_registered_nozipmap` | Flatten, Reshape, StringNormalizer, TfIdfVectorizer, ArrayFeatureExtractor, LinearClassifier, Tokenizer | 0.0e+00 | 0.0e+00 |
| `text_tfidf_LinearSVC_registered_nozipmap` | Flatten, Mul, Reshape, StringNormalizer, TfIdfVectorizer, ArrayFeatureExtractor, LinearClassifier, Normalizer, Tokenizer | 6.0e-08 | 2.8e-08 |

Absolute error is the largest over all outputs (probabilities, values), both modes and every path; scaled is that divided by the largest reference value of the output. `ct_` rows use a ColumnTransformer (imputer, scaler, one-hot or ordinal encoder) over five columns of float, int64 and string types; `text_` rows are `CountVectorizer`/`TfidfVectorizer` into a classifier on a string input; `dv_` rows take a `map(string or int64, float)` input.

### What was refused, and what is not covered

- `ct_LinearSVC`: exporter-refused. Option 'zipmap' not in ['nocl', 'output_class_labels', 'raw_scores'] for class 'LinearSVC'.
- `text_count_LinearSVC`: exporter-refused. Option 'zipmap' not in ['nocl', 'output_class_labels', 'raw_scores'] for class 'LinearSVC'.
- `text_tfidf_LinearSVC`: exporter-refused. Option 'zipmap' not in ['nocl', 'output_class_labels', 'raw_scores'] for class 'LinearSVC'.
- `text_tfidf_ngram12_LinearSVC`: exporter-refused. Option 'zipmap' not in ['nocl', 'output_class_labels', 'raw_scores'] for class 'LinearSVC'.
- `text_count_stopwords_binary_LinearSVC`: exporter-refused. Option 'zipmap' not in ['nocl', 'output_class_labels', 'raw_scores'] for class 'LinearSVC'.
- `text_count_char_LinearSVC`: exporter-refused. Option 'zipmap' not in ['nocl', 'output_class_labels', 'raw_scores'] for class 'LinearSVC'.
- LinearSVC is refused by skl2onnx 1.20.0 itself, with its default options, as the last step of a pipeline. The three `*_LinearSVC_registered_nozipmap` rows above export it the documented `update_registered_converter` way with the option declared and ZipMap off (non-default; the ZipMap of a binary LinearSVC is refused by ONNX Runtime too).
- `ct_SVC_binary`: ONNX Runtime's two-class SVM probability is inexact (above), so its tolerance is 5e-3; the label is equal.
- An empty map input is refused by ONNX Runtime, so no DictVectorizer run uses one.
- Not in the matrix: estimators skl2onnx cannot export with default options, and options other than the defaults (apart from the rows named above).
