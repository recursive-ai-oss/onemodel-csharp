using System;
using System.Collections.Generic;
using System.Numerics;
using RecursiveAI.OneModel.Graph.Runtime;
using RecursiveAI.OneModel.Tensors;

namespace RecursiveAI.OneModel.Graph.Operators.Ml;

/// <summary>How a tree ensemble combines the leaf values that fall on one target.</summary>
internal enum LeafAggregate
{
    Average = 0,
    Sum = 1,
    Min = 2,
    Max = 3,
}

/// <summary>The comparison at an interior node, numbered as ONNX opset 5 numbers them.</summary>
internal enum NodeCompare : byte
{
    Leq = 0,
    Lt = 1,
    Gte = 2,
    Gt = 3,
    Eq = 4,
    Neq = 5,
    Member = 6,
}

/// <summary>
/// A tree ensemble read from the attributes of TreeEnsembleRegressor, TreeEnsembleClassifier (opsets 1 and 3) or TreeEnsemble (opset
/// 5), checked, and laid out for evaluation. All three forms become the same thing: interior nodes with two child references, and
/// leaves that each carry a list of (target, weight) votes. A child reference r is an interior node when r &gt;= 0 and leaf <c>~r</c>
/// otherwise, so a tree that is a single leaf has a negative root. Immutable after construction; shared by every run.
/// </summary>
internal sealed class TreeEnsembleModel
{
    // Upper bounds that keep a hostile model from asking for absurd output widths; the attribute arrays themselves are already in
    // memory, so their lengths need no further bound.
    public const int MaxTargets = 1 << 20;

    // Interior nodes, indexed by branch number.
    public int[] Feature = [];
    public int[] TrueRef = [];
    public int[] FalseRef = [];
    public NodeCompare[] Compare = [];
    public bool[] MissingTrue = [];
    public double[] Split = [];
    // For BRANCH_MEMBER nodes: the node's set is SetValues[SetStart[n] .. SetStart[n + 1]), sorted ascending.
    public int[] SetStart = [];
    public double[] SetValues = [];

    // One root reference per tree, in tree order (the order trees are summed in).
    public int[] Roots = [];

    // Leaf l holds votes LeafStart[l] .. LeafStart[l + 1].
    public int[] LeafStart = [];
    public int[] VoteTarget = [];
    public double[] VoteWeight = [];

    /// <summary>The number of outputs per row: targets of a regressor, classes of a classifier.</summary>
    public int Targets;

    /// <summary>One more than the largest feature id any node reads (0 when there are no interior nodes).</summary>
    public int FeaturesNeeded;

    /// <summary>The number of trees.</summary>
    public int TreeCount => Roots.Length;

    /// <summary>True when every leaf weight is at least zero (a classifier's weights are then probabilities or votes).</summary>
    public bool WeightsNonNegative;

    /// <summary>For each target, whether any leaf votes for it.</summary>
    public bool[] TargetVoted = [];

    /// <summary>Follows one row down the tree rooted at <paramref name="root"/> and returns the leaf number it ends in.</summary>
    public int FindLeaf<TX>(int root, ReadOnlySpan<TX> row)
        where TX : unmanaged, INumberBase<TX>
    {
        int r = root;
        while (r >= 0)
        {
            double v = double.CreateTruncating(row[Feature[r]]);
            bool toTrue;
            if (double.IsNaN(v))
            {
                // A missing value goes where the node says; BRANCH_NEQ treats NaN as "not equal", like IEEE comparison does.
                toTrue = MissingTrue[r] || Compare[r] == NodeCompare.Neq;
            }
            else
            {
                switch (Compare[r])
                {
                    case NodeCompare.Leq: toTrue = v <= Split[r]; break;
                    case NodeCompare.Lt: toTrue = v < Split[r]; break;
                    case NodeCompare.Gte: toTrue = v >= Split[r]; break;
                    case NodeCompare.Gt: toTrue = v > Split[r]; break;
                    case NodeCompare.Eq: toTrue = v == Split[r]; break;
                    case NodeCompare.Neq: toTrue = v != Split[r]; break;
                    default: toTrue = Contains(r, v); break;
                }
            }

            r = toTrue ? TrueRef[r] : FalseRef[r];
        }

        return ~r;
    }

    private bool Contains(int node, double v)
    {
        int lo = SetStart[node], hi = SetStart[node + 1];
        return Array.BinarySearch(SetValues, lo, hi - lo, v) >= 0;
    }

    // ---- reading and checking the attributes ------------------------------------------------------------------------------

    /// <summary>
    /// Reads the node and vote attributes of TreeEnsembleRegressor (<paramref name="classifier"/> false) or TreeEnsembleClassifier.
    /// <paramref name="targets"/> is n_targets or the class count.
    /// </summary>
    public static TreeEnsembleModel FromLegacy(NodeInfo node, bool classifier, int targets)
    {
        if (targets < 1 || targets > MaxTargets)
        {
            throw node.Error($"the number of {(classifier ? "classes" : "targets")} is {targets}; it must be between 1 and {MaxTargets}");
        }

        long[] treeIds = Ints(node, "nodes_treeids");
        int count = treeIds.Length;
        if (count == 0)
        {
            throw node.Error("nodes_treeids is empty: the ensemble has no nodes");
        }

        long[] nodeIds = SameLength(node, "nodes_nodeids", count);
        long[] featureIds = SameLength(node, "nodes_featureids", count);
        long[] trueIds = SameLength(node, "nodes_truenodeids", count);
        long[] falseIds = SameLength(node, "nodes_falsenodeids", count);
        string[] modes = Strings(node, "nodes_modes", count);
        double[] values = Reals(node, "nodes_values", count, required: true)!;
        long[]? missing = node.Has("nodes_missing_value_tracks_true") ? SameLength(node, "nodes_missing_value_tracks_true", count) : null;

        string prefix = classifier ? "class" : "target";
        long[] voteTrees = Ints(node, prefix + "_treeids");
        int votes = voteTrees.Length;
        long[] voteNodes = SameLength(node, prefix + "_nodeids", votes);
        long[] voteIds = SameLength(node, prefix + "_ids", votes);
        double[] voteWeights = Reals(node, prefix + "_weights", votes, required: true)!;

        var m = new TreeEnsembleModel { Targets = targets };

        // Each (tree, node id) names one node; a tree's first node in attribute order is its root.
        var index = new Dictionary<(long Tree, long Node), int>(count);
        var treeOrder = new Dictionary<long, int>();
        var rootOf = new List<int>();
        for (int i = 0; i < count; i++)
        {
            if (!index.TryAdd((treeIds[i], nodeIds[i]), i))
            {
                throw node.Error($"node id {nodeIds[i]} appears twice in tree {treeIds[i]} (nodes_nodeids entry {i})");
            }

            if (treeOrder.TryAdd(treeIds[i], rootOf.Count))
            {
                rootOf.Add(i);
            }
        }

        // Interior nodes and leaves get their own numbers, in attribute order.
        var refOf = new int[count];
        int branches = 0, leaves = 0;
        for (int i = 0; i < count; i++)
        {
            refOf[i] = modes[i] == "LEAF" ? ~leaves++ : branches++;
        }

        m.Feature = new int[branches];
        m.TrueRef = new int[branches];
        m.FalseRef = new int[branches];
        m.Compare = new NodeCompare[branches];
        m.MissingTrue = new bool[branches];
        m.Split = new double[branches];
        m.SetStart = new int[branches + 1];
        for (int i = 0; i < count; i++)
        {
            if (modes[i] == "LEAF")
            {
                continue;
            }

            int b = refOf[i];
            m.Compare[b] = modes[i] switch
            {
                "BRANCH_LEQ" => NodeCompare.Leq,
                "BRANCH_LT" => NodeCompare.Lt,
                "BRANCH_GTE" => NodeCompare.Gte,
                "BRANCH_GT" => NodeCompare.Gt,
                "BRANCH_EQ" => NodeCompare.Eq,
                "BRANCH_NEQ" => NodeCompare.Neq,
                _ => throw node.Error($"nodes_modes entry {i} is '{modes[i]}'; expected BRANCH_LEQ, BRANCH_LT, BRANCH_GTE, BRANCH_GT, BRANCH_EQ, BRANCH_NEQ or LEAF"),
            };
            if (featureIds[i] < 0 || featureIds[i] >= int.MaxValue)
            {
                throw node.Error($"nodes_featureids entry {i} is {featureIds[i]}; feature ids must be non-negative");
            }

            m.Feature[b] = (int)featureIds[i];
            m.Split[b] = values[i];
            m.MissingTrue[b] = missing is not null && missing[i] != 0;
            m.TrueRef[b] = Child(node, index, refOf, treeIds[i], trueIds[i], i, "nodes_truenodeids");
            m.FalseRef[b] = Child(node, index, refOf, treeIds[i], falseIds[i], i, "nodes_falsenodeids");
        }

        m.Roots = new int[rootOf.Count];
        for (int t = 0; t < rootOf.Count; t++)
        {
            m.Roots[t] = refOf[rootOf[t]];
        }

        // The votes, grouped by leaf and kept in attribute order inside a leaf.
        m.LeafStart = new int[leaves + 1];
        var voteLeaf = new int[votes];
        for (int v = 0; v < votes; v++)
        {
            if (!index.TryGetValue((voteTrees[v], voteNodes[v]), out int at))
            {
                throw node.Error($"{prefix}_nodeids entry {v} names node {voteNodes[v]} of tree {voteTrees[v]}, which does not exist");
            }

            if (refOf[at] >= 0)
            {
                throw node.Error($"{prefix}_nodeids entry {v} names node {voteNodes[v]} of tree {voteTrees[v]}, which is not a leaf");
            }

            if (voteIds[v] < 0 || voteIds[v] >= targets)
            {
                throw node.Error($"{prefix}_ids entry {v} is {voteIds[v]}; it must be between 0 and {targets - 1}");
            }

            voteLeaf[v] = ~refOf[at];
            m.LeafStart[voteLeaf[v] + 1]++;
        }

        for (int l = 0; l < leaves; l++)
        {
            m.LeafStart[l + 1] += m.LeafStart[l];
        }

        m.VoteTarget = new int[votes];
        m.VoteWeight = new double[votes];
        var fill = new int[leaves];
        for (int v = 0; v < votes; v++)
        {
            int slot = m.LeafStart[voteLeaf[v]] + fill[voteLeaf[v]]++;
            m.VoteTarget[slot] = (int)voteIds[v];
            m.VoteWeight[slot] = voteWeights[v];
        }

        m.Finish(node);
        return m;
    }

    private static int Child(NodeInfo node, Dictionary<(long Tree, long Node), int> index, int[] refOf, long tree, long id, int at, string attr)
    {
        if (!index.TryGetValue((tree, id), out int target))
        {
            throw node.Error($"{attr} entry {at} is {id}, but tree {tree} has no node with that id");
        }

        return refOf[target];
    }

    /// <summary>Reads the attributes of the opset 5 TreeEnsemble operator. <paramref name="attributeType"/> is F32 or F64: the type of the tensor attributes.</summary>
    public static TreeEnsembleModel FromV5(NodeInfo node, out int targets, out DType attributeType, out LeafAggregate aggregate, out PostTransform post)
    {
        long n = node.GetInt("n_targets", 0);
        if (n < 1 || n > MaxTargets)
        {
            throw node.Error($"n_targets is {n}; it must be between 1 and {MaxTargets}");
        }

        targets = (int)n;
        long agg = node.GetInt("aggregate_function", 1);
        if (agg is < 0 or > 3)
        {
            throw node.Error($"aggregate_function is {agg}; expected 0 (AVERAGE), 1 (SUM), 2 (MIN) or 3 (MAX)");
        }

        aggregate = (LeafAggregate)agg;
        long pt = node.GetInt("post_transform", 0);
        if (pt is < 0 or > 4)
        {
            throw node.Error($"post_transform is {pt}; expected 0 (NONE), 1 (SOFTMAX), 2 (LOGISTIC), 3 (SOFTMAX_ZERO) or 4 (PROBIT)");
        }

        post = (PostTransform)pt;

        long[] featureIds = Ints(node, "nodes_featureids");
        int count = featureIds.Length;
        if (count == 0)
        {
            throw node.Error("nodes_featureids is empty: the ensemble has no nodes");
        }

        long[] trueIds = SameLength(node, "nodes_truenodeids", count);
        long[] falseIds = SameLength(node, "nodes_falsenodeids", count);
        long[] trueLeaf = SameLength(node, "nodes_trueleafs", count);
        long[] falseLeaf = SameLength(node, "nodes_falseleafs", count);
        long[]? missing = node.Has("nodes_missing_value_tracks_true") ? SameLength(node, "nodes_missing_value_tracks_true", count) : null;
        byte[] modes = TensorBytes(node, "nodes_modes", count);
        double[] splits = TensorReals(node, "nodes_splits", count, out DType splitType);

        long[] leafTargets = Ints(node, "leaf_targetids");
        int leafCount = leafTargets.Length;
        double[] weights = TensorReals(node, "leaf_weights", leafCount, out DType weightType);
        if (splitType != weightType)
        {
            throw node.Error("nodes_splits and leaf_weights must have the same element type");
        }

        attributeType = splitType;

        long[] roots = Ints(node, "tree_roots");
        if (roots.Length == 0)
        {
            throw node.Error("tree_roots is empty: the ensemble has no trees");
        }

        var m = new TreeEnsembleModel { Targets = targets };
        m.Feature = new int[count];
        m.TrueRef = new int[count];
        m.FalseRef = new int[count];
        m.Compare = new NodeCompare[count];
        m.MissingTrue = new bool[count];
        m.Split = splits;
        m.SetStart = new int[count + 1];

        // BRANCH_MEMBER nodes take their sets from membership_values, in node order, each set ended by a NaN.
        double[] members = [];
        if (node.Has("membership_values"))
        {
            members = TensorReals(node, "membership_values", -1, out DType memberType);
            if (memberType != splitType)
            {
                throw node.Error("membership_values must have the same element type as nodes_splits");
            }
        }

        var setValues = new List<double>();
        int cursor = 0;
        for (int i = 0; i < count; i++)
        {
            if (modes[i] > (byte)NodeCompare.Member)
            {
                throw node.Error($"nodes_modes entry {i} is {modes[i]}; expected 0 to 6");
            }

            m.Compare[i] = (NodeCompare)modes[i];
            if (featureIds[i] < 0 || featureIds[i] >= int.MaxValue)
            {
                throw node.Error($"nodes_featureids entry {i} is {featureIds[i]}; feature ids must be non-negative");
            }

            m.Feature[i] = (int)featureIds[i];
            m.MissingTrue[i] = missing is not null && missing[i] != 0;
            m.TrueRef[i] = V5Child(node, trueIds[i], trueLeaf[i], i, "nodes_truenodeids", "nodes_trueleafs", count, leafCount);
            m.FalseRef[i] = V5Child(node, falseIds[i], falseLeaf[i], i, "nodes_falsenodeids", "nodes_falseleafs", count, leafCount);
            m.SetStart[i] = setValues.Count;
            if (m.Compare[i] == NodeCompare.Member)
            {
                int first = setValues.Count;
                if (cursor >= members.Length)
                {
                    throw node.Error($"node {i} is BRANCH_MEMBER but membership_values has no set left for it");
                }

                while (cursor < members.Length && !double.IsNaN(members[cursor]))
                {
                    setValues.Add(members[cursor++]);
                }

                cursor++; // the NaN that ends the set
                setValues.Sort(first, setValues.Count - first, null);
            }
        }

        m.SetStart[count] = setValues.Count;
        if (cursor < members.Length)
        {
            throw node.Error("membership_values holds more sets than there are BRANCH_MEMBER nodes");
        }

        m.SetValues = setValues.ToArray();

        m.Roots = new int[roots.Length];
        for (int t = 0; t < roots.Length; t++)
        {
            if (roots[t] < 0 || roots[t] >= count)
            {
                throw node.Error($"tree_roots entry {t} is {roots[t]}; it must be a node index below {count}");
            }

            m.Roots[t] = (int)roots[t];
        }

        // Each leaf is one vote.
        m.LeafStart = new int[leafCount + 1];
        m.VoteTarget = new int[leafCount];
        m.VoteWeight = weights;
        for (int l = 0; l < leafCount; l++)
        {
            if (leafTargets[l] < 0 || leafTargets[l] >= targets)
            {
                throw node.Error($"leaf_targetids entry {l} is {leafTargets[l]}; it must be between 0 and {targets - 1}");
            }

            m.VoteTarget[l] = (int)leafTargets[l];
            m.LeafStart[l + 1] = l + 1;
        }

        m.Finish(node);
        return m;
    }

    private static int V5Child(NodeInfo node, long id, long isLeaf, int at, string idAttr, string leafAttr, int nodes, int leaves)
    {
        if (isLeaf is not (0 or 1))
        {
            throw node.Error($"{leafAttr} entry {at} is {isLeaf}; it must be 0 or 1");
        }

        long limit = isLeaf == 1 ? leaves : nodes;
        if (id < 0 || id >= limit)
        {
            throw node.Error($"{idAttr} entry {at} is {id}, outside the {(isLeaf == 1 ? "leaf_* entries" : "nodes_* entries")} (0 to {limit - 1})");
        }

        return isLeaf == 1 ? ~(int)id : (int)id;
    }

    // Checks that no tree loops back on itself, and fills the derived facts.
    private void Finish(NodeInfo node)
    {
        int branches = Feature.Length;
        int maxFeature = -1;
        for (int b = 0; b < branches; b++)
        {
            maxFeature = Math.Max(maxFeature, Feature[b]);
        }

        FeaturesNeeded = maxFeature + 1;

        // Depth-first from every root with an explicit stack; state 1 = on the current path, 2 = finished. Reaching a node on the
        // current path again means a cycle. Shared subtrees are visited once.
        var state = new byte[branches];
        var stack = new Stack<(int Node, int Next)>();
        for (int t = 0; t < Roots.Length; t++)
        {
            if (Roots[t] < 0 || state[Roots[t]] == 2)
            {
                continue;
            }

            stack.Push((Roots[t], 0));
            state[Roots[t]] = 1;
            while (stack.Count > 0)
            {
                (int n, int next) = stack.Pop();
                if (next == 2)
                {
                    state[n] = 2;
                    continue;
                }

                stack.Push((n, next + 1));
                int child = next == 0 ? TrueRef[n] : FalseRef[n];
                if (child < 0 || state[child] == 2)
                {
                    continue;
                }

                if (state[child] == 1)
                {
                    throw node.Error($"the tree rooted at {(Roots.Length > 1 ? "root " + t : "its root")} contains a cycle: a branch leads back to a node above it");
                }

                state[child] = 1;
                stack.Push((child, 0));
            }
        }

        WeightsNonNegative = true;
        for (int v = 0; v < VoteWeight.Length; v++)
        {
            if (!(VoteWeight[v] >= 0.0))
            {
                WeightsNonNegative = false;
                break;
            }
        }

        TargetVoted = new bool[Targets];
        for (int v = 0; v < VoteTarget.Length; v++)
        {
            TargetVoted[VoteTarget[v]] = true;
        }
    }

    // ---- attribute helpers ---------------------------------------------------------------------------------------------------

    private static long[] Ints(NodeInfo node, string name)
    {
        IrAttr? a = node.Find(name);
        if (a is null)
        {
            throw node.Error($"required attribute '{name}' is missing");
        }

        if (a.Type != IrAttributeType.Wholes)
        {
            throw node.Error($"attribute '{name}' is {a.Type}, expected a list of integers");
        }

        return a.Wholes.AsSpan().ToArray();
    }

    private static long[] SameLength(NodeInfo node, string name, int length)
    {
        long[] v = Ints(node, name);
        if (v.Length != length)
        {
            throw node.Error($"attribute '{name}' has {v.Length} entries but the attributes it goes with have {length}");
        }

        return v;
    }

    private static string[] Strings(NodeInfo node, string name, int length)
    {
        IrAttr? a = node.Find(name);
        if (a is null)
        {
            throw node.Error($"required attribute '{name}' is missing");
        }

        if (a.Type != IrAttributeType.Texts)
        {
            throw node.Error($"attribute '{name}' is {a.Type}, expected a list of strings");
        }

        if (a.Texts.Length != length)
        {
            throw node.Error($"attribute '{name}' has {a.Texts.Length} entries but the attributes it goes with have {length}");
        }

        var result = new string[length];
        for (int i = 0; i < length; i++)
        {
            result[i] = System.Text.Encoding.UTF8.GetString(a.Texts[i].Span);
        }

        return result;
    }

    /// <summary>
    /// A list of reals given either as the float list <paramref name="name"/> or as the tensor <paramref name="name"/>_as_tensor (which
    /// may hold doubles). Null when neither is present and the attribute is optional.
    /// </summary>
    public static double[]? Reals(NodeInfo node, string name, int length, bool required)
    {
        IrAttr? tensor = node.Find(name + "_as_tensor");
        if (tensor is not null && tensor.Type == IrAttributeType.Tensor && tensor.Tensor.ElementCount > 0)
        {
            return TensorReals(node, name + "_as_tensor", length, out _);
        }

        IrAttr? list = node.Find(name);
        if (list is null)
        {
            if (length == 0 || !required)
            {
                return length == 0 ? [] : null;
            }

            throw node.Error($"required attribute '{name}' (or '{name}_as_tensor') is missing");
        }

        if (list.Type != IrAttributeType.Reals)
        {
            throw node.Error($"attribute '{name}' is {list.Type}, expected a list of floats");
        }

        if (length >= 0 && list.Reals.Length != length)
        {
            throw node.Error($"attribute '{name}' has {list.Reals.Length} entries but the attributes it goes with have {length}");
        }

        var result = new double[list.Reals.Length];
        for (int i = 0; i < result.Length; i++)
        {
            result[i] = list.Reals[i];
        }

        return result;
    }

    private static double[] TensorReals(NodeInfo node, string name, int length, out DType type)
    {
        IrAttr? a = node.Find(name);
        if (a is null)
        {
            throw node.Error($"required attribute '{name}' is missing");
        }

        if (a.Type != IrAttributeType.Tensor)
        {
            throw node.Error($"attribute '{name}' is {a.Type}, expected a tensor");
        }

        TensorData data = a.Tensor;
        if (!data.TryGetDType(out type) || type is not (DType.F32 or DType.F64))
        {
            throw node.Error($"attribute '{name}' must be a float or double tensor");
        }

        if (data.Dims.Length != 1)
        {
            throw node.Error($"attribute '{name}' must be a one-dimensional tensor");
        }

        // Checked before the tensor is copied, so a lying shape cannot cause a large allocation.
        if (length >= 0 && data.ElementCount != length)
        {
            throw node.Error($"attribute '{name}' has {data.ElementCount} entries but the attributes it goes with have {length}");
        }

        if (data.ElementCount > data.RawLength)
        {
            throw node.Error($"attribute '{name}' declares {data.ElementCount} entries but holds fewer");
        }

        Tensor t = data.ToTensor();
        try
        {
            var result = new double[t.Length];
            if (type == DType.F32)
            {
                ReadOnlySpan<float> s = t.Data<float>();
                for (int i = 0; i < result.Length; i++)
                {
                    result[i] = s[i];
                }
            }
            else
            {
                t.Data<double>().CopyTo(result);
            }

            return result;
        }
        finally
        {
            t.Dispose();
        }
    }

    private static byte[] TensorBytes(NodeInfo node, string name, int length)
    {
        IrAttr? a = node.Find(name);
        if (a is null)
        {
            throw node.Error($"required attribute '{name}' is missing");
        }

        if (a.Type != IrAttributeType.Tensor)
        {
            throw node.Error($"attribute '{name}' is {a.Type}, expected a tensor");
        }

        TensorData data = a.Tensor;
        if (!data.TryGetDType(out DType type) || type != DType.U8 || data.Dims.Length != 1)
        {
            throw node.Error($"attribute '{name}' must be a one-dimensional uint8 tensor");
        }

        if (data.ElementCount != length || data.ElementCount > data.RawLength)
        {
            throw node.Error($"attribute '{name}' has {data.ElementCount} entries (or fewer bytes than that) but the attributes it goes with have {length}");
        }

        Tensor t = data.ToTensor();
        try
        {
            return t.Data<byte>().ToArray();
        }
        finally
        {
            t.Dispose();
        }
    }
}
