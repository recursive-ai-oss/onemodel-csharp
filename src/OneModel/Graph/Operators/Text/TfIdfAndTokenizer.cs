using System;
using System.Collections.Generic;
using System.Text;
using System.Text.RegularExpressions;
using RecursiveAI.OneModel.Graph.Runtime;
using RecursiveAI.OneModel.Tensors;

namespace RecursiveAI.OneModel.Graph.Operators.Text;

/// <summary>
/// TfIdfVectorizer (opset 9): counts the n-grams of each input row that appear in the model's n-gram pool. Strings and integers are both
/// mapped to numbers first (strings by their bytes), so one trie of numbers serves both.
/// </summary>
internal sealed class TfIdfVectorizerOp : TextKernel
{
    public static readonly OpDef Def = new("TfIdfVectorizer", 9, int.MaxValue, static n => new TfIdfVectorizerOp(n));

    // Limits that keep hostile attributes from asking for absurd work: the output has N rows of this many columns at most.
    private const int MaxOutputColumns = 1 << 24;
    private const int MaxGram = 64;

    private sealed class Node
    {
        public int Id = -1;
        public Dictionary<long, Node>? Next;
    }

    private enum Weighting { Tf, Idf, TfIdf }

    private readonly NodeInfo _info;
    private readonly int _minGram, _maxGram, _maxSkip, _columns;
    private readonly Weighting _mode;
    private readonly float[] _weights;
    private readonly int[] _outputIndex;
    private readonly Node _root = new();
    private readonly Dictionary<string, long>? _stringIds;

    private TfIdfVectorizerOp(NodeInfo n)
    {
        _info = n;
        _minGram = Bounded(n, "min_gram_length", 1, MaxGram);
        _maxGram = Bounded(n, "max_gram_length", _minGram, MaxGram);
        _maxSkip = Bounded(n, "max_skip_count", 0, 1 << 20);
        string mode = n.Has("mode") ? n.GetString("mode", "") : throw n.Error("missing attribute 'mode'");
        _mode = mode switch
        {
            "TF" => Weighting.Tf,
            "IDF" => Weighting.Idf,
            "TFIDF" => Weighting.TfIdf,
            _ => throw n.Error($"mode '{mode}' is not one of TF, IDF, TFIDF"),
        };

        System.Collections.Immutable.ImmutableArray<long> counts = n.GetInts("ngram_counts"), indexes = n.GetInts("ngram_indexes");
        if (!n.Has("ngram_counts") || !n.Has("ngram_indexes"))
        {
            throw n.Error("the attributes 'ngram_counts' and 'ngram_indexes' are required");
        }

        bool ints = n.Has("pool_int64s"), strs = n.Has("pool_strings");
        if (ints == strs)
        {
            throw n.Error("exactly one of 'pool_int64s' and 'pool_strings' must be set");
        }

        long poolLength;
        long[] pool;
        if (ints)
        {
            pool = n.GetInts("pool_int64s").AsSpan().ToArray();
        }
        else
        {
            IrAttr a = n.Find("pool_strings")!;
            if (a.Type != IrAttributeType.Texts)
            {
                throw n.Error("attribute 'pool_strings' must be a list of strings");
            }

            _stringIds = new Dictionary<string, long>(StringComparer.Ordinal);
            pool = new long[a.Texts.Length];
            for (int i = 0; i < pool.Length; i++)
            {
                string key = Encoding.Latin1.GetString(a.Texts[i].Span);
                if (!_stringIds.TryGetValue(key, out long id))
                {
                    id = _stringIds.Count;
                    _stringIds[key] = id;
                }

                pool[i] = id;
            }
        }

        poolLength = pool.Length;
        // A pool may hold longer n-grams than max_gram_length: they stay in the pool (and its indexes) but are never matched.
        if (counts.Length == 0 || counts.Length > MaxGram)
        {
            throw n.Error($"'ngram_counts' has {counts.Length} entries; it needs between 1 and {MaxGram}");
        }

        // counts[k] is where the (k+1)-grams start in the pool; the last group runs to the end of the pool.
        long ngrams = 0;
        for (int k = 0; k < counts.Length; k++)
        {
            long start = counts[k], end = k + 1 < counts.Length ? counts[k + 1] : poolLength;
            if (start < 0 || end < start || end > poolLength)
            {
                throw n.Error("'ngram_counts' is not increasing or points outside the pool");
            }

            if ((end - start) % (k + 1) != 0)
            {
                throw n.Error($"the pool part for {k + 1}-grams has {end - start} elements, not a multiple of {k + 1}");
            }

            ngrams += (end - start) / (k + 1);
        }

        if (indexes.Length != ngrams)
        {
            throw n.Error($"'ngram_indexes' has {indexes.Length} entries but the pool holds {ngrams} n-grams");
        }

        long max = -1;
        foreach (long ix in indexes)
        {
            if (ix < 0 || ix >= MaxOutputColumns)
            {
                throw n.Error($"'ngram_indexes' holds {ix}; output coordinates must be between 0 and {MaxOutputColumns - 1}");
            }

            max = Math.Max(max, ix);
        }

        _columns = (int)(max + 1);
        _outputIndex = new int[indexes.Length];
        for (int i = 0; i < indexes.Length; i++)
        {
            _outputIndex[i] = (int)indexes[i];
        }

        if (n.Has("weights"))
        {
            _weights = n.GetFloats("weights").AsSpan().ToArray();
            if (_weights.Length != indexes.Length)
            {
                throw n.Error($"'weights' has {_weights.Length} entries but there are {indexes.Length} n-grams");
            }
        }
        else
        {
            _weights = new float[indexes.Length];
            Array.Fill(_weights, 1f);
        }

        int id2 = 0;
        for (int k = 0; k < counts.Length; k++)
        {
            long start = counts[k], end = k + 1 < counts.Length ? counts[k + 1] : poolLength;
            for (long at = start; at < end; at += k + 1)
            {
                Node node = _root;
                for (int e = 0; e <= k; e++)
                {
                    node.Next ??= [];
                    if (!node.Next.TryGetValue(pool[at + e], out Node? next))
                    {
                        node.Next[pool[at + e]] = next = new Node();
                    }

                    node = next;
                }

                if (node.Id < 0)
                {
                    node.Id = id2;
                }

                id2++;
            }
        }
    }

    private static int Bounded(NodeInfo n, string name, int min, int max)
    {
        if (!n.Has(name))
        {
            throw n.Error($"missing attribute '{name}'");
        }

        long v = n.GetInt(name, 0);
        if (v < min || v > max)
        {
            throw n.Error($"attribute '{name}' is {v}; it must be between {min} and {max}");
        }

        return (int)v;
    }

    public override void Run(in OpRun run)
    {
        Tensor x = run.Inputs[0];
        long[] values;
        Shape shape;
        if (PackedStrings.IsStrings(x))
        {
            if (_stringIds is null)
            {
                throw new SessionException(SessionErrorKind.InvalidInput, $"{_info.Describe()}: the model's n-grams are integers but the input is strings.", _info.Name);
            }

            StringBuffer s = StringBuffer.Read(x, out shape);
            values = new long[s.Count];
            for (int i = 0; i < values.Length; i++)
            {
                // A string that is in no n-gram can never match; -1 is no pool entry.
                values[i] = _stringIds.TryGetValue(Encoding.Latin1.GetString(s[i]), out long id) ? id : -1;
            }
        }
        else
        {
            if (_stringIds is not null)
            {
                throw new SessionException(SessionErrorKind.InvalidInput, $"{_info.Describe()}: the model's n-grams are strings but the input is {x.DType}.", _info.Name);
            }

            shape = x.Shape;
            if (x.DType == DType.I64)
            {
                values = x.ToArray<long>();
            }
            else if (x.DType == DType.I32)
            {
                int[] a = x.ToArray<int>();
                values = new long[a.Length];
                for (int i = 0; i < a.Length; i++)
                {
                    values[i] = a[i];
                }
            }
            else
            {
                throw new SessionException(SessionErrorKind.InvalidInput, $"{_info.Describe()}: the input must be strings, int32 or int64, not {x.DType}.", _info.Name);
            }
        }

        if (shape.Rank is not (1 or 2))
        {
            throw new SessionException(SessionErrorKind.InvalidInput, $"{_info.Describe()}: the input {shape} must be [C] or [N, C].", _info.Name);
        }

        int rows = shape.Rank == 1 ? 1 : shape[0], len = shape[shape.Rank - 1];
        long cells = (long)rows * _columns;
        if (cells > int.MaxValue / 4)
        {
            throw new SessionException(SessionErrorKind.InvalidInput, $"{_info.Describe()}: the output of {rows} x {_columns} is too large.", _info.Name);
        }

        Tensor y = run.AllocateOutput(0, DType.F32, shape.Rank == 1 ? Shape.Create(_columns) : Shape.Create(rows, _columns));
        Span<float> o = y.MutableData<float>();
        o.Clear();
        var counts = new float[_columns];
        for (int r = 0; r < rows; r++)
        {
            ReadOnlySpan<long> row = values.AsSpan(r * len, len);
            Array.Clear(counts);
            CountRow(row, counts);
            Span<float> dst = o.Slice(r * _columns, _columns);
            for (int c = 0; c < _columns; c++)
            {
                dst[c] = counts[c];
            }
        }
    }

    // Walks the trie from every start position along strides of skip+1 and adds each n-gram found to its output column (weighted per
    // pool entry, so the weights are applied while counting).
    private void CountRow(ReadOnlySpan<long> row, float[] counts)
    {
        // Idf keeps only whether an n-gram occurred, so the weight is added once per pool entry.
        bool[]? seen = _mode == Weighting.Idf ? new bool[_weights.Length] : null;
        for (int start = 0; start < row.Length; start++)
        {
            for (int skip = 0; skip <= _maxSkip; skip++)
            {
                Node? node = _root;
                int depth = 0;
                for (int pos = start; pos < row.Length && depth < _maxGram; pos += skip + 1)
                {
                    if (node.Next is null || !node.Next.TryGetValue(row[pos], out node))
                    {
                        break;
                    }

                    depth++;
                    if (node.Id >= 0 && depth >= _minGram && depth <= _maxGram && (depth > 1 || skip == 0))
                    {
                        Add(counts, seen, node.Id);
                    }
                }

                if (start + skip + 1 >= row.Length)
                {
                    break;
                }
            }
        }
    }

    private void Add(float[] counts, bool[]? seen, int id)
    {
        float w = _mode == Weighting.Tf ? 1f : _weights[id];
        if (seen is not null)
        {
            if (seen[id])
            {
                return;
            }

            seen[id] = true;
        }

        counts[_outputIndex[id]] += w;
    }
}

/// <summary>
/// Tokenizer (domain com.microsoft, opset 1): splits every string into tokens along a new last axis, by separators or by a token
/// expression, and pads the rows to the longest. Patterns are RE2 syntax (<see cref="Re2"/>); a match is the longest at its start.
/// </summary>
internal sealed class TokenizerOp : TextKernel
{
    public static readonly OpDef Def = new("Tokenizer", 1, int.MaxValue, static n => new TokenizerOp(n), "com.microsoft");

    private readonly NodeInfo _info;
    private readonly bool _mark;
    private readonly int _minChars;
    private readonly byte[] _pad;
    private readonly Regex? _regex;
    private Regex? _full;

    // How far past the first match a longer one is looked for; tokens longer than this and decided by alternation order are cut here.
    private const int LongestLookahead = 1024;
    private bool _simple;
    private readonly bool _byCharacter;
    private readonly bool _bySeparators;

    private TokenizerOp(NodeInfo n)
    {
        _info = n;
        _mark = n.GetInt("mark", 0) != 0;
        long minChars = n.GetInt("mincharnum", 1);
        if (minChars < 1 || minChars > int.MaxValue)
        {
            throw n.Error($"attribute 'mincharnum' is {minChars}; it must be at least 1");
        }

        _minChars = (int)minChars;
        _pad = Encoding.UTF8.GetBytes(n.GetString("pad_value", ""));
        IrAttr? sep = n.Find("separators"), exp = n.Find("tokenexp");
        if ((sep is null) == (exp is null))
        {
            throw n.Error("exactly one of the attributes 'separators' and 'tokenexp' must be set");
        }

        if (exp is not null)
        {
            string pattern = n.GetString("tokenexp", "");
            _regex = Re2.Compile(n, pattern, Re2.Mode.Search);
            SetLongestMatch(n, pattern);
        }
        else
        {
            if (sep!.Type != IrAttributeType.Texts || sep.Texts.Length == 0)
            {
                throw n.Error("attribute 'separators' must be a non-empty list of strings");
            }

            _bySeparators = true;
            if (sep.Texts.Length == 1 && sep.Texts[0].Length == 0)
            {
                _byCharacter = true;
            }
            else
            {
                var alts = new StringBuilder();
                foreach (ReadOnlyMemory<byte> s in sep.Texts)
                {
                    if (s.Length == 0)
                    {
                        throw n.Error("an empty separator is allowed only as the single separator (character mode)");
                    }

                    // Each separator is its own pattern; alternatives are tried together and the longest at a position wins.
                    string pat = Encoding.UTF8.GetString(s.Span);
                    if (alts.Length > 0)
                    {
                        alts.Append('|');
                    }

                    alts.Append("(?:").Append(pat).Append(')');
                }

                _regex = Re2.Compile(n, alts.ToString(), Re2.Mode.Search);
                SetLongestMatch(n, alts.ToString());
            }
        }
    }

    // ONNX Runtime takes the longest match at the leftmost position ("a|ab" matches "ab"), where the .NET engine takes the first
    // alternative that matches. A pattern with no alternation, group or optional part has one candidate, so it needs no second look.
    private void SetLongestMatch(NodeInfo n, string pattern)
    {
        _simple = pattern.AsSpan().IndexOfAny('|', '(', '?') < 0;
        if (!_simple)
        {
            _full = Re2.Compile(n, pattern, Re2.Mode.FullMatch);
        }
    }

    public override bool OutputIsText(int output) => true;

    public override void Run(in OpRun run)
    {
        StringBuffer x = ReadInput(run, 0, _info, out Shape shape);
        if (shape.Rank is not (1 or 2))
        {
            throw new SessionException(SessionErrorKind.InvalidInput, $"{_info.Describe()}: input dimensions are either [C] or [N][C]; got {shape}.", _info.Name);
        }

        var rows = new List<List<(int, int)>>(x.Count);
        var texts = new string[x.Count];
        int widest = 0;
        for (int i = 0; i < x.Count; i++)
        {
            texts[i] = Encoding.UTF8.GetString(x[i]);
            List<(int, int)> toks = Tokens(texts[i]);
            rows.Add(toks);
            widest = Math.Max(widest, toks.Count);
        }

        if (x.Count == 0)
        {
            // Nothing to tokenize: the result keeps the input's shape (no new last axis), as ONNX Runtime returns it.
            new StringBuffer(0).Emit(run, 0, shape);
            return;
        }

        int d = widest == 0 && !_mark ? 0 : widest + (_mark ? 2 : 0);
        if (_mark && widest == 0)
        {
            d = 2;
        }

        long total = (long)x.Count * d;
        if (total > int.MaxValue / 4)
        {
            throw new SessionException(SessionErrorKind.InvalidInput, $"{_info.Describe()}: the result has too many elements.", _info.Name);
        }

        var result = new StringBuffer((int)total);
        byte[] startMark = [0x02], endMark = [0x03];
        for (int i = 0; i < x.Count; i++)
        {
            int written = 0;
            if (_mark)
            {
                result.Add(startMark);
                written++;
            }

            foreach ((int at, int len) in rows[i])
            {
                result.Add(Encoding.UTF8.GetBytes(texts[i].Substring(at, len)));
                written++;
            }

            if (_mark)
            {
                result.Add(endMark);
                written++;
            }

            for (; written < d; written++)
            {
                result.Add(_pad);
            }
        }

        int[] dims = new int[shape.Rank + 1];
        shape.Dimensions.CopyTo(dims);
        dims[shape.Rank] = d;
        result.Emit(run, 0, Shape.Create(dims));
    }

    // Token spans (UTF-16 offset and length) of one string, those with fewer than mincharnum characters dropped.
    private List<(int, int)> Tokens(string s)
    {
        var list = new List<(int, int)>();
        if (_byCharacter)
        {
            for (int i = 0; i < s.Length;)
            {
                int n = char.IsHighSurrogate(s[i]) && i + 1 < s.Length && char.IsLowSurrogate(s[i + 1]) ? 2 : 1;
                Keep(list, s, i, n);
                i += n;
            }

            return list;
        }

        if (_bySeparators)
        {
            int at = 0;
            foreach ((int start, int len) in Matches(s))
            {
                if (len == 0)
                {
                    continue;
                }

                Keep(list, s, at, start - at);
                at = start + len;
            }

            Keep(list, s, at, s.Length - at);
            return list;
        }

        foreach ((int start, int len) in Matches(s))
        {
            if (len > 0)
            {
                Keep(list, s, start, len);
            }
        }

        return list;
    }

    private void Keep(List<(int, int)> list, string s, int at, int len)
    {
        if (len <= 0)
        {
            return;
        }

        int chars = 0;
        for (int i = at; i < at + len; i++)
        {
            if (!char.IsLowSurrogate(s[i]))
            {
                chars++;
            }
        }

        if (chars >= _minChars)
        {
            list.Add((at, len));
        }
    }

    // Non-overlapping matches from left to right, each the longest that starts where the leftmost match starts.
    private IEnumerable<(int, int)> Matches(string s)
    {
        int pos = 0;
        while (pos <= s.Length)
        {
            Match m = _regex!.Match(s, pos);
            if (!m.Success)
            {
                yield break;
            }

            int len = m.Length;
            if (!_simple)
            {
                for (int end = Math.Min(s.Length, m.Index + LongestLookahead); end > m.Index + len; end--)
                {
                    if (_full!.IsMatch(s.AsSpan(m.Index, end - m.Index)))
                    {
                        len = end - m.Index;
                        break;
                    }
                }
            }

            yield return (m.Index, len);
            pos = len == 0 ? m.Index + 1 : m.Index + len;
        }
    }
}
