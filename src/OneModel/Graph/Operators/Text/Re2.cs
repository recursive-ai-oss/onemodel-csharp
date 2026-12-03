using System;
using System.Globalization;
using System.Text;
using System.Text.RegularExpressions;
using RecursiveAI.OneModel.Graph.Runtime;

namespace RecursiveAI.OneModel.Graph.Operators.Text;

/// <summary>
/// Compiles patterns written in RE2 syntax (https://github.com/google/re2/wiki/Syntax) to .NET regular expressions that run in
/// linear time (<see cref="RegexOptions.NonBacktracking"/>), as RE2 does. The pattern is rewritten token by token; whatever has no
/// faithful .NET form (look-around, back-references, atomic groups, conditionals, script names, <c>\C</c>, <c>\Z</c>) is refused
/// with an error that names it. The differences that remain are listed in docs/ops-strings.md.
/// </summary>
internal static class Re2
{
    public enum Mode
    {
        /// <summary>The whole string must match.</summary>
        FullMatch,

        /// <summary>The pattern is searched for anywhere in the string.</summary>
        Search,
    }

    private const int MaxPatternChars = 16384;
    private const int MaxRepeat = 1000;

    public static Regex Compile(NodeInfo node, string pattern, Mode mode)
    {
        if (pattern.Length > MaxPatternChars)
        {
            throw node.Error($"the pattern is {pattern.Length} characters long; at most {MaxPatternChars} are accepted");
        }

        string net;
        try
        {
            net = Translate(pattern);
        }
        catch (FormatException e)
        {
            throw node.Error($"pattern '{Clip(pattern)}': {e.Message}");
        }

        if (mode == Mode.FullMatch)
        {
            net = "\\A(?:" + net + ")\\z";
        }

        try
        {
            return new Regex(net, RegexOptions.NonBacktracking | RegexOptions.CultureInvariant);
        }
        catch (Exception e) when (e is ArgumentException or NotSupportedException)
        {
            throw node.Error($"pattern '{Clip(pattern)}' is not valid RE2 syntax or uses a construct this library does not support: {e.Message}");
        }
    }

    private static string Clip(string s) => s.Length <= 60 ? s : string.Concat(s.AsSpan(0, 57), "...");

    private static string Translate(string p)
    {
        // RE2's $ matches only at the end of the text unless (?m) is on; .NET's also matches before a final newline.
        bool multiline = p.Contains("(?", StringComparison.Ordinal) && HasFlag(p, 'm');
        var sb = new StringBuilder();
        int i = 0;
        while (i < p.Length)
        {
            char c = p[i];
            switch (c)
            {
                case '\\':
                    i = Escape(p, i, sb, inClass: false);
                    break;
                case '[':
                    i = CharClass(p, i, sb);
                    break;
                case '(':
                    i = Group(p, i, sb);
                    break;
                case '$':
                    sb.Append(multiline ? "$" : "\\z");
                    i++;
                    break;
                case '{':
                    i = Repeat(p, i, sb);
                    break;
                default:
                    sb.Append(c);
                    i++;
                    break;
            }
        }

        return sb.ToString();
    }

    private static bool HasFlag(string p, char flag)
    {
        for (int i = 0; i + 2 < p.Length; i++)
        {
            if (p[i] == '(' && p[i + 1] == '?')
            {
                int j = i + 2;
                while (j < p.Length && (char.IsAsciiLetter(p[j]) || p[j] == '-'))
                {
                    if (p[j] == flag)
                    {
                        return true;
                    }

                    j++;
                }
            }
        }

        return false;
    }

    private static int Group(string p, int i, StringBuilder sb)
    {
        if (i + 1 >= p.Length || p[i + 1] != '?')
        {
            sb.Append('(');
            return i + 1;
        }

        int j = i + 2;
        if (j >= p.Length)
        {
            throw new FormatException("a group is cut short");
        }

        char k = p[j];
        if (k == ':')
        {
            sb.Append("(?:");
            return j + 1;
        }

        if (k == 'P')
        {
            if (j + 1 < p.Length && p[j + 1] == '<')
            {
                sb.Append("(?<");
                return j + 2;
            }

            throw new FormatException("named back-references (?P=name) and (?P>name) are not RE2 syntax");
        }

        if (k == '<')
        {
            if (j + 1 < p.Length && (p[j + 1] == '=' || p[j + 1] == '!'))
            {
                throw new FormatException("look-behind is not supported");
            }

            sb.Append("(?<");
            return j + 1;
        }

        if (k is '=' or '!')
        {
            throw new FormatException("look-ahead is not supported");
        }

        if (k is '>' or '#' or '(' or '\'' or '|')
        {
            throw new FormatException($"the group '(?{k}' is not supported");
        }

        // Flags: (?imsU) or (?imsU-imsU:...). U (ungreedy) only changes which match is preferred, never whether the whole string matches.
        var kept = new StringBuilder();
        bool negated = false;
        while (j < p.Length && p[j] != ')' && p[j] != ':')
        {
            char f = p[j];
            if (f == '-')
            {
                negated = true;
                kept.Append('-');
            }
            else if (f is 'i' or 'm' or 's')
            {
                kept.Append(f);
            }
            else if (f != 'U')
            {
                throw new FormatException($"the flag '{f}' is not supported");
            }

            j++;
        }

        if (j >= p.Length)
        {
            throw new FormatException("a group is cut short");
        }

        string flags = kept.ToString();
        if (flags == "-" || (negated && flags.EndsWith('-')))
        {
            flags = flags.TrimEnd('-');
        }

        if (p[j] == ')')
        {
            if (flags.Length > 0)
            {
                sb.Append("(?").Append(flags).Append(')');
            }

            return j + 1;
        }

        sb.Append("(?").Append(flags).Append(':');
        return j + 1;
    }

    private static int Repeat(string p, int i, StringBuilder sb)
    {
        int j = i + 1, n1 = 0, d1 = 0;
        while (j < p.Length && char.IsAsciiDigit(p[j]))
        {
            n1 = Math.Min((n1 * 10) + (p[j] - '0'), 100000);
            j++;
            d1++;
        }

        if (d1 == 0)
        {
            sb.Append("\\{");
            return i + 1;
        }

        int n2 = n1;
        if (j < p.Length && p[j] == ',')
        {
            j++;
            int d2 = 0;
            n2 = 0;
            while (j < p.Length && char.IsAsciiDigit(p[j]))
            {
                n2 = Math.Min((n2 * 10) + (p[j] - '0'), 100000);
                j++;
                d2++;
            }

            if (d2 == 0)
            {
                n2 = n1;
            }
        }

        if (j >= p.Length || p[j] != '}')
        {
            sb.Append("\\{");
            return i + 1;
        }

        if (n1 > MaxRepeat || n2 > MaxRepeat)
        {
            throw new FormatException($"a repeat count above {MaxRepeat} is not allowed");
        }

        sb.Append(p, i, j - i + 1);
        return j + 1;
    }

    // Writes the translation of the escape at p[i] and returns the index after it.
    private static int Escape(string p, int i, StringBuilder sb, bool inClass)
    {
        if (i + 1 >= p.Length)
        {
            throw new FormatException("the pattern ends with a backslash");
        }

        char c = p[i + 1];
        switch (c)
        {
            case 'd': sb.Append(inClass ? "0-9" : "[0-9]"); return i + 2;
            case 'D': NoNegatedInClass(inClass, c); sb.Append("[^0-9]"); return i + 2;
            case 'w': sb.Append(inClass ? "0-9A-Za-z_" : "[0-9A-Za-z_]"); return i + 2;
            case 'W': NoNegatedInClass(inClass, c); sb.Append("[^0-9A-Za-z_]"); return i + 2;
            case 's': sb.Append(inClass ? "\\t\\n\\f\\r " : "[\\t\\n\\f\\r ]"); return i + 2;
            case 'S': NoNegatedInClass(inClass, c); sb.Append("[^\\t\\n\\f\\r ]"); return i + 2;
            case 'b' or 'B':
                if (inClass)
                {
                    throw new FormatException($"\\{c} inside a character class is not supported");
                }

                sb.Append('\\').Append(c);
                return i + 2;
            case 'A' or 'z':
                if (inClass)
                {
                    throw new FormatException($"\\{c} inside a character class is not supported");
                }

                sb.Append('\\').Append(c);
                return i + 2;
            case 'a' or 'f' or 't' or 'n' or 'r' or 'v':
                sb.Append('\\').Append(c);
                return i + 2;
            case 'x':
                return HexEscape(p, i, sb, inClass);
            case 'p' or 'P':
                return Property(p, i, sb);
            case 'Q':
                if (inClass)
                {
                    throw new FormatException("\\Q inside a character class is not supported");
                }

                int end = p.IndexOf("\\E", i + 2, StringComparison.Ordinal);
                string lit = end < 0 ? p.Substring(i + 2) : p.Substring(i + 2, end - i - 2);
                sb.Append(Regex.Escape(lit));
                return end < 0 ? p.Length : end + 2;
            case >= '1' and <= '9':
                throw new FormatException("back-references are not supported");
            case '0':
                {
                    int j = i + 1, digits = 0;
                    while (j < p.Length && digits < 3 && p[j] is >= '0' and <= '7')
                    {
                        j++;
                        digits++;
                    }

                    sb.Append(p, i, j - i);
                    return j;
                }

            default:
                if (char.IsAsciiLetter(c))
                {
                    throw new FormatException($"the escape \\{c} is not supported");
                }

                sb.Append('\\').Append(c);
                return i + 2;
        }
    }

    private static void NoNegatedInClass(bool inClass, char c)
    {
        if (inClass)
        {
            throw new FormatException($"\\{c} inside a character class is not supported");
        }
    }

    private static int HexEscape(string p, int i, StringBuilder sb, bool inClass)
    {
        int j = i + 2;
        if (j < p.Length && p[j] == '{')
        {
            int close = p.IndexOf('}', j);
            if (close < 0 || close == j + 1 || close - j - 1 > 8 ||
                !int.TryParse(p.AsSpan(j + 1, close - j - 1), NumberStyles.AllowHexSpecifier, CultureInfo.InvariantCulture, out int cp) ||
                cp > 0x10FFFF)
            {
                throw new FormatException("a \\x{...} escape needs 1 to 8 hex digits for a code point up to 10FFFF");
            }

            if (cp > 0xFFFF)
            {
                if (inClass)
                {
                    throw new FormatException("a code point above FFFF inside a character class is not supported");
                }

                sb.Append("(?:").Append(Regex.Escape(char.ConvertFromUtf32(cp))).Append(')');
            }
            else
            {
                sb.Append("\\u").Append(cp.ToString("X4", CultureInfo.InvariantCulture));
            }

            return close + 1;
        }

        if (j + 2 > p.Length || !Uri.IsHexDigit(p[j]) || !Uri.IsHexDigit(p[j + 1]))
        {
            throw new FormatException("a \\x escape needs two hex digits or a {code point}");
        }

        sb.Append(p, i, 4);
        return i + 4;
    }

    private static readonly string[] Categories =
    [
        "L", "Lu", "Ll", "Lt", "Lm", "Lo", "M", "Mn", "Mc", "Me", "N", "Nd", "Nl", "No", "P", "Pc", "Pd", "Ps", "Pe", "Pi", "Pf", "Po",
        "S", "Sm", "Sc", "Sk", "So", "Z", "Zs", "Zl", "Zp", "C", "Cc", "Cf", "Cs", "Co",
    ];

    private static int Property(string p, int i, StringBuilder sb)
    {
        bool negate = p[i + 1] == 'P';
        int j = i + 2;
        string name;
        if (j < p.Length && p[j] == '{')
        {
            int close = p.IndexOf('}', j);
            if (close < 0)
            {
                throw new FormatException("a \\p{...} escape is not closed");
            }

            name = p.Substring(j + 1, close - j - 1);
            j = close + 1;
        }
        else if (j < p.Length)
        {
            name = p[j].ToString();
            j++;
        }
        else
        {
            throw new FormatException("the pattern ends inside a \\p escape");
        }

        if (name.StartsWith('^'))
        {
            negate = !negate;
            name = name.Substring(1);
        }

        if (Array.IndexOf(Categories, name) < 0)
        {
            throw new FormatException($"the Unicode class '{name}' is not supported (only general categories such as L, Lu, Nd are)");
        }

        sb.Append(negate ? "\\P{" : "\\p{").Append(name).Append('}');
        return j;
    }

    private static int CharClass(string p, int i, StringBuilder sb)
    {
        sb.Append('[');
        int j = i + 1;
        if (j < p.Length && p[j] == '^')
        {
            sb.Append('^');
            j++;
        }

        bool first = true;
        while (j < p.Length)
        {
            char c = p[j];
            if (c == ']' && !first)
            {
                sb.Append(']');
                return j + 1;
            }

            first = false;
            if (c == '[' && j + 1 < p.Length && p[j + 1] == ':')
            {
                int close = p.IndexOf(":]", j + 2, StringComparison.Ordinal);
                if (close > 0)
                {
                    string name = p.Substring(j + 2, close - j - 2);
                    sb.Append(Posix(name));
                    j = close + 2;
                    continue;
                }
            }

            if (c == '[')
            {
                sb.Append("\\[");
                j++;
            }
            else if (c == '\\')
            {
                j = Escape(p, j, sb, inClass: true);
            }
            else if (c == ']')
            {
                sb.Append("\\]");
                j++;
            }
            else
            {
                sb.Append(c);
                j++;
            }
        }

        throw new FormatException("a character class is not closed");
    }

    private static string Posix(string name) => name switch
    {
        "alnum" => "0-9A-Za-z",
        "alpha" => "A-Za-z",
        "ascii" => "\\x00-\\x7F",
        "blank" => "\\t ",
        "cntrl" => "\\x00-\\x1F\\x7F",
        "digit" => "0-9",
        "graph" => "!-~",
        "lower" => "a-z",
        "print" => " -~",
        "punct" => "!-/:-@\\[-`{-~",
        "space" => "\\t\\n\\v\\f\\r ",
        "upper" => "A-Z",
        "word" => "0-9A-Za-z_",
        "xdigit" => "0-9A-Fa-f",
        _ => throw new FormatException($"the character class [:{name}:] is not supported"),
    };
}
