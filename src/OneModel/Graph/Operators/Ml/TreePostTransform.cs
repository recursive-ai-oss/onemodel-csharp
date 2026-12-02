using System;
using RecursiveAI.OneModel.Kernels.Exact;

namespace RecursiveAI.OneModel.Graph.Operators.Ml;

/// <summary>The score transforms of the tree-ensemble operators (<c>post_transform</c>), in the order of the integer codes opset 5 uses.</summary>
internal enum PostTransform
{
    None = 0,
    Softmax = 1,
    Logistic = 2,
    SoftmaxZero = 3,
    Probit = 4,
}

/// <summary>
/// Applies a <see cref="PostTransform"/> to one row of scores. The float versions use the library's own exp and sigmoid polynomials
/// (docs/exact-transcendentals.md) in both modes, so they are bit-identical everywhere. PROBIT needs a logarithm and a square root
/// from the BCL and is therefore not exact; the double versions use <see cref="Math"/> and are fast mode only.
/// </summary>
internal static class TreePostTransform
{
    /// <summary>Parses the attribute name used by opsets 1 and 3.</summary>
    public static bool TryParse(string name, out PostTransform value)
    {
        switch (name)
        {
            case "NONE": value = PostTransform.None; return true;
            case "SOFTMAX": value = PostTransform.Softmax; return true;
            case "LOGISTIC": value = PostTransform.Logistic; return true;
            case "SOFTMAX_ZERO": value = PostTransform.SoftmaxZero; return true;
            case "PROBIT": value = PostTransform.Probit; return true;
            default: value = PostTransform.None; return false;
        }
    }

    /// <summary>Logistic function of one score.</summary>
    public static float Logistic(float x) => Transcendental.Sigmoid<float, ExactVecScalar>(x);

    /// <summary>Transforms the scores of one row in place.</summary>
    public static void Apply(PostTransform p, Span<float> z)
    {
        switch (p)
        {
            case PostTransform.None:
                return;
            case PostTransform.Logistic:
                for (int i = 0; i < z.Length; i++)
                {
                    z[i] = Logistic(z[i]);
                }

                return;
            case PostTransform.Probit:
                for (int i = 0; i < z.Length; i++)
                {
                    z[i] = (float)Probit(z[i]);
                }

                return;
            default:
                Softmax(z, p == PostTransform.SoftmaxZero);
                return;
        }
    }

    /// <summary>Transforms the scores of one row in place, in double precision (fast mode).</summary>
    public static void Apply(PostTransform p, Span<double> z)
    {
        switch (p)
        {
            case PostTransform.None:
                return;
            case PostTransform.Logistic:
                for (int i = 0; i < z.Length; i++)
                {
                    z[i] = 1.0 / (1.0 + Math.Exp(-z[i]));
                }

                return;
            case PostTransform.Probit:
                for (int i = 0; i < z.Length; i++)
                {
                    z[i] = Probit(z[i]);
                }

                return;
            default:
                SoftmaxDouble(z, p == PostTransform.SoftmaxZero);
                return;
        }
    }

    // Softmax over the row, exponents of (score - maximum) so nothing overflows, summed in increasing index. With skipZeros the entries
    // that are exactly zero take no part and stay zero (ONNX's SOFTMAX_ZERO).
    private static void Softmax(Span<float> z, bool skipZeros)
    {
        bool any = false;
        float max = float.NegativeInfinity;
        for (int i = 0; i < z.Length; i++)
        {
            if (skipZeros && z[i] == 0f)
            {
                continue;
            }

            any = true;
            if (z[i] > max || float.IsNaN(z[i]))
            {
                max = z[i];
            }
        }

        if (!any)
        {
            return;
        }

        float sum = 0f;
        for (int i = 0; i < z.Length; i++)
        {
            if (skipZeros && z[i] == 0f)
            {
                continue;
            }

            float e = ExactVecScalar.SoftmaxExp(z[i] - max);
            z[i] = e;
            sum += e;
        }

        for (int i = 0; i < z.Length; i++)
        {
            if (skipZeros && z[i] == 0f)
            {
                continue;
            }

            z[i] /= sum;
        }
    }

    private static void SoftmaxDouble(Span<double> z, bool skipZeros)
    {
        bool any = false;
        double max = double.NegativeInfinity;
        for (int i = 0; i < z.Length; i++)
        {
            if (skipZeros && z[i] == 0.0)
            {
                continue;
            }

            any = true;
            if (z[i] > max || double.IsNaN(z[i]))
            {
                max = z[i];
            }
        }

        if (!any)
        {
            return;
        }

        double sum = 0.0;
        for (int i = 0; i < z.Length; i++)
        {
            if (skipZeros && z[i] == 0.0)
            {
                continue;
            }

            double e = Math.Exp(z[i] - max);
            z[i] = e;
            sum += e;
        }

        for (int i = 0; i < z.Length; i++)
        {
            if (skipZeros && z[i] == 0.0)
            {
                continue;
            }

            z[i] /= sum;
        }
    }

    /// <summary>
    /// The inverse of the standard normal distribution function: the x with Phi(x) = p, so sqrt(2) * erfinv(2p - 1). NaN outside [0, 1],
    /// minus and plus infinity at 0 and 1. Starts from the Abramowitz and Stegun 26.2.23 estimate and refines it by Newton's method on
    /// Phi, which is computed from erfc (Taylor series below 2, Lentz-style continued fraction above), to about 1e-15 relative error.
    /// </summary>
    public static double Probit(double p)
    {
        if (double.IsNaN(p) || p < 0.0 || p > 1.0)
        {
            return double.NaN;
        }

        if (p == 0.0)
        {
            return double.NegativeInfinity;
        }

        if (p == 1.0)
        {
            return double.PositiveInfinity;
        }

        if (p == 0.5)
        {
            return 0.0;
        }

        bool upper = p > 0.5;
        double q = upper ? 1.0 - p : p;
        double t = Math.Sqrt(-2.0 * Math.Log(q));
        double x = -(t - (2.515517 + (0.802853 * t) + (0.010328 * t * t)) / (1.0 + (1.432788 * t) + (0.189269 * t * t) + (0.001308 * t * t * t)));
        for (int i = 0; i < 8; i++)
        {
            double density = Math.Exp(-0.5 * x * x) / 2.5066282746310002;
            if (density == 0.0)
            {
                break;
            }

            x -= (0.5 * Erfc(-x / 1.4142135623730951) - q) / density;
        }

        return upper ? -x : x;
    }

    // erfc(z) for z >= 0.
    private static double Erfc(double z)
    {
        if (z < 2.0)
        {
            // erf(z) = 2/sqrt(pi) * sum (-1)^n z^(2n+1) / (n! (2n+1))
            double term = z, sum = z, z2 = z * z;
            for (int n = 1; n < 60; n++)
            {
                term *= -z2 / n;
                sum += term / ((2 * n) + 1);
            }

            return 1.0 - (1.1283791670955126 * sum);
        }

        // erfc(z) = exp(-z^2) / (sqrt(pi) * (z + (1/2)/(z + 1/(z + (3/2)/(z + ...)))))
        double cf = z;
        for (int k = 120; k >= 1; k--)
        {
            cf = z + (k * 0.5 / cf);
        }

        return Math.Exp(-z * z) / (1.7724538509055159 * cf);
    }
}
