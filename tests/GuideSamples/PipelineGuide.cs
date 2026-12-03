namespace RecursiveAI.OneModel.Guide;

internal static class PipelineGuide
{
    public static void ColumnTransformer(string pipelineModel)
    {
        #region pipeline-named-inputs
        using var pipeline = Model.Load(pipelineModel);   // skl2onnx: ColumnTransformer (imputer, scaler, one-hot) + LogisticRegression

        using var inputs = new ModelInputs();
        inputs.Add<float>("age", [34f, float.NaN, 52f]);
        inputs.Add<float>("income", [48.5f, 61f, 20f]);
        inputs.Add<long>("visits", [3, 0, 7]);
        inputs.Add("city", ["paris", "rome", ""]);
        inputs.Add("kind", ["red", "blue", "purple"]);

        using ModelOutputs result = pipeline.Run(inputs);
        long[] labels = result.Int64s("output_label");
        IReadOnlyList<IReadOnlyDictionary<long, float>> probabilities = result.Int64Maps("output_probability");
        Console.WriteLine($"row 0: class {labels[0]}, p = {probabilities[0][labels[0]]:P0}");
        #endregion

        Check.That(labels.Length == 3 && probabilities.Count == 3, "pipeline rows");
        Check.That(Math.Abs(probabilities[1].Values.Sum() - 1f) < 1e-4f, "pipeline probabilities");
    }
}
