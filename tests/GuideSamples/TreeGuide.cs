using RecursiveAI.OneModel.Graph;
using RecursiveAI.OneModel.Tensors;

namespace RecursiveAI.OneModel.Guide;

internal static class TreeGuide
{
    public static void Classifiers(string scikitLearnModel, string xgboostModel)
    {
        float[] rows = new float[2 * 6];                // two rows of six features
        rows[0] = 1.5f;

        #region trees-sklearn
        using var forest = Model.Load(scikitLearnModel);  // skl2onnx RandomForestClassifier, string labels, default ZipMap
        string labelOutput = forest.Session.Outputs[0].Name, probabilityOutput = forest.Session.Outputs[1].Name;

        string[] labels = forest.RunStrings<float>(rows, [2, 6], labelOutput);
        IReadOnlyList<IReadOnlyDictionary<string, float>> probabilities = forest.RunStringMaps<float>(rows, [2, 6], probabilityOutput);
        Console.WriteLine($"{labels[0]}: {probabilities[0][labels[0]]:P0}");   // one dictionary per row, keyed by class
        #endregion

        Check.That(labels.Length == 2 && probabilities.Count == 2, "tree rows");
        Check.That(probabilities[0].Keys.Count() == 3 && Math.Abs(probabilities[0].Values.Sum() - 1f) < 1e-4f, "tree probabilities");

        #region trees-xgboost
        using var booster = Model.Load(xgboostModel);     // onnxmltools XGBClassifier: labels and probabilities are plain tensors
        long[] predicted = booster.Run<float, long>(rows, [2, 6], booster.Session.Outputs[0].Name);
        float[] scores = booster.Run<float, float>(rows, [2, 6], booster.Session.Outputs[1].Name, out Shape shape);   // [rows, classes]
        #endregion

        Check.That(predicted.Length == 2 && scores.Length == shape.Length, "xgboost rows");

        #region trees-session
        using Session session = Session.Load(scikitLearnModel);
        using Tensor input = Tensor.FromSpan<float>(rows, Shape.Create(2, 6));
        using SessionOutputs outputs = session.Run(new Dictionary<string, Tensor> { [session.Inputs[0].Name] = input });
        foreach (TensorInfo info in session.Outputs)
        {
            Tensor value = outputs[info.Name];
            if (info.Kind == TensorInfoKind.StringTensor)
            {
                Console.WriteLine(string.Join(", ", ModelValues.ReadStrings(value)));
            }
            else if (info.Kind == TensorInfoKind.SequenceOfMaps)
            {
                Console.WriteLine(ModelValues.ReadStringMaps(value).Count + " maps");   // ReadInt64Maps for integer labels
            }
        }
        #endregion
    }
}
