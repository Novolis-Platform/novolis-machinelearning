namespace Novolis.MachineLearning.Algorithms.NaiveBayes;

internal static class NaiveBayesTraining
{
    public static IList<LabeledExample<TFeature, TLabel>> Materialize<TFeature, TLabel>(
        IEnumerable<LabeledExample<TFeature, TLabel>> examples,
        string paramName)
        where TFeature : unmanaged, IEquatable<TFeature>
        where TLabel : notnull
    {
        ArgumentNullException.ThrowIfNull(examples);
        var materialized = examples as IList<LabeledExample<TFeature, TLabel>> ?? examples.ToList();
        if (materialized.Count == 0)
            throw new ArgumentException("At least one labeled example is required.", paramName);
        return materialized;
    }

    public static (int FeatureCount, Dictionary<TLabel, List<Features<TFeature>>> ByLabel) GroupByLabel<TFeature, TLabel>(
        IList<LabeledExample<TFeature, TLabel>> materialized,
        string paramName)
        where TFeature : unmanaged, IEquatable<TFeature>
        where TLabel : notnull
    {
        var featureCount = materialized[0].Features.Length;
        var byLabel = new Dictionary<TLabel, List<Features<TFeature>>>();
        foreach (var example in materialized)
        {
            if (example.Label is null)
                throw new ArgumentException("Labels must be non-null.", paramName);

            if (example.Features.Length != featureCount)
            {
                throw new ArgumentException(
                    $"All feature vectors must have length {featureCount}, but found {example.Features.Length}.",
                    paramName);
            }

            if (!byLabel.TryGetValue(example.Label, out var bucket))
            {
                bucket = [];
                byLabel[example.Label] = bucket;
            }

            bucket.Add(example.Features);
        }

        return (featureCount, byLabel);
    }

    public static TLabel[] OrderClassLabels<TLabel>(IEnumerable<TLabel> labels)
        where TLabel : notnull =>
        labels.OrderBy(static x => x?.ToString() ?? string.Empty, StringComparer.Ordinal).ToArray();
}