using System.Numerics;

namespace Novolis.MachineLearning.Algorithms.NaiveBayes;

/// <summary>
/// Gaussian Naive Bayes trainer for continuous <see cref="Features{T}"/> vectors.
/// Feature elements must implement <see cref="INumber{T}"/> so they can be converted to <see cref="double"/>.
/// </summary>
/// <typeparam name="TFeature">Numeric unmanaged feature type.</typeparam>
/// <typeparam name="TLabel">Non-null class label type.</typeparam>
public sealed class GaussianNaiveBayesTrainer<TFeature, TLabel> : INaiveBayesTrainer<TFeature, TLabel>
    where TFeature : unmanaged, INumber<TFeature>
    where TLabel : notnull
{
    private readonly NaiveBayesOptions _options;

    /// <summary>Creates a trainer with default <see cref="NaiveBayesOptions"/>.</summary>
    public GaussianNaiveBayesTrainer()
        : this(new NaiveBayesOptions())
    {
    }

    /// <summary>Creates a trainer with custom options.</summary>
    /// <param name="options">Variance floor and related safeguards.</param>
    public GaussianNaiveBayesTrainer(NaiveBayesOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        options.Validate();
        _options = options;
    }

    /// <inheritdoc />
    public INaiveBayesClassifier<TFeature, TLabel> Fit(IEnumerable<LabeledExample<TFeature, TLabel>> examples)
    {
        var materialized = NaiveBayesTraining.Materialize(examples, nameof(examples));
        var (featureCount, byLabel) = NaiveBayesTraining.GroupByLabel(materialized, nameof(examples));
        if (featureCount == 0)
            throw new ArgumentException("Feature vectors must be non-empty.", nameof(examples));

        var classes = NaiveBayesTraining.OrderClassLabels(byLabel.Keys);
        var models = BuildModels(classes, byLabel, featureCount, materialized.Count);
        return new GaussianNaiveBayesClassifier<TFeature, TLabel>(featureCount, models);
    }

    private GaussianClassModel<TLabel>[] BuildModels(
        TLabel[] classes,
        Dictionary<TLabel, List<Features<TFeature>>> byLabel,
        int featureCount,
        int total)
    {
        var models = new GaussianClassModel<TLabel>[classes.Length];
        for (var c = 0; c < classes.Length; c++)
        {
            var label = classes[c];
            var rows = byLabel[label];
            var (means, variances) = MeanAndVariance(rows, featureCount);
            models[c] = new GaussianClassModel<TLabel>(
                label,
                Math.Log(rows.Count / (double)total),
                means,
                variances);
        }

        return models;
    }

    private (double[] Means, double[] Variances) MeanAndVariance(
        IReadOnlyList<Features<TFeature>> rows,
        int featureCount)
    {
        var means = new double[featureCount];
        var variances = new double[featureCount];
        for (var j = 0; j < featureCount; j++)
        {
            var mean = MeanForFeature(rows, j);
            var variance = VarianceForFeature(rows, j, mean);
            means[j] = mean;
            variances[j] = variance;
        }

        return (means, variances);
    }

    private double MeanForFeature(IReadOnlyList<Features<TFeature>> rows, int featureIndex)
    {
        double sum = 0;
        foreach (var row in rows)
            sum += ToDouble(row[featureIndex]);
        return sum / rows.Count;
    }

    private double VarianceForFeature(IReadOnlyList<Features<TFeature>> rows, int featureIndex, double mean)
    {
        if (rows.Count == 1)
            return _options.VarianceFloor;

        double sumSq = 0;
        foreach (var row in rows)
        {
            var delta = ToDouble(row[featureIndex]) - mean;
            sumSq += delta * delta;
        }

        return Math.Max(sumSq / rows.Count, _options.VarianceFloor);
    }

    private static double ToDouble(TFeature value) => double.CreateChecked(value);
}
