namespace Novolis.MachineLearning.Algorithms.NaiveBayes;

/// <summary>
/// Bernoulli Naive Bayes trainer for binary <see cref="Features{T}"/> vectors (<see cref="bool"/> only).
/// </summary>
/// <typeparam name="TLabel">Non-null class label type.</typeparam>
public sealed class BernoulliNaiveBayesTrainer<TLabel> : INaiveBayesTrainer<bool, TLabel>
    where TLabel : notnull
{
    private readonly NaiveBayesOptions _options;

    /// <summary>Creates a trainer with default <see cref="NaiveBayesOptions"/>.</summary>
    public BernoulliNaiveBayesTrainer()
        : this(new NaiveBayesOptions())
    {
    }

    /// <summary>Creates a trainer with custom options.</summary>
    /// <param name="options">Laplace smoothing and related safeguards.</param>
    public BernoulliNaiveBayesTrainer(NaiveBayesOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        options.Validate();
        _options = options;
    }

    /// <inheritdoc />
    public INaiveBayesClassifier<bool, TLabel> Fit(IEnumerable<LabeledExample<bool, TLabel>> examples)
    {
        var materialized = NaiveBayesTraining.Materialize(examples, nameof(examples));
        var (featureCount, byLabel) = NaiveBayesTraining.GroupByLabel(materialized, nameof(examples));
        var classes = NaiveBayesTraining.OrderClassLabels(byLabel.Keys);
        var models = BuildModels(classes, byLabel, featureCount, materialized.Count);
        return new BernoulliNaiveBayesClassifier<TLabel>(featureCount, models);
    }

    private BernoulliClassModel<TLabel>[] BuildModels(
        TLabel[] classes,
        Dictionary<TLabel, List<Features<bool>>> byLabel,
        int featureCount,
        int total)
    {
        var models = new BernoulliClassModel<TLabel>[classes.Length];
        var alpha = _options.Smoothing;
        for (var c = 0; c < classes.Length; c++)
        {
            var label = classes[c];
            var rows = byLabel[label];
            models[c] = new BernoulliClassModel<TLabel>(
                label,
                Math.Log(rows.Count / (double)total),
                TrueProbabilities(rows, featureCount, alpha));
        }

        return models;
    }

    private static double[] TrueProbabilities(IReadOnlyList<Features<bool>> rows, int featureCount, double alpha)
    {
        var trueProbabilities = new double[featureCount];
        for (var j = 0; j < featureCount; j++)
        {
            var trues = CountTrues(rows, j);
            trueProbabilities[j] = (trues + alpha) / (rows.Count + 2 * alpha);
        }

        return trueProbabilities;
    }

    private static int CountTrues(IReadOnlyList<Features<bool>> rows, int featureIndex)
    {
        var trues = 0;
        foreach (var row in rows)
        {
            if (row[featureIndex])
                trues++;
        }

        return trues;
    }
}
