namespace Novolis.MachineLearning.Algorithms.NaiveBayes;

internal static class NaiveBayesScoring
{
    public static IReadOnlyList<ClassScore<TLabel>> ToClassScores<TLabel>(TLabel[] labels, double[] logScores)
        where TLabel : notnull
    {
        var max = MaxLogScore(logScores);
        var (weights, sum) = ExpWeights(logScores, max);
        return BuildClassScores(labels, logScores, weights, sum);
    }

    private static double MaxLogScore(double[] logScores)
    {
        var max = logScores[0];
        for (var i = 1; i < logScores.Length; i++)
        {
            if (logScores[i] > max)
                max = logScores[i];
        }

        return max;
    }

    private static (double[] Weights, double Sum) ExpWeights(double[] logScores, double max)
    {
        var weights = new double[logScores.Length];
        double sum = 0;
        for (var i = 0; i < logScores.Length; i++)
        {
            weights[i] = Math.Exp(logScores[i] - max);
            sum += weights[i];
        }

        return (weights, sum);
    }

    private static ClassScore<TLabel>[] BuildClassScores<TLabel>(
        TLabel[] labels,
        double[] logScores,
        double[] weights,
        double sum)
        where TLabel : notnull
    {
        var results = new ClassScore<TLabel>[labels.Length];
        for (var i = 0; i < labels.Length; i++)
            results[i] = new ClassScore<TLabel>(labels[i], logScores[i], weights[i] / sum);

        return results;
    }
}
