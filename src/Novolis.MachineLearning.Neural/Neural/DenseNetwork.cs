using System;

using Novolis.MachineLearning.Neural.Persistence;

namespace Novolis.MachineLearning.Neural;

/// <summary>Fully-connected feed-forward network with training and mutation support.</summary>
public sealed class DenseNetwork : ITrainableNeuralNetwork, IMutableNeuralNetwork
{
    /// <inheritdoc />
    public required string Name { get; init; }

    /// <summary>Dense layers from input to output.</summary>
    public required DenseLayer[] Layers { get; init; }

    /// <inheritdoc />
    public int InputSize => Layers[0].InputCount;

    /// <inheritdoc />
    public int OutputSize => Layers[^1].OutputCount;

    /// <inheritdoc />
    public IReadOnlyList<int> LayerSizes => [InputSize, .. Layers.Select(x => x.OutputCount)];

    /// <summary>Creates a randomly initialized network with Xavier-style weight scaling.</summary>
    public static DenseNetwork Create(
        string name,
        int inputSize,
        int[] hiddenSizes,
        int outputSize,
        ActivationKind activation = ActivationKind.Tanh,
        Random? random = null)
    {
        random ??= Random.Shared;
        var allSizes = BuildLayerSizeStack(inputSize, hiddenSizes, outputSize);
        var layers = new DenseLayer[allSizes.Length - 1];
        for (var l = 0; l < layers.Length; l++)
            layers[l] = CreateRandomLayer(allSizes[l], allSizes[l + 1], l == layers.Length - 1, activation, random);

        return new DenseNetwork { Name = name, Layers = layers };
    }

    private static int[] BuildLayerSizeStack(int inputSize, int[] hiddenSizes, int outputSize)
    {
        var allSizes = new int[hiddenSizes.Length + 2];
        allSizes[0] = inputSize;
        for (var i = 0; i < hiddenSizes.Length; i++)
            allSizes[i + 1] = hiddenSizes[i];
        allSizes[^1] = outputSize;
        return allSizes;
    }

    private static DenseLayer CreateRandomLayer(
        int inputCount,
        int outputCount,
        bool isOutputLayer,
        ActivationKind activation,
        Random random)
    {
        var stddev = Math.Sqrt(2.0 / (inputCount + outputCount));
        var weights = new double[inputCount, outputCount];
        for (var i = 0; i < inputCount; i++)
        for (var j = 0; j < outputCount; j++)
            weights[i, j] = NextGaussian(random) * stddev;

        return new DenseLayer
        {
            InputCount = inputCount,
            OutputCount = outputCount,
            Activation = isOutputLayer ? ActivationKind.Linear : activation,
            Weights = weights,
            Biases = new double[outputCount],
        };
    }

    /// <inheritdoc />
    public ReadOnlyMemory<double> Forward(ReadOnlySpan<double> input)
        => Evaluate(input).Output;

    /// <inheritdoc />
    public NetworkEvaluation Evaluate(ReadOnlySpan<double> input)
    {
        var numLayers = Layers.Length;
        var activations = new double[numLayers + 1][];
        var weightedSums = new double[numLayers][];
        activations[0] = input.ToArray();

        for (var l = 0; l < numLayers; l++)
        {
            var layer = Layers[l];
            weightedSums[l] = ComputeLayerWeightedSums(layer, activations[l]);
            activations[l + 1] = ActivateLayer(layer, weightedSums[l]);
        }

        return new NetworkEvaluation(activations[numLayers], activations, weightedSums);
    }

    private static double[] ComputeLayerWeightedSums(DenseLayer layer, double[] prevActivations)
    {
        var z = new double[layer.OutputCount];
        for (var j = 0; j < layer.OutputCount; j++)
            z[j] = WeightedSum(layer, prevActivations, j);
        return z;
    }

    private static double[] ActivateLayer(DenseLayer layer, double[] weightedSums)
    {
        var activations = new double[layer.OutputCount];
        for (var j = 0; j < layer.OutputCount; j++)
            activations[j] = ApplyActivation(layer.Activation, weightedSums[j]);
        return activations;
    }

    private static double WeightedSum(DenseLayer layer, double[] prevActivations, int outputIndex)
    {
        var sum = layer.Biases[outputIndex];
        for (var i = 0; i < layer.InputCount; i++)
            sum += prevActivations[i] * layer.Weights[i, outputIndex];
        return sum;
    }

    /// <inheritdoc />
    public double TrainSupervised(ReadOnlySpan<double> input, ReadOnlySpan<double> target, double learningRate)
    {
        var eval = Evaluate(input);
        var deltas = AllocateLayerDeltas();
        FillSupervisedOutputDeltas(deltas, eval, target);
        PropagateDeltasBackward(deltas, eval);
        ApplyDeltaUpdatesAcrossLayers(deltas, eval, learningRate);
        return MeanSquaredError(eval.Output, target);
    }

    /// <inheritdoc />
    public void TrainWithOutputGradient(ReadOnlySpan<double> input, ReadOnlySpan<double> lossGradientWrtOutputActivation, double learningRate)
    {
        if (lossGradientWrtOutputActivation.Length != OutputSize)
            throw new ArgumentException($"Expected length {OutputSize}, got {lossGradientWrtOutputActivation.Length}.", nameof(lossGradientWrtOutputActivation));

        var eval = Evaluate(input);
        var deltas = AllocateLayerDeltas();
        FillGradientOutputDeltas(deltas, eval, lossGradientWrtOutputActivation);
        PropagateDeltasBackward(deltas, eval);
        ApplyDeltaUpdatesAcrossLayers(deltas, eval, learningRate);
    }

    private double[][] AllocateLayerDeltas()
    {
        var deltas = new double[Layers.Length][];
        for (var l = 0; l < Layers.Length; l++)
            deltas[l] = new double[Layers[l].OutputCount];
        return deltas;
    }

    private void FillSupervisedOutputDeltas(double[][] deltas, NetworkEvaluation eval, ReadOnlySpan<double> target)
    {
        var last = Layers.Length - 1;
        var outputActivations = eval.Activations[Layers.Length];
        for (var j = 0; j < Layers[last].OutputCount; j++)
        {
            deltas[last][j] = (outputActivations[j] - target[j]) *
                             ActivationDerivative(Layers[last].Activation, eval.WeightedSums[last][j]);
        }
    }

    private void FillGradientOutputDeltas(
        double[][] deltas,
        NetworkEvaluation eval,
        ReadOnlySpan<double> lossGradientWrtOutputActivation)
    {
        var last = Layers.Length - 1;
        for (var j = 0; j < Layers[last].OutputCount; j++)
        {
            deltas[last][j] = lossGradientWrtOutputActivation[j] *
                              ActivationDerivative(Layers[last].Activation, eval.WeightedSums[last][j]);
        }
    }

    private void PropagateDeltasBackward(double[][] deltas, NetworkEvaluation eval)
    {
        for (var l = Layers.Length - 2; l >= 0; l--)
            PropagateDeltasForLayer(l, deltas, eval);
    }

    private void PropagateDeltasForLayer(int layerIndex, double[][] deltas, NetworkEvaluation eval)
    {
        var layer = Layers[layerIndex];
        var nextLayer = Layers[layerIndex + 1];
        var nextDeltas = deltas[layerIndex + 1];
        for (var j = 0; j < layer.OutputCount; j++)
        {
            var error = SumWeightedUpstreamDeltas(nextLayer, j, nextDeltas);
            deltas[layerIndex][j] = error *
                ActivationDerivative(layer.Activation, eval.WeightedSums[layerIndex][j]);
        }
    }

    private static double SumWeightedUpstreamDeltas(DenseLayer nextLayer, int sourceNeuron, double[] nextDeltas)
    {
        var error = 0.0;
        for (var k = 0; k < nextLayer.OutputCount; k++)
            error += nextDeltas[k] * nextLayer.Weights[sourceNeuron, k];
        return error;
    }

    private void ApplyDeltaUpdatesAcrossLayers(double[][] deltas, NetworkEvaluation eval, double learningRate)
    {
        for (var l = 0; l < Layers.Length; l++)
            ApplyDeltaUpdatesForLayer(l, deltas, eval, learningRate);
    }

    private void ApplyDeltaUpdatesForLayer(
        int layerIndex,
        double[][] deltas,
        NetworkEvaluation eval,
        double learningRate)
    {
        var layer = Layers[layerIndex];
        var inputToLayer = eval.Activations[layerIndex];
        for (var j = 0; j < layer.OutputCount; j++)
            ApplyDeltaUpdatesForOutput(layer, layerIndex, j, deltas, inputToLayer, learningRate);
    }

    private static void ApplyDeltaUpdatesForOutput(
        DenseLayer layer,
        int layerIndex,
        int outputIndex,
        double[][] deltas,
        double[] inputToLayer,
        double learningRate)
    {
        var delta = deltas[layerIndex][outputIndex];
        layer.Biases[outputIndex] -= learningRate * delta;
        for (var i = 0; i < layer.InputCount; i++)
            layer.Weights[i, outputIndex] -= learningRate * delta * inputToLayer[i];
    }

    private static double MeanSquaredError(double[] output, ReadOnlySpan<double> target)
    {
        var mse = 0.0;
        for (var j = 0; j < output.Length; j++)
        {
            var diff = output[j] - target[j];
            mse += diff * diff;
        }

        return mse / output.Length;
    }

    /// <inheritdoc />
    public IMutableNeuralNetwork Clone(string? name = null)
    {
        var newLayers = new DenseLayer[Layers.Length];
        for (int l = 0; l < Layers.Length; l++)
        {
            var src = Layers[l];
            newLayers[l] = new DenseLayer
            {
                InputCount = src.InputCount,
                OutputCount = src.OutputCount,
                Activation = src.Activation,
                Weights = (double[,])src.Weights.Clone(),
                Biases = (double[])src.Biases.Clone()
            };
        }
        return new DenseNetwork { Name = name ?? Name, Layers = newLayers };
    }

    /// <inheritdoc />
    public void Mutate(Random random, MutationSettings settings)
    {
        foreach (var layer in Layers)
        {
            for (int i = 0; i < layer.InputCount; i++)
                for (int j = 0; j < layer.OutputCount; j++)
                    if (random.NextDouble() < settings.WeightMutationRate)
                        layer.Weights[i, j] += NextGaussian(random) * settings.WeightMutationSigma;

            for (int j = 0; j < layer.OutputCount; j++)
                if (random.NextDouble() < settings.BiasMutationRate)
                    layer.Biases[j] += NextGaussian(random) * settings.BiasMutationSigma;
        }
    }

    /// <inheritdoc />
    public void CopyFrom(INeuralNetwork other)
    {
        ValidateCopyShape(other);
        if (other is not DenseNetwork otherDense)
            throw new InvalidOperationException("Can only copy from another DenseNetwork.");

        for (var l = 0; l < Layers.Length; l++)
            CopyLayerFrom(Layers[l], otherDense.Layers[l], l);
    }

    private void ValidateCopyShape(INeuralNetwork other)
    {
        if (other.InputSize != InputSize || other.OutputSize != OutputSize)
            throw new InvalidOperationException("Network shapes do not match.");
        if (other.LayerSizes.Count != LayerSizes.Count)
            throw new InvalidOperationException("Network layer counts do not match.");
        for (var i = 0; i < LayerSizes.Count; i++)
        {
            if (LayerSizes[i] != other.LayerSizes[i])
                throw new InvalidOperationException($"Layer size mismatch at index {i}.");
        }
    }

    private static void CopyLayerFrom(DenseLayer destination, DenseLayer source, int layerIndex)
    {
        if (destination.Activation != source.Activation)
            throw new InvalidOperationException($"Activation kind mismatch at layer {layerIndex}.");

        for (var j = 0; j < destination.OutputCount; j++)
        {
            destination.Biases[j] = source.Biases[j];
            CopyWeightColumn(destination, source, j);
        }
    }

    private static void CopyWeightColumn(DenseLayer destination, DenseLayer source, int columnIndex)
    {
        for (var i = 0; i < destination.InputCount; i++)
            destination.Weights[i, columnIndex] = source.Weights[i, columnIndex];
    }

    /// <summary>Exports the network to a persistable snapshot.</summary>
    public NetworkSnapshot ToSnapshot(string id, IReadOnlyDictionary<string, string>? metadata = null)
    {
        var layerSnapshots = Layers.Select(l =>
        {
            var jagged = new double[l.InputCount][];
            for (int i = 0; i < l.InputCount; i++)
            {
                jagged[i] = new double[l.OutputCount];
                for (int j = 0; j < l.OutputCount; j++)
                    jagged[i][j] = l.Weights[i, j];
            }
            return new LayerSnapshot(l.InputCount, l.OutputCount, l.Activation.ToString(), jagged, l.Biases);
        }).ToArray();

        return new NetworkSnapshot(
            id,
            Name,
            InputSize,
            OutputSize,
            Layers.Select(l => l.OutputCount).ToArray(),
            layerSnapshots,
            DateTimeOffset.UtcNow,
            metadata);
    }

    /// <summary>Reconstructs a network from a snapshot.</summary>
    public static DenseNetwork FromSnapshot(NetworkSnapshot snapshot)
    {
        var layers = snapshot.Layers.Select(l =>
        {
            if (l.Weights.Length != l.InputCount)
                throw new InvalidOperationException($"Expected {l.InputCount} weight rows but found {l.Weights.Length}.");
            if (l.Weights.Any(row => row.Length != l.OutputCount))
                throw new InvalidOperationException($"Weight row length does not match OutputCount {l.OutputCount}.");
            if (l.Biases.Length != l.OutputCount)
                throw new InvalidOperationException($"Expected {l.OutputCount} biases but found {l.Biases.Length}.");
            if (!Enum.TryParse<ActivationKind>(l.Activation, out var activation))
                throw new InvalidOperationException($"Unknown activation kind: {l.Activation}.");

            var weights = new double[l.InputCount, l.OutputCount];
            for (int i = 0; i < l.InputCount; i++)
                for (int j = 0; j < l.OutputCount; j++)
                    weights[i, j] = l.Weights[i][j];

            return new DenseLayer
            {
                InputCount = l.InputCount,
                OutputCount = l.OutputCount,
                Activation = activation,
                Weights = weights,
                Biases = l.Biases
            };
        }).ToArray();

        return new DenseNetwork { Name = snapshot.Name, Layers = layers };
    }

    private static double ApplyActivation(ActivationKind kind, double x) => kind switch
    {
        ActivationKind.Tanh => Math.Tanh(x),
        ActivationKind.Relu => Math.Max(0.0, x),
        ActivationKind.Sigmoid => 1.0 / (1.0 + Math.Exp(-x)),
        ActivationKind.Linear => x,
        _ => throw new ArgumentOutOfRangeException(nameof(kind), kind, null)
    };

    private static double ActivationDerivative(ActivationKind kind, double x) => kind switch
    {
        ActivationKind.Tanh => 1.0 - Math.Pow(Math.Tanh(x), 2),
        ActivationKind.Relu => x > 0 ? 1.0 : 0.0,
        ActivationKind.Sigmoid => Sigmoid(x) * (1.0 - Sigmoid(x)),
        ActivationKind.Linear => 1.0,
        _ => throw new ArgumentOutOfRangeException(nameof(kind), kind, null)
    };

    private static double Sigmoid(double x) => 1.0 / (1.0 + Math.Exp(-x));

    private static double NextGaussian(Random random)
    {
        double u1 = 1.0 - random.NextDouble();
        double u2 = 1.0 - random.NextDouble();
        return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
    }
}
