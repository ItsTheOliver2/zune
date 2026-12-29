using TorchSharp;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;
using Zune.Model;
using Zune.Tokenizer;

namespace Zune.Training;

/// <summary>Runs next-token language-model training over the streaming dataset pipeline.</summary>
public sealed class TrainingRunner
{
    public TrainingResult Train(
        TrainingOptions options,
        Action<int, double>? onStep = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(options);
        Validate(options);

        var tokenizer = new ByteTokenizer();
        var loader = new DatasetLoader(tokenizer);
        var config = new ModelConfig { MaximumSequenceLength = options.SequenceLength };
        using var model = new ZuneTransformer(config);
        using var lossFunction = CrossEntropyLoss();
        using var optimizer = optim.AdamW(model.parameters(), lr: options.LearningRate);

        model.train();
        int steps = 0;
        double totalLoss = 0;

        for (int epoch = 1; epoch <= options.Epochs; epoch++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            IEnumerable<TrainingDocument> documents =
                loader.LoadDirectory(options.DatasetDirectory, cancellationToken);
            IEnumerable<TrainingSequence> sequences =
                SequencePacker.Pack(documents, options.SequenceLength);
            IEnumerable<TrainingBatch> batches =
                Batcher.CreateBatches(sequences, options.BatchSize);

            foreach (TrainingBatch batch in batches)
            {
                cancellationToken.ThrowIfCancellationRequested();
                using var inputTensor = tensor(
                    batch.InputTokenIds.SelectMany(row => row).Select(value => (long)value).ToArray(),
                    dtype: ScalarType.Int64).reshape(batch.BatchSize, batch.SequenceLength);
                using var targetTensor = tensor(
                    batch.TargetTokenIds.SelectMany(row => row).Select(value => (long)value).ToArray(),
                    dtype: ScalarType.Int64).reshape(batch.BatchSize, batch.SequenceLength);

                optimizer.zero_grad();

                using var logits = model.forward(inputTensor);
                using var flatLogits = logits.reshape(batch.BatchSize * batch.SequenceLength, config.VocabularySize);
                using var flatTargets = targetTensor.reshape(batch.BatchSize * batch.SequenceLength);
                using var loss = lossFunction.forward(flatLogits, flatTargets);

                loss.backward();
                optimizer.step();

                double lossValue = loss.item<float>();
                totalLoss += lossValue;
                steps++;
                onStep?.Invoke(steps, lossValue);

                if (options.MaximumSteps > 0 && steps >= options.MaximumSteps)
                    break;
            }

            if (options.MaximumSteps > 0 && steps >= options.MaximumSteps)
                break;
        }

        if (steps == 0)
            throw new InvalidOperationException(
                $"No training batches were produced from '{options.DatasetDirectory}'. " +
                "Check that it contains non-empty .txt or supported .jsonl training files.");

        ModelCheckpoint.Save(model, config, options.CheckpointPath);
        return new TrainingResult(steps, totalLoss / steps, options.CheckpointPath);
    }

    private static void Validate(TrainingOptions options)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(options.DatasetDirectory);
        ArgumentException.ThrowIfNullOrWhiteSpace(options.CheckpointPath);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(options.Epochs);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(options.BatchSize);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(options.SequenceLength);
        ArgumentOutOfRangeException.ThrowIfNegative(options.MaximumSteps);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(options.LogEverySteps);
        if (options.LearningRate <= 0 || double.IsNaN(options.LearningRate))
            throw new ArgumentOutOfRangeException(nameof(options.LearningRate));
        if (!Directory.Exists(options.DatasetDirectory))
            throw new DirectoryNotFoundException($"Dataset directory not found: {options.DatasetDirectory}");
    }
}
