using TorchSharp;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;
using Zune.Model;
using Zune.Tokenizer;

namespace Zune.Training;

/// <summary>Runs next-token language-model training and optional held-out validation.</summary>
public sealed class TrainingRunner
{
    public TrainingResult Train(
        TrainingOptions options,
        Action<int, double>? onStep = null,
        Action<int, double>? onValidation = null,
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

        int steps = 0;
        double totalLoss = 0;
        double? bestValidationLoss = null;

        for (int epoch = 1; epoch <= options.Epochs; epoch++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            model.train();

            IEnumerable<TrainingDocument> documents =
                loader.LoadDirectory(options.DatasetDirectory, cancellationToken);
            IEnumerable<TrainingSequence> sequences =
                SequencePacker.Pack(documents, options.SequenceLength);
            IEnumerable<TrainingBatch> batches =
                Batcher.CreateBatches(sequences, options.BatchSize);

            foreach (TrainingBatch batch in batches)
            {
                cancellationToken.ThrowIfCancellationRequested();
                using var disposeScope = NewDisposeScope();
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
                using var loss = lossFunction.call(flatLogits, flatTargets);

                loss.backward();
                optimizer.step();

                double lossValue = loss.item<float>();
                totalLoss += lossValue;
                steps++;
                onStep?.Invoke(steps, lossValue);

                if (options.MaximumSteps > 0 && steps >= options.MaximumSteps)
                    break;
            }

            if (steps == 0)
                break;

            if (!string.IsNullOrWhiteSpace(options.ValidationDatasetDirectory))
            {
                double validationLoss = Evaluate(
                    model, config, loader,
                    options.ValidationDatasetDirectory, options.BatchSize,
                    options.SequenceLength, cancellationToken);

                onValidation?.Invoke(epoch, validationLoss);

                if (bestValidationLoss is null || validationLoss < bestValidationLoss.Value)
                {
                    bestValidationLoss = validationLoss;
                    ModelCheckpoint.Save(model, config, options.CheckpointPath);
                }
            }

            if (options.MaximumSteps > 0 && steps >= options.MaximumSteps)
                break;
        }

        if (steps == 0)
            throw new InvalidOperationException(
                $"No training batches were produced from '{options.DatasetDirectory}'. " +
                "Check that it contains non-empty .txt or supported .jsonl training files.");

        // Without a validation split, save the final model. With validation, the best
        // checkpoint has already been saved after the best validation result.
        if (bestValidationLoss is null)
            ModelCheckpoint.Save(model, config, options.CheckpointPath);

        return new TrainingResult(steps, totalLoss / steps, options.CheckpointPath, bestValidationLoss);
    }

    private static double Evaluate(
        ZuneTransformer model,
        ModelConfig config,
        DatasetLoader loader,
        string validationDirectory,
        int batchSize,
        int sequenceLength,
        CancellationToken cancellationToken)
    {
        if (!Directory.Exists(validationDirectory))
            throw new DirectoryNotFoundException(
                $"Validation dataset directory not found: {validationDirectory}");

        model.eval();
        using var noGrad = no_grad();
        using var lossFunction = CrossEntropyLoss();
        double totalLoss = 0;
        long tokensEvaluated = 0;

        IEnumerable<TrainingDocument> documents = loader.LoadDirectory(validationDirectory, cancellationToken);
        IEnumerable<TrainingSequence> sequences = SequencePacker.Pack(documents, sequenceLength);
        IEnumerable<TrainingBatch> batches = Batcher.CreateBatches(sequences, batchSize);

        foreach (TrainingBatch batch in batches)
        {
            cancellationToken.ThrowIfCancellationRequested();
            using var disposeScope = NewDisposeScope();
            using var inputTensor = tensor(
                batch.InputTokenIds.SelectMany(row => row).Select(value => (long)value).ToArray(),
                dtype: ScalarType.Int64).reshape(batch.BatchSize, batch.SequenceLength);
            using var targetTensor = tensor(
                batch.TargetTokenIds.SelectMany(row => row).Select(value => (long)value).ToArray(),
                dtype: ScalarType.Int64).reshape(batch.BatchSize, batch.SequenceLength);

            using var logits = model.forward(inputTensor);
            using var flatLogits = logits.reshape(batch.BatchSize * batch.SequenceLength, config.VocabularySize);
            using var flatTargets = targetTensor.reshape(batch.BatchSize * batch.SequenceLength);
            using var loss = lossFunction.call(flatLogits, flatTargets);

            long tokenCount = (long)batch.BatchSize * batch.SequenceLength;
            totalLoss += loss.item<float>() * tokenCount;
            tokensEvaluated += tokenCount;
        }

        if (tokensEvaluated == 0)
            throw new InvalidOperationException(
                $"No validation batches were produced from '{validationDirectory}'. " +
                "The validation files may be empty or shorter than the configured sequence length.");

        return totalLoss / tokensEvaluated;
    }

    private static void Validate(TrainingOptions options)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(options.DatasetDirectory);
        ArgumentException.ThrowIfNullOrWhiteSpace(options.CheckpointPath);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(options.Epochs);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(options.BatchSize);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(options.SequenceLength);
        ArgumentOutOfRangeException.ThrowIfNegative(options.MaximumSteps);
        if (options.LearningRate <= 0 || double.IsNaN(options.LearningRate))
            throw new ArgumentOutOfRangeException(nameof(options.LearningRate));
        if (!Directory.Exists(options.DatasetDirectory))
            throw new DirectoryNotFoundException($"Dataset directory not found: {options.DatasetDirectory}");
        if (!string.IsNullOrWhiteSpace(options.ValidationDatasetDirectory) &&
            !Directory.Exists(options.ValidationDatasetDirectory))
            throw new DirectoryNotFoundException(
                $"Validation dataset directory not found: {options.ValidationDatasetDirectory}");
    }
}
