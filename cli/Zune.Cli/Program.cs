using System.Globalization;
using static TorchSharp.torch;
using Zune.Cli;
using Zune.Model;
using Zune.Tokenizer;
using Zune.Training;

if (args.Length == 0 || args[0] is "--help" or "-h" or "help")
{
    PrintHelp();
    return;
}

try
{
    switch (args[0].ToLowerInvariant())
    {
        case "--version":
        case "-v":
        case "version":
            Console.WriteLine("Zune CLI 0.1.0");
            break;

        case "train":
            RunTraining(args[1..]);
            break;

        case "generate":
            RunGeneration(args[1..]);
            break;

        case "chat":
            RunChat(args[1..]);
            break;

        case "model":
            if (args.Length >= 3 && args[1] == "info")
            {
                string path = args[2];
                var loaded = ModelCheckpoint.Load(path);
                using var model = loaded.Model;
                ModelConfig config = loaded.Config;
                Console.WriteLine($"Checkpoint: {Path.GetFullPath(path)}");
                Console.WriteLine($"Vocabulary: {config.VocabularySize}");
                Console.WriteLine($"Embedding: {config.EmbeddingDimension}");
                Console.WriteLine($"Layers: {config.LayerCount}");
                Console.WriteLine($"Context: {config.MaximumSequenceLength}");
            }
            else
            {
                Console.Error.WriteLine("Usage: zune model info <checkpoint>");
                Environment.ExitCode = 2;
            }
            break;

        default:
            Console.Error.WriteLine($"Unknown command: {args[0]}");
            Environment.ExitCode = 2;
            break;
    }
}
catch (Exception exception)
{
    Console.Error.WriteLine($"Zune error: {exception.Message}");
    Environment.ExitCode = 1;
}

static void RunTraining(string[] arguments)
{
    string data = GetOption(arguments, "--data", "datasets/pretraining");
    string validationData = GetOption(arguments, "--validation-data", "");
    string output = GetOption(arguments, "--output", "models/zune.dat");
    int epochs = GetIntOption(arguments, "--epochs", 1);
    int batchSize = GetIntOption(arguments, "--batch-size", 4);
    int sequenceLength = GetIntOption(arguments, "--sequence-length", 128);
    int maxSteps = GetIntOption(arguments, "--max-steps", 1000);
    double learningRate = GetDoubleOption(arguments, "--learning-rate", 0.0003);

    Console.WriteLine("Zune training starting (CPU backend).");
    Console.WriteLine($"Training data: {Path.GetFullPath(data)}");
    if (!string.IsNullOrWhiteSpace(validationData))
        Console.WriteLine($"Validation data: {Path.GetFullPath(validationData)}");
    Console.WriteLine($"Checkpoint: {Path.GetFullPath(output)}");

    var runner = new TrainingRunner();
    TrainingResult result = runner.Train(
        new TrainingOptions
        {
            DatasetDirectory = data,
            ValidationDatasetDirectory = string.IsNullOrWhiteSpace(validationData) ? null : validationData,
            CheckpointPath = output,
            Epochs = epochs,
            BatchSize = batchSize,
            SequenceLength = sequenceLength,
            MaximumSteps = maxSteps,
            LearningRate = learningRate
        },
        (step, loss) =>
        {
            if (step % 25 == 0 || step == 1)
                Console.WriteLine($"step {step}: train loss {loss.ToString("F4", CultureInfo.InvariantCulture)}");
        },
        (epoch, loss) =>
        {
            Console.WriteLine($"epoch {epoch}: validation loss {loss.ToString("F4", CultureInfo.InvariantCulture)}");
        });

    Console.WriteLine($"Training complete: {result.StepsCompleted} steps, average train loss {result.AverageLoss:F4}");
    if (result.BestValidationLoss is double validationLoss)
        Console.WriteLine($"Best validation loss: {validationLoss:F4}");
    Console.WriteLine($"Saved checkpoint: {Path.GetFullPath(result.CheckpointPath)}");
}

static void RunGeneration(string[] arguments)
{
    if (arguments.Length < 2)
    {
        Console.Error.WriteLine("Usage: zune generate <checkpoint> <prompt> [--tokens N] [--temperature T] [--top-k K] [--seed N]");
        Environment.ExitCode = 2;
        return;
    }

    string checkpoint = arguments[0];
    string[] optionNames = ["--tokens", "--temperature", "--top-k", "--seed"];
    int optionStart = Array.FindIndex(arguments, 1,
        value => optionNames.Contains(value, StringComparer.Ordinal));
    int promptEnd = optionStart < 0 ? arguments.Length : optionStart;
    string prompt = string.Join(' ', arguments.Skip(1).Take(promptEnd - 1));

    int tokenCount = GetIntOption(arguments, "--tokens", 100);
    double temperature = GetDoubleOption(arguments, "--temperature", 0);
    int topK = GetIntOption(arguments, "--top-k", 40);
    int? seed = HasOption(arguments, "--seed")
        ? GetIntOption(arguments, "--seed", 0)
        : null;

    if (tokenCount < 0)
        throw new ArgumentOutOfRangeException("--tokens", "Token count cannot be negative.");
    if (!double.IsFinite(temperature) || temperature < 0)
        throw new ArgumentOutOfRangeException("--temperature", "Temperature must be a finite, non-negative number.");
    if (topK < 0)
        throw new ArgumentOutOfRangeException("--top-k", "Top-k cannot be negative.");

    Random? random = seed.HasValue ? new Random(seed.Value) : null;
    Console.WriteLine(Generate(checkpoint, prompt, tokenCount, temperature, topK, random));
}

static void RunChat(string[] arguments)
{
    string checkpoint = GetOption(arguments, "--model", "models/zune.dat");
    Console.WriteLine("Zune experimental chat. Type /exit to quit.");
    Console.WriteLine("This first version generates each reply independently; it does not retain chat history.");

    while (true)
    {
        Console.Write("\nYou> ");
        string? prompt = Console.ReadLine();
        if (prompt is null || prompt.Equals("/exit", StringComparison.OrdinalIgnoreCase))
            break;
        if (string.IsNullOrWhiteSpace(prompt))
            continue;

        Console.Write("Zune> ");
        Console.WriteLine(Generate(checkpoint, prompt, 160));
    }
}

static string Generate(
    string checkpoint,
    string prompt,
    int maximumNewTokens,
    double temperature = 0,
    int topK = 40,
    Random? random = null)
{
    ArgumentException.ThrowIfNullOrWhiteSpace(prompt);
    ArgumentOutOfRangeException.ThrowIfNegative(maximumNewTokens);

    var loaded = ModelCheckpoint.Load(checkpoint);
    using var model = loaded.Model;
    using var noGrad = no_grad();
    var tokenizer = new ByteTokenizer();
    var generated = tokenizer.Encode(prompt, addBos: true).ToList();

    for (int i = 0; i < maximumNewTokens; i++)
    {
        using var disposeScope = NewDisposeScope();
        int[] context = generated.TakeLast(loaded.Config.MaximumSequenceLength).ToArray();
        using var input = tensor(context.Select(value => (long)value).ToArray(), dtype: ScalarType.Int64)
            .reshape(1, context.Length);
        using var logits = model.forward(input);
        using var lastPosition = logits.select(0, 0).select(0, logits.shape[1] - 1);

        int nextId;
        if (temperature == 0)
        {
            using var nextToken = lastPosition.argmax();
            nextId = checked((int)nextToken.item<long>());
        }
        else
        {
            using var cpuLogits = lastPosition.cpu();
            float[] values = cpuLogits.data<float>().ToArray();
            nextId = TokenSampler.Sample(values, temperature, topK, random ?? Random.Shared);
        }

        if (nextId == ByteTokenizer.EosTokenId)
            break;

        generated.Add(nextId);
    }

    return tokenizer.Decode(generated);
}

static bool HasOption(string[] values, string name) =>
    Array.IndexOf(values, name) >= 0;

static string GetOption(string[] values, string name, string fallback)
{
    int index = Array.IndexOf(values, name);
    return index >= 0 && index + 1 < values.Length ? values[index + 1] : fallback;
}

static int GetIntOption(string[] values, string name, int fallback) =>
    int.TryParse(GetOption(values, name, fallback.ToString(CultureInfo.InvariantCulture)),
        NumberStyles.Integer, CultureInfo.InvariantCulture, out int value)
        ? value
        : throw new ArgumentException($"Invalid integer for {name}.");

static double GetDoubleOption(string[] values, string name, double fallback) =>
    double.TryParse(GetOption(values, name, fallback.ToString(CultureInfo.InvariantCulture)),
        NumberStyles.Float, CultureInfo.InvariantCulture, out double value)
        ? value
        : throw new ArgumentException($"Invalid number for {name}.");

static void PrintHelp()
{
    Console.WriteLine("""
        Zune - experimental local language model

        Usage:
          zune train [--data DIR] [--validation-data DIR] [--output FILE] [--epochs N] [--batch-size N]
                     [--sequence-length N] [--max-steps N] [--learning-rate RATE]
          zune generate <checkpoint> <prompt> [--tokens N] [--temperature T] [--top-k K] [--seed N]
          zune chat [--model CHECKPOINT]
          zune model info <checkpoint>

        Generation:
          temperature 0: greedy decoding (default)
          temperature > 0: probabilistic sampling
          top-k 40: sample only from the 40 highest-scoring next tokens; 0 disables top-k
          seed: optional integer for repeatable sampling

        Defaults:
          training data: datasets/pretraining
          checkpoint:    models/zune.dat
          max steps:     1000
          backend:       CPU
        """);
}
