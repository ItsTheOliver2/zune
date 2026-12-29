namespace Zune.Training;

public sealed record TrainingOptions
{
    public required string DatasetDirectory { get; init; }
    public required string CheckpointPath { get; init; }
    public string? ValidationDatasetDirectory { get; init; }
    public int Epochs { get; init; } = 1;
    public int BatchSize { get; init; } = 4;
    public int SequenceLength { get; init; } = 128;
    public int MaximumSteps { get; init; } = 1000;
    public double LearningRate { get; init; } = 0.0003;
}
