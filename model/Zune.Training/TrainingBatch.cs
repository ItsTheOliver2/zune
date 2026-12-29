namespace Zune.Training;

/// <summary>
/// A group of equally sized next-token sequences, represented as [batch, sequence] arrays.
/// </summary>
public sealed record TrainingBatch(
    int[][] InputTokenIds,
    int[][] TargetTokenIds)
{
    public int BatchSize => InputTokenIds.Length;

    public int SequenceLength => InputTokenIds.Length == 0 ? 0 : InputTokenIds[0].Length;
}
