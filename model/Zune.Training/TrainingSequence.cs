namespace Zune.Training;

/// <summary>
/// One fixed-length next-token training example.
/// InputTokenIds and TargetTokenIds have equal lengths; each target is the next input token.
/// </summary>
public sealed record TrainingSequence(
    int[] InputTokenIds,
    int[] TargetTokenIds);
