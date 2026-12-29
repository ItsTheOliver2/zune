namespace Zune.Training;

/// <summary>
/// Groups packed sequences into batches without loading the complete sequence stream.
/// </summary>
public static class Batcher
{
    /// <summary>
    /// Yields batches containing up to batchSize sequences. By default, the final partial
    /// batch is kept; set dropLastBatch to true when a fixed batch size is required.
    /// </summary>
    public static IEnumerable<TrainingBatch> CreateBatches(
        IEnumerable<TrainingSequence> sequences,
        int batchSize,
        bool dropLastBatch = false)
    {
        ArgumentNullException.ThrowIfNull(sequences);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(batchSize);

        var pending = new List<TrainingSequence>(batchSize);
        int? expectedSequenceLength = null;

        foreach (TrainingSequence sequence in sequences)
        {
            ArgumentNullException.ThrowIfNull(sequence);
            ArgumentNullException.ThrowIfNull(sequence.InputTokenIds);
            ArgumentNullException.ThrowIfNull(sequence.TargetTokenIds);

            if (sequence.InputTokenIds.Length == 0 ||
                sequence.InputTokenIds.Length != sequence.TargetTokenIds.Length)
            {
                throw new ArgumentException(
                    "Every training sequence must have equally sized, non-empty input and target arrays.",
                    nameof(sequences));
            }

            expectedSequenceLength ??= sequence.InputTokenIds.Length;
            if (sequence.InputTokenIds.Length != expectedSequenceLength.Value)
            {
                throw new ArgumentException(
                    "All sequences in a batch stream must have the same sequence length.",
                    nameof(sequences));
            }

            pending.Add(sequence);
            if (pending.Count == batchSize)
            {
                yield return CreateBatch(pending);
                pending.Clear();
            }
        }

        if (pending.Count > 0 && !dropLastBatch)
            yield return CreateBatch(pending);
    }

    private static TrainingBatch CreateBatch(IReadOnlyList<TrainingSequence> sequences)
    {
        return new TrainingBatch(
            sequences.Select(sequence => sequence.InputTokenIds).ToArray(),
            sequences.Select(sequence => sequence.TargetTokenIds).ToArray());
    }
}
