namespace Zune.Training;

/// <summary>
/// Packs a stream of document tokens into fixed-length, next-token prediction sequences.
/// Documents are concatenated in input order. Their BOS/EOS tokens remain in the stream,
/// providing explicit boundaries between documents.
/// </summary>
public static class SequencePacker
{
    /// <summary>
    /// Produces windows of sequenceLength + 1 tokens. The first sequenceLength tokens
    /// become inputs and the following sequenceLength tokens become targets. Windows
    /// overlap by one token so every target is the next token after its corresponding input.
    /// Any final remainder too short to form a complete window is discarded.
    /// </summary>
    public static IEnumerable<TrainingSequence> Pack(
        IEnumerable<TrainingDocument> documents,
        int sequenceLength)
    {
        ArgumentNullException.ThrowIfNull(documents);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(sequenceLength);

        var pendingTokens = new Queue<int>();
        int windowLength = checked(sequenceLength + 1);

        foreach (TrainingDocument document in documents)
        {
            ArgumentNullException.ThrowIfNull(document);
            ArgumentNullException.ThrowIfNull(document.TokenIds);

            foreach (int tokenId in document.TokenIds)
                pendingTokens.Enqueue(tokenId);

            while (pendingTokens.Count >= windowLength)
            {
                int[] window = pendingTokens.Take(windowLength).ToArray();
                var inputs = new int[sequenceLength];
                var targets = new int[sequenceLength];

                Array.Copy(window, 0, inputs, 0, sequenceLength);
                Array.Copy(window, 1, targets, 0, sequenceLength);

                yield return new TrainingSequence(inputs, targets);

                // Keep the final token as the first input of the next window.
                for (int i = 0; i < sequenceLength; i++)
                    pendingTokens.Dequeue();
            }
        }
    }
}
