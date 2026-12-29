namespace Zune.Model;

/// <summary>Configuration for the initial decoder-only Transformer model.</summary>
public sealed record ModelConfig
{
    public int VocabularySize { get; init; } = 259;
    public int EmbeddingDimension { get; init; } = 128;
    public int MaximumSequenceLength { get; init; } = 512;

    public void Validate()
    {
        if (VocabularySize <= 0)
            throw new ArgumentOutOfRangeException(nameof(VocabularySize), "Vocabulary size must be positive.");
        if (EmbeddingDimension <= 0)
            throw new ArgumentOutOfRangeException(nameof(EmbeddingDimension), "Embedding dimension must be positive.");
        if (MaximumSequenceLength <= 0)
            throw new ArgumentOutOfRangeException(nameof(MaximumSequenceLength), "Maximum sequence length must be positive.");
    }
}
