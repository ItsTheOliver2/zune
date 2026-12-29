namespace Zune.Model;

/// <summary>Configuration for the initial decoder-only Transformer model.</summary>
public sealed record ModelConfig
{
    public int VocabularySize { get; init; } = 259;
    public int EmbeddingDimension { get; init; } = 128;
    public int MaximumSequenceLength { get; init; } = 512;
    public int AttentionHeadCount { get; init; } = 4;
    public int LayerCount { get; init; } = 2;
    public int FeedForwardMultiplier { get; init; } = 4;

    public void Validate()
    {
        if (VocabularySize <= 0)
            throw new ArgumentOutOfRangeException(nameof(VocabularySize), "Vocabulary size must be positive.");
        if (EmbeddingDimension <= 0)
            throw new ArgumentOutOfRangeException(nameof(EmbeddingDimension), "Embedding dimension must be positive.");
        if (MaximumSequenceLength <= 0)
            throw new ArgumentOutOfRangeException(nameof(MaximumSequenceLength), "Maximum sequence length must be positive.");
        if (AttentionHeadCount <= 0)
            throw new ArgumentOutOfRangeException(nameof(AttentionHeadCount), "Attention head count must be positive.");
        if (EmbeddingDimension % AttentionHeadCount != 0)
            throw new ArgumentException("Embedding dimension must be divisible by the attention head count.");
        if (LayerCount <= 0)
            throw new ArgumentOutOfRangeException(nameof(LayerCount), "Layer count must be positive.");
        if (FeedForwardMultiplier <= 0)
            throw new ArgumentOutOfRangeException(nameof(FeedForwardMultiplier), "Feed-forward multiplier must be positive.");
    }
}
