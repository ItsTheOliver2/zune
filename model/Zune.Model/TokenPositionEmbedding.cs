using TorchSharp;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

namespace Zune.Model;

/// <summary>
/// Converts token IDs into vectors and adds learned positional embeddings.
/// Input: [batch, sequence]. Output: [batch, sequence, embedding dimension].
/// </summary>
public sealed class TokenPositionEmbedding : Module<Tensor, Tensor>
{
    private readonly Module<Tensor, Tensor> tokenEmbedding;
    private readonly Module<Tensor, Tensor> positionEmbedding;
    private readonly int maximumSequenceLength;

    public TokenPositionEmbedding(ModelConfig config) : base(nameof(TokenPositionEmbedding))
    {
        ArgumentNullException.ThrowIfNull(config);
        config.Validate();

        maximumSequenceLength = config.MaximumSequenceLength;
        tokenEmbedding = Embedding(config.VocabularySize, config.EmbeddingDimension);
        positionEmbedding = Embedding(config.MaximumSequenceLength, config.EmbeddingDimension);
        RegisterComponents();
    }

    public override Tensor forward(Tensor tokenIds)
    {
        ArgumentNullException.ThrowIfNull(tokenIds);
        if (tokenIds.dim() != 2)
            throw new ArgumentException("Token IDs must have shape [batch, sequence].", nameof(tokenIds));
        if (tokenIds.dtype != ScalarType.Int64)
            throw new ArgumentException("Token IDs must use Int64 values.", nameof(tokenIds));

        var sequenceLength = checked((int)tokenIds.shape[1]);
        if (sequenceLength == 0)
            throw new ArgumentException("Token sequences cannot be empty.", nameof(tokenIds));
        if (sequenceLength > maximumSequenceLength)
            throw new ArgumentOutOfRangeException(nameof(tokenIds),
                $"Sequence length {sequenceLength} exceeds the configured maximum of {maximumSequenceLength}.");

        using var positions = arange(sequenceLength, dtype: ScalarType.Int64, device: tokenIds.device).unsqueeze(0);
        using var tokenVectors = tokenEmbedding.forward(tokenIds);
        using var positionVectors = positionEmbedding.forward(positions);
        return tokenVectors + positionVectors;
    }
}
