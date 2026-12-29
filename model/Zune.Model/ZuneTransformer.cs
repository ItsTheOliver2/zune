using TorchSharp;
using static TorchSharp.torch;
using TorchSharp.Modules;
using static TorchSharp.torch.nn;

namespace Zune.Model;

/// <summary>
/// A decoder-only Transformer language model.
/// Input token IDs: [batch, sequence]. Output logits: [batch, sequence, vocabulary].
/// </summary>
public sealed class ZuneTransformer : Module<Tensor, Tensor>
{
    private readonly TokenPositionEmbedding embeddings;
    private readonly ModuleList<Module<Tensor, Tensor>> blocks = new();
    private readonly Module<Tensor, Tensor> finalNorm;
    private readonly Module<Tensor, Tensor> languageHead;
    private readonly int maximumSequenceLength;

    public ZuneTransformer(ModelConfig config) : base(nameof(ZuneTransformer))
    {
        ArgumentNullException.ThrowIfNull(config);
        config.Validate();

        maximumSequenceLength = config.MaximumSequenceLength;
        embeddings = new TokenPositionEmbedding(config);

        for (int i = 0; i < config.LayerCount; i++)
            blocks.append(new TransformerBlock(config));

        finalNorm = LayerNorm(new long[] { config.EmbeddingDimension });
        languageHead = Linear(config.EmbeddingDimension, config.VocabularySize);
        RegisterComponents();
    }

    public override Tensor forward(Tensor tokenIds)
    {
        ArgumentNullException.ThrowIfNull(tokenIds);
        if (tokenIds.dim() != 2)
            throw new ArgumentException("Token IDs must have shape [batch, sequence].", nameof(tokenIds));

        long sequenceLength = tokenIds.shape[1];
        if (sequenceLength == 0 || sequenceLength > maximumSequenceLength)
            throw new ArgumentOutOfRangeException(nameof(tokenIds),
                $"Sequence length must be between 1 and {maximumSequenceLength}.");

        Tensor hidden = embeddings.forward(tokenIds);
        try
        {
            for (int i = 0; i < blocks.Count; i++)
            {
                var next = blocks[i].forward(hidden);
                hidden.Dispose();
                hidden = next;
            }

            using var normalized = finalNorm.forward(hidden);
            return languageHead.forward(normalized);
        }
        finally
        {
            hidden.Dispose();
        }
    }
}
