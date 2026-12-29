using TorchSharp;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

namespace Zune.Model;

/// <summary>A pre-normalized causal Transformer decoder block.</summary>
public sealed class TransformerBlock : Module<Tensor, Tensor>
{
    private readonly Module<Tensor, Tensor> attentionNorm;
    private readonly CausalSelfAttention attention;
    private readonly Module<Tensor, Tensor> feedForwardNorm;
    private readonly FeedForward feedForward;

    public TransformerBlock(ModelConfig config) : base(nameof(TransformerBlock))
    {
        ArgumentNullException.ThrowIfNull(config);
        config.Validate();

        attentionNorm = LayerNorm(new long[] { config.EmbeddingDimension });
        attention = new CausalSelfAttention(config);
        feedForwardNorm = LayerNorm(new long[] { config.EmbeddingDimension });
        feedForward = new FeedForward(config);
        RegisterComponents();
    }

    public override Tensor forward(Tensor input)
    {
        using var normalizedForAttention = attentionNorm.forward(input);
        using var attentionOutput = attention.forward(normalizedForAttention);
        using var attentionResidual = input + attentionOutput;

        using var normalizedForFeedForward = feedForwardNorm.forward(attentionResidual);
        using var feedForwardOutput = feedForward.forward(normalizedForFeedForward);
        return attentionResidual + feedForwardOutput;
    }
}
