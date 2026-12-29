using TorchSharp;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

namespace Zune.Model;

/// <summary>
/// Multi-head self-attention with a causal mask. A position can only attend
/// to itself and earlier positions.
/// </summary>
public sealed class CausalSelfAttention : Module<Tensor, Tensor>
{
    private readonly Module<Tensor, Tensor> query;
    private readonly Module<Tensor, Tensor> key;
    private readonly Module<Tensor, Tensor> value;
    private readonly Module<Tensor, Tensor> output;
    private readonly int headCount;
    private readonly int headDimension;
    private readonly int embeddingDimension;

    public CausalSelfAttention(ModelConfig config) : base(nameof(CausalSelfAttention))
    {
        ArgumentNullException.ThrowIfNull(config);
        config.Validate();

        headCount = config.AttentionHeadCount;
        embeddingDimension = config.EmbeddingDimension;
        headDimension = embeddingDimension / headCount;

        query = Linear(embeddingDimension, embeddingDimension);
        key = Linear(embeddingDimension, embeddingDimension);
        value = Linear(embeddingDimension, embeddingDimension);
        output = Linear(embeddingDimension, embeddingDimension);
        RegisterComponents();
    }

    public override Tensor forward(Tensor input)
    {
        ArgumentNullException.ThrowIfNull(input);
        if (input.dim() != 3 || input.shape[2] != embeddingDimension)
            throw new ArgumentException(
                $"Attention input must have shape [batch, sequence, {embeddingDimension}].",
                nameof(input));

        long batch = input.shape[0];
        long sequence = input.shape[1];

        using var qProjected = query.forward(input);
        using var kProjected = key.forward(input);
        using var vProjected = value.forward(input);

        using var q = qProjected.view(batch, sequence, headCount, headDimension).transpose(1, 2);
        using var k = kProjected.view(batch, sequence, headCount, headDimension).transpose(1, 2);
        using var v = vProjected.view(batch, sequence, headCount, headDimension).transpose(1, 2);

        using var scores = matmul(q, k.transpose(-2, -1)) / Math.Sqrt(headDimension);
        using var upperTriangle = triu(
            ones(sequence, sequence, device: input.device),
            diagonal: 1);
        using var causalMask = upperTriangle.to_type(ScalarType.Bool).unsqueeze(0).unsqueeze(0);
        using var maskedScores = scores.masked_fill(causalMask, double.NegativeInfinity);
        using var weights = maskedScores.softmax(-1);
        using var attended = matmul(weights, v);
        using var merged = attended.transpose(1, 2).contiguous()
            .view(batch, sequence, embeddingDimension);

        return output.forward(merged);
    }
}
