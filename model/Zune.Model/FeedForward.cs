using TorchSharp;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

namespace Zune.Model;

/// <summary>The position-wise feed-forward network used by a Transformer block.</summary>
public sealed class FeedForward : Module<Tensor, Tensor>
{
    private readonly Module<Tensor, Tensor> expand;
    private readonly Module<Tensor, Tensor> activation;
    private readonly Module<Tensor, Tensor> contract;

    public FeedForward(ModelConfig config) : base(nameof(FeedForward))
    {
        ArgumentNullException.ThrowIfNull(config);
        config.Validate();

        int hiddenDimension = checked(config.EmbeddingDimension * config.FeedForwardMultiplier);
        expand = Linear(config.EmbeddingDimension, hiddenDimension);
        activation = ReLU();
        contract = Linear(hiddenDimension, config.EmbeddingDimension);
        RegisterComponents();
    }

    public override Tensor forward(Tensor input)
    {
        using var expanded = expand.forward(input);
        using var activated = activation.forward(expanded);
        return contract.forward(activated);
    }
}
