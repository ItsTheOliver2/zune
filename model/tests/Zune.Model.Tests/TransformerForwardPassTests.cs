using TorchSharp;
using Zune.Model;
using Xunit;
using static TorchSharp.torch;

namespace Zune.Model.Tests;

public sealed class TransformerForwardPassTests
{
    private static ModelConfig SmallConfig() => new()
    {
        VocabularySize = 259,
        EmbeddingDimension = 16,
        AttentionHeadCount = 4,
        LayerCount = 2,
        FeedForwardMultiplier = 2,
        MaximumSequenceLength = 8
    };

    [Fact]
    public void ProducesBatchSequenceVocabularyLogits()
    {
        using var model = new ZuneTransformer(SmallConfig());
        using var tokens = tensor(new long[] { 1, 10, 11, 12, 1, 20, 21, 22 }).reshape(2, 4);

        using var logits = model.forward(tokens);

        Assert.Equal(new long[] { 2, 4, 259 }, logits.shape);
    }

    [Fact]
    public void RejectsSequenceLongerThanConfiguredMaximum()
    {
        using var model = new ZuneTransformer(SmallConfig());
        using var tokens = tensor(new long[] { 1, 2, 3, 4, 5, 6, 7, 8, 9 }).reshape(1, 9);

        Assert.Throws<ArgumentOutOfRangeException>(() => model.forward(tokens));
    }

    [Fact]
    public void RejectsEmbeddingDimensionNotDivisibleByHeadCount()
    {
        var config = SmallConfig() with { EmbeddingDimension = 15, AttentionHeadCount = 4 };

        Assert.Throws<ArgumentException>(() => new ZuneTransformer(config));
    }

    [Fact]
    public void AttentionReturnsExpectedShape()
    {
        using var attention = new CausalSelfAttention(SmallConfig());
        using var input = randn(2, 5, 16);

        using var output = attention.forward(input);

        Assert.Equal(new long[] { 2, 5, 16 }, output.shape);
    }
}
