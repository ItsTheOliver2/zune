using TorchSharp;
using Zune.Model;
using Xunit;
using static TorchSharp.torch;

namespace Zune.Model.Tests;

public sealed class TokenPositionEmbeddingTests
{
    [Fact]
    public void ProducesBatchSequenceEmbeddingShape()
    {
        var config = new ModelConfig { VocabularySize = 259, EmbeddingDimension = 32, MaximumSequenceLength = 16 };
        using var model = new TokenPositionEmbedding(config);
        using var tokenIds = tensor(new long[] { 3, 4, 5, 6, 7, 8 }).reshape(2, 3);
        using var output = model.forward(tokenIds);
        Assert.Equal(new long[] { 2, 3, 32 }, output.shape);
    }

    [Fact]
    public void RejectsSequencesLongerThanConfiguredMaximum()
    {
        var config = new ModelConfig { VocabularySize = 259, EmbeddingDimension = 16, MaximumSequenceLength = 2 };
        using var model = new TokenPositionEmbedding(config);
        using var tokenIds = tensor(new long[] { 3, 4, 5 }).reshape(1, 3);
        Assert.Throws<ArgumentOutOfRangeException>(() => model.forward(tokenIds));
    }

    [Fact]
    public void RejectsNonMatrixTokenInput()
    {
        using var model = new TokenPositionEmbedding(new ModelConfig());
        using var tokenIds = tensor(new long[] { 3, 4, 5 });
        Assert.Throws<ArgumentException>(() => model.forward(tokenIds));
    }

    [Fact]
    public void RejectsInvalidConfiguration()
    {
        var config = new ModelConfig { EmbeddingDimension = 0 };
        Assert.Throws<ArgumentOutOfRangeException>(() => config.Validate());
    }
}
