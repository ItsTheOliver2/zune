using Xunit;
using Zune.Cli;

namespace Zune.Cli.Tests;

public sealed class TokenSamplerTests
{
    [Fact]
    public void ZeroTemperatureReturnsHighestLogit()
    {
        int selected = TokenSampler.Sample([0.1f, 3.5f, -2.0f], temperature: 0);

        Assert.Equal(1, selected);
    }

    [Fact]
    public void TopKOneAlwaysSelectsHighestLogit()
    {
        int selected = TokenSampler.Sample(
            [0.1f, 3.5f, 2.0f, -2.0f],
            temperature: 1,
            topK: 1,
            random: new Random(42));

        Assert.Equal(1, selected);
    }

    [Fact]
    public void SeedMakesSamplingRepeatable()
    {
        float[] logits = [0.1f, 1.2f, 2.3f, 0.7f];

        int first = TokenSampler.Sample(logits, 0.8, topK: 0, random: new Random(123));
        int second = TokenSampler.Sample(logits, 0.8, topK: 0, random: new Random(123));

        Assert.Equal(first, second);
    }

    [Fact]
    public void RejectsNegativeTemperature()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            TokenSampler.Sample([1f, 2f], temperature: -0.1));
    }

    [Fact]
    public void RejectsNegativeTopK()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            TokenSampler.Sample([1f, 2f], temperature: 1, topK: -1));
    }

    [Fact]
    public void RejectsNonFiniteLogits()
    {
        Assert.Throws<ArgumentException>(() =>
            TokenSampler.Sample([1f, float.NaN], temperature: 1));
    }
}
