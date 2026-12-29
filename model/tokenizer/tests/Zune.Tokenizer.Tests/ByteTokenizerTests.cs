using Xunit;
using Zune.Tokenizer;

namespace Zune.Tokenizer.Tests;

public sealed class ByteTokenizerTests
{
    private readonly ByteTokenizer _tokenizer = new();

    [Fact]
    public void EncodesAndDecodesAscii()
    {
        const string input = "Hello, Zune!";

        int[] tokens = _tokenizer.Encode(input);

        Assert.Equal(input, _tokenizer.Decode(tokens));
        Assert.All(tokens, token => Assert.InRange(token, 3, 258));
    }

    [Fact]
    public void EncodesAndDecodesUnicode()
    {
        const string input = "Hello, 世界! 👋 Привет.";

        Assert.Equal(input, _tokenizer.Decode(_tokenizer.Encode(input)));
    }

    [Fact]
    public void AddsOptionalBoundaryTokens()
    {
        int[] tokens = _tokenizer.Encode("A", addBos: true, addEos: true);

        Assert.Equal(new[] { 1, 68, 2 }, tokens);
        Assert.Equal("A", _tokenizer.Decode(tokens));
    }

    [Fact]
    public void EmptyTextProducesNoTokensUnlessBoundariesAreRequested()
    {
        Assert.Empty(_tokenizer.Encode(string.Empty));
        Assert.Equal(new[] { 1, 2 }, _tokenizer.Encode(string.Empty, addBos: true, addEos: true));
    }

    [Fact]
    public void CanRenderSpecialTokens()
    {
        int[] tokens = { 1, 68, 2, 0 };

        Assert.Equal("<bos>A<eos><pad>", _tokenizer.Decode(tokens, skipSpecialTokens: false));
        Assert.Equal("A", _tokenizer.Decode(tokens));
    }

    [Fact]
    public void RejectsOutOfRangeTokenIds()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => _tokenizer.Decode(new[] { 259 }));
        Assert.Throws<ArgumentOutOfRangeException>(() => _tokenizer.Decode(new[] { -1 }));
    }

    [Fact]
    public void RejectsNullInput()
    {
        Assert.Throws<ArgumentNullException>(() => _tokenizer.Encode(null!));
        Assert.Throws<ArgumentNullException>(() => _tokenizer.Decode(null!));
    }

    [Fact]
    public void VocabularyHasExpectedSize()
    {
        Assert.Equal(259, ByteTokenizer.VocabularySize);
    }
}
