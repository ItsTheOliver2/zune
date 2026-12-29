using Zune.Training;
using Xunit;

namespace Zune.Training.Tests;

public sealed class SequencePackingTests
{
    [Fact]
    public void PacksShiftedInputAndTargetWindows()
    {
        TrainingDocument document = Document(1, 2, 3, 4, 5, 6, 7);

        TrainingSequence[] sequences = SequencePacker.Pack(new[] { document }, 3).ToArray();

        Assert.Equal(2, sequences.Length);
        Assert.Equal(new[] { 1, 2, 3 }, sequences[0].InputTokenIds);
        Assert.Equal(new[] { 2, 3, 4 }, sequences[0].TargetTokenIds);
        Assert.Equal(new[] { 4, 5, 6 }, sequences[1].InputTokenIds);
        Assert.Equal(new[] { 5, 6, 7 }, sequences[1].TargetTokenIds);
    }

    [Fact]
    public void PacksAcrossDocumentBoundaries()
    {
        TrainingDocument[] documents =
        {
            Document(1, 2, 3),
            Document(4, 5, 6, 7)
        };

        TrainingSequence[] sequences = SequencePacker.Pack(documents, 3).ToArray();

        Assert.Equal(2, sequences.Length);
        Assert.Equal(new[] { 1, 2, 3 }, sequences[0].InputTokenIds);
        Assert.Equal(new[] { 2, 3, 4 }, sequences[0].TargetTokenIds);
        Assert.Equal(new[] { 4, 5, 6 }, sequences[1].InputTokenIds);
        Assert.Equal(new[] { 5, 6, 7 }, sequences[1].TargetTokenIds);
    }

    [Fact]
    public void DropsIncompleteTrailingWindow()
    {
        TrainingSequence[] sequences = SequencePacker.Pack(
            new[] { Document(1, 2, 3, 4) },
            sequenceLength: 3).ToArray();

        Assert.Single(sequences);
        Assert.Equal(new[] { 1, 2, 3 }, sequences[0].InputTokenIds);
        Assert.Equal(new[] { 2, 3, 4 }, sequences[0].TargetTokenIds);
    }

    [Fact]
    public void ReturnsNoSequencesWhenThereAreNotEnoughTokens()
    {
        Assert.Empty(SequencePacker.Pack(
            new[] { Document(1, 2, 3) },
            sequenceLength: 3));
    }

    [Fact]
    public void RejectsNonPositiveSequenceLength()
    {
        Assert.Throws<ArgumentOutOfRangeException>(
            () => SequencePacker.Pack(Array.Empty<TrainingDocument>(), 0).ToArray());
    }

    private static TrainingDocument Document(params int[] tokenIds) =>
        new("test.txt", 1, "test", tokenIds);
}
