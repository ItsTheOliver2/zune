using Zune.Training;
using Xunit;

namespace Zune.Training.Tests;

public sealed class BatcherTests
{
    [Fact]
    public void GroupsSequencesAndKeepsFinalPartialBatchByDefault()
    {
        TrainingSequence[] sequences =
        {
            Sequence(1, 2),
            Sequence(3, 4),
            Sequence(5, 6),
            Sequence(7, 8),
            Sequence(9, 10)
        };

        TrainingBatch[] batches = Batcher.CreateBatches(sequences, batchSize: 2).ToArray();

        Assert.Equal(3, batches.Length);
        Assert.Equal(new[] { 2, 2, 1 }, batches.Select(batch => batch.BatchSize));
        Assert.Equal(2, batches[0].SequenceLength);
        Assert.Equal(new[] { 1, 2 }, batches[0].InputTokenIds[0]);
        Assert.Equal(new[] { 2, 3 }, batches[0].TargetTokenIds[0]);
        Assert.Equal(new[] { 9, 10 }, batches[2].InputTokenIds[0]);
    }

    [Fact]
    public void CanDropFinalPartialBatch()
    {
        TrainingSequence[] sequences =
        {
            Sequence(1, 2),
            Sequence(3, 4),
            Sequence(5, 6)
        };

        TrainingBatch[] batches = Batcher.CreateBatches(
            sequences,
            batchSize: 2,
            dropLastBatch: true).ToArray();

        TrainingBatch batch = Assert.Single(batches);
        Assert.Equal(2, batch.BatchSize);
    }

    [Fact]
    public void YieldsNoBatchesForEmptyInput()
    {
        Assert.Empty(Batcher.CreateBatches(Array.Empty<TrainingSequence>(), batchSize: 4));
    }

    [Fact]
    public void RejectsNonPositiveBatchSize()
    {
        Assert.Throws<ArgumentOutOfRangeException>(
            () => Batcher.CreateBatches(Array.Empty<TrainingSequence>(), 0).ToArray());
    }

    [Fact]
    public void RejectsSequencesWithDifferentLengths()
    {
        TrainingSequence[] sequences =
        {
            Sequence(1, 2),
            Sequence(3, 4, 5)
        };

        Assert.Throws<ArgumentException>(
            () => Batcher.CreateBatches(sequences, batchSize: 2).ToArray());
    }

    [Fact]
    public void RejectsMismatchedInputAndTargetLengths()
    {
        TrainingSequence[] sequences =
        {
            new(new[] { 1, 2 }, new[] { 2 })
        };

        Assert.Throws<ArgumentException>(
            () => Batcher.CreateBatches(sequences, batchSize: 1).ToArray());
    }

    private static TrainingSequence Sequence(params int[] inputTokenIds) =>
        new(inputTokenIds, inputTokenIds.Select(tokenId => tokenId + 1).ToArray());
}
