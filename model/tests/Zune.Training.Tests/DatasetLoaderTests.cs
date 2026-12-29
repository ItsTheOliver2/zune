using Zune.Tokenizer;
using Zune.Training;
using Xunit;

namespace Zune.Training.Tests;

public sealed class DatasetLoaderTests
{
    private readonly ByteTokenizer tokenizer = new();

    [Fact]
    public void LoadsNonEmptyTextLinesAsSeparateDocuments()
    {
        using var directory = new TemporaryDirectory();
        File.WriteAllText(
            Path.Combine(directory.Path, "wiki.txt"),
            "First article line\n\nSecond article line\n");

        TrainingDocument[] documents = new DatasetLoader(tokenizer)
            .LoadDirectory(directory.Path)
            .ToArray();

        Assert.Equal(2, documents.Length);
        Assert.Equal("First article line", documents[0].Text);
        Assert.Equal("Second article line", documents[1].Text);
        Assert.Equal(1, documents[0].LineNumber);
        Assert.Equal(3, documents[1].LineNumber);
        Assert.Equal(ByteTokenizer.BosTokenId, documents[0].TokenIds[0]);
        Assert.Equal(ByteTokenizer.EosTokenId, documents[0].TokenIds[^1]);
        Assert.Equal(documents[0].Text, tokenizer.Decode(documents[0].TokenIds));
    }

    [Fact]
    public void ConvertsGsm8kQuestionAndAnswerIntoOneExample()
    {
        using var directory = new TemporaryDirectory();
        File.WriteAllText(
            Path.Combine(directory.Path, "train.jsonl"),
            """{"question":"What is 2 + 2?","answer":"2 + 2 = 4. #### 4"}""" + "\n");

        TrainingDocument document = Assert.Single(
            new DatasetLoader(tokenizer).LoadDirectory(directory.Path));

        Assert.Equal(
            "Question: What is 2 + 2?\nAnswer: 2 + 2 = 4. #### 4",
            document.Text);
        Assert.Equal(document.Text, tokenizer.Decode(document.TokenIds));
    }

    [Fact]
    public void ReadsTextFieldFromJsonLines()
    {
        using var directory = new TemporaryDirectory();
        File.WriteAllText(
            Path.Combine(directory.Path, "records.jsonl"),
            """{"text":"A plain text record."}""" + "\n");

        TrainingDocument document = Assert.Single(
            new DatasetLoader(tokenizer).LoadDirectory(directory.Path));

        Assert.Equal("A plain text record.", document.Text);
    }

    [Fact]
    public void LoadsSupportedFilesRecursivelyInStablePathOrder()
    {
        using var directory = new TemporaryDirectory();
        Directory.CreateDirectory(Path.Combine(directory.Path, "b"));
        Directory.CreateDirectory(Path.Combine(directory.Path, "a"));
        File.WriteAllText(Path.Combine(directory.Path, "b", "second.txt"), "second\n");
        File.WriteAllText(Path.Combine(directory.Path, "a", "first.txt"), "first\n");
        File.WriteAllText(Path.Combine(directory.Path, "ignored.csv"), "not loaded\n");

        TrainingDocument[] documents = new DatasetLoader(tokenizer)
            .LoadDirectory(directory.Path)
            .ToArray();

        Assert.Equal(new[] { "first", "second" }, documents.Select(item => item.Text));
    }

    [Fact]
    public void ReportsMalformedJsonWithFileAndLineNumber()
    {
        using var directory = new TemporaryDirectory();
        string filePath = Path.Combine(directory.Path, "broken.jsonl");
        File.WriteAllText(filePath, "{not json}\n");

        InvalidDataException exception = Assert.Throws<InvalidDataException>(
            () => new DatasetLoader(tokenizer).LoadDirectory(directory.Path).ToArray());

        Assert.Contains("broken.jsonl", exception.Message);
        Assert.Contains("line 1", exception.Message);
    }

    [Fact]
    public void RejectsMissingDatasetDirectory()
    {
        using var directory = new TemporaryDirectory();
        string missingPath = Path.Combine(directory.Path, "missing");

        Assert.Throws<DirectoryNotFoundException>(
            () => new DatasetLoader(tokenizer).LoadDirectory(missingPath).ToArray());
    }

    private sealed class TemporaryDirectory : IDisposable
    {
        public string Path { get; } = System.IO.Path.Combine(
            System.IO.Path.GetTempPath(),
            $"zune-dataset-tests-{Guid.NewGuid():N}");

        public TemporaryDirectory() => Directory.CreateDirectory(Path);

        public void Dispose()
        {
            if (Directory.Exists(Path))
                Directory.Delete(Path, recursive: true);
        }
    }
}
