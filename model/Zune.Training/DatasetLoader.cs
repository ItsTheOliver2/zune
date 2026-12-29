using System.Text.Json;
using Zune.Tokenizer;

namespace Zune.Training;

/// <summary>
/// Streams local text and JSON Lines datasets into tokenized training documents.
/// Supported formats:
/// - .txt: each non-empty line is one document.
/// - .jsonl: objects with a "text" or "content" string, or "question" and "answer" strings.
/// </summary>
public sealed class DatasetLoader
{
    private readonly ByteTokenizer tokenizer;

    public DatasetLoader(ByteTokenizer tokenizer)
    {
        ArgumentNullException.ThrowIfNull(tokenizer);
        this.tokenizer = tokenizer;
    }

    /// <summary>
    /// Loads supported files recursively in ordinal path order. Files are read one line
    /// at a time, so the complete dataset is never held in memory.
    /// </summary>
    public IEnumerable<TrainingDocument> LoadDirectory(
        string directoryPath,
        CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(directoryPath);
        if (!Directory.Exists(directoryPath))
            throw new DirectoryNotFoundException($"Dataset directory was not found: {directoryPath}");

        var files = Directory.EnumerateFiles(directoryPath, "*", SearchOption.AllDirectories)
            .Where(IsSupportedFile)
            .OrderBy(path => path, StringComparer.Ordinal);

        foreach (string filePath in files)
        {
            cancellationToken.ThrowIfCancellationRequested();

            string extension = Path.GetExtension(filePath);
            using var reader = new StreamReader(filePath);
            long lineNumber = 0;

            while (reader.ReadLine() is { } line)
            {
                lineNumber++;
                cancellationToken.ThrowIfCancellationRequested();

                if (string.IsNullOrWhiteSpace(line))
                    continue;

                string? text = extension.Equals(".txt", StringComparison.OrdinalIgnoreCase)
                    ? line.Trim()
                    : ReadJsonLine(line, filePath, lineNumber);

                if (string.IsNullOrWhiteSpace(text))
                    continue;

                yield return new TrainingDocument(
                    filePath,
                    lineNumber,
                    text,
                    tokenizer.Encode(text, addBos: true, addEos: true));
            }
        }
    }

    private static bool IsSupportedFile(string path)
    {
        string extension = Path.GetExtension(path);
        return extension.Equals(".txt", StringComparison.OrdinalIgnoreCase)
            || extension.Equals(".jsonl", StringComparison.OrdinalIgnoreCase);
    }

    private static string ReadJsonLine(string line, string filePath, long lineNumber)
    {
        try
        {
            using JsonDocument document = JsonDocument.Parse(line);
            JsonElement root = document.RootElement;

            if (root.ValueKind != JsonValueKind.Object)
                throw new InvalidDataException("Each JSONL record must be a JSON object.");

            string? text = GetString(root, "text") ?? GetString(root, "content");
            if (!string.IsNullOrWhiteSpace(text))
                return text;

            string? question = GetString(root, "question");
            string? answer = GetString(root, "answer");

            if (!string.IsNullOrWhiteSpace(question) && !string.IsNullOrWhiteSpace(answer))
                return $"Question: {question.Trim()}\nAnswer: {answer.Trim()}";

            throw new InvalidDataException(
                "JSONL records must contain a non-empty 'text' or 'content' field, " +
                "or both 'question' and 'answer' fields.");
        }
        catch (JsonException exception)
        {
            throw new InvalidDataException(
                $"Invalid JSON in '{filePath}' at line {lineNumber}.", exception);
        }
        catch (InvalidDataException exception)
        {
            throw new InvalidDataException(
                $"Unsupported record in '{filePath}' at line {lineNumber}: {exception.Message}",
                exception);
        }
    }

    private static string? GetString(JsonElement element, string propertyName)
    {
        if (!element.TryGetProperty(propertyName, out JsonElement value))
            return null;

        return value.ValueKind == JsonValueKind.String ? value.GetString() : null;
    }
}
