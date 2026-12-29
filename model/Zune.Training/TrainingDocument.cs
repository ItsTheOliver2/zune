namespace Zune.Training;

/// <summary>A text record and its byte-tokenized representation from a local dataset.</summary>
/// <param name="SourcePath">Path of the source file.</param>
/// <param name="LineNumber">One-based line number in the source file.</param>
/// <param name="Text">The text used as a language-model training example.</param>
/// <param name="TokenIds">UTF-8 byte tokens, including BOS and EOS boundary tokens.</param>
public sealed record TrainingDocument(
    string SourcePath,
    long LineNumber,
    string Text,
    int[] TokenIds);
