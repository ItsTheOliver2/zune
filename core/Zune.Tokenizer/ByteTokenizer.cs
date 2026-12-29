using System.Text;

namespace Zune.Tokenizer;

/// <summary>
/// Reversible UTF-8 byte tokenizer. IDs 0-2 are reserved; byte values occupy 3-258.
/// </summary>
public sealed class ByteTokenizer
{
    public const int PadTokenId = 0;
    public const int BosTokenId = 1;
    public const int EosTokenId = 2;
    public const int ByteTokenOffset = 3;
    public const int VocabularySize = 259;

    private static readonly UTF8Encoding StrictUtf8 = new(false, true);

    public int[] Encode(string text, bool addBos = false, bool addEos = false)
    {
        ArgumentNullException.ThrowIfNull(text);

        var bytes = Encoding.UTF8.GetBytes(text);
        var tokens = new int[bytes.Length + (addBos ? 1 : 0) + (addEos ? 1 : 0)];
        var offset = 0;

        if (addBos)
        {
            tokens[offset++] = BosTokenId;
        }

        foreach (var value in bytes)
        {
            tokens[offset++] = value + ByteTokenOffset;
        }

        if (addEos)
        {
            tokens[offset] = EosTokenId;
        }

        return tokens;
    }

    public string Decode(IEnumerable<int> tokens, bool skipSpecialTokens = true)
    {
        ArgumentNullException.ThrowIfNull(tokens);

        var bytes = new List<byte>();
        foreach (var token in tokens)
        {
            if (token >= ByteTokenOffset && token < VocabularySize)
            {
                bytes.Add((byte)(token - ByteTokenOffset));
                continue;
            }

            if (token >= 0 && token < ByteTokenOffset && skipSpecialTokens)
            {
                continue;
            }

            throw new ArgumentOutOfRangeException(
                nameof(tokens), token, $"Token ID must be between 0 and {VocabularySize - 1}.");
        }

        return StrictUtf8.GetString(bytes.ToArray());
    }
}
