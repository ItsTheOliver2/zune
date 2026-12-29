using System.Text;

namespace Zune.Tokenizer;

/// <summary>
/// A simple UTF-8 byte-level tokenizer for the first Zune model experiments.
/// Each UTF-8 byte maps to one token, giving a fixed vocabulary of 259 tokens.
/// </summary>
public sealed class ByteTokenizer
{
    public const int PadTokenId = 0;
    public const int BosTokenId = 1;
    public const int EosTokenId = 2;
    public const int FirstByteTokenId = 3;
    public const int VocabularySize = FirstByteTokenId + byte.MaxValue + 1;

    private static readonly UTF8Encoding Utf8 = new(
        encoderShouldEmitUTF8Identifier: false,
        throwOnInvalidBytes: false);

    /// <summary>Encodes text as UTF-8 byte tokens, optionally adding boundary tokens.</summary>
    public int[] Encode(string text, bool addBos = false, bool addEos = false)
    {
        ArgumentNullException.ThrowIfNull(text);

        byte[] bytes = Utf8.GetBytes(text);
        int offset = addBos ? 1 : 0;
        int[] tokens = new int[bytes.Length + offset + (addEos ? 1 : 0)];

        if (addBos)
            tokens[0] = BosTokenId;

        for (int i = 0; i < bytes.Length; i++)
            tokens[offset + i] = bytes[i] + FirstByteTokenId;

        if (addEos)
            tokens[^1] = EosTokenId;

        return tokens;
    }

    /// <summary>Decodes byte tokens back to text.</summary>
    /// <param name="tokenIds">Token IDs to decode.</param>
    /// <param name="skipSpecialTokens">If true, PAD/BOS/EOS tokens are omitted.</param>
    public string Decode(IEnumerable<int> tokenIds, bool skipSpecialTokens = true)
    {
        ArgumentNullException.ThrowIfNull(tokenIds);

        var result = new StringBuilder();
        var byteBuffer = new List<byte>();

        void FlushBytes()
        {
            if (byteBuffer.Count == 0)
                return;

            result.Append(Utf8.GetString(byteBuffer.ToArray()));
            byteBuffer.Clear();
        }

        foreach (int tokenId in tokenIds)
        {
            if (tokenId >= FirstByteTokenId && tokenId < VocabularySize)
            {
                byteBuffer.Add((byte)(tokenId - FirstByteTokenId));
                continue;
            }

            if (tokenId is PadTokenId or BosTokenId or EosTokenId)
            {
                if (skipSpecialTokens)
                    continue;

                FlushBytes();
                result.Append(tokenId switch
                {
                    PadTokenId => "<pad>",
                    BosTokenId => "<bos>",
                    EosTokenId => "<eos>",
                    _ => throw new InvalidOperationException("Unexpected special token.")
                });
                continue;
            }

            throw new ArgumentOutOfRangeException(
                nameof(tokenIds),
                tokenId,
                $"Token ID must be between 0 and {VocabularySize - 1}.");
        }

        FlushBytes();
        return result.ToString();
    }
}
