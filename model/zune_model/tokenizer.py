"""Dependency-free UTF-8 byte tokenizer."""
PAD_ID, BOS_ID, EOS_ID, BYTE_OFFSET = 0, 1, 2, 3
VOCAB_SIZE = 259

class ByteTokenizer:
    vocab_size = VOCAB_SIZE

    def encode(self, text: str, *, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        tokens = [byte + BYTE_OFFSET for byte in text.encode("utf-8")]
        if add_bos:
            tokens.insert(0, BOS_ID)
        if add_eos:
            tokens.append(EOS_ID)
        return tokens

    def decode(self, tokens: list[int]) -> str:
        data = bytearray(token - BYTE_OFFSET for token in tokens if BYTE_OFFSET <= token < VOCAB_SIZE)
        return data.decode("utf-8", errors="replace")
