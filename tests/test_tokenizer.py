from model.zune_model.tokenizer import BOS_ID, EOS_ID, VOCAB_SIZE, ByteTokenizer

def test_utf8_round_trip():
    tokenizer = ByteTokenizer()
    text = "Hello, Zune! 🌙 Καλημέρα"
    assert tokenizer.decode(tokenizer.encode(text)) == text

def test_special_tokens_are_not_decoded():
    assert ByteTokenizer().decode([BOS_ID, *ByteTokenizer().encode("hi"), EOS_ID]) == "hi"

def test_vocab_size():
    assert VOCAB_SIZE == 259
