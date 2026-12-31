import pytest

torch = pytest.importorskip("torch")
from model.zune_model.model import ModelConfig, ZuneModel

def test_forward_returns_logits_and_loss():
    model = ZuneModel(ModelConfig(block_size=16, n_layer=1, n_head=2, n_embd=16, dropout=0.0))
    tokens = torch.randint(0, 259, (2, 8))
    logits, loss = model(tokens, tokens)
    assert logits.shape == (2, 8, 259)
    assert loss is not None and torch.isfinite(loss)

def test_generation_appends_requested_number_of_tokens():
    model = ZuneModel(ModelConfig(block_size=16, n_layer=1, n_head=2, n_embd=16, dropout=0.0))
    prompt = torch.tensor([[3, 4, 5]])
    output = model.generate(prompt, max_new_tokens=4, top_k=5)
    assert output.shape == (1, 7)
