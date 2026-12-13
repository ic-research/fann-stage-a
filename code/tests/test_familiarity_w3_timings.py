"""The timing split of the reference model must be the same computation as the whole model."""

import pytest

from quotient.familiarity import w3_timings as wt

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


def test_prefix_plus_rest_equals_the_whole_model():
    config = transformers.BertConfig(
        vocab_size=20,
        hidden_size=16,
        num_hidden_layers=12,
        num_attention_heads=2,
        intermediate_size=32,
        num_labels=3,
    )
    torch.manual_seed(0)
    model = transformers.BertForSequenceClassification(config).eval()
    ids = torch.tensor([[2, 5, 6, 7, 3]])
    enc = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
    with torch.inference_mode():
        whole = model(**enc, output_hidden_states=True)
        for k in (3, 6, 9):
            hidden = wt.bert_prefix(model, enc, k)
            assert torch.allclose(hidden, whole.hidden_states[k], atol=1e-5)
            assert torch.allclose(wt.bert_rest(model, hidden, k), whole.logits, atol=1e-5)
