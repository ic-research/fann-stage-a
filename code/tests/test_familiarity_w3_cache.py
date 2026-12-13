"""Tests for W3 calibration phase 2. CPU only; a tiny random BERT built here, no download."""

import json

import numpy as np
import pytest

from quotient.familiarity import w3_cache as wc

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


def _splits():
    order = list(range(20))
    return {"model_training": order[:8], "fit": order[8:14], "risk_control": order[14:]}


def test_calibration_rows_are_fit_then_risk_control_and_skip_training():
    rows, codes = wc.calibration_rows(_splits())
    assert rows.tolist() == list(range(8, 20))
    assert codes.tolist() == [0] * 6 + [1] * 6
    rows, codes = wc.calibration_rows(_splits(), limit=2)
    assert rows.tolist() == [8, 9, 14, 15] and codes.tolist() == [0, 0, 1, 1]


def test_calibration_rows_refuse_overlap_with_training():
    s = _splits()
    s["fit"] = s["fit"] + [0]
    with pytest.raises(ValueError, match="model-training"):
        wc.calibration_rows(s)


def test_a_wrong_split_file_is_refused(tmp_path):
    p = tmp_path / "splits.json"
    p.write_text(json.dumps({"splits": _splits()}))
    with pytest.raises(ValueError, match="sha256"):
        wc.load_splits(p)


def test_mean_pool_ignores_padding_and_normalizes():
    hidden = torch.tensor([[[1.0, 0.0], [3.0, 0.0], [100.0, 100.0]]])
    mask = torch.tensor([[1, 1, 0]])
    out = wc.mean_pool(hidden, mask)
    assert torch.allclose(out, torch.tensor([[1.0, 0.0]]))  # mean (2, 0), padding ignored, unit length


@pytest.fixture
def tiny_model(tmp_path):
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "card", "lost", "my", "is", "late", "top", "up"]
    (tmp_path / "vocab.txt").write_text("\n".join(vocab))
    tok = transformers.BertTokenizerFast(vocab_file=str(tmp_path / "vocab.txt"))
    config = transformers.BertConfig(
        vocab_size=len(vocab),
        hidden_size=16,
        num_hidden_layers=12,
        num_attention_heads=2,
        intermediate_size=32,
        num_labels=3,
        id2label={0: "a", 1: "b", 2: "c"},
        label2id={"a": 0, "b": 1, "c": 2},
    )
    torch.manual_seed(0)
    model = transformers.BertForSequenceClassification(config).eval()
    model.save_pretrained(tmp_path / "m")
    tok.save_pretrained(tmp_path / "m")
    return tmp_path / "m"


def test_signature_at_layer_k_is_the_output_of_encoder_layer_k(tiny_model):
    texts = ["my card is lost", "top up", "my card is late my card is late"]
    out = wc.encode_classifier(tiny_model, texts, (3, 6, 9))
    model = transformers.BertForSequenceClassification.from_pretrained(tiny_model).eval()
    tok = transformers.AutoTokenizer.from_pretrained(tiny_model)
    enc = tok(texts, padding=True, return_tensors="pt")
    caught = {}
    hooks = [
        model.bert.encoder.layer[k - 1].register_forward_hook(
            lambda m, i, o, k=k: caught.__setitem__(k, o[0])
        )
        for k in (3, 6, 9)
    ]
    with torch.inference_mode():
        logits = model(**enc).logits
    for h in hooks:
        h.remove()
    mask = enc["attention_mask"].unsqueeze(-1).float()
    for k in (3, 6, 9):
        manual = (caught[k] * mask).sum(1) / mask.sum(1)
        manual = manual / manual.norm(dim=-1, keepdim=True)
        assert np.allclose(out[f"sig_l{k}"], manual.numpy(), atol=1e-5)
        assert np.allclose(np.linalg.norm(out[f"sig_l{k}"], axis=1), 1.0, atol=1e-5)
    assert np.allclose(out["logits"], logits.numpy(), atol=1e-5)
    assert int(out["truncated"]) == 0


def test_label_names_come_from_config_in_id_order(tiny_model):
    assert wc.label_names(tiny_model) == ["a", "b", "c"]


def test_risk_control_check_reads_only_the_risk_control_rows():
    arrays = {
        "split": np.array([0, 0, 1, 1, 1]),
        "gold": np.array([0, 0, 1, 2, 2]),
        "y_full": np.array([9, 9, 1, 2, 0]),
        "y_light": np.array([9, 9, 1, 0, 0]),
    }
    assert wc.risk_control_check(arrays) == {
        "n": 3,
        "reference_accuracy": round(2 / 3, 4),
        "light_accuracy": round(1 / 3, 4),
        "disagreements": 1,
    }
