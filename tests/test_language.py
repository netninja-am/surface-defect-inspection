"""
Unit tests for Transformer Report Encoder and Tokenizer.
"""

import pytest
import torch
from language.tokenizer import ReportTokenizer
from language.transformer import InspectionReportTransformer, PositionalEncoding, MultiHeadAttention


def test_tokenizer_encoding_decoding():
    tokenizer = ReportTokenizer(max_len=16)
    corpus = ["Severe crazing observed on sheet.", "Clean surface with no defect."]
    tokenizer.build_vocab(corpus)

    text = "Severe crazing observed on sheet."
    input_ids, mask = tokenizer.encode(text)

    assert input_ids.shape == (16,)
    assert mask.shape == (16,)
    assert input_ids[0].item() == tokenizer.vocab[ReportTokenizer.CLS_TOKEN]

    # Verify mask sums to actual token count including [CLS] and [SEP]
    tokens = tokenizer.tokenize(text)
    expected_len = len(tokens) + 2
    assert int(mask.sum().item()) == expected_len


def test_positional_encoding_shape():
    pe = PositionalEncoding(d_model=64, max_len=32)
    x = torch.zeros(2, 10, 64)
    out = pe(x)
    assert out.shape == (2, 10, 64)
    # Output must not be all zeros since PE is added
    assert not torch.allclose(out, torch.zeros_like(out))


def test_multihead_attention_masking():
    mha = MultiHeadAttention(d_model=32, num_heads=2)
    x = torch.randn(2, 6, 32)
    mask = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 0, 0, 0]])  # Padded positions

    out, weights = mha(x, x, x, mask=mask)
    assert out.shape == (2, 6, 32)
    assert weights.shape == (2, 2, 6, 6)

    # Attention weights at masked positions must be zero
    assert torch.allclose(weights[0, :, :, 4:], torch.zeros_like(weights[0, :, :, 4:]), atol=1e-4)


def test_inspection_report_transformer_forward():
    tokenizer = ReportTokenizer(max_len=20)
    tokenizer.build_vocab(["severe defect on coil", "normal plate"])

    model = InspectionReportTransformer(
        vocab_size=tokenizer.vocab_size,
        d_model=32,
        num_heads=2,
        d_ff=64,
        num_layers=1,
        max_len=20,
    )

    ids, mask = tokenizer.encode("severe defect on coil")
    ids = ids.unsqueeze(0)
    mask = mask.unsqueeze(0)

    pred_sev, pred_act, cls_rep = model(ids, mask)

    assert pred_sev.shape == (1, 4)
    assert pred_act.shape == (1, 4)
    assert cls_rep.shape == (1, 32)

