"""
Tokenizer and Vocabulary builder for Industrial Defect Inspection Reports.
"""

import re
from typing import Dict, List, Tuple, Optional
import torch


class ReportTokenizer:
    """
    Subword/word-level tokenizer tailored for technical defect inspection logs.
    Includes special tokens: [PAD], [UNK], [CLS], [SEP].
    """

    PAD_TOKEN = "[PAD]"
    UNK_TOKEN = "[UNK]"
    CLS_TOKEN = "[CLS]"
    SEP_TOKEN = "[SEP]"

    def __init__(self, vocab: Optional[Dict[str, int]] = None, max_len: int = 40):
        self.max_len = max_len
        if vocab is not None:
            self.vocab = vocab
            self.id_to_token = {v: k for k, v in vocab.items()}
        else:
            self.vocab = {
                self.PAD_TOKEN: 0,
                self.UNK_TOKEN: 1,
                self.CLS_TOKEN: 2,
                self.SEP_TOKEN: 3,
            }
            self.id_to_token = {v: k for k, v in self.vocab.items()}

    def tokenize(self, text: str) -> List[str]:
        """Simple clean regex tokenizer for punctuation and lowercase words."""
        cleaned = re.sub(r"([.,!?:;()\[\]{}#/-])", r" \1 ", text.lower())
        tokens = cleaned.strip().split()
        return tokens

    def build_vocab(self, texts: List[str], min_freq: int = 1) -> None:
        freqs: Dict[str, int] = {}
        for text in texts:
            for token in self.tokenize(text):
                freqs[token] = freqs.get(token, 0) + 1

        idx = len(self.vocab)
        for token, count in sorted(freqs.items(), key=lambda item: -item[1]):
            if count >= min_freq and token not in self.vocab:
                self.vocab[token] = idx
                self.id_to_token[idx] = token
                idx += 1

    def encode(self, text: str) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encodes string to input_ids and attention_mask.
        Returns:
            input_ids: (max_len,) tensor
            attention_mask: (max_len,) tensor with 1 for tokens, 0 for pad
        """
        raw_tokens = self.tokenize(text)
        # Truncate tokens to fit [CLS] and [SEP]
        truncated = raw_tokens[: self.max_len - 2]
        tokens = [self.CLS_TOKEN] + truncated + [self.SEP_TOKEN]

        unk_id = self.vocab[self.UNK_TOKEN]
        ids = [self.vocab.get(tok, unk_id) for tok in tokens]

        # Padding
        pad_id = self.vocab[self.PAD_TOKEN]
        mask = [1] * len(ids)
        if len(ids) < self.max_len:
            pad_len = self.max_len - len(ids)
            ids = ids + [pad_id] * pad_len
            mask = mask + [0] * pad_len

        return torch.tensor(ids, dtype=torch.long), torch.tensor(mask, dtype=torch.float32)

    def decode(self, token_ids: List[int]) -> str:
        words = []
        for tid in token_ids:
            tok = self.id_to_token.get(tid, self.UNK_TOKEN)
            if tok in (self.PAD_TOKEN, self.CLS_TOKEN, self.SEP_TOKEN):
                continue
            words.append(tok)
        return " ".join(words)

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)
