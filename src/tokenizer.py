"""Punctuation-isolated BPE tokenizer with an exact 512-token vocabulary."""

import json
import re
import string
from collections import Counter
from pathlib import Path

PUNCT_SET = set(string.punctuation)


class PunctIsolatedBPETokenizer:
    """BPE tokenizer that keeps every punctuation character as an unmerged token."""

    def __init__(self, vocab_size: int = 512):
        self.vocab_size = vocab_size
        self.token_to_id: dict[str, int] = {}
        self.id_to_token: dict[int, str] = {}
        self.merges: list[tuple[str, str]] = []
        self.punct_ids: set[int] = set()

    @staticmethod
    def _pretokenize(text: str) -> list[str]:
        """Split text into isolated punctuation/newline tokens and word chunks."""
        # Keep each punctuation mark or newline as its own segment;
        # group optional leading space + word characters together.
        pattern = r"[{}]|\n| ?[^\s{}]+|\s+".format(
            re.escape(string.punctuation), re.escape(string.punctuation)
        )
        return re.findall(pattern, text)

    def train(self, text: str) -> None:
        """Train BPE merges on non-punctuation chunks up to self.vocab_size."""
        unique_chars = sorted(set(text))
        if len(unique_chars) > self.vocab_size:
            raise ValueError(
                f"Base alphabet ({len(unique_chars)}) exceeds vocab_size ({self.vocab_size})"
            )

        self.token_to_id = {ch: idx for idx, ch in enumerate(unique_chars)}
        self.id_to_token = {idx: ch for idx, ch in enumerate(unique_chars)}
        self.merges = []

        # Count pre-tokenized chunks that are eligible for BPE merging (not single punct/newline)
        chunks = self._pretokenize(text)
        raw_counts: Counter[tuple[str, ...]] = Counter()
        for ch in chunks:
            if len(ch) > 1 and ch not in PUNCT_SET and "\n" not in ch:
                raw_counts[tuple(ch)] += 1
        # Keep top 4000 most frequent word types for fast BPE training when vocab_size <= 4096;
        # use all word types for larger vocabularies so merges are not prematurely exhausted.
        if self.vocab_size <= 4096:
            word_freqs: Counter[tuple[str, ...]] = Counter(dict(raw_counts.most_common(4000)))
        else:
            word_freqs = raw_counts

        # Iteratively merge the most frequent adjacent pair until vocab_size is reached
        while len(self.token_to_id) < self.vocab_size:
            pair_counts: Counter[tuple[str, str]] = Counter()
            for word, freq in word_freqs.items():
                for i in range(len(word) - 1):
                    pair_counts[(word[i], word[i + 1])] += freq

            if not pair_counts:
                break

            best_pair, _ = pair_counts.most_common(1)[0]
            merged_tok = best_pair[0] + best_pair[1]
            if merged_tok not in self.token_to_id:
                new_id = len(self.token_to_id)
                self.token_to_id[merged_tok] = new_id
                self.id_to_token[new_id] = merged_tok
            self.merges.append(best_pair)

            # Apply merge to word_freqs
            new_word_freqs: Counter[tuple[str, ...]] = Counter()
            a, b = best_pair
            for word, freq in word_freqs.items():
                new_word: list[str] = []
                i = 0
                while i < len(word):
                    if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
                        new_word.append(merged_tok)
                        i += 2
                    else:
                        new_word.append(word[i])
                        i += 1
                new_word_freqs[tuple(new_word)] += freq
            word_freqs = new_word_freqs

        self.punct_ids = {
            tid for tok, tid in self.token_to_id.items() if tok in PUNCT_SET
        }

    def encode(self, text: str) -> list[int]:
        """Encode text into a list of token IDs."""
        merge_ranks = {pair: rank for rank, pair in enumerate(self.merges)}
        chunks = self._pretokenize(text)
        ids: list[int] = []

        cache: dict[str, list[int]] = {}
        for chunk in chunks:
            if chunk in cache:
                ids.extend(cache[chunk])
                continue

            if chunk in self.token_to_id:
                tok_ids = [self.token_to_id[chunk]]
                cache[chunk] = tok_ids
                ids.extend(tok_ids)
                continue

            word = list(chunk)
            while len(word) > 1:
                best_rank = float("inf")
                best_idx = -1
                for i in range(len(word) - 1):
                    rank = merge_ranks.get((word[i], word[i + 1]), float("inf"))
                    if rank < best_rank:
                        best_rank = rank
                        best_idx = i
                if best_idx == -1:
                    break
                merged = word[best_idx] + word[best_idx + 1]
                word = word[:best_idx] + [merged] + word[best_idx + 2 :]

            tok_ids = [self.token_to_id[t] for t in word]
            cache[chunk] = tok_ids
            ids.extend(tok_ids)

        return ids

    def save(self, path: str | Path) -> None:
        """Save tokenizer vocabulary and merges to JSON."""
        data = {
            "vocab_size": self.vocab_size,
            "token_to_id": self.token_to_id,
            "merges": self.merges,
        }
        Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "PunctIsolatedBPETokenizer":
        """Load tokenizer from JSON."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        tok = cls(vocab_size=data["vocab_size"])
        tok.token_to_id = data["token_to_id"]
        tok.id_to_token = {int(v): k for k, v in tok.token_to_id.items()}
        tok.merges = [tuple(p) for p in data["merges"]]
        tok.punct_ids = {
            tid for t, tid in tok.token_to_id.items() if t in PUNCT_SET
        }
        return tok
