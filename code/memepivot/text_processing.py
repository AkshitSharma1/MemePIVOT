import re
import string
from dataclasses import dataclass
from typing import List, Sequence

import numpy as np


URL_RE = re.compile(r'https?://\S+|www\.\S+', flags=re.IGNORECASE)
HANDLE_RE = re.compile(r'@\w+')
WHITESPACE_RE = re.compile(r'\s+')


@dataclass
class TokenChunk:
    token_ids: List[int]
    paddings: List[int]
    groups: List[List[int]]
    words: List[str]


def clean_ocr_text(text, allow_null: bool = False) -> str:
    if text is None or (isinstance(text, float) and np.isnan(text)):
        if allow_null:
            return 'null'
        raise ValueError('OCR text is missing')

    text = str(text).lower()
    text = URL_RE.sub(' ', text)
    text = HANDLE_RE.sub(' ', text)
    text = WHITESPACE_RE.sub(' ', text).strip()

    cleaned_tokens = []
    for token in text.split():
        stripped = token.strip()
        alnum = ''.join(ch for ch in stripped if ch.isalnum())
        if not alnum:
            continue
        if len(stripped) > 4 and len(alnum) / max(len(stripped), 1) < 0.35:
            continue
        cleaned_tokens.append(stripped)

    if not cleaned_tokens:
        if allow_null:
            return 'null'
        raise ValueError('OCR text has no usable tokens after cleaning')

    return WHITESPACE_RE.sub(' ', ' '.join(cleaned_tokens)).strip()


def words_from_clean_text(text: str, allow_null: bool = False) -> List[str]:
    words = []
    for token in text.split():
        normalized = token.strip().strip(string.punctuation)
        if normalized:
            words.append(normalized)
    if words:
        return words
    if allow_null:
        return ['null']
    raise ValueError('Cleaned OCR text has no words')


class CLIPWordAligner:
    def __init__(self, tokenizer, max_len: int = 77):
        if not getattr(tokenizer, 'is_fast', False):
            raise ValueError('CLIP word alignment requires a HuggingFace fast tokenizer')
        self.tokenizer = tokenizer
        self.max_len = max_len

    def build_chunks(self, text: str, max_words: int = 64) -> List[TokenChunk]:
        cleaned = clean_ocr_text(text)
        words = words_from_clean_text(cleaned)[:max_words]
        chunks = []
        current_words: List[str] = []

        for word in words:
            candidate = current_words + [word]
            if self._content_length(candidate) <= self.max_len - 2:
                current_words = candidate
                continue
            if not current_words:
                raise ValueError(f'Word cannot fit in CLIP context window: {word}')
            chunks.append(self._encode_words(current_words))
            current_words = [word]
            if self._content_length(current_words) > self.max_len - 2:
                raise ValueError(f'Word cannot fit in CLIP context window: {word}')

        if current_words:
            chunks.append(self._encode_words(current_words))
        if not chunks:
            raise ValueError('CLIP tokenizer produced no non-padding token chunks')
        return chunks

    def _content_length(self, words: Sequence[str]) -> int:
        encoded = self.tokenizer(
            ' '.join(words),
            add_special_tokens=False,
            return_attention_mask=False,
            return_offsets_mapping=False,
        )
        return len(encoded['input_ids'])

    def _encode_words(self, words: Sequence[str]) -> TokenChunk:
        text = ' '.join(words)
        encoded = self.tokenizer(
            text,
            padding='max_length',
            truncation=False,
            max_length=self.max_len,
            return_attention_mask=True,
            return_offsets_mapping=True,
        )
        token_ids = [int(token_id) for token_id in encoded['input_ids']]
        attention_mask = [int(value) for value in encoded['attention_mask']]
        offsets = encoded['offset_mapping']
        word_spans = []
        cursor = 0
        for word in words:
            start = text.find(word, cursor)
            if start < 0:
                raise ValueError(f'Could not align word in CLIP chunk: {word}')
            end = start + len(word)
            word_spans.append((start, end))
            cursor = end

        groups = []
        aligned_words = []
        for word, (word_start, word_end) in zip(words, word_spans):
            group = []
            for index, ((token_start, token_end), keep) in enumerate(zip(offsets, attention_mask)):
                if not keep or token_start == token_end:
                    continue
                if token_start < word_end and token_end > word_start:
                    group.append(index)
            if not group:
                raise ValueError(f'CLIP tokenizer produced no tokens for word: {word}')
            groups.append(group)
            aligned_words.append(word)

        paddings = [0 if keep else 1 for keep in attention_mask]
        return TokenChunk(token_ids=token_ids, paddings=paddings, groups=groups, words=aligned_words)
