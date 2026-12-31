import os
from collections.abc import Mapping

import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

REQUIRED_METADATA_KEYS = (
    'schema_version',
    'backend',
    'model_name',
    'embed_dim',
    'image_size',
    'patch_size',
    'patch_grid',
    'num_patches',
    'num_image_global_tokens',
    'max_words',
    'text_max_len',
)

REQUIRED_FEATURE_KEYS = (
    'image_global_tokens',
    'patch_tokens',
    'patch_text_fractions',
    'visual_patch_mask',
    'g_txt',
    'word_tokens',
    'word_mask',
)


class FeatureStore(Mapping):
    def __init__(self, metadata, samples):
        self.metadata = dict(metadata)
        self.samples = samples

    def __getitem__(self, key):
        return self.samples[str(key)]

    def __iter__(self):
        return iter(self.samples)

    def __len__(self):
        return len(self.samples)

    def __contains__(self, key):
        return str(key) in self.samples

    def get(self, key, default=None):
        return self.samples.get(str(key), default)


def _torch_load_feature_file(feature_path):
    attempts = (
        {'mmap': True, 'weights_only': False},
        {'mmap': True},
        {'weights_only': False},
        {},
    )
    last_error = None
    for kwargs in attempts:
        try:
            return torch.load(feature_path, map_location='cpu', **kwargs)
        except TypeError as exc:
            last_error = exc
        except RuntimeError as exc:
            if kwargs.get('mmap'):
                last_error = exc
                continue
            raise
    raise last_error


def _as_feature_store(raw, feature_path):
    if not isinstance(raw, dict):
        raise ValueError(f'Feature artifact {feature_path} must be a dict container')
    if 'metadata' not in raw or 'samples' not in raw:
        raise ValueError(
            f'Feature artifact {feature_path} uses the old flat schema. '
            'Re-run code/precompute.py to create a strict metadata artifact.'
        )
    metadata = raw['metadata']
    samples = raw['samples']
    if not isinstance(metadata, dict):
        raise ValueError(f'Feature artifact {feature_path} metadata must be a dict')
    if not isinstance(samples, dict):
        raise ValueError(f'Feature artifact {feature_path} samples must be a dict')
    missing = [key for key in REQUIRED_METADATA_KEYS if key not in metadata]
    if missing:
        raise ValueError(f'Feature artifact {feature_path} metadata is missing keys: {missing}')
    return FeatureStore(metadata=metadata, samples={str(key): value for key, value in samples.items()})


def load_feature_store(feature_path):
    feature_path = os.path.abspath(feature_path)
    return _as_feature_store(_torch_load_feature_file(feature_path), feature_path)


def _tensor(value, dtype=torch.float32):
    return torch.as_tensor(value, dtype=dtype)


def _require_finite(tensor, field_name, entry_id):
    if torch.is_floating_point(tensor) and not bool(torch.isfinite(tensor).all()):
        raise ValueError(f'{field_name} for sample {entry_id} contains NaN or Inf')


class Code2Dataset(Dataset):
    def __init__(self, cfg, split='train', feature_path=None, features=None, dataframe=None):
        super().__init__()
        self.cfg = cfg
        self.split = split
        self.feature_path = feature_path or cfg.feature_path
        self.df = dataframe.copy() if dataframe is not None else pd.read_csv(cfg.info_file)
        self.df = self.df[self.df[cfg.col_split] == split].reset_index(drop=True)
        self.entry_ids = self.df[cfg.col_id].astype(str).tolist()
        self.features = features if features is not None else load_feature_store(self.feature_path)
        self._validate_metadata()
        self._validate_all_samples()

    def _validate_metadata(self):
        metadata = self.features.metadata
        checks = {
            'embed_dim': self.cfg.embed_dim,
            'patch_size': self.cfg.patch_size,
            'patch_grid': self.cfg.patch_grid,
            'num_patches': self.cfg.num_patches,
            'num_image_global_tokens': self.cfg.num_image_global_tokens,
            'max_words': self.cfg.max_words_local,
            'text_max_len': self.cfg.text_max_len,
        }
        for key, expected in checks.items():
            actual = int(metadata[key])
            if actual != int(expected):
                raise ValueError(f'Feature metadata {key}={actual} does not match cfg value {expected}')

    def _validate_all_samples(self):
        missing = [entry_id for entry_id in self.entry_ids if entry_id not in self.features]
        if missing:
            preview = ', '.join(missing[:10])
            raise KeyError(f'Feature artifact is missing {len(missing)} {self.split} samples, first ids: {preview}')
        for entry_id in self.entry_ids:
            self._validate_sample(entry_id, self.features[entry_id])

    def _validate_sample(self, entry_id, sample):
        if not isinstance(sample, dict):
            raise ValueError(f'Sample {entry_id} must be a dict')
        missing = [key for key in REQUIRED_FEATURE_KEYS if key not in sample]
        if missing:
            raise KeyError(f'Sample {entry_id} is missing feature keys: {missing}')

        image_global_tokens = _tensor(sample['image_global_tokens'])
        patch_tokens = _tensor(sample['patch_tokens'])
        visual_mask = torch.as_tensor(sample['visual_patch_mask'], dtype=torch.bool)
        patch_fractions = _tensor(sample['patch_text_fractions'])
        g_txt = _tensor(sample['g_txt'])
        word_tokens = _tensor(sample['word_tokens'])
        word_mask = torch.as_tensor(sample['word_mask'], dtype=torch.bool)

        self._require_shape(entry_id, 'image_global_tokens', image_global_tokens, (self.cfg.num_image_global_tokens, self.cfg.embed_dim))
        self._require_shape(entry_id, 'patch_tokens', patch_tokens, (self.cfg.num_patches, self.cfg.embed_dim))
        self._require_shape(entry_id, 'visual_patch_mask', visual_mask, (self.cfg.num_patches,))
        self._require_shape(entry_id, 'patch_text_fractions', patch_fractions, (self.cfg.num_patches,))
        self._require_shape(entry_id, 'g_txt', g_txt, (self.cfg.embed_dim,))
        if word_tokens.dim() != 2 or word_tokens.size(1) != self.cfg.embed_dim:
            raise ValueError(f'word_tokens for sample {entry_id} must have shape [W,{self.cfg.embed_dim}], got {tuple(word_tokens.shape)}')
        if word_tokens.size(0) == 0:
            raise ValueError(f'word_tokens for sample {entry_id} is empty')
        self._require_shape(entry_id, 'word_mask', word_mask, (word_tokens.size(0),))
        if not bool(visual_mask.any()):
            raise ValueError(f'visual_patch_mask for sample {entry_id} has no visual patches')
        if not bool(word_mask.any()):
            raise ValueError(f'word_mask for sample {entry_id} has no valid words')
        for field_name, tensor in (
            ('image_global_tokens', image_global_tokens),
            ('patch_tokens', patch_tokens),
            ('patch_text_fractions', patch_fractions),
            ('g_txt', g_txt),
            ('word_tokens', word_tokens),
        ):
            _require_finite(tensor, field_name, entry_id)

    @staticmethod
    def _require_shape(entry_id, field_name, tensor, expected):
        actual = tuple(tensor.shape)
        if actual != tuple(expected):
            raise ValueError(f'{field_name} for sample {entry_id} must have shape {expected}, got {actual}')

    def __len__(self):
        return len(self.df)

    def _visual_patches(self, entry_id, sample):
        patch_tokens = _tensor(sample['patch_tokens'])
        visual_mask = torch.as_tensor(sample['visual_patch_mask'], dtype=torch.bool)
        if not bool(visual_mask.any()):
            raise ValueError(f'visual_patch_mask for sample {entry_id} has no visual patches')
        return patch_tokens[visual_mask]

    def _word_tokens(self, entry_id, sample):
        word_tokens = _tensor(sample['word_tokens'])
        word_mask = torch.as_tensor(sample['word_mask'], dtype=torch.bool)
        max_words = self.cfg.max_words_local
        word_tokens = word_tokens[:max_words]
        word_mask = word_mask[:max_words]
        if word_tokens.size(0) == 0 or not bool(word_mask.any()):
            raise ValueError(f'Sample {entry_id} has no valid word tokens after clipping')
        return word_tokens, word_mask

    def __getitem__(self, index):
        row = self.df.iloc[index]
        entry_id = self.entry_ids[index]
        sample = self.features[entry_id]
        patch_tokens = self._visual_patches(entry_id, sample)
        word_tokens, word_mask = self._word_tokens(entry_id, sample)

        return {
            'entry_id': entry_id,
            'label': int(row[self.cfg.label]),
            'image_global_tokens': _tensor(sample['image_global_tokens']),
            'patch_tokens': patch_tokens,
            'patch_mask': torch.ones(patch_tokens.size(0), dtype=torch.bool),
            'g_txt': _tensor(sample['g_txt']),
            'word_tokens': word_tokens,
            'word_mask': word_mask,
        }


class Code2Collator:
    def __init__(self, cfg):
        self.cfg = cfg

    def _pad_words(self, word_tokens, word_masks):
        padded_tokens = []
        padded_masks = []
        max_words = self.cfg.max_words_local
        for tokens, mask in zip(word_tokens, word_masks):
            tokens = tokens[:max_words]
            mask = mask[:max_words]
            pad_len = max_words - tokens.size(0)
            if pad_len > 0:
                tokens = torch.cat([tokens, torch.zeros(pad_len, tokens.size(-1), dtype=tokens.dtype)], dim=0)
                mask = torch.cat([mask, torch.zeros(pad_len, dtype=torch.bool)], dim=0)
            padded_tokens.append(tokens)
            padded_masks.append(mask)
        return torch.stack(padded_tokens), torch.stack(padded_masks)

    def __call__(self, batch):
        labels = torch.tensor([item['label'] for item in batch], dtype=torch.long)
        image_global_tokens = torch.stack([item['image_global_tokens'] for item in batch])
        g_txt = torch.stack([item['g_txt'] for item in batch])

        patch_tokens = pad_sequence([item['patch_tokens'] for item in batch], batch_first=True)
        patch_mask = pad_sequence([item['patch_mask'] for item in batch], batch_first=True, padding_value=False).bool()
        word_tokens, word_mask = self._pad_words(
            [item['word_tokens'] for item in batch],
            [item['word_mask'] for item in batch],
        )

        return {
            'entry_ids': [item['entry_id'] for item in batch],
            'labels': labels,
            'image_global_tokens': image_global_tokens,
            'g_txt': g_txt,
            'word_tokens': word_tokens,
            'word_mask': word_mask,
            'patch_tokens': patch_tokens,
            'patch_mask': patch_mask,
        }
