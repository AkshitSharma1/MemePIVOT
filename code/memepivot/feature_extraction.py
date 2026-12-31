from pathlib import Path

import torch

from .image_masking import prepare_blackfilled_image
from .text_processing import clean_ocr_text


def resolve_image_path(img_folder, image_name):
    relative = Path(str(image_name).replace("\\", "/"))
    candidates = (img_folder / relative, img_folder / relative.name)
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"No image for {image_name} under {img_folder}")


def build_text_chunks_with_fallback(text, aligner, max_words, entry_id=None):
    suffix = f' for {entry_id}' if entry_id is not None else ''
    try:
        cleaned_text = clean_ocr_text(text)
        chunks = aligner.build_chunks(cleaned_text, max_words=max_words)
        return cleaned_text, chunks, None
    except ValueError as exc:
        cleaned_text = 'null'
        chunks = aligner.build_chunks(cleaned_text, max_words=max_words)
        print(
            f'Warning: OCR text{suffix} could not be tokenized ({exc}); '
            f'using "{cleaned_text}" placeholder.'
        )
        return cleaned_text, chunks, 'null_text'


def prepare_text_inputs(text, aligner, max_words, entry_id=None):
    cleaned_text, chunks, text_fallback = build_text_chunks_with_fallback(
        text,
        aligner,
        max_words=max_words,
        entry_id=entry_id,
    )
    token_chunks = []
    for chunk in chunks:
        token_chunks.append({
            'token_ids': torch.tensor(chunk.token_ids, dtype=torch.long),
            'paddings': torch.tensor(chunk.paddings, dtype=torch.long),
            'groups': chunk.groups,
            'words': chunk.words,
        })
    return {
        'cleaned_text': cleaned_text,
        'token_chunks': token_chunks,
        'text_fallback': text_fallback,
    }


def _require_expected_shapes(entry_id, image_features, text_features, patch_count, embed_dim):
    image_global_tokens = image_features['image_global_tokens']
    patch_tokens = image_features['patch_tokens']
    if image_global_tokens.dim() != 2 or image_global_tokens.size(1) != embed_dim:
        raise ValueError(f'image_global_tokens for {entry_id} must be [G,{embed_dim}], got {tuple(image_global_tokens.shape)}')
    if patch_tokens.shape != (patch_count, embed_dim):
        raise ValueError(f'patch_tokens for {entry_id} must be [{patch_count},{embed_dim}], got {tuple(patch_tokens.shape)}')
    if text_features['g_txt'].shape != (embed_dim,):
        raise ValueError(f'g_txt for {entry_id} must be [{embed_dim}], got {tuple(text_features["g_txt"].shape)}')
    if text_features['word_tokens'].dim() != 2 or text_features['word_tokens'].size(1) != embed_dim:
        raise ValueError(f'word_tokens for {entry_id} must be [W,{embed_dim}], got {tuple(text_features["word_tokens"].shape)}')


def ensure_visual_patch_mask(entry_id, visual_patch_mask, patch_fractions, args):
    visual_patch_mask = visual_patch_mask.bool()
    if bool(visual_patch_mask.any()):
        return visual_patch_mask, None

    policy = str(args.empty_visual_mask_policy)
    if policy == 'error':
        raise ValueError(f'visual_patch_mask for {entry_id} has no visual patches')

    if patch_fractions.numel() == 0:
        raise ValueError(f'patch_text_fractions for {entry_id} is empty')

    repaired = torch.zeros_like(visual_patch_mask, dtype=torch.bool)
    if policy == 'all':
        repaired[:] = True
    elif policy == 'least_text':
        min_patches = max(1, int(args.empty_visual_mask_min_patches))
        min_patches = min(min_patches, int(patch_fractions.numel()))
        indices = torch.topk(patch_fractions.float(), k=min_patches, largest=False).indices
        repaired[indices] = True
    else:
        raise ValueError(f'Unknown empty visual mask policy: {policy}')

    print(
        f'Warning: visual_patch_mask for {entry_id} had no visual patches; '
        f'applied {policy} fallback and kept {int(repaired.sum().item())} patch(es).'
    )
    return repaired, policy


def prepare_sample_inputs(row_data, args, detector, aligner, metadata):
    entry_id = str(row_data[args.id_col])
    image_path = resolve_image_path(args.img_folder, row_data[args.image_col])
    image, _, patch_fractions, visual_patch_mask, polygons = prepare_blackfilled_image(
        str(image_path),
        detector=detector,
        image_size=args.image_size,
        patch_size=args.patch_size,
        dilation_pixels=args.mask_dilation_pixels,
        patch_threshold=args.patch_text_threshold,
        black_fill=bool(args.paint_text_regions),
    )
    if patch_fractions.numel() != metadata['num_patches']:
        raise ValueError(f'Patch fractions for {entry_id} has {patch_fractions.numel()} patches, expected {metadata["num_patches"]}')
    visual_patch_mask, visual_mask_fallback = ensure_visual_patch_mask(entry_id, visual_patch_mask, patch_fractions, args)

    text_inputs = prepare_text_inputs(row_data[args.text_col], aligner, args.max_words, entry_id=entry_id)
    return {
        'entry_id': entry_id,
        'image_path': str(image_path),
        'image': image,
        'patch_text_fractions': patch_fractions.float(),
        'visual_patch_mask': visual_patch_mask.bool(),
        'visual_mask_fallback': visual_mask_fallback,
        'text_polygons': polygons,
        'text_inputs': text_inputs,
    }


def encode_text_batch(backbone, prepared_batch, max_words):
    token_ids = []
    paddings = []
    chunk_ranges = []

    for prepared in prepared_batch:
        start = len(token_ids)
        for chunk in prepared['text_inputs']['token_chunks']:
            token_ids.append(chunk['token_ids'])
            paddings.append(chunk['paddings'])
        chunk_ranges.append((start, len(token_ids)))

    if not token_ids:
        raise ValueError('No token chunks available for batched text encoding')

    pooled_batch, hidden_batch = backbone.encode_text_ids(torch.stack(token_ids, dim=0), torch.stack(paddings, dim=0))
    text_features_batch = []

    for prepared, (start, end) in zip(prepared_batch, chunk_ranges):
        if start == end:
            raise ValueError(f'No text chunks available for {prepared["entry_id"]}')

        pooled_chunks = pooled_batch[start:end]
        hidden_chunks = hidden_batch[start:end]
        word_embeddings = []
        words = []

        for chunk_info, hidden in zip(prepared['text_inputs']['token_chunks'], hidden_chunks):
            for word, group in zip(chunk_info['words'], chunk_info['groups']):
                if len(word_embeddings) >= max_words:
                    break
                if not group:
                    raise ValueError(f'No token group for word: {word}')
                indices = torch.tensor(group, dtype=torch.long)
                word_embeddings.append(hidden.index_select(0, indices).mean(dim=0))
                words.append(word)
            if len(word_embeddings) >= max_words:
                break

        if not word_embeddings:
            raise ValueError(f'No word-level text embeddings were produced for {prepared["entry_id"]}')

        word_tokens = torch.stack(word_embeddings, dim=0).float()
        text_features_batch.append({
            'g_txt': pooled_chunks[0].float(),
            'word_tokens': word_tokens,
            'word_mask': torch.ones(word_tokens.size(0), dtype=torch.bool),
            'cleaned_text': prepared['text_inputs']['cleaned_text'],
            'words': words,
            'token_chunks': prepared['text_inputs']['token_chunks'],
        })

    return text_features_batch


def finalize_sample(prepared, image_features, text_features, metadata):
    entry_id = prepared['entry_id']
    _require_expected_shapes(
        entry_id,
        image_features,
        text_features,
        patch_count=metadata['num_patches'],
        embed_dim=metadata['embed_dim'],
    )

    sample = {
        'image_global_tokens': image_features['image_global_tokens'],
        'patch_tokens': image_features['patch_tokens'],
        'patch_text_fractions': prepared['patch_text_fractions'],
        'visual_patch_mask': prepared['visual_patch_mask'],
        'g_txt': text_features['g_txt'],
        'word_tokens': text_features['word_tokens'],
        'word_mask': text_features['word_mask'],
        'cleaned_text': text_features['cleaned_text'],
        'words': text_features['words'],
        'token_chunks': text_features['token_chunks'],
        'text_polygons': prepared['text_polygons'],
        'image_path': prepared['image_path'],
    }
    if prepared.get('visual_mask_fallback') is not None:
        sample['visual_mask_fallback'] = prepared['visual_mask_fallback']
    if prepared['text_inputs'].get('text_fallback') is not None:
        sample['text_fallback'] = prepared['text_inputs']['text_fallback']
    if 'image_cls' in image_features:
        sample['image_cls'] = image_features['image_cls']
    if 'image_register' in image_features:
        sample['image_register'] = image_features['image_register']
    return entry_id, sample


def process_prepared_batch(prepared_batch, backbone, metadata):
    images = [prepared['image'] for prepared in prepared_batch]
    with torch.inference_mode():
        image_batch = backbone.encode_image_batch(images)
        text_batch = encode_text_batch(backbone, prepared_batch, max_words=metadata['max_words'])

    completed = []
    for index, prepared in enumerate(prepared_batch):
        image_features = {key: value[index] for key, value in image_batch.items()}
        completed.append(finalize_sample(prepared, image_features, text_batch[index], metadata))
    return completed
