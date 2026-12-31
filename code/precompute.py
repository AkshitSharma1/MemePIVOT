import argparse
from pathlib import Path
from types import SimpleNamespace

import torch

from evaluate import BENCHMARKS, feature_metadata, model_settings, read_rows
from memepivot.clip_backbone import FrozenCLIPBackbone
from memepivot.feature_extraction import prepare_sample_inputs, process_prepared_batch
from memepivot.image_masking import get_detector
from memepivot.text_processing import CLIPWordAligner


def main():
    parser = argparse.ArgumentParser(description="Extract MemePIVOT CLIP ViT-L/14 336 features.")
    parser.add_argument("--dataset", required=True, choices=BENCHMARKS)
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--split", default="test", choices=("train", "val", "test", "all"))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--clip-model-dir", type=Path, help="Local copy of the same pretrained CLIP backbone.")
    parser.add_argument("--limit", type=int, help="Extract only the first N rows of the split.")
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Batch size and row limit must be positive")
    if args.output.exists():
        parser.error("The output path already exists")
    cfg = model_settings(args.dataset)
    metadata = feature_metadata(args.dataset, cfg)
    frame = read_rows(args.csv, cfg)
    if args.split != "all":
        frame = frame.loc[frame[cfg.col_split].eq(args.split)]
    if args.limit is not None:
        frame = frame.head(args.limit)
    if frame.empty:
        raise ValueError(f"No rows for split {args.split}")
    options = SimpleNamespace(
        id_col=cfg.col_id, image_col=cfg.col_image, text_col=cfg.col_text,
        img_folder=args.images, image_size=metadata["image_size"], patch_size=metadata["patch_size"],
        max_words=metadata["max_words"], paint_text_regions=metadata["black_fill_text_regions"],
        mask_dilation_pixels=5, patch_text_threshold=metadata["patch_text_threshold"],
        empty_visual_mask_policy=metadata["empty_visual_mask_policy"],
        empty_visual_mask_min_patches=metadata["empty_visual_mask_min_patches"],
    )
    if metadata["detector"] == "craft":
        from torchvision.models import vgg

        if not hasattr(vgg, "model_urls"):
            vgg.model_urls = {"vgg16_bn": "https://download.pytorch.org/models/vgg16_bn-6c64b313.pth"}
    detector = get_detector(metadata["detector"], cuda=torch.device(args.device).type == "cuda")
    backbone = FrozenCLIPBackbone(str(args.clip_model_dir or metadata["model_name"]),
                                 image_size=metadata["image_size"], device=args.device)
    aligner = CLIPWordAligner(backbone.tokenizer, max_len=metadata["text_max_len"])
    samples = {}
    for start in range(0, len(frame), args.batch_size):
        rows = frame.iloc[start:start + args.batch_size].to_dict("records")
        prepared = [prepare_sample_inputs(row, options, detector, aligner, metadata) for row in rows]
        for entry_id, sample in process_prepared_batch(prepared, backbone, metadata):
            sample.pop("image_path", None)
            samples[entry_id] = sample
        print(f"Extracted {len(samples)}/{len(frame)}", flush=True)
    if len(samples) != len(frame):
        raise RuntimeError("Incomplete feature coverage")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    torch.save({"metadata": metadata, "samples": samples}, temporary)
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
