import argparse
import json
import os
import subprocess
import sys
import warnings
from collections import ChainMap
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchmetrics.functional.classification import binary_accuracy, binary_auroc, binary_f1_score

from memepivot.datasets import Code2Collator, Code2Dataset, FeatureStore, load_feature_store
from memepivot.model import create_model


BENCHMARKS = ("harm", "hate", "sarcasm", "pridemm", "harmeme")


def canonical_clip_name(value):
    name = str(value).replace("\\", "/").rsplit("/", 1)[-1].lower().replace("_", "-")
    if name in ("clip-vit-large-patch14-336", "clip-vit-large-patch14-336-safetensors",
                "openai-clip-vit-large-patch14-336-safetensors"):
        return "openai/clip-vit-large-patch14-336"
    raise ValueError(f"Unexpected CLIP backbone: {name}")


def model_settings(dataset):
    cfg = SimpleNamespace(
        col_id="img" if dataset == "pridemm" else "id",
        col_image="img" if dataset == "pridemm" else "image",
        col_text="text", col_split="split", label="hate" if dataset == "harmeme" else "label",
        embed_dim=768, patch_size=14, patch_grid=24, num_patches=576, num_image_global_tokens=1,
        max_words_local=64, text_max_len=77, num_classes=2, d_ot=384, d_local=256, d_global=512,
        adapter_bottleneck=128, final_evidence_hidden_dim=128, dropout=0.1, top_k_patches=256,
        local_transformer_layers=2, local_transformer_heads=4, local_transformer_ffn_dim=1024,
        gradient_checkpoint_uot=True, max_epochs=10, num_workers=0,
    )
    cfg.seed = {"harm": 42, "sarcasm": 256}.get(dataset, 101)
    cfg.batch_size = {"harm": 16, "harmeme": 16, "pridemm": 32}.get(dataset, 48)
    cfg.lr = {"harmeme": 3e-4, "sarcasm": 1e-4}.get(dataset, 2e-4)
    cfg.weight_decay = {"hate": 5e-5, "pridemm": 5e-5, "sarcasm": 1e-5}.get(dataset, 0.0)
    cfg.lambda_local = 0.6 if dataset in ("harm", "hate") else 0.5
    cfg.lambda_global = 1.0 - cfg.lambda_local
    cfg.lambda_uot = {"pridemm": 0.0, "harm": 0.005, "sarcasm": 0.005}.get(dataset, 0.01)
    cfg.lambda_dust = 0.05 if dataset in ("harm", "pridemm") else 0.01
    cfg.uot_epsilon = {"harmeme": 0.03, "hate": 0.1}.get(dataset, 0.08)
    cfg.uot_iterations = {"harm": 200, "hate": 100}.get(dataset, 300)
    cfg.uot_tau_patch = 0.5 if dataset == "sarcasm" else 0.7
    cfg.uot_tau_word = 0.5 if dataset == "pridemm" else 0.7
    cfg.word_to_patch_dustbin_cost = 0.55 if dataset in ("hate", "pridemm") else 0.65
    cfg.text_dustbin_to_patch_cost = 0.35 if dataset in ("hate", "pridemm") else 0.45
    return cfg


def feature_metadata(dataset, cfg):
    return dict(
        schema_version=2, backend="clip", model_name="openai/clip-vit-large-patch14-336",
        image_size=336, embed_dim=cfg.embed_dim, patch_size=cfg.patch_size, patch_grid=cfg.patch_grid,
        num_patches=cfg.num_patches, num_image_global_tokens=cfg.num_image_global_tokens,
        max_words=cfg.max_words_local, text_max_len=cfg.text_max_len,
        detector="none" if dataset == "harmeme" else "craft", black_fill_text_regions=False,
        patch_text_threshold=0.1, empty_visual_mask_policy="all", empty_visual_mask_min_patches=1,
    )


def read_rows(path, cfg):
    columns = [cfg.col_id, cfg.col_image, cfg.col_text, cfg.label, cfg.col_split]
    frame = pd.read_csv(path, dtype={cfg.col_id: str})
    if set(columns) - set(frame.columns):
        raise ValueError(f"Expected dataset columns {list(dict.fromkeys(columns))}")
    if frame[cfg.col_id].isna().any() or frame[cfg.col_id].duplicated().any():
        raise ValueError("Every entry ID must be present and unique")
    if not frame[cfg.label].isin((0, 1)).all():
        raise ValueError("Labels must be 0 or 1")
    return frame


def load_model(checkpoint, cfg):
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = create_model(cfg)
    model.load_state_dict(weights["state_dict"], strict=True)
    return model.to(cfg.device).eval()


def read_features(base_path, overlay_path, dataset, cfg):
    base = load_feature_store(str(base_path))
    expected = feature_metadata(dataset, cfg)
    checks = ("backend", "schema_version", "detector")
    if (any(base.metadata.get(key) != expected.get(key) for key in checks)
            or canonical_clip_name(base.metadata["model_name"]) != expected["model_name"]
            or base.metadata.get("black_fill_text_regions", False) != expected["black_fill_text_regions"]):
        raise ValueError("Base feature metadata differs from the released configuration")
    if overlay_path is None:
        return base
    overlay_ids = {
        "hate": ("497", "817", "1091", "1324", "1704", "2346", "2366", "2515", "2868", "2901", "3384"),
        "sarcasm": ("ext_60d849216ae7ec3f5e2f",),
    }.get(dataset)
    if not overlay_ids:
        raise ValueError("This archived configuration has no overlay IDs")
    overlay = load_feature_store(str(overlay_path))
    keys = ("schema_version", "backend", "embed_dim", "image_size", "num_patches", "patch_size",
            "patch_grid", "num_image_global_tokens", "max_words", "text_max_len")
    if (any(overlay.metadata.get(key) != base.metadata.get(key) for key in keys)
            or canonical_clip_name(overlay.metadata["model_name"]) != expected["model_name"]):
        raise ValueError("Base and overlay feature metadata differ")
    replacements = {record_id: overlay[record_id] for record_id in overlay_ids}
    if any(record_id in base for record_id in replacements):
        raise ValueError("Overlay IDs already exist in the base features")
    return FeatureStore(base.metadata, ChainMap(replacements, base.samples))


def train(args, cfg):
    from pytorch_lightning import Trainer, seed_everything
    from pytorch_lightning.callbacks import ModelCheckpoint, TQDMProgressBar
    from pytorch_lightning.loggers import CSVLogger

    if args.output_dir.exists():
        raise FileExistsError(f"Training output directory already exists: {args.output_dir}")
    if torch.device(cfg.device).type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use --device cpu or install CUDA-enabled PyTorch.")
    bootstrap = {"PYTHONHASHSEED": str(cfg.seed), "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
    if any(os.environ.get(name) != value for name, value in bootstrap.items()):
        return subprocess.run([sys.executable, "-B", "-u", *sys.argv], env={**os.environ, **bootstrap}).returncode

    warnings.filterwarnings("error", message=r".*does not have a deterministic implementation.*", category=UserWarning)
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    seed_everything(cfg.seed, workers=True)

    frame = read_rows(args.csv, cfg)
    features = read_features(args.features, args.overlay_features, args.dataset, cfg)
    seed_everything(cfg.seed, workers=True)
    loaders = {}
    collate = Code2Collator(cfg)
    for split, offset in (("train", 11), ("val", 17), ("test", 23)):
        dataset = Code2Dataset(cfg=cfg, split=split, features=features, dataframe=frame)
        if not len(dataset):
            raise ValueError(f"No rows for split {split}")
        generator = torch.Generator().manual_seed(cfg.seed * 1000 + offset)
        loaders[split] = DataLoader(
            dataset, batch_size=cfg.batch_size, collate_fn=collate, shuffle=split == "train",
            generator=generator, num_workers=cfg.num_workers,
        )
    seed_everything(cfg.seed, workers=True)
    model = create_model(cfg)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    selector = "val_accuracy" if args.dataset in ("pridemm", "harmeme") else "val_f1"
    checkpoint = ModelCheckpoint(
        dirpath=str(args.output_dir), filename="best", auto_insert_metric_name=False,
        monitor=selector.replace("val_", "val/", 1), mode="max", save_weights_only=True,
        save_top_k=1, save_last=False,
    )
    device = torch.device(cfg.device)
    use_cuda = device.type == "cuda"
    trainer = Trainer(
        accelerator="gpu" if use_cuda else "cpu", devices=[device.index or 0] if use_cuda else 1,
        max_epochs=cfg.max_epochs, callbacks=[checkpoint, TQDMProgressBar(refresh_rate=len(loaders["train"]))],
        logger=CSVLogger(str(args.output_dir), name="logs", version="metrics"),
        deterministic=True, log_every_n_steps=len(loaders["train"]),
        enable_model_summary=False, num_sanity_val_steps=0,
    )
    seed_everything(cfg.seed, workers=True)
    trainer.fit(model, train_dataloaders=loaders["train"], val_dataloaders=loaders["val"])
    if not checkpoint.best_model_path:
        raise RuntimeError("Training did not save a validation-selected checkpoint")
    seed_everything(cfg.seed, workers=True)
    scores = trainer.test(model, dataloaders=loaders["test"], ckpt_path=checkpoint.best_model_path, verbose=False)[0]
    selected = torch.load(checkpoint.best_model_path, map_location="cpu", weights_only=True)
    result = {
        "dataset": args.dataset, "seed": cfg.seed, "checkpoint": Path(checkpoint.best_model_path).name,
        "epoch": int(selected["epoch"]) + 1, "epoch_selector": selector,
        "validation_score": checkpoint.best_model_score.item(),
        "test": {metric: float(scores[f"test/{metric}"]) for metric in ("accuracy", "auroc", "f1")},
    }
    summary = json.dumps(result, indent=2, allow_nan=False)
    (args.output_dir / "result.json").write_text(summary + "\n", encoding="utf-8")
    print(summary)
    return 0


def main():
    parser = argparse.ArgumentParser(description="Evaluate a released MemePIVOT checkpoint or train from scratch.")
    parser.add_argument("--dataset", required=True, choices=BENCHMARKS)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--train", action="store_true", help="Train using the archived benchmark settings.")
    parser.add_argument("--output-dir", type=Path, help="New directory for training outputs.")
    parser.add_argument("--seed", type=int, help="Training seed. Defaults to the released checkpoint's seed.")
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--features", required=True, type=Path)
    parser.add_argument("--overlay-features", type=Path)
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--limit", type=int, help="Evaluate only the first N rows of the split.")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be a positive number")
    if args.train:
        if args.output_dir is None or args.checkpoint is not None or args.limit is not None or args.split != "test":
            parser.error("--train requires --output-dir and uses the CSV's train, val, and test splits")
        if args.seed is not None and not 0 <= args.seed < 2**32:
            parser.error("--seed must be between 0 and 4294967295")
    elif args.checkpoint is None or args.output_dir is not None or args.seed is not None:
        parser.error("Evaluation requires --checkpoint. Use --train for --output-dir or --seed")
    cfg = model_settings(args.dataset)
    cfg.device = args.device
    cfg.info_file = str(args.csv)
    cfg.feature_path = str(args.features)
    if args.train:
        if args.seed is not None:
            cfg.seed = args.seed
        return train(args, cfg)
    frame = read_rows(args.csv, cfg)
    frame = frame.loc[frame[cfg.col_split].eq(args.split)].head(args.limit) if args.limit else frame
    features = read_features(args.features, args.overlay_features, args.dataset, cfg)
    dataset = Code2Dataset(cfg=cfg, split=args.split, features=features, dataframe=frame)
    if not len(dataset):
        raise ValueError(f"No rows for split {args.split}")
    model = load_model(args.checkpoint, cfg)
    loader = DataLoader(dataset, batch_size=cfg.batch_size, collate_fn=Code2Collator(cfg))
    labels, predictions, probabilities = [], [], []
    with torch.inference_mode():
        for batch in loader:
            inputs = {name: value.to(args.device) if torch.is_tensor(value) else value for name, value in batch.items()}
            output = model(inputs)
            labels.append(batch["labels"])
            predictions.append(output["preds"].cpu())
            probabilities.append(output["prob"].cpu())
    labels = torch.cat(labels)
    predictions = torch.cat(predictions)
    probabilities = torch.cat(probabilities)
    print(json.dumps({
        "dataset": args.dataset, "split": args.split, "rows": len(dataset),
        "seed": cfg.seed,
        "accuracy": binary_accuracy(predictions, labels).item(),
        "auroc": binary_auroc(probabilities, labels).item() if labels.unique().numel() == 2 else None,
        "f1": binary_f1_score(predictions, labels).item(),
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    raise SystemExit(main())
