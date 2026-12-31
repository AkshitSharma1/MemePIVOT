from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter


Polygon = Sequence[Tuple[float, float]]


class BaseTextDetector:
    def detect(self, image_path: str) -> List[Polygon]:
        raise NotImplementedError


class NullTextDetector(BaseTextDetector):
    def detect(self, image_path: str) -> List[Polygon]:
        return []


class CRAFTTextDetector(BaseTextDetector):
    def __init__(self, output_dir: Optional[str] = None, cuda: bool = True):
        try:
            from craft_text_detector import Craft, get_prediction
        except ImportError as exc:
            raise ImportError(
                'CRAFT detector support requires craft-text-detector. Install it with: '
                'pip install craft-text-detector'
            ) from exc

        self.output_dir = output_dir
        if output_dir:
            Path(output_dir).mkdir(parents=True, exist_ok=True)

        self.model = Craft(output_dir=None, rectify=False, export_extra=False, crop_type='box', cuda=cuda)
        self.get_prediction = get_prediction

    def detect(self, image_path: str) -> List[Polygon]:
        result = self.get_prediction(
            image=str(image_path),
            craft_net=self.model.craft_net,
            refine_net=self.model.refine_net,
            text_threshold=self.model.text_threshold,
            link_threshold=self.model.link_threshold,
            low_text=self.model.low_text,
            cuda=self.model.cuda,
            long_size=self.model.long_size,
            poly=False,
        )
        candidates = result.get('boxes')
        if candidates is None:
            raise RuntimeError(f'CRAFT returned no boxes field for {image_path}')
        return _polygons_from_detector_output(candidates)


def get_detector(name: str, output_dir: Optional[str] = None, cuda: bool = True) -> BaseTextDetector:
    name = (name or 'craft').lower()
    if name in {'none', 'null'}:
        return NullTextDetector()
    if name == 'craft':
        return CRAFTTextDetector(output_dir=output_dir, cuda=cuda)
    raise ValueError(f'Unknown text detector: {name}')


def _polygons_from_detector_output(candidates) -> List[Polygon]:
    polygons: List[Polygon] = []
    for candidate in candidates:
        array = np.asarray(candidate, dtype=np.float32)
        if array.ndim != 2 or array.shape[0] < 3 or array.shape[1] < 2:
            continue
        polygons.append([(float(x), float(y)) for x, y in array[:, :2]])
    return polygons


def polygons_to_mask(image_size: Tuple[int, int], polygons: Iterable[Polygon]) -> Image.Image:
    mask = Image.new('L', image_size, 0)
    draw = ImageDraw.Draw(mask)
    for polygon in polygons:
        points = [(float(x), float(y)) for x, y in polygon]
        if len(points) >= 3:
            draw.polygon(points, fill=255)
    return mask


def dilate_mask(mask: Image.Image, pixels: int) -> Image.Image:
    if pixels <= 0:
        return mask
    size = max(3, 2 * int(pixels) + 1)
    if size % 2 == 0:
        size += 1
    return mask.filter(ImageFilter.MaxFilter(size=size))


def resize_mask(mask: Image.Image, image_size: int) -> Image.Image:
    return mask.resize((image_size, image_size), Image.Resampling.NEAREST)


def resize_image(image: Image.Image, image_size: int) -> Image.Image:
    return image.resize((image_size, image_size), Image.Resampling.BICUBIC)


def black_fill_text_regions(image: Image.Image, mask: Image.Image) -> Image.Image:
    image_array = np.asarray(image.convert('RGB')).copy()
    mask_array = np.asarray(mask.convert('L')) > 0
    image_array[mask_array] = 0
    return Image.fromarray(image_array)


def patch_text_fractions(mask: Image.Image, patch_size: int = 14) -> torch.Tensor:
    mask_array = (np.asarray(mask.convert('L')) > 0).astype(np.float32)
    height, width = mask_array.shape
    if height % patch_size != 0 or width % patch_size != 0:
        raise ValueError(f'Mask shape {(height, width)} must be divisible by patch size {patch_size}')

    grid_h = height // patch_size
    grid_w = width // patch_size
    fractions = mask_array.reshape(grid_h, patch_size, grid_w, patch_size).mean(axis=(1, 3))
    return torch.from_numpy(fractions.reshape(-1).astype(np.float32))


def visual_patch_mask_from_fractions(fractions: torch.Tensor, threshold: float) -> torch.Tensor:
    visual_mask = fractions <= float(threshold)
    return visual_mask.bool()


def prepare_blackfilled_image(
    image_path: str,
    detector: BaseTextDetector,
    image_size: int,
    patch_size: int,
    dilation_pixels: int,
    patch_threshold: float,
    black_fill: bool = True,
):
    image = Image.open(image_path).convert('RGB')
    polygons = detector.detect(str(image_path))
    mask = polygons_to_mask(image.size, polygons)
    mask = dilate_mask(mask, dilation_pixels)
    image = resize_image(image, image_size)
    mask = resize_mask(mask, image_size)
    if black_fill:
        image = black_fill_text_regions(image, mask)
    fractions = patch_text_fractions(mask, patch_size=patch_size)
    visual_mask = visual_patch_mask_from_fractions(fractions, patch_threshold)
    return image, mask, fractions, visual_mask, polygons
