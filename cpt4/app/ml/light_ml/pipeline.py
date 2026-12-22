import math
from pathlib import Path

import joblib
import nibabel as nib
import numpy as np
from nibabel import orientations
from scipy import ndimage as ndi

from ...scan import InvalidScan
from .features import SPACING_MM, supervoxel_features, voxel_features


def resampled_shape(image: nib.Nifti1Image) -> tuple[int, ...]:
    return tuple(
        round(size * float(step) / SPACING_MM)
        for size, step in zip(image.shape, image.header.get_zooms())
    )


def resize(volume: np.ndarray, shape: tuple[int, ...], order: int) -> np.ndarray:
    scale = np.array(shape) / volume.shape
    return ndi.zoom(volume, scale, order=order, mode="nearest", prefilter=False)


def liver_region(probability: np.ndarray, threshold: float, iterations: int) -> np.ndarray:
    labels, count = ndi.label(probability >= threshold)
    if count:
        largest = np.bincount(labels.ravel())[1:].argmax() + 1
        liver = labels == largest
    else:
        # Запасная область из ноутбука на случай, когда модель не нашла печень.
        x, y, z = probability.shape
        liver = np.zeros_like(probability, dtype=bool)
        liver[x // 6 : 5 * x // 6, y // 4 : 3 * y // 4, z // 4 : 3 * z // 4] = True
    return ndi.binary_dilation(ndi.binary_fill_holes(liver), iterations=iterations)


def tumor_mask(
    labels: np.ndarray, probabilities: np.ndarray, tau: float, min_size: int
) -> np.ndarray:
    selected = np.r_[False, probabilities >= tau]
    components, _ = ndi.label(selected[labels])
    keep = np.bincount(components.ravel()) >= min_size
    keep[0] = False
    return keep[components]


def restore_mask(
    mask: np.ndarray, canonical_shape: tuple[int, ...], original: nib.Nifti1Image
) -> nib.Nifti1Image:
    mask = resize(mask, canonical_shape, order=0)
    ras = orientations.axcodes2ornt(("R", "A", "S"))
    original_axes = orientations.io_orientation(original.affine)
    transform = orientations.ornt_transform(ras, original_axes)
    mask = orientations.apply_orientation(mask, transform)

    result = nib.Nifti1Image(mask, original.affine)
    result.set_qform(*original.get_qform(coded=True))
    result.set_sform(*original.get_sform(coded=True))
    result.header.set_xyzt_units(*original.header.get_xyzt_units())
    return result


class LightML:
    description = (
        "LightGBM определяет область печени, XGBoost классифицирует "
        "3D-супервоксели. На каждом этапе усредняются предсказания пяти моделей."
    )

    def __init__(self, models_dir: Path):
        self.stage1 = joblib.load(models_dir / "stage1_liver_roi_5fold.joblib")
        self.stage2 = joblib.load(models_dir / "final_stage2_5fold.joblib")
        for model in self.stage2["models"]:
            model.set_params(device="cpu")

    def find_roi(self, ct: np.ndarray) -> np.ndarray:
        shape = tuple(max(1, size // 2) for size in ct.shape)
        coarse = resize(ct.astype(np.float32), shape, order=1)
        coarse = np.clip(coarse, *self.stage1["hu_clip"]).astype(np.int16)
        body = (coarse >= -150) & (coarse <= 250)
        if body.sum() < 500:
            body = coarse > -200

        probability = np.zeros(shape, dtype=np.float32)
        if body.any():
            features = voxel_features(coarse, body)
            models = self.stage1["models"].values()
            probability[body] = np.mean(
                [model.predict_proba(features)[:, 1] for model in models], axis=0
            )
        roi = liver_region(probability, self.stage1["prob_thresh"], self.stage1["dilate_iters_4mm"])
        return resize(roi.astype(np.uint8), ct.shape, order=0).astype(bool)

    def predict_crop(self, ct: np.ndarray, roi: np.ndarray) -> np.ndarray:
        labels, features = supervoxel_features(ct, roi)
        features = features[self.stage2["feature_cols"]]
        probabilities = np.mean(
            [model.predict_proba(features)[:, 1] for model in self.stage2["models"]], axis=0
        )
        return tumor_mask(labels, probabilities, self.stage2["tau"], self.stage2["min_vol_vox"])

    def predict(self, image: nib.Nifti1Image) -> nib.Nifti1Image:
        canonical = nib.as_closest_canonical(image)
        shape = resampled_shape(canonical)
        if min(shape) < 4 or math.prod(shape) > 64_000_000:
            raise InvalidScan("Размеры КТ после пересчёта на шаг 2 мм не подходят для light_ml")

        ct = resize(canonical.get_fdata(dtype=np.float32, caching="unchanged"), shape, order=1)
        ct = np.clip(ct, *self.stage1["hu_clip"]).astype(np.int16)
        roi = self.find_roi(ct)

        # К области печени добавляем по два вокселя с каждой стороны.
        bounds = ndi.find_objects(roi, max_label=1)[0]
        crop = tuple(slice(max(0, part.start - 2), part.stop + 2) for part in bounds)
        mask = np.zeros(shape, dtype=np.uint8)
        mask[crop] = self.predict_crop(ct[crop], roi[crop])
        return restore_mask(mask, canonical.shape, image)
