"""Признаки вокселей и супервокселей для light_ml из ноутбука cpt3."""

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.segmentation import slic

SPACING_MM = 2.0


def context_maps(ct: np.ndarray) -> dict[str, np.ndarray]:
    variance = ndi.uniform_filter(ct**2, 3) - ndi.uniform_filter(ct, 3) ** 2
    return {
        "g1": ndi.gaussian_filter(ct, 1),
        "g2": ndi.gaussian_filter(ct, 2),
        "g4": ndi.gaussian_filter(ct, 4),
        "grad1": ndi.gaussian_gradient_magnitude(ct, 1),
        "loc_std": np.sqrt(np.maximum(variance, 0)),
    }


def voxel_features(ct: np.ndarray, body: np.ndarray) -> np.ndarray:
    ct = ct.astype(np.float32)
    values = ct[body]
    maps = context_maps(ct)
    coordinates = [
        np.linspace(0, 1, size, dtype=np.float32)[index]
        for size, index in zip(ct.shape, np.nonzero(body))
    ]
    return np.column_stack(
        [
            values,
            values - np.median(values),
            maps["g1"][body],
            maps["g2"][body],
            maps["g4"][body],
            maps["grad1"][body],
            maps["loc_std"][body],
            *coordinates,
        ]
    )


def supervoxels(relative_hu: np.ndarray, roi: np.ndarray) -> np.ndarray:
    size = int(roi.sum())
    n_segments = min(size, int(np.clip(size // 120, 400, 3000)))
    raw = slic(
        np.clip((relative_hu + 3) / 6, 0, 1),
        mask=roi,
        n_segments=n_segments,
        compactness=0.12,
        sigma=0.5,
        max_num_iter=10,
        start_label=1,
        enforce_connectivity=True,
        channel_axis=None,
    )
    # Строка i в таблице соответствует метке i + 1. Ноль оставляем фону.
    labels = np.zeros(roi.shape, dtype=np.int16)
    valid = roi & (raw > 0)
    if valid.any():
        labels[valid] = np.unique(raw[valid], return_inverse=True)[1] + 1
    else:
        labels[roi] = 1
    return labels


def neighbor_features(labels: np.ndarray, features: pd.DataFrame) -> pd.DataFrame:
    # Соседи имеют общую грань хотя бы по одной из трёх осей.
    edges = []
    for axis in range(3):
        grid = np.moveaxis(labels, axis, 0)
        left, right = grid[:-1], grid[1:]
        valid = (left > 0) & (right > 0) & (left != right)
        edges.append(np.column_stack([left[valid], right[valid]]))

    pairs = np.vstack(edges) - 1
    src, dst = np.unique(np.vstack([pairs, pairs[:, ::-1]]), axis=0).T
    degree = np.bincount(src, minlength=len(features)).astype(np.float32)
    result: dict[str, np.ndarray] = {"nbr_degree": degree}
    for name in ("hu_rel_mean", "grad1_mean", "loc_std_mean"):
        values = features[name].to_numpy()
        total = np.bincount(src, weights=values[dst], minlength=len(features))
        mean = total.astype(np.float32) / np.maximum(degree, 1)
        mean[degree == 0] = values[degree == 0]
        result[f"{name}_nbr_mean"] = mean
        result[f"{name}_diff_nbr_mean"] = values - mean

    hu = features["hu_rel_mean"].to_numpy()
    low = np.full_like(hu, np.inf)
    high = np.full_like(hu, -np.inf)
    np.minimum.at(low, src, hu[dst])
    np.maximum.at(high, src, hu[dst])
    result["hu_rel_diff_nbr_min"] = np.where(degree > 0, hu - low, 0)
    result["hu_rel_diff_nbr_max"] = np.where(degree > 0, hu - high, 0)
    return pd.DataFrame(result)


def supervoxel_features(ct: np.ndarray, roi: np.ndarray) -> tuple[np.ndarray, pd.DataFrame]:
    hu = np.clip(ct, -150, 250).astype(np.float32)
    q25, median, q75 = np.percentile(hu[roi], [25, 50, 75])
    iqr = max(float(q75 - q25), 10.0)
    relative = (hu - float(median)) / iqr
    labels = supervoxels(relative, roi)
    mask = labels > 0
    ids = labels[mask] - 1
    counts = np.bincount(ids)
    data = {
        "sv_vox_count": counts.astype(np.int32),
        "sv_vol_cm3": (counts * SPACING_MM**3 / 1000).astype(np.float32),
        "pat_liver_med_hu": np.float32(median),
        "pat_liver_iqr_hu": np.float32(iqr),
    }

    maps = context_maps(relative)
    maps["hu_clip"] = hu
    maps["hu_rel"] = relative
    maps["dog12"] = maps["g1"] - maps["g2"]
    maps["dog24"] = maps["g2"] - maps["g4"]
    maps["dist_mm"] = (ndi.distance_transform_edt(roi) * SPACING_MM).astype(np.float32)
    for name, image in maps.items():
        values = image[mask]
        mean = (np.bincount(ids, weights=values) / counts).astype(np.float32)
        variance = np.bincount(ids, weights=values**2) / counts - mean**2
        data[f"{name}_mean"] = mean
        data[f"{name}_std"] = np.sqrt(np.maximum(variance, 0)).astype(np.float32)

    order = np.argsort(ids, kind="stable")
    cuts = np.cumsum(counts)[:-1]
    for name in ("hu_rel", "hu_clip"):
        groups = np.split(maps[name][mask][order], cuts)
        quantiles = [np.quantile(group, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]) for group in groups]
        names = ["min", "q10", "q25", "med", "q75", "q90", "max"]
        for suffix, column in zip(names, np.asarray(quantiles, dtype=np.float32).T):
            data[f"{name}_{suffix}"] = column

    for axis, coords, size in zip("xyz", np.nonzero(mask), labels.shape):
        center = np.bincount(ids, weights=coords / max(1, size - 1)) / counts
        data[f"c{axis}_norm"] = center.astype(np.float32)

    features = pd.DataFrame(data)
    return labels, features.join(neighbor_features(labels, features))
