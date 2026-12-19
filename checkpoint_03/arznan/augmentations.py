"""Аугментации КТ в HU. Оси среза идут последними, маска содержит метки классов."""

import numpy as np
from scipy.ndimage import rotate


def window(x, center=50, width=300):
    if width <= 0:
        raise ValueError("Ширина окна должна быть положительной")
    x = np.asarray(x, dtype=np.float32)
    return np.clip((x - float(center)) / float(width) + 0.5, 0, 1)


def rotate_pair(x, mask, angle):
    opts = dict(angle=angle, axes=(-2, -1), reshape=False, prefilter=False)
    x = rotate(np.asarray(x, dtype=np.float32), order=1, cval=-1024, **opts)
    return x, rotate(mask, order=0, cval=0, **opts)


def add_noise(x, sigma, rng):
    return np.asarray(x, dtype=np.float32) + float(sigma) * rng.standard_normal(x.shape, dtype=np.float32)


def augment(x, mask, rng, shift=0, angle=0, noise=0, p=0.5):
    """shift задаёт разброс центра и полуширины в HU, angle — предел в градусах, noise — σ в HU."""
    if x.shape != mask.shape or x.ndim not in (2, 3):
        raise ValueError("Нужны одинаковые размеры КТ и маски [H,W] или [D,H,W]")
    if not (0 <= shift < 150 and 0 <= p <= 1 and noise >= 0 and angle >= 0):
        raise ValueError("Проверьте диапазоны аугментаций")
    w, r, n = rng.random(3) < p
    dc, dh, turn = rng.uniform(-1, 1, 3)
    if angle and r:
        x, mask = rotate_pair(x, mask, angle * turn)
    if noise and n:
        x = add_noise(x, noise, rng)
    delta = shift if w else 0
    return window(x, 50 + delta * dc, 300 + 2 * delta * dh), mask


def augment_nn(x, mask, stats, rng, shift=0, angle=0, noise=0, p=0.5,
               p_angle=None, sigma_max_hu=0):
    """Окно и шум в HU, поворот в градусах. Метка 255 обозначает отступ."""
    w, r, n = rng.random(3) < (p, p if p_angle is None else p_angle, p)
    dc, dh, turn = rng.uniform(-1, 1, 3)
    x = np.asarray(x, dtype=np.float32)
    if angle and r:
        opts = dict(angle=angle * turn, reshape=False, prefilter=False)
        x = rotate(x, order=1, cval=-1024, **opts)
        mask = rotate(mask, order=0, cval=255, **opts)
    if noise and n:
        x = add_noise(x, noise, rng)

    lo, hi = stats['low'], stats['high']
    if shift and w:
        half = (hi - lo) / 2
        if shift >= half:
            raise ValueError('Сдвиг должен быть меньше половины ширины окна')
        center = (hi + lo) / 2
        x = center + (x - center - shift * dc) * (half / (half + shift * dh))
    x = (np.clip(x, lo, hi) - stats['mean']) / stats['std']
    if sigma_max_hu and n:
        sigma = rng.uniform(0, sigma_max_hu) / stats['std']
        x = add_noise(x, sigma, rng)
    return np.where(mask == 255, 0, x).astype('float32'), np.where(mask == 255, 0, mask)
