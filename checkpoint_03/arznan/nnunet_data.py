"""Подготовка Task03 Liver для 2D nnU-Net. Порядок осей в кэше Z, Y, X."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

import nibabel as nib
import numpy as np
from scipy.ndimage import zoom

root = Path(__file__).resolve().parent
raw = Path(os.environ.get('TASK03_LIVER', root / 'Task03_Liver')).expanduser()
cache = root / 'runs/cache'
split_file = Path(__file__).with_name('liver_split.json')
split = json.loads(split_file.read_text())
fix = json.loads((root / 'ircad_geometry_corrections.json').read_text())['cases']
assert list(map(len, (split['train'], split['validation'], split['final_test']))) == [60, 15, 56]
assert len(set(sum(split.values(), []))) == 131


def images(case):
    x, y = (nib.load(raw / folder / f'{case}.nii.gz') for folder in ('imagesTr', 'labelsTr'))
    assert x.shape == y.shape and np.allclose(x.affine, y.affine)
    a = x.affine
    if case in fix:
        f = fix[case]
        assert list(x.shape) == f['expected_shape'] and np.allclose(a, f['raw_affine_ras'])
        a = np.array(f['affine_ras'])
    spacing = np.diag(a)[:3]
    assert (spacing > 0).all() and np.allclose(a[:3, :3], np.diag(spacing))
    return x, y, spacing[:2][::-1]


def foreground(case):
    """Каждый десятый воксель печени и опухоли, как в DatasetAnalyzer nnU-Net v1."""
    x, y, spacing = images(case)
    ct, mask = np.asarray(x.dataobj).T, np.asarray(y.dataobj).T
    return spacing, ct[mask > 0][::10].copy()


@lru_cache
def stats():
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / 'stats.json'
    if path.exists():
        s = json.loads(path.read_text())
        assert s['train'] == split['train']
        return s
    with ThreadPoolExecutor(4) as pool:
        spacing, values = zip(*pool.map(foreground, split['train']))
    sy, sx = np.median(spacing, axis=0)
    assert np.isclose(sy, sx)
    hu = np.concatenate(values)
    low, high = np.percentile(hu, [0.5, 99.5])
    s = dict(spacing=float(sy), low=float(low), high=float(high),
             mean=float(hu.mean(dtype=np.float64)), std=float(hu.std(dtype=np.float64)),
             train=split['train'])
    with NamedTemporaryFile('w', dir=cache, delete=False) as tmp:
        json.dump(s, tmp, indent=2)
    Path(tmp.name).replace(path)
    return s


def normalize(x, stats):
    x = np.clip(np.asarray(x, dtype=np.float32), stats['low'], stats['high'])
    return (x - stats['mean']) / stats['std']


def paths(case):
    return cache / f'{case}_ct.npy', cache / f'{case}_mask.npy'


def prepare(case):
    """Меняем только шаг XY. КТ храним в целых HU до аугментации и нормализации."""
    spacing = stats()['spacing']
    x, y, xy = images(case)
    d, h, w = x.shape[::-1]
    shape = np.rint(np.array([h, w]) * xy / spacing).astype(int)
    scale = shape / (h, w)
    for path, img, dtype, order in zip(paths(case), (x, y), ('int16', 'uint8'), (3, 0)):
        if path.exists():
            continue
        volume = np.asarray(img.dataobj).T
        if order == 0:
            assert volume.min() >= 0 and volume.max() <= 2
        with NamedTemporaryFile(dir=cache, delete=False, suffix='.npy') as tmp:
            out = np.lib.format.open_memmap(tmp.name, 'w+', dtype=dtype, shape=(d, *shape.tolist()))
            for z, plane in enumerate(volume):
                zoom(plane, scale, output=out[z], order=order, mode='nearest', grid_mode=True)
            del out, volume
        Path(tmp.name).replace(path)
    return case


def load(case):
    return tuple(np.load(p, mmap_mode='r') for p in paths(case))


def reference(case):
    """Маска опухоли и индексы для возврата меток pred[:, iy[:, None], ix]."""
    _, y, _ = images(case)
    truth = np.asarray(y.dataobj).T == 2
    shape = load(case)[0].shape
    assert truth.shape[0] == shape[0]
    iy, ix = [((np.arange(n) + 0.5) * m / n).astype(int)
              for n, m in zip(truth.shape[1:], shape[1:])]
    return truth, iy, ix


if __name__ == '__main__':
    print(stats(), flush=True)
    with ThreadPoolExecutor(4) as pool:
        for i, case in enumerate(pool.map(prepare, split['train'] + split['validation']), 1):
            print(i, case, load(case)[0].shape, flush=True)
