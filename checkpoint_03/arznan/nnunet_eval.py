"""Dice опухоли по целым КТ и парное сравнение с обучением без аугментаций."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

if __package__:
    from . import nnunet_data as data
else:
    import nnunet_data as data


def save(table, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile('w', dir=path.parent, delete=False) as tmp:
        table.to_csv(tmp, index=False)
    Path(tmp.name).replace(path)


def read(path, cases):
    if not path.exists():
        return pd.Series(dtype=float, name='Dice', index=pd.Index([], name='case'))
    scores = pd.read_csv(path, dtype={'case': str}, float_precision='round_trip').set_index('case')['Dice']
    if not scores.index.is_unique or not scores.index.isin(cases).all() or not scores.between(0, 1).all():
        raise ValueError(f'Проверьте пациентов и Dice в {path}')
    return scores


def padding(n):
    extra = max(512, (n + 127) // 128 * 128) - n
    return extra // 2, extra - extra // 2


@torch.inference_mode()
def evaluate(model, device, cases, folder, stats):
    path = Path(folder)
    cases = list(cases)
    if not cases or len(set(cases)) != len(cases):
        raise ValueError('Нужен непустой список уникальных КТ')
    scores = read(path, cases)
    model.eval().float()
    for case in cases:
        if case in scores:
            continue
        data.prepare(case)
        volume, _ = data.load(case)
        truth, iy, ix = data.reference(case)
        depth, h, w = volume.shape
        left, right = padding(w)
        top, bottom = padding(h)
        hits = total = 0
        for z in range(0, depth, 8):
            x = data.normalize(volume[z:z + 8], stats)
            x = torch.as_tensor(x, device=device, dtype=torch.float32)[:, None]
            logits = model(F.pad(x, (left, right, top, bottom)))[0]
            logits = logits[:, :, top:top + h, left:left + w]
            if not torch.isfinite(logits).all():
                raise ValueError(f'Некорректный выход сети на {case}, срез {z}')
            pred = (logits.argmax(1) == 2).cpu().numpy()[:, iy[:, None], ix]
            target = truth[z:z + 8]
            hits += (pred & target).sum()
            total += pred.sum() + target.sum()
        scores.loc[case] = 2 * hits / total if total else 1.
        save(scores.reset_index(), path)
        print(f'{path.parent.name}/{path.stem} {len(scores)}/{len(cases)} {case} Dice={scores[case]:.4f}', flush=True)
    return scores.loc[cases].reset_index()


def summary(out, variants, group, cases):
    folder = Path(out) / group
    cases = list(cases)
    if not cases or len(set(cases)) != len(cases) or variants[0] != 'base':
        raise ValueError('Проверьте список КТ и наличие base первым вариантом')
    scores = pd.DataFrame(index=pd.Index(cases, name='case'))
    for name in variants:
        values = read(folder / f'{name}.csv', cases)
        if len(values) == len(cases):
            scores[name] = values
    rows = []
    delta = pd.DataFrame(index=scores.index)
    if 'base' in scores:
        delta = scores.sub(scores['base'], axis=0)
        samples = np.random.default_rng(42).integers(len(cases), size=(10000, len(cases)))
        for name in scores:
            d = delta[name].to_numpy()
            low, high = np.quantile(d[samples].mean(axis=1), [0.025, 0.975])
            rows.append([name, scores[name].mean(), d.mean(), (d > 0).sum(), (d == 0).sum(),
                         (d < 0).sum(), low, high])
    table = pd.DataFrame(rows, columns=['variant', 'Dice', 'delta', 'better', 'same', 'worse', 'ci_low', 'ci_high'])
    save(delta.reset_index(), folder / 'delta_by_case.csv')
    save(table, folder / 'summary.csv')
    return table


def compare_probability(out, name, group, cases):
    old, new = out / group, out / 'p30' / group
    files = {'base': old / 'base.csv', 'p50': old / f'{name}.csv', 'p30': new / f'{name}.csv'}
    scores = pd.DataFrame({k: read(path, cases).loc[cases] for k, path in files.items()})
    indices = np.random.default_rng(42).integers(len(cases), size=(10000, len(cases)))
    rows = []
    for ref in ('p50', 'base'):
        d = scores.p30 - scores[ref]
        scores['delta_' + ref] = d
        lo, hi = np.quantile(d.to_numpy()[indices].mean(axis=1), [0.025, 0.975])
        rows.append(dict(reference=ref, Dice_ref=scores[ref].mean(), Dice_30=scores.p30.mean(),
                         delta=d.mean(), better=(d > 0).sum(), same=(d == 0).sum(),
                         worse=(d < 0).sum(), ci_low=lo, ci_high=hi))
    table = pd.DataFrame(rows)
    save(scores.reset_index(), new / 'by_case.csv')
    save(table, new / 'summary.csv')
    return table
