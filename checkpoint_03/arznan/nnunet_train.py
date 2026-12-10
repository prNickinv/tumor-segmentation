"""Общий протокол для всех вариантов 2D nnU-Net на Task03 Liver."""

import fcntl
import json
import time
from itertools import combinations

import numpy as np
import torch

import nnunet_data as data
from augmentations import augment_nn
from nnunet_2d import UNet, loss

out = data.root / 'runs'
seed, steps, batch, size = 42, 1800, 4, 512
levels = dict(shift=30, angle=15, noise=10)
variants = {'base': {}}
for n in (1, 2, 3):
    for keys in combinations(levels, n):
        variants['+'.join(keys)] = {k: levels[k] for k in keys}

weak = {
    'weak_noise': dict(sigma_max_hu=4, p=0.1),
    'weak_noise+angle': dict(sigma_max_hu=4, p=0.1, angle=180, p_angle=0.2),
}


def write_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def freeze(path, value):
    if path.exists() and json.loads(path.read_text()) != value:
        raise ValueError(f'План изменился. Выберите другую папку результатов. {path}')
    write_json(path, value)


def training_data():
    scans = []
    for case in data.split['train']:
        data.prepare(case)
        x, y = data.load(case)
        slices = {k: np.flatnonzero([np.any(a == k) for a in y]) for k in (1, 2)}
        scans.append((x, y, {k: z for k, z in slices.items() if z.size}))
    return scans


def patch(scan, rng, foreground):
    x, y, slices = scan
    d, h, w = x.shape
    if foreground and slices:
        label = rng.choice(list(slices))
        z = rng.choice(slices[label])
        cy, cx = divmod(rng.choice(np.flatnonzero(y[z] == label)), w)
        top, left = cy - size // 2, cx - size // 2
    else:
        z = rng.integers(d)
        top, left = (rng.integers(max(0, n - size) + 1) for n in (h, w))

    def start(t, n):
        return (n - size) // 2 if n < size else int(np.clip(t, 0, n - size))

    top, left = start(top, h), start(left, w)
    src = np.s_[z, max(top, 0):top + size, max(left, 0):left + size]
    i, j = max(-top, 0), max(-left, 0)
    dst = np.s_[i:i + min(h, size), j:j + min(w, size)]
    a = np.full((size, size), -1024, dtype='float32')
    b = np.full((size, size), 255, dtype='uint8')
    a[dst], b[dst] = x[src], y[src]
    return a, b


def minibatch(scans, step, aug):
    rng = np.random.default_rng([seed, step])
    xs, ys = [], []
    for i in range(batch):
        x, y = patch(scans[rng.integers(len(scans))], rng, i >= round(batch * 2 / 3))
        noise_rng = np.random.default_rng([seed, step, i, 1])
        x, y = augment_nn(x, y, data.stats(), noise_rng, **aug)
        xs.append(x)
        ys.append(y)
    return torch.from_numpy(np.stack(xs))[:, None], torch.from_numpy(np.stack(ys)).long()


def save(path, state):
    tmp = path.with_suffix('.tmp')
    torch.save(state, tmp)
    tmp.replace(path)


def train(name, scans, device, folder=out, p=0.5, aug=None):
    if aug is None:
        aug = dict(variants[name], p=p)
    weights = folder / f'{name}.pt'
    if weights.exists():
        return
    torch.manual_seed(seed)
    model = UNet().to(device, memory_format=torch.channels_last).train()
    opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.99, nesterov=True, weight_decay=3e-5)
    checkpoint = folder / f'{name}.resume.pt'
    start = 0
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        start = state['step']
        del state
    print(f'{name} | {device} | {start}/{steps}', flush=True)
    t = time.monotonic()
    for i in range(start, steps):
        lr = 0.01 * (1 - i / steps) ** 0.9
        opt.param_groups[0]['lr'] = lr
        x, y = minibatch(scans, i, aug)
        opt.zero_grad(set_to_none=True)
        value = loss(model(x.to(device)), y.to(device))
        value.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 12, error_if_nonfinite=True)
        opt.step()
        step = i + 1
        if step == start + 1 or step % 25 == 0 or step == steps:
            v = value.item()
            if not np.isfinite(v):
                raise FloatingPointError(f'{name} {step}: {v}')
            sec = (time.monotonic() - t) / (step - start)
            print(f'{name} {step}/{steps} loss={v:.4f} lr={lr:.6f} {sec:.2f} s/step', flush=True)
            write_json(folder / 'status.json', dict(stage='train', variant=name, step=step,
                                                steps=steps, loss=v, seconds_per_step=sec))
        if step == 1 or step % 100 == 0:
            save(checkpoint, dict(step=step, model=model.state_dict(), optimizer=opt.state_dict()))
    save(weights, model.state_dict())
    checkpoint.unlink(missing_ok=True)


def score_model(name, group, device, folder=out):
    from nnunet_eval import evaluate

    cases = data.split['validation' if group == 'validation' else 'final_test']
    write_json(folder / 'status.json', dict(stage=group, variant=name, cases=len(cases)))
    model = UNet().to(device, memory_format=torch.channels_last)
    model.load_state_dict(torch.load(folder / f'{name}.pt', map_location='cpu', weights_only=True))
    evaluate(model.eval(), device, cases, folder / group / f'{name}.csv', data.stats())
    return cases


def evaluate_group(name, group, device):
    from nnunet_eval import summary

    cases = score_model(name, group, device)
    table = summary(out, list(variants), group, cases)
    print(table.round(4).to_string(index=False), flush=True)
    return table


def run(refresh=None):
    out.mkdir(parents=True, exist_ok=True)
    for group in ('validation', 'test'):
        (out / group).mkdir(exist_ok=True)
    with (out / 'run.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print('Обучение уже запущено. Ход эксперимента в', out)
            return
        device = 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'
        freeze(out / 'plan.json', dict(model='2D nnU-Net MSD Liver', seed=seed, steps=steps,
               batch=batch, size=size, variants=variants, probability=0.5, split=data.split,
               normalization=data.stats(), optimizer='SGD Nesterov 0.99, wd 3e-5, poly 0.01 power 0.9'))
        print('Устройство', device, 'PyTorch', torch.__version__, flush=True)
        write_json(out / 'status.json', dict(stage='preparing', device=device))
        scans = None
        for name in variants:
            if scans is None and not (out / f'{name}.pt').exists():
                scans = training_data()
            train(name, scans, device)
            val = evaluate_group(name, 'validation', device)
            if refresh:
                refresh()
        assert len(val) == len(variants)
        best = val.query("variant != 'base'").sort_values('Dice', ascending=False, kind='stable').iloc[0].variant
        freeze(out / 'selection.json', dict(best_augmentation_on_validation=best, test_variants=list(variants)))
        for name in variants:
            test = evaluate_group(name, 'test', device)
            if refresh:
                refresh()
        assert len(test) == len(variants)
        write_json(out / 'status.json', dict(stage='done', best_augmentation_on_validation=best))
        if refresh:
            refresh()
        print('Готово', out, flush=True)


def run_p30(refresh=None):
    from nnunet_eval import compare_probability

    folder = out / 'p30'
    folder.mkdir(exist_ok=True)
    name = 'shift+angle+noise'
    plan = json.loads((out / 'plan.json').read_text())
    assert plan['probability'] == 0.5 and plan['variants'][name] == variants[name]
    assert plan['split'] == data.split and plan['normalization'] == data.stats()
    assert [plan[k] for k in ('seed', 'steps', 'batch', 'size')] == [seed, steps, batch, size]
    with (folder / 'run.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print('Этап 30% уже запущен.')
            return
        freeze(folder / 'plan.json', dict(plan, probability=0.3, variants={name: variants[name]},
                                        compare_with=['base', name]))
        device = 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'
        if not (folder / f'{name}.pt').exists():
            print('Окно, поворот и шум, p = 0.30 для каждого', flush=True)
            train(name, training_data(), device, folder, p=0.3)
        for group in ('validation', 'test'):
            cases = score_model(name, group, device, folder)
            table = compare_probability(out, name, group, cases)
            print(table.round(5).to_string(index=False), flush=True)
            if group == 'test':
                write_json(folder / 'status.json', dict(stage='done'))
            if refresh:
                refresh()


def run_weak(refresh=None):
    from nnunet_eval import read, save as save_csv, summary

    folder = out / 'weak'
    val = folder / 'validation'
    val.mkdir(parents=True, exist_ok=True)
    plan = json.loads((out / 'plan.json').read_text())
    assert plan['split'] == data.split and plan['normalization'] == data.stats()
    assert [plan[k] for k in ('seed', 'steps', 'batch', 'size')] == [seed, steps, batch, size]
    with (folder / 'run.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print('Обучение со слабым шумом уже запущено.')
            return
        plan.pop('probability')
        freeze(folder / 'plan.json', dict(plan, variants=weak, evaluate=['validation'],
                                        controls=['base', 'noise'], noise_after_normalization=True))
        cases = data.split['validation']
        for name in ('base', 'noise'):
            scores = read(out / 'validation' / f'{name}.csv', cases).loc[cases]
            save_csv(scores.reset_index(), val / f'{name}.csv')
        device = 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'
        scans = None
        for name, aug in weak.items():
            if scans is None and not (folder / f'{name}.pt').exists():
                scans = training_data()
            train(name, scans, device, folder, aug=aug)
            score_model(name, 'validation', device, folder)
            table = summary(folder, ['base', 'noise', *weak], 'validation', cases)
            print(table.round(5).to_string(index=False), flush=True)
            if len(table) == 4:
                write_json(folder / 'status.json', dict(stage='done'))
            if refresh:
                refresh()


if __name__ == '__main__':
    run()
