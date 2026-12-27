"""Array-only fixed FDA adaptation; no framework or global RNG dependencies."""
import hashlib
import math

import numpy as np


def active(epoch, row):
    if type(epoch) is not int or type(row) is not int or not 1 <= epoch <= 40 or row < 0:
        raise ValueError('Invalid original training epoch/row')
    return hashlib.sha256(('FDA42:%d:%d' % (epoch, row)).encode('ascii')).digest()[0] < 128


def transfer(source, donor):
    a, b = np.asarray(source), np.asarray(donor)
    if a.shape != b.shape or a.ndim != 3 or a.shape[0] != 3 or min(a.shape[-2:]) < 100:
        raise ValueError('Matching CHW RGB arrays, at least100pixels, required')
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Nonfinite input')
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    fa, fb = np.fft.fft2(a), np.fft.fft2(b)
    amp = np.fft.fftshift(np.abs(fa), axes=(-2, -1))
    target = np.fft.fftshift(np.abs(fb), axes=(-2, -1))
    h, w = a.shape[-2:]
    radius = int(np.floor(min(h, w) * .01))
    ys, xs = slice(h // 2 - radius, h // 2 + radius + 1), slice(w // 2 - radius, w // 2 + radius + 1)
    amp[:, ys, xs] = target[:, ys, xs]
    changed = np.fft.ifftshift(amp, axes=(-2, -1)) * np.exp(1j * np.angle(fa))
    inverse = np.fft.ifft2(changed)
    imag = float(np.max(np.abs(inverse.imag)))
    value = inverse.real
    if not np.isfinite(value).all() or imag > 1e-10 or value.min() < -1 or value.max() > 2:
        raise ValueError('Fixed finite/range/imaginary safety limit failed')
    return value, dict(radius=radius, min=float(value.min()), max=float(value.max()),
                       imaginary_max=imag, outside_unit_fraction=float(np.mean((value < 0) | (value > 1))))


def gate(candidate, reference):
    return all(math.isfinite(float(x[k])) for x in (candidate, reference) for k in ('mAP', 'R@1')) and (
        candidate['mAP'] - reference['mAP'] >= 1 and candidate['R@1'] >= reference['R@1'])


def rank_metrics(orders, positives):
    if len(orders) != len(positives) or not len(orders):
        raise ValueError('Empty or unmatched query protocol')
    aps, tops = [], []
    size = len(orders[0])
    for order, pos in zip(orders, positives):
        if len(order) != size or any(type(x) is not int for x in order) or sorted(order) != list(range(size)):
            raise ValueError('Not a complete gallery permutation')
        pos = set(pos)
        if not pos or not pos.issubset(set(range(size))):
            raise ValueError('Invalid positives')
        hits, area = 0, 0.
        for n, g in enumerate(order, 1):
            if g in pos:
                hits += 1
                area += hits / n
        aps.append(area / len(pos))
        tops.append(int(order[0] in pos))
    return {'mAP': float(np.mean(aps)) * 100, 'R@1': float(np.mean(tops)) * 100, 'ap': aps}
