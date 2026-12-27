"""Fixed loss scaling, with parameter gradients restored before clipping/step."""

import math


def backward_unscaled(loss, parameters, scale=1.0):
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError('Backward scale must be positive and finite')
    if scale == 1:
        loss.backward()
        return
    (loss * scale).backward()
    for parameter in parameters:
        if parameter.grad is not None:
            parameter.grad.div_(scale)
