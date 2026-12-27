"""Scope the inspected official DSA MSE to actual native source positions.

Read-only reference: Ascend-910ProB, 2026-10-28,
<PROJECT_ROOT>/cross_modal_retrieval/baselines/DAC/
sample4geo/loss/DSA_loss.py
SHA256: f755c479c4e20f90754b77cbf8581edf1301319c4f2c9073474abe250979e7f4

The default MSE normalizes each sample separately after transpose/flatten.
Only its final scalar reduction spans samples. The optional InfoNCE branch
couples samples and is unsupported for active exclusion. This helper does not
establish equivalence for modified DSA implementations or qualify any device.
"""


def scoped_dsa(torch, original, f1, f2, scale, foreign, capture=False):
    """Return ``(unweighted_loss, details)`` without backward or RNG operations.

    f1/f2: finite floating tensors of identical nonempty (B,C,N) shape, dtype,
    and device. foreign: bool tensor (B,) on that device, True ONLY at actual
    foreign substitutions. A differentiable/soft mask is invalid. The caller
    preserves the original outer 0.6 coefficient and whole-loss scaling.

    Zero foreign: call original(f1,f2,scale) exactly once and return that exact
    loss object; diagnostics use detached inputs. Active MSE: sum native
    (1-cosine) contributions and divide by the ORIGINAL B, never native count.
    scale is unused in MSE, as in the inspected original. All-foreign zero stays
    connected to both inputs through the same normalized tensors.

    Small diagnostics are Python scalars/lists, with no retained graph. With
    capture=True on an ACTIVE batch only, raw_x/raw_y reference the inputs and
    normalized_x/normalized_y reference the exact live (B,C*N) nodes used by
    DSA. The caller may retain_grad() on those nodes before its normal backward,
    save their gradients, then release these references. No retain_grad(),
    autograd.grad(), backward(), extra original call, or model call occurs here.
    At normalized_x the expected gradient after caller weighting/unscaling is
    -native[:,None] * normalized_y / B * 0.6 (and symmetrically for y).

    base_loss is diagnostic MSE reconstructed from per-pair values on active
    batches; on delegated batches it is the actual original scalar. Reduction
    rounding can differ from the original global sum. Per-pair diagnostics on
    a delegated InfoNCE batch are omitted because its loss is coupled.
    """
    if not isinstance(f1, torch.Tensor) or not isinstance(f2, torch.Tensor):
        raise TypeError('f1 and f2 must be tensors')
    if f1.ndim != 3 or f2.shape != f1.shape or any(s == 0 for s in f1.shape):
        raise ValueError('features must have identical nonempty (B,C,N) shapes')
    if not f1.is_floating_point() or not f2.is_floating_point():
        raise TypeError('features must have floating dtype')
    if f1.dtype != f2.dtype or f1.device != f2.device:
        raise ValueError('feature dtype and device must match')
    if not isinstance(foreign, torch.Tensor):
        raise TypeError('foreign must be a bool tensor')
    if foreign.requires_grad or foreign.dtype != torch.bool:
        raise TypeError('foreign must be bool without requires_grad')
    b, c, n = f1.shape
    if foreign.shape != (b,) or foreign.device != f1.device:
        raise ValueError('foreign must have shape (B,) and match feature device')
    if not isinstance(capture, bool):
        raise TypeError('capture must be bool')
    if not bool(torch.isfinite(f1).all()) or not bool(torch.isfinite(f2).all()):
        raise ValueError('features must be finite, including foreign positions')

    foreign_count = int(foreign.sum().item())
    native = ~foreign
    delegated = foreign_count == 0
    details = {
        'scope': 'exclude_actual_foreign_source_positions',
        'denominator': b,
        'foreign_count': foreign_count,
        'native_count': b - foreign_count,
        'foreign': foreign.detach().cpu().tolist(),
        'native': native.detach().cpu().tolist(),
        'delegated': delegated,
    }
    if delegated:
        loss = original(f1, f2, scale)
        details['base_loss'] = loss.detach().item()
        if getattr(original, 'if_infoNCE', None) is True:
            return loss, details
        # Detached diagnostics cannot replace or modify the original loss graph.
        x, y = f1.detach(), f2.detach()
    else:
        if not hasattr(original, 'if_infoNCE'):
            raise ValueError('original must expose inspected DSA if_infoNCE mode')
        if original.if_infoNCE is True:
            raise ValueError('active masking blocked: InfoNCE couples samples')
        x, y = f1, f2

    # Keep the inspected transpose/reshape order and default normalize eps=1e-12.
    u = torch.nn.functional.normalize(x.transpose(2, 1).reshape(b, c*n), dim=1)
    v = torch.nn.functional.normalize(y.transpose(2, 1).reshape(b, c*n), dim=1)
    cosine = (u * v).sum(dim=1)
    per_pair = 1 - cosine
    kept = per_pair.masked_fill(foreign, 0)
    if not delegated:
        loss = kept.sum() / b
        details['base_loss'] = per_pair.detach().mean().item()
        if capture:
            details.update(raw_x=f1, raw_y=f2, normalized_x=u, normalized_y=v)
    details.update(
        per_pair_cosine=cosine.detach().cpu().tolist(),
        per_pair_base=per_pair.detach().cpu().tolist(),
        per_pair_kept=kept.detach().cpu().tolist(),
    )
    return loss, details
