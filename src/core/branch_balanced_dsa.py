"""Keep DAC's original DSA and separately normalize its projected block."""

import torch


def make_balanced_dsa(original_class, raw_channels=1024, extra_weight=1.0, log_every=0):
    if raw_channels <= 0 or extra_weight < 0:
        raise ValueError('Invalid channel split or extra weight')

    class BranchBalancedDSA(original_class):
        def forward(self, a, b, scale):
            if self.if_infoNCE:
                raise ValueError('Only the original cosine DSA mode is supported')
            if a.ndim != 3 or a.shape != b.shape or a.shape[1] <= raw_channels:
                raise ValueError('Expected equal B x (raw+projected) x spatial tensors')
            base = super().forward(a, b, scale)
            if extra_weight == 0:
                return base
            # Materialize channels without an offset view in the backward path.
            index = torch.arange(raw_channels, a.shape[1], device=a.device)
            projected = super().forward(a.index_select(1, index), b.index_select(1, index), scale)
            self.last_components = torch.stack((base.detach(), projected.detach()))
            self.calls = getattr(self, 'calls', 0) + 1
            if log_every and self.calls % log_every == 0:
                values = self.last_components.cpu().tolist()
                print('[branch-dsa] call=%d original=%.8g projected=%.8g' %
                      (self.calls, values[0], values[1]), flush=True)
            return base + extra_weight * projected

    return BranchBalancedDSA
