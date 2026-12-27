"""Original historical trainer with a CPU, training-loader-only input intervention."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

from fda_pair import active, transfer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'prep'))
OLD_SHA = '0e61f421f7639855bf148ccbc6cb0f1ebbdfbc3744f512eacb735017afa67121'


def array_sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def install_historical():
    path = ROOT / 'prep/fda_frozen_train_20261020.py'
    if hashlib.sha256(path.read_bytes()).hexdigest() != OLD_SHA:
        raise ValueError('Historical trainer bytes changed')
    spec = importlib.util.spec_from_file_location('train_dac_npu', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules['train_dac_npu'] = module
    spec.loader.exec_module(module)
    return module


class Loader:
    def __init__(self, loader, torch, out, stream):
        self.loader, self.torch, self.out, self.stream = loader, torch, out, stream
        self.epoch = 0
        self.saved = False
        self.calls = 0
        self.active_images = 0

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        self.epoch += 1
        mean = np.array([.485, .456, .406], np.float64)[:, None, None]
        std = np.array([.229, .224, .225], np.float64)[:, None, None]
        ds = self.loader.dataset
        for step, batch in enumerate(self.loader):
            q, s, ids, labels = batch
            original_s = s.numpy()
            original_q = q.numpy()
            changed = original_s.copy()
            rows = list(ds.samples[step * 8:(step + 1) * 8])
            records = []
            for j, row in enumerate(rows):
                if int(ids[j]) != ds.cell[row] or int(labels[j]) != ds.cls[row]:
                    raise ValueError('Original row/label identity drift')
                chosen = active(self.epoch, row)
                rec = dict(row=int(row), satellite=ds.sat[row], ir=ds.ground[row],
                           cell=int(ids[j]), active=chosen, source_sha256=array_sha(original_s[j]),
                           donor_sha256=array_sha(original_q[j]))
                if chosen:
                    source = original_s[j].astype(np.float64) * std + mean
                    donor = original_q[j].astype(np.float64) * std + mean
                    raw, info = transfer(source, donor)
                    changed[j] = ((raw - mean) / std).astype(np.float32)
                    rec.update(info)
                    if not self.saved:
                        np.savez(self.out / 'first_actual_pair.npz', source_normalized=original_s[j],
                                 donor_normalized=original_q[j], source=source, donor=donor,
                                 raw=raw, output_normalized=changed[j], epoch=self.epoch, row=row)
                        self.saved = True
                    self.active_images += 1
                rec['output_sha256'] = array_sha(changed[j])
                records.append(rec)
            self.calls += 1
            self.stream.write(json.dumps(dict(call=self.calls, epoch=self.epoch, step=step,
                                              records=records), allow_nan=False) + '\n')
            self.stream.flush()
            yield q, self.torch.from_numpy(changed), ids, labels


def main():
    train = install_historical()
    from strong_dac_repeat import command
    import train_branch_balanced_dsa as branch
    args = sys.argv[1:]
    out = Path(args[args.index('--out') + 1])
    data = Path(args[args.index('--data') + 1])
    if args != command(data, out)[2:]:
        raise ValueError('Original strong42 command changed')
    out.mkdir(exist_ok=False)
    old_loader, old_backward = train.DataLoader, train.backward_unscaled
    loaders, checks = [], []
    with (out / 'fda_batches.jsonl').open('x') as stream, (out / 'finite_calls.jsonl').open('x') as safe:
        def factory(*a, **k):
            if loaders:
                raise ValueError('Unexpected second training loader')
            value = Loader(old_loader(*a, **k), train.torch, out, stream)
            loaders.append(value)
            return value

        def backward(loss, params, scale):
            params = list(params)
            if scale != 65536 or not bool(train.torch.isfinite(loss).all().item()):
                raise ValueError('Nonfinite original total loss or scale drift')
            old_backward(loss, params, scale)
            grads = [p.grad for p in params if p.grad is not None]
            finite = bool(grads) and bool(train.torch.stack([train.torch.isfinite(g).all() for g in grads]).all().item())
            checks.append(finite)
            safe.write(json.dumps(dict(call=len(checks), loss=float(loss.item()),
                                       finite_before_clip=finite, gradient_tensors=len(grads))) + '\n')
            safe.flush()
            if not finite:
                raise ValueError('Nonfinite unscaled task gradient')

        train.DataLoader, train.backward_unscaled = factory, backward
        complete = False
        try:
            branch.main()
            if len(loaders) != 1 or loaders[0].epoch != 40 or loaders[0].calls != 1520 or len(checks) != 1520:
                raise ValueError('Incomplete original full-fit budget')
            complete = True
        finally:
            train.DataLoader, train.backward_unscaled = old_loader, old_backward
            value = dict(complete=complete, finite_calls=len(checks),
                         epochs=loaders[0].epoch if loaders else 0,
                         batch_calls=loaders[0].calls if loaders else 0,
                         active_images=loaders[0].active_images if loaders else 0,
                         new_parameters=0, extra_encoder_forwards=0, beta=.01,
                         no_clipping=True, deterministic_private_schedule=True,
                         independent_optimizer_counter=False)
            with (out / 'fda_receipt.json').open('x') as f:
                json.dump(value, f, indent=2)


if __name__ == '__main__':
    main()
