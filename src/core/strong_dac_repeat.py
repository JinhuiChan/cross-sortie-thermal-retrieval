"""Frozen reference commands and descriptive, not inferential, checks."""
import math
import re
import statistics
import hashlib
import zipfile


def payload_digest(path):
    """Compare stored payloads within a run, ignoring archive naming metadata."""
    h = hashlib.sha256()
    with zipfile.ZipFile(path) as archive:
        entries = {}
        roots = set()
        for name in archive.namelist():
            root, sep, relative = name.partition('/')
            if not sep or not relative or name.endswith('/'):
                raise ValueError('Unexpected checkpoint archive entry')
            roots.add(root)
            if relative == '.data/serialization_id':
                continue
            if relative in entries:
                raise ValueError('Duplicate checkpoint entry')
            entries[relative] = name
        if len(roots) != 1 or 'data.pkl' not in entries or not any(
                k.startswith('data/') for k in entries):
            raise ValueError('Missing checkpoint payload')
        for relative in sorted(entries):
            data = archive.read(entries[relative])
            label = relative.encode()
            h.update(len(label).to_bytes(8, 'big'))
            h.update(label)
            h.update(len(data).to_bytes(8, 'big'))
            h.update(data)
    return h.hexdigest()


def command(data, out):
    return ['/usr/bin/python3', 'prep/train_branch_balanced_dsa.py',
            '--branch-dsa', 'off', '--backward-scale', '65536', '--data', str(data),
            '--out', str(out), '--seed', '42', '--img-size', '384', '--batch-size', '8',
            '--epochs', '40', '--eval-every', '5', '--num-workers', '4',
            '--backbone', 'convnext', '--dsa', 'mse', '--label', 'ir',
            '--eval-xacc', '0', '--grad-every', '0', '--diag-eval-guard', '1']


def validate_log(text, reference):
    def cfg(t):
        lines = [l[l.index('[CFG]')+5:] for l in t.splitlines() if '[CFG]' in l]
        if len(lines) != 1:
            raise ValueError('One configuration line required')
        fields = dict(re.findall(r'(\w+)=([^\s]+)', lines[0]))
        fields.pop('out', None)
        return fields

    guards = lambda t: [l[l.index('[GUARD]'):] for l in t.splitlines() if '[GUARD]' in l]
    if cfg(text) != cfg(reference) or cfg(text).get('seed') != '42':
        raise ValueError('Configuration drift')
    gs = guards(text)
    if len(gs) != 56 or gs != guards(reference):
        raise ValueError('Guard drift or incomplete run')
    if [int(x) for x in re.findall(r'\[epoch (\d+)/40\]', text)] != list(range(1, 41)):
        raise ValueError('Not exactly forty completed epochs')
    if not re.search(r'\[BUDGET\] n_epoch_samples=306 steps/epoch=38 total_updates=1520', text):
        raise ValueError('Budget changed')
    if not re.search(r'(?m)^DONE best_sat2drone_mAP=', text):
        raise ValueError('Missing terminal training record')
    return len(gs)


def describe(values):
    if len(values) != 3 or not all(math.isfinite(x) for x in values):
        raise ValueError('Exactly three finite same-seed values required')
    return dict(values=list(values), deltas_from_archived_pp=[x-values[0] for x in values],
                mean=statistics.mean(values), range_pp=max(values)-min(values),
                sample_sd_pp=statistics.stdev(values), population_noise_bound=False)
