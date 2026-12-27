"""Standalone wrapper; off executes the unmodified DAC training entry point."""

import argparse
import sys

from branch_balanced_dsa import make_balanced_dsa
import train_dac_npu as train


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--branch-dsa', choices=('off', 'balanced'), default='off')
    options, remaining = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + remaining
    if options.branch_dsa == 'balanced':
        if '--dsa' not in remaining or remaining[remaining.index('--dsa') + 1] != 'mse':
            raise ValueError('This fixed experiment requires explicit --dsa mse')
        train.DSA_loss = make_balanced_dsa(train.DSA_loss, log_every=38)
        print('[branch-dsa] original DSA + projected-block cosine, extra_weight=1.0', flush=True)
    else:
        print('[branch-dsa] off: original training path', flush=True)
    train.main()


if __name__ == '__main__':
    main()
