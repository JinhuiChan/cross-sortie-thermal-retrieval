"""Run the archived trainer with Ascend runtime compatibility settings."""

import functools
import runpy
import sys
from pathlib import Path

import torch
import torch_npu  # Registers the Ascend backend.


def configure_runtime(fda):
    """Preserve trainer inputs while using supported NPU runtime operations."""
    torch.nn.utils.clip_grad_value_ = functools.partial(
        torch.nn.utils.clip_grad_value_, foreach=False
    )
    install_original = fda.install_historical

    def install():
        trainer = install_original()
        loader_original = trainer.DataLoader

        def loader(*args, **kwargs):
            # Host-to-device copies faulted with the pinned buffers on this build.
            kwargs["pin_memory"] = False
            return loader_original(*args, **kwargs)

        trainer.DataLoader = loader
        return trainer

    fda.install_historical = install
    print("[ASCEND] Unpinned host batches; scalar gradient clipping", flush=True)


def main():
    project = Path(__file__).resolve().parent / "cross_modal_retrieval"
    trainer = project / "source_spatial_scope_20261028" / "train.py"
    sys.path[:0] = [str(trainer.parent), str(project / "fda_pair_20261020")]
    sys.argv[0] = str(trainer)

    import train_fda_pair as fda

    configure_runtime(fda)
    runpy.run_path(str(trainer), run_name="__main__")


if __name__ == "__main__":
    main()
