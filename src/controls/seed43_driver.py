"""Seed-43 replication of the exposure and exposure+DSA conditions."""

import argparse
import collections
import hashlib
import json
import runpy
import sys
from pathlib import Path

HOME = Path(__file__).resolve().parent
ROOT = HOME.parent.parent
ORIGINAL = ROOT / "cross_modal_retrieval"
REPLICA = HOME / "project"
EXPOSURE = "source_exposure_control_20261024"
MASK = "source_spatial_scope_20261028"
FDA = "fda_pair_20261020"
REFERENCE = HOME / "P43_fda_batches.jsonl"
EXPECTED_SHA = "3ec834ead907b22152158ed2e1961116a4af7dc93f00ac9c0cc23f8e89055ef7"
SEED = 43
BATCHES_PER_EPOCH = 38
EPOCHS = 40


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def new_source(source, target, old=None, new=None):
    text = source.read_text(encoding="utf-8")
    if old is not None:
        if text.count(old) != 1:
            raise ValueError(f"Unexpected frozen source in {source}")
        text = text.replace(old, new, 1)
    with target.open("x", encoding="utf-8") as stream:
        stream.write(text)


def create_scope():
    original = ORIGINAL / EXPOSURE
    original_scope = original / "scope.json"
    original_qualification = read_json(original / "cpu_qualification.json")
    if not original_qualification["passed"] or sha(original_scope) != original_qualification["scope_sha256"]:
        raise ValueError("The archived source pool is not authenticated")
    sys.path.insert(0, str(original))
    from source_control import source_active

    scope = read_json(original_scope)
    mapping = scope["mapping"]
    if len(mapping) != 44 or sha(REFERENCE) != EXPECTED_SHA:
        raise ValueError("Unexpected training mapping or archived seed-43 FDA trajectory")
    old_paths = {file["path"]: file["sha256"] for row in scope["selected"] for file in row["files"]}
    for value in mapping.values():
        if sha(Path(value)) != old_paths[value]:
            raise ValueError(f"Mapped source bytes changed: {value}")

    events, seen = [], collections.Counter()
    calls = 0
    with REFERENCE.open(encoding="utf-8") as stream:
        for index, line in enumerate(stream):
            batch = json.loads(line)
            epoch, step = divmod(index, BATCHES_PER_EPOCH)
            if (batch["call"], batch["epoch"], batch["step"]) != (index + 1, epoch + 1, step):
                raise ValueError(f"Seed-43 FDA trajectory drift at call {index + 1}")
            if len(batch["records"]) != 8 or len({row["cell"] for row in batch["records"]}) != 8:
                raise ValueError(f"Invalid batch shape at call {index + 1}")
            for record in batch["records"]:
                satellite = record["satellite"]
                if satellite in mapping and source_active(batch["epoch"], record["row"]):
                    seen[satellite] += 1
                    events.append(
                        dict(
                            epoch=batch["epoch"],
                            row=record["row"],
                            cell=record["cell"],
                            satellite=satellite,
                            foreign=mapping[satellite],
                        )
                    )
            calls += 1
    if calls != EPOCHS * BATCHES_PER_EPOCH or set(seen) != set(mapping):
        raise ValueError("Archived trajectory is incomplete or omits an exposure source")
    scope.update(
        seed=SEED,
        reference_input_log=str(REFERENCE),
        reference_input_log_sha256=EXPECTED_SHA,
        expected_replacements=len(events),
        replacement_events=events,
        independent_final_test=False,
    )
    return scope


def prepare():
    scope = create_scope()
    REPLICA.mkdir()
    (HOME / "datasets").symlink_to(ROOT / "datasets", target_is_directory=True)
    for name in ("prep", FDA):
        (REPLICA / name).symlink_to(ORIGINAL / name, target_is_directory=True)

    exposure = REPLICA / EXPOSURE
    exposure.mkdir()
    for name in ("source_control.py", "batch_guard.py", "resource_snapshot.py"):
        (exposure / name).symlink_to(ORIGINAL / EXPOSURE / name)
    for name in ("train.py", "qualify_replay.py"):
        new_source(ORIGINAL / EXPOSURE / name, exposure / name)
    write_json(exposure / "scope.json", scope)

    mask = REPLICA / MASK
    mask.mkdir()
    (mask / "spatial.py").symlink_to(ORIGINAL / MASK / "spatial.py")
    new_source(
        ORIGINAL / MASK / "train.py",
        mask / "train.py",
        "state['removed']==901",
        "state['removed']==json.loads((oldhome/'scope.json').read_text())['expected_replacements']",
    )
    print(json.dumps({"seed": SEED, "expected_replacement_events": scope["expected_replacements"]}))
    sys.path.insert(0, str(exposure))
    runpy.run_path(str(exposure / "qualify_replay.py"), run_name="__main__")


def train(variant, output):
    if output.exists() or not output.parent.is_dir():
        raise ValueError("Choose a new artifacts directory inside an existing run directory")
    scope_path = REPLICA / EXPOSURE / "scope.json"
    scope = read_json(scope_path)
    certificate = read_json(REPLICA / EXPOSURE / "cpu_qualification.json")
    if scope["seed"] != SEED or not certificate["passed"] or certificate["scope_sha256"] != sha(scope_path):
        raise ValueError("No authenticated seed-43 input qualification")
    if scope["reference_input_log_sha256"] != EXPECTED_SHA or sha(REFERENCE) != EXPECTED_SHA:
        raise ValueError("Seed-43 input trajectory does not match the archived FDA run")

    sys.path.insert(0, str(ROOT))
    from run_source_scope_ascend import configure_runtime

    entry = (
        ORIGINAL / FDA / "train_fda_pair.py"
        if variant == "ordinary"
        else REPLICA / (MASK if variant == "mask" else EXPOSURE) / "train.py"
    )
    sys.path[:0] = [str(entry.parent), str(ORIGINAL / "prep"), str(ORIGINAL / FDA)]
    import strong_dac_repeat
    import train_fda_pair as fda

    configure_runtime(fda)
    old_command = strong_dac_repeat.command

    def seed43_command(data, out):
        args = old_command(data, out)
        i = args.index("--seed") + 1
        if args[i] != "42":
            raise ValueError("Unexpected source training seed")
        args[i] = str(SEED)
        return args

    strong_dac_repeat.command = seed43_command
    data = ROOT / "datasets/快搜/Search-Dataset-train/gs-fly2-ir"
    sys.argv = [str(entry), *seed43_command(data, output)[2:]]
    if variant == "ordinary":
        fda.main()
    else:
        runpy.run_path(str(entry), run_name="__main__")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("prepare")
    for variant in ("ordinary", "exposure", "mask"):
        action = actions.add_parser(variant)
        action.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    if options.action == "prepare":
        prepare()
    else:
        train(options.action, options.out.resolve())
