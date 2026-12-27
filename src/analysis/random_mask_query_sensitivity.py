"""Verify and compare the equal-count random and source-conditioned masks."""

import csv
import json
from pathlib import Path, PurePosixPath

import paired_query_robustness as paired


def main():
    root = Path(__file__).resolve().parents[2]
    data = root / "DSA消融评测"
    seed43 = data / "seed43_results"
    control = data / "随机掩码对照_20261221" / "results"
    witness = (root / "本机资料_20261203" / "研究资料" / "dac-sdm-20261007"
               / "source_exposure_fly1_validation_20261024" / "closed_evidence_archive")
    digests = {}
    with (seed43 / "sha256_manifest.tsv").open(encoding="utf8", newline="") as f:
        original_sha = {row["relative_path"]: row["sha256"] for row in csv.DictReader(f, delimiter="\t")}
    control_sha = paired.load_json(control / "archive_sha256.json", digests, root)["sha256"]

    def read_original(name):
        return paired.load_json(seed43 / name, digests, root, original_sha[name])

    def read_random(name):
        return paired.load_json(control / name, digests, root, control_sha[name])

    original = read_original("summary.json")
    random = read_random("postfit/summary.json")
    paired.require(random["input_and_mask_ledger_verified"], "Training ledger failed")
    paired.require(
        random["design"]["reference_sha256"] == original_sha["summary.json"],
        "The control used a different reference",
    )
    frozen_sha = next(value for name, value in original["fly1_protocol_witness_sha256"].items()
                      if name.endswith("/frozen.json"))
    frozen = paired.load_json(witness / "frozen.json", digests, root, frozen_sha)["protocol"]
    p1 = paired.protocol(frozen["queries"], frozen["gallery"], frozen["positive_indices"], (54, 1974, 153))

    rankings2 = read_original("fly2_rankings.json")
    random_rankings2 = read_random("postfit/fly2_rankings.json")
    p2 = paired.protocol(rankings2["queries"], rankings2["gallery"], rankings2["positive_indices"], (33, 850, 69))
    random_weights = {tag: control_sha[f"remote/weights_{tag}.pth"] for tag in ("best", "e40")}
    random2 = paired.calculate_fly2(
        random_rankings2, p2,
        lambda tag: next(key for key in random_rankings2["checkpoints"] if key.endswith(f"/weights_{tag}.pth")),
        random["random_fly2_own_best_and_e40"], random_weights,
    )
    random_files = "postfit/fly1_random_mask/"
    paired.require(
        read_random(random_files + "fly1_candidate_inputs.json") ==
        read_original("fly1_mask/fly1_candidate_inputs.json"), "FLY1 inputs differ",
    )
    random1 = paired.calculate_fly1(
        read_random(random_files + "fly1_candidate_rankings.json"), p1, frozen["groups"],
        random["random_fly1_fixed_e40"], "random mask", random_weights["e40"],
    )
    result = {}
    for arm in ("ordinary", "exposure", "mask"):
        training = original["training"][arm]
        run = PurePosixPath(training["run"])
        weights = {tag: training["archived_file_sha256"][f"{run}/artifacts/weights_{tag}.pth"]
                   for tag in ("best", "e40")}
        original2 = paired.calculate_fly2(
            rankings2, p2, lambda tag: f"runs/{run.name}/artifacts/weights_{tag}.pth",
            original["fly2_own_best_and_e40"][arm], weights,
        )
        original1 = paired.calculate_fly1(
            read_original(f"fly1_{arm}/fly1_candidate_rankings.json"), p1, frozen["groups"],
            original["fly1_fixed_e40"][arm], arm, weights["e40"],
        )
        result[f"random_mask_minus_{arm}"] = {
            "FLY2": {tag: paired.compare(random2[tag], original2[tag], list(range(33)), p2["queries"])
                     for tag in ("best", "e40")},
            "FLY1": {group: paired.compare(random1, original1, indices, p1["queries"])
                     for group, indices in frozen["groups"].items()},
        }

    output = Path(__file__).with_suffix(".json")
    serialized = json.dumps({
        "scope": "Paired fixed development-query sensitivity, seed 43.",
        "design": random["design"], "source_sha256": digests, "contrasts": result,
    }, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    output.write_text(serialized, encoding="utf8", newline="\n")
    for contrast, suites in result.items():
        for suite, groups in suites.items():
            for group, score in groups.items():
                interval = score["leave_one_query_out_minmax_pp"]
                print(f"{contrast}/{suite}/{group} {score['delta_mAP_pp']:+.4f} pp "
                      f"[{interval[0]:+.4f}, {interval[1]:+.4f}]")


if __name__ == "__main__":
    main()
