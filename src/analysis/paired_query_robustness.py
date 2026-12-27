"""Recompute paired development-query sensitivity from saved full rankings."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path, PurePosixPath

K = (1, 5, 10)
GROUPS = ("all", "native_train_seen", "native_train_absent")
TOLERANCE_PP = 0.00005


def require(condition, context):
    if not condition:
        raise ValueError(context)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path, source_hashes, root, expected=None):
    actual = sha256(path)
    if expected is not None:
        require(actual == expected, f"SHA-256 mismatch: {path.name}")
    source_hashes[path.relative_to(root).as_posix()] = actual
    return json.loads(path.read_text(encoding="utf-8"))


def protocol(queries, gallery, positives, counts):
    n, g, p = counts
    require(len(queries) == len(set(queries)) == len(positives) == n, "Query identity mismatch")
    require(len(gallery) == len(set(gallery)) == g, "Gallery identity mismatch")
    require(sum(map(len, positives)) == p, "Total relevance count mismatch")
    for pos in positives:
        require(bool(pos) and sorted(set(pos)) == pos, "Invalid positive indices")
        require(all(type(i) is int and 0 <= i < g for i in pos), "Positive outside gallery")
    return {"queries": queries, "gallery": gallery, "positives": positives}


def check_metrics(actual, expected, context):
    require(set(actual).issubset(expected), f"Missing metric at {context}")
    for name, value in actual.items():
        require(
            math.isclose(value, expected[name], rel_tol=0, abs_tol=TOLERANCE_PP),
            f"{context} {name}: computed {value}, archived {expected[name]}",
        )


def calculate(record, positives, gallery_size):
    result = []
    order_rows = record["full_order"]
    require(len(order_rows) == len(positives), "Rank row count mismatch")
    valid = set(range(gallery_size))
    for order, pos in zip(order_rows, positives):
        require(len(order) == gallery_size and set(order) == valid, "Incomplete gallery permutation")
        relevant = set(pos)
        ranks = [i for i, item in enumerate(order, 1) if item in relevant]
        ap = math.fsum(i / rank for i, rank in enumerate(ranks, 1)) / len(relevant)
        hits = {f"hit{k}": ranks[0] <= k for k in K}
        result.append({"ap": ap, **hits})
    return result


def metrics(rows):
    n = len(rows)
    return {
        "mAP": 100 * math.fsum(row["ap"] for row in rows) / n,
        **{f"R@{k}": 100 * sum(row[f"hit{k}"] for row in rows) / n for k in K},
    }


def calculate_fly2(data, common, selector, reference, checkpoint_hashes=None):
    current = protocol(data["queries"], data["gallery"], data["positive_indices"], (33, 850, 69))
    require(current == common, "FLY2 query/gallery/positive identities differ")
    full = {}
    for tag in ("best", "e40"):
        key = selector(tag)
        record = data["checkpoints"][key]
        if checkpoint_hashes is not None:
            require(record["sha256"] == checkpoint_hashes[tag], f"Checkpoint SHA-256 mismatch: {key}")
        rows = calculate(record, common["positives"], len(common["gallery"]))
        require(
            len(record["ap"]) == len(rows)
            and all(math.isclose(r["ap"], old, abs_tol=5e-7) for r, old in zip(rows, record["ap"])),
            f"Per-query AP differs: {key}",
        )
        check_metrics(metrics(rows), record["metrics"], key)
        check_metrics(metrics(rows), reference[tag], key)
        full[tag] = rows
    return full


def calculate_fly1(record, common, indices, reference, context, checkpoint=None):
    if checkpoint is not None:
        require(record["checkpoint_sha256"] == checkpoint, f"Checkpoint SHA-256 mismatch: {context}")
    rows = calculate(record, common["positives"], len(common["gallery"]))
    for group, selected in indices.items():
        saved = record["groups"][group]
        require(saved["query_indices"] == selected, f"Query group changed: {context}/{group}")
        require(
            saved["queries"] == len(selected) and saved["gallery_size"] == len(common["gallery"]),
            f"Selected-query or gallery count changed: {context}/{group}",
        )
        picked = [rows[i] for i in selected]
        require(len(saved["ap"]) == len(picked), f"Per-query count changed: {context}/{group}")
        require(
            all(math.isclose(r["ap"], old, abs_tol=5e-7) for r, old in zip(picked, saved["ap"])),
            f"Per-query AP differs: {context}/{group}",
        )
        require([r["hit1"] for r in picked] == saved["hit1"], f"Hit counts changed: {context}/{group}")
        check_metrics(metrics(picked), saved["metrics"], f"{context}/{group}")
        check_metrics(metrics(picked), reference[group], f"{context}/{group}")
    return rows


def compare(new, ref, indices, queries):
    size = len(indices)
    differences = [100 * (new[i]["ap"] - ref[i]["ap"]) for i in indices]
    total = math.fsum(differences)
    value = total / size
    loo = [(total - item) / (size - 1) for item in differences]
    positive = sum(value > 1e-9 for value in differences)
    negative = sum(value < -1e-9 for value in differences)
    return {
        "queries": size,
        "delta_mAP_pp": value,
        "leave_one_query_out_minmax_pp": [min(loo), max(loo)],
        "leave_one_query_out_crosses_zero": min(loo) < 0 < max(loo),
        "AP_improved_tied_worsened": [positive, size - positive - negative, negative],
        "rank_hits": {
            f"R@{k}": {
                "reference": sum(ref[i][f"hit{k}"] for i in indices),
                "candidate": sum(new[i][f"hit{k}"] for i in indices),
                "gained": sum(new[i][f"hit{k}"] and not ref[i][f"hit{k}"] for i in indices),
                "lost": sum(ref[i][f"hit{k}"] and not new[i][f"hit{k}"] for i in indices),
            }
            for k in K
        },
        "queries_detail": [
            {
                "query": queries[i],
                "reference_AP": ref[i]["ap"],
                "candidate_AP": new[i]["ap"],
                "leave_this_query_out_delta_mAP_pp": loo[j],
                "reference_hit1": ref[i]["hit1"],
                "candidate_hit1": new[i]["hit1"],
            }
            for j, i in enumerate(indices)
        ],
    }


def all_contrasts(fly2, fly1, protocols, groups):
    common2, common1 = protocols
    result = {}
    for candidate, reference in (("exposure", "ordinary"), ("mask", "ordinary"), ("mask", "exposure")):
        desc = {"FLY2": {}, "FLY1": {}}
        for tag in ("best", "e40"):
            queries = common2["queries"]
            desc["FLY2"][tag] = compare(
                fly2[candidate][tag], fly2[reference][tag], list(range(len(queries))), queries,
            )
        for group, indices in groups.items():
            desc["FLY1"][group] = compare(
                fly1[candidate], fly1[reference], indices, common1["queries"],
            )
        result[f"{candidate}_minus_{reference}"] = desc
    return result


def create_figure(path, record):
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt

    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    exposure = record["exposure_minus_ordinary"]
    mask_fly2 = record["mask_minus_ordinary"]
    mask_fly1 = record["mask_minus_exposure"]
    panel_data = [
        (
            "A  Exposure vs. ordinary FDA", "#235671",
            [exposure["FLY2"][k] for k in ("best", "e40")]
            + [exposure["FLY1"][k] for k in ("all", "native_train_absent")],
        ),
        (
            "B  DSA mask vs. reference", "#9a5537",
            [mask_fly2["FLY2"][k] for k in ("best", "e40")]
            + [mask_fly1["FLY1"][k] for k in ("all", "native_train_absent")],
        ),
    ]
    fig, panels = plt.subplots(1, 2, figsize=(7.25, 2.8), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.215, right=0.985, bottom=0.19, top=0.83, wspace=0.18)
    positions = (3, 2, 1, 0)
    names = [
        "FLY2  Own best (33)", "FLY2  Epoch 40 (33)",
        "FLY1  All (54)", "FLY1  Byte-absent (43)",
    ]
    for ax, (title, color, rows) in zip(panels, panel_data):
        ax.axvline(0, color="#6b7279", linestyle=(0, (3, 2)), lw=0.85)
        ax.axhline(1.5, color="#e0e4e7", lw=0.8)
        ax.set_title(title, loc="left", fontsize=9.3, fontweight="semibold", pad=10)
        ax.set_yticks(positions, labels=names)
        ax.set_ylim(-0.55, 3.55)
        ax.set_xlim(-6, 7.8)
        ax.set_xticks([-6, -3, 0, 3, 6])
        ax.set_xlabel("Paired mAP change (pp)", labelpad=5)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color("#9aa2a9")
        ax.tick_params(axis="y", length=0, pad=5)
        ax.tick_params(axis="x", length=3, color="#849099")
        for pos, row in zip(positions, rows):
            low, high = row["leave_one_query_out_minmax_pp"]
            point = row["delta_mAP_pp"]
            ax.hlines(pos, low, high, color=color, lw=1.35)
            ax.vlines([low, high], pos - 0.075, pos + 0.075, color=color, lw=1.0)
            ax.scatter(point, pos, color=color, zorder=3, s=23, edgecolor="white", linewidth=0.45)
            ax.annotate(
                f"{point:+.2f}", xy=(point, pos), xytext=(0, 7),
                textcoords="offset points", ha="center", fontsize=8, color=color,
            )
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    root = args.project.resolve()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    portable = root / "DSA消融评测"
    seed42, seed43 = (portable / f"seed{seed}_results" for seed in (42, 43))
    archive = root / "本机资料_20261203" / "研究资料" / "dac-sdm-20261007"
    witness = archive / "source_exposure_fly1_validation_20261024" / "closed_evidence_archive"
    hashes = {}

    with (seed43 / "sha256_manifest.tsv").open(encoding="utf-8", newline="") as stream:
        manifest43 = {r["relative_path"]: r["sha256"] for r in csv.DictReader(stream, delimiter="\t")}
    hashes[(seed43 / "sha256_manifest.tsv").relative_to(root).as_posix()] = sha256(seed43 / "sha256_manifest.tsv")
    s42 = load_json(seed42 / "summary.json", hashes, root)

    def read43(relative):
        return load_json(seed43 / relative, hashes, root, manifest43[relative])

    def read_witness(relative):
        pins = s43["fly1_protocol_witness_sha256"]
        expected = next(value for name, value in pins.items() if name.endswith("/" + relative))
        return load_json(witness / relative, hashes, root, expected)

    s43 = read43("summary.json")
    frozen = read_witness("frozen.json")["protocol"]
    baseline_inputs = read_witness("outputs/input_records.json")
    old_fly1 = read_witness("summary.json")["models"]
    p1 = protocol(frozen["queries"], frozen["gallery"], frozen["positive_indices"], (54, 1974, 153))
    groups = frozen["groups"]
    require(set(groups) == set(GROUPS), "FLY1 query group names differ")
    require(groups["all"] == list(range(54)), "FLY1 full query group differs")
    require(len(groups["native_train_absent"]) == 43, "FLY1 byte-absent group differs")
    require(
        sorted(groups["native_train_seen"] + groups["native_train_absent"]) == groups["all"],
        "FLY1 query groups do not partition all queries",
    )
    require(len(baseline_inputs) == 2028, "FLY1 input record count differs")
    for role, names in (("query", p1["queries"]), ("gallery", p1["gallery"])):
        rows = [r for r in baseline_inputs if r["role"] == role]
        require([r["index"] for r in rows] == list(range(len(names))), f"FLY1 {role} index mismatch")
        require(
            ["/".join(PurePosixPath(r["path"]).parts[-2:]) for r in rows] == names,
            f"FLY1 {role} file identity mismatch",
        )

    x43 = read43("fly2_rankings.json")
    p2 = protocol(x43["queries"], x43["gallery"], x43["positive_indices"], (33, 850, 69))
    p2_43, p1_43 = {}, {}
    for arm in ("ordinary", "exposure", "mask"):
        audit = s43["training"][arm]
        run_path = PurePosixPath(audit["run"])
        prefix = "/".join(run_path.parts[-2:]) + "/artifacts"
        required = {
            tag: audit["archived_file_sha256"][f"{run_path}/artifacts/weights_{tag}.pth"]
            for tag in ("best", "e40")
        }
        p2_43[arm] = calculate_fly2(
            x43, p2, lambda tag: f"{prefix}/weights_{tag}.pth",
            s43["fly2_own_best_and_e40"][arm], required,
        )
        require(
            read43(f"fly1_{arm}/fly1_candidate_inputs.json") == baseline_inputs,
            f"FLY1 input identity/preprocessing mismatch: seed43/{arm}",
        )
        p1_43[arm] = calculate_fly1(
            read43(f"fly1_{arm}/fly1_candidate_rankings.json"),
            p1, groups, s43["fly1_fixed_e40"][arm], f"seed43/{arm}", required["e40"],
        )

    p2_42, p1_42 = {}, {}
    historic_evaluations = {
        "ordinary": ("P", archive / "fda42_terminal_20261020" / "evaluation.json"),
        "exposure": (
            "E", archive / "source_exposure_control_20261024" / "closed_evidence_archive"
            / "control" / "evaluation.json",
        ),
    }
    for arm, (old_tag, path) in historic_evaluations.items():
        source = load_json(path, hashes, root, s42["archived_fly2_provenance"][old_tag]["sha256"])
        p2_42[arm] = calculate_fly2(
            source, p2,
            lambda tag: next(key for key in source["checkpoints"] if key.endswith(f"/weights_{tag}.pth")),
            s42["archived_fly2"][old_tag],
        )
        p1_42[arm] = calculate_fly1(
            old_fly1[old_tag], p1, groups, s42["archived_fly1_e40"][old_tag], f"seed42/{arm}",
        )

    old_rank_name = "fly2_rankings.json"
    x42 = load_json(seed42 / old_rank_name, hashes, root, s42["artifacts"][old_rank_name])
    p2_42["mask"] = calculate_fly2(
        x42, p2, lambda tag: next(key for key in x42["checkpoints"] if key.endswith(f"/weights_{tag}.pth")),
        s42["candidate_fly2"],
    )
    input_name = "fly1_candidate_inputs.json"
    require(
        load_json(seed42 / input_name, hashes, root, s42["artifacts"][input_name]) == baseline_inputs,
        "FLY1 seed42 mask input identity/preprocessing mismatch",
    )
    rank_name = "fly1_candidate_rankings.json"
    p1_42["mask"] = calculate_fly1(
        load_json(seed42 / rank_name, hashes, root, s42["artifacts"][rank_name]),
        p1, groups, s42["candidate_fly1_e40"], "seed42/mask",
        next(item["sha256"] for name, item in x42["checkpoints"].items() if name.endswith("/weights_e40.pth")),
    )

    results = {
        "scope": "Descriptive sensitivity of fixed development rankings.",
        "units": "AP is a fraction. mAP contrasts and leave-one-query-out endpoints are percentage points.",
        "leaves": "Exclude each paired query once from aggregation; retain each arm's saved checkpoint, "
        "every relevance label of the remaining queries, and every gallery item.",
        "inference": "Endpoint ranges are deterministic and are not confidence intervals. "
        "Queries share galleries and may be geographically correlated; "
        "no independent location, flight or seed sampling is assumed.",
        "metrics_verification_tolerance_pp": TOLERANCE_PP,
        "protocols": {
            "FLY2": {"queries": 33, "gallery": 850, "relevant_pairs": 69},
            "FLY1": {"queries": 54, "gallery": 1974, "relevant_pairs": 153, "byte_absent_queries": 43},
        },
        "source_sha256": hashes,
        "seed42_reference_context": "Archived historical controls and a separately restored mask run; "
        "matched query identities and preprocessing, but not a common runtime.",
        "seed43_reference_context": "Same-runtime three-arm comparison with shared evaluation protocols.",
        "seed42": all_contrasts(p2_42, p1_42, (p2, p1), groups),
        "seed43": all_contrasts(p2_43, p1_43, (p2, p1), groups),
    }
    for contrast in ("mask_minus_ordinary", "mask_minus_exposure"):
        for flight in ("FLY2", "FLY1"):
            for group, observed in results["seed43"][contrast][flight].items():
                require(
                    math.isclose(
                        observed["delta_mAP_pp"], s43["deltas_pp"][contrast][flight][group]["mAP"],
                        abs_tol=TOLERANCE_PP,
                    ),
                    f"Seed43 independent contrast differs: {contrast}/{flight}/{group}",
                )
    json_path = out / "paired_query_robustness.json"
    json_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    create_figure(out / "paired_query_robustness.pdf", results["seed43"])
    for seed in ("seed42", "seed43"):
        for contrast, flights in results[seed].items():
            for flight, items in flights.items():
                for group, data in items.items():
                    lower, upper = data["leave_one_query_out_minmax_pp"]
                    hits = data["rank_hits"]["R@1"]
                    print(
                        f"{seed} {contrast} {flight}/{group} {data['delta_mAP_pp']:+.6f} "
                        f"[{lower:+.6f}, {upper:+.6f}] Top1 "
                        f"{hits['reference']}->{hits['candidate']}/{data['queries']}",
                    )
    print(f"Verified and exported two seeds, three paired contrasts per seed: {json_path}")


if __name__ == "__main__":
    main()
