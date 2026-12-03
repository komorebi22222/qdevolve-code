"""Historical cross-play on monitoring seeds; no training or model requests."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from league.common import SIDES, atomic_json, read_json, source_fingerprint
from league.evaluator import evaluate


def run_crossplay(output):
    from league.run import equal_schedule, evaluation_settings, validate_state
    manifest = read_json(output / "manifest.json")
    state = read_json(output / "state.json")
    validate_state(manifest, state, output)
    if manifest["source_hash"] != source_fingerprint():
        raise ValueError("Source changed; cannot mix evaluation protocols")
    records = [(f"initial_{s}", p) for s, p in manifest["initial"].items()]
    for epoch in range(state["completed_epochs"]):
        for side in SIDES:
            record = read_json(output / f"epochs/epoch_{epoch:03d}/{side}/complete.json")
            records.append((f"e{epoch}_{side}", record["best"]))
    unique = {}
    for label, policy in records:
        unique.setdefault(policy["id"], (label, policy))
    records = list(unique.values())
    matrix = np.full((len(records), len(records)), np.nan)
    margins = matrix.copy()
    directory = output / "crossplay"
    directory.mkdir(exist_ok=True)
    for i, (label, policy) in enumerate(records):
        opponents = [p for _, p in records if p["id"] != policy["id"]]
        if not opponents:
            continue
        schedule = equal_schedule(opponents, manifest["settings"]["validation_seeds"])
        schedule_path = directory / f"{label}.schedule.json"
        atomic_json(schedule_path, schedule)
        settings = evaluation_settings(manifest, output, schedule_path)
        settings["raw_games"] = True
        rows = evaluate(policy["program_path"], {"league": settings})["games"]
        atomic_json(directory / f"{label}.json", rows)
        for j, (_, opponent) in enumerate(records):
            own = [r for r in rows if r["opponent_id"] == opponent["id"]]
            if own:
                matrix[i, j] = np.mean([r["flag_points"] for r in own])
                margins[i, j] = np.mean([r["competition_capture_margin"] for r in own])
    labels = [label for label, _ in records]
    for name, values in (("flag_points", matrix), ("capture_margin", margins)):
        with (directory / f"{name}.csv").open("w") as handle:
            writer = csv.writer(handle)
            writer.writerow(["row_focal_column_opponent", *labels])
            for label, row in zip(labels, values):
                writer.writerow([label, *["" if not np.isfinite(v) else float(v) for v in row]])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(max(7, len(labels) * .8), max(6, len(labels) * .7)), layout="constrained")
    plot = ax.imshow(matrix, vmin=0, vmax=1, cmap="RdYlGn")
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set(title="Historical cross-play: capture win=1, draw=0.5, loss=0",
           xlabel="Opponent", ylabel="Focal policy")
    for i in range(len(labels)):
        for j in range(len(labels)):
            if np.isfinite(matrix[i, j]):
                ax.text(j, i, f"{matrix[i,j]:.2f}", ha="center", va="center", fontsize=9)
    fig.colorbar(plot, ax=ax, label="Mean flag points (both physical roles)")
    fig.savefig(directory / "crossplay.png", dpi=160)
    fig.savefig(directory / "crossplay.svg")
    plt.close(fig)
    atomic_json(directory / "summary.json", {
        "labels": labels, "policies": [p["id"] for _, p in records],
        "run_id": manifest["run_id"],
        "source_hash": manifest["source_hash"], "seeds": manifest["settings"]["validation_seeds"],
        "smoke": manifest["smoke"],
        "note": "Unmeasured diagonal. Finite-sample paired role starts need not give exact complementary matrix entries. No Nash or general exploitability claim."})
    print(f"Cross-play: {directory}")
