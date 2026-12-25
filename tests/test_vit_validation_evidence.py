"""Check the independent model selection, two depths and public ViT results."""
import csv
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
import re

import numpy as np
import pytest
import torch

from scripts import evaluate_validation_vit as evaluation
from scripts import train_validation_vit as training

ROOT = evaluation.ROOT
RUN = evaluation.RELEASE


def read_json(name):
    return json.loads((RUN / name).read_text(encoding="utf-8"))


def test_stratified_selection_excludes_validation_from_fit_and_calibration():
    labels = np.tile(np.arange(10), 5000)
    fit, val, cal = training.split_indices(labels)
    assert len(fit) == 45000 and len(val) == 5000 and len(cal) == 1024
    np.testing.assert_array_equal(np.sort(np.concatenate([fit, val])), np.arange(len(labels)))
    np.testing.assert_array_equal(np.bincount(labels[val]), [500] * 10)
    np.testing.assert_array_equal(cal, fit[:1024])
    assert training.index_hash(fit) == training.index_hash(training.split_indices(labels)[0])
    with pytest.raises(ValueError, match="50,000"):
        training.split_indices(labels[1:])


@torch.no_grad()
def test_frozen_vit_checkpoint_and_edge_shapes():
    selection = read_json("selection.json")
    checkpoint = RUN / training.BEST
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == selection["checkpoint_sha256"]
    assert selection["model"] == training.MODEL
    history = selection["validation_correct"]
    assert len(history) == training.EPOCHS == 50
    assert history.index(max(history)) + 1 == selection["selected_epoch"] == 45
    assert max(history) == 3990
    model = training.SplitVisionTransformer(**selection["model"]).eval()
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
    x = torch.zeros(1, 3, 32, 32)
    for n in training.DEPTHS:
        shards = [s.eval() for s in model.split(n)]
        edges = selection["edges"][str(n)]
        assert edges["shapes"] == [[1, 65, 64]] * (n - 1) + [[1, 10]]
        assert len(edges["steps"]) == n and min(edges["steps"]) > 0
        routes = evaluation.cost.register(shards, x, edges["steps"], arms=evaluation.ARMS)
        assert [list(s) for s in routes["s_W1"].edge_shapes[1:]] == edges["shapes"]
        for arm in evaluation.ARMS:
            row = evaluation.cost.measure(arm, routes[arm], shards, x)
            if arm != "plain":
                assert row["accepted"] == 1
            if arm != "s_W1":
                assert row["prediction"] == int(model(x).argmax())


def test_vit_release_agrees_with_full_trial_data():
    report = read_json("summary.json")
    assert report["checkpoint_sha256"] == read_json("selection.json")["checkpoint_sha256"]
    assert report["images"] == 10000 and report["warmup_per_arm"] == 30
    with (RUN / "requests.csv").open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 80000
    assert report["depths"] == evaluation.summarize(rows)
    with (RUN.parent / "replication_20261225/w1_paired.csv").open(encoding="utf-8", newline="") as fh:
        labels = {r["index"]: r["label"] for r in csv.DictReader(fh)}
    # The signed and plain cases use one shared image in each trial.
    for i in range(10000):
        group = rows[i * 8:(i + 1) * 8]
        assert [int(r["position"]) for r in group] == list(range(8))
        assert all(int(r["trial"]) == i and r["index"] == group[0]["index"] and
                   r["label"] == labels[r["index"]] for r in group)
        assert {(int(r["N"]), r["arm"]) for r in group} == {
            (n, arm) for n in training.DEPTHS for arm in evaluation.ARMS
        }
    for n in training.DEPTHS:
        record = report["depths"][str(n)]
        assert sum(record["w1_changes"].values()) == record["arms"]["s_W1"]["changed_vs_plain"]
        for arm, item in record["arms"].items():
            assert item["n"] == 10000
            assert item["accepted"] == (None if arm == "plain" else item["n"])
            unit = 1 if arm == "s_W1" else 4
            assert item["tensor_bytes_input_intermediate_output"] == [12288, (n - 1) * 65 * 64 * unit, 10 * unit]


def test_vit_site_rows_match_release():
    def rounded(value, places):
        return str(Decimal(str(value)).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP))

    html = (ROOT / "index.html").read_text(encoding="utf-8")
    body = html.split('id="vitTiming">', 1)[1].split("</table>")[0].split("<tbody>")[1]
    rows = re.findall(r"<tr>(.*?)</tr>", body)
    stats = read_json("summary.json")["depths"]
    grid = [(n, arm) for n in training.DEPTHS for arm in evaluation.ARMS]
    for (n, arm), row in zip(grid, rows, strict=True):
        record = stats[str(n)]["arms"][arm]
        med = record["median_ms"]
        sizes = record["tensor_bytes_input_intermediate_output"]
        assert re.findall(r"<td[^>]*>(.*?)</td>", row) == [
            str(n), "Plain" if arm == "plain" else arm.upper().replace("_", "/"),
            "—" if arm == "plain" else rounded(med["session"], 3), rounded(med["chain"], 3),
            "—" if arm == "plain" else rounded(med["verify"], 3), rounded(med["total"], 2),
            rounded(record["p95_total_ms"], 2), rounded(record["serial_per_second"], 1),
            f"{sizes[1]:,}", f"{sum(sizes):,}", f"{record['correct']:,}",
            "—" if arm == "plain" else str(record["changed_vs_plain"]),
        ]
