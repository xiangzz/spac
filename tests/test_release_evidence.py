"""Cross-check the numerical claims against machine-readable release records."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import pytest
import torch

from scripts import benchmark_contracts as costs
from scripts import reproduce_all_figures as figs
from spac.models.split_resnet import SplitResNet
from spac.tests.run_context import cifar_root
from src.models.resnet import SplitCifarResNet

ROOT = Path(__file__).resolve().parents[1]
CPU = figs.RQ4 / "paired_contracts_20261225"


def data(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_cifar_root_prefers_standard_layout(tmp_path):
    preferred = tmp_path / "cifar10"
    assert cifar_root(tmp_path) == preferred
    (tmp_path / "cifar-10-batches-py").mkdir()
    assert cifar_root(tmp_path) == tmp_path
    (preferred / "cifar-10-batches-py").mkdir(parents=True)
    assert cifar_root(tmp_path) == preferred


@torch.no_grad()
@pytest.mark.parametrize("factory", [SplitResNet, SplitCifarResNet])
def test_actual_residual_boundaries(factory):
    model = factory().eval()
    x = torch.randn(1, 3, 32, 32)
    expected = {
        3: [(1, 32, 16, 16), (1, 128, 4, 4), (1, 10)],
        5: [(1, 16, 32, 32), (1, 64, 8, 8), (1, 128, 4, 4), (1, 128, 1, 1), (1, 10)],
    }
    for n, boundaries in expected.items():
        shards = model.split(n)
        assert sum(len(shard) for shard in shards) == 12
        output = x
        for shard, shape in zip(shards, boundaries, strict=True):
            output = shard(output)
            assert output.shape == shape
        torch.testing.assert_close(output, model(x))


def test_proxy_denominators_and_summary():
    main = figs.read_csv(figs.RQ1 / "multiseed_exp1_raw.csv")
    vit = figs.read_csv(figs.RQ1 / "exp1_vit_cifar10_full_raw.csv")
    figs.validate_cells(main, 200, 252)
    figs.validate_cells(vit, 64, 28)
    rates = defaultdict(list)
    for row in main:
        key = row["model"], row["N"], row["attack"], float(row["delta"])
        rates[key].append(float(row["ASR_Baseline_A"]))
    for row in figs.read_csv(figs.RQ1 / "multiseed_exp1_summary.csv"):
        key = row["model"], row["N"], row["attack"], float(row["delta"])
        assert sum(rates[key]) / 5 == pytest.approx(float(row["ASR_Baseline_A_mean"]))
    with pytest.raises(ValueError, match="denominator"):
        figs.validate_cells(main, 64, 252)
    with pytest.raises(ValueError, match="duplicated"):
        figs.validate_cells(vit + vit[:1], 64, 28)


def test_plot_sources_and_public_assets(monkeypatch):
    built = []
    def record_figure(figure, name):
        built.append(name)
        figs.plt.close(figure)
    monkeypatch.setattr(figs, "save", record_figure)
    figs.figure_exp12()
    assert figs.figure_continuity()["ncfg"] == [4, 9, 9]
    figs.figure_encoding()
    figs.figure_overhead()
    figs.figure_chain()
    assert built == list(figs.FIGURES)
    for name in built:
        is_chain = name == figs.FIGURES[-1]
        asset = name + (".png" if is_chain else ".svg")
        public = ROOT / "site-assets" / ("figures" if is_chain else "") / asset
        assert (figs.OUT / asset).read_bytes() == public.read_bytes()
        assert (figs.OUT / f"{name}.pdf").read_bytes().startswith(b"%PDF")


def test_w1_predictions_against_both_releases():
    rows = figs.read_csv(figs.REPLICATION / "w1_paired.csv")
    assert [int(r["index"]) for r in rows] == list(range(10000))
    assert all(r["w1_s"] == r["w1_f2"] and r["accepted_s"] == r["accepted_f2"] == "1" for r in rows)
    changes = Counter((r["plain"] == r["label"], r["w1_s"] == r["label"])
                      for r in rows if r["w1_s"] != r["plain"])
    assert changes == {(True, False): 29, (False, True): 28, (False, False): 27}
    assert sum(r["plain"] == r["label"] for r in rows) == 8417
    assert sum(r["w1_s"] == r["label"] for r in rows) == 8416
    for scheme in ("s", "f2"):
        report = data(figs.REPLICATION / scheme / "b3_c5_w1gate_full.json")
        assert report["configuration"]["scheme"] == scheme
        assert report["w1_deployed"]["flips_vs_plain"] == sum(changes.values())
        assert report["w1_deployed"]["verify_accepted"] == len(rows)


@pytest.mark.parametrize("scheme", ["s", "f2"])
def test_forwarding_separate_from_numerical_diagnostics(scheme):
    path = figs.REPLICATION / scheme
    c5, c7, c8 = (data(path / f"b3_c{i}.json") for i in (5, 7, 8))
    assert all(r["scheme"] == scheme and not r["fails"] and not r["smoke"] for r in (c5, c7, c8))
    card = data(ROOT / "spac/assets/model_card.json")["checkpoint"]
    assert hashlib.sha256((ROOT / card["path"]).read_bytes()).hexdigest() == card["sha256"]
    assert all(r["asset"]["sha256"] == card["sha256"] for r in (c5, c7, c8))
    check = data(figs.REPLICATION / "c7_calibration_check.json")
    assert all(r["matches"] == [126, 128, 121] for r in check["calibrations"].values())
    counts = [e["n"] * e["QMatch_whole_tensor"] for e in c7["edge_divergence"]]
    assert counts == [126, 128, 121]
    assert c7["accuracy_descriptive"][0]["pred_agreement_pct"] == 99.1
    assert len(c7["legal_frr"]) == 2 and len(c8["forwarding_frr"]) == 6
    for r in c7["legal_frr"] + c8["forwarding_frr"]:
        assert r["accepted"] == r["completed_n"] == r["requested_n"] == 300
    flips = {(r["receiver"], r["wire"], r["edge"]): r["input_mismatch"]
             for r in c8["rederivation_frr"] if r["population"] == "ORD" and r["receiver"].endswith("-fp16")}
    assert len(flips) == 8
    for receiver in ("cpu-fp16", "cuda:0-fp16"):
        assert [flips[receiver, "W1", edge] for edge in (1, 2)] == [0, 0]
        assert [flips[receiver, "W2", edge] for edge in (1, 2)] == [299, 260]


def test_paired_request_times_and_predictions():
    observations = figs.read_csv(CPU / "requests.csv")
    overview = data(CPU / "summary.json")
    assert len(observations) == 7000
    assert costs.summarize(observations) == overview["arms"]
    reference = figs.read_csv(figs.REPLICATION / "w1_paired.csv")
    for r in observations:
        sample = reference[int(r["index"])]
        assert sample["label"] == r["label"]
        assert sample["w1_s" if r["arm"].endswith("W1") else "plain"] == r["prediction"]
    for arm, row in overview["arms"].items():
        is_code = arm.endswith("W1")
        assert row["tensor_bytes_input_intermediate_output"] == [12288, 10240 if is_code else 40960, 10 if is_code else 40]
        assert row["accepted"] == (None if arm == "plain" else 1000)
        assert row["correct"] == 848 and row["changed_vs_plain"] == (9 if is_code else 0)
    with pytest.raises(ValueError, match="Unpaired"):
        costs.summarize(observations[:-1])


def test_layout_sensitivity_counts_from_per_image_records():
    raw = data(figs.REPLICATION / "c7_layout_check.json")
    expected = {
        ("contiguous", False): [126, 128, 121],
        ("contiguous", True): [126, 128, 121],
        ("channels_last", False): [127, 127, 121],
        ("channels_last", True): [2, 31, 121],
    }
    assert raw["n"] == 128
    for filename in raw["calibration_sources"].values():
        assert data(figs.RQ3 / filename)["asset"]["sha256"] == raw["checkpoint_sha256"]
    for row in raw["trials"]:
        key = row["gpu_layout"], row["environment"]["cudnn_tf32"]
        target = expected.pop(key)
        assert set(row["measurements"]) == {"original", "replication"}
        for result in row["measurements"].values():
            assert [edge["matches"] for edge in result] == target
            for edge in result:
                counts = edge["changed_codes_per_input"]
                assert len(counts) == 128 and min(counts) >= 0
                assert sum(counts) == edge["changed_codes"] and counts.count(0) == edge["matches"]
    assert not expected


def test_single_and_multi_seed_byte_columns(monkeypatch, tmp_path):
    from experiments import exp_multiseed_summary as multi
    from experiments.exp4_overhead import run_exp4

    monkeypatch.chdir(tmp_path)
    dest = tmp_path / "results"
    monkeypatch.setattr(multi, "RESULTS_DIR", str(dest))
    actual = run_exp4(num_samples=1, warmup_runs=0, device_arg="cpu")
    assert len(actual) == 9
    expected = {3: (384, 1058, 1098), 5: (640, 1720, 1760), 10: (1280, 3377, 3417)}
    for row in actual:
        assert tuple(float(row[k]) for k in multi.BYTE_FIELDS) == expected[int(row["N"])]
        assert "delta_B_bytes" not in row

    # Exercise the real CSV projections with archived field layouts. This keeps
    # the unit test independent of the datasets and the legacy experiment grid.
    monkeypatch.setattr(multi, "run_exp4", lambda **kwargs: actual)
    monkeypatch.setattr(multi, "run_exp3", lambda **kwargs: [
        dict(model="mlp", N=3, encoding="int8", QMatch=1, FRR=0)
    ])
    theory = dict(model="mlp", N=3, encoding="int8", Bound_theory=1, delta_QMatch=0,
                  SA1_phase_deviation=0, SA2_channel_correlation=0)
    (dest / "exp3_quant_summary.json").write_text(json.dumps({"theory_rows": [theory]}), encoding="utf-8")
    multi.run_multiseed_summary([42, 52])
    summary = figs.read_csv(dest / "multiseed_exp4_summary.csv")
    assert len(summary) == 9
    for row in summary:
        assert row["n_seeds"] == "2"
        assert tuple(float(row[k + "_mean"]) for k in multi.BYTE_FIELDS) == expected[int(row["N"])]
    assert all(int(r["num_samples"]) == 200 for r in figs.read_csv(dest / "multiseed_exp1_raw.csv"))


def test_early_exit_without_full_calibration(tmp_path, monkeypatch, capsys):
    import sys
    from spac.tests import b3_c5_w1gate as gate

    monkeypatch.setattr(gate, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["b3_c5_w1gate.py", "--scheme", "f2", "--full"])
    with pytest.raises(SystemExit) as err:
        gate.main()
    assert err.value.code == 2
    assert "b3_c5_numeric.py --device cpu --scheme f2" in capsys.readouterr().err
    path = tmp_path / "refine-logs/f2/b3_c5_results.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"scheme": "f2", "smoke": True}), encoding="utf-8")
    with pytest.raises(SystemExit) as err:
        gate.main()
    assert err.value.code == 2
    assert "full C5" in capsys.readouterr().err


def test_export_rejects_wrong_scheme_and_smoke(tmp_path):
    from scripts.export_encoding_results import collect

    folder = tmp_path / "s"
    folder.mkdir()
    for scheme, smoke in (("f2", False), ("s", True)):
        (folder / "b3_c5_results.json").write_text(
            json.dumps(dict(scheme=scheme, smoke=smoke, environment={"device": "cpu"})), encoding="utf-8"
        )
        with pytest.raises(ValueError, match="Invalid or incomplete run"):
            collect(tmp_path, "s")


def test_site_table_matches_paired_timings():
    from decimal import Decimal, ROUND_HALF_UP
    import re

    def fmt(value, places):
        return str(Decimal(str(value)).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP))

    html = (ROOT / "index.html").read_text(encoding="utf-8")
    body = html.split('id="pairedTiming">', 1)[1].split("</table>")[0].split("<tbody>")[1]
    rows = re.findall(r"<tr>(.*?)</tr>", body)
    assert len(rows) == len(costs.ARMS)
    stats = data(CPU / "summary.json")["arms"]
    for arm, markup in zip(costs.ARMS, rows, strict=True):
        row = stats[arm]
        m = row["median_ms"]
        sizes = row["tensor_bytes_input_intermediate_output"]
        cells = re.findall(r"<td[^>]*>(.*?)</td>", markup)
        assert cells == [
            "Plain" if arm == "plain" else arm.upper().replace("_", "/"),
            "—" if arm == "plain" else fmt(m["session"], 3), fmt(m["chain"], 3),
            "—" if arm == "plain" else fmt(m["verify"], 3), fmt(m["total"], 2),
            fmt(row["p95_total_ms"], 2), fmt(row["serial_per_second"], 1),
            f"{sizes[1]:,}", f"{sum(sizes):,}", "—" if arm == "plain" else str(row["changed_vs_plain"]),
        ]


def test_generation_grid_from_trial_records_and_table_7():
    import re
    from scripts import measure_generation as generation

    folder = figs.RQ4 / "generation_20261225"
    config = data(folder / "config.json")
    raw = figs.read_csv(folder / "requests.csv")
    assert len(raw) == config["verified_and_equal_to_plain"] == config["requests"] == 9000
    by_seed, summary = generation.summarize(raw, 200)
    for calculated, name, size in [(by_seed, "by_seed", 45), (summary, "summary", 9)]:
        original = figs.read_csv(folder / f"{name}.csv")
        assert len(calculated) == len(original) == size
        for new, old in zip(calculated, original, strict=True):
            assert new.keys() == old.keys()
            assert new["model"] == old["model"]
            for k in new.keys() - {"model"}:
                assert new[k] == pytest.approx(float(old[k]), abs=1e-8)
    markup = (ROOT / "index.html").read_text(encoding="utf-8")
    body = markup.split('id="generationTiming">', 1)[1].split("</table>")[0].split("<tbody>")[1]
    table = re.findall(r"<tr>(.*?)</tr>", body)
    primary = [r for r in summary if r["model"] in ("mlp", "resnet")]
    assert len(table) == len(primary) == 6
    for row, html in zip(primary, table, strict=True):
        cells = re.findall(r"<td[^>]*>(.*?)</td>", html.replace("<strong>", "").replace("</strong>", ""))
        assert cells[:2] == [{"mlp": "MLP", "resnet": "ResNet"}[row["model"]], str(row["N"])]
        fields = ("T_plain_ms_mean", "T_auth_ms_mean", "delta_T_ms_mean", "delta_T_ms_ci95", "T_verify_ms_mean")
        assert cells[2:7] == [f"{row[field]:.3f}" for field in fields]
        assert int(cells[7]) == round(1000 / row["T_auth_ms_mean"])
        assert cells[8:] == [f"{row[field + '_mean']:,.0f}" for field in generation.BYTES[:3]]


def test_legacy_reference_aggregates():
    from experiments import exp_multiseed_summary as multi

    for exp, keys, metrics in [
        ("exp1", ["model", "N", "attack", "delta"], ["ASR_Baseline_A", "FAR_Method_C"]),
        ("exp2", ["N", "topology_profile", "attack_type"], ["FAR_Method_C", "valid_samples", "failed_samples"]),
    ]:
        raw = [r for seed in multi.DEFAULT_SEEDS for r in multi.archived_rq1(seed, exp)]
        summary = multi._summarize(raw, keys, metrics)
        original = figs.read_csv(figs.RQ1 / f"multiseed_{exp}_summary.csv")
        def index(row):
            return tuple(row[k] for k in keys)
        expected = {index(row): row for row in original}
        assert len(summary) == len(expected)
        for row in summary:
            old = expected[index(row)]
            assert row.keys() == old.keys()
            for k in row.keys() - set(keys):
                assert float(row[k]) == pytest.approx(float(old[k]), abs=1e-6)
    with pytest.raises(ValueError, match="Missing"):
        multi.archived_rq1(100, "exp1")
