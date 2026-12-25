"""Guard the distinction between measurements, missing samples and verifier decisions."""
from collections import Counter
import re

import pytest
import torch

from experiments import exp3_quant
from experiments.exp3_stress_v2 import fixed_grid_reference, _theory_bound_stress
from experiments.supplementary.run_baseline_c_eval import record_trial
from scripts.check_review_metrics import ROOT, RQ4, boundary_groups, directions, fixed_grid, rows, transitions
from spac.protocol.encoding import EncodingConfig, encode_digest, recv_tensor, wire_bytes, wire_digest
from src.protocol.encoding import QuantizationConfig, hash_encode_input
from src.protocol.session import create_session


def test_missing_trial_is_not_a_rejection():
    y = torch.zeros(1, 10)
    counts = Counter()

    def fail(*args):
        raise RuntimeError("test failure")

    record_trial(counts, fail, fail, y)
    record_trial(counts, lambda: (None, y + 1), fail, y)
    record_trial(counts, lambda: (None, y), fail, y)
    assert counts["n"] == counts["rejected"] == 0
    assert counts["attempted"] == 3 and counts["constructed"] == 2
    assert counts["submitted"] == 1 and counts["exceptions"] == 2
    assert counts["output_mismatch"] == 1
    for verdict in (False, True):
        record_trial(counts, lambda: (None, y), lambda _: verdict, y)
    assert counts["n"] == 2 and counts["acc"] == counts["rejected"] == 1


def test_oracle_denominators():
    data = rows(ROOT / "results/rq2_binding_collusion/recheck/oracle_mlp_n5.csv")
    assert len({r["scheme"] for r in data}) == len(data) == 5
    for r in data:
        assert r["attempted"] == r["constructed"] == r["submitted"] == r["n"] == "320"
        assert r["exceptions"] == r["output_mismatch"] == "0"
        assert int(r["accepted"]) + int(r["rejected"]) == 320
        assert int(r["accepted"]) == (320 if r["scheme"] == "Baseline_B" else 0)


def test_fixed_grid_scope():
    assert fixed_grid_reference(10, .05, .5) == pytest.approx(.1073741824)
    assert fixed_grid_reference(10, .25, .5) is None
    assert _theory_bound_stress(torch.ones(1, 10), .05, QuantizationConfig()) is None
    grid = fixed_grid()
    assert len(grid) == sum(r["meets_reference"] for r in grid) == 63
    assert sum(r["epsilon"] > 0 for r in grid) == 54


def test_local_diagnostics_and_groups():
    cells = boundary_groups()
    assert len(cells) == 10 and not any(c["preserved_drift_events"] for c in cells)
    for c in cells:
        sizes = (21, 23, 20) if (c["model"], c["seed"]) == ("resnet", 42) else (21, 22, 21)
        assert (c["near"], c["mid"], c["far"]) == sizes


def test_qmatch_does_not_determine_rejection(monkeypatch):
    monkeypatch.setattr(exp3_quant, "run_plain_inference", lambda *_: torch.zeros(1, 10))
    result, _ = exp3_quant._run_single_config("mlp", 3, "fp16", 42, 1, torch.device("cpu"))
    assert float(result["QMatch"]) == float(result["FRR"]) == 0
    for r in rows(RQ4 / "m6_m5_real_chain_table.csv"):
        assert float(r["FRR"]) == 1 - float(r["accept_rate"])


def test_clean_serialization():
    x = torch.arange(10, dtype=torch.float32).reshape(1, 10) / 10
    ticket = create_session("r", "m", x)
    parsed = recv_tensor(EncodingConfig("W0"), wire_bytes(EncodingConfig("W0"), x), tuple(x.shape))
    assert hash_encode_input(parsed) == ticket.input_hash
    for mode in ("W0", "W1", "W2"):
        cfg = EncodingConfig(mode, scale=.125)
        payload = wire_bytes(cfg, x)
        assert len(payload) == (10 if mode == "W1" else 40)
        assert wire_digest(cfg, payload, tuple(x.shape)) == encode_digest(cfg, x)
        expected = torch.round(x / cfg.scale) * cfg.scale if mode == "W1" else x
        torch.testing.assert_close(recv_tensor(cfg, payload, tuple(x.shape)), expected)


def test_paired_changes():
    data = list(transitions())
    assert [directions(pairs) for _, _, pairs, _ in data] == [
        (4, 4, 1), (39, 36, 25), (57, 49, 44), (29, 28, 27)]
    assert [round(100 * saving, 2) for _, _, _, saving in data if saving is not None] == [
        57.71, 54.79, 63.32]


def test_site_uses_current_counts_and_units():
    html = (ROOT / "index.html").read_text(encoding="utf8")
    row = next(line for line in html.splitlines() if "Oracle" in line and "data-v" in line)
    data = rows(ROOT / "results/rq2_binding_collusion/recheck/oracle_mlp_n5.csv")
    assert re.findall(r'data-v="([^"]+)"', row) == [f"{r['accepted']}/{r['n']}" for r in data]
    assert "oracle_mlp_n5.csv" in html and "fixed_grid_reference.csv" in html
    assert "212/216" not in html and "FRR-near" not in html
    for path in re.findall(r'(?:src|href)="((?:results|site-assets)/[^"]+)"', html):
        assert (ROOT / path.split("?")[0]).is_file(), path
    assert "5.4–6.8 μs" in html and "51–59 μs</strong>/次" in html
    assert "Verifier acceptance rate" in (ROOT / "site-assets/figure_continuity.svg").read_text(encoding="utf8")


def test_replayed_image_sampler():
    indices = set()
    for seed in (42, 52, 62, 72, 82):
        indices.update(torch.randperm(10000, generator=torch.Generator().manual_seed(seed))[:64].tolist())
    assert len(indices) == 313
