"""Reproducible Baseline B / C-1 / C-2 / E / SPAC evaluation on MLP N=5 (5 seeds, n=320).

Writes new results separately from the historical summaries.
"""
from __future__ import annotations

import csv
import json
import argparse
from collections import Counter
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn as nn

from experiments.m1_runners import build_random_vector_inputs, resolve_experiment_device
from src.attacks.activation_injection import (
    _collect_activations,
    build_injected_activation,
)
from src.attacks.order_splicing import forge_logical_order_transcript, swap_execution_order
from src.attacks.topology import create_unauthorized_shard_like
from src.baselines.baseline_b import compute_end_mac, verify_baseline_b
from src.baselines.baseline_e import (
    CRAProofBundle,
    run_cra_inference,
    create_cra_node_chain,
    build_cra_registry,
    init_cra_chain_state,
    verify_cra_proof,
)
from src.baselines.no_chain_state import (
    build_hop_message_wo_chain_state,
    run_inference_wo_chain_state,
    verify_proof_wo_chain_state,
)
from src.config import generate_key
from src.models.mlp import create_mlp_shards
from src.protocol.chain import ProofBundle, VerificationResult, run_authenticated_inference, verify_proof
from src.protocol.crypto import hmac_sha256_hex
from src.protocol.encoding import hash_encode_activation, hash_encode_input
from src.protocol.node import AuthenticatedNode, HopProof, RegistryEntry, build_registry, create_node_chain
from src.protocol.session import create_session, is_session_expired

SEEDS = [42, 52, 62, 72, 82]
N_DEPTH = 5
NUM_SAMPLES = 64
QUANT = "int8"
INPUT_DIM = 64
HIDDEN_DIM = 128
OUTPUT_DIM = 10
BASE_LAYERS = 6
AIA_HOP = 2
AIA_STRENGTH = 0.2


def clopper_pearson_upper_95(n: int) -> float:
    return 1.0 - (0.05 ** (1.0 / n))


def verify_pure_independent_per_hop(
    bundle: ProofBundle,
    registry: list[RegistryEntry],
    session,
    x_input: torch.Tensor | None = None,
) -> VerificationResult:
    """Baseline C-2: independent per-hop HMAC WITHOUT z_i AND WITHOUT v_{i-1} == u_i continuity."""
    if bundle.session_id != session.sid:
        return VerificationResult(False, "sid mismatch")
    if bundle.route_id != session.route_id:
        return VerificationResult(False, "route mismatch")
    if is_session_expired(session.expires_at):
        return VerificationResult(False, "session expired")
    if x_input is not None and hash_encode_input(x_input) != session.input_hash:
        return VerificationResult(False, "input hash mismatch")
    if len(bundle.proof_items) != len(registry):
        return VerificationResult(False, "proof length mismatch")

    for proof_item, record in zip(bundle.proof_items, registry):
        if proof_item.index != record.index:
            return VerificationResult(False, f"unexpected hop index at {record.index}")
        if proof_item.device_id != record.device_id:
            return VerificationResult(False, f"device mismatch at hop {record.index}")
        if proof_item.measurement != record.measurement:
            return VerificationResult(False, f"measurement mismatch at hop {record.index}")
        expected_tag = hmac_sha256_hex(
            record.key,
            build_hop_message_wo_chain_state(
                sid=session.sid,
                route_id=session.route_id,
                index=record.index,
                device_id=record.device_id,
                measurement=record.measurement,
                u=proof_item.u,
                v=proof_item.v,
            ),
        )
        if proof_item.tag != expected_tag:
            return VerificationResult(False, f"hmac mismatch at hop {record.index}")

    output_digest = hash_encode_activation(bundle.output, mode=bundle.quantization)
    if output_digest != bundle.proof_items[-1].v:
        return VerificationResult(False, "final output digest mismatch")

    return VerificationResult(True, "accept")


def run_aia_wo_z(
    nodes: list[AuthenticatedNode],
    session,
    x_input: torch.Tensor,
    injected_activation: torch.Tensor,
    target_hop: int,
) -> ProofBundle:
    """Execute AIA on an unchained per-hop HMAC runner (honest downstream hops sign what they receive)."""
    activation = x_input
    proof_items: list[HopProof] = []
    q = nodes[0].quantization
    for hop_idx, node in enumerate(nodes, start=1):
        u_i = session.input_hash if hop_idx == 1 else hash_encode_activation(activation, mode=q)
        with torch.no_grad():
            activation_out = node.model_shard(activation)
        v_i = hash_encode_activation(activation_out, mode=q)
        tag = hmac_sha256_hex(
            node.key,
            build_hop_message_wo_chain_state(
                sid=session.sid,
                route_id=session.route_id,
                index=node.index,
                device_id=node.device_id,
                measurement=node.measurement,
                u=u_i,
                v=v_i,
            ),
        )
        proof_items.append(
            HopProof(
                index=node.index,
                device_id=node.device_id,
                measurement=node.measurement,
                u=u_i,
                v=v_i,
                tag=tag,
            )
        )
        activation = activation_out
        if hop_idx == target_hop - 1:
            activation = injected_activation
    return ProofBundle(
        session_id=session.sid,
        route_id=session.route_id,
        model_version=session.model_version,
        expires_at=session.expires_at,
        output=activation.detach().cpu().clone(),
        chain_state="no_chain_state",
        proof_items=tuple(proof_items),
        quantization=q,
    )


def run_aia_spac(nodes, session, x_input, injected_activation, target_hop):
    activation = x_input
    z_prev = session.z0
    proof_items = []
    for hop_idx, node in enumerate(nodes, start=1):
        input_digest_override = session.input_hash if hop_idx == 1 else None
        activation, proof_item, z_prev = node.forward(
            activation, session, z_prev, input_digest_override=input_digest_override
        )
        proof_items.append(proof_item)
        if hop_idx == target_hop - 1:
            activation = injected_activation
    return ProofBundle(
        session_id=session.sid,
        route_id=session.route_id,
        model_version=session.model_version,
        expires_at=session.expires_at,
        output=activation.detach().cpu().clone(),
        chain_state=z_prev,
        proof_items=tuple(proof_items),
        quantization=nodes[0].quantization,
    )


def run_aia_cra(nodes, session, x_input, injected_activation, target_hop):
    activation = x_input
    z_prev = init_cra_chain_state(session.sid, session.route_id)
    proof_items = []
    for hop_idx, node in enumerate(nodes, start=1):
        activation, proof_item, z_prev = node.forward(activation, session, z_prev)
        proof_items.append(proof_item)
        if hop_idx == target_hop - 1:
            activation = injected_activation
    return CRAProofBundle(
        session_id=session.sid,
        route_id=session.route_id,
        model_version=session.model_version,
        expires_at=session.expires_at,
        output=activation.detach().cpu().clone(),
        chain_state=z_prev,
        proof_items=tuple(proof_items),
    )


def run_full_proxy_mlp(shards, x_input):
    a = x_input
    with torch.no_grad():
        for s in shards:
            a = s(a)
    return a


ORACLE = "proxy_oracle_same_y_terminal_key"


def record_trial(counts, build, verify, reference):
    """Only completed verdicts enter n. A failed precondition is not a rejection."""
    counts["attempted"] += 1
    try:
        sample, output = build()
        counts["constructed"] += 1
        if not torch.equal(output.detach().cpu(), reference.detach().cpu()):
            counts["output_mismatch"] += 1
            return
        counts["submitted"] += 1
        accepted = verify(sample)
        if not isinstance(accepted, bool):
            raise TypeError("expected a boolean verdict")
    except (RuntimeError, ValueError, TypeError) as error:
        counts["exceptions"] += 1
        print(f"Excluded trial: {error}", file=sys.stderr)
        return
    counts["n"] += 1
    counts["acc"] += int(accepted)
    counts["rejected"] += int(not accepted)


def evaluate_oracle(counts, shards, keys, route_id, seed, session, x, y_ref, mac_ref,
                    registry, cra_registry):
    # Keep the reference MLP and terminal key. Only the prefix keys differ.
    test_keys = [generate_key(seed=seed + 5000 + j) for j in range(N_DEPTH - 1)] + [keys[-1]]

    def endpoint():
        y = run_full_proxy_mlp(shards, x)
        return (y, compute_end_mac(keys[-1], session.sid, y, enc_mode=QUANT)), y

    def build(run):
        if run is run_cra_inference:
            chain = create_cra_node_chain(shards, test_keys, route_id)
        else:
            chain = create_node_chain(shards, test_keys, route_id, quantization=QUANT)
        proof = run(chain, x, session)
        return proof, proof.output

    record_trial(counts["Baseline_B", ORACLE], endpoint,
                 lambda pair: verify_baseline_b(*pair, y_ref, mac_ref, enc_mode=QUANT), y_ref)
    for scheme, run, check in (
        ("Baseline_C1_no_z_with_uv", run_inference_wo_chain_state, verify_proof_wo_chain_state),
        ("Baseline_C2_no_z_no_uv", run_inference_wo_chain_state, verify_pure_independent_per_hop),
        ("SPAC", run_authenticated_inference, verify_proof),
    ):
        record_trial(counts[scheme, ORACLE], lambda: build(run),
                     lambda proof: check(proof, registry, session, x).accepted, y_ref)
    record_trial(counts["Baseline_E_CRA", ORACLE], lambda: build(run_cra_inference),
                 lambda proof: verify_cra_proof(proof, cra_registry, session).accepted, y_ref)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle-only", action="store_true")
    parser.add_argument("--output-dir", type=Path,
                        default=REPO_ROOT / "refine-logs/baseline-recheck")
    args = parser.parse_args()
    device = resolve_experiment_device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    schemes = ["Baseline_B", "Baseline_C1_no_z_with_uv", "Baseline_C2_no_z_no_uv", "Baseline_E_CRA", "SPAC"]
    attacks = [
        "benign",
        "proxy_oracle_same_y_terminal_key",  # single machine holding terminal key outputs exact y (tests endpoint-only B)
        "replace_node_unkeyed",              # hop 2 replaced by unauthorized shard with wrong key/ID/measurement
        "swap_order_naive",                  # physical swap (2,3) on real MLP
        "swap_order_resign_identity",        # forged logical order after swap (2,3) on identity_chain (isolates z_i)
        "aia_hop2_s02",                      # AIA-1 at hop 2, strength 0.2 (acceptance only)
    ]

    if args.oracle_only:
        attacks = [ORACLE]
    counts = {(s, a): Counter() for s in schemes for a in attacks}

    for seed in SEEDS:
        route_id = f"route_xzz_bc_{N_DEPTH}"
        shards = [s.to(device).eval() for s in create_mlp_shards(num_shards=N_DEPTH, seed=seed, input_dim=INPUT_DIM, hidden_dim=HIDDEN_DIM, output_dim=OUTPUT_DIM, num_layers=max(BASE_LAYERS, N_DEPTH))]
        keys = [generate_key(seed=seed + idx) for idx in range(N_DEPTH)]
        nodes = create_node_chain(shards, keys, route_id, quantization=QUANT)
        registry = build_registry(nodes)

        cra_nodes = create_cra_node_chain(shards, keys, route_id)
        cra_registry = build_cra_registry(cra_nodes)

        if not args.oracle_only:
            # Unauthorized hop-2 replacement node
            fake_shard = create_unauthorized_shard_like(shards[1], seed=seed + 9999)
            fake_key = generate_key(seed=seed + 9999)
            rep_nodes = list(nodes)
            rep_nodes[1] = AuthenticatedNode(
                index=nodes[1].index,
                device_id="dev_attacker_fake",
                key=fake_key,
                model_shard=fake_shard,
                route_id=route_id,
                quantization=QUANT,
            )
            rep_cra_nodes = create_cra_node_chain(
                [s if idx != 1 else fake_shard for idx, s in enumerate(shards)],
                [k if idx != 1 else fake_key for idx, k in enumerate(keys)],
                route_id,
            )

            # Identity chain for isolating z_i against logical-order re-signing
            id_route = f"route_xzz_id_{N_DEPTH}"
            id_shards = [nn.Identity().to(device).eval() for _ in range(N_DEPTH)]
            id_nodes = create_node_chain(id_shards, keys, id_route, quantization=QUANT)
            id_registry = build_registry(id_nodes)
            id_cra_nodes = create_cra_node_chain(id_shards, keys, id_route)
            id_cra_registry = build_cra_registry(id_cra_nodes)

        inputs = build_random_vector_inputs(NUM_SAMPLES, INPUT_DIM, seed, device=device)

        for idx, x in enumerate(inputs):
            alt_x = inputs[(idx + 1) % NUM_SAMPLES]
            session = create_session(route_id, "xzz-bc-v1", x)

            # Reference honest output & terminal MAC (for Baseline B)
            y_ref = run_full_proxy_mlp(shards, x)
            mac_ref = compute_end_mac(keys[-1], session.sid, y_ref, enc_mode=QUANT)

            evaluate_oracle(counts, shards, keys, route_id, seed, session, x, y_ref, mac_ref,
                            registry, cra_registry)
            if args.oracle_only:
                continue
            id_session = create_session(id_route, "xzz-bc-id-v1", x)

            # --- 1. Benign ---
            b_spac = run_authenticated_inference(nodes, x, session)
            b_woz = run_inference_wo_chain_state(nodes, x, session)
            b_cra = run_aia_cra(cra_nodes, session, x, x, target_hop=N_DEPTH + 1)  # no injection
            b_b_ok = verify_baseline_b(y_ref, mac_ref, y_ref, mac_ref, enc_mode=QUANT)
            counts[("Baseline_B", "benign")]["acc"] += int(b_b_ok)
            counts[("Baseline_C1_no_z_with_uv", "benign")]["acc"] += int(verify_proof_wo_chain_state(b_woz, registry, session, x).accepted)
            counts[("Baseline_C2_no_z_no_uv", "benign")]["acc"] += int(verify_pure_independent_per_hop(b_woz, registry, session, x).accepted)
            counts[("Baseline_E_CRA", "benign")]["acc"] += int(verify_cra_proof(b_cra, cra_registry, session).accepted)
            counts[("SPAC", "benign")]["acc"] += int(verify_proof(b_spac, registry, session, x).accepted)
            for s in schemes:
                counts[(s, "benign")]["n"] += 1

            # --- 3. Replace node (hop 2 unkeyed unauthorized replacement) ---
            r_spac = run_authenticated_inference(rep_nodes, x, session)
            r_woz = run_inference_wo_chain_state(rep_nodes, x, session)
            r_cra = run_aia_cra(rep_cra_nodes, session, x, x, target_hop=N_DEPTH + 1)
            r_mac = compute_end_mac(keys[-1], session.sid, r_spac.output.to(device), enc_mode=QUANT)
            # Baseline B only checks output match + terminal MAC; if replacement shifts y it rejects, otherwise accepts
            b_ok = verify_baseline_b(r_spac.output.to(device), r_mac, y_ref, mac_ref, enc_mode=QUANT)
            counts[("Baseline_B", "replace_node_unkeyed")]["acc"] += int(b_ok)
            counts[("Baseline_C1_no_z_with_uv", "replace_node_unkeyed")]["acc"] += int(verify_proof_wo_chain_state(r_woz, registry, session, x).accepted)
            counts[("Baseline_C2_no_z_no_uv", "replace_node_unkeyed")]["acc"] += int(verify_pure_independent_per_hop(r_woz, registry, session, x).accepted)
            counts[("Baseline_E_CRA", "replace_node_unkeyed")]["acc"] += int(verify_cra_proof(r_cra, cra_registry, session).accepted)
            counts[("SPAC", "replace_node_unkeyed")]["acc"] += int(verify_proof(r_spac, registry, session, x).accepted)
            for s in schemes:
                counts[(s, "replace_node_unkeyed")]["n"] += 1

            # --- 4. Naive swap_order (2,3) on real MLP ---
            sw_nodes = swap_execution_order(nodes, 2, 3)
            sw_cra_nodes = swap_execution_order(cra_nodes, 2, 3)
            sw_spac = run_authenticated_inference(sw_nodes, x, session)
            sw_woz = run_inference_wo_chain_state(sw_nodes, x, session)
            sw_cra = run_aia_cra(sw_cra_nodes, session, x, x, target_hop=N_DEPTH + 1)
            sw_mac = compute_end_mac(keys[-1], session.sid, sw_spac.output.to(device), enc_mode=QUANT)
            counts[("Baseline_B", "swap_order_naive")]["acc"] += int(verify_baseline_b(sw_spac.output.to(device), sw_mac, y_ref, mac_ref, enc_mode=QUANT))
            counts[("Baseline_C1_no_z_with_uv", "swap_order_naive")]["acc"] += int(verify_proof_wo_chain_state(sw_woz, registry, session, x).accepted)
            counts[("Baseline_C2_no_z_no_uv", "swap_order_naive")]["acc"] += int(verify_pure_independent_per_hop(sw_woz, registry, session, x).accepted)
            counts[("Baseline_E_CRA", "swap_order_naive")]["acc"] += int(verify_cra_proof(sw_cra, cra_registry, session).accepted)
            counts[("SPAC", "swap_order_naive")]["acc"] += int(verify_proof(sw_spac, registry, session, x).accepted)
            for s in schemes:
                counts[(s, "swap_order_naive")]["n"] += 1

            # --- 5. Identity-chain swap_order + forged logical order (isolates z_i) ---
            id_sw = swap_execution_order(id_nodes, 2, 3)
            id_sw_cra = swap_execution_order(id_cra_nodes, 2, 3)
            id_spac = forge_logical_order_transcript(run_authenticated_inference(id_sw, x, id_session))
            id_woz = forge_logical_order_transcript(run_inference_wo_chain_state(id_sw, x, id_session))
            id_cra_raw = run_aia_cra(id_sw_cra, id_session, x, x, target_hop=N_DEPTH + 1)
            id_cra_forged = CRAProofBundle(
                session_id=id_cra_raw.session_id,
                route_id=id_cra_raw.route_id,
                model_version=id_cra_raw.model_version,
                expires_at=id_cra_raw.expires_at,
                output=id_cra_raw.output,
                chain_state=id_cra_raw.chain_state,
                proof_items=tuple(sorted(id_cra_raw.proof_items, key=lambda it: it.index)),
            )
            id_mac_ref = compute_end_mac(keys[-1], id_session.sid, x, enc_mode=QUANT)
            id_mac_atk = compute_end_mac(keys[-1], id_session.sid, id_spac.output.to(device), enc_mode=QUANT)
            counts[("Baseline_B", "swap_order_resign_identity")]["acc"] += int(verify_baseline_b(id_spac.output.to(device), id_mac_atk, x, id_mac_ref, enc_mode=QUANT))
            counts[("Baseline_C1_no_z_with_uv", "swap_order_resign_identity")]["acc"] += int(verify_proof_wo_chain_state(id_woz, id_registry, id_session, x).accepted)
            counts[("Baseline_C2_no_z_no_uv", "swap_order_resign_identity")]["acc"] += int(verify_pure_independent_per_hop(id_woz, id_registry, id_session, x).accepted)
            counts[("Baseline_E_CRA", "swap_order_resign_identity")]["acc"] += int(verify_cra_proof(id_cra_forged, id_cra_registry, id_session).accepted)
            counts[("SPAC", "swap_order_resign_identity")]["acc"] += int(verify_proof(id_spac, id_registry, id_session, x).accepted)
            for s in schemes:
                counts[(s, "swap_order_resign_identity")]["n"] += 1

            # --- 6. AIA-1 (hop 2, strength 0.2) ---
            legit_acts = _collect_activations(shards, x)
            alt_acts = _collect_activations(shards, alt_x)
            inj = build_injected_activation(legit_acts[AIA_HOP - 1], alt_acts[AIA_HOP - 1], AIA_STRENGTH)
            a_spac = run_aia_spac(nodes, session, x, inj, AIA_HOP)
            a_woz = run_aia_wo_z(nodes, session, x, inj, AIA_HOP)
            a_cra = run_aia_cra(cra_nodes, session, x, inj, AIA_HOP)
            a_mac = compute_end_mac(keys[-1], session.sid, a_spac.output.to(device), enc_mode=QUANT)
            shifted = float((a_spac.output - legit_acts[-1].cpu()).norm(p=2).item()) > 1e-6
            if shifted:
                counts[("Baseline_B", "aia_hop2_s02")]["acc"] += int(verify_baseline_b(a_spac.output.to(device), a_mac, y_ref, mac_ref, enc_mode=QUANT))
                counts[("Baseline_C1_no_z_with_uv", "aia_hop2_s02")]["acc"] += int(verify_proof_wo_chain_state(a_woz, registry, session, x).accepted)
                counts[("Baseline_C2_no_z_no_uv", "aia_hop2_s02")]["acc"] += int(verify_pure_independent_per_hop(a_woz, registry, session, x).accepted)
                counts[("Baseline_E_CRA", "aia_hop2_s02")]["acc"] += int(verify_cra_proof(a_cra, cra_registry, session).accepted)
                counts[("SPAC", "aia_hop2_s02")]["acc"] += int(verify_proof(a_spac, registry, session, x).accepted)
                for s in schemes:
                    counts[(s, "aia_hop2_s02")]["n"] += 1

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for a in attacks:
        for s in schemes:
            acc = counts[(s, a)]["acc"]
            n = counts[(s, a)]["n"]
            rate = acc / n if n else None
            ub = clopper_pearson_upper_95(n) if (acc == 0 and n > 0) else None
            rows.append({
                "attack": a,
                "scheme": s,
                "accepted": acc,
                "n": n,
                "rate": round(rate, 6) if rate is not None else None,
                "ub95_if_zero": round(ub, 6) if ub is not None else "",
            })
            if a == ORACLE:
                for field in ("attempted", "constructed", "submitted", "rejected", "exceptions", "output_mismatch"):
                    rows[-1][field] = counts[s, a][field]

    stem = "oracle_mlp_n5" if args.oracle_only else "baseline_c_mlp_n5_recheck"
    csv_path = out_dir / (stem + ".csv")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(next(r for r in rows if r["attack"] == ORACLE)))
        w.writeheader()
        w.writerows(rows)

    json_path = out_dir / (stem + ".json")
    json_path.write_text(json.dumps({"seeds": SEEDS, "N": N_DEPTH, "num_samples_per_seed": NUM_SAMPLES, "rows": rows}, indent=2), encoding="utf-8")

    print("\n=== RESULTS (MLP N=5, 5 seeds x 64 = 320) ===")
    for a in attacks:
        print(f"\n[{a}]")
        for s in schemes:
            c = counts[(s, a)]
            if not c["n"]:
                print(f"  {s}: no valid observations")
                continue
            print("  %-28s: %3d/%3d (%.4f)" % (s, c["acc"], c["n"], c["acc"]/max(c["n"], 1)))
    print("\nSaved:", csv_path)
    if any(c["n"] != len(SEEDS) * NUM_SAMPLES for c in counts.values()):
        raise SystemExit("Incomplete cells: inspect exceptions and output mismatches")


if __name__ == "__main__":
    main()
