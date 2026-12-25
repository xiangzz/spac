"""Historical source only. The original protocol API required reference execution.
Use exp_multiseed_summary.py to read its archived observations or
scripts/reproduce_all_figures.py to check the publication evidence.
"""
"""实验二（可执行版）：确保 swap_order 在 N=3 下可执行"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import csv
import torch
import torch.nn as nn

from src.config import (
    SEED, EXP_NUM_SAMPLES, RESULTS_DIR, TOPOLOGY_DEPTHS,
    MLP_INPUT_DIM, MLP_HIDDEN_DIM, MLP_OUTPUT_DIM, MLP_NUM_LAYERS,
    generate_key,
)
from src.models.mlp import create_mlp_shards
from src.protocol.node import create_node_chain, reference_execution
from src.protocol.session import create_session
from src.protocol.chain import verify_chain
from src.attacks.topology import (
    attack_skip_node, attack_swap_nodes, attack_replace_node,
    attack_inject_params, create_unauthorized_shard_like,
)


def _create_swappable_shards(num_shards: int, dim: int = 64, seed: int = 42):
    """
    创建输入输出维度一致的可交换分片链，保证任意相邻交换可执行。
    """
    torch.manual_seed(seed)
    shards = []
    for _ in range(num_shards):
        shards.append(nn.Sequential(nn.Linear(dim, dim), nn.ReLU()))
    return shards


def _build_nodes_for_n(n_hops: int, base_seed: int = SEED):
    """
    N=3 时使用可交换链路；其他 N 保持原始 MLP 分片。
    返回 (nodes, shards, route_id, topology_profile)。
    """
    if n_hops == 3:
        shards = _create_swappable_shards(n_hops, dim=MLP_INPUT_DIM, seed=base_seed)
        route_id = f"route_swappable_mlp_{n_hops}"
        profile = "swappable_mlp"
    else:
        shards = create_mlp_shards(
            MLP_INPUT_DIM, MLP_HIDDEN_DIM, MLP_OUTPUT_DIM, max(MLP_NUM_LAYERS, n_hops), n_hops, seed=base_seed
        )
        route_id = f"route_mlp_{n_hops}"
        profile = "default_mlp"

    keys = [generate_key(seed=i) for i in range(n_hops)]
    nodes = create_node_chain(shards, keys, route_id=route_id)
    return nodes, shards, route_id, profile


def _attack_swap_first_valid(nodes, x, sid, z0, enc_mode: str = "int8"):
    """选择首个可执行的相邻交换；若都不可执行则返回失败。"""
    for idx1 in range(1, len(nodes)):
        idx2 = idx1 + 1
        y_adv, z_adv = attack_swap_nodes(nodes, x, sid, z0, idx1=idx1, idx2=idx2, enc_mode=enc_mode)
        if y_adv is not None:
            return y_adv, z_adv
    return None, None


def run_exp2_topology_executable(base_seed: int = SEED, num_samples: int = EXP_NUM_SAMPLES):
    """运行可执行拓扑攻击实验"""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    results = []

    for n_hops in TOPOLOGY_DEPTHS:
        nodes, shards, route_id, profile = _build_nodes_for_n(n_hops, base_seed=base_seed)
        print(f"  N={n_hops}, profile={profile}")

        attack_types = [
            ("skip_node", lambda nodes_, x_, sid_, z0_:
             attack_skip_node(nodes_, x_, sid_, z0_, skip_index=min(2, len(nodes_)), enc_mode="int8")),
            ("swap_order", lambda nodes_, x_, sid_, z0_:
             _attack_swap_first_valid(nodes_, x_, sid_, z0_, enc_mode="int8")),
            ("replace_node", lambda nodes_, x_, sid_, z0_:
             attack_replace_node(
                 nodes_, x_, sid_, z0_,
                 replace_index=min(2, len(nodes_)),
                 fake_shard=shards[min(1, len(shards) - 1)],
                 enc_mode="int8",
             )),
            ("inject_params", lambda nodes_, x_, sid_, z0_:
             attack_inject_params(
                 nodes_, x_, sid_, z0_,
                 inject_index=min(2, len(nodes_)),
                 fake_shard=create_unauthorized_shard_like(nodes_[min(1, len(nodes_) - 1)].model_shard),
                 enc_mode="int8",
             )),
        ]

        for attack_name, attack_fn in attack_types:
            far_count = 0
            valid_count = 0
            failed_count = 0

            torch.manual_seed(base_seed + 22000 + n_hops)
            for _ in range(num_samples):
                x = torch.randn(1, MLP_INPUT_DIM)
                sid, z0, t_exp, _ = create_session(route_id, "v1", x, enc_mode="int8")

                y_adv, z_adv = attack_fn(nodes, x, sid, z0)
                if y_adv is None:
                    failed_count += 1
                    continue
                valid_count += 1

                y_ref, z_ref = reference_execution(nodes, x, sid, z0, enc_mode="int8")
                if verify_chain(y_adv, z_adv, y_ref, z_ref, enc_mode="int8", t_exp=t_exp):
                    far_count += 1

            far = (far_count / valid_count) if valid_count > 0 else 0.0
            results.append({
                "N": n_hops,
                "topology_profile": profile,
                "attack_type": attack_name,
                "FAR_Method_C": f"{far:.4f}",
                "valid_samples": valid_count,
                "failed_samples": failed_count,
            })
            print(f"    {attack_name}: FAR={far:.4f}, valid={valid_count}, failed={failed_count}")

    out_csv = os.path.join(RESULTS_DIR, "exp2_topology_executable.csv")
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["N", "topology_profile", "attack_type", "FAR_Method_C", "valid_samples", "failed_samples"]
        )
        writer.writeheader()
        writer.writerows(results)

    print(f"\nResults saved to {out_csv}")
    return results


if __name__ == "__main__":
    print("=" * 72)
    print("Experiment 2 (Executable): Topology Attack with Swappable N=3 Profile")
    print("=" * 72)
    run_exp2_topology_executable()
