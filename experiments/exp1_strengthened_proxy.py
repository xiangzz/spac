"""Historical source only. The original protocol API required reference execution.
Use exp_multiseed_summary.py to read its archived observations or
scripts/reproduce_all_figures.py to check the publication evidence.
"""
"""实验一（强化版）：delta 扫描 + 查询自适应/蒸馏代理攻击"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dataclasses import dataclass
from typing import Dict, List

import csv
import numpy as np
import torch
import torch.nn as nn

from src.config import (
    SEED, EXP_NUM_SAMPLES, RESULTS_DIR, TOPOLOGY_DEPTHS,
    MLP_INPUT_DIM, MLP_HIDDEN_DIM, MLP_OUTPUT_DIM, MLP_NUM_LAYERS,
    RESNET_NUM_CLASSES, RESNET_INPUT_CHANNELS,
    TRANSFORMER_DIM, TRANSFORMER_HEADS, TRANSFORMER_LAYERS,
    TRANSFORMER_SEQ_LEN, TRANSFORMER_NUM_CLASSES, generate_key,
)
from src.models.mlp import create_mlp_shards
from src.models.resnet import create_resnet_shards
from src.models.transformer import create_transformer_shards
from src.protocol.node import create_node_chain, run_chain, reference_execution
from src.protocol.session import create_session
from src.protocol.chain import verify_chain
from src.baselines.baseline_a import verify_baseline_a


DELTA_SWEEP = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]


def generate_test_inputs(model_type: str, num_samples: int, seed: int) -> List[torch.Tensor]:
    """生成测试输入"""
    torch.manual_seed(seed)
    out = []
    for _ in range(num_samples):
        if model_type == "mlp":
            out.append(torch.randn(1, MLP_INPUT_DIM))
        elif model_type == "resnet":
            out.append(torch.randn(1, RESNET_INPUT_CHANNELS, 32, 32))
        elif model_type == "transformer":
            out.append(torch.randn(1, TRANSFORMER_SEQ_LEN, TRANSFORMER_DIM))
        else:
            raise ValueError(f"unknown model type: {model_type}")
    return out


def get_create_shards_fn(model_type: str):
    """按模型类型返回分片创建函数"""
    if model_type == "mlp":
        return lambda num_shards, seed: create_mlp_shards(
            MLP_INPUT_DIM, MLP_HIDDEN_DIM, MLP_OUTPUT_DIM,
            max(MLP_NUM_LAYERS, num_shards), num_shards, seed,
        )
    if model_type == "resnet":
        return lambda num_shards, seed: create_resnet_shards(
            RESNET_NUM_CLASSES, RESNET_INPUT_CHANNELS, num_shards, seed,
        )
    if model_type == "transformer":
        return lambda num_shards, seed: create_transformer_shards(
            TRANSFORMER_DIM, TRANSFORMER_HEADS, max(TRANSFORMER_LAYERS, num_shards),
            TRANSFORMER_SEQ_LEN, TRANSFORMER_NUM_CLASSES, num_shards, seed,
        )
    raise ValueError(f"unknown model type: {model_type}")


def _fit_query_adaptive_affine(
    ref_nodes: list,
    proxy_nodes: list,
    inputs: List[torch.Tensor],
    route_id: str,
    enc_mode: str = "int8",
) -> np.ndarray:
    """查询自适应攻击：拟合 y_ref ≈ A * y_proxy + b（线性仿射）"""
    x_proxy = []
    y_refs = []
    for x in inputs:
        sid, z0, _, _ = create_session(route_id, "v1", x, enc_mode=enc_mode)
        y_proxy, _, _ = run_chain(proxy_nodes, x, sid, z0, enc_mode=enc_mode)
        y_ref, _ = reference_execution(ref_nodes, x, sid, z0, enc_mode=enc_mode)
        x_proxy.append(y_proxy.detach().cpu().reshape(-1).numpy())
        y_refs.append(y_ref.detach().cpu().reshape(-1).numpy())

    x_arr = np.asarray(x_proxy, dtype=np.float64)
    y_arr = np.asarray(y_refs, dtype=np.float64)
    x_aug = np.concatenate([x_arr, np.ones((x_arr.shape[0], 1), dtype=np.float64)], axis=1)
    w_aug, _, _, _ = np.linalg.lstsq(x_aug, y_arr, rcond=None)
    return w_aug


def _apply_query_adaptive_affine(y_proxy: torch.Tensor, w_aug: np.ndarray) -> torch.Tensor:
    """应用仿射映射生成自适应代理输出"""
    y_np = y_proxy.detach().cpu().reshape(-1).numpy().astype(np.float64)
    y_aug = np.concatenate([y_np, np.array([1.0], dtype=np.float64)], axis=0)
    y_hat = y_aug @ w_aug
    y_t = torch.from_numpy(y_hat.astype(np.float32)).reshape_as(y_proxy)
    return y_t


class DistilledSurrogate(nn.Module):
    """轻量蒸馏代理：输入 flatten 后输出分类 logits"""

    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_flat = x.reshape(x.shape[0], -1)
        return self.net(x_flat)


def _train_distilled_surrogate(
    ref_nodes: list,
    model_type: str,
    route_id: str,
    base_seed: int,
    calib_samples: int = 256,
    epochs: int = 120,
    batch_size: int = 64,
    enc_mode: str = "int8",
) -> DistilledSurrogate:
    """蒸馏攻击：通过查询参考链路学习 input -> y_ref"""
    calib_inputs = generate_test_inputs(model_type, calib_samples, seed=base_seed + 17000)

    x_list = []
    y_list = []
    for x in calib_inputs:
        sid, z0, _, _ = create_session(route_id, "v1", x, enc_mode=enc_mode)
        y_ref, _ = reference_execution(ref_nodes, x, sid, z0, enc_mode=enc_mode)
        x_list.append(x.reshape(-1))
        y_list.append(y_ref.reshape(-1))

    x_train = torch.stack(x_list)
    y_train = torch.stack(y_list)

    model = DistilledSurrogate(in_dim=x_train.shape[1], out_dim=y_train.shape[1], hidden_dim=128)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    loss_fn = nn.MSELoss()

    model.train()
    torch.manual_seed(base_seed + 18000)
    n = x_train.shape[0]
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            xb = x_train[idx]
            yb = y_train[idx]
            pred = model.net(xb)
            loss = loss_fn(pred, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    model.eval()
    return model


@dataclass
class AttackPack:
    name: str
    y_adv: torch.Tensor
    z_adv: str


def run_exp1_strengthened(
    base_seed: int = SEED,
    num_samples: int = EXP_NUM_SAMPLES,
    deltas: List[float] = None,
) -> List[dict]:
    """运行强化版实验一"""
    if deltas is None:
        deltas = DELTA_SWEEP

    os.makedirs(RESULTS_DIR, exist_ok=True)
    rows = []

    for model_type in ["mlp", "resnet", "transformer"]:
        create_fn = get_create_shards_fn(model_type)
        for n_hops in TOPOLOGY_DEPTHS:
            route_id = f"route_{model_type}_{n_hops}"
            print(f"  Model={model_type}, N={n_hops}")

            ref_shards = create_fn(num_shards=n_hops, seed=base_seed)
            proxy_shards = create_fn(num_shards=n_hops, seed=base_seed + 999)
            keys = [generate_key(seed=i) for i in range(n_hops)]

            ref_nodes = create_node_chain(ref_shards, keys, route_id=route_id)
            proxy_nodes = create_node_chain(proxy_shards, keys, route_id=route_id)

            # 预训练攻击器
            calib_inputs = generate_test_inputs(model_type, 256, seed=base_seed + 12000 + n_hops)
            w_aug = _fit_query_adaptive_affine(ref_nodes, proxy_nodes, calib_inputs, route_id=route_id)
            distilled = _train_distilled_surrogate(
                ref_nodes, model_type=model_type, route_id=route_id, base_seed=base_seed + n_hops
            )

            inputs = generate_test_inputs(model_type, num_samples, seed=base_seed + 2000 + n_hops)

            attack_names = [
                "random_proxy",
                "query_adaptive",
                "distilled_proxy",
                "single_machine_full_model",
            ]
            baseline_accept = {k: {d: 0 for d in deltas} for k in attack_names}
            method_c_accept = {k: 0 for k in attack_names}

            for x in inputs:
                sid, z0, t_exp, _ = create_session(route_id, "v1", x, enc_mode="int8")

                y_ref, z_ref = reference_execution(ref_nodes, x, sid, z0, enc_mode="int8")
                y_proxy, z_proxy, _ = run_chain(proxy_nodes, x, sid, z0, enc_mode="int8")

                # 4 类攻击样本
                y_query = _apply_query_adaptive_affine(y_proxy, w_aug)
                with torch.no_grad():
                    y_distill = distilled(x).reshape_as(y_ref)
                y_single = y_ref.detach().clone()

                attacks = [
                    AttackPack("random_proxy", y_proxy, z_proxy),
                    AttackPack("query_adaptive", y_query, "INVALID_CHAIN"),
                    AttackPack("distilled_proxy", y_distill, "INVALID_CHAIN"),
                    AttackPack("single_machine_full_model", y_single, "INVALID_CHAIN"),
                ]

                for attack in attacks:
                    for d in deltas:
                        if verify_baseline_a(attack.y_adv, y_ref, delta=d):
                            baseline_accept[attack.name][d] += 1
                    if verify_chain(
                        attack.y_adv, attack.z_adv, y_ref, z_ref, enc_mode="int8", t_exp=t_exp
                    ):
                        method_c_accept[attack.name] += 1

            for attack_name in attack_names:
                far = method_c_accept[attack_name] / num_samples
                for d in deltas:
                    asr = baseline_accept[attack_name][d] / num_samples
                    rows.append({
                        "model": model_type,
                        "N": n_hops,
                        "attack": attack_name,
                        "delta": f"{d:.6g}",
                        "ASR_Baseline_A": f"{asr:.4f}",
                        "FAR_Method_C": f"{far:.4f}",
                    })
                print(
                    f"    attack={attack_name:>24s}, "
                    f"ASR@1e-3={baseline_accept[attack_name][1e-3] / num_samples:.4f}, "
                    f"ASR@1.0={baseline_accept[attack_name][1.0] / num_samples:.4f}, "
                    f"FAR={far:.4f}"
                )

    out_csv = os.path.join(RESULTS_DIR, "exp1_strengthened_proxy.csv")
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["model", "N", "attack", "delta", "ASR_Baseline_A", "FAR_Method_C"]
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nResults saved to {out_csv}")
    return rows


if __name__ == "__main__":
    print("=" * 72)
    print("Experiment 1 (Strengthened): Delta Sweep + Query-Adaptive/Distilled Proxy")
    print("=" * 72)
    run_exp1_strengthened()
