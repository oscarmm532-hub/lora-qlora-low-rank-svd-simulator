import numpy as np
from lora_engine import LowRankMLP, full_finetune_w2, lora_finetune_w2, pretrain_base_model


def generate_shifted_datasets(
    d_in: int = 8,
    n_pre: int = 450,
    n_ft: int = 260,
    n_val: int = 180,
    shift_strength: float = 0.85,
    seed: int = 42,
) -> dict:
  """Genera un dataset origen (pre-training) y uno adaptado con cambio de dominio de bajo rango."""
  rng = np.random.default_rng(seed)

  X_pre = rng.normal(0.0, 1.0, size=(n_pre, d_in))
  X_ft = rng.normal(0.0, 1.0, size=(n_ft, d_in))
  X_val = rng.normal(0.0, 1.0, size=(n_val, d_in))

  # Proyección base compartida
  w_base = rng.normal(0.0, 0.8, size=(d_in, 3))
  # Perturbación de rango bajo (r=2) para simular adaptación de tarea
  u_shift = rng.normal(0.0, 1.0, size=(d_in, 2))
  v_shift = rng.normal(0.0, 1.0, size=(2, 3))
  w_ft = w_base + shift_strength * (u_shift @ v_shift) / np.sqrt(2.0)

  def _target(X: np.ndarray, W: np.ndarray, noise: float = 0.08) -> np.ndarray:
    z = X @ W
    y = np.sin(z[:, 0]) + 0.65 * np.tanh(z[:, 1]) - 0.35 * (z[:, 2] ** 2)
    y += rng.normal(0.0, noise, size=len(X))
    return y.reshape(-1, 1)

  return {
      "X_pre": X_pre,
      "y_pre": _target(X_pre, w_base),
      "X_ft": X_ft,
      "y_ft": _target(X_ft, w_ft),
      "X_val": X_val,
      "y_val": _target(X_val, w_ft),
  }


def run_lora_rank_benchmark(
    d_hidden: int = 64,
    selected_rank: int = 4,
    alpha: float = 16.0,
    ft_steps: int = 180,
    shift_strength: float = 0.85,
    seed: int = 42,
) -> dict:
  """Ejecuta pre-training, Full Fine-Tuning y barrido LoRA sobre distintos rangos r."""
  d_in = 8
  data = generate_shifted_datasets(d_in=d_in, shift_strength=shift_strength, seed=seed)

  base = LowRankMLP(d_in=d_in, d_hidden=d_hidden, d_out=1, seed=seed)
  pre_losses = pretrain_base_model(base, data["X_pre"], data["y_pre"], steps=200, lr=0.015)

  frozen_mse = base.mse_loss(data["X_val"], data["y_val"])
  full_res = full_finetune_w2(
      base,
      data["X_val"],
      data["y_val"],
      data["X_ft"],
      data["y_ft"],
      steps=ft_steps,
      lr=0.02,
  )

  ranks = sorted(list({1, 2, 4, 8, 16, selected_rank}))
  ranks = [r for r in ranks if r <= d_hidden]
  rank_results = {}
  for r in ranks:
    rank_results[r] = lora_finetune_w2(
        base,
        data["X_val"],
        data["y_val"],
        data["X_ft"],
        data["y_ft"],
        rank=r,
        alpha=alpha,
        steps=ft_steps,
        lr=0.03,
        seed=seed + r,
    )

  # Energía acumulada de los valores singulares de ΔW_full
  sv = full_res["singular_values"]
  sv_energy = np.cumsum(sv**2) / max(float(np.sum(sv**2)), 1e-12)

  return {
      "d_hidden": d_hidden,
      "pre_losses": pre_losses,
      "frozen_mse": frozen_mse,
      "full_res": full_res,
      "rank_results": rank_results,
      "selected_rank": selected_rank,
      "sv_energy": sv_energy,
  }
