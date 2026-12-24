import os
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from benchmark_tasks import run_lora_rank_benchmark
from lora_engine import memory_estimate_mb

st.set_page_config(
    page_title="LoRA & QLoRA Low-Rank SVD Simulator",
    page_icon="🧠",
    layout="wide",
)

st.title("🧠 LoRA & QLoRA Low-Rank Adaptation (SVD) Simulator")
st.markdown(
    "From-scratch **LoRA** implementation built with **Python**, **NumPy**, **Pandas**, **Matplotlib**,"
    " and **Streamlit** to compare **Full Fine-Tuning** vs. low-rank adapters ($W_0 + \\frac{\\alpha}{r}AB$),"
    " analyze the **SVD singular-value spectrum** of $\\Delta W$, and quantify trainable parameter & memory compression."
)

with st.sidebar:
  st.header("LoRA & Model Controls")
  d_hidden = st.selectbox("Hidden Layer Dimension (d × d)", [32, 48, 64, 96], index=2)
  selected_rank = st.select_slider("Selected LoRA Rank (r)", options=[1, 2, 4, 8, 16], value=4)
  alpha = st.slider("LoRA Scaling (α)", 4.0, 32.0, 16.0, 4.0)
  ft_steps = st.slider("Adaptation Steps", 80, 260, 160, 20)
  shift_strength = st.slider("Domain Shift Strength", 0.3, 1.4, 0.85, 0.1)
  seed = st.number_input("Random Seed", min_value=1, max_value=999, value=42, step=1)

res = run_lora_rank_benchmark(
    d_hidden=d_hidden,
    selected_rank=selected_rank,
    alpha=alpha,
    ft_steps=ft_steps,
    shift_strength=shift_strength,
    seed=int(seed),
)

sel = res["rank_results"][selected_rank]
full = res["full_res"]
energy_at_r = 100.0 * float(res["sv_energy"][min(selected_rank - 1, len(res["sv_energy"]) - 1)])

m1, m2, m3, m4 = st.columns(4)
m1.metric(f"LoRA (r={selected_rank}) Val MSE", f"{sel['final_mse']:.4f}", delta=f"{sel['final_mse'] - full['final_mse']:+.4f} vs Full")
m2.metric("Full Fine-Tuning MSE", f"{full['final_mse']:.4f}", delta=f"Frozen: {res['frozen_mse']:.3f}")
m3.metric("Trainable Params", f"{sel['trainable_params']:,}", delta=f"{sel['param_ratio_pct']:.1f}% of W₂")
m4.metric(f"SVD Energy @ r={selected_rank}", f"{energy_at_r:.1f}%")

col_loss, col_svd = st.columns([1.1, 1.0])

with col_loss:
  st.subheader("1. Validation MSE: Full FT vs. LoRA Ranks")
  fig1, ax1 = plt.subplots(figsize=(6.4, 4.4), dpi=120)
  steps = np.arange(1, ft_steps + 1)
  ax1.axhline(res["frozen_mse"], color="#6b7280", linestyle=":", linewidth=1.6, label=f"Frozen Base ({res['frozen_mse']:.3f})")
  ax1.plot(steps, full["val_losses"], color="#111827", linewidth=2.3, linestyle="--", label=f"Full FT ({full['trainable_params']:,} params)")
  ax1.plot(steps, sel["val_losses"], color="#2563eb", linewidth=2.3, label=f"LoRA r={selected_rank} ({sel['trainable_params']:,} params)")
  if 1 in res["rank_results"] and selected_rank != 1:
    ax1.plot(steps, res["rank_results"][1]["val_losses"], color="#f59e0b", linewidth=1.6, alpha=0.85, label="LoRA r=1")
  ax1.set_xlabel("Fine-Tuning Step")
  ax1.set_ylabel("Validation MSE")
  ax1.set_title("Adaptation Convergence on Shifted Domain", fontsize=10.1, fontweight="bold")
  ax1.legend(fontsize=8.0, loc="upper right")
  ax1.grid(True, linestyle="--", alpha=0.35)
  fig1.subplots_adjust(left=0.13, right=0.97, top=0.90, bottom=0.13)
  st.pyplot(fig1)
  plt.close(fig1)

with col_svd:
  st.subheader("2. Singular Value Spectrum of ΔW_full (SVD)")
  fig2, ax2 = plt.subplots(figsize=(6.0, 4.4), dpi=120)
  k_max = min(20, len(full["singular_values"]))
  ks = np.arange(1, k_max + 1)
  sv_norm = full["singular_values"][:k_max] / max(full["singular_values"][0], 1e-12)
  ax2.bar(ks, sv_norm, color="#10b981", alpha=0.82, label="Normalized σᵢ")
  ax2.axvline(selected_rank, color="#dc2626", linestyle="--", linewidth=1.8, label=f"Selected r = {selected_rank}")
  ax2.set_xlabel("Singular Value Index i")
  ax2.set_ylabel("Normalized σᵢ / σ₁")
  ax2.set_title("Low-Rank Structure of Full Weight Update", fontsize=10.1, fontweight="bold")
  ax2.legend(fontsize=8.0, loc="upper right")
  ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
  fig2.subplots_adjust(left=0.13, right=0.97, top=0.90, bottom=0.13)
  st.pyplot(fig2)
  plt.close(fig2)

st.subheader("3. Rank Sweep & Projected Memory Scaling (4096×4096 Transformer Layer)")
rows = []
for r, r_data in sorted(res["rank_results"].items()):
  rows.append({
      "Method": f"LoRA (r={r})",
      "Trainable Params (W₂)": r_data["trainable_params"],
      "% of Full Layer": round(r_data["param_ratio_pct"], 2),
      "Final Val MSE": round(r_data["final_mse"], 4),
      "4096² Layer Mem (FP16 LoRA, MB)": round(memory_estimate_mb(4096, r, full_ft=False, qlora_4bit=False), 2),
      "4096² Layer Mem (QLoRA 4-bit, MB)": round(memory_estimate_mb(4096, r, full_ft=False, qlora_4bit=True), 2),
  })
rows.append({
    "Method": "Full Fine-Tuning",
    "Trainable Params (W₂)": full["trainable_params"],
    "% of Full Layer": 100.0,
    "Final Val MSE": round(full["final_mse"], 4),
    "4096² Layer Mem (FP16 LoRA, MB)": round(memory_estimate_mb(4096, d_hidden, full_ft=True, qlora_4bit=False), 2),
    "4096² Layer Mem (QLoRA 4-bit, MB)": round(memory_estimate_mb(4096, d_hidden, full_ft=True, qlora_4bit=False), 2),
})
st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
