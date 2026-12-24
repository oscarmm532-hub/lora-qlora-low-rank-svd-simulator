# LoRA & QLoRA Low-Rank Adaptation (SVD) Simulator

A from-scratch **Parameter-Efficient Fine-Tuning (PEFT)** simulator built with **Python**, **NumPy**, **Pandas**, **Matplotlib**, and **Streamlit** that implements **LoRA** ($W_0 + \frac{\alpha}{r}AB$) on a pretrained MLP, compares convergence against **Full Fine-Tuning**, analyzes the **SVD singular-value spectrum** of $\Delta W$, and projects **FP16 vs. 4-bit QLoRA** memory savings on a $4096 \times 4096$ Transformer layer.

🚀 **Live Demo:** [Try the LoRA & QLoRA SVD Simulator Here](https://oscar-lora-svd-simulator.streamlit.app/)

## Modular LoRA / SVD Benchmarking Architecture
```mermaid
flowchart LR
    A["Pretrained Base MLP<br/>Frozen Weights W2₀"] --> B["Domain-Shifted Dataset<br/>Low-Rank Task Perturbation"]
    B --> C["Full Fine-Tuning Baseline<br/>ΔW_full & SVD Spectrum (σᵢ)"]
    B --> D["LoRA Adapters (r ≪ d)<br/>(α/r) · (A @ B) Training"]
    C & D --> E["Rank Sweep & Memory Scaling<br/>Val MSE • % Params • QLoRA 4-bit MB"]
```

## Project Structure
* `src/lora_engine.py` — Implements the **LowRankMLP** in pure NumPy, source-task pretraining, full fine-tuning on $W_2$ with SVD decomposition, **LoRA** adapter training (Gaussian $A$, zero-initialized $B$), and FP16 / 4-bit QLoRA memory estimation.
* `src/benchmark_tasks.py` — Generates nonlinear datasets with controllable low-rank domain shift and runs rank sweeps across $r \in \{1, 2, 4, 8, 16\}$ alongside cumulative SVD energy calculation.
* `app.py` — Interactive Streamlit workstation with controls for hidden layer width, LoRA rank ($r$), scaling ($\alpha$), adaptation steps, and shift strength, visualizing validation MSE curves, the normalized singular-value spectrum, and projected memory scaling for a $4096 \times 4096$ layer.
* `requirements.txt` — Project dependencies.

## Key Technical Highlights
* **From-Scratch Backpropagation:** Computes exact gradients for both full weight updates ($\Delta W$) and low-rank factors ($dA, dB$) with zero deep-learning framework overhead.
* **SVD Rank Diagnostics:** Measures cumulative singular-value energy ($\sum_{i=1}^r \sigma_i^2 / \sum \sigma_i^2$) of $\Delta W_{\text{full}}$ to justify optimal rank selection empirically.
* **Memory Compression Analysis:** Compares trainable parameter counts and estimated optimizer + weight memory for **Full FT**, **FP16 LoRA**, and **4-bit QLoRA**.
<img width="923" height="405" alt="image" src="https://github.com/user-attachments/assets/4c6dd866-47cf-4c62-bb95-a624f17f66d1" />
