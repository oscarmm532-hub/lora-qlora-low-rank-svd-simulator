import numpy as np


def _relu(x: np.ndarray) -> np.ndarray:
  return np.maximum(0.0, x)


def _relu_grad(x: np.ndarray) -> np.ndarray:
  return (x > 0.0).astype(float)


class LowRankMLP:
  """MLP de 2 capas ocultas en NumPy puro para comparar Full FT vs. LoRA sobre W2."""

  def __init__(self, d_in: int = 8, d_hidden: int = 64, d_out: int = 1, seed: int = 42):
    rng = np.random.default_rng(seed)
    self.d_in = d_in
    self.d_hidden = d_hidden
    self.d_out = d_out

    # Inicialización He / Xavier
    self.W1 = rng.normal(0.0, np.sqrt(2.0 / d_in), size=(d_in, d_hidden))
    self.b1 = np.zeros(d_hidden, dtype=float)
    self.W2 = rng.normal(0.0, np.sqrt(2.0 / d_hidden), size=(d_hidden, d_hidden))
    self.b2 = np.zeros(d_hidden, dtype=float)
    self.W3 = rng.normal(0.0, np.sqrt(1.0 / d_hidden), size=(d_hidden, d_out))
    self.b3 = np.zeros(d_out, dtype=float)

  def clone(self) -> "LowRankMLP":
    copy_net = LowRankMLP(self.d_in, self.d_hidden, self.d_out)
    copy_net.W1 = self.W1.copy()
    copy_net.b1 = self.b1.copy()
    copy_net.W2 = self.W2.copy()
    copy_net.b2 = self.b2.copy()
    copy_net.W3 = self.W3.copy()
    copy_net.b3 = self.b3.copy()
    return copy_net

  def forward(self, X: np.ndarray, delta_W2: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    z1 = X @ self.W1 + self.b1
    h1 = _relu(z1)
    W2_eff = self.W2 if delta_W2 is None else (self.W2 + delta_W2)
    z2 = h1 @ W2_eff + self.b2
    h2 = _relu(z2)
    y_hat = h2 @ self.W3 + self.b3
    cache = {"X": X, "z1": z1, "h1": h1, "z2": z2, "h2": h2, "W2_eff": W2_eff}
    return y_hat, cache

  def mse_loss(self, X: np.ndarray, y: np.ndarray, delta_W2: np.ndarray | None = None) -> float:
    y_hat, _ = self.forward(X, delta_W2=delta_W2)
    return float(np.mean((y_hat - y) ** 2))


def pretrain_base_model(
    model: LowRankMLP,
    X_pre: np.ndarray,
    y_pre: np.ndarray,
    steps: int = 220,
    lr: float = 0.015,
) -> list[float]:
  """Preentrena el modelo base en la tarea origen."""
  n = X_pre.shape[0]
  losses = []
  for _ in range(steps):
    y_hat, c = model.forward(X_pre)
    err = (2.0 / n) * (y_hat - y_pre)
    losses.append(float(np.mean((y_hat - y_pre) ** 2)))

    dW3 = c["h2"].T @ err
    db3 = np.sum(err, axis=0)
    dh2 = err @ model.W3.T
    dz2 = dh2 * _relu_grad(c["z2"])
    dW2 = c["h1"].T @ dz2
    db2 = np.sum(dz2, axis=0)
    dh1 = dz2 @ model.W2.T
    dz1 = dh1 * _relu_grad(c["z1"])
    dW1 = c["X"].T @ dz1
    db1 = np.sum(dz1, axis=0)

    model.W3 -= lr * dW3
    model.b3 -= lr * db3
    model.W2 -= lr * dW2
    model.b2 -= lr * db2
    model.W1 -= lr * dW1
    model.b1 -= lr * db1
  return losses


def full_finetune_w2(
    base_model: LowRankMLP,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_ft: np.ndarray,
    y_ft: np.ndarray,
    steps: int = 180,
    lr: float = 0.02,
) -> dict:
  """Fine-tuning completo únicamente sobre la matriz W2 (d_hidden x d_hidden)."""
  net = base_model.clone()
  W2_init = base_model.W2.copy()
  n = X_ft.shape[0]
  val_losses = []

  for _ in range(steps):
    y_hat, c = net.forward(X_ft)
    err = (2.0 / n) * (y_hat - y_ft)
    dz2 = (err @ net.W3.T) * _relu_grad(c["z2"])
    dW2 = c["h1"].T @ dz2
    net.W2 -= lr * dW2
    val_losses.append(net.mse_loss(X_val, y_val))

  delta_W2 = net.W2 - W2_init
  singular_values = np.linalg.svd(delta_W2, compute_uv=False)
  return {
      "delta_W2": delta_W2,
      "val_losses": np.array(val_losses, dtype=float),
      "final_mse": float(val_losses[-1]),
      "trainable_params": int(net.W2.size),
      "singular_values": singular_values,
  }


def lora_finetune_w2(
    base_model: LowRankMLP,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_ft: np.ndarray,
    y_ft: np.ndarray,
    rank: int = 4,
    alpha: float = 16.0,
    steps: int = 180,
    lr: float = 0.03,
    seed: int = 7,
) -> dict:
  """Adaptación LoRA: W_eff = W2_0 + (alpha / r) * (A @ B) manteniendo W2_0 congelado."""
  rng = np.random.default_rng(seed)
  d = base_model.d_hidden
  scaling = alpha / max(rank, 1)

  # A: Gaussian init, B: Zero init (igual que el paper original de Hu et al., 2021)
  A = rng.normal(0.0, 1.0 / np.sqrt(d), size=(d, rank))
  B = np.zeros((rank, d), dtype=float)
  n = X_ft.shape[0]
  val_losses = []

  for _ in range(steps):
    delta_W2 = scaling * (A @ B)
    y_hat, c = base_model.forward(X_ft, delta_W2=delta_W2)
    err = (2.0 / n) * (y_hat - y_ft)
    dz2 = (err @ base_model.W3.T) * _relu_grad(c["z2"])
    dW2 = c["h1"].T @ dz2

    dA = scaling * (dW2 @ B.T)
    dB = scaling * (A.T @ dW2)
    A -= lr * dA
    B -= lr * dB

    delta_next = scaling * (A @ B)
    val_losses.append(base_model.mse_loss(X_val, y_val, delta_W2=delta_next))

  delta_final = scaling * (A @ B)
  trainable = int(A.size + B.size)
  return {
      "delta_W2": delta_final,
      "val_losses": np.array(val_losses, dtype=float),
      "final_mse": float(val_losses[-1]),
      "trainable_params": trainable,
      "param_ratio_pct": 100.0 * trainable / base_model.W2.size,
  }


def memory_estimate_mb(d_hidden: int, rank: int, full_ft: bool = True, qlora_4bit: bool = False) -> float:
  """Estimación educativa de memoria (pesos + gradientes + estados Adam en MB) escalada a capa."""
  n_base = d_hidden * d_hidden
  bytes_base = 0.5 if qlora_4bit else 2.0  # 4-bit NF4 vs FP16
  base_mem = n_base * bytes_base

  n_train = n_base if full_ft else (2 * d_hidden * rank)
  # Gradiente (2B) + momentos Adam m,v (8B) + copia FP16 trainable (2B)
  train_mem = n_train * 12.0
  return (base_mem + train_mem) / (1024.0 * 1024.0)
