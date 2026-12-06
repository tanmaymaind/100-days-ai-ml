"""Day 20 — Convolutional Neural Network from scratch (NumPy only).

Classifies 16x16 grayscale images of three synthetic shapes (circle, square,
triangle) with a tiny CNN built from first principles:

    Conv(3x3, 8 filters) -> ReLU -> MaxPool(2x2) -> Dense(32) -> ReLU -> Dense(3)
    -> softmax + cross-entropy, trained with mini-batch SGD.

Everything is implemented by hand: im2col convolution, max-pool argmax
routing, and backprop through every layer. No sklearn, no PyTorch.

Usage:
    python3 cnn.py
Outputs: training_curves.svg, samples.svg
"""

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 20
SIZE = 16
N_CLASSES = 3
rng = np.random.default_rng(SEED)


# ---------------------------------------------------------------- data
def make_shape(kind, rng):
    """One 16x16 image: 0=circle, 1=square, 2=triangle, with jitter + noise."""
    img = np.zeros((SIZE, SIZE))
    cx = rng.uniform(5.5, 10.5)
    cy = rng.uniform(5.5, 10.5)
    r = rng.uniform(3.0, 4.5)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    if kind == 0:  # circle
        mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= r**2
    elif kind == 1:  # square
        mask = (np.abs(xx - cx) <= r) & (np.abs(yy - cy) <= r)
    else:  # triangle, apex up: vertices (cx, cy-r), (cx-r, cy+r), (cx+r, cy+r)
        mask = (yy >= cy - r) & (yy <= cy + r) & (
            np.abs(xx - cx) <= (yy - (cy - r)) / 2.0
        )
    img[mask] = 1.0
    img += rng.normal(0.0, 0.05, img.shape)
    return np.clip(img, 0.0, 1.0)


def make_dataset(n_per_class, rng):
    X, y = [], []
    for kind in range(N_CLASSES):
        for _ in range(n_per_class):
            X.append(make_shape(kind, rng))
            y.append(kind)
    X = np.array(X)
    y = np.array(y)
    perm = rng.permutation(len(y))
    return X[perm], y[perm]


# ---------------------------------------------------------------- layers
def relu(x):
    return np.maximum(0, x)


def relu_grad(x):
    return (x > 0).astype(float)


class Conv:
    """Single-channel 3x3 convolution, stride 1, no padding, via im2col."""

    def __init__(self, n_filters, k=3):
        self.k = k
        self.W = rng.normal(0, np.sqrt(2.0 / (k * k)), (n_filters, k, k))
        self.b = np.zeros(n_filters)

    def forward(self, x):  # x: (N, H, W)
        N, H, W = x.shape
        k, F = self.k, self.W.shape[0]
        Hout, Wout = H - k + 1, W - k + 1
        self.x_shape = x.shape
        cols = np.zeros((N, Hout * Wout, k * k))
        for i in range(Hout):
            for j in range(Wout):
                cols[:, i * Wout + j, :] = x[:, i : i + k, j : j + k].reshape(N, -1)
        self.cols = cols
        out = cols @ self.W.reshape(F, -1).T + self.b  # (N, Hout*Wout, F)
        return out.transpose(0, 2, 1).reshape(N, F, Hout, Wout)

    def backward(self, dout, lr):  # dout: (N, F, Hout, Wout)
        N, F, Hout, Wout = dout.shape
        k = self.k
        dout_r = dout.transpose(0, 2, 3, 1).reshape(N, Hout * Wout, F)
        dW = np.einsum("nif,nip->fp", dout_r, self.cols).reshape(self.W.shape)
        db = dout_r.sum(axis=(0, 1))
        dcols = dout_r @ self.W.reshape(F, -1)  # (N, Hout*Wout, k*k)
        # scatter patches back into the input image (col2im)
        dx = np.zeros(self.x_shape)
        idx_i, idx_j = np.meshgrid(np.arange(Hout), np.arange(Wout), indexing="ij")
        base_i = idx_i.reshape(-1)  # (Hout*Wout,)
        base_j = idx_j.reshape(-1)
        off = np.arange(k)
        oi, oj = np.meshgrid(off, off, indexing="ij")
        oi, oj = oi.reshape(-1), oj.reshape(-1)  # (k*k,)
        n_idx = np.repeat(np.arange(N), Hout * Wout * k * k)
        i_idx = np.tile(np.repeat(base_i, k * k), N) + np.tile(oi, N * Hout * Wout)
        j_idx = np.tile(np.repeat(base_j, k * k), N) + np.tile(oj, N * Hout * Wout)
        np.add.at(dx, (n_idx, i_idx, j_idx), dcols.reshape(-1))
        self.W -= lr * dW
        self.b -= lr * db
        return dx


class MaxPool:
    """2x2 max-pool, stride 2; backward routes the gradient to the argmax."""

    def forward(self, x):  # x: (N, C, H, W), H and W even
        N, C, H, W = x.shape
        self.x_shape = x.shape
        xr = x.reshape(N, C, H // 2, 2, W // 2, 2)
        self.argmax = xr.reshape(N, C, H // 2, W // 2, 4).argmax(axis=-1)
        return xr.max(axis=(3, 5))

    def backward(self, dout):  # dout: (N, C, H/2, W/2)
        N, C, H, W = self.x_shape
        dx = np.zeros(self.x_shape)
        dxr = dx.reshape(N, C, H // 2, W // 2, 4)
        np.put_along_axis(dxr, self.argmax[..., None], dout[..., None], axis=-1)
        return dx


class Dense:
    def __init__(self, n_in, n_out):
        self.W = rng.normal(0, np.sqrt(2.0 / n_in), (n_in, n_out))
        self.b = np.zeros(n_out)

    def forward(self, x):
        self.x = x
        return x @ self.W + self.b

    def backward(self, dout, lr):
        dW = self.x.T @ dout
        db = dout.sum(axis=0)
        dx = dout @ self.W.T
        self.W -= lr * dW
        self.b -= lr * db
        return dx


def softmax(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def cross_entropy(probs, y):
    N = len(y)
    return -np.log(probs[np.arange(N), y] + 1e-12).mean()


# ---------------------------------------------------------------- model
class TinyCNN:
    def __init__(self):
        self.conv = Conv(n_filters=8, k=3)
        self.pool = MaxPool()
        # 16x16 -> conv 14x14x8 -> pool 7x7x8 = 392 features
        self.fc1 = Dense(7 * 7 * 8, 32)
        self.fc2 = Dense(32, N_CLASSES)

    def forward(self, x):
        self.conv_out = self.conv.forward(x)
        self.relu1_in = self.conv_out
        a1 = relu(self.conv_out)
        self.pool_out = self.pool.forward(a1)
        flat = self.pool_out.reshape(len(x), -1)
        self.fc1_in = relu(self.fc1.forward(flat))
        logits = self.fc2.forward(self.fc1_in)
        return logits, softmax(logits)

    def train_step(self, x, y, lr):
        logits, probs = self.forward(x)
        loss = cross_entropy(probs, y)
        N = len(y)
        dlogits = probs.copy()
        dlogits[np.arange(N), y] -= 1
        dlogits /= N
        d = self.fc2.backward(dlogits, lr)                       # -> fc1_in
        d = d * relu_grad(self.fc1_in)                            # ReLU after fc1
        d = self.fc1.backward(d, lr)                              # -> flat pool out
        d = d.reshape(self.pool_out.shape)                        # -> pool out
        d = self.pool.backward(d)                                 # -> ReLU after conv
        d = d * relu_grad(self.relu1_in)                          # ReLU after conv
        self.conv.backward(d, lr)                                 # -> input
        return loss

    def predict(self, x):
        _, probs = self.forward(x)
        return probs.argmax(axis=1)


def accuracy(model, X, y):
    preds = np.concatenate(
        [model.predict(X[i : i + 128]) for i in range(0, len(X), 128)]
    )
    return (preds == y).mean(), preds


# ---------------------------------------------------------------- run
def main():
    X_train, y_train = make_dataset(200, rng)   # 600 images
    X_test, y_test = make_dataset(50, rng)     # 150 images
    print(f"train: {X_train.shape}, test: {X_test.shape}")

    model = TinyCNN()
    epochs, batch, lr = 40, 32, 0.05
    train_losses, train_accs, test_accs = [], [], []

    for epoch in range(epochs):
        perm = rng.permutation(len(y_train))
        X_train, y_train = X_train[perm], y_train[perm]
        epoch_loss = 0.0
        for i in range(0, len(y_train), batch):
            epoch_loss += model.train_step(
                X_train[i : i + batch], y_train[i : i + batch], lr
            ) * len(X_train[i : i + batch])
        epoch_loss /= len(y_train)
        tr_acc, _ = accuracy(model, X_train, y_train)
        te_acc, _ = accuracy(model, X_test, y_test)
        train_losses.append(epoch_loss)
        train_accs.append(tr_acc)
        test_accs.append(te_acc)
        if epoch == 0 or (epoch + 1) % 5 == 0:
            print(
                f"epoch {epoch+1:2d}/{epochs}  loss={epoch_loss:.4f}  "
                f"train_acc={tr_acc:.4f}  test_acc={te_acc:.4f}"
            )

    test_acc, test_preds = accuracy(model, X_test, y_test)
    names = ["circle", "square", "triangle"]
    print(f"\nFINAL test accuracy: {test_acc:.4f} ({int(test_acc*len(y_test))}/{len(y_test)})")
    print("Confusion matrix (rows=true, cols=predicted):")
    cm = np.zeros((3, 3), dtype=int)
    for t, p in zip(y_test, test_preds):
        cm[t, p] += 1
    print("            " + "  ".join(f"{n:>8}" for n in names))
    for t, row in enumerate(cm):
        print(f"{names[t]:>10}  " + "  ".join(f"{v:8d}" for v in row))
    print(f"conv filters learned: {model.conv.W.shape}, "
          f"fc1: {model.fc1.W.shape}, fc2: {model.fc2.W.shape}")
    print(f"RESULTS test_acc={test_acc:.4f} final_loss={train_losses[-1]:.4f} "
          f"epoch1_loss={train_losses[0]:.4f}")

    # ---- plots
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(train_losses, marker="o", ms=3)
    ax[0].set_title("Training loss (cross-entropy)")
    ax[0].set_xlabel("epoch")
    ax[0].set_ylabel("loss")
    ax[0].grid(alpha=0.3)
    ax[1].plot(train_accs, marker="o", ms=3, label="train")
    ax[1].plot(test_accs, marker="s", ms=3, label="test")
    ax[1].set_title("Accuracy")
    ax[1].set_xlabel("epoch")
    ax[1].set_ylabel("accuracy")
    ax[1].set_ylim(0, 1.05)
    ax[1].legend()
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("training_curves.svg")
    plt.close(fig)

    fig, axes = plt.subplots(3, 3, figsize=(6, 6))
    for kind in range(3):
        for j in range(3):
            ax = axes[kind, j]
            ax.imshow(make_shape(kind, rng), cmap="gray", vmin=0, vmax=1)
            ax.set_title(names[kind] if j == 0 else "", loc="left")
            ax.axis("off")
    fig.suptitle("Example shapes (with position/size jitter + noise)")
    fig.tight_layout()
    fig.savefig("samples.svg")
    plt.close(fig)
    print("saved training_curves.svg, samples.svg")


if __name__ == "__main__":
    main()
