#!/usr/bin/env python3
import argparse
import gzip
import os
from pathlib import Path
import urllib.request

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pennylane as qml


PAULIS = {
    "FCS": ("ZII", "IZI", "IIZ", "ZZI", "ZIZ", "IZZ", "ZZZ"),
    "BACS": ("XII", "YII", "ZII", "IXI", "IYI", "IZI", "IIZ"),
    "FACS": ("XII", "YII", "ZXI", "ZYI", "ZZX", "ZZY", "ZZZ"),
}

DATA_DIR = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "qme/fashion-mnist"
BASE_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/"


def make_qnode(geometry, n_layers=4, basis=None):
    dev = qml.device("default.qubit", wires=8)
    pauli_map = {"X": qml.PauliX, "Y": qml.PauliY, "Z": qml.PauliZ}
    observables = []
    for string in PAULIS[geometry]:
        factors = [pauli_map[ch](w) for w, ch in enumerate(string) if ch != "I"]
        observables.append(qml.prod(*factors))

    @qml.qnode(dev, interface="jax")
    def circuit(x, params):
        qml.AmplitudeEmbedding(x, wires=range(8), normalize=False)
        for layer in range(n_layers):
            for wire in range(8):
                qml.RX(params[layer, wire, 0], wires=wire)
                qml.RY(params[layer, wire, 1], wires=wire)
            for wire in range(8):
                qml.CNOT(wires=[wire, (wire + 1) % 8])
        if basis is not None:
            for wire, ch in enumerate(basis):
                if ch == "Y":
                    qml.adjoint(qml.S)(wires=wire)
                if ch in ("X", "Y"):
                    qml.Hadamard(wires=wire)
            return qml.probs(wires=[0, 1, 2])
        return [qml.expval(op) for op in observables]

    return circuit


def load_fashion(data_dir=DATA_DIR):
    data_dir = Path(data_dir).expanduser()
    data_dir.mkdir(parents=True, exist_ok=True)
    files = (
        "train-images-idx3-ubyte.gz",
        "train-labels-idx1-ubyte.gz",
        "t10k-images-idx3-ubyte.gz",
        "t10k-labels-idx1-ubyte.gz",
    )
    for name in files:
        path = data_dir / name
        if not path.exists():
            print(f"Downloading {name} ...", flush=True)
            urllib.request.urlretrieve(BASE_URL + name, path)

    out = []
    for prefix, count in (("train", 60000), ("t10k", 10000)):
        with gzip.open(data_dir / f"{prefix}-images-idx3-ubyte.gz", "rb") as f:
            images = np.frombuffer(f.read(), dtype=np.uint8, offset=16)
        with gzip.open(data_dir / f"{prefix}-labels-idx1-ubyte.gz", "rb") as f:
            labels = np.frombuffer(f.read(), dtype=np.uint8, offset=8).astype(np.int32)
        images = images.reshape(count, 28, 28, 1).astype(np.float32) / 255.0
        images = jax.image.resize(jnp.asarray(images), (count, 16, 16, 1), method="bilinear")
        images = images.reshape(count, 256)
        images = images / (jnp.linalg.norm(images, axis=1, keepdims=True) + 1e-12)
        out.extend((np.asarray(images), labels))
    return tuple(out)


def split_indices(labels, seed, train_size=15000, val_size=5000):
    rng = np.random.RandomState(seed + 999)
    nt, nv = train_size // 10, val_size // 10
    tr_idx, val_idx = [], []
    for c in range(10):
        idx = np.flatnonzero(labels == c)
        rng.shuffle(idx)
        tr_idx.append(idx[:nt])
        val_idx.append(idx[nt:nt + nv])
    return np.concatenate(tr_idx), np.concatenate(val_idx)


def sample_triplets(labels, rng, batch_size, class_indices):
    triplets = np.empty((3, batch_size), dtype=np.int32)
    for i in range(batch_size):
        a = rng.randint(0, len(labels))
        cls = labels[a]
        p = a
        while p == a:
            p = rng.choice(class_indices[cls])
        neg_cls = cls
        while neg_cls == cls:
            neg_cls = rng.randint(0, 10)
        n = rng.choice(class_indices[neg_cls])
        triplets[:, i] = (a, p, n)
    return triplets


def embed_data(forward, params, images, batch_size=256):
    chunks = []
    for start in range(0, len(images), batch_size):
        batch = images[start:start + batch_size]
        n = len(batch)
        if n < batch_size:
            batch = np.pad(batch, ((0, batch_size - n), (0, 0)), mode="edge")
        chunks.append(np.asarray(forward(batch, params))[:n])
    return np.concatenate(chunks, axis=0)


def loo_proto_accuracy(features, labels, normalized):
    features = np.asarray(features, dtype=np.float64)
    sums = np.stack([features[labels == c].sum(axis=0) for c in range(10)])
    counts = np.bincount(labels, minlength=10)
    means = sums / counts[:, None]
    if normalized:
        means /= np.linalg.norm(means, axis=1, keepdims=True) + 1e-12
    dists = (features ** 2).sum(axis=1, keepdims=True) + (means ** 2).sum(axis=1) - 2 * features @ means.T
    own_means = (sums[labels] - features) / (counts[labels, None] - 1)
    if normalized:
        own_means /= np.linalg.norm(own_means, axis=1, keepdims=True) + 1e-12
    dists[np.arange(len(labels)), labels] = ((features - own_means) ** 2).sum(axis=1)
    return float(np.mean(dists.argmin(axis=1) == labels))


def train(args):
    out_path = Path(args.output) if args.output else Path("checkpoints") / (
        f"{args.geometry}_{args.mode}_l{args.layers}_seed{args.seed}.npz"
    )
    x_pool, y_pool, _, _ = load_fashion(args.data_dir)
    tr_idx, val_idx = split_indices(y_pool, args.seed, args.train_size, args.val_size)
    x_tr, y_tr = x_pool[tr_idx], y_pool[tr_idx]
    x_val, y_val = x_pool[val_idx], y_pool[val_idx]
    class_indices = [np.flatnonzero(y_tr == c) for c in range(10)]

    rng = np.random.RandomState(args.seed + 123)
    normalized = args.mode == "N"
    circuit = make_qnode(args.geometry, args.layers)
    forward = jax.jit(jax.vmap(lambda x, p: jnp.asarray(circuit(x, p)), in_axes=(0, None)))

    key = jax.random.PRNGKey(args.seed)
    params = (jax.random.normal(key, (args.layers, 8, 3), dtype=jnp.float32) * 0.1)[:, :, :2]
    optimizer = optax.adam(args.lr)
    opt_state = optimizer.init(params)

    def loss_fn(p, xa, xp, xn):
        va, vp, vn = forward(xa, p), forward(xp, p), forward(xn, p)
        reg = 0.0
        if args.lambda_reg > 0.0:
            raw = jnp.concatenate((va, vp, vn), axis=0)
            reg = args.lambda_reg * jnp.mean(1.0 / (jnp.sum(raw ** 2, axis=1) + 1e-6))
        if normalized:
            va = va / (jnp.linalg.norm(va, axis=1, keepdims=True) + 1e-12)
            vp = vp / (jnp.linalg.norm(vp, axis=1, keepdims=True) + 1e-12)
            vn = vn / (jnp.linalg.norm(vn, axis=1, keepdims=True) + 1e-12)
        d_pos = jnp.sum((va - vp) ** 2, axis=1)
        d_neg = jnp.sum((va - vn) ** 2, axis=1)
        return jnp.maximum(d_pos - d_neg + args.margin, 0.0).mean() + reg

    @jax.jit
    def update_step(p, state, xa, xp, xn):
        loss, grads = jax.value_and_grad(loss_fn)(p, xa, xp, xn)
        updates, state = optimizer.update(grads, state, p)
        return optax.apply_updates(p, updates), state, loss

    ckpt_hist, val_hist, loss_hist = [], [], []
    n_batches = (len(x_tr) + args.batch_size - 1) // args.batch_size
    print(f"{args.geometry} ({args.mode}) | L={args.layers} | seed={args.seed}", flush=True)

    for ep in range(1, args.epochs + 1):
        ep_loss = 0.0
        for _ in range(n_batches):
            a, pos, neg = sample_triplets(y_tr, rng, args.batch_size, class_indices)
            params, opt_state, b_loss = update_step(params, opt_state, x_tr[a], x_tr[pos], x_tr[neg])
            ep_loss += float(b_loss) / n_batches

        val_feat = embed_data(forward, params, x_val, args.eval_batch_size)
        if normalized:
            val_feat = val_feat / (np.linalg.norm(val_feat, axis=1, keepdims=True) + 1e-12)
        val_acc = loo_proto_accuracy(val_feat, y_val, normalized)

        ckpt_hist.append(np.asarray(params).copy())
        val_hist.append(val_acc)
        loss_hist.append(ep_loss)
        print(f"epoch {ep:02d} | loss {ep_loss:.4f} | val_acc {val_acc * 100:.2f}%", flush=True)

    smoothed = [np.mean(val_hist[max(0, i - 1):min(args.epochs, i + 2)]) for i in range(args.epochs)]
    best = int(np.argmax(smoothed))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        params=ckpt_hist[best],
        geometry=args.geometry,
        mode=args.mode,
        seed=args.seed,
        epoch=best + 1,
        lambda_reg=args.lambda_reg,
        train_size=args.train_size,
        val_size=args.val_size,
    )
    print(f"saved best checkpoint (epoch {best + 1:02d}, val {smoothed[best] * 100:.2f}%) -> {out_path}")

    if args.history:
        Path(args.history).parent.mkdir(parents=True, exist_ok=True)
        table = np.column_stack((np.arange(1, args.epochs + 1), loss_hist, val_hist, smoothed))
        np.savetxt(args.history, table, delimiter=",", fmt="%.6f",
                   header="epoch,train_loss,val_loo,val_smoothed", comments="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--geometry", choices=list(PAULIS), default="FCS")
    parser.add_argument("--mode", choices=("U", "N"), default="N")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--margin", type=float, default=0.5)
    parser.add_argument("--lambda_reg", type=float, default=0.0)
    parser.add_argument("--train-size", type=int, default=15000)
    parser.add_argument("--val-size", type=int, default=5000)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--history", type=Path, default=None)
    train(parser.parse_args())
