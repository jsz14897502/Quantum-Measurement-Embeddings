#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from sklearn.neighbors import KNeighborsClassifier

from train_qme import (
    DATA_DIR,
    PAULIS,
    embed_data,
    load_fashion,
    make_qnode,
    sample_triplets,
    split_indices,
)


# Commuting measurement partitions on qubits {0, 1, 2}
GROUPS = {
    "FCS": [("ZZZ", PAULIS["FCS"])],
    "BACS": [
        ("XXZ", ("XII", "IXI", "IIZ")),
        ("YYZ", ("YII", "IYI")),
        ("ZZZ", ("ZII", "IZI")),
    ],
    "FACS": [(s.replace("I", "Z"), (s,)) for s in PAULIS["FACS"]],
}


def eval_finite_shots(geometry, seed, params, x_te, y_te, centroids, budgets, circuits, batch_size):
    strings = PAULIS[geometry]
    n_queries = len(x_te)
    estimates = np.zeros((len(budgets), n_queries, len(strings)))
    bits = (np.arange(8)[:, None] >> np.array([2, 1, 0])) & 1
    chi = len(GROUPS[geometry])

    for g_idx, (basis, obs_group) in enumerate(GROUPS[geometry]):
        ckey = (geometry, len(params), basis)
        if ckey not in circuits:
            node = make_qnode(geometry, len(params), basis=basis)
            circuits[ckey] = jax.jit(jax.vmap(node, in_axes=(0, None)))

        probs = np.maximum(embed_data(circuits[ckey], params, x_te, batch_size), 0.0)
        probs /= probs.sum(axis=1, keepdims=True)
        eigvals = np.stack([
            np.prod(1 - 2 * bits[:, [i for i, ch in enumerate(s) if ch != "I"]], axis=1)
            for s in obs_group
        ], axis=1)

        for b_idx, budget in enumerate(budgets):
            shots = budget // chi
            rng = np.random.default_rng(10000 * seed + 100 * g_idx + budget)
            counts = rng.multinomial(shots, probs)
            group_est = (counts @ eigvals) / shots
            for i, s in enumerate(obs_group):
                estimates[b_idx, :, strings.index(s)] = group_est[:, i]

    acc_by_shot = {}
    for budget, feat in zip(budgets, estimates):
        feat = feat / (np.linalg.norm(feat, axis=1, keepdims=True) + 1e-12)
        acc_by_shot[budget] = float(np.mean((feat @ centroids.T).argmax(axis=1) == y_te))
    return acc_by_shot


def evaluate(args):
    jax.config.update("jax_enable_x64", True)
    saved = np.load(args.checkpoint)
    models = []
    if "params" in saved:
        models.append((str(saved["geometry"]), str(saved["mode"]), int(saved["seed"]), saved["params"].copy()))
        train_size = int(saved["train_size"]) if "train_size" in saved else 15000
        val_size = int(saved["val_size"]) if "val_size" in saved else 5000
    else:
        train_size, val_size = 15000, 5000
        for geom in args.geometries:
            for mode in args.modes:
                key = f"{geom}_{mode}"
                if key in saved:
                    w = saved[key]
                    for s in args.seeds:
                        models.append((geom, mode, s, w[s].copy()))

    x_pool, y_pool, x_te, y_te = load_fashion(args.data_dir)
    print(f"Loaded {len(models)} checkpoint(s) | test samples: {len(y_te)}", flush=True)
    print("readout  mode  seed   Prototype     5-NN      Ridge    gamma_ex", flush=True)

    circuits, splits, tr_triplets, rows = {}, {}, {}, []
    for geom, mode, seed, params in models:
        params = params.astype(np.float64)
        if seed not in splits:
            tr_idx = split_indices(y_pool, seed, train_size, val_size)[0]
            splits[seed] = tr_idx
            y_tr_seed = y_pool[tr_idx]
            cls_idx = [np.flatnonzero(y_tr_seed == c) for c in range(10)]
            tr_triplets[seed] = sample_triplets(
                y_tr_seed, np.random.RandomState(seed + 123), args.triplets, cls_idx
            )

        tr_idx = splits[seed]
        x_tr, y_tr = x_pool[tr_idx], y_pool[tr_idx]

        ckey = (geom, len(params), None)
        if ckey not in circuits:
            node = make_qnode(geom, len(params))
            circuits[ckey] = jax.jit(
                jax.vmap(lambda x, p, node=node: jnp.asarray(node(x, p)), in_axes=(0, None))
            )

        raw_tr = embed_data(circuits[ckey], params, x_tr, args.batch_size)
        raw_te = embed_data(circuits[ckey], params, x_te, args.batch_size)
        te_norms = np.linalg.norm(raw_te, axis=1)

        z_tr, z_te = raw_tr.copy(), raw_te.copy()
        if mode == "N":
            z_tr /= np.linalg.norm(z_tr, axis=1, keepdims=True) + 1e-12
            z_te /= te_norms[:, None] + 1e-12

        centroids = np.stack([z_tr[y_tr == c].mean(axis=0) for c in range(10)])
        if mode == "N":
            centroids /= np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-12

        dists = (z_te ** 2).sum(axis=1, keepdims=True) + (centroids ** 2).sum(axis=1) - 2 * z_te @ centroids.T
        proto_acc = float(np.mean(dists.argmin(axis=1) == y_te))

        knn = KNeighborsClassifier(n_neighbors=5, algorithm="brute").fit(z_tr, y_tr)
        knn_acc = float(knn.score(z_te, y_te))

        design = np.column_stack((z_tr, np.ones(len(z_tr))))
        lam = 1e-4 * np.mean((z_tr ** 2).sum(axis=1))
        w_ridge = np.linalg.solve(design.T @ design + lam * np.eye(design.shape[1]),
                                  design.T @ np.eye(10)[y_tr])
        scores = np.column_stack((z_te, np.ones(len(z_te)))) @ w_ridge
        ridge_acc = float(np.mean(scores.argmax(axis=1) == y_te))

        row = dict(
            readout=geom,
            mode=mode,
            seed=seed,
            prototype=proto_acc,
            knn5=knn_acc,
            ridge=ridge_acc,
            r_mean=float(te_norms.mean()),
        )

        if mode == "U":
            a, pos, neg = tr_triplets[seed]
            d_pos = ((raw_tr[a] - raw_tr[pos]) ** 2).sum(axis=1)
            d_neg = ((raw_tr[a] - raw_tr[neg]) ** 2).sum(axis=1)
            gamma = float(np.maximum(d_neg - d_pos - args.margin, 0.0).mean())
            row["gamma_ex"] = gamma
            gamma_str = f"{gamma:8.4f}"
        else:
            row["norms"] = te_norms
            gamma_str = "     -- "
            if args.shots:
                s_vals = eval_finite_shots(
                    geom, seed, params, x_te, y_te, centroids, args.shots, circuits, args.batch_size
                )
                row.update({f"shots_{s}": v for s, v in s_vals.items()})

        rows.append(row)
        print(f"{geom:7s}  {mode:^4s}  {seed:4d}   {proto_acc * 100:7.2f}%   "
              f"{knn_acc * 100:6.2f}%   {ridge_acc * 100:6.2f}%   {gamma_str}", flush=True)

    n_rows = [r for r in rows if r["mode"] == "N"]
    if n_rows:
        floor = float(np.quantile(np.concatenate([r["norms"] for r in n_rows]), 0.01))
        for r in n_rows:
            norms = r.pop("norms")
            r["chi_inv_r2"] = len(GROUPS[r["readout"]]) * float(np.mean(1.0 / (np.maximum(norms, floor) ** 2 + 1e-18)))

    print("\nSummary (mean +/- SD across seeds)")
    print("readout  mode     Prototype          5-NN            Ridge           gamma_ex")
    summaries = {}
    for geom in PAULIS:
        for mode in ("U", "N"):
            grp = [r for r in rows if r["readout"] == geom and r["mode"] == mode]
            if not grp:
                continue
            stats = {}
            for m in ("prototype", "knn5", "ridge", "gamma_ex", "r_mean", "chi_inv_r2"):
                if m in grp[0]:
                    vals = [r[m] for r in grp]
                    stats[m] = (float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
            summaries[geom, mode] = stats
            cells = [f"{100 * stats[m][0]:5.1f} +/- {100 * stats[m][1]:3.1f}" for m in ("prototype", "knn5", "ridge")]
            g_cell = f"{stats['gamma_ex'][0]:.3f} +/- {stats['gamma_ex'][1]:.3f}" if "gamma_ex" in stats else "      --       "
            print(f"{geom:7s}  {mode:^4s}   " + "   ".join(cells) + f"   {g_cell}")

    if n_rows:
        shot_hdr = "   ".join(f"  S={s:<5d}    " for s in args.shots)
        print(f"\nFinite-Shot Metrics (N mode)\nreadout  chi    E[r]    chi*E[1/r^2]   {shot_hdr}")
        for geom in PAULIS:
            grp = [r for r in n_rows if r["readout"] == geom]
            if not grp:
                continue
            stats = summaries[geom, "N"]
            s_cells = []
            for s in args.shots:
                vals = [100 * r[f"shots_{s}"] for r in grp]
                sd = np.std(vals, ddof=1) if len(vals) > 1 else 0.0
                s_cells.append(f"{np.mean(vals):5.1f} +/- {sd:3.1f}")
            print(f"{geom:7s}  {len(GROUPS[geom]):3d}   {stats['r_mean'][0]:.3f}      "
                  f"{stats['chi_inv_r2'][0]:7.2f}      " + "   ".join(s_cells))

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with Path(args.output).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path,
                        default=Path(__file__).resolve().parent / "checkpoints/fmnist_l4_k10.npz")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--geometries", nargs="+", choices=list(PAULIS), default=list(PAULIS))
    parser.add_argument("--modes", nargs="+", choices=("U", "N"), default=["U", "N"])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--shots", type=int, nargs="+", default=[])
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--triplets", type=int, default=15000)
    parser.add_argument("--margin", type=float, default=0.5)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    args.shots = sorted(set(args.shots))
    evaluate(args)
