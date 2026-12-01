"""
Step 2: train and evaluate one model (one ablation, one random seed).

Data split (fixed by --split-seed, the same for every run):
    110,000 molecules for training, 10,000 for validation, the rest for testing.
The validation set is used to pick the best epoch. The test set is used ONCE, at the end.

Ablations (--ablation):
    full            split views + global token + atomic properties   (proposed model)
    no_split        original views without the extra split            (needs a cache built with --no-splitx)
    no_global_token mean of atom outputs instead of a global token
    no_atom_props   only period, group and coordinates, no atomic properties
    carbon_origins  only carbon atoms as origins                       (needs a cache built with --carbon-origins)
    uniform_weights plain average over views instead of the weighted sum
    max_views       element-wise maximum over views instead of the weighted sum
    legacy          exact model from the original notebook (for comparison with old results)

Examples
--------
python train.py --cache cache/views_split.npz   --ablation full            --seed 1
python train.py --cache cache/views_nosplit.npz --ablation no_split        --seed 1
python train.py --cache cache/views_split.npz   --ablation no_global_token --seed 1

# quick test on the sample data
python train.py --cache cache/sample_split.npz --n-train 350 --n-val 50 --epochs 2
"""

import argparse
import json
import os
import resource
import time

import numpy as np

from qm9_additional import atom_properties, atomic_identity_to_type

HARTREE_TO_MEV = 27211.386245988
TARGET_NAMES = ["mu", "alpha", "homo", "lumo", "gap", "r2", "zpve", "u0", "u298", "h298", "g298", "cv"]
# units used for reporting (same as Table 2 of the paper)
REPORT_SCALE = {"mu": 1.0, "alpha": 1.0, "homo": HARTREE_TO_MEV, "lumo": HARTREE_TO_MEV, "gap": HARTREE_TO_MEV,
                "r2": 1.0, "zpve": HARTREE_TO_MEV, "u0": HARTREE_TO_MEV, "u298": HARTREE_TO_MEV,
                "h298": HARTREE_TO_MEV, "g298": HARTREE_TO_MEV, "cv": 1.0}
REPORT_UNIT = {"mu": "D", "alpha": "bohr^3", "homo": "meV", "lumo": "meV", "gap": "meV", "r2": "bohr^2",
               "zpve": "meV", "u0": "meV", "u298": "meV", "h298": "meV", "g298": "meV", "cv": "cal/(mol K)"}
PROPERTY_ORDER = ["electronegativity", "atomic_mass", "valence_electrons", "group_number", "covalent_radius",
                  "first_ionization_energy", "electron_affinity", "atomic_volume"]
ABLATIONS = {
    "full":            dict(encoder="global", use_props=True,  cache_splitx=True,  cache_carbon=False, aggregation="weighted"),
    "no_split":        dict(encoder="global", use_props=True,  cache_splitx=False, cache_carbon=False, aggregation="weighted"),
    "no_global_token": dict(encoder="mean",   use_props=True,  cache_splitx=True,  cache_carbon=False, aggregation="weighted"),
    "no_atom_props":   dict(encoder="global", use_props=False, cache_splitx=True,  cache_carbon=False, aggregation="weighted"),
    "carbon_origins":  dict(encoder="global", use_props=True,  cache_splitx=True,  cache_carbon=True,  aggregation="weighted"),
    "uniform_weights": dict(encoder="global", use_props=True,  cache_splitx=True,  cache_carbon=False, aggregation="uniform"),
    "max_views":       dict(encoder="global", use_props=True,  cache_splitx=True,  cache_carbon=False, aggregation="max"),
    "legacy":          dict(encoder="legacy", use_props=True,  cache_splitx=True,  cache_carbon=False, aggregation="weighted"),
}


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True, help=".npz file made by prepare_views.py")
    ap.add_argument("--ablation", default="full", choices=sorted(ABLATIONS))
    ap.add_argument("--seed", type=int, default=1, help="seed for weights init and batch order")
    ap.add_argument("--split-seed", type=int, default=42, help="seed for the train/val/test split (keep fixed)")
    ap.add_argument("--n-train", type=int, default=110000)
    ap.add_argument("--n-val", type=int, default=10000)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--learning-rate", type=float, default=0.002)
    ap.add_argument("--patience", type=int, default=0, help="early stopping patience in epochs (0 = off)")
    ap.add_argument("--target-scaling", choices=["standard", "none"], default="standard",
                    help="standard: train on targets scaled to mean 0, std 1 (recommended for 12 targets at once)")
    ap.add_argument("--num-blocks", type=int, default=3)
    ap.add_argument("--d-k", type=int, default=32)
    ap.add_argument("--d-ff", type=int, default=64)
    ap.add_argument("--baselayers", type=int, default=3)
    ap.add_argument("--nfeatures", type=int, default=12)
    ap.add_argument("--endlayers", type=int, default=2)
    ap.add_argument("--out-dir", default="runs")
    ap.add_argument("--deterministic", action="store_true", help="fully deterministic GPU ops (slower)")
    return ap.parse_args()


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------

def load_cache(path):
    d = np.load(path)
    return {k: d[k] for k in d.files}


def element_ids(views):
    """Map (period, group) of every atom to an element index; 0 = padding."""
    elements = sorted(set(atomic_identity_to_type.values()))
    lookup = {k: elements.index(v) + 1 for k, v in atomic_identity_to_type.items()}
    pg = views[..., :2]
    ids = np.zeros(views.shape[:2], dtype=np.int8)
    for (p, g), idx in lookup.items():
        ids[(pg[..., 0] == p) & (pg[..., 1] == g)] = idx
    real = pg[..., 0] != 0
    unknown = real & (ids == 0)
    if unknown.any():
        raise ValueError(f"unknown element (period, group): {np.unique(pg[unknown], axis=0)}")
    return ids, elements


def property_table(elements, train_ids):
    """Table of standardized atomic properties per element (row 0 = padding, all zeros).
    Mean and std are computed over all real atoms in the TRAINING views (as in the original notebook)."""
    raw = np.array([[atom_properties[e][p] for p in PROPERTY_ORDER] for e in elements], dtype=np.float64)
    counts = np.bincount(train_ids.ravel(), minlength=len(elements) + 1)[1:].astype(np.float64)
    mean = (counts[:, None] * raw).sum(0) / counts.sum()
    std = np.sqrt((counts[:, None] * (raw - mean) ** 2).sum(0) / counts.sum())
    std[std == 0] = 1.0
    table = np.zeros((len(elements) + 1, raw.shape[1]), dtype=np.float32)
    table[1:] = (raw - mean) / std
    return table


class BatchMaker:
    """Builds padded batches on the fly: atoms (B, Vmax, 29, F) and weights (B, Vmax)."""

    def __init__(self, cache, ids, props_table, use_props):
        self.w, self.v, self.off, self.ids = cache["weights"], cache["views"], cache["offsets"], ids
        self.props_table, self.use_props = props_table, use_props
        self.n_atoms = self.v.shape[1]
        self.n_features = 5 + (props_table.shape[1] if use_props else 0)

    def batch(self, mol_idx):
        nv = self.off[mol_idx + 1] - self.off[mol_idx]
        vmax = int(nv.max())
        W = np.zeros((len(mol_idx), vmax), np.float32)
        X = np.zeros((len(mol_idx), vmax, self.n_atoms, self.n_features), np.float32)
        for r, (m, k) in enumerate(zip(mol_idx, nv)):
            s = slice(self.off[m], self.off[m] + k)
            W[r, :k] = self.w[s]
            X[r, :k, :, :5] = self.v[s]
            if self.use_props:
                X[r, :k, :, 5:] = self.props_table[self.ids[s]]
        return W, X


def make_dataset(tf, maker, mol_idx, y, batch_size, shuffle, seed):
    epoch = [0]

    def gen():
        idx = np.array(mol_idx)
        if shuffle:
            np.random.default_rng(seed + epoch[0]).shuffle(idx)
            epoch[0] += 1
        for i in range(0, len(idx), batch_size):
            b = idx[i:i + batch_size]
            W, X = maker.batch(b)
            yield (W, X), y[b]

    sig = ((tf.TensorSpec((None, None), tf.float32),
            tf.TensorSpec((None, None, maker.n_atoms, maker.n_features), tf.float32)),
           tf.TensorSpec((None, y.shape[1]), tf.float32))
    return tf.data.Dataset.from_generator(gen, output_signature=sig).prefetch(4)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    import tensorflow as tf
    from tensorflow import keras
    from qm9_model import build_model

    cfg = ABLATIONS[args.ablation]
    keras.utils.set_random_seed(args.seed)
    if args.deterministic:
        tf.config.experimental.enable_op_determinism()

    cache = load_cache(args.cache)
    if bool(cache["splitx"]) != cfg["cache_splitx"] or bool(cache["carbonbased"]) != cfg["cache_carbon"]:
        raise SystemExit(f"Cache {args.cache} has splitx={bool(cache['splitx'])}, carbonbased={bool(cache['carbonbased'])}, "
                         f"but ablation '{args.ablation}' needs splitx={cfg['cache_splitx']}, carbonbased={cfg['cache_carbon']}.")

    n_mol = len(cache["targets"])
    n_test = n_mol - args.n_train - args.n_val
    if n_test <= 0:
        raise SystemExit(f"Only {n_mol} molecules: not enough for {args.n_train} train + {args.n_val} val.")
    perm = np.random.default_rng(args.split_seed).permutation(n_mol)
    tr, va, te = perm[:args.n_train], perm[args.n_train:args.n_train + args.n_val], perm[args.n_train + args.n_val:]

    run_dir = os.path.join(args.out_dir, f"{args.ablation}_seed{args.seed}")
    os.makedirs(run_dir, exist_ok=True)
    np.savez(os.path.join(run_dir, "split_indices.npz"), train=cache["mol_index"][tr],
             val=cache["mol_index"][va], test=cache["mol_index"][te])

    # atom features
    ids, elements = element_ids(cache["views"])
    off = cache["offsets"]
    train_view_rows = np.concatenate([np.arange(off[m], off[m + 1]) for m in tr])
    table = property_table(elements, ids[train_view_rows])
    maker = BatchMaker(cache, ids, table, cfg["use_props"])

    # targets in reporting units; optional standardization on the training set
    scale = np.array([REPORT_SCALE[n] for n in TARGET_NAMES])
    y_rep = cache["targets"] * scale
    if args.target_scaling == "standard":
        mu, sd = y_rep[tr].mean(0), y_rep[tr].std(0)
    else:
        mu, sd = np.zeros(12), np.ones(12)
    y_fit = ((y_rep - mu) / sd).astype(np.float32)

    ds_tr = make_dataset(tf, maker, tr, y_fit, args.batch_size, True, args.seed)
    ds_va = make_dataset(tf, maker, va, y_fit, args.batch_size, False, 0)
    ds_te = make_dataset(tf, maker, te, y_fit, args.batch_size, False, 0)

    model = build_model(maker.n_atoms, maker.n_features, 12, encoder=cfg["encoder"], num_blocks=args.num_blocks,
                        d_k=args.d_k, d_ff=args.d_ff, baselayers=args.baselayers, Nfeatures=args.nfeatures,
                        endlayers=args.endlayers, learning_rate=args.learning_rate,
                        aggregation=cfg["aggregation"])
    n_params = int(model.count_params())

    best_path = os.path.join(run_dir, "best.weights.h5")
    callbacks = [keras.callbacks.ModelCheckpoint(best_path, monitor="val_loss", save_best_only=True,
                                                 save_weights_only=True),
                 keras.callbacks.CSVLogger(os.path.join(run_dir, "history.csv"))]
    if args.patience > 0:
        callbacks.append(keras.callbacks.EarlyStopping(monitor="val_loss", patience=args.patience))

    t0 = time.time()
    hist = model.fit(ds_tr, validation_data=ds_va, epochs=args.epochs, callbacks=callbacks, verbose=2)
    train_time = time.time() - t0
    epochs_run = len(hist.history["loss"])

    # evaluate the best (lowest validation loss) weights on the test set, once
    model.load_weights(best_path)
    pred = np.concatenate([model.predict_on_batch(x) for x, _ in ds_te])

    # efficiency: inference time (model only, batch assembly not timed), memory, scaling with molecule size
    n_atoms_mol = (cache["views"][off[:-1], :, 0] != 0).sum(axis=1)   # real atoms, from the first view of each molecule
    views_per_mol = np.diff(off)

    def timed_predict(mol_idx):
        total = 0.0
        for i in range(0, len(mol_idx), args.batch_size):
            W, X = maker.batch(mol_idx[i:i + args.batch_size])
            t = time.perf_counter()
            model.predict_on_batch((W, X))
            total += time.perf_counter() - t
        return total

    timed_predict(te[:args.batch_size])                                 # warm-up
    infer_ms = 1000.0 * timed_predict(te) / len(te)
    scaling_rows = []
    for na in sorted(set(n_atoms_mol[te])):
        group = te[n_atoms_mol[te] == na][:512]
        if len(group) < 8:
            continue
        ms = 1000.0 * timed_predict(group) / len(group)
        scaling_rows.append((int(na), int((n_atoms_mol[te] == na).sum()), float(views_per_mol[group].mean()), ms))
    with open(os.path.join(run_dir, "scaling.csv"), "w") as f:
        f.write("n_atoms,n_test_molecules,mean_views,inference_ms_per_molecule\n")
        f.writelines(f"{a},{n},{v:.2f},{ms:.4f}\n" for a, n, v, ms in scaling_rows)
    gpu_peak_mb = None
    if tf.config.list_physical_devices("GPU"):
        gpu_peak_mb = tf.config.experimental.get_memory_info("GPU:0")["peak"] / 2**20
    cpu_peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0   # Linux reports kB
    y_pred = pred * sd + mu
    y_true = y_rep[te]
    mae = np.abs(y_pred - y_true).mean(0)
    i_h, i_l = TARGET_NAMES.index("homo"), TARGET_NAMES.index("lumo")
    gap_from_homo_lumo = np.abs((y_pred[:, i_l] - y_pred[:, i_h]) - y_true[:, TARGET_NAMES.index("gap")]).mean()

    metrics = {
        "ablation": args.ablation, "seed": args.seed, "split_seed": args.split_seed,
        "n_train": len(tr), "n_val": len(va), "n_test": len(te),
        "test_mae": {n: float(m) for n, m in zip(TARGET_NAMES, mae)},
        "units": REPORT_UNIT,
        "gap_from_lumo_minus_homo_mae": float(gap_from_homo_lumo),
        "best_val_loss": float(min(hist.history["val_loss"])),
        "best_epoch": int(np.argmin(hist.history["val_loss"]) + 1), "epochs_run": epochs_run,
        "train_time_s": train_time, "time_per_epoch_s": train_time / epochs_run,
        "n_params": n_params,
        "inference_ms_per_molecule": infer_ms,
        "peak_gpu_memory_mb": gpu_peak_mb, "peak_cpu_memory_mb": cpu_peak_mb,
        "views_per_molecule_mean": float(views_per_mol.mean()), "views_per_molecule_max": int(views_per_mol.max()),
        "config": vars(args),
    }
    with open(os.path.join(run_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    np.savez(os.path.join(run_dir, "test_predictions.npz"), y_true=y_true, y_pred=y_pred,
             mol_index=cache["mol_index"][te], target_names=np.array(TARGET_NAMES))

    print("\nTest MAE (best validation epoch %d):" % metrics["best_epoch"])
    for n in TARGET_NAMES:
        print(f"  {n:6s} {metrics['test_mae'][n]:10.4f} {REPORT_UNIT[n]}")
    print(f"  gap from LUMO-HOMO: {gap_from_homo_lumo:.4f} meV")
    print(f"parameters: {n_params}, time per epoch: {metrics['time_per_epoch_s']:.1f} s, "
          f"inference: {infer_ms:.3f} ms/molecule, peak GPU memory: {gpu_peak_mb} MB, peak CPU memory: {cpu_peak_mb:.0f} MB")
    print(f"saved to {run_dir}")


if __name__ == "__main__":
    main()
