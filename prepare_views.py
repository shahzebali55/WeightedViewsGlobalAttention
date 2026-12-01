"""
Step 1: read all QM9 molecules and build the weighted views once, then save them to a cache file.

Building views is the slowest part of the pipeline, so it is done once and reused by every
training run (all seeds and all ablations that use the same view settings).

Examples
--------
# all molecules, split views, all atoms as origins (main model)
python prepare_views.py --data-dir qm9_data --out cache/views_split.npz

# all molecules, original views without the extra split (ablation "no_split")
python prepare_views.py --data-dir qm9_data --out cache/views_nosplit.npz --no-splitx

# carbon atoms only as origins (ablation "carbon_origins")
python prepare_views.py --data-dir qm9_data --out cache/views_carbon.npz --carbon-origins

# leave out the 3054 molecules that failed the QM9 consistency check
python prepare_views.py --data-dir qm9_data --out cache/views_split.npz --exclude-file uncharacterized.txt

# quick test on the 500 sample molecules
python prepare_views.py --data-dir qm9_sample_dataset --out cache/sample_split.npz
"""

import argparse
import os
import re
import time
from multiprocessing import Pool

import numpy as np

from qm9data_processing import extract_qm9_data_and_targets, TARGET_NAMES
from qm9_weightedviews import qm9bfiletowvmats, speciesmap

MAX_ATOMS_QM9 = 29  # largest QM9 molecule has 29 atoms; every view is padded to this length

# settings shared with the worker processes
_SETTINGS = {}


def read_exclusion_list(path):
    """Read QM9 'uncharacterized.txt' and return the set of molecule indices to leave out.

    The file lists one molecule per line; the first number on each data line is the molecule index.
    Header and comment lines are ignored.
    """
    excluded = set()
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2 and parts[0].isdigit():
                excluded.add(int(parts[0]))
    return excluded


def molecule_index(filename):
    """dsgdb9nsd_000123.xyz -> 123"""
    m = re.search(r"(\d+)\.xyz$", filename)
    return int(m.group(1)) if m else -1


def _build_one(path):
    atoms, targets = extract_qm9_data_and_targets(path)
    if atoms is None:
        return None
    w, v = qm9bfiletowvmats(atoms, speciesmap,
                            carbonbased=_SETTINGS["carbonbased"],
                            splitx=_SETTINGS["splitx"],
                            viewlength=MAX_ATOMS_QM9)
    v = np.asarray(v, dtype=np.float32).reshape(len(w), MAX_ATOMS_QM9, 5)  # (views, atoms, [period, group, x, y, z])
    y = np.array([targets[name] for name in TARGET_NAMES], dtype=np.float64)
    return np.asarray(w, dtype=np.float32), v, y


def _init(settings):
    _SETTINGS.update(settings)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True, help="folder with QM9 .xyz files")
    ap.add_argument("--out", required=True, help="output .npz cache file")
    ap.add_argument("--no-splitx", action="store_true", help="do NOT split on near-equidistant x-axis atoms (original views)")
    ap.add_argument("--carbon-origins", action="store_true", help="use only carbon atoms as origins (restricted origins)")
    ap.add_argument("--exclude-file", default=None, help="QM9 uncharacterized.txt; listed molecules are left out")
    ap.add_argument("--max-molecules", type=int, default=None, help="only for quick tests")
    ap.add_argument("--workers", type=int, default=os.cpu_count(), help="parallel processes")
    args = ap.parse_args()

    files = sorted(f for f in os.listdir(args.data_dir) if f.endswith(".xyz"))
    excluded = read_exclusion_list(args.exclude_file) if args.exclude_file else set()
    files = [f for f in files if molecule_index(f) not in excluded]
    if args.max_molecules:
        files = files[:args.max_molecules]
    paths = [os.path.join(args.data_dir, f) for f in files]
    print(f"{len(paths)} molecules to process ({len(excluded)} excluded by list)")

    settings = {"splitx": not args.no_splitx, "carbonbased": args.carbon_origins}
    t0 = time.time()
    with Pool(args.workers, initializer=_init, initargs=(settings,)) as pool:
        results = pool.map(_build_one, paths, chunksize=64)

    keep = [i for i, r in enumerate(results) if r is not None]
    if len(keep) < len(results):
        print(f"WARNING: {len(results) - len(keep)} files could not be read and were skipped")
    weights = [results[i][0] for i in keep]
    views = [results[i][1] for i in keep]
    targets = np.stack([results[i][2] for i in keep])
    counts = np.array([len(w) for w in weights], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(counts)])

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(args.out,
             weights=np.concatenate(weights),
             views=np.concatenate(views),
             offsets=offsets,
             targets=targets,
             mol_index=np.array([molecule_index(files[i]) for i in keep]),
             target_names=np.array(TARGET_NAMES),
             splitx=settings["splitx"], carbonbased=settings["carbonbased"])

    print(f"done in {time.time() - t0:.0f} s -> {args.out}")
    print(f"molecules: {len(keep)}, total views: {offsets[-1]}, "
          f"views per molecule: mean {counts.mean():.1f}, max {counts.max()}")


if __name__ == "__main__":
    main()
