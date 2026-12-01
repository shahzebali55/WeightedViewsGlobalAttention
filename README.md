# WeightedViewsGlobalAttention

Code for the paper **"Weighted Molecular Views with Global Attention Tokens"** by Muhammad Shahzeb Ali and Shahtaj Bano.

The method describes each molecule by a set of weighted, atom-centered *views*. Each atom is enriched with single-atom properties, and each view is processed by a Transformer encoder with a learnable **global token**. Only the final global token of each view is kept, the view embeddings are combined with the view weights, and a second network predicts the 12 QM9 properties.

## Repository contents

| File / folder | What it does |
|---|---|
| `prepare_views.py` | Step 1: reads all QM9 molecules, builds the weighted views once and saves them to a cache file. |
| `train.py` | Step 2: trains and tests one model (one ablation, one seed) with a fixed 110k / 10k / rest split. Saves the test errors, predictions and training history. |
| `summarize_results.py` | Step 3: collects all runs and writes tables with mean ± standard deviation over seeds. |
| `run_all.sh` | Runs everything (main model and all ablations, 5 seeds). |
| `qm9_model.py` | The model: Transformer encoder with a global token for each view, weighted sum over views, and the second network. |
| `qm9data_processing.py` | Reads the QM9 `.xyz` files and extracts the atoms (with their 3D coordinates) and the 12 target properties. |
| `qm9_weightedviews.py` | Generates the weighted views and their weights for each molecule. |
| `qm9_additional.py` | Single-atom properties (electronegativity, atomic mass, valence electrons, group number, covalent radius, first ionization energy, electron affinity, atomic volume). |
| `qm9_analysis.ipynb` | The original analysis notebook (kept for reference). |
| `qm9_sample_dataset/` | 500 sample molecules from QM9 for a quick test. |
| `docs/qm9_file_structure.md` | Description of the QM9 `.xyz` file format and units. |

## Installation

```bash
git clone https://github.com/shahzebali55/WeightedViewsGlobalAttention.git
cd WeightedViewsGlobalAttention
pip install -r requirements.txt
```

## Data

A small sample (500 molecules) is included in `qm9_sample_dataset/`, so the notebook runs out of the box.

To reproduce the results in the paper, download the full QM9 dataset (`dsgdb9nsd.xyz.tar.bz2`, about 134k molecules) from the official figshare collection:
https://figshare.com/collections/Quantum_chemistry_structures_and_properties_of_134_kilo_molecules/978904

Extract it to a folder (for example `qm9_data/`) and set `directory_path` in the first data cell of the notebook to that folder.

## How to run

**Quick test on the sample data (a few minutes on a laptop):**

```bash
python prepare_views.py --data-dir qm9_sample_dataset --out cache/sample_split.npz
python train.py --cache cache/sample_split.npz --n-train 350 --n-val 50 --epochs 5
```

**Full experiments for the paper:**

1. Download and extract QM9 to `qm9_data/` (see above). Optionally download `uncharacterized.txt` from the same figshare collection to leave out the 3,054 molecules that failed the QM9 consistency check.
2. Build the view caches once (this is the slow, CPU-only step):
   ```bash
   python prepare_views.py --data-dir qm9_data --out cache/views_split.npz --exclude-file uncharacterized.txt
   ```
3. Train with several seeds:
   ```bash
   python train.py --cache cache/views_split.npz --ablation full --seed 1
   python train.py --cache cache/views_split.npz --ablation full --seed 2
   ...
   ```
4. Make the tables: `python summarize_results.py --runs runs --out results`

Or run everything (main model + all ablations, 5 seeds) with `bash run_all.sh`.

**Data split:** 110,000 molecules for training, 10,000 for validation and the rest for testing, chosen at random with a fixed seed (`--split-seed 42`), so every run uses the same split. The validation set is used to choose the best epoch; the test set is used once, at the end. The split is saved in each run folder (`split_indices.npz`).

**Ablations** (`--ablation`):

| Name | What changes | View cache |
|---|---|---|
| `full` | proposed model: split views + global token + atomic properties | `views_split.npz` |
| `no_split` | original views without the extra split | `views_nosplit.npz` (`--no-splitx`) |
| `no_global_token` | mean of the atom outputs instead of a global token | `views_split.npz` |
| `no_atom_props` | only period, group and coordinates | `views_split.npz` |
| `carbon_origins` | only carbon atoms as origins | `views_carbon.npz` (`--carbon-origins`) |
| `uniform_weights` | plain average over views instead of the weighted sum | `views_split.npz` |
| `max_views` | element-wise maximum over views instead of the weighted sum | `views_split.npz` |
| `legacy` | exact model from the original notebook, for comparison | `views_split.npz` |

**Settings:** 3 Transformer blocks, d_k = 32, d_ff = 64, AdamW (learning rate 0.002), batch size 32, up to 200 epochs, MAE loss on targets scaled to mean 0 and standard deviation 1 (all 12 targets predicted by one model). Errors are reported in meV for energies, D for μ, bohr³ for α, bohr² for R² and cal/(mol K) for C_v. Each run also reports the HOMO–LUMO gap computed as predicted LUMO − predicted HOMO, the number of parameters, the training time per epoch and the number of views per molecule.

## Citation

If you use this code, please cite:

> M. S. Ali and S. Bano, "Weighted Molecular Views with Global Attention Tokens" (2026, submitted).

The QM9 dataset should also be cited:

> R. Ramakrishnan, P. O. Dral, M. Rupp, and O. A. von Lilienfeld, "Quantum chemistry structures and properties of 134 kilo molecules," *Scientific Data* **1**, 140022 (2014). https://doi.org/10.1038/sdata.2014.22

## Contact

Muhammad Shahzeb Ali, ma972121@ohio.edu
