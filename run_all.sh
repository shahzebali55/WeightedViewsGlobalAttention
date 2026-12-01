#!/usr/bin/env bash
# Run every experiment for the paper: main model and all ablations, 5 seeds each.
# Edit DATA, SEEDS and ABLATIONS below as needed. Each run on full QM9 can take many hours on a GPU,
# so you may prefer to run the lines in parallel on several machines.
set -e

DATA=qm9_data                     # folder with the full QM9 .xyz files
EXCLUDE=uncharacterized.txt       # set to "" to keep all molecules
SEEDS="1 2 3 4 5"
ABLATIONS="full no_split no_global_token no_atom_props carbon_origins uniform_weights max_views"

EX=""; [ -n "$EXCLUDE" ] && EX="--exclude-file $EXCLUDE"

# 1) build the view caches once
[ -f cache/views_split.npz ]   || python prepare_views.py --data-dir $DATA --out cache/views_split.npz $EX
[ -f cache/views_nosplit.npz ] || python prepare_views.py --data-dir $DATA --out cache/views_nosplit.npz --no-splitx $EX
[ -f cache/views_carbon.npz ]  || python prepare_views.py --data-dir $DATA --out cache/views_carbon.npz --carbon-origins $EX

# 2) train
for ab in $ABLATIONS; do
  case $ab in
    no_split)       CACHE=cache/views_nosplit.npz ;;
    carbon_origins) CACHE=cache/views_carbon.npz ;;
    *)              CACHE=cache/views_split.npz ;;
  esac
  for s in $SEEDS; do
    [ -f runs/${ab}_seed${s}/metrics.json ] && continue   # skip runs that are already finished
    python train.py --cache $CACHE --ablation $ab --seed $s
  done
done

# 3) tables
python summarize_results.py --runs runs --out results
