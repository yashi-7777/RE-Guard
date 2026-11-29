#!/bin/bash
# usage: SHARDS_DIR=/path/with/t0,t2,t3.parquet scripts/run_v2_all.sh
D=${SHARDS_DIR:-.}
for s in 0 1 2; do
  PYTHONPATH=. python3 experiments/run_real.py --shards $D/t0.parquet $D/t2.parquet $D/t3.parquet --seed $s \
    --models lumispec_bce lumi_nofreq lumi_nogate mobilenetv3 --out results_real_v2/seed$s
done
