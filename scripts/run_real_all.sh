#!/bin/bash
# usage: SHARDS_DIR=/path/with/t0,t2,t3.parquet scripts/run_real_all.sh
D=${SHARDS_DIR:-.}
for s in 0 1 2; do
  python3 experiments/run_real.py --shards $D/t0.parquet $D/t2.parquet $D/t3.parquet --seed $s --out results_real/seed$s
done
