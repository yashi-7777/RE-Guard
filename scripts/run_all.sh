#!/bin/bash
P=${PARQUET:-validation.parquet}
python3 experiments/run_smoke.py --parquet $P --epochs 15 --models reguard resnet18 mobilenetv3 --out results_e15 --save_ckpt
python3 experiments/run_smoke.py --parquet $P --epochs 15 --protocol cross_attack --models reguard resnet18 mobilenetv3 --out results_e15
for s in 1 2; do python3 experiments/run_smoke.py --parquet $P --epochs 6 --seed $s --models reguard abl_no_group resnet18 --out results_seed$s; done
