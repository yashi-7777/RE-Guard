#!/bin/bash
# A: more training, bigger input, from scratch. B: ImageNet-pretrained spatial trunk vs pretrained ResNet-18.
D=${SHARDS_DIR:-/home/claude/real}
SH="--shards $D/t0.parquet $D/t2.parquet $D/t3.parquet --seed 0 --size 112"
PYTHONPATH=. python3 experiments/run_real.py $SH --epochs 15 --lr 2e-3 --models lumispec_bce resnet18 --out results_real_v3/A_scratch_112_e15
PYTHONPATH=. python3 experiments/run_real.py $SH --epochs 8 --lr 1e-3 --models lumi_pre resnet18_pre --out results_real_v3/B_pretrained_112_e8
# C: pretrained ResNet-18 trunk (to layer2) inside LumiSpec, with and without the frequency branch
PYTHONPATH=. python3 experiments/run_real.py $SH --epochs 8 --lr 1e-3 --models lumi_r18 lumi_r18_nofreq --out results_real_v3/C_r18trunk_112_e8
