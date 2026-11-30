#!/bin/bash
# priority-ordered queue; each run_v4 call skips finished (model,seed) json files
cd /home/claude/re-guard
export PYTHONPATH=/home/claude/re-guard
P="python3 experiments/run_v4.py --epochs 8 --epochs_pre 5"
R=results_v4
$P --source celeba --seeds 0 1 2 --out $R/celeba
$P --source celeba --seeds 3 4 --models kiya kiya_nofreq kiya_nogate --out $R/celeba
$P --source casia --seeds 0 1 2 --models kiya kiya_nofreq kiya_nogate resnet18_pre kiya_r18 cdcn_lite --out $R/casia
$P --source nuaa --seeds 0 1 2 --models kiya kiya_nofreq kiya_nogate resnet18_pre kiya_r18 cdcn_lite --out $R/nuaa
echo QUEUE_DONE > $R/DONE
