# RE-Guard

A small custom CNN for face presentation attack detection (PAD) aimed at darker skin tones and low light,
with a reliability head that lets the system abstain when it is unsure.

**Status: research prototype.** Everything here has only been run on a smoke-test protocol
(FairFace faces + *simulated* print/replay attacks + simulated low light). No real spoof dataset has been used yet,
so none of the numbers in `results/` should be read as evidence about real attacks.

## Layout
- `reguard/model.py`  – IRSB, MSTDB, CGFIB, FARH and the full `REGuard` network (no ResNet/MobileNet/Xception/ConvNeXt/ViT parts)
- `reguard/losses.py` – PAD loss, group-aware (worst-cell) weighting, illumination consistency, reliability loss
- `reguard/conformal.py` – per-group split-conformal prediction sets for abstention
- `reguard/metrics.py` – APCER/BPCER/ACER, EER threshold, ECE, selective risk, bootstrap CIs
- `reguard/sim.py` – low-light simulator, simulated print/replay attacks, ITA skin-tone proxy
- `experiments/run_smoke.py` – training + evaluation (RE-Guard, ablations, ResNet-18, MobileNetV3, optional Xception via timm)
- `scripts/capture_webcam.py`, `scripts/eval_webcam.py` – collect and score real laptop-webcam samples (consent required)

## Run
```
pip install -r requirements.txt
# FairFace (CC-BY-4.0): download the 0.25 padding validation parquet from the HuggingFace dataset HuggingFaceM4/FairFace
python experiments/run_smoke.py --parquet validation-*.parquet --epochs 15 --models reguard resnet18 mobilenetv3 --out results
python experiments/run_smoke.py --parquet validation-*.parquet --protocol cross_attack --epochs 15 --out results
```
Ablations: `abl_no_irsb abl_no_mstdb abl_no_cgfib abl_no_farh abl_no_group abl_no_cons`. Xception: `--models xception` (needs `pip install timm`).

## Not done yet
Real PAD datasets (CeFA, OULU-NPU, CelebA-Spoof…), real low-light webcam validation, cross-dataset evaluation,
multiple seeds, comparison with published specialised PAD architectures, and a learned reflectance estimator
(the smoke test feeds an ITA proxy computed from the clean face).

## Results snapshot (smoke test only, simulated attacks, single run unless noted)
15 epochs: RE-Guard ACER 0.241 (0.26 M params) vs ResNet-18 0.149 (11.2 M) vs MobileNetV3-S 0.273 (1.5 M).
Train-on-print / test-on-replay: all three ~0.44 ACER (no transfer). Over 3 seeds (6 epochs) removing the group-aware loss
gives 0.181 vs 0.273 with it; other ablations are within seed noise (SD ~0.013-0.016). Details and caveats: `paper/main.pdf`.
`paper/` holds the LaTeX source (IEEEtran). Bibliography entries were written from memory/abstracts and must be verified before submission.

## Real-attack check (added 2026-11-30)
`experiments/run_real.py` runs RE-Guard variants and ResNet-18 on the CelebA-Spoof test split as mirrored on the Hugging Face hub
(`nguyenkhoa/celeba-spoof-for-face-antispoofing-test`; download three parquet shards into one folder as `t0.parquet`, `t2.parquet`, `t3.parquet`,
then `SHARDS_DIR=<folder> scripts/run_real_all.sh` and `python experiments/summarize_real.py results_real`).
The decision rule for the redesigned group loss (`TiltedGroupWeights`) was written before the runs: `experiments/PREREGISTRATION.md`.
Outcome (3 seeds): rule NOT met. ACER ERM 0.201 / original group loss 0.215 / tilted 0.199 / ResNet-18 0.164.
Caveats: no subject IDs (possible subject overlap between shards, results likely optimistic), no skin-tone or attack-type labels,
frames mostly normally exposed. **Check the original CelebA-Spoof terms of use before using or redistributing the data or publishing results.**
