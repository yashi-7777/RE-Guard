# Pre-registration v2 (LumiSpec-PAD), frozen 2026-11-30 before any training

Proposed thresholds; a failed gate changes what the paper claims, it is not retried.

1. Baselines (ResNet-18, MobileNetV3-S, EfficientNet-B0, Xception, ConvNeXt-T, CDC-style net) use the same recipe, input size and epochs as LumiSpec. Gate: reproduce within seed noise of a second run.
2. OULU-NPU protocols 1-4 (ISO/IEC 30107-3). Gate: LumiSpec within seed noise of size-matched MobileNetV3, or better; else stop and diagnose.
3. Leave-one-out over OULU-NPU, CASIA-FASD, Replay-Attack, MSU-MFSD; SiW-M unseen attacks. Gate: keep the frequency branch only if removing it worsens mean cross-dataset HTER with a bootstrap CI (over subjects) excluding zero.
4. Illumination study (OULU illumination, own webcam set, labelled synthetic dimming). Gate: log-DCT beats raw-DCT under dim light by more than 2 seed SDs, else drop the homomorphic claim.
5. Fairness (CeFA, FairFace): per-group APCER/BPCER/ACER at one validation-fixed threshold, worst-cell ACER, minimum cell size fixed before testing. No reweighting loss.
6. Calibration: per-bin temperature must beat single temperature on held-out ECE, else drop the per-bin claim. Report measured conformal coverage; no guarantee claimed.
7. Ablations: 5 seeds, paired bootstrap, Holm correction.
8. Subjects disjoint across splits; thresholds fixed on validation only.
Fallback paper if gate 2 or 3 fails: compute-matched benchmark plus illumination-reliability study.
