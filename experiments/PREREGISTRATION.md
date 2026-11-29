# Pre-registered decision rule (written 2026-11-30 before running run_real.py)

Question: does a redesigned group-aware loss (`TiltedGroupWeights`, mild tilt on top of ERM, 1-epoch warm-up, EMA group losses,
weights clipped to [0.5, 2]) help, compared with (a) plain ERM and (b) the original exponentiated-gradient GroupWeights?

Data: CelebA-Spoof test-split mirror (real attacks), shard split train=t0, val=t2, test=t3, 3000/800/3000 samples, 64x64,
groups = ITA quartile x measured exposure tertile. Seeds 0,1,2. 6 epochs. Models: rg_erm, rg_old, rg_tilt, resnet18.

Primary metrics (mean over 3 seeds, SD = sample SD across seeds): test ACER and worst-cell ACER.
Rule: rg_tilt "helps" only if BOTH
  1. worst-cell ACER(rg_tilt) < worst-cell ACER(rg_erm) - SD_pooled, and
  2. ACER(rg_tilt) <= ACER(rg_erm) + SD_pooled.
Otherwise the group-aware loss is reported as not helping. No other metric is used to declare success.
Known caveats stated in advance: no subject labels (possible subject overlap between shards), no attack-type or skin-tone labels,
ITA is a weak proxy computed from the frame itself.
