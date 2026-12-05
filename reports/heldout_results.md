# Held-out Peer Check test (pre-registered: preregistration/preregistration_heldout.md)

Datasets: paws, strategyqa, fever; records = cell x split x fold (2520); frozen w = {"0-1": 0.45, "1-2": 0.65, "2-5": 0.8, "5-10": 0.9, ">10": 1.0}

**H1** peer zone (C-gap < 2) gain of s over A's VN: +0.0541 [+0.0450, +0.0630]; one-sided p 0.0005, BH q 0.0005; 12 cells, 190 records -> **CONFIRMED**

**H2** slope of gain on gap (per point): -0.0075 [-0.0084, -0.0066]; one-sided p 0.0005, BH q 0.0005 -> **CONFIRMED**

**H3** (secondary) C-gap < 1: s minus A's best self: -0.0240 [-0.0385, -0.0100] -> CONTRADICTED (CI < 0)

Secondary: sw_zone_vs_VN +0.0551 [+0.0462, +0.0640]; sw_near_vs_best -0.0246 [-0.0391, -0.0106]; s_zone_vs_best -0.0169 [-0.0292, -0.0040]

AURC deltas (lower is better): s_zone_vs_VN_aurc -0.0233; s_near_vs_best_aurc +0.0065

Gain of s over A's VN by C-gap bin: 0-1 +0.0557 [+0.0455, +0.0656] (9 cells); 1-2 +0.0532 [+0.0442, +0.0625] (12 cells); 2-5 +0.0309 [+0.0231, +0.0390] (26 cells); 5-10 +0.0013 [-0.0088, +0.0110] (32 cells); >10 -0.0696 [-0.0833, -0.0563] (38 cells)

Per-cell BH (seed 0 fold 0, FDR 5%): significantly better 9, significantly worse 20, of 63 cells.
