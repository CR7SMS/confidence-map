# Final review-round checks (ADDED, descriptive, not pre-registered)

Method: analysis/final_review_checks.py; cached results only. Halves, zones (|gap| < 2 on the calibration half), records (>= 10 of 40 halves) and the two-way bootstrap (datasets x answerers) are the registered version (a) machinery of analysis/heldout2_prereg.py.

## F. Fixed 50/50 Peer Check against the answering model's own signals, held-out

| Contrast (peer zone) | Test 2 | Test 3 |
|---|---|---|
| 50/50 - stated confidence (check) | +0.1008 [+0.0559, +0.1402], p 0.0005; 53 rec, 27 cells, 12 ds | +0.0526 [+0.0012, +0.1009], p 0.0220; 61 rec, 31 cells, 10 ds |
| 50/50 - best single self method (chosen on the calibration half) | -0.0217 [-0.0994, +0.0480], p 0.7256; 53 rec, 27 cells, 12 ds | +0.0077 [-0.0445, +0.0477], p 0.3823; 61 rec, 31 cells, 10 ds |
| 50/50 - fitted SELF stack | -0.0484 [-0.1267, +0.0218], p 0.8946; 53 rec, 27 cells, 12 ds | -0.0155 [-0.0820, +0.0272], p 0.7466; 61 rec, 31 cells, 10 ds |
| SELF+P - SELF (registered primary, check) | +0.0313 [+0.0117, +0.0575], p 0.0005; 53 rec, 27 cells, 12 ds | +0.0325 [+0.0142, +0.0516], p 0.0005; 61 rec, 31 cells, 10 ds |

Best single self method chosen in peer-zone halves, test 2: {'SJ': 0.59, 'TL': 0.25, 'VN': 0.16}

Best single self method chosen in peer-zone halves, test 3: {'SJ': 0.53, 'VN': 0.26, 'TL': 0.21}

With a weaker peer (-10 <= gap <= -2), test 3: 50/50 - best single self -0.0297 [-0.0795, +0.0136], p 0.9145; 90 rec, 90 cells, 12 ds; 50/50 - SELF -0.0571 [-0.1160, -0.0075], p 0.9915; 90 rec, 90 cells, 12 ds.

## G. Test 3 label budget: SELF+P - SELF fit on m labelled items

| Labels used to fit (m) | Zone decided on the full calibration half | Zone decided on the same m labels |
|---|---|---|
| 25 | +0.0249 [+0.0069, +0.0437], p 0.0040; 61 rec, 31 cells, 10 ds | +0.0300 [+0.0038, +0.0575], p 0.0125; 37 rec, 20 cells, 8 ds |
| 50 | +0.0260 [+0.0070, +0.0446], p 0.0045; 61 rec, 31 cells, 10 ds | +0.0285 [-0.0021, +0.0606], p 0.0355; 25 rec, 15 cells, 5 ds |
| 100 | +0.0302 [+0.0099, +0.0519], p 0.0010; 61 rec, 31 cells, 10 ds | +0.0338 [+0.0151, +0.0521], p 0.0005; 72 rec, 38 cells, 11 ds |
| 200 | +0.0329 [+0.0135, +0.0539], p 0.0005; 61 rec, 31 cells, 10 ds | +0.0327 [+0.0156, +0.0512], p 0.0005; 76 rec, 38 cells, 11 ds |
| full half (~400-500, registered) | +0.0325 [+0.0142, +0.0516], p 0.0005; 61 rec, 31 cells, 10 ds | same |
