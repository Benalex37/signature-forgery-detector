Preprocessing robustness: first version vs current version of src/preprocess.py.

30 real CEDAR signatures (genuine_03 of 30 writers) were damaged in typical ways. Score = overlap (F1 of ink
pixels, 1-pixel tolerance) between the 128x128 model input made from the damaged image and the one made from
the clean scan. 1.000 = identical.

| Damage | First version | Current version |
|---|---|---|
| Shadow across the page | 0.282 | 0.981 |
| Ruled lines | 0.357 | 0.946 |
| Ruled lines tilted 1° | 0.334 | 0.927 |
| Specks / dust | 0.638 | 0.980 |
| JPEG quality 20 | 1.000 | 0.999 |
| Blue ink on yellow paper | 1.000 | 1.000 |
| White ink on black | 1.000 | 1.000 |
| Huge photo (4x size) | 0.722 | 0.999 |
| Phone photo stored rotated (EXIF tag) | 0.099 | 1.000 |
| Blank paper texture (no signature) | accepted (wrong) | rejected with a message |

Clean images are almost unchanged: on a sample of 378 CEDAR images the clean-up step removes no ink in the
median case. It removes the most ink (up to 20%) on scans that have a scanner border running along an edge,
which is what it is meant to do.
The current version is also checked by tests/test_robustness.py on every test run.
