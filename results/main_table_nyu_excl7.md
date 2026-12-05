mirror3d_nyu test, with the 7 images flagged in results/phase9c_gt_audit.md (mask/ring GT depth ratio < 0.3) removed -- 1294,1353,678,692,723,724,742.

| method | n_images | mirror_AbsRel | mirror_RMSE | mirror_delta125 | mirror_delta105 |
|---|---|---|---|---|---|
| B0 | 48 | 1.0296 | 0.9766 | 0.4306 | 0.1462 |
| B1 | 48 | 0.675 | 0.9266 | 0.3722 | 0.1124 |
| B1p | 48 | 1.0253 | 0.973 | 0.4285 | 0.1393 |
| B1gt | 48 | 0.9855 | 0.9382 | 0.4416 | 0.1612 |
| E1c | 48 | 1.0275 | 0.9803 | 0.3985 | 0.1251 |
| E1p | 48 | 1.044 | 0.9748 | 0.432 | 0.1496 |
| E2 | 48 | 1.0973 | 1.0321 | 0.3917 | 0.1145 |
