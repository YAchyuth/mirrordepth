mirror3d_nyu test, with the 7 images flagged in results/phase9c_gt_audit.md (mask/ring GT depth ratio < 0.3) removed -- 1294,1353,678,692,723,724,742.

| method | n_images | mirror_AbsRel | mirror_RMSE | mirror_delta125 | mirror_delta105 |
|---|---|---|---|---|---|
| B0 | 48 | 0.794 | 0.8198 | 0.4763 | 0.1494 |
| B1 | 48 | 0.5866 | 0.8596 | 0.3775 | 0.1107 |
| B1p | 48 | 0.7932 | 0.8181 | 0.4779 | 0.1457 |
| B1gt | 48 | 0.8988 | 0.8613 | 0.4608 | 0.1722 |
| E1c | 48 | 0.7649 | 0.8179 | 0.4497 | 0.137 |
| E1p | 48 | 0.8036 | 0.8174 | 0.4843 | 0.1629 |
| E2 | 48 | 0.7778 | 0.8221 | 0.459 | 0.1221 |
