| 位置の列 | 中心の一致率 % [95%区間] | TSR@0.5 % [95%区間] | 枠を出した % | 中心の距離 中央値 px | 無いフレームで枠 % | 得点判定 v1m0（14 本） |
|---|---|---|---:|---:|---:|---:|
| ①b | 92.8 [89.4, 96.2] | 90.6 [86.8, 94.5] | 94.0 | 1.8 | 2.4 | 12/14 |
| ②every3_p0 | 62.6 [56.2, 68.5] | 41.3 [34.9, 47.7] | 92.3 | 8.8 | 2.0 | 12/14 |
| ②every3_p1 | 65.5 [59.6, 71.9] | 46.0 [39.6, 52.3] | 94.5 | 8.1 | 3.3 | 12/14 |
| ②every3_p2 | 57.4 [51.1, 63.8] | 43.8 [37.4, 50.2] | 90.2 | 8.1 | 2.4 | 12/14 |
| ②every3_run | 62.6 [56.6, 68.5] | 41.7 [35.3, 48.1] | 92.3 | 8.8 | 2.0 | 12/14 |
| g_before | 90.2 [86.4, 94.0] | 81.7 [77.0, 86.8] | 96.2 | 2.2 | 4.8 | 12/14 |
| g_after | 93.2 [89.8, 96.2] | 87.7 [83.4, 91.5] | 97.9 | 2.2 | 5.5 | 12/14 |
| template_before | 86.0 [81.3, 90.2] | 75.3 [69.8, 80.9] | 96.2 | 2.5 | 7.0 | 12/14 |
| template_after | 93.6 [90.2, 96.6] | 89.4 [85.5, 93.2] | 97.4 | 2.2 | 7.9 | 12/14 |
| nolk_before | 76.2 [70.6, 81.7] | 62.1 [56.2, 68.1] | 97.4 | 4.5 | 6.4 | 10/14 |
| nolk_after | 91.5 [87.7, 94.9] | 83.8 [79.1, 88.5] | 97.9 | 2.5 | 7.4 | 12/14 |
| roi30_before | 96.2 [93.2, 98.3] | 90.2 [86.4, 94.0] | 98.7 | 1.9 | 11.0 | 12/14 |
| roi30_after | 96.6 [94.0, 98.7] | 91.9 [88.1, 95.3] | 98.7 | 1.9 | 13.4 | 12/14 |
| full30_before | 96.6 [94.0, 98.7] | 93.2 [89.8, 96.6] | 98.7 | 1.8 | 11.4 | 12/14 |
| full30_after | 97.4 [95.3, 99.1] | 94.9 [91.9, 97.4] | 98.7 | 1.8 | 14.5 | 12/14 |

| 方式 | 電源（開始/終了） | 電池 % | YOLO 回/秒 | 処理 ms 平均 | 中央値 | 95% 点 | 間引き % |
|---|---|---|---:|---:|---:|---:|---:|
| b | ac/ac | [100, 98] | 30.0 | 28.8 | 28.1 | 33.0 | 0.11 |
| g | ac/ac | [98, 93] | 11.1 | 14.9 | 1.6 | 47.7 | 0.0 |
| template | ac/ac | [75, 72] | 10.7 | 15.4 | 1.5 | 47.9 | 0.0 |
| nolk | ac/ac | [90, 87] | 10.1 | 15.3 | 0.1 | 48.4 | 0.0 |
| roi30 | ac/ac | [87, 82] | 30.0 | 24.5 | 26.4 | 32.9 | 0.0 |
| full30 | ac/ac | [82, 76] | 30.0 | 27.7 | 27.3 | 30.9 | 0.0 |
| template_roi30 | ac/ac | [100, 100] | 30.0 | 25.7 | 25.9 | 39.4 | 0.0 |
| every3 | ac/ac | [96, 95] | 10.0 | 17.5 | 0.1 | 57.0 | 0.0 |

| A | B | 指標 | A だけ当たり | B だけ当たり | p |
|---|---|---|---:|---:|---:|
| ②every3_run | ①b | center_hit | 3 | 74 | 0.0 |
| ②every3_run | ①b | tsr50 | 1 | 116 | 0.0 |
| ②every3_run | ②every3_p0 | center_hit | 2 | 2 | 1.0 |
| ②every3_run | ②every3_p0 | tsr50 | 2 | 1 | 1.0 |
| ②every3_p0 | ①b | center_hit | 2 | 73 | 0.0 |
| ②every3_p0 | ①b | tsr50 | 0 | 116 | 0.0 |
| ②every3_p1 | ①b | center_hit | 1 | 65 | 0.0 |
| ②every3_p1 | ①b | tsr50 | 1 | 106 | 0.0 |
| ②every3_p2 | ①b | center_hit | 0 | 83 | 0.0 |
| ②every3_p2 | ①b | tsr50 | 0 | 110 | 0.0 |
| g_after | ①b | center_hit | 9 | 8 | 1.0 |
| g_after | ①b | tsr50 | 8 | 15 | 0.21 |
| g_after | g_before | center_hit | 11 | 4 | 0.1185 |
| g_after | g_before | tsr50 | 20 | 6 | 0.0094 |
| template_after | template_before | center_hit | 19 | 1 | 0.0 |
| template_after | template_before | tsr50 | 36 | 3 | 0.0 |
| nolk_after | nolk_before | center_hit | 39 | 3 | 0.0 |
| nolk_after | nolk_before | tsr50 | 54 | 3 | 0.0 |
| g_before | template_before | center_hit | 18 | 8 | 0.0755 |
| g_before | template_before | tsr50 | 30 | 15 | 0.0357 |
| g_before | nolk_before | center_hit | 45 | 12 | 0.0 |
| g_before | nolk_before | tsr50 | 58 | 12 | 0.0 |
| g_after | template_after | center_hit | 6 | 7 | 1.0 |
| g_after | template_after | tsr50 | 8 | 12 | 0.5034 |
| g_after | nolk_after | center_hit | 12 | 8 | 0.5034 |
| g_after | nolk_after | tsr50 | 18 | 9 | 0.1221 |
| full30_after | ①b | center_hit | 13 | 2 | 0.0074 |
| full30_after | ①b | tsr50 | 12 | 2 | 0.0129 |
| roi30_after | full30_after | center_hit | 0 | 2 | 0.5 |
| roi30_after | full30_after | tsr50 | 1 | 8 | 0.0391 |

② の置いた枠のずれ（そのフレームの YOLO の位置との距離、ボールの半径 = 1）: {"1": {"n": 2624, "median_radius": 0.59, "p90_radius": 1.17, "over_radius_pct": 16.5}, "2": {"n": 2557, "median_radius": 1.17, "p90_radius": 2.33, "over_radius_pct": 60.0}, "ball_width_px_median": 35.0}
