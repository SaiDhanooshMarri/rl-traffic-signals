**Normal demand (0.6)**, 16 unseen rush hours (seeds 10000-10015), mean ± standard deviation between hours

| Controller | Delay (s/vehicle) | Stops/vehicle | Trips/h | Spillback (lane-min) | Ambulance delay (s) |
|---|---|---|---|---|---|
| Fixed-time, tuned | 290.7 ± 26.4 | 3.68 ± 0.15 | 5294 ± 116 | 307 ± 85 | 294.5 ± 49.2 |
| Max-pressure, tuned | 96.7 ± 6.1 | 2.54 ± 0.13 | 5693 ± 70 | 5 ± 5 | 98.9 ± 14.5 |
| Max-pressure + corridor, exact positions | 96.8 ± 5.9 | 2.53 ± 0.13 | 5693 ± 70 | 6 ± 6 | 15.2 ± 1.9 |
| Max-pressure + corridor, camera-triggered | 96.9 ± 6.5 | 2.54 ± 0.14 | 5693 ± 70 | 6 ± 6 | 22.0 ± 4.1 |
| MPC with learned forecast (not tuned) | 112.8 ± 6.5 | 2.22 ± 0.06 | 5697 ± 68 | 30 ± 15 | 111.3 ± 22.1 |
| Learned policy, true counts | 57.0 ± 7.3 | 1.63 ± 0.10 | 5721 ± 69 | 42 ± 26 | 24.3 ± 8.9 |
| Learned, true counts + corridor, exact positions | 57.6 ± 7.3 | 1.63 ± 0.10 | 5722 ± 70 | 44 ± 29 | 12.7 ± 3.8 |
| Learned policy + cameras | 56.7 ± 6.3 | 1.62 ± 0.09 | 5722 ± 70 | 38 ± 23 | 27.1 ± 11.1 |
| Learned + cameras + corridor, exact positions | 57.7 ± 7.4 | 1.63 ± 0.11 | 5722 ± 71 | 43 ± 28 | 13.0 ± 3.6 |
| **Learned + cameras + corridor, camera-triggered** | 57.6 ± 7.5 | 1.63 ± 0.11 | 5721 ± 70 | 43 ± 27 | 19.4 ± 10.5 |

**Heavy demand (0.72)**, 16 unseen rush hours (seeds 10000-10015), mean ± standard deviation between hours

| Controller | Delay (s/vehicle) | Stops/vehicle | Trips/h | Spillback (lane-min) | Ambulance delay (s) |
|---|---|---|---|---|---|
| Fixed-time, tuned | 408.6 ± 28.3 | 4.04 ± 0.08 | 5934 ± 157 | 499 ± 92 | 346.3 ± 65.4 |
| Max-pressure, tuned | 155.1 ± 12.7 | 3.73 ± 0.22 | 6779 ± 81 | 60 ± 31 | 148.2 ± 22.6 |
| Max-pressure + corridor, exact positions | 158.5 ± 18.6 | 3.62 ± 0.26 | 6723 ± 133 | 83 ± 52 | 36.2 ± 26.6 |
| Max-pressure + corridor, camera-triggered | 153.8 ± 14.0 | 3.66 ± 0.25 | 6782 ± 79 | 67 ± 36 | 39.1 ± 10.8 |
| MPC with learned forecast (not tuned) | 180.0 ± 14.0 | 2.91 ± 0.11 | 6793 ± 90 | 204 ± 59 | 169.0 ± 44.9 |
| Learned policy, true counts | 116.5 ± 13.9 | 2.40 ± 0.11 | 6765 ± 101 | 187 ± 43 | 61.3 ± 36.7 |
| Learned, true counts + corridor, exact positions | 115.7 ± 14.5 | 2.37 ± 0.12 | 6765 ± 116 | 187 ± 52 | 37.0 ± 18.2 |
| Learned policy + cameras | 117.5 ± 13.8 | 2.39 ± 0.09 | 6761 ± 100 | 197 ± 48 | 68.2 ± 36.2 |
| Learned + cameras + corridor, exact positions | 119.3 ± 15.8 | 2.39 ± 0.12 | 6752 ± 123 | 198 ± 62 | 42.1 ± 30.7 |
| **Learned + cameras + corridor, camera-triggered** | 118.9 ± 14.7 | 2.40 ± 0.11 | 6758 ± 102 | 205 ± 58 | 55.8 ± 39.8 |

**Paired differences** (first minus second, same hours; mean [95 % interval], hours where the first is better)

| Comparison | Demand | Delay (s/vehicle) | better in | Ambulance delay (s) | better in |
|---|---|---|---|---|---|
| Learned + cameras + corridor, camera-triggered vs Max-pressure, tuned | 0.6 | -39.1 [-40.9, -37.4] | 16/16 | -79.4 [-87.4, -71.5] | 16/16 |
| Learned + cameras + corridor, camera-triggered vs Max-pressure, tuned | 0.72 | -36.2 [-41.2, -31.2] | 16/16 | -92.4 [-113.0, -71.9] | 16/16 |
| Learned + cameras + corridor, camera-triggered vs Max-pressure + corridor, camera-triggered | 0.6 | -39.3 [-41.4, -37.1] | 16/16 | -2.5 [-7.1, +2.0] | 12/16 |
| Learned + cameras + corridor, camera-triggered vs Max-pressure + corridor, camera-triggered | 0.72 | -34.9 [-40.4, -29.3] | 16/16 | +16.7 [-0.9, +34.3] | 5/16 |
| Learned + cameras + corridor, camera-triggered vs MPC with learned forecast (not tuned) | 0.6 | -55.2 [-57.9, -52.6] | 16/16 | -91.9 [-104.9, -78.8] | 16/16 |
| Learned + cameras + corridor, camera-triggered vs MPC with learned forecast (not tuned) | 0.72 | -61.1 [-65.4, -56.7] | 16/16 | -113.2 [-134.6, -91.8] | 16/16 |
| Learned + cameras + corridor, camera-triggered vs Learned policy + cameras | 0.6 | +0.9 [-0.4, +2.3] | 6/16 | -7.7 [-10.2, -5.2] | 16/16 |
| Learned + cameras + corridor, camera-triggered vs Learned policy + cameras | 0.72 | +1.5 [-0.7, +3.6] | 6/16 | -12.4 [-17.1, -7.6] | 15/16 |
| Learned + cameras + corridor, camera-triggered vs Learned + cameras + corridor, exact positions | 0.6 | -0.1 [-2.3, +2.1] | 9/16 | +6.4 [+2.1, +10.8] | 1/16 |
| Learned + cameras + corridor, camera-triggered vs Learned + cameras + corridor, exact positions | 0.72 | -0.4 [-3.6, +2.9] | 8/16 | +13.7 [+4.8, +22.6] | 2/16 |
| Learned policy + cameras vs Learned policy, true counts | 0.6 | -0.4 [-1.9, +1.2] | 5/16 | +2.9 [+0.5, +5.2] | 5/16 |
| Learned policy + cameras vs Learned policy, true counts | 0.72 | +0.9 [-1.7, +3.5] | 7/16 | +6.9 [+0.9, +12.9] | 5/16 |
| Max-pressure + corridor, camera-triggered vs Max-pressure, tuned | 0.6 | +0.1 [-1.0, +1.3] | 9/16 | -76.9 [-85.3, -68.4] | 16/16 |
| Max-pressure + corridor, camera-triggered vs Max-pressure, tuned | 0.72 | -1.3 [-3.5, +0.8] | 10/16 | -109.1 [-120.4, -97.8] | 16/16 |
| Max-pressure + corridor, camera-triggered vs Max-pressure + corridor, exact positions | 0.6 | +0.0 [-1.3, +1.4] | 7/16 | +6.8 [+4.8, +8.7] | 0/16 |
| Max-pressure + corridor, camera-triggered vs Max-pressure + corridor, exact positions | 0.72 | -4.7 [-11.5, +2.0] | 9/16 | +2.9 [-9.1, +14.9] | 3/16 |
