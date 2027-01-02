Chosen on the tuning worlds: max-pressure + guard 0,8; on the test seeds it meets served >= 0.97 x and people wait <= 1.10 x today's plan at both levels

### normal (32 test seeds 7000-7031; best scripted, fixed on tuning seeds = max-pressure + guard 0,8)

| controller | setting | delay_all s | delay/finished trip s | cars served | % of today's plan | stuck>60s | p95 wait s | people wait s | car-person | red passes |
|---|---|---|---|---|---|---|---|---|---|---|
| max-pressure + guard (best scripted) | 0,8 | 52.7 | 49.6 | 47569 | 118.7 | 297 | 15.9 | 14.33 | 0 | 0 |
| max-pressure | 0,12,1 | 58.5 | 52.4 | 45737 | 114.1 | 303 | 16.1 | 16.52 | 0 | 0 |
| SOTL | 20,4 | 64.6 | 49.1 | 45527 | 113.6 | 454 | 17.4 | 21.29 | 0 | 0 |
| today's plan | x | 76.8 | 71.6 | 40086 | 100.0 | 671 | 21.2 | 13.89 | 0 | 0 |
| Webster fixed time | 0.4,0.8 | 77.4 | 72.2 | 39857 | 99.4 | 328 | 21.1 | 14.06 | 0 | 0 |
| green wave | 12,x,0 | 80.0 | 74.1 | 39300 | 98.0 | 331 | 21.2 | 13.87 | 0 | 0 |
| vehicle-actuated | 50,45 | 83.7 | 39.7 | 45274 | 112.9 | 1150 | 14.3 | 18.59 | 0 | 0 |

normal: max-pressure + guard - today's plan delay_all -24.15 s (-31.4 %), 95 % interval [-25.18, -23.11], paired t-test p = 1.5e-30; served 47569 vs 40086, stuck 297 vs 671, people wait 14.33 vs 13.89 s

### busy (32 test seeds 7000-7031; best scripted, fixed on tuning seeds = max-pressure + guard 0,8)

| controller | setting | delay_all s | delay/finished trip s | cars served | % of today's plan | stuck>60s | p95 wait s | people wait s | car-person | red passes |
|---|---|---|---|---|---|---|---|---|---|---|
| max-pressure + guard (best scripted) | 0,8 | 87.0 | 80.3 | 65956 | 111.7 | 4095 | 23.1 | 14.09 | 0 | 0 |
| Webster fixed time | 0.4,0.8 | 106.2 | 97.1 | 59083 | 100.1 | 4140 | 25.4 | 13.90 | 0 | 0 |
| today's plan | x | 106.4 | 97.4 | 59044 | 100.0 | 6027 | 25.2 | 13.93 | 0 | 0 |
| green wave | 12,x,0 | 108.8 | 99.4 | 58185 | 98.5 | 3946 | 25.7 | 13.85 | 0 | 0 |
| max-pressure | 0,12,1 | 555.5 | 70.1 | 27134 | 46.0 | 4454 | 24.8 | 22.14 | 2 | 0 |
| SOTL | 20,4 | 670.8 | 60.8 | 25948 | 43.9 | 4503 | 19.9 | 23.09 | 8 | 0 |
| vehicle-actuated | 50,45 | 844.6 | 46.8 | 19638 | 33.3 | 4152 | 18.3 | 22.20 | 5 | 0 |

busy: max-pressure + guard - today's plan delay_all -19.35 s (-18.2 %), 95 % interval [-20.70, -18.01], paired t-test p = 3.5e-24; served 65956 vs 59044, stuck 4095 vs 6027, people wait 14.09 vs 13.93 s
