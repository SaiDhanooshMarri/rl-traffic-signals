D4-A WINNER (rule fixed before the test): max-pressure + guard 0,8; on the test seeds it meets served >= 0.97 x and people wait <= 1.10 x today's plan at both levels

### normal (32 test seeds 4000-4031; best scripted, fixed on tuning seeds = max-pressure + guard 0,8)

| controller | setting | delay_all s | delay/finished trip s | cars served | % of today's plan | stuck>60s | p95 wait s | people wait s | car-person | red passes |
|---|---|---|---|---|---|---|---|---|---|---|
| max-pressure + guard (best scripted) | 0,8 | 52.7 | 49.6 | 47494 | 120.4 | 317 | 15.8 | 14.19 | 0 | 0 |
| max-pressure | 0,12,1 | 65.5 | 52.6 | 44839 | 113.7 | 489 | 16.2 | 16.48 | 0 | 0 |
| Webster fixed time | 0.4,0.8 | 77.2 | 72.1 | 39941 | 101.3 | 260 | 21.1 | 14.02 | 0 | 0 |
| today's plan | x | 79.2 | 72.5 | 39440 | 100.0 | 663 | 21.2 | 13.96 | 0 | 0 |
| green wave | 8,x,0 | 81.9 | 76.3 | 38618 | 97.9 | 232 | 21.0 | 14.05 | 0 | 0 |
| SOTL | 20,4 | 88.5 | 48.0 | 44677 | 113.3 | 511 | 17.3 | 21.70 | 0 | 0 |
| vehicle-actuated | 15,35 | 148.4 | 41.1 | 37932 | 96.2 | 1269 | 14.6 | 19.42 | 1 | 0 |

normal: max-pressure + guard - today's plan delay_all -26.52 s (-33.5 %), 95 % interval [-29.46, -23.59], paired t-test p = 2.9e-18; served 47494 vs 39440, stuck 317 vs 663, people wait 14.19 vs 13.96 s

### busy (32 test seeds 4000-4031; best scripted, fixed on tuning seeds = max-pressure + guard 0,8)

| controller | setting | delay_all s | delay/finished trip s | cars served | % of today's plan | stuck>60s | p95 wait s | people wait s | car-person | red passes |
|---|---|---|---|---|---|---|---|---|---|---|
| max-pressure + guard (best scripted) | 0,8 | 98.3 | 87.4 | 62462 | 108.1 | 5413 | 24.4 | 14.39 | 5 | 0 |
| Webster fixed time | 0.4,0.8 | 106.6 | 97.4 | 58932 | 102.0 | 3730 | 25.6 | 13.75 | 1 | 0 |
| today's plan | x | 111.8 | 98.2 | 57772 | 100.0 | 5517 | 25.8 | 13.93 | 0 | 0 |
| green wave | 8,x,0 | 112.8 | 101.3 | 57298 | 99.2 | 3666 | 25.5 | 13.79 | 0 | 0 |
| max-pressure | 0,12,1 | 765.4 | 65.0 | 18303 | 31.7 | 4043 | 26.2 | 23.87 | 10 | 0 |
| vehicle-actuated | 15,35 | 947.8 | 53.0 | 13410 | 23.2 | 3954 | 19.2 | 22.55 | 7 | 0 |
| SOTL | 20,4 | 1206.4 | 52.6 | 11815 | 20.5 | 3620 | 19.3 | 25.57 | 9 | 0 |

busy: max-pressure + guard - today's plan delay_all -13.50 s (-12.1 %), 95 % interval [-25.33, -1.67], paired t-test p = 0.027; served 62462 vs 57772, stuck 5413 vs 5517, people wait 14.39 vs 13.93 s
