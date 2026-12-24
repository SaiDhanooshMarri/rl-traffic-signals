# Traffic signals v2: a whole city on the GPU

**64 signals, a ring motorway with interchanges, an elevated flyover and a one-hour morning peak. Every intersection has cameras, a small CNN counts the vehicles, a learned model forecasts where the traffic is heading, and one shared policy runs all the lights. When a camera spots an ambulance, the signals on its route turn green ahead of it.**

v1 (one folder up) was a 3 × 3 grid with queues as numbers. v2 rebuilds everything at a scale where traffic science matters: queues spill back through several blocks, a lane closure pushes traffic onto parallel streets, and through traffic chooses between the city, the ring and the flyover.

## What's in it

| Part | File | What it does |
|---|---|---|
| Road network | `net.py` | 8 × 8 grid (200 m blocks). Two 3-lane arterials each way, the rest 2-lane local streets, a left-turn lane on every approach. 3-lane ring motorway with on/off ramps at the arterials, an elevated east-west expressway, 28 origin/destination gates. Routes come from link-graph shortest paths with U-turns banned, plus 3 perturbed route alternatives |
| Simulator | `sim.py` | Vehicle-level microsimulation written in JAX, so thousands of cities run in parallel on one GPU. IDM car-following, lanes chosen by the next turn, spillback, 3 s yellow/all-red with a dilemma-zone rule. Cars, trucks, buses and ambulances. Origin-destination demand with a morning peak toward the business district, and a lane-closure incident on an arterial |
| Cameras + CNN | `camera.py` | Each approach has a top-down camera (57.6 m × 12.8 m, 0.4 m/px), rendered on the GPU with shadows, building shade, trees, noise and lighting changes. A CNN looks at two frames and, for every 4.8 m lane cell, predicts the vehicle class and whether it is stopped. The policy uses these detected counts. `camera_v2.py` retrains it on scenes with enough ambulances (see below) |
| Flow predictor | `predictor.py` | From the last 15 s of camera features, it forecasts queues 30 s and 60 s ahead, the turning split (left/through/right) and the inflow on each approach. The video shows it as flow arrows and a congestion heatmap |
| Controllers | `controllers.py`, `predictor.py`, `ppo.py` | Fixed-time with green-wave offsets. Max-pressure. MPC that rolls the predictor's arrivals through a queue model and picks the best 2-step phase plan. A learned policy (one network shared by all 64 signals, attention over the 4 neighbours) trained with behaviour cloning from max-pressure and then PPO, with camera-noise augmentation |
| Ambulance tracking | `ambulance.py` | Dispatch supplies the start gate and the route, never the position. The tracker reads the next four cameras on the route every second, needs two matching sightings to confirm, estimates the position between cameras, and drops a track that stays unseen for a minute |
| Ambulance corridor | `controllers.py` | A planner walks the route from the tracked position, estimates when the ambulance reaches each signal, and gives its movement green early enough to clear the queue in front of it. It works on top of any controller |
| Tuning | `tune_v2.py` | Tunes the fixed-time plan, max-pressure and the corridor's look-ahead on separate traffic (seeds 9000-9999) |
| Evaluation | `evaluate.py`, `summary_v2.py` | 16 unseen rush hours at two demand levels, the same hours for every controller. Delay (queued entry vehicles included), stops, throughput, spillback, ambulance delay, tracking quality and paired differences |
| Video | `render.py`, `render_all.sh` | Top-down 1920 × 1080 view. Every road, building and vehicle is drawn by our own code. Shows signal heads, queues, camera detections, forecast arrows, the tracked ambulance and its corridor |

## Results

**On 16 unseen rush hours, the learned policy running on camera counts, with the camera-triggered corridor, cuts mean delay from 97 to 58 seconds per vehicle against a tuned max-pressure controller, and ambulance delay from 99 to 19 seconds.** With 20 % more traffic it is 155 to 119 and 148 to 56. It had the lower delay in all 32 hours.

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

### What the comparison says

- **Cameras cost almost nothing for normal traffic.** Detected counts instead of true counts change mean delay by less than 1 second, inside the noise. Ambulances lose 3 to 7 seconds.
- **The corridor is worth having on any controller.** Triggered by cameras, it cuts max-pressure's ambulance delay from 99 to 22 seconds, with no measurable cost to other traffic.
- **Seeing the ambulance late has a price.** The first signal on a route gets little warning. Exact positions would save the learned policy another 6 seconds (normal) or 14 seconds (heavy demand).
- **The learned policy is not better at everything.** With the camera corridor on both, ambulance delay is about the same at normal demand (19 against 22 seconds, not a clear difference). At heavy demand max-pressure looks faster for ambulances (39 against 56 seconds, better in 11 of 16 hours, though the interval just includes zero), while everyone else waits 35 seconds longer. The learned policy also has more spillback than max-pressure.

### Was it a lucky training run?

I trained the policy twice more from different random seeds and gave all three the same 16 unseen rush hours, with cameras and the camera-triggered corridor:

| | Run 1 (tables above) | Run 2 | Run 3 | Max-pressure, tuned | Max-pressure + camera corridor |
|---|---|---|---|---|---|
| Delay, normal demand (s/vehicle) | 57.6 | 60.9 | 55.8 | 96.7 | 96.9 |
| Delay, heavy demand (s/vehicle) | 118.9 | 123.5 | 111.5 | 155.1 | 153.8 |
| Ambulance delay, normal demand (s) | 19.4 | 21.0 | 19.7 | 98.9 | **22.0** |
| Ambulance delay, heavy demand (s) | 55.8 | 55.0 | 49.7 | 148.2 | **39.1** |

- **The gain in ordinary traffic holds up.** Every run beat tuned max-pressure in all 16 hours at both demand levels: 37 to 42 % less delay at normal demand, 20 to 28 % at heavy demand.
- **So does the weakness.** At heavy demand all three runs were slower for ambulances than max-pressure with the same corridor.
- Runs 2 and 3 used 128 parallel cities for the whole training. Run 1 used 256 for the first 820 of its 2,500 updates.

`python summary_seeds.py` rebuilds these numbers in `results/training_seeds.json`.

<details><summary>Paired differences on the same hours</summary>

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

First minus second, mean [95 % interval]. Negative means the first is better.
</details>

### Spotting ambulances

The first detector found only 29 % of ambulances. They are 0.4 % of all vehicles, so it had learned to call them trucks or cars. Retraining on batches with many more ambulances fixed it. Scored once on 20 unseen simulator hours with 2,692 ambulance sightings (377 different ambulances):

| Detector | Ambulances found | Precision |
|---|---|---|
| First version | 29 % | 76 % |
| Retrained, threshold chosen on validation hours | 97 % | 94 % |

In the evaluation above (normal demand), the tracker found 361 of 374 ambulances, 17 seconds after dispatch on average. On streets leading to a signal it had a confirmed position 91 % of the time, 22 m off on average.

### How the comparison was kept fair

- Fixed-time was tuned over 360 plans and max-pressure over 20 settings, separately for each demand level. Before tuning they were clearly worse (410 and 134 seconds per vehicle at normal demand).
- The corridor's look-ahead was chosen on tuning traffic with exact positions, then used unchanged with the cameras. The best value (10 s) was the shortest one tried.
- MPC was not tuned, so its numbers may understate it.

### Run it

```
python tune_v2.py
python evaluate.py --seeds 16 --scale 0.6  --tag _final06
python evaluate.py --seeds 16 --scale 0.72 --tag _final072
python evaluate.py --seeds 0 --record rl_det+cam,maxp_t,fixed_t
python summary_v2.py && bash render_all.sh
```

## Honest limits
- The cameras are rendered by our own simple renderer, not photographed. The detector has never seen real footage, so its accuracy here is an upper bound for a real deployment.
- Only the vehicle counts near the stop line and the ambulance sightings come from cameras. The occupancy of whole links comes from the simulator, standing in for loop detectors. The ambulance's route comes from dispatch and is assumed to be followed exactly.
- The detector is weakest at the far edge of the view (53-58 m), where only the front of the ambulance is visible.
- The ± in the main tables is the spread between rush hours. The spread between training runs comes from only three runs.
- The queue forecast is no better than assuming queues stay as they are 60 s ahead (mean error 0.29 against 0.28 vehicles per lane). It does predict turning flows better than a simple prior.
- Fixed-time does badly partly because this demand overloads some junctions and queues block the ones behind. Real plans change with the time of day; this one does not.
- Every controller was tested on one city layout.
- Lane changes only happen when a vehicle enters a link (it picks the lane for its next turn), not mid-block.

## Credits and concepts used
Intelligent Driver Model (Treiber, Hennecke and Helbing), max-pressure control (Varaiya), PPO and GAE (Schulman et al.), graph attention over neighbours, grid-cell detection heads in the style of YOLO, rare-class oversampling and copy-paste augmentation, gated nearest-neighbour tracking with dead reckoning, behaviour cloning warm start, and receding-horizon MPC on a store-and-forward queue model. All code is written from scratch with JAX, Flax and Optax. The video uses the Inter font (SIL Open Font License).
