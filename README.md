# Traffic Signals That Clear a Path

**One learned policy runs every traffic light in a city grid. It cuts average car delay by 21-30 % against the best baseline and gets ambulances through with only a few seconds of delay in light and medium traffic.**

![Same rush hour, max-pressure (left) vs the learned policy (right)](media/signals_compare.gif)

Traffic lights in most cities either run fixed timing plans or react to local queues. Neither of these knows an ambulance is coming unless a separate pre-emption system overrides it. This project trains a single policy that does both jobs: keep everyday traffic flowing, and open a corridor when an emergency vehicle approaches.

## Second version: 64 junctions, cameras and an ambulance corridor

![The signals hold green for an ambulance that the cameras have spotted](media/v2_ambulance_corridor.gif)

The first version (below) uses a simple queue model. The second one, in [`v2/`](v2/README.md), moves individual vehicles through a city of 64 signalised junctions. A small network counts vehicles and spots ambulances in rendered camera images, and one shared policy runs all the signals.

On 16 unseen rush hours per demand level, in seconds of delay (lower is better):

| Controller | Normal demand | Ambulances | Heavy demand (+20 %) | Ambulances |
|---|---|---|---|---|
| Fixed-time (tuned) | 291 | 295 | 409 | 346 |
| Max-pressure (tuned) | 97 | 99 | 155 | 148 |
| Max-pressure + camera corridor | 97 | 22 | 154 | **39** |
| **Learned policy + cameras + corridor** | **58** | **19** | **119** | 56 |

I trained the policy three times to check it wasn't a lucky run. Each one beat tuned max-pressure in all 16 hours at both levels: 37-42 % less delay at normal demand and 20-28 % at heavy demand. In heavy traffic, max-pressure with the same corridor is still faster for ambulances. The images are rendered, not real footage; the [v2 README](v2/README.md) lists the other limits. Full film: [`videos/v2_city_traffic.mp4`](videos/v2_city_traffic.mp4).

## Seattle signals: seven scripted controllers on the Seattle waterfront streets

The next step moves the lights onto real street shapes: about 26 signalised junctions of a Seattle waterfront street network, with people at the crossings. Today every light there runs one city-wide fixed plan (44 s cycle, 2 phases). A scripted safety layer enforces minimum green 8 s, yellow 3 s, all-red 1 s, a 45 s maximum green, a spillback guard and the people's walk interval; the controllers only choose "keep" or "switch".

The learned controller is not ready: its pre-check failed (entropy 0.17 vs > 0.2 needed, switch share 0.13 vs >= 0.15, busy cars served 1128 vs >= 1360), so the policy learned to mostly "keep" the current green and was not taken to the test. This round therefore compares only the scripted controllers. Each family was tuned on its own seeds (1000-1005), and the best one was fixed before any test seed was run. The test used 32 unseen seeds (4000-4031) per demand level, each for 3600 s.

Delay of all cars in seconds (lower is better), then cars served:

| Controller | Normal | Served | Busy | Served |
|---|---|---|---|---|
| Today's fixed plan | 79.2 | 39440 | 111.8 | 57772 |
| Webster fixed time | 77.2 | 39941 | 106.6 | 58932 |
| Green wave | 81.9 | 38618 | 112.8 | 57298 |
| Vehicle-actuated | 148.4 | 37932 | 947.8 | 13410 |
| SOTL | 88.5 | 44677 | 1206.4 | 11815 |
| Max-pressure | 65.5 | 44839 | 765.4 | 18303 |
| **Max-pressure + spillback guard** | **52.7** | **47494** | **98.3** | **62462** |

- **Max-pressure + spillback guard wins at both levels.** Against today's plan, paired by seed: normal -26.5 s (-33.5 %, 95 % interval [-29.5, -23.6], p 3e-18), 20 % more cars served, half the stuck cars. Busy -13.5 s (-12.1 %, [-25.3, -1.7], p 0.027), 8 % more cars served. People's wait stays within 1.10x of today's plan (14.2 vs 14.0 s and 14.4 vs 13.9 s). It serves the side with the longer queue and never gives green to a side that cannot drain into a full exit, so it does not feed the spillback jams.
- **The other adaptive controllers jam at busy.** Vehicle-actuated, SOTL and plain max-pressure serve only 20-32 % of today's cars, even with the 45 s maximum green and the spillback guard in the safety layer.
- **Stuck cars stay high at busy** for every controller (3600-5500 cars stuck for more than 60 s).
- **Car-person contacts.** Max-pressure + guard had 5 at busy (0 at normal; today's plan 0 and 0). I replayed both worlds, and both reproduce the test run exactly. The signal state was correct at every contact: the other phase was red, no walk signal overlapped a conflicting green, and yellow and all-red were kept. In one world, four of the counts are a single car stuck in the junction box for over 80 s (its exit was full) and one person who crossed legally and brushed past it. The counter adds a new contact each time the gap goes back over 0.25 m. In the other world, a person who had been walking round standing cars for 33 s touched one. So these are an artefact of spillback in the simulator plus repeat counting, not a safety-layer fault. The other controllers' contacts were not examined one by one, because a Webster world did not reproduce on the laptop.

This is a description of one tuned comparison, not a pass/fail claim for a learned controller; the next learned check will use new test seeds (5000-5031). Result files: [`seattle/results/`](seattle/results/) (full test table, tuning pick, contact replays).

## First version

| | |
|---|---|
| **Network** | 3 × 3 grid of signalised intersections, 200 m blocks (tested on 4 × 4 too) |
| **Simulator** | Own traffic model in Python: links with free-flow travel, stop-line queues, spillback, saturation flow, yellow intervals |
| **Learning** | PPO (Stable-Baselines3), one policy shared by all intersections |
| **Traffic** | Edge arrivals with a 30-minute morning peak, mostly straight with 20 % turns, an ambulance every ~2 minutes |
| **Hardware** | One laptop CPU, about 11 minutes of training |

---

## How it works

**Simulator** (`sim.py`):
- Each road link carries cars at 12 m/s, then into a first-in-first-out queue at the stop line.
- A green light lets one car through every 2 s per approach. A full downstream link blocks the queue (spillback), so jams can spread back through the grid.
- Switching phase costs 3 s of yellow/all-red.
- Ambulances drive in the same lanes. They can only move when the cars ahead of them move, so the lights have to clear the queue in front of them early.

**Agents** (`agents.py`):
- Every intersection is an agent, and all of them share one neural network (parameter sharing). The 3 × 3 grid gives 9 training samples per decision, and the same policy can run a grid of any size.
- Every 10 s, each agent chooses which direction gets green.
- It sees only local information: its own queues, the cars still driving towards it, how full the roads it feeds are, its current phase, and how close any ambulance is on each approach.
- Its reward is minus the cars waiting at its stop lines, with a large extra penalty for every second an ambulance waits.

**Baselines:**
- **Fixed-time:** 20 s per direction, with a green-wave offset along the main axis.
- **Max-pressure:** the textbook adaptive controller. It gives green to the direction with the most queued cars minus downstream load, with a small margin against flapping.
- **Max-pressure + pre-emption:** max-pressure, plus a hard rule that gives green to any approach an ambulance is on. This is roughly how real emergency pre-emption works.

## Results

10 held-out rush hours per traffic level (seeds never used in training), 30 simulated minutes each.

| Traffic | Controller | Mean car delay | Mean ambulance delay | Worst ambulance delay |
|---|---|---|---|---|
| Light | Fixed-time | 35.3 s | 35.5 s | 62.1 s |
| | Max-pressure | 33.7 s | 32.4 s | 87.5 s |
| | Max-pressure + pre-emption | 34.0 s | 1.8 s | 6.0 s |
| | **Learned** | **23.6 s** | **1.5 s** | **4.9 s** |
| Medium | Fixed-time | 41.1 s | 39.2 s | 76.3 s |
| | Max-pressure | 41.1 s | 38.2 s | 83.5 s |
| | Max-pressure + pre-emption | 41.7 s | 3.5 s | 17.9 s |
| | **Learned** | **31.0 s** | **2.8 s** | **13.2 s** |
| Heavy | Fixed-time | 67.4 s | 58.2 s | 140.2 s |
| | Max-pressure | 78.8 s | 69.4 s | 172.9 s |
| | Max-pressure + pre-emption | 77.3 s | 18.0 s | 67.8 s |
| | **Learned** | **53.3 s** | **11.6 s** | **49.6 s** |
| Medium, **4 × 4 grid** (never trained on) | Max-pressure + pre-emption | 59.3 s | 7.4 s | 31.1 s |
| | **Learned** | **41.9 s** | **4.4 s** | **19.8 s** |

What this shows:
- **Everyday traffic:** the learned policy cuts mean car delay compared with the best baseline at every traffic level: 30 % in light, 24 % in medium and 21 % in heavy traffic.
- **Ambulances:**
  - Without a pre-emption rule, an ambulance loses 30-70 s per trip, the same as any car.
  - The learned policy gets ambulances through slightly faster than the hard pre-emption rule (1.5-11.6 s vs 1.8-18.0 s), while it also cuts everyone else's delay.
  - Its ambulance input is a distance, not an on/off flag, so it can start serving an approach before the ambulance reaches the queue. I haven't yet measured how much of the gain comes from that.
- **Generalisation:** the policy was trained only on 3 × 3 grids, yet it beats the baseline on a 4 × 4 grid. Each agent only sees its own corner of the city, so the policy carries over to bigger grids.

**Is it luck? Five training seeds.** The table above is one trained policy. I trained four more from different random seeds and evaluated each on the same held-out rush hours (baselines have no randomness in training, so their spread is zero):

| Traffic | Best baseline car delay | Learned car delay (5 seeds) | Pre-emption ambulance delay | Learned ambulance delay (5 seeds) |
|---|---|---|---|---|
| Light | 33.7 s | **23.7 ± 0.4 s** | 1.8 s | **1.5 ± 0.1 s** |
| Medium | 41.1 s | **31.5 ± 0.5 s** | 3.5 s | **3.3 ± 0.5 s** |
| Heavy | 67.4 s | **53.4 ± 0.6 s** | 18.0 s | **11.8 ± 0.8 s** |
| 4 × 4 grid (unseen) | 59.3 s | **41.1 ± 0.4 s** | 7.4 s | **4.4 ± 0.2 s** |

Every seed beats every baseline on car delay, with a spread under 1 s. On ambulance delay the learned policy is clearly ahead in heavy traffic and on the bigger grid; in light and medium traffic it is within noise of the hard pre-emption rule, so I'd call that a tie rather than a win. Full numbers: `results/seeds_summary.md`.

Delay is the travel time minus the free-flow time. Cars still in the network at the end count with their delay so far.

## Honest limits

- **Simple traffic model.** This is my own queue-based model, not a microscopic simulator like SUMO. It has no lane changes, no separate turn lanes or turn phases, and no pedestrians.
- **Untuned baselines.** Max-pressure uses one fixed switching margin and the fixed-time plan one 40 s cycle. Tuned versions would narrow the gap, though probably not close it.
- **Perfect ambulance sensing.** Ambulance positions are assumed known (as with a GPS-based priority system); real detection has gaps and latency.
- **No ambulance routing.** Ambulances follow random routes. Choosing the route together with the lights is the natural next step.

## Next

- Move to SUMO for lane-level realism, and check that the ranking holds.
- Choose the ambulance's route jointly with the lights.
- Plug into the Robot City project, where the self-driving ambulance gets its green corridor from these lights.

## Files

```
sim.py         traffic model: grid, links, queues, spillback, signals, ambulances, delay metrics
agents.py      multi-agent wrapper (all intersections share one policy), baselines, evaluation
train.py       PPO training (resumable) and the comparison table
render.py      side-by-side video of two controllers on the identical rush hour
results/       comparison.json (main policy), comparison_seed1-4.json, seeds_summary
runs/ppo/      trained policy (final.zip)
media/         GIF and still
videos/        full comparison video
seattle/results/  Seattle round: test table, tuning pick, car-person contact replays
```

```
pip install -r requirements.txt
python train.py --eval-only     # reproduce the table with the saved policy
python train.py                 # train from scratch (about 11 min on a laptop CPU)
python render.py                # the comparison video
```

## Credits and concepts used

All code is original. Ideas from others:
- Max-pressure signal control: Varaiya 2013.
- Pressure-style rewards for learned signal control: Wei et al. 2019 (PressLight).
- Parameter sharing across cooperating agents: Gupta, Egorov and Kochenderfer 2017.
- PPO: Schulman et al. 2017, via Stable-Baselines3 (MIT).
- Point-queue links: Vickrey 1969.
- Comparing controllers on identical random traffic (common random numbers): a standard simulation technique.

Libraries: NumPy (BSD), PyTorch (BSD-3), Gymnasium (MIT), Stable-Baselines3 (MIT), Pillow (MIT-CMU), imageio (BSD-2).

Code under the [MIT License](LICENSE).

## Purpose and disclaimer

This is a personal learning and research project. It is not a product and is not affiliated with any company, city, traffic authority or university.

- **Simulation only.** Nothing here has been tested or approved for use on real roads. Please do not rely on it for real traffic-signal or emergency-vehicle decisions, or for any safety or medical decision.
- **Third-party work.** The code is my own. The libraries it uses belong to their authors and keep their own licences, listed above. Product names and trademarks belong to their owners, who do not sponsor or endorse this project.
