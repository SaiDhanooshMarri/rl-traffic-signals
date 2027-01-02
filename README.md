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

## Seattle signals: seven hand-written controllers on the Seattle waterfront streets

**Correction, 2 January 2027.** The first numbers in this section (31 December) came from a simulator with a fault: two cars could each keep a way through a junction that they no longer needed, and block each other for good. I repaired it, together with cars that changed lane towards a person, and ran the whole comparison again with new tuning and new test worlds. The table below replaces the old one. The main result stands; the old numbers are kept in [`seattle/results/first_round/`](seattle/results/first_round/).

The lights stand on real street shapes: about 26 signalised junctions of a Seattle waterfront street network, with people at the crossings. In this comparison, "today's plan" is one city-wide fixed plan (44 s cycle, 2 phases). A safety layer enforces minimum green 8 s, yellow 3 s, all-red 1 s, a 45 s maximum green, a spillback guard and the people's walk interval; the controllers only choose "keep" or "switch". Each controller was tuned on worlds 1000-1005, then all seven ran once on 32 unseen worlds (7000-7031) per traffic level, 3600 s each.

Delay of all cars in seconds (lower is better), cars served, and worlds that ended in a jam (fewer than 70 % of the cars that today's plan serves in the same world):

| Controller | Normal: delay | Served | Jams | Busy: delay | Served | Jams |
|---|---|---|---|---|---|---|
| Today's fixed plan | 76.8 | 40086 | 0 | 106.4 | 59044 | 0 |
| Webster fixed time | 77.4 | 39857 | 0 | 106.2 | 59083 | 0 |
| Green wave | 80.0 | 39300 | 0 | 108.8 | 58185 | 0 |
| Vehicle-actuated | 83.7 | 45274 | 4 | 844.6 | 19638 | 28 |
| SOTL | 64.6 | 45527 | 1 | 670.8 | 25948 | 25 |
| Max-pressure | 58.5 | 45737 | 1 | 555.5 | 27134 | 27 |
| **Max-pressure + spillback guard** | **52.7** | **47569** | **0** | **87.0** | **65956** | **0** |

- **Max-pressure + spillback guard wins at both levels, in all 32 worlds of each.** Against today's plan, paired by world: normal -24.2 s (-31.4 %, 95 % interval [-25.2, -23.1]) with 19 % more cars served, busy -19.4 s (-18.2 %, [-20.7, -18.0]) with 12 % more cars served. People wait 14.3 against 13.9 s, and 14.1 against 13.9 s. It serves the side with the longer queue and never gives green to a side that cannot drain into a full exit.
- **The other adaptive controllers still jam in busy traffic**, in 25 to 28 of 32 worlds. So the fault was not the only reason: without the guard they fill junctions that cannot empty.
- **Stuck cars stay high at busy** for every controller (3900-6000 cars that stood for more than 60 s).
- **Contacts.** No car hit a car and nobody drove through red. Car-person contacts: none for the winner, the fixed plans and the green wave; at busy 8 for SOTL, 5 for vehicle-actuated and 2 for max-pressure.

**How far to trust the simulator.** Before this run I gave the repaired version an acceptance test on 64 new worlds. It had no contact in 640 runs, but 5 traffic jams in the 512 runs with adaptive lights, where I had allowed 4, so it did not pass by my own rule. I looked at all five: every blocking car really stood in the junction, so they are gridlock and not the old fault. That is why the table counts jams. It is a simulation, not a measurement of Seattle's traffic.

**No learned controller here yet.** The policy trained on the old simulator learned to keep the current green most of the time and failed its check, so it was never tested. Training on the repaired simulator comes next. Result files: [`seattle/results/`](seattle/results/).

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
seattle/results/  Seattle round: test table, every test run, jam counts; first_round/ holds the withdrawn numbers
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
- **Third-party work.** The code is my own. The libraries it uses belong to their authors and keep their own licences, listed above and in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Product names and trademarks belong to their owners, who do not sponsor or endorse this project.
