#!/bin/bash
# Renders every scene (4 processes, one core each) and joins them. Finished scenes are skipped, so it can be restarted.
# Needs runs/rec_{rl_det_cam,maxp_t,fixed_t}.npz and results/eval_v2_final{06,072}.json from evaluate.py.
set -e
cd "$(dirname "$0")"; mkdir -p runs/video
export OMP_NUM_THREADS=1
printf '%s\n' 5_ambulance 2_compare 3_centre 4_incident 1_title 6_results | xargs -P 4 -I{} python3 -u render.py --scene {}
cd runs/video; ls [1-6]_*.mp4 | grep -v tmp | sed "s/.*/file '&'/" > list.txt
ffmpeg -y -loglevel error -f concat -safe 0 -i list.txt -c copy -movflags +faststart v2_city_traffic.mp4
echo RENDER DONE
