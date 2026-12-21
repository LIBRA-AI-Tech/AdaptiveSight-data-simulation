# Simulation

![Recorded or simulated trajectories go through the same replay engine](figures/flow.png)

- **Replay path**: recorded trajectories from two public datasets. It gives the reference results.
- **Simulation path**: trajectories simulated from a floor plan and footfall counts, for a site
  without recorded trajectories.

Run all commands from the `simulation/` folder.

| Strategy | Behaviour |
|---|---|
| Baseline | Panel at 100 % brightness at all times |
| Ideal presence sensor | 100 % when a person is detected in the zone, 20 % when nobody is, OFF after 20 s with nobody detected |
| AdaptiveSight (policy engine v1.1) | LOW 20 % (person), MID 50 % (face visible), HIGH 90 % (gaze on the screen), OFF after 20 s with nobody detected |

For each screen and day, the simulation measures:

- the **energy saving** against the baseline;
- the **attention retention**: the share of looks of at least 1 s during which the panel
  was on for at least 0.5 s;
- the **IAB 1 s retention**: the share of looks of at least 1 s during which the panel was on for
  at least 1 s.

## Data

The datasets are public. The scripts download them; they are not redistributed here.

| Site | Dataset | Days used | Licence |
|---|---|---|---|
| ATC shopping mall, Osaka (retail) | ATC pedestrian tracking dataset — Brščić, D., Kanda, T., Ikeda, T., & Miyashita, T. (2013). Person tracking in large public spaces using 3-D range sensors. *IEEE Transactions on Human-Machine Systems*, 43(6), 522–534. [doi:10.1109/THMS.2013.2283945](https://doi.org/10.1109/THMS.2013.2283945) · [dataset page](https://dil.atr.jp/crest2010_HRI/ATC_dataset/) | 20 days (10 Wednesdays, 10 Sundays), 24 Oct 2012 – 6 Jan 2013 | Custom academic/non-commercial use licence (see the dataset page) |
| Havlíčkův Brod station hall (railway) | Apeltauer, T., Uhlik, O., Apeltauer, J., & Juřík, V. (2024). Spatiotemporal trajectories of pedestrian mobility at the train station. *Scientific Data*, 11. [doi:10.1038/s41597-024-04071-9](https://doi.org/10.1038/s41597-024-04071-9) · [figshare](https://doi.org/10.6084/m9.figshare.27058384) | 28 consecutive days from 6 Mar 2023, all five HB hall cameras | CC BY 4.0 |

Disk space: about 13 GB for the downloads (ATC 8.7 GB, Czech 3.7 GB) and 0.5 GB for the cache.
The ATC archives are 7z files: install `p7zip` (the `7z` command) or the `py7zr` package.

The ATC list of days (`list_of_days.txt` on the dataset page) marks 2012-12-09 as a day with
partial tracking problems. It is kept, so that the results match the reference results below.

## Install

```bash
cd simulation
python -m venv .venv && source .venv/bin/activate
pip install -e .            # numpy, pandas, pyarrow, matplotlib
pip install -e .[py7zr]     # only if the 7z command is not available
pip install -e .[sim]       # only for the simulation path: jupedsim, shapely
```

Python 3.10 or later.

## Run the replay path

```bash
# 1. download and cache the data (about 1 h, mostly the ATC download and extraction)
python -m adaptivesight_sim.datasets all

# 2. quick test: one day of each weekday at the station hall (a few minutes)
python -m adaptivesight_sim.simulate --scenario czech_hb --days-per-type 1 --out results/test

# 3. the full set: 34 runs, then the analysis
scripts/run_all.sh 8        # 8 parallel jobs; an ATC run needs about 7 GB of memory
```

`scripts/run_all.sh` runs, for each site:

- the base case with three seeds (7, 8, 9);
- the one-at-a-time sensitivity runs (seed 7);
- then `python -m adaptivesight_sim.analyze`.

The candidate screens in `data/screen_positions/` are the ones behind the reference results. To place them again
from the trajectories, run `python -m adaptivesight_sim.simulate --scenario <site> --place-only`.

## Run the simulation path

This path needs no download. `sites/example_hall/` is a made-up hall to try it on:

```bash
python -m adaptivesight_sim.simulate_site --site sites/example_hall   # about a minute
python -m adaptivesight_sim.analyze_site --site sites/example_hall
```

The runs go to `results/sites/runs/`, the table and figures to `results/sites/example_hall_jupedsim/`.

For your own site, make a directory with these files (full format in
`src/adaptivesight_sim/site.py`):

| File | Content |
|---|---|
| `site.json` | Doors (polygon, share of entries and exits), optional stops (polygon, probability, dwell time), walking speed, operating hours |
| `walkable.wkt` | Walkable area in metres; holes are obstacles |
| `footfall.csv` | `bin_start,count[,door]`: people entering per 15 min or per hour, for one or more days |
| `screens.csv` | Optional: `x,y,facing_angle`. Without it, `--place-only` places a screen every 3 m along the walls |

```bash
python -m adaptivesight_sim.site sites/my_site                        # draws site.png, to check the files
python -m adaptivesight_sim.simulate_site --site sites/my_site --place-only
python -m adaptivesight_sim.simulate_site --site sites/my_site
python -m adaptivesight_sim.analyze_site --site sites/my_site
```

How the days are built:

1. **Arrivals.** Each count is spread evenly over its time bin and split over the doors.
   `--resample` draws a Poisson number around each count instead.
2. **Walks.** JuPedSim simulates 600 walks on the floor plan: each person enters at a door, may
   stand at a stop, and leaves through another door. The walks are kept in
   `library_jupedsim.parquet`. After a change to the floor plan, doors, stops or speed, delete that
   file so they are simulated again.
3. **Days.** Each arrival takes a random walk from its door. People do not interact, which is
   reasonable below about 0.5 person/m².

**Other trajectories (optional).** Walks from the Langevin model `physped` can replace those of
JuPedSim. That model learns from recorded tracks, so it needs a site that has them. It is not
needed for the steps above and is not included here: install it in its own environment, simulate
with `sample_state: 0`, and import the CSV files:

```bash
python -m adaptivesight_sim.trajectories --site sites/my_site --generator physped --physped-csv <files>
python -m adaptivesight_sim.simulate_site --site sites/my_site --generator physped
```

### How close is it to the replay path?

To check, each dataset was turned into a site (`make_site.py`): floor plan, doors, stops and counts
per 15 min. The same days and screens were then run on both paths (seed 7; 2 days for the mall,
7 for the station hall):

| Site | Path | Zone occupied | AdaptiveSight saving | Presence-sensor saving | Per screen: correlation / mean abs. error |
|---|---|---|---|---|---|
| ATC mall | Replay | 58 % | 24.6 % | 25.3 % | |
| ATC mall | Simulation | 59 % | 24.7 % | 25.6 % | 0.80 / 11.7 points |
| Station hall | Replay | 14 % | 54.6 % | 65.0 % | |
| Station hall | Simulation | 18 % | 51.7 % | 60.2 % | 0.50 / 6.1 points |

Correlation and error are for the AdaptiveSight saving. Attention retention is about 100 % on both paths.

- **For a whole site, the estimate is usable**: the AdaptiveSight saving is within 3 points of the
  replay, the presence-sensor saving within 5.
- **For a single screen, it is only indicative**: simulated people take the shortest way between doors,
  while real people spread out and browse.
- **The counts must cover everyone who walks through the area.** Missing people make the floor look
  emptier and the saving too high. For the mall, every recorded track was counted (`--count all`),
  because only 45 % of them start at a detected door.

To repeat it, with the datasets downloaded:

```bash
python -m adaptivesight_sim.make_site --scenario atc --days-per-type 1 --count all --out sites/atc
python -m adaptivesight_sim.simulate_site --site sites/atc
python -m adaptivesight_sim.simulate --scenario atc --days-per-type 1 --out results/test
```

For the station hall, use `--scenario czech_hb` without `--count all`.

## Outputs

<details>
<summary>Files and figures written by a run</summary>

Both paths write the same files. `results/runs/` (or `results/sites/runs/`) holds one set of files per run:

| File | Content |
|---|---|
| `<tag>.csv` | One row per screen-day: share of time at each level and kept looks, per strategy |
| `<tag>_hourly.csv` | Time at each level per hour of the day |
| `<tag>.json` | Manifest: arguments, git hash, screen-file hash, model constants |

`results/figures/` holds the analysis (the tornado and the screen map are for the replay path only):

| File | Content |
|---|---|
| `final_table.md`, `.csv` | Energy saving %, attention retention % and IAB 1 s %, for busy screens, other screens and all screens, with 95 % intervals |
| `tornado.png`, `.csv` | One-at-a-time sensitivity of the energy saving and attention retention (both sites pooled; per-site values in the CSV) |
| `energy_retention_tradeoff.png` | Energy saving against attention retention, per site |
| `hourly_profiles.png` | Occupancy and energy saving per hour of the day |
| `breakeven_power.png` | AdaptiveSight device power at which it ties the presence sensor, per screen |
| `screen_difference.png` | AdaptiveSight minus presence-sensor saving, per screen |
| `screen_map.png` | Screens as arrows coloured by AdaptiveSight saving (0–20 %, 21–35 %, ≥ 36 %), with the zone occupancy of each screen per hour of the day (`python -m adaptivesight_sim.screen_map`) |

Energy is computed in the analysis from the time at each level, so other device powers need no
new runs: see `python -m adaptivesight_sim.analyze --help`.

</details>

## Reference results

The full run set (`scripts/run_all.sh`) should reproduce this table, the `final_table.md` written by
the analysis. It covers all recorded days, with three seeds and a 20 s sleep time. Values are
percentages, with the 95 % intervals in brackets. A screen is busy when its zone is occupied for at
least 50 % of the operating hours. No station-hall screen is busy.

| Site | Screens | Presence sensor: energy saving | Retention | IAB 1 s | AdaptiveSight: energy saving | Retention | IAB 1 s |
|---|---|---|---|---|---|---|---|
| ATC mall | Busy (45) | 16.6 [13.2, 20.4] | 100.0 | 100.0 | 17.0 [13.3, 20.9] | 100.0 | 100.0 |
| ATC mall | Not busy (28) | 43.9 [37.2, 51.0] | 100.0 | 99.7 | 39.1 [34.3, 44.4] | 100.0 | 99.7 |
| ATC mall | All (73) | 27.1 [21.9, 32.3] | 100.0 | 99.9 | 25.5 [21.0, 30.6] | 100.0 | 99.9 |
| Station hall | All (32) | 63.9 [61.1, 66.7] | 100.0 | 99.5 | 53.8 [51.8, 55.7] | 100.0 | 99.5 |
| Both sites | Busy (45) | 16.6 [13.1, 20.2] | 100.0 | 100.0 | 17.0 [12.9, 21.1] | 100.0 | 100.0 |
| Both sites | Not busy (60) | 56.2 [53.3, 59.3] | 100.0 | 99.6 | 48.1 [45.8, 50.4] | 100.0 | 99.6 |
| Both sites | All (105) | 41.1 [37.5, 44.7] | 100.0 | 99.7 [99.6, 99.8] | 36.2 [33.2, 39.2] | 100.0 | 99.7 [99.6, 99.8] |

Retention is rounded to one decimal: 100.0 can be slightly less than 100 %. AdaptiveSight keeps
99.996 % of the looks over all screens. The few it loses start while the panel wakes from OFF.

Energy per screen per day:

| Site | Operating period | Baseline | AdaptiveSight |
|---|---|---|---|
| ATC mall | 11.1 h | 1.39 kWh | 1.03 kWh |
| Station hall | 19 h | 2.37 kWh | 1.10 kWh |

## Method

<details>
<summary>Method, step by step</summary>

Steps 3 to 7 are the same for both paths. Steps 1 and 2 describe the replay path; the simulation path
takes the operating window from `site.json` or the counts, and the walkable area from the floor plan.

1. **Preparation.** Tracks shorter than 5 s are removed. Positions are taken at 1 Hz, the walking
   direction comes from the displacement, and positions are interpolated to 5 Hz frames. The
   operating window is the recorded span, cut to the hours with at least 10 % of the peak arrivals.
2. **Screens.** Candidate screens are placed every 3 m along the boundary of the walkable area,
   which comes from the trajectory density. Each faces the open floor. The viewing zone is 8 m
   and 100°.
3. **Looks.** Each pass through a zone holds one look with probability 0.39. Its length is
   Normal(1.7 s, 0.5 s) and it must fit inside the pass. Its start is Beta(1, 3) of the free
   time, so it is usually near the zone entry. Sources: the AM4DOOH study (Lumen Research with
   JCDecaux) and Ravnik & Solina (2013), *Interacting with Computers* 25(3), 218–228.
4. **Sensor.** Each person is detected in a frame with probability 0.88. A true look reads as gaze
   with probability 0.95. The 10 % of facing, non-looking frames that point most directly at the
   screen read as gaze (the gaze model's bias towards "looking"). There are no false detections.
5. **Policy.** A state machine on a 20 Hz clock. AdaptiveSight goes up after a 4-frame debounce at
   14 fps and a 0.24 s delay (gaze result and panel write), and down after a 3 s grace time and a
   0.06 s write. The presence sensor goes up after 0.2 s and a 0.06 s write. Both wake from OFF on
   the first detection, without the debounce: AdaptiveSight after 0.21 s (pipeline result and
   panel write; 0.23 s in the sensitivity runs), the presence sensor after the 0.06 s write.
6. **Power.** Panel power comes from the measured power curve of the AdaptiveSight lab rig, minus
   24 W of compute: 20 % = 47.6 W, 50 % = 75.4 W, 90 % = 114.3 W, 100 % = 124.8 W, picture off =
   8.8 W. AdaptiveSight adds 24 W while the panel is on and uses 31.9 W in total with the panel
   OFF. The presence sensor adds 1 W at all times.
7. **Statistics.** The unit is the screen-day. Seeds are averaged per screen-day. The 95 %
   intervals come from a two-way bootstrap (1,000 replicates) that resamples days and screens
   independently for each site.

All model constants are in `src/adaptivesight_sim/config.py`.

</details>
