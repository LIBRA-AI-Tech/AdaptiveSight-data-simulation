# AdaptiveSight D3.2 — footfall replay simulation

This repository reproduces the Monte Carlo simulation results of the ELIAS AdaptiveSight
deliverable **D3.2**. It downloads two public pedestrian-trajectory datasets, replays the recorded
days in front of candidate screen positions, and compares three ways of driving a digital
signage panel:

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
partial tracking problems. It is kept, so that the results match D3.2.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .            # numpy, pandas, pyarrow, matplotlib
pip install -e .[py7zr]     # only if the 7z command is not available
```

Python 3.10 or later.

## Run

```bash
# 1. download and cache the data (about 1 h, mostly the ATC download and extraction)
python -m adaptivesight_sim.datasets all

# 2. quick test: one day of each weekday at the station hall (a few minutes)
python -m adaptivesight_sim.simulate --scenario czech_hb --days-per-type 1 --out results/test

# 3. the full D3.2 set: 34 runs, then the analysis
scripts/run_all.sh 8        # 8 parallel jobs; an ATC run needs about 7 GB of memory
```

`scripts/run_all.sh` runs, for each site:

- the base case with three seeds (7, 8, 9);
- the one-at-a-time sensitivity runs (seed 7);
- then `python -m adaptivesight_sim.analyze`.

The candidate screens in `data/screen_positions/` are the ones used in D3.2. To place them again
from the trajectories, run `python -m adaptivesight_sim.simulate --scenario <site> --place-only`.

## Outputs

`results/runs/` holds one set of files per run:

| File | Content |
|---|---|
| `<tag>.csv` | One row per screen-day: share of time at each level and kept looks, per strategy |
| `<tag>_hourly.csv` | Time at each level per hour of the day |
| `<tag>.json` | Manifest: arguments, git hash, screen-file hash, model constants |

`results/figures/` holds the analysis:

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

## Method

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

## Repository layout

```
src/adaptivesight_sim/
  datasets.py    download, extraction and 1 Hz cache of the two datasets
  scenarios.py   common preparation, operating window, screen placement
  config.py      power, policy timing, zone, look and sensor models
  policy.py      the panel state machine
  simulate.py    replay of the days, scoring of the strategies
  analyze.py     final table, sensitivity and figures
scripts/run_all.sh
data/screen_positions/   candidate screens used in D3.2
```

## Citation

If you use this code, cite it with the metadata in `CITATION.cff`, and cite the two datasets
above.

## Licence

The code is released under the MIT licence (see `LICENSE`). The datasets keep their own licences.

## Acknowledgement

This work is part of the AdaptiveSight project, funded through the 2nd Open Call of the ELIAS
(European Lighthouse of AI for Sustainability) cascade-funding programme. ELIAS has received
funding from the European Union's Horizon Europe research and innovation programme under
grant agreement No 101120237.

Funded by the European Union. Views and opinions expressed are however those of the author(s)
only and do not necessarily reflect those of the European Union. Neither the European Union nor
the granting authority can be held responsible for them.
