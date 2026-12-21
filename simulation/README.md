# AdaptiveSight simulation

Energy and attention simulation of AdaptiveSight: policy engine, replay engine and example site.

- How to run it, method and reference results: [docs/simulation.md](../docs/simulation.md)
- Citation, licence and acknowledgement: [main README](../README.md)

```
src/adaptivesight_sim/
  datasets.py       download and 1 Hz cache of the two datasets
  scenarios.py      preparation, operating window, screen placement
  config.py         power, policy timing, zone, look and sensor models
  policy.py         the panel state machine
  simulate.py       replay of recorded days, scoring
  analyze.py        final table, sensitivity and figures
  screen_map.py     map of the screens and their occupancy
  site.py, trajectories.py, simulate_site.py, analyze_site.py    simulation path
  make_site.py      makes a site from a recorded dataset, to compare the two paths
scripts/run_all.sh       full run set of the replay path
data/screen_positions/   candidate screens of the reference results
sites/example_hall/      example for the simulation path
```
