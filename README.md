# AdaptiveSight

A digital sign that dims when nobody is looking.

![A camera feeds an edge device, which sets the brightness of the screen](docs/figures/architecture.png)

In simulation, on 48 recorded days and 105 screen positions, it **saves 36 % of the energy** of an
always-bright screen and keeps the screen lit for **99.7 % of looks** of at least 1 s.

![Energy saving per site](docs/figures/saving.png)

| | |
|---|---|
| [Architecture](docs/architecture.md) | How it works |
| [Results](docs/results.md) | What was measured, and the limits |
| [Benchmark protocol](docs/benchmark-protocol.md) | How to repeat the measurements |
| [System card](docs/system-card.md) | Intended use, risks, bias test (draft) |
| [Simulation](docs/simulation.md) | Run the code in [`simulation/`](simulation/) |

## Try it

```bash
cd simulation
pip install -e .[sim]
python -m adaptivesight_sim.simulate_site --site sites/example_hall   # about a minute
python -m adaptivesight_sim.analyze_site --site sites/example_hall
```

**Included:** the policy engine and the simulation. **Not included:** the gaze model and the edge
pipeline built around it, which belong to LIBRA AI Technologies.

## Citation

If you use this code, cite it with the metadata in `CITATION.cff`, and cite the two datasets:

- **ATC**: Brščić, D., Kanda, T., Ikeda, T., & Miyashita, T. (2013). Person tracking in large public
  spaces using 3-D range sensors. *IEEE Transactions on Human-Machine Systems*, 43(6), 522–534.
  [doi:10.1109/THMS.2013.2283945](https://doi.org/10.1109/THMS.2013.2283945)
- **Station hall**: Apeltauer, T., Uhlik, O., Apeltauer, J., & Juřík, V. (2024). Spatiotemporal
  trajectories of pedestrian mobility at the train station. *Scientific Data*, 11.
  [doi:10.1038/s41597-024-04071-9](https://doi.org/10.1038/s41597-024-04071-9)

If you use the simulation path, also cite the pedestrian model that made the trajectories:

- **JuPedSim** (default): JuPedSim Development Core Team, *JuPedSim*.
  [doi:10.5281/zenodo.1293771](https://doi.org/10.5281/zenodo.1293771) ·
  [jupedsim.org](https://www.jupedsim.org)
- **physped** (optional): Pouw, C. A. S., van der Vleuten, G., Corbetta, A., & Toschi, F. (2024).
  *Data-driven physics-based modeling of pedestrian dynamics*.
  [Software, doi:10.5281/zenodo.13362270](https://doi.org/10.5281/zenodo.13362270) ·
  [paper, Physical Review E 110, 064102](https://doi.org/10.1103/PhysRevE.110.064102) ·
  [code](https://github.com/c-pouw/physics-based-pedestrian-modeling)

## Licence

The code is released under the MIT licence (see `LICENSE`). The documents in `docs/` are licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The datasets keep their own licences.
JuPedSim (LGPL-3.0-or-later) and physped (BSD-3-Clause) are separate packages under their own licences;
neither is included in this repository.

## Acknowledgement

This work is part of the AdaptiveSight project, funded through the 2nd Open Call of the ELIAS
(European Lighthouse of AI for Sustainability) cascade-funding programme. ELIAS has received
funding from the European Union's Horizon Europe research and innovation programme under
grant agreement No 101120237.

Funded by the European Union. Views and opinions expressed are however those of the author(s)
only and do not necessarily reflect those of the European Union. Neither the European Union nor
the granting authority can be held responsible for them.
