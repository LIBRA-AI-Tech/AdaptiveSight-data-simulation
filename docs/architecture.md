# Architecture

![System architecture](figures/architecture.png)

Frames are processed in memory on the edge device and discarded. Only brightness commands and
aggregate counts leave it.

## From attention to brightness

| State | Seen by the camera | Brightness |
|---|---|---|
| HIGH | Someone's gaze is on the screen | 90 % |
| MID | A face, but no gaze on the screen | 50 % |
| LOW | A person, but no face | 20 % |
| OFF | Nobody for 20 s | Picture off |

![Policy: the panel rises with attention and dims after a delay](figures/policy.png)

*Not to scale.* The panel brightens within a fraction of a second and dims only after 3 s, so a short glance away does not make
it flicker. The operator can hold any brightness by hand; that overrides the policy.

The policy is in [`policy.py`](../simulation/src/adaptivesight_sim/policy.py), its timing in
[`config.py`](../simulation/src/adaptivesight_sim/config.py).
