# Benchmark protocol

## Mapping accuracy

How well is a gaze estimate turned into a point on the screen?

![Protocol: stand, look at 16 targets, fit the mapping, score](figures/protocol.png)

**Score.** Mapping error = √(σ_param² + σ_prop²), as a root mean square over the calibrated area,
divided by the screen diagonal.

- σ_param: uncertainty of the fitted map, from the finite calibration session.
- σ_prop: frame-to-frame noise of the gaze estimate, carried to the screen by the map.

**Admission.** A session counts only if the fitted map beats using no map, and its spread under
bootstrap resampling stays within the set limit.

**Not in the score:** the gaze model's bias. Report it separately.

## The other measurements

| Measure | Rule |
|---|---|
| Latency | From the gaze result to the completed brightness write; 100 changes; report the median and 95th percentile |
| Speed | Loop still frames with 1 to 5 people through the full pipeline; three 60 s runs each, after a 10 s warm-up; 1000 ÷ median time per frame (ms) |
| Energy saving | Energy against a screen always at 100 %, per screen and day |
| Looks kept | Share of looks of at least 1 s with the panel on for at least 1 s (IAB rule) |

Energy and looks can be repeated with the code: [simulation.md](simulation.md).
