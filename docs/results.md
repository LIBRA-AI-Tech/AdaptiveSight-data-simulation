# Results

| | Target | Result | How |
|---|---|---|---|
| Mapping error, share of screen diagonal | < 5 % | **3.60 %** | Lab, 65″ 4K panel, 2–4 m |
| Gaze result to brightness change | < 100 ms | **54 ms** (95th percentile) | Lab, 100 changes |
| Energy saving | 30–50 % | **36.2 %** [33.2, 39.2] | Simulation |
| Looks of at least 1 s kept lit | 100 % | **99.7 %** [99.6, 99.8] | Simulation |
| Gaze estimation speed on the Jetson | > 20 FPS | **42 to 23 FPS** for 1 to 4 faces | Lab; 19 FPS with 5 people |

Brackets: 95 % confidence intervals.

## Energy saving

![Energy saving per site](figures/saving.png)

Quiet places save most. The prototype's own 24 W is why a simple, ideal presence sensor saves more overall;
a 10 W device would turn that around.

![Device power at which AdaptiveSight ties the presence sensor](figures/breakeven_power.png)

*Each point is a screen. AdaptiveSight wins where its device draws less than the point.*

## Where and when

![Shopping mall: screens coloured by energy saving](figures/screen_map.png)

![Occupancy and saving per hour](figures/hourly_profiles.png)

*Bands: 10th to 90th percentile of days. Dashed line: 30 % target.*

## Limits

- Energy and looks are simulated: two indoor sites, no seasons, looks drawn from published rates.
- The mapping error does not include the gaze model's own error. It comes from one person in six sessions.
- Lab prototype on consumer TVs; not tested in a live public space.

Full tables: [simulation.md](simulation.md#reference-results).
