# System card

> **Draft 0.1, under review.** The bias test below is a protocol, without a result.

| | |
|---|---|
| System | AdaptiveSight: sets the brightness of a digital sign from whether anyone is looking |
| Provider | LIBRA AI Technologies P.C., Greece |
| Maturity | Lab prototype (TRL 5) |

## Use

| Meant for | Not to be used to |
|---|---|
| Saving energy on signs in shops, malls and stations | Identify people, or recognise them again |
| Counting looks as a total, for operators and advertisers | Sort people by any personal trait |
| | Choose content for a particular person |
| | Store or send images, face crops or individual gaze |
| | Run without a visible notice to the public |

Each installation needs a calibration, a notice at the screen and a data protection impact assessment.

## Data

![Data flow](figures/architecture.png)

- In operation, frames, faces and gaze stay in the edge device's memory and are not stored.
- The brightness decision sees one attention state per frame. It does not see who is there.
- The operator can override the brightness at any time.

Models behind the brightness decision (none is included in this repository):

| Model | Source |
|---|---|
| Person detector | NVIDIA PeopleNet, pretrained |
| Face detector and landmarks | InsightFace `det_500m` and `2d106det`, pretrained |
| Gaze estimator | LIBRA; recordings of 30 consenting participants |

**Licence limit:** the InsightFace code is MIT, but its pretrained models are for
[non-commercial research only](https://github.com/deepinsight/insightface#license). Commercial
use needs a licence from InsightFace or other models.

## Performance and limits

Measured results: [results.md](results.md). In a test with 30 participants, the gaze-on-screen decision
missed 7.5 % of looks and saw 18.8 % that were not there.

- Accuracy falls beyond about 4 m, and with glasses, backlight, low light or masks.
- A false look brightens the screen as a real one does.

## Bias test (protocol)

Question: does the system miss looks more often for some groups of people?

| Step | |
|---|---|
| People | Consenting participants, in self-reported groups; skin tone on the Monk scale. Labels used only for the test |
| Conditions | Looking at and away from the screen; set distances and angles; with and without glasses; at least two lighting conditions |
| Measure | Missed looks and false looks per group, with 95 % confidence intervals; time in each attention state |
| Pass | No group differs from the overall rate by more than 5 percentage points |
| Status | Protocol only; no result |
