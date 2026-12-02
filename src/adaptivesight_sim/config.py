"""Model constants: panel power, policy timing, viewing zone, look and sensor models.

Sources (see README, "Method"):
  * panel power: lab-rig power curve (ELIAS AdaptiveSight D2.1 Part 2), minus 24 W of compute;
  * AdaptiveSight rig with the panel OFF: measured 31.9 W;
  * policy timing: policy engine v1.0 (D2.1 Part 3), updated to v1.1;
  * looks: AM4DOOH (Lumen Research / JCDecaux) and Ravnik & Solina (2013);
  * sensor errors: measured detector recall and gaze false-positive / false-negative rates.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# --- time base ---------------------------------------------------------------------------
HZ = 5.0                 # attention frames (detections) per second
CTRL_HZ = 20.0           # policy clock: 50 ms steps, so a 60 ms write can be represented
UP = int(CTRL_HZ / HZ)   # control steps per attention frame

# --- power ---------------------------------------------------------------------------------
COMPUTE_W = 24.0                 # AdaptiveSight compute (Jetson + Pi) while the panel is on
OFF_W = 8.8                      # panel with the picture off
ADAPTIVE_OFF_RIG_W = 31.9        # whole AdaptiveSight rig with the panel OFF (measured)
PRESENCE_DEVICE_W = 1.0          # ideal presence sensor and its controller, always on
_RIG = ([0, 20, 50, 90, 100], [45.6, 71.6, 99.4, 138.3, 148.8])  # brightness %, rig W


def panel_watts(pct: float) -> float:
    """Panel-only power at a brightness, from the rig curve minus the compute."""
    return float(np.interp(pct, *_RIG)) - COMPUTE_W


BASE_W = panel_watts(100)        # baseline: panel at 100 %, no device

# --- policy ----------------------------------------------------------------------------------
SLEEP_S = 20.0                   # OFF once nobody has been detected for this long

# Attention levels of the policy engine. Note: simulate.py shifts them up by one and feeds
# run_policy ordinal panel levels 0 = OFF, 1 = LOW, 2 = MID, 3 = HIGH. Inside run_policy the
# value 0 (named LOW here) therefore means OFF. Its no-signal path, which commits LOW, is never
# taken in this repository, because simulate.py never emits NO_SIGNAL.
LOW, MID, HIGH = 0, 1, 2
NO_SIGNAL = -1  # frame without a fresh inference result


@dataclass(frozen=True)
class PolicyConfig:
    hz: float = CTRL_HZ
    rise_s: float = 0.2        # a brighter level must persist this long (rise debounce)
    dim_grace_s: float = 3.0   # a dimmer level must persist this long (dim grace)
    delay_s: float = 0.06      # command -> panel change when going up
    delay_down_s: float | None = None  # ... when going down; None = same as delay_s
    stale_s: float = 2.0       # no fresh signal for this long -> LOW
    # wake from OFF; None = the same as rise_s / delay_s
    wake_rise_s: float | None = None
    wake_delay_s: float | None = None

    def frames(self, seconds: float) -> int:
        return max(1, round(seconds * self.hz))


# Both strategies wake from OFF on a single detection, without the rise debounce.
# Ideal presence sensor: no inference, only the panel write (50-60 ms).
PRESENCE_POLICY = PolicyConfig(delay_s=0.06, wake_rise_s=0.0)
# AdaptiveSight: 4-frame debounce at 14 fps (the first gaze result is inside the delay, plus
# 3 frames); going up waits for the gaze result (~180 ms) and the write; going down only for
# the write. The 0.4 s delay is the upper bound used in the sensitivity analysis.
ADAPTIVE_DELAY_S = 0.24
# The wake from OFF waits for one pipeline result (~180 ms) and the write: 0.21 s with the median
# write (33 ms), 0.23 s with a 50 ms write (sensitivity analysis). The 20 Hz clock rounds these to
# 0.20 s and 0.25 s.
ADAPTIVE_WAKE_DELAY_S = 0.21
ADAPTIVE_POLICY = PolicyConfig(rise_s=3 / 14, delay_s=ADAPTIVE_DELAY_S, delay_down_s=0.06,
                               wake_rise_s=0.0, wake_delay_s=ADAPTIVE_WAKE_DELAY_S)

# --- viewing zone ------------------------------------------------------------------------------


@dataclass(frozen=True)
class ZoneConfig:
    range_m: float = 8.0           # impression and detection zone radius
    half_angle_deg: float = 50.0   # 100 deg screen field of view
    facing_half_deg: float = 90.0  # walking direction within this of the screen bearing -> face visible


# --- looks and sensor ----------------------------------------------------------------------------


@dataclass(frozen=True)
class LookModel:
    """True looking. Each pass of a person through a screen's zone (a new pass after
    VISIT_GAP_S outside the zone) contains one look with probability p_look. The look
    length is Normal(look_mean_s, look_sd_s), at least one frame, and must fit inside the
    pass. Its start is Beta(1, start_bias) of the free span (biased towards zone entry)."""
    p_look: float = 0.39
    look_mean_s: float = 1.7
    look_sd_s: float = 0.5
    start_bias: float = 3.0


@dataclass(frozen=True)
class SensorModel:
    """Detector and gaze errors, drawn per person per 5 Hz frame. No false detections.
    Gaze false positives are a bias towards "looking": the gaze_fp share of facing,
    non-looking frames that point most directly at the screen read as gaze."""
    recall: float = 0.88
    gaze_fp: float = 0.10
    gaze_fn: float = 0.05


VISIT_GAP_S = 1.0

# --- impressions -------------------------------------------------------------------------------
MIN_LOOK_S = 0.2       # shorter looks are not impressions
RETAIN_MIN_LOOK_S = 1.0  # attention retention: a look of at least 1 s ...
RETAIN_MIN_LIT_S = 0.5   # ... with the panel on for at least 0.5 s of it
IAB_MIN_S = 1.0        # IAB/MRC minimum exposure (IAB DOOH Measurement Guide, 2025, p. 14)
