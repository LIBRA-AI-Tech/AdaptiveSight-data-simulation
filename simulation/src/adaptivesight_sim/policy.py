"""The panel state machine of the policy engine (frame-exact, with jumps over constant demand)."""
from __future__ import annotations

import numpy as np

from adaptivesight_sim.config import LOW, NO_SIGNAL, PolicyConfig


def run_policy(demand: np.ndarray, cfg: PolicyConfig) -> np.ndarray:
    """Panel level per frame for a demand series (values LOW/MID/HIGH or NO_SIGNAL).

    Brighter: commit once the brighter demand has held rise_s.
    Dimmer:   commit once the dimmer demand has held dim_grace_s.
    No signal for stale_s: commit LOW.
    A committed change reaches the panel delay_s later when brighter, delay_down_s later
    when dimmer (default: the same). Counted in whole frames.
    From OFF (level 0), wake_rise_s / wake_delay_s apply instead of rise_s / delay_s when set.

    Frame-exact, but jumps over stretches of constant demand with nothing
    pending (most of a day), so long days at 20 Hz stay cheap.
    """
    rise_f, dim_f = cfg.frames(cfg.rise_s), cfg.frames(cfg.dim_grace_s)
    delay_f, stale_f = cfg.frames(cfg.delay_s), cfg.frames(cfg.stale_s)
    down_f = cfg.frames(cfg.delay_down_s) if cfg.delay_down_s is not None else delay_f
    wake_rise_f = cfg.frames(cfg.wake_rise_s) if cfg.wake_rise_s is not None else rise_f
    wake_delay_f = cfg.frames(cfg.wake_delay_s) if cfg.wake_delay_s is not None else delay_f

    def rise_of(level):   # (debounce, delay) frames of a rise from a level
        return (wake_rise_f, wake_delay_f) if level == 0 else (rise_f, delay_f)

    demand = np.asarray(demand)
    n = len(demand)
    state = np.empty(n, np.int8)
    # end (exclusive) of the constant-demand run containing each frame
    change = np.flatnonzero(np.diff(demand)) + 1
    bounds = np.concatenate([change, [n]])
    run_end = np.repeat(bounds, np.diff(np.concatenate([[0], bounds])))
    cur, up, down, stale = LOW, 0, 0, 0
    pending: dict[int, int] = {}
    k = 0
    while k < n:
        d = int(demand[k])
        if not pending and d != NO_SIGNAL:
            e = int(run_end[k])
            if d == cur:
                state[k:e] = cur
                up = down = stale = 0
                k = e
                continue
            rf, df = rise_of(cur)
            need = (rf - up) if d > cur else (dim_f - down)
            if k + need - 1 < e:          # commit inside this run
                kc = k + need - 1
                state[k:kc + 1] = cur
                pending[kc + (df if d > cur else down_f)] = d
                up = down = stale = 0
                k = kc + 1
                continue
            state[k:e] = cur                # run ends before a commit
            if d > cur:
                up, down = up + (e - k), 0
            else:
                up, down = 0, down + (e - k)
            stale = 0
            k = e
            continue
        # frame-by-frame while a command is pending, or without signal
        if k in pending:
            cur = pending.pop(k)
        state[k] = cur
        if d == NO_SIGNAL:
            stale += 1
            if stale == stale_f and cur != LOW:
                pending[k + down_f] = LOW
            k += 1
            continue
        stale = 0
        if d > cur:
            up, down = up + 1, 0
        elif d < cur:
            up, down = 0, down + 1
        else:
            up = down = 0
        rf, df = rise_of(cur)
        if up >= rf or down >= dim_f:
            pending[k + (df if d > cur else down_f)] = d
            up = down = 0
        k += 1
    return state
