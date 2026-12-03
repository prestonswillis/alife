"""Read-only excitability check for the fixed FitzHugh-Nagumo medium.

No learning and no training. Three checks:

  1. Threshold: point impulses of increasing amplitude at the centre.
     Sub-threshold impulses decay; supra-threshold impulses launch a wave
     whose peak at a probe 10 cells away is roughly the same for every
     amplitude above threshold.
  2. Refractoriness: two identical impulses separated by a delay. The probe
     should see one pulse when the second impulse lands during recovery,
     and two pulses once the centre has recovered.
  3. Rest stability: with no stimulus the rest field should not move.

Usage:  python3 impulse_test.py
"""

import torch

import excitable as ex

SIZE = 64
CENTER = (32, 32)
PROBE = (32, 42)        # 10 cells from the centre
STIM_RADIUS = 3         # 7x7 stimulus patch (smaller patches are lost to diffusion)
STIM_TICKS = 5          # impulse duration in ticks
AMPLITUDES = (0.5, 1.0, 1.5, 2.0, 4.0)
DELAYS = (50, 150, 250, 350, 450, 550)
HORIZON = 500           # ticks to watch a single pulse


def _pulses_at(trace):
    """Count upward crossings of 0 (distinct pulses) in a 1D trace."""
    return int(((trace[1:] > 0) & (trace[:-1] <= 0)).sum())


def _run(stimuli, ticks, size=SIZE):
    """stimuli: list of (start_tick, amplitude). Returns (centre_trace, probe_trace)."""
    u, v = ex.rest_field(size)
    centre, probe = [], []
    for t in range(ticks):
        stim = None
        for start, amp in stimuli:
            if start <= t < start + STIM_TICKS:
                stim = ex.point_stimulus(size, amp, CENTER, radius=STIM_RADIUS)
        u, v = ex.step(u, v, stim)
        centre.append(float(u[CENTER]))
        probe.append(float(u[PROBE]))
    return torch.tensor(centre), torch.tensor(probe)


def threshold_sweep():
    rows = []
    for amp in AMPLITUDES:
        _, probe = _run([(0, amp)], HORIZON)
        fired = _pulses_at(probe) > 0
        peak = float(probe.max())
        peak_tick = int(probe.argmax()) if fired else -1
        rows.append((amp, fired, peak, peak_tick))
    return rows


def refractory_check():
    rows = []
    for delay in DELAYS:
        _, probe = _run([(0, AMPLITUDES[-2]), (delay, AMPLITUDES[-2])], delay + HORIZON + 200)
        rows.append((delay, _pulses_at(probe)))
    return rows


def rest_stability(ticks=200, size=SIZE):
    u, v = ex.rest_field(size)
    u0 = u.clone()
    for _ in range(ticks):
        u, v = ex.step(u, v, None)
    return float((u - u0).abs().max())


def main():
    u_star, _ = ex.rest_state()
    print(f"Rest state: u* = {u_star:.4f}")

    print(f"\nThreshold sweep (radius {STIM_RADIUS}, probe {PROBE[1] - CENTER[1]} cells away):")
    print(f"{'amp':>6} {'fired':>6} {'peak_u':>8} {'peak_tick':>10}")
    for amp, fired, peak, peak_t in threshold_sweep():
        print(f"{amp:6.2f} {str(fired):>6} {peak:8.3f} {peak_t:10d}")

    print(f"\nRefractory check (amp {AMPLITUDES[-2]}, two impulses; probe pulses counted):")
    print(f"{'delay':>6} {'pulses':>7}")
    for delay, n in refractory_check():
        print(f"{delay:6d} {n:7d}")

    drift = rest_stability()
    print(f"\nRest stability: max |du| over 200 ticks with no stimulus = {drift:.2e}")


if __name__ == "__main__":
    main()
