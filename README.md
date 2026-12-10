# python-rocket

A 3DOF (point-mass) rocket flight model in Python, with a Monte Carlo of the
impact point.

One flight has three phases: ramp, burn, coast. Drag uses an exponential
atmosphere and a constant wind. In flight the rocket points into the airflow,
so it turns into the wind.

Still in development, see [Planned](#planned).

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
source .venv/bin/activate
```

## Run

```bash
python rocket.py
```

Flies `MOCK_ROCKET` (30 kg student rocket, about 3 km apogee), prints a summary
and plots the 3D trajectory.

```bash
python monte_carlo.py
```

Flies 1000 rockets with scattered inputs. Prints the impact mean, standard
deviation and ellipse axes, and checks whether the impact and apogee clouds are
Gaussian. Ranks the inputs by their correlation with the impact point and the
apogee altitude. Plots both clouds with their 95% confidence ellipses.

## Files

- `rocket.py`: the flight model. `simulate(params)` flies one rocket and returns the results.
- `monte_carlo.py`: scatters the inputs, calls `simulate` many times, computes the statistics.
- `requirements.txt`: dependencies.

## Planned

- Wind that changes with altitude.
- Realistic input uncertainties (the current sigmas are placeholders).
- Probability of landing outside a safe zone.
- Convergence of the statistics with the number of runs.
- Tests and CI.
