# vehicle-state-fusion

**Estimating a car's position, heading, velocity, sideslip and sensor errors by fusing IMU,
GNSS and wheel speed with an Extended and an Unscented Kalman Filter, on real KITTI drives.**

[![CI](https://github.com/BetoBraga/vehicle-state-fusion/actions/workflows/ci.yml/badge.svg)](https://github.com/BetoBraga/vehicle-state-fusion/actions/workflows/ci.yml)

Every car on a grid runs a state estimator. The sideslip angle that a vehicle-dynamics
engineer plots, the speed that feeds the traction controller and the position that lines up
laps in telemetry software are not measured directly. They are *inferred* by fusing noisy,
biased, asynchronous sensors. This repository builds that estimator from first principles:

* a 9-state planar kinematic model driven by a 3-axis IMU, with GNSS (position + Doppler
  velocity) and wheel-speed corrections, that also learns the gyro bias, both accelerometer
  biases and the tyre rolling-radius (wheel scale) error online;
* an **EKF** with exact Jacobians and a Joseph-form update, an **UKF** with scaled sigma points
  and a circular mean for heading, and a **Rauch-Tung-Striebel smoother** for post-session
  analysis;
* a **consistency analysis** (NEES / NIS against chi-square bounds over 50 Monte Carlo runs),
  which is how you check that a filter's *claimed* uncertainty matches its *actual* error,
  and a documented tuning process driven by it;
* robustness studies: a 30 s GNSS outage, a second drive with the same tuning, and initial
  heading errors up to 170 deg.

![Trajectory](docs/figures/trajectory.png)

## Headline results

Drive 0033 (166 s, 1.7 km), 50 Monte Carlo realisations of the sensor errors:

| | GNSS alone | EKF | UKF | EKF + RTS smoother |
|---|---|---|---|---|
| Horizontal position RMSE | 2.12 m | **0.46 m** | 0.46 m | **0.31 m** |
| Heading RMSE | n/a | 0.72 deg | 0.73 deg | 0.64 deg |
| Sideslip RMSE (v > 3 m/s) | n/a | 0.75 deg | 0.75 deg | 0.66 deg |
| Gyro bias RMSE (true spread 0.29 deg/s) | | 0.027 deg/s | 0.028 deg/s | 0.009 deg/s |
| Wheel scale RMSE (true spread 2 %) | | 0.06 % | 0.06 % | 0.03 % |
| Average NEES (ideal 9) | | 6.9 | 6.7 | 9.0 |
| Cost per IMU step, pure NumPy | | 79 µs | 95 µs | +1 µs |

* **Fusion cuts the position error by 4.6x** compared with the raw 5 Hz GNSS, and the filters
  recover every sensor error they were not told about: the gyro bias to a tenth of its
  initial spread, the wheel-speed scale to 0.06 %.
* **The filter's uncertainty can be trusted.** With a process noise built only from the IMU
  datasheet, the average NEES is **137** (the filter is 15x overconfident). Adding model-error
  terms, tuned with the NEES itself, brings it to 6.9, on the conservative side of the
  [7.9, 10.2] band. The GNSS NIS averages 3.75 against an ideal 4.
* **On this data EKF and UKF are indistinguishable** (within 1 % on position, heading,
  velocity and sideslip), and the
  UKF costs 20 % more. The difference only appears with large initial uncertainty, and it is
  not one-sided: see the [heading study](#ekf-vs-ukf-under-large-initial-heading-error).
* **A 30 s GNSS outage** (300 m of driving on IMU + wheel speed alone) ends with a median
  2.2 m error (90th percentile 3.7 m). The smoother, using the fixes after
  the outage, brings that point back to 0.34 m.
* **The tuning transfers**: on a second drive with stops (0027), unchanged, position RMSE is
  0.41 m and ANEES 5.2.

## The data, and how the experiment is set up

[KITTI raw](https://www.cvlibs.net/datasets/kitti/raw_data.php) cars carry an OXTS RT3003: a
dual-antenna RTK GNSS receiver tightly coupled with a tactical-grade IMU, logged at 100 Hz.
Its fused solution (about 2 cm position, 0.1 deg heading) is the **ground truth**. The
filters never see it. They receive the OXTS body-frame yaw rate and horizontal specific
forces, corrupted with a consumer-grade error model, plus simulated GNSS and wheel-speed
readings:

| Sensor | Rate | Error model (1 sigma) |
|---|---|---|
| Yaw-rate gyro | 100 Hz | 0.004 rad/s white noise, bias drawn from N(0, 0.3 deg/s), random walk 2e-5 rad/s/sqrt(s) |
| Accelerometers (x, y) | 100 Hz | 0.05 m/s² white noise, bias from N(0, 0.1 m/s²), random walk 2e-4 m/s²/sqrt(s) |
| Wheel speed | 50 Hz | speed x scale factor drawn from N(1, 0.02), plus 0.05 m/s noise |
| GNSS | 5 Hz | 1.5 m per axis on position, 0.1 m/s on Doppler velocity, optional outages |

Because the sensor errors are simulated on top of a real trajectory, the true biases and
scale factor are known at every sample. That is what allows a **full 9-state NEES**, which is
impossible with sensor data alone. The real-world part is the motion and the model mismatch:
road grade, roll, suspension and the OXTS channels' own noise are all in the data, and the
filters have to cope with them.

One detail that matters: the OXTS `vf`/`vl` channels are not used as the velocity truth.
`vl` disagrees with the navigation velocity rotated into the heading frame by about 0.25 m/s,
and it is three times less consistent with the lateral accelerometer
([`scripts/check_kinematics.py`](scripts/check_kinematics.py)):

```
$ python scripts/check_kinematics.py
rotated nav velocity   lateral residual (0.5 s avg) std 0.048  longitudinal 0.023 m/s^2
OXTS vf / vl           lateral residual (0.5 s avg) std 0.143  longitudinal 0.044 m/s^2
```

Using `vf`/`vl` first produced a 0.9 m biased position estimate with a NEES of 20. Chasing that
down to a data definition, not a filter bug, is the kind of check that the consistency
analysis forces on you.

## Model

### State and inputs

```math
\mathbf{x} = \begin{bmatrix} p_E & p_N & \psi & v_x & v_y & b_g & b_{ax} & b_{ay} & s_w \end{bmatrix}^\top,
\qquad
\mathbf{u} = \begin{bmatrix} \omega_m & a_{xm} & a_{ym} \end{bmatrix}^\top
```

$`p_E, p_N`$ is the position in a local East-North-Up frame (exact WGS84 to ENU conversion),
$`\psi`$ the heading (0 = East, counter-clockwise), $`v_x, v_y`$ the body-frame forward and left
velocity, $`b_g, b_{ax}, b_{ay}`$ the IMU biases and $`s_w`$ the wheel-speed scale factor. The
**sideslip angle** is $`\beta = \operatorname{atan2}(v_y, v_x)`$.

### Process model

The IMU is treated as a control input. An accelerometer measures specific force in the
rotating body frame, so the body-frame velocity derivative carries the transport term
$`\boldsymbol{\omega} \times \mathbf{v}`$. With $`\omega = \omega_m - b_g`$:

```math
\begin{aligned}
\dot p_E &= v_x\cos\psi - v_y\sin\psi \\
\dot p_N &= v_x\sin\psi + v_y\cos\psi \\
\dot\psi &= \omega \\
\dot v_x &= (a_{xm} - b_{ax}) + \omega\, v_y \\
\dot v_y &= (a_{ym} - b_{ay}) - \omega\, v_x \\
\dot b_g &= w_g, \quad \dot b_{ax} = w_{a}, \quad \dot b_{ay} = w_{a}, \quad \dot s_w = w_s
\end{aligned}
```

The biases and scale factor are random walks. Discretisation is a midpoint (RK2) step with
zero-order hold on the IMU sample, at the IMU rate (about 100 Hz, with jitter handled through
the real $`\Delta t`$).

### Jacobians

Writing the continuous dynamics as $`\dot{\mathbf x} = f(\mathbf x, \mathbf u)`$, the non-zero
entries of $`A = \partial f / \partial \mathbf x`$ are

```math
\begin{aligned}
\frac{\partial \dot p_E}{\partial(\psi, v_x, v_y)} &= (-v_x\sin\psi - v_y\cos\psi,\ \cos\psi,\ -\sin\psi) \\
\frac{\partial \dot p_N}{\partial(\psi, v_x, v_y)} &= (v_x\cos\psi - v_y\sin\psi,\ \sin\psi,\ \cos\psi) \\
\frac{\partial \dot\psi}{\partial b_g} &= -1 \\
\frac{\partial \dot v_x}{\partial(v_y, b_g, b_{ax})} &= (\omega,\ -v_y,\ -1) \\
\frac{\partial \dot v_y}{\partial(v_x, b_g, b_{ay})} &= (-\omega,\ v_x,\ -1)
\end{aligned}
```

and $`B = \partial f / \partial \mathbf u`$ has $`\partial\dot\psi/\partial\omega_m = 1`$,
$`\partial\dot v_x/\partial(\omega_m, a_{xm}) = (v_y, 1)`$ and
$`\partial\dot v_y/\partial(\omega_m, a_{ym}) = (-v_x, 1)`$.
For the RK2 step $`\mathbf x_{k+1} = \mathbf x_k + \Delta t\, f(\mathbf x_m)`$ with
$`\mathbf x_m = \mathbf x_k + \tfrac{\Delta t}{2} f(\mathbf x_k)`$, the chain rule gives the exact
discrete Jacobian

```math
F_k = I + \Delta t\, A(\mathbf x_m)\left(I + \tfrac{\Delta t}{2} A(\mathbf x_k)\right),
```

which the tests check against central finite differences to $`10^{-7}`$.

### Process noise

IMU white noise enters through $`B`$; model error and the random walks enter directly:

```math
Q_k = \left( B\, S_u\, B^\top + \operatorname{diag}(q_p, q_p, q_\psi, q_{vx}, q_{vy}, q_{bg}, q_{ba}, q_{ba}, q_s) \right) \Delta t ,
```

where $`S_u`$ is the IMU power spectral density (per-sample variance divided by the sample rate,
so the discretisation stays correct if $`\Delta t`$ jitters). The $`q_p, q_\psi, q_{vx}, q_{vy}`$
**model-error terms** are what the consistency analysis below is about.

### Observation models

GNSS gives ENU position and Doppler velocity; the wheel encoder gives a scaled longitudinal
speed:

```math
h_{\text{GNSS}}(\mathbf x) = \begin{bmatrix} p_E \\ p_N \\ v_x\cos\psi - v_y\sin\psi \\ v_x\sin\psi + v_y\cos\psi \end{bmatrix},
\qquad
h_{\text{wheel}}(\mathbf x) = s_w\, v_x
```

**Observability, informally.** GNSS velocity alone only gives the *course over ground*
$`\psi + \beta`$, not $`\psi`$ and $`\beta`$ separately. They are pulled apart by the IMU: a wrong
split predicts a lateral acceleration $`\dot v_y + \omega v_x`$ that the accelerometer
contradicts. The gyro bias becomes observable through the heading drift between GNSS updates,
the accelerometer biases through the velocity drift, and $`s_w`$ because GNSS fixes $`v_x`$ while
the wheel measures $`s_w v_x`$. When the car stops, heading becomes unobservable, so the
filters initialise on the first GNSS fix faster than 2 m/s.

## Filters

**EKF.** Predict: $`\hat{\mathbf x}^- = f_d(\hat{\mathbf x}, \mathbf u)`$,
$`P^- = F P F^\top + Q`$. Update with innovation
$`\boldsymbol\nu = \mathbf z - h(\hat{\mathbf x}^-)`$, $`S = H P^- H^\top + R`$,
$`K = P^- H^\top S^{-1}`$, and the **Joseph form**
$`P = (I - KH) P^- (I - KH)^\top + K R K^\top`$, which stays symmetric positive definite under
round-off, unlike $`(I - KH)P^-`$.

**UKF.** Van der Merwe scaled sigma points ($`2n+1 = 19`$, $`\alpha = 0.5`$, $`\beta = 2`$,
$`\kappa = 0`$) pushed through the same vectorised $`f_d`$ and $`h`$. Heading needs care: the mean
of the sigma points uses a weighted **circular mean**
$`\bar\psi = \operatorname{atan2}(\sum w_i \sin\psi_i, \sum w_i \cos\psi_i)`$, and every
deviation is wrapped to $`[-\pi, \pi)`$. Without this, two sigma points at $`\pm 179°`$ average to
$`0°`$.

**RTS smoother.** For offline analysis (the post-session case), a backward pass over the EKF
uses every measurement, past and future:
$`C_k = P_k F_{k+1}^\top (P^-_{k+1})^{-1}`$,
$`\hat{\mathbf x}^s_k = \hat{\mathbf x}_k + C_k(\hat{\mathbf x}^s_{k+1} - \hat{\mathbf x}^-_{k+1})`$,
$`P^s_k = P_k + C_k (P^s_{k+1} - P^-_{k+1}) C_k^\top`$.

## Consistency: does the filter know how wrong it is?

Accuracy is not enough. A filter whose covariance is too small will reject good measurements,
and a downstream controller or strategist cannot trust its error bars. The standard test
(Bar-Shalom, Li, Kirubarajan, *Estimation with Applications to Tracking and Navigation*,
ch. 5) is:

* **NEES** $`\epsilon_k = \tilde{\mathbf x}_k^\top P_k^{-1} \tilde{\mathbf x}_k`$ with
  $`\tilde{\mathbf x}_k = \mathbf x_k - \hat{\mathbf x}_k`$. If the filter is consistent,
  $`\epsilon_k \sim \chi^2_n`$, so its average over $`N`$ Monte Carlo runs must fall inside
  $`[\chi^2_{nN}(0.025),\ \chi^2_{nN}(0.975)]/N`$. For $`n = 9`$ and $`N = 50`$ that is
  [7.86, 10.21].
* **NIS** $`\boldsymbol\nu^\top S^{-1} \boldsymbol\nu \sim \chi^2_m`$, which needs no ground
  truth and is the check you can run on a real car.

![NEES](docs/figures/nees.png)

The right panel is what you get by building $`Q`$ from the IMU datasheet alone: an ANEES of 137,
so the filter believes it is about 15 times more accurate than it is. Its position is also
worse (0.67 m vs 0.46 m), because an overconfident filter under-weights GNSS. The left panel
adds the four model-error densities ($`q_p = 0.2`$ m/sqrt(s), $`q_\psi = 0.003`$ rad/sqrt(s),
$`q_{vx} = 0.03`$, $`q_{vy} = 0.1`$ m/s/sqrt(s)), chosen by looking at the per-state NEES:

| filter / tuning | `p_E` | `p_N` | `psi` | `v_x` | `v_y` | `b_g` | `b_ax` | `b_ay` | `s_w` |
|---|---|---|---|---|---|---|---|---|---|
| EKF, tuned | 0.71 | 0.83 | 1.69 | 0.68 | 1.11 | 0.21 | 0.80 | 0.05 | 1.24 |
| UKF, tuned | 0.71 | 0.83 | 1.69 | 0.66 | 1.12 | 0.21 | 0.74 | 0.05 | 1.09 |
| EKF, naive Q | 7.01 | 15.78 | 34.47 | 4.73 | 23.95 | 2.57 | 6.98 | 3.94 | 2.47 |

Reading this table is the actual tuning work. With naive $`Q`$, heading (34) and lateral
velocity (24) are the most overconfident states, which points at the lateral dynamics and
road grade that a planar model cannot represent. After tuning, most states sit near 1, the
heading stays mildly overconfident (1.7) and two bias states are conservative (gyro 0.21,
lateral accelerometer 0.05). The spikes above the band line up with the
sharpest corners of the lap, where the kinematic model is most wrong: a time-varying $`Q`$
(scheduled on lateral acceleration) is the obvious next step. The smoother's average of 9.0
looks perfect but is not: its heading NEES is 3.8, so the backward pass amplifies the
filter's heading under-modelling. A single aggregate number can hide this; the per-state view
cannot.

The innovation test needs no ground truth, so it is the one you could run on a real car:

![NIS](docs/figures/nis.png)

Both histograms follow their chi-square densities (mean 3.75 for GNSS with 4 degrees of
freedom, 0.96 for the wheel with 1).

Error envelopes for one realisation, against the filter's own 3 sigma:

![Errors](docs/figures/errors_ekf.png)

## Robustness

### GNSS outage

GNSS is removed for 30 s in the middle of the lap (300 m of driving), as in a tunnel or a pit
lane. The filter dead-reckons on the IMU and wheel speed, with the biases and scale factor it
learnt beforehand.

![Outage](docs/figures/outage.png)

At the end of the outage the median error is 2.2 m (90th percentile 3.7 m).
The filter's own 2 sigma is about 8 m: during long outages it is conservative, because the
position model-error term that keeps it honest with GNSS keeps growing without it. The
first fix after the outage snaps the estimate back. The RTS smoother, which sees fixes on
both sides, keeps the error below 1.4 m throughout and ends at 0.34 m; this is
what a post-session tool would show an engineer.

### Second drive, same tuning

Drive 0027 (116 s, 0.7 km, including stops at junctions) was never used for tuning. With
exactly the same noise parameters the EKF reaches 0.41 m position RMSE, 0.82 deg heading and
an ANEES of 5.2 (conservative, like on drive 0033). The filters initialise on the first GNSS
fix faster than 2 m/s, because heading is unobservable from GNSS while the car is still.

### EKF vs UKF under large initial heading error

The textbook argument for the UKF is that it handles strong non-linearity better. Heading is
where this model is most non-linear ($`\cos\psi`$, $`\sin\psi`$ in both the dynamics and the GNSS
velocity), so this study starts both filters with a heading error from 0 to 170 deg, tells
them their true initial uncertainty, and degrades GNSS to 1 Hz, 3 m, 0.5 m/s (20 runs each,
first 60 s of drive 0033):

![Heading initialisation](docs/figures/heading_init.png)

* Up to 90 deg both filters converge in 5 to 6 s.
* At 150 and 170 deg the UKF converges about 3x faster (8 s vs 25 s at 150 deg) and diverges
  less often at 170 deg (35 % vs 50 %). This is the expected benefit.
* **At 120 deg the UKF fails in every run.** With $`\alpha = 0.5`$ the sigma points sit at
  $`\pm\sqrt{n+\lambda}\,\sigma = \pm 1.5\,\sigma`$, so a 120 deg standard deviation puts the
  heading sigma points at exactly $`\pm 180°`$: the same physical angle. The spread collapses,
  the circular mean is undefined and the covariance is wrong from the first step. At 150 deg
  the points wrap past $`\pi`$ and the filter still copes.

So the UKF is not uniformly safer: on a circular state its sigma points can alias. Practical
fixes are to initialise heading from GNSS course (as `runner.initial_state` does, which keeps
the error under 5 deg), to choose $`\alpha`$ so that $`\sqrt{n+\lambda}\,\sigma_\psi \lt \pi`$, or
to move to a manifold/error-state formulation where the heading uncertainty is always small.

## Full results

50 Monte Carlo runs per scenario; RMSE after a 10 s settling period, averaged over runs.
`anees_in_bounds` is the fraction of time steps where the 50-run ANEES lies inside its 95 %
band. `us_per_step` is the mean cost of one predict plus any updates, in pure Python/NumPy.

| scenario | filter | pos RMSE (m) | heading (deg) | v_x (m/s) | v_y (m/s) | sideslip (deg) | gyro bias (rad/s) | wheel scale | ANEES | NIS GNSS | NIS wheel | µs/step |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0033 nominal | ekf | 0.456 | 0.722 | 0.0133 | 0.128 | 0.746 | 0.000466 | 0.000607 | 6.93 | 3.75 | 0.962 | 79.2 |
| 0033 nominal | ukf | 0.457 | 0.728 | 0.0132 | 0.129 | 0.751 | 0.000482 | 0.000587 | 6.69 | 3.75 | 0.962 | 95.4 |
| 0033 nominal | ekf+rts | 0.313 | 0.635 | 0.00843 | 0.104 | 0.66 | 0.000155 | 0.000305 | 8.98 | 3.75 | 0.962 | 78.7 |
| 0033 naive Q | ekf | 0.673 | 0.744 | 0.0176 | 0.118 | 0.648 | 0.000397 | 0.00078 | 137 | 4.35 | 1.06 | 75.6 |
| 0033 naive Q | ukf | 0.674 | 0.748 | 0.0176 | 0.119 | 0.651 | 0.000412 | 0.00078 | 137 | 4.35 | 1.06 | 93.6 |
| 0033 30 s outage | ekf | 0.736 | 0.771 | 0.0131 | 0.127 | 0.738 | 0.000489 | 0.000593 | 6.22 | 3.74 | 0.962 | 74.1 |
| 0033 30 s outage | ukf | 0.742 | 0.777 | 0.0132 | 0.128 | 0.743 | 0.000506 | 0.00062 | 6.05 | 3.74 | 0.962 | 91.9 |
| 0033 30 s outage | ekf+rts | 0.479 | 0.643 | 0.00831 | 0.102 | 0.645 | 0.000154 | 0.000293 | 8 | 3.74 | 0.962 | 75.7 |
| 0027 nominal | ekf | 0.409 | 0.822 | 0.013 | 0.0896 | 0.922 | 0.000573 | 0.000904 | 5.15 | 3.75 | 0.96 | 77.5 |
| 0027 nominal | ukf | 0.41 | 0.83 | 0.0129 | 0.0912 | 0.93 | 0.000585 | 0.000918 | 5.02 | 3.75 | 0.96 | 92.8 |
| 0027 nominal | ekf+rts | 0.293 | 0.661 | 0.00878 | 0.0642 | 0.726 | 0.000112 | 0.000494 | 6.44 | 3.75 | 0.96 | 76.4 |

Raw numbers: [`docs/results.json`](docs/results.json).

## Reproduce

```bash
pip install -e ".[dev]"
pytest                       # 35 tests: Jacobians vs finite differences, UKF == EKF in the
                             # linear limit, NEES/NIS consistency on exact synthetic data, ...
statefusion report --runs 50 --out docs   # every number and figure above, ~15 min on 4 cores
```

The two KITTI drives ship in [`data/`](data/README.md) (2 MB, CC BY-NC-SA 3.0). `make data`
re-downloads them from the KITTI servers, fetching only the OXTS text from each multi-GB
archive with HTTP range requests.

## Layout

```
src/statefusion/
  data.py         KITTI OXTS loader, WGS84 -> ENU, ground truth, range-request downloader
  sensors.py      consumer-grade IMU / wheel / GNSS error model (seeded, with outages)
  model.py        9-state kinematics, RK2 step, exact Jacobians, Q, observation models
  filters.py      EKF (Joseph form), UKF (scaled sigma points, circular mean), RTS smoother
  runner.py       runs a filter over a drive; NEES, RMSE
  experiments.py  Monte Carlo (process pool), chi-square bounds, scenarios
  synthetic.py    trajectories that obey the model exactly, for statistical tests
  plots.py, cli.py
tests/            35 tests, 92 % coverage
```

## Limitations and next steps

* **Planar model.** Pitch, roll and road grade are absorbed by the model-error terms rather
  than estimated. A 3D error-state filter on SO(3) is the natural next step.
* **Kinematic, not dynamic.** Sideslip comes from kinematics plus GNSS, with no tyre model.
  A single-track (bicycle) model with a Pacejka lateral force and steering input would make
  $`\beta`$ observable without GNSS and is what a race-car estimator would add.
* **Low-slip data.** KITTI is road driving, with sideslip below 3 deg. Racing at the limit
  pushes $`\beta`$ much higher, which is where the EKF/UKF difference grows.
* **Simulated sensor errors.** The motion and model mismatch are real; the sensor noise is
  synthetic so that its truth is known. Testing on raw consumer-grade logs (e.g. comma2k19)
  is the next validation step.

## License

Code: MIT. Data in `data/`: CC BY-NC-SA 3.0, from KITTI (Geiger et al., IJRR 2013).
