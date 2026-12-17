# Al-Ag-Cu ternary eutectic: parabolic free energies for PRISMS-PF

Fits parabolic (quadratic) free energies to the CALPHAD description of the
Al-Ag-Cu ternary eutectic

    LIQUID -> alpha-Al (FCC_A1) + Ag2Al (HCP_A3) + Al2Cu (THETA)

with ammber and writes them as PRISMS-PF phase JSON for an isotropic
phase-field run from an undercooled melt, isothermal or in a temperature
gradient.

## Getting the thermodynamic database

The TDB is not included in this repository (see
[Database source and license](#database-source-and-license)). Download it into
the repository root before running anything:

```bash
./get_tdb.sh
```

The script fetches `tasks/Ag-Al-Cu.TDB` from
[PhasesResearchLab/MaterialsMap](https://github.com/PhasesResearchLab/MaterialsMap)
at a fixed commit and checks its SHA-256 checksum. To do the same by hand:

```bash
curl -fsSL -o Ag-Al-Cu.TDB https://raw.githubusercontent.com/PhasesResearchLab/MaterialsMap/83ab2eb67b1ce0af5b9e9fc7adf83816acf02bf3/tasks/Ag-Al-Cu.TDB
```

```bash
shasum -a 256 Ag-Al-Cu.TDB
```

The checksum should be
`bd5ed0092c11f23176f9e44a562bb7fe9f207060a79dfb79e63f32d991b1ef9d`.
`*.TDB` files are git-ignored, so the downloaded file is never committed.

## Usage

Python env: pycalphad 0.11, ammber 0.1.8, numpy, scipy, plotly, matplotlib.

```bash
python fit_quadratic.py --save
```

```bash
python fit_quadratic.py --dT 2 --max-curvature 2e5 --save
```

Main options (`python fit_quadratic.py -h` lists them all):

| option | default | meaning |
|---|---|---|
| `--dT` | 2 | undercooling below T_E at which the fit is made (K) |
| `--max-curvature` | off | cap the eigenvalues of every A (J/mol); c_ref, B, C unchanged |
| `--xdist-solid` | 0.01 | fit radius around each solid's equilibrium composition |
| `--xdist-liquid` | 0.03 | fit radius around the liquid composition |
| `--xdist-phase` | `THETA=0.005` | per-phase fit radius overrides |
| `--n` | 100 | site-fraction grid for the ammber hull of all TDB phases |
| `--tol` | 0.02 | bisection tolerance for T_E (K) |
| `--save` | | write the plotly figure to HTML instead of opening a browser |

`check_eutectic.py` is the quick pycalphad scan used to bracket T_E:
`python check_eutectic.py Ag-Al-Cu.TDB`.

## What the pipeline does

1. **T_E.** Bisection on "is there liquid?" at an overall composition inside the
   three-solid triangle (`--x0`, default Ag 0.18, Cu 0.14) gives
   T_E = 773.42 K (literature about 773 K). Phase compositions at T_E (mole fractions):

   | phase | Ag | Cu | Al |
   |---|---|---|---|
   | LIQUID | 0.1823 | 0.1276 | 0.6900 |
   | FCC_A1 (alpha-Al) | 0.1833 | 0.0452 | 0.7716 |
   | HCP_A3 (Ag2Al) | 0.5846 | 0.0294 | 0.3860 |
   | THETA (Al2Cu) | 0.0004 | 0.3229 | 0.6767 |

2. **ammber hull.** At T = T_E - dT every TDB phase except GAS is sampled over
   all its sublattice site fractions (`tdb_sampling.sample_phase`; internal degrees
   of freedom are reduced to the lowest G per composition) into an
   `IsothermalDiscreteSystem` with solvent Al and independent components Ag, Cu.
   The hull equilibrium at the eutectic liquid composition is the three-solid
   triangle; the script stops if it is not.
3. **Solids.** The triangle is refined with pycalphad (the hull is limited to
   its grid spacing), each solid is resampled on a fine grid around its
   equilibrium composition, and `IsothermalQuadraticSystem.from_discrete` fits A
   with c_ref at the equilibrium composition and the common tangent plane as B, C.
4. **Liquid.** The liquid is fitted against the same tangent plane: c_ref is
   where G_L - plane is smallest (parallel tangent), B is the shared plane slope,
   and C - plane(c_ref) is the TDB driving force for solidification at this
   undercooling (29.2 J/mol at dT = 2 K).
5. **Curvature cap** (`--max-curvature`). Eigenvalues of A above the cap are
   clipped. c_ref, B and C are untouched, so the tangent plane, the three-phase
   equilibrium and the liquid driving force stay exact; only the curvature (and
   so the fit away from c_ref) changes.
6. **Checks** printed by the script: fit error vs the TDB on the fit points,
   the equilibrium of the fitted quadratic system at the eutectic composition
   (must reproduce the three solid compositions), and the liquid offset vs the
   TDB driving force computed from pycalphad's chemical potentials.

## Results at T = 771.42 K (dT = 2 K, uncapped)

| phase | eigenvalues of A (J/mol) | max / rms error vs TDB on fit points (J/mol) |
|---|---|---|
| LIQUID | 2.3e4, 1.1e5 | 0.57 / 0.18 (radius 0.03) |
| FCC_A1 | 2.3e3, 8.1e4 | 0.20 / 0.07 (radius 0.01) |
| HCP_A3 | 2.1e5, 1.4e6 | 0.71 / 0.27 (radius 0.01) |
| THETA | 8.8e5, 6.8e6 | 3.3 / 1.5 (radius 0.005) |

THETA is (Al)2(Ag,Al,Cu)1 and its equilibrium composition sits next to the
y_Ag = 0 and y_Al = 0 site-fraction limits, where G is logarithmic: no quadratic
fits it well over a wide radius, hence the smaller default radius. HCP_A3 and
THETA are stiff (up to 7e6 J/mol); `--max-curvature` trades fit accuracy away
from c_ref for a less stiff phase-field problem.

## Temperature-dependent fit

`fit_temperature_dependent.py` fits the same four phases with every parameter
linear in temperature (`A + A1 T`, `B + B1 T`, `C + C1 T`, `c_ref + c_ref_1 T`),
the form read by AMMBER-PRISMS-PF's `TemperatureDependentQuadraticSystem`, for
example for directional solidification. It needs ammber's
`TemperatureDependentQuadraticSystem` (AMMBER_python branch
`temperature-dependent-systems` until that is released).

```bash
python fit_temperature_dependent.py --T 761.4 766.4 771.4
```

At each temperature it does `fit_grid.py`'s mask fit (n = 400, radius 0.005):
the three solids near their equilibrium compositions on the three-solid tangent
plane at the eutectic composition, and the liquid near the eutectic
composition. Using the three-solid plane at every temperature keeps the
coefficients close to linear in T. Each parameter is then a least-squares line
through the isothermal fits. The script then checks the fitted system's own
three-solid equilibrium against the TDB at the fit temperatures and between
them, and writes `quadratic_fit_tdep_n<n>_r<xdist>_T<min>-<max>.json` and a
`.png` of the checks.

Results for 761.4, 766.4 and 771.4 K:

| T (K) | liquid driving force, TDB / fit (J/mol) | largest error in solid composition |
|---|---|---|
| 756.4 (5 K below the range) | 258.3 / 250.7 | 0.030 |
| 761.4 | 180.6 / 179.5 | 0.005 |
| 763.9 | 142.0 / 143.0 | 0.004 |
| 766.4 | 103.8 / 105.7 | 0.010 |
| 768.9 | 66.2 / 67.5 | 0.002 |
| 771.4 | 29.2 / 28.4 | 0.006 |
| 773.42 (T_E) | -0.3 / -4.0 | 0.019 |

- The fitted system's eutectic temperature (zero driving force) is 773.17 K,
  against 773.42 K for the TDB.
- At 771.4 K it matches the isothermal `fit_grid.py` fit closely: G at that
  fit's c_ref is within 1.7 J/mol for every phase.
- The composition error comes from FCC_A1's Ag content, which rises steeply
  towards the eutectic (x_Ag = 0.100, 0.1225, 0.170 at the three fit
  temperatures, 0.1825 at T_E). FCC_A1 is also soft along Ag (smallest
  eigenvalue of A about 2-8 x 10^3 J/mol), so a straight line in c_ref is off
  by up to 0.01 inside the range and more outside it. Fit over the
  temperatures the simulation actually spans.
- `combine_system.py` merges this fit with `phase-field/system_parameters.json`
  for the phase-field app (see [Phase-field app](#phase-field-app)).

## Phase-field app

`phase-field/` is a PRISMS-PF application using AMMBER-PRISMS-PF's
`TemperatureDependentQuadraticSystem` (the templated API of AMMBER-PRISMS-PF
branch `pr/27`). Every phase parameter is evaluated at the local temperature,
which follows the frozen-temperature approximation along the growth axis
(z in 3D, y in 2D):

    T = interface_temperature + temperature_gradient * (g - g_front - pulling_velocity * t)

with g the growth coordinate and g_front the initial top of the seed, all set
in `phase-field/parameters.prm` (K, K/m, m/s). The default is an isothermal run
at 771.4 K (`temperature_gradient = 0`).

Make `phase-field/system.json` with

```bash
python combine_system.py
```

which takes the temperature-dependent fit by default. An isothermal fit also
works (`--fit quadratic_fit_grid_mask_n400_r0.005_T771.4.json`): its
temperature slopes are written as zero, so its parameters are the same at
every temperature. `phase-field/system_parameters.json` holds the kinetic
parameters, including the activation energies `Q` (per phase, for
`D exp(-Q/RT)`) and `mu_int_Q` (for `mu_int exp(-mu_int_Q/RT)`), both 0 for now
(no temperature dependence).

Checks on a 0.2 um cube (200 steps):

- Isothermal, gradient (2e7 K/m, 3 K over the domain) and isothermal-fit
  runs are all stable.
- With the gradient, the initial liquid chemical potential matches the fit
  evaluated at the local temperature (772.5 K near the front, 774.4 K at the
  top) to five digits.
- The isothermal fit and the temperature-dependent fit at 771.4 K give
  order parameters within 0.01 of each other after 200 steps.

With a nonzero gradient and pulling velocity the temperature changes in time,
but AMMBER-PRISMS-PF's chemical potential equation has no
`dc/dT * dT/dt` term, so composition is not exactly conserved; the app logs a
warning. A static gradient (`pulling_velocity = 0`) is unaffected.

## Outputs

- `quadratic_fit_T<T>.json`: PRISMS-PF phase JSON in the same format as the
  Ga-In-Pb example (`solution_component`, `components`, `phases` keyed by phase
  name with `c_ref`, `A`, `B`, `C`, `D`, and `phase_order` giving the order of the
  phase-indexed matrices). Energies are J/mol of atoms in the TDB's SER reference, with
  `x = (x_Ag, x_Cu)`. Phase names are the TDB names (LIQUID, FCC_A1, HCP_A3,
  THETA). `D` is a **placeholder**: 2e-9 m^2/s for the liquid and 1e-15 m^2/s
  (effectively frozen) for the solids. An existing JSON is updated in place, so
  edited `D` entries are kept.
- `quadratic_fit_T<T>.html`: plotly figure, ternary view of the hull, fit points and
  equilibrium triangle, and G - tangent plane in 3D (data and fitted quadratics).
- `quadratic_fit_T<T>_cuts.png`: matplotlib cuts through each c_ref along the
  eigenvectors of A (TDB, quadratic, capped quadratic).

## Files

- `fit_quadratic.py`: the pipeline (CLI)
- `tdb_sampling.py`: pycalphad sampling, single-phase G(x), equilibrium and T_E search
- `plot_fit.py`: plotly and matplotlib figures
- `check_eutectic.py`: quick pycalphad equilibrium scan
- `fit_simple.py`, `fit_sample.py`, `fit_grid.py`: minimal ammber-only fits
  (pycalphad sampling, `sample_phase` grid, ammber grid with
  `resample_near_*`/`mask_near_*`)
- `fit_temperature_dependent.py`: fit with parameters linear in T, and its checks
- `compare_fits.py`: comparison figure of fits against the full pipeline
- `combine_system.py`: merges a fit (temperature-dependent or isothermal) with
  `phase-field/system_parameters.json` into `phase-field/system.json`
- `phase-field/`: PRISMS-PF application (lamellar or hexagonal eutectic seed,
  temperature-dependent parameters, frozen temperature field)
- `get_tdb.sh`: downloads `Ag-Al-Cu.TDB` (not included, see above)

## Database source and license

`Ag-Al-Cu.TDB` is the assessment of Witusiewicz et al.,
J. Alloys Compd. 387 (2005) 217. It is not redistributed here: `get_tdb.sh`
downloads it from
[PhasesResearchLab/MaterialsMap](https://github.com/PhasesResearchLab/MaterialsMap)
(`tasks/Ag-Al-Cu.TDB`). That repository carries an MIT license, but the
database itself comes from the paper above; check its terms before
redistributing the TDB, and cite the paper when using results from it.

## Limits

- `fit_quadratic.py` and the minimal fits are isothermal. For
  temperature-dependent coefficients see `fit_temperature_dependent.py`, whose
  parameters are linear in T and so are accurate only over a modest range.
- The quadratic of each phase is accurate only near its c_ref (see the fit radii);
  far from it, especially for the capped phases, it is not the TDB energy.
