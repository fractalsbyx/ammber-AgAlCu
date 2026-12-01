"""
Temperature-dependent quadratic fit of the Al-Ag-Cu ternary eutectic for
PRISMS-PF: every parameter linear in T (A + A1 T, B + B1 T, C + C1 T,
c_ref + c_ref_1 T), the form read by AMMBER-PRISMS-PF's
TemperatureDependentQuadraticSystem.

At each fit temperature the recipe is fit_grid.py's (--select mask): grid
sampling at n=400, the three solids fitted near their equilibrium compositions
on the three-solid tangent plane at the eutectic composition, and the liquid
fitted near the eutectic composition against the same plane. Using the
three-solid plane at every temperature (metastable above T_E) keeps the
coefficients close to linear in T. The isothermal fits are then combined with
TemperatureDependentQuadraticSystem.from_isothermal (a least-squares line per
parameter).

Checks: at every fit temperature and in between, the fitted system's own
three-solid equilibrium (solved from the parabolas) is compared with the
TDB's: solid compositions and the liquid driving force, i.e. how far the
liquid lies above the three-solid tangent plane. The fitted eutectic
temperature is where that driving force is zero.

Needs ammber with TemperatureDependentQuadraticSystem (AMMBER_python branch
temperature-dependent-systems until it is released).

Usage: python fit_temperature_dependent.py [--T 761.4 766.4 771.4] [--n 400] [--xdist 0.005]
Writes quadratic_fit_tdep_n<n>_r<xdist>_T<min>-<max>.json and a .png of the checks.
"""

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
from pycalphad import Database
from scipy.optimize import brentq, fsolve

from ammber.Systems import (
    IsothermalDiscreteSystem,
    IsothermalQuadraticSystem,
    TemperatureDependentQuadraticSystem,
)

X_EUTECTIC = [0.1823, 0.1276]                     # (x_Ag, x_Cu) of the eutectic liquid
T_E = 773.42                                      # TDB eutectic temperature (fit_quadratic.py)
SOLIDS = ["FCC_A1", "HCP_A3", "THETA"]            # alpha-Al, Ag2Al, Al2Cu
PHASES = ["LIQUID"] + SOLIDS


# ---------------------------------------------------------------------------
# TDB side
# ---------------------------------------------------------------------------


def sample(db, T, n):
    system = IsothermalDiscreteSystem()
    # max_points large enough that no single-sublattice ternary phase is coarsened
    system.fromTDB(db, ["AG", "CU"], "AL", T, phase_list=PHASES, n=n,
                   max_points=(n + 1) * (n + 2) // 2)
    return system


def solid_equilibrium(system):
    """
    Three-solid equilibrium at the eutectic composition, from the solids alone:
    the stable equilibrium below T_E and the metastable one above it.
    """
    solids = IsothermalDiscreteSystem(system.components, system.solution_component)
    solids.phases = {name: system.phases[name] for name in SOLIDS}
    equilibrium = solids.get_equilibrium(X_EUTECTIC)
    if len(equilibrium) != 3:
        raise RuntimeError(f"expected a three-solid triangle at the eutectic composition, got "
                           f"{[name for name, _, _ in equilibrium]}")
    return equilibrium


def tdb_check(system):
    """TDB solid compositions and liquid driving force on the three-solid plane."""
    equilibrium = solid_equilibrium(system)
    slope, intercept = equilibrium.get_tangent_plane()
    liquid = system.phases["LIQUID"]
    driving_force = float(np.min(liquid.Gdata - (liquid.xdata @ slope + intercept)))
    compositions = {_source(name): comp for name, comp, _ in equilibrium}
    return driving_force, compositions


def _source(name):
    """Sampled phase name of an equilibrium label (FCC_A1_0 -> FCC_A1)."""
    return next(s for s in PHASES if name == s or name.startswith(s + "_"))


# ---------------------------------------------------------------------------
# Fits
# ---------------------------------------------------------------------------


def fit_isotherm(db, T, n, xdist):
    """fit_grid.py's mask fit at T, against the three-solid plane."""
    system = sample(db, T, n)
    equilibrium = solid_equilibrium(system)
    data = IsothermalDiscreteSystem(system.components, system.solution_component)
    for name, comp, _ in equilibrium:
        data.phases[name] = system.phases[_source(name)].mask_near_xpoint(comp, xdist=xdist)
    data.phases["LIQUID"] = system.phases["LIQUID"].mask_near_xpoint(X_EUTECTIC, xdist=xdist)
    return IsothermalQuadraticSystem().from_discrete(data, equilibrium=equilibrium), system


def grand_potential(phase, mu):
    """min over c of G - mu @ c for a quadratic phase, and the minimizing c."""
    d = np.linalg.solve(phase.A, mu - phase.B)
    return phase.C - mu @ phase.c_ref - 0.5 * (mu - phase.B) @ d, phase.c_ref + d


def fitted_check(quadratic, mu0):
    """
    The fitted solids' common tangent (equal grand potentials) and the liquid's
    driving force on it; returns (driving force, solid compositions, slope).
    """
    solids = {_source(name): phase for name, phase in quadratic.phases.items() if name != "LIQUID"}
    names = list(solids)

    def residual(mu):
        omegas = [grand_potential(solids[s], mu)[0] for s in names]
        return [omegas[1] - omegas[0], omegas[2] - omegas[0]]

    scale = max(np.max(np.abs(p.A)) for p in solids.values())
    mu, info, ok, message = fsolve(lambda m: np.asarray(residual(m)) / scale, mu0, xtol=1e-13,
                                   full_output=True)
    if np.max(np.abs(residual(mu))) > 1e-6:  # J/mol
        raise RuntimeError(f"fitted three-solid tangent did not converge: {message}")
    omega = grand_potential(solids[names[0]], mu)[0]
    driving_force = grand_potential(quadratic.phases["LIQUID"], mu)[0] - omega
    compositions = {s: grand_potential(solids[s], mu)[1] for s in names}
    return float(driving_force), compositions, mu


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--T", type=float, nargs="+", default=[761.4, 766.4, 771.4],
                        help="fit temperatures (K); at least two")
    parser.add_argument("--n", type=int, default=400, help="site-fraction grid divisions")
    parser.add_argument("--xdist", type=float, default=0.005, help="fit radius around each phase")
    args = parser.parse_args()
    temperatures = sorted(args.T)
    if len(set(temperatures)) < 2:
        parser.error("give at least two distinct fit temperatures")

    db = Database("Ag-Al-Cu.TDB")
    fits, samples = {}, {}
    for T in temperatures:
        fits[T], samples[T] = fit_isotherm(db, T, args.n, args.xdist)
        print(f"T = {T:g} K: fitted {sorted(fits[T].phases)}")
    system = TemperatureDependentQuadraticSystem.from_isothermal([fits[T] for T in temperatures])

    print("\nLinear-in-T coefficients (largest deviation of the isothermal fits from each line):")
    for name, phase in system.phases.items():
        eig_lo = np.linalg.eigvalsh(phase.get_A(temperatures[0]))
        eig_hi = np.linalg.eigvalsh(phase.get_A(temperatures[-1]))
        res = phase.fit_residuals
        print(f"  {name}: eig A {np.round(eig_lo, -2).tolist()} -> {np.round(eig_hi, -2).tolist()} J/mol; "
              f"residuals A {res['A']:.3g}, B {res['B']:.3g}, C {res['C']:.3g} J/mol, c_ref {res['c_ref']:.2g}")

    # Checks at the fit temperatures, between them, and a little beyond
    check_T = sorted(set(np.round(np.concatenate((
        temperatures, (np.array(temperatures[:-1]) + np.array(temperatures[1:])) / 2,
        [temperatures[0] - 5.0, T_E])), 3)))
    rows = []
    print("\n   T (K)   driving force TDB / fit (J/mol)   max solid composition error")
    for T in check_T:
        sampled = samples.get(T) or sample(db, T, args.n)
        dg_tdb, comp_tdb = tdb_check(sampled)
        slope0 = solid_equilibrium(sampled).get_tangent_plane()[0]
        dg_fit, comp_fit, _ = fitted_check(system.at_temperature(T), slope0)
        err = max(float(np.max(np.abs(comp_fit[s] - comp_tdb[s]))) for s in SOLIDS)
        tag = "fit" if T in temperatures else ""
        rows.append((T, dg_tdb, dg_fit, err))
        print(f"  {T:7.2f}   {dg_tdb:9.2f} / {dg_fit:9.2f}                  {err:.4f}   {tag}")

    slope0 = solid_equilibrium(samples[temperatures[-1]]).get_tangent_plane()[0]
    Te_fit = brentq(lambda T: fitted_check(system.at_temperature(T), slope0)[0], T_E - 20.0, T_E + 20.0,
                    xtol=1e-4)
    print(f"\nEutectic temperature: TDB {T_E:.2f} K, fitted system {Te_fit:.2f} K")

    # Compare with the isothermal fit_grid.py result at the same temperature, if present
    reference = f"quadratic_fit_grid_mask_n{args.n}_r{args.xdist:g}_T771.4.json"
    try:
        with open(reference) as f:
            ref = json.load(f)["phases"]
        iso = system.at_temperature(771.4).phases
        print(f"At 771.4 K vs {reference}:")
        for name, phase in iso.items():
            if name in ref:
                dA = np.max(np.abs(phase.A - np.array(ref[name]["A"]))) / np.max(np.abs(ref[name]["A"]))
                # C is G at c_ref, so compare G at the reference's c_ref instead
                dG = phase.free_energy(np.array(ref[name]["c_ref"])) - ref[name]["C"]
                dc = np.max(np.abs(phase.c_ref - np.array(ref[name]["c_ref"])))
                print(f"  {name}: A {dA:.1%} different, c_ref moved {dc:.4f}, "
                      f"G at the reference c_ref {dG:+.2f} J/mol")
    except FileNotFoundError:
        pass

    tag = f"n{args.n}_r{args.xdist:g}_T{temperatures[0]:g}-{temperatures[-1]:g}"
    out = system.add_to_dict({})
    out["solution_component"], out["components"] = "Al", ["Ag", "Cu"]
    for name, entry in out["phases"].items():  # placeholder diffusivities (m^2/s); solids frozen
        entry["D"] = ((2e-9 if name == "LIQUID" else 1e-15) * np.eye(2)).tolist()
    path = f"quadratic_fit_tdep_{tag}.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print("Saved", path)

    plot(np.array(rows), temperatures, Te_fit, f"quadratic_fit_tdep_{tag}.png")


def plot(rows, temperatures, Te_fit, path):
    T, dg_tdb, dg_fit, err = rows.T
    ink, accent = "#1f1f1f", "#d1495b"
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(6.4, 5.6), sharex=True, constrained_layout=True,
                                  gridspec_kw={"height_ratios": [2, 1]})
    for a in (ax, ax2):
        a.axvspan(temperatures[0], temperatures[-1], color="#f2e6e8", zorder=0)
        for t in temperatures:
            a.axvline(t, color=accent, lw=0.8, ls=":", zorder=1)
        a.grid(color="#e6e6e6", lw=0.6)
        a.set_axisbelow(True)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
    ax.axhline(0.0, color="#8a8a8a", lw=0.8)
    ax.plot(T, dg_tdb, "o", color=ink, ms=6, label="TDB (sampled)", zorder=3)
    ax.plot(T, dg_fit, "s--", color=accent, ms=4, lw=1.4, label="quadratic, linear in T", zorder=4)
    ax.plot([Te_fit], [0.0], "D", color=accent, ms=5, zorder=5)
    ax.text(T.min(), 25.0, f"zero driving force (eutectic temperature):\nTDB {T_E:.2f} K, fitted {Te_fit:.2f} K",
            fontsize=8.5, color=ink, ha="left", va="center", linespacing=1.3)
    ax.set_ylabel("liquid driving force (J/mol)")
    ax.set_title("Al-Ag-Cu: liquid above the three-solid tangent plane", fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax2.plot(T, err, "s--", color=accent, ms=4, lw=1.4)
    ax2.set_ylabel("largest error in\nsolid composition")
    ax2.set_xlabel("temperature (K)")
    ax2.text(temperatures[0] + 0.3, ax2.get_ylim()[1] * 0.85, "fit range", color=accent, fontsize=8.5)
    fig.savefig(path, dpi=160)
    print("Saved", path)


if __name__ == "__main__":
    main()
