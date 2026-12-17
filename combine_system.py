"""
Combine a quadratic fit with the phase-field parameters into the system JSON
read by AMMBER-PRISMS-PF's TemperatureDependentQuadraticSystem (every
parameter linear in T: A + A1 T, B + B1 T, C + C1 T, c_ref + c_ref_1 T).

From the fit only the fitted quantities are taken: solution_component,
components, convert_fractional_to_volumetric_energy, and each phase's c_ref,
A, B, C and their temperature slopes c_ref_1, A1, B1, C1. A temperature-
dependent fit (fit_temperature_dependent.py) provides the slopes; for an
isothermal fit (e.g. quadratic_fit_grid_mask_n400_r0.005_T771.4.json) they are
set to zero, so the parameters are the same at every temperature.
Everything else comes from the parameter file (phase-field/system_parameters.json):
dimensions, Vm, l_int, sigma, mu_int, mu_int_Q, order_parameters, phase_order,
and each phase's c0, D and Q (D exp(-Q/RT), mu_int exp(-mu_int_Q/RT)).

In both files and in the output, "phases" maps phase names to their parameters.
The output's "phase_order" is the parameter file's, which is the row/column
order of its sigma and mu_int matrices, so the matrices are used as they are.

Usage: python combine_system.py [--fit FIT.json] [--params PARAMS.json] [--out OUT.json]
"""

import argparse
import json

FIT_SYSTEM_KEYS = ["solution_component", "components", "convert_fractional_to_volumetric_energy"]
FIT_PHASE_KEYS = ["c_ref", "A", "B", "C"]
SLOPE_KEYS = {"c_ref": "c_ref_1", "A": "A1", "B": "B1", "C": "C1"}  # temperature slopes
PARAM_SYSTEM_KEYS = ["dimensions", "Vm", "l_int", "sigma", "mu_int", "mu_int_Q", "order_parameters"]
PARAM_PHASE_KEYS = ["c0", "D", "Q"]


def fmt(obj, indent=0):
    """JSON with numeric vectors and matrix rows on one line."""
    pad, pad1 = "  " * indent, "  " * (indent + 1)
    if isinstance(obj, dict):
        items = [f"{pad1}{json.dumps(k)}: {fmt(v, indent + 1)}" for k, v in obj.items()]
        return "{\n" + ",\n".join(items) + "\n" + pad + "}"
    if isinstance(obj, list):
        if all(not isinstance(v, (dict, list)) for v in obj):
            return "[" + ", ".join(json.dumps(v) for v in obj) + "]"
        return "[\n" + ",\n".join(pad1 + fmt(v, indent + 1) for v in obj) + "\n" + pad + "]"
    return json.dumps(obj)


def phases_of(source, name):
    phases = source.get("phases")
    if not isinstance(phases, dict):
        raise ValueError(f"{name}: \"phases\" must be an object keyed by phase name")
    return phases


def _zeros_like(value):
    if isinstance(value, list):
        return [_zeros_like(v) for v in value]
    return 0.0


def fitted_values(phase):
    """A phase's fitted values with temperature slopes (zero for an isothermal fit)."""
    values = {}
    for key in FIT_PHASE_KEYS:
        values[key] = phase[key]
        values[SLOPE_KEYS[key]] = phase.get(SLOPE_KEYS[key], _zeros_like(phase[key]))
    return values


def combine(fit, params):
    order = params["phase_order"]
    fit_phases = phases_of(fit, "fit")
    param_phases = phases_of(params, "parameters")

    if len(set(order)) != len(order):
        raise ValueError(f"phase_order has duplicates: {order}")
    for source, names in (("fit", fit_phases), ("parameters", param_phases)):
        if sorted(names) != sorted(order):
            raise ValueError(f"{source} phases {sorted(names)} do not match "
                             f"phase_order {sorted(order)}")
    missing = [key for key in PARAM_SYSTEM_KEYS if key not in params]
    missing += [f"phases.{name}.{key}" for name, phase in param_phases.items()
                for key in PARAM_PHASE_KEYS if key not in phase]
    if missing:
        raise ValueError(f"parameter file is missing {missing}")
    slopes = {any(SLOPE_KEYS[k] in phase for k in FIT_PHASE_KEYS) for phase in fit_phases.values()}
    if len(slopes) > 1:
        raise ValueError("the fit gives temperature slopes for some phases but not others")
    for key in ("sigma", "mu_int", "mu_int_Q"):
        matrix = params[key]
        if len(matrix) != len(order) or any(len(row) != len(order) for row in matrix):
            raise ValueError(f"{key} must be {len(order)}x{len(order)} (phase_order)")
    unknown = set(params["order_parameters"]) - set(order)
    if unknown:
        raise ValueError(f"order_parameters not in phase_order: {sorted(unknown)}")
    n_comps = len(fit["components"])
    for name, phase in param_phases.items():
        if len(phase["c0"]) != n_comps:
            raise ValueError(f"{name}: c0 must have {n_comps} entries")

    system = {key: params[key] for key in ("dimensions",)}
    system.update({key: fit[key] for key in FIT_SYSTEM_KEYS})
    system.update({key: params[key] for key in ("Vm", "l_int")})
    system["phase_order"] = list(order)
    system["phases"] = {
        name: {**fitted_values(fit_phases[name]),
               **{key: param_phases[name][key] for key in PARAM_PHASE_KEYS}}
        for name in order
    }
    system.update({key: params[key] for key in ("sigma", "mu_int", "mu_int_Q", "order_parameters")})
    if "notes" in params:
        system["notes"] = params["notes"]
    return system


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fit", default="quadratic_fit_tdep_n400_r0.005_T761.4-771.4.json")
    parser.add_argument("--params", default="phase-field/system_parameters.json")
    parser.add_argument("--out", default="phase-field/system.json")
    args = parser.parse_args()

    with open(args.fit) as f:
        fit = json.load(f)
    with open(args.params) as f:
        params = json.load(f)
    system = combine(fit, params)
    with open(args.out, "w") as f:
        f.write(fmt(system) + "\n")
    kind = "temperature-dependent" if any("A1" in p for p in fit["phases"].values()) else "isothermal (zero slopes)"
    print(f"Saved {args.out}: phases {system['phase_order']} from {args.fit} ({kind}) + {args.params}")


if __name__ == "__main__":
    main()
