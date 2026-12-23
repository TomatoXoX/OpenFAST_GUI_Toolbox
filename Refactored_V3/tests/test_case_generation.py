from pathlib import Path

import pandas as pd
import pytest

from conftest import FST, drain
from core.models import ParameterVariation


def vary(vm, name, **kwargs):
    vm.add_parameter_variation(
        ParameterVariation(vm.discovered_parameters[FST][name], **kwargs)
    )


def generate(vm, **kwargs):
    """Run generation; return (cases or None, error messages)."""
    drain(vm)
    vm.cmd_generate_cases(**kwargs)
    messages = drain(vm)
    cases = next((p for ch, p in messages if ch == "cases_generated"), None)
    return cases, [p for ch, p in messages if ch == "error"]


# --- output folder safety -------------------------------------------------

def test_generate_keeps_unrelated_files(vm):
    out = Path(vm.output_dir)
    (out / "notes").mkdir(parents=True)
    (out / "thesis.docx").write_text("keep")
    (out / "notes" / "a.txt").write_text("keep")
    vary(vm, "TMax", start=10, end=20, steps=2)

    cases, _ = generate(vm)

    assert len(cases) == 2
    assert (out / "thesis.docx").read_text() == "keep"
    assert (out / "notes" / "a.txt").read_text() == "keep"


def test_regenerate_keeps_results_unless_confirmed(vm):
    vary(vm, "TMax", start=10, end=20, steps=2)
    cases, _ = generate(vm)
    result = cases[1].path / "Main.out"
    result.write_text("simulation result")

    # Nobody to ask: refuse.
    cases, errors = generate(vm)
    assert cases is None and "already contains 2" in errors[0]
    assert result.exists()

    # User says no.
    asked = []
    cases, errors = generate(vm, confirm_overwrite=lambda n: asked.append(n) or False)
    assert (cases, errors, asked) == ([], [], [2])
    assert result.exists()


def test_regenerate_replaces_all_old_cases_when_confirmed(vm):
    vary(vm, "TMax", start=10, end=20, steps=3)
    generate(vm)
    (Path(vm.output_dir) / "thesis.docx").write_text("keep")
    vm.parameter_variations[0].steps = 1

    cases, errors = generate(vm, confirm_overwrite=lambda n: True)

    assert not errors and len(cases) == 1
    assert sorted(p.name for p in Path(vm.output_dir).iterdir()) == [
        "case_0001_geom_base", "test_cases_summary.json", "thesis.docx",
    ]


# --- sampling ---------------------------------------------------------------

@pytest.mark.parametrize("distribution", ["latin_hypercube", "uniform", "normal"])
def test_sampling_keeps_values_with_their_parameter(vm, distribution):
    vm.distribution = distribution
    vm.num_cases = 20
    vary(vm, "Echo")
    vary(vm, "TMax", start=100, end=200)
    vary(vm, "InterpOrder", start=1, end=3)

    cases, _ = generate(vm)

    assert len(cases) == 20
    echo, tmax, order = (
        [c.parameters[f"{FST}/{n}"] for c in cases] for n in ("Echo", "TMax", "InterpOrder")
    )
    assert set(echo) == {True, False}
    assert all(100 <= v <= 200 for v in tmax)
    assert set(order) == {1, 2, 3} and all(type(v) is int for v in order)

    line = (cases[0].path / FST).read_text().splitlines()[2].split()
    assert line[1] == "TMax" and float(line[0]) == pytest.approx(tmax[0], rel=1e-6)


def test_sampling_respects_fixed_bool_and_int_list(vm):
    vm.distribution = "latin_hypercube"
    vm.num_cases = 10
    vary(vm, "Echo", bool_choice="True")
    vary(vm, "InterpOrder", int_mode="List", int_list=[1, 7])
    cases, _ = generate(vm)
    assert {c.parameters[f"{FST}/Echo"] for c in cases} == {True}
    assert {c.parameters[f"{FST}/InterpOrder"] for c in cases} == {1, 7}


# --- geometry ---------------------------------------------------------------

GEOMETRY = {
    "ID": 101, "MC_radius": 3.25, "MC_height_above_SWL": 12, "MC_height_below_SWL": 20,
    "MC_thickness": 0.03, "distance": 28.8675, "UC_radius": 6, "UC_height_above_SWL": 12,
    "UC_height_below_SWL": 20, "UC_thickness": 0.06, "BC_radius": 12, "BC_height": 6,
    "BC_thickness": 0.06,
}


def load_geometry(vm, tmp_path, **overrides):
    csv = tmp_path / "geo.csv"
    pd.DataFrame([{**GEOMETRY, **overrides}]).to_csv(csv, index=False)
    assert vm.load_geometry_csv(str(csv))


def test_geometry_is_written_to_every_file(vm, tmp_path):
    load_geometry(vm, tmp_path)
    cases, errors = generate(vm)

    assert not errors and len(cases) == 1
    case = cases[0].path
    elasto = {
        line.split()[1]: float(line.split()[0])
        for line in (case / "ElastoDyn.dat").read_text().splitlines()[1:]
    }
    assert elasto["PtfmMass"] > 1e5 and elasto["PtfmCMzt"] < 0
    fairlead = (case / "MoorDyn.dat").read_text().splitlines()[4].split()
    assert fairlead[0] == "4" and float(fairlead[2]) != 20.434
    main_column = (case / "HydroDyn.dat").read_text().splitlines()[3].split()
    assert (float(main_column[1]), float(main_column[2])) == (6.5, 0.03)


def test_all_geometries_failing_is_an_error(vm, tmp_path):
    load_geometry(vm, tmp_path, MC_radius="not a number")
    cases, errors = generate(vm)
    assert cases is None and "No test cases were generated" in errors[0]
