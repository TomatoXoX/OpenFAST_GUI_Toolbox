import json
import tkinter as tk

import pytest

from conftest import FST
from core.models import ParameterVariation
from views import setup_tab


@pytest.fixture(scope="module")
def root():
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"no display: {exc}")
    root.withdraw()
    yield root
    root.destroy()


@pytest.fixture
def tab(root, vm):
    tab = setup_tab.SetupTab(root, vm)
    yield tab
    tab.destroy()


def add(tab, name):
    p = tab._vm.discovered_parameters[FST][name]
    tab._add_param_row(FST, name, {
        "type": p.type.value, "original_value": p.original_value,
        "unit": p.unit, "description": p.description,
    })
    return tab._param_rows[-1]


def type_range(row, start, end, steps):
    row.start_var.set(start)
    row.end_var.set(end)
    row.steps_var.set(steps)


def ranges(tab):
    return {r.param_name: (r.start_var.get(), r.end_var.get(), r.steps_var.get())
            for r in tab._param_rows}


def test_adding_and_removing_rows_keeps_typed_values(tab):
    type_range(add(tab, "TMax"), 100, 200, 3)
    second = add(tab, "WtrDens")
    assert ranges(tab)["TMax"] == (100, 200, 3)

    tab._remove_param_row(second)
    assert ranges(tab) == {"TMax": (100, 200, 3)}
    assert [v.param_info.name for v in tab._vm.parameter_variations] == ["TMax"]


def test_config_round_trip_keeps_values(tab, tmp_path, monkeypatch):
    type_range(add(tab, "TMax"), 100, 200, 3)
    add(tab, "Echo").bool_var.set("False")
    order = add(tab, "InterpOrder")
    order.int_mode_var.set("List")
    order.list_var.set("1, 2")
    path = str(tmp_path / "cfg.json")
    monkeypatch.setattr(setup_tab.filedialog, "asksaveasfilename", lambda **k: path)
    monkeypatch.setattr(setup_tab.filedialog, "askopenfilename", lambda **k: path)

    tab._save_config()
    assert json.load(open(path))["parameters"][0]["start"] == 100
    tab._clear_parameters()
    tab._load_config()
    tab._sync_variations_to_vm()  # what clicking Generate does first

    tmax, echo, order = tab._vm.parameter_variations
    assert (tmax.start, tmax.end, tmax.steps) == (100, 200, 3)
    assert echo.bool_choice == "False"
    assert (order.int_mode, order.int_list) == ("List", [1, 2])


def test_csv_and_option_values_are_shown(tab):
    p = tab._vm.discovered_parameters[FST]["TMax"]
    tab._vm.add_parameter_variation(ParameterVariation(p, csv_values=[1.0, 2.0]))
    assert tab._param_rows[0].csv_var.get() == "1.0, 2.0"


def test_invalid_value_is_reported_not_raised(tab, monkeypatch):
    errors = []
    monkeypatch.setattr(setup_tab.messagebox, "showerror", lambda *a: errors.append(a))
    row = add(tab, "TMax")
    tab.tk.globalsetvar(str(row.start_var), "abc")
    tab._generate_cases()
    assert errors
