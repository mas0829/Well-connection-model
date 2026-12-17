"""Eclipse / GRDECL input deck readers, grid/rock/fluid/schedule builders."""

from pymrst.io.deck import (
    convert_deck_units,
    read_eclipse_deck,
    read_grdecl,
    replace_deck_permeability,
)
from pymrst.io.fluid import extend_tab, init_deck_adi_fluid
from pymrst.io.grdecl import (
    build_corner_pt_nodes,
    check_and_repair_zcorn,
    init_eclipse_grid,
    init_eclipse_rock,
    process_grdecl,
)
from pymrst.io.schedule import (
    convert_deck_schedule,
    init_eclipse_problem_ad,
    init_state_deck,
    process_wells,
)

__all__ = [
    "read_eclipse_deck",
    "read_grdecl",
    "replace_deck_permeability",
    "convert_deck_units",
    "check_and_repair_zcorn",
    "build_corner_pt_nodes",
    "process_grdecl",
    "init_eclipse_grid",
    "init_eclipse_rock",
    "extend_tab",
    "init_deck_adi_fluid",
    "process_wells",
    "convert_deck_schedule",
    "init_state_deck",
    "init_eclipse_problem_ad",
]
