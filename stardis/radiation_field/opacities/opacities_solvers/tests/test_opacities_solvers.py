from types import SimpleNamespace

import numpy as np
import numpy.testing as npt
import pandas as pd
from astropy import units as u

from stardis.radiation_field.opacities.opacities_solvers import (
    base,
    calc_alpha_line_at_nu,
)


def test_calc_alpha_line_at_nu_with_broadening(
    example_stellar_plasma,
    example_stellar_model,
    example_tracing_nus,
    example_config_broadening,
):
    alpha_line_at_nu, gammas, doppler_widths = calc_alpha_line_at_nu(
        example_stellar_plasma,
        example_stellar_model,
        example_tracing_nus,
        example_config_broadening.opacity.line,
    )
    assert gammas.shape == doppler_widths.shape
    assert len(alpha_line_at_nu) == example_stellar_model.no_of_depth_points


def test_calc_alpha_line_at_nu_keeps_order_of_lines_with_equal_nu(monkeypatch):
    monkeypatch.setattr(base, "calc_alan_entries", lambda *args: args[-1])
    nus = np.tile([3e14, 1e14, 2e14], 100)
    line_ids = np.arange(len(nus), dtype=float)
    lines = pd.DataFrame(
        {
            "nu": nus,
            "atomic_number": 1,
            "ion_number": 0,
            "ionization_energy": 2.0,
            "level_energy_lower": 0.0,
            "level_energy_upper": 1.0,
            "A_ul": line_ids,
        }
    )
    stellar_plasma = SimpleNamespace(
        lines_from_linelist=lines,
        alpha_line_from_linelist=pd.DataFrame({0: line_ids, "nu": nus}),
        electron_densities=pd.Series([1.0]),
        ion_number_density=pd.DataFrame(
            [[1.0]], index=pd.MultiIndex.from_tuples([(1, 0)])
        ),
    )
    stellar_model = SimpleNamespace(
        no_of_depth_points=1,
        temperatures=[5000] * u.K,
        microturbulence=0 * u.km / u.s,
        composition=SimpleNamespace(nuclide_masses=pd.Series({1: 1.0})),
    )
    line_opacity_config = SimpleNamespace(
        disable=False,
        broadening=["radiation"],
        vald_linelist=SimpleNamespace(use_linelist=True, use_vald_broadening=False),
    )

    alphas, gammas, _ = calc_alpha_line_at_nu(
        stellar_plasma, stellar_model, [1e14, 3e14] * u.Hz, line_opacity_config
    )

    expected_ids = np.concatenate([line_ids[1::3], line_ids[2::3], line_ids[0::3]])
    npt.assert_array_equal(alphas[:, 0], expected_ids)
    npt.assert_array_equal(gammas[:, 0], expected_ids)
