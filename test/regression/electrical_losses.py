import pandas as pd
import pytest
import numpy.testing as npt

from openoa.plant import PlantData
from test.conftest import reset_prng
from openoa.analysis.electrical_losses import ElectricalLosses


@pytest.fixture
def el_project(project):
    return project("ElectricalLosses")


def test_electrical_losses_results(el_project):
    reset_prng()
    analysis = ElectricalLosses(el_project, UQ=False, uncertainty_correction_threshold=0.95)
    analysis.run()

    expected_losses = 0.02
    expected_losses_std = 0
    actual_compiled_data = analysis.electrical_losses.mean()
    actual_compiled_data_std = analysis.electrical_losses.std()

    npt.assert_array_almost_equal(actual_compiled_data, expected_losses, decimal=3)
    npt.assert_array_almost_equal(actual_compiled_data_std, expected_losses_std, decimal=3)


def test_electrical_losses_results_with_UQ(el_project):
    reset_prng()
    analysis_uq = ElectricalLosses(
        el_project, UQ=True, num_sim=3000, uncertainty_correction_threshold=(0.9, 0.995)
    )
    analysis_uq.run()

    expected_losses_uq = 0.02
    expected_losses_uq_std = 0.0069
    actual_compiled_data_uq = analysis_uq.electrical_losses.mean()
    actual_compiled_data_uq_std = analysis_uq.electrical_losses.std()

    npt.assert_array_almost_equal(actual_compiled_data_uq, expected_losses_uq, decimal=3)
    npt.assert_array_almost_equal(actual_compiled_data_uq_std, expected_losses_uq_std, decimal=3)


@pytest.fixture
def synthetic_electrical_plant():
    def make_plant(meter_frequency, *, incomplete_meter_day=False):
        # Three complete months, including a leap February. Two turbines each
        # produce 60 kW (10 kWh per ten-minute interval); meter records 98%.
        times = pd.date_range("2024-01-01", "2024-04-01", freq="10min", inclusive="left")
        scada = pd.DataFrame(
            {"time": times.repeat(2), "asset_id": ["T1", "T2"] * len(times), "WTUR_W": 60.0}
        )
        meter = pd.Series(19.6, index=times, name="MMTR_SupWh").resample(meter_frequency).sum()
        if incomplete_meter_day:
            meter = meter.drop(pd.Timestamp("2024-02-10 12:00"))
        return PlantData(
            analysis_type="ElectricalLosses",
            metadata={
                "scada": {"frequency": "10min"},
                "meter": {"frequency": meter_frequency},
                "reanalysis": {"era5": {}, "merra2": {}},
            },
            scada=scada,
            meter=meter.rename_axis("time").reset_index(),
        )

    return make_plant


@pytest.mark.parametrize("frequency", ["10min", "h", "D", "MS", "1MS", "ME", "1ME"])
def test_electrical_losses_meter_frequency(synthetic_electrical_plant, frequency):
    plant = synthetic_electrical_plant(frequency)
    analysis = ElectricalLosses(plant, UQ=False, uncertainty_correction_threshold=0.95)
    analysis.run()

    npt.assert_allclose(analysis.electrical_losses, 0.02, atol=1e-10)
    npt.assert_allclose(analysis.total_turbine_energy, 91 * 24 * 120)
    npt.assert_allclose(analysis.total_meter_energy, 91 * 24 * 120 * 0.98)
    if frequency in ("MS", "1MS", "ME", "1ME"):
        assert analysis.monthly_meter
        assert len(analysis.combined_energy) == 3
        assert analysis.combined_energy.index.equals(plant.meter.index)
    else:
        assert not analysis.monthly_meter
        assert len(analysis.combined_energy) == 91


def test_electrical_losses_meter_missing_hour(synthetic_electrical_plant):
    plant = synthetic_electrical_plant("h", incomplete_meter_day=True)
    analysis = ElectricalLosses(plant, UQ=False, uncertainty_correction_threshold=0.95)
    analysis.run()

    assert pd.Timestamp("2024-02-10") not in analysis.combined_energy.index
    assert len(analysis.combined_energy) == 90
    npt.assert_allclose(analysis.electrical_losses, 0.02, atol=1e-10)
    npt.assert_allclose(analysis.total_turbine_energy, 90 * 24 * 120)
