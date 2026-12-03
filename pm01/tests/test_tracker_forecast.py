import os

import torch


def test_sensor_forecast_preserves_available_values_and_reconstructs_missing_ankles(tmp_path, monkeypatch):
    monkeypatch.setenv("PM01_WORK", os.environ.get("PM01_WORK", str(tmp_path)))
    from pm01.forecast_trackers import SensorForecast

    model = SensorForecast()
    stream = torch.ones(2, 10, 49)
    stream[0, -3:, 37:43] = 0
    stream[0, -3:, 31:34] = 0
    stream[1, :, 31:] = 0
    output = model(stream)
    torch.testing.assert_close(output[:, :8, :31], stream[:, 2:, :31])
    torch.testing.assert_close(output[0, :, 31:], torch.ones(10, 18))
    assert torch.isfinite(output).all()
    assert output.shape == (2, 10, 49)
