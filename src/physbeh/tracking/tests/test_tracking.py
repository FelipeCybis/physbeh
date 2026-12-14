import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest

from physbeh.tracking import Tracking


def test_Tracking(tracking: Tracking):
    assert isinstance(tracking, Tracking)
    # no filename was passed
    assert tracking.filename is None
    # no video_filename was passed
    assert tracking.video_filepath is None


def test_fps(tracking: Tracking):
    assert tracking.fps == 50
    with pytest.raises(AttributeError, match="(has no setter|can't set attribute)"):
        tracking.fps = 40  # type: ignore[misc] # we are testing this error...


def test_time(tracking: Tracking):
    # time is the indices times sampling frequency
    time = np.arange(len(tracking.Dataframe)) / tracking.fps
    np.testing.assert_equal(tracking.time, time)
    # cannot be set
    with pytest.raises(AttributeError, match="(has no setter|can't set attribute)"):
        tracking.time = 40  # type: ignore[misc] # we are testing this error...


def test_labels(tracking: Tracking):
    assert all([label in ["body", "neck", "probe"] for label in tracking.labels])


def test_get_index(tracking: Tracking, likelihood: npt.NDArray[np.float64]):
    boolean_index = np.array(likelihood >= tracking.pcutout)
    np.testing.assert_equal(boolean_index, tracking.get_index("body"))

    with_parameter = np.array(likelihood >= 0.4)
    np.testing.assert_equal(with_parameter, tracking.get_index("body", 0.4))


def test_angular_velocity(tracking: Tracking):
    ang_velocity, time, index = tracking.get_angular_velocity(
        label0="neck", label1="probe", smooth=True
    )
    assert ang_velocity.shape == (len(tracking.Dataframe),)
    assert time.shape == ang_velocity.shape
    np.testing.assert_equal(
        index, tracking.get_index("neck") & tracking.get_index("probe")
    )


def test_direction_array_smooth(tracking: Tracking):
    bad = ~tracking.get_index("probe")
    # Neck at the origin and probe to the south-west (y points down in the video),
    # except on the low likelihood frames, where the probe jumps to the east.
    columns = {
        "neck_x": np.zeros(bad.size),
        "neck_y": np.zeros(bad.size),
        "probe_x": np.where(bad, 1.0, -1.0),
        "probe_y": np.where(bad, 0.0, 1.0),
    }
    for name, values in columns.items():
        tracking.Dataframe[name] = pd.Series(values, dtype="pint[px]")

    direction, _, index = tracking.get_direction_array(smooth=True)
    np.testing.assert_equal(index, ~bad)
    # Neither the bad frames nor the edges of the array drag the smoothed direction.
    np.testing.assert_allclose(direction[index], 225)
    # A head that does not turn has no angular velocity.
    ang_velocity = tracking.get_angular_velocity(smooth=True)[0]
    np.testing.assert_allclose(ang_velocity[index], 0, atol=1e-9)


def test_speed_smooth(tracking: Tracking, rng: np.random.Generator):
    frames = np.arange(tracking.nframes)

    def set_body(x, y):
        tracking.Dataframe["body_x"] = pd.Series(x, dtype="pint[px]")
        tracking.Dataframe["body_y"] = pd.Series(y, dtype="pint[px]")

    # A still animal, with tracking jitter on its position.
    jitter = rng.normal(scale=0.4, size=(2, frames.size))
    set_body(100 + jitter[0], 100 + jitter[1])
    raw = tracking.get_speed("body", smooth=False)[0]
    smooth = tracking.get_speed("body", smooth=True)[0]
    # The smoothing removes the jitter. It cannot if it comes after the norm.
    assert np.median(smooth) < 0.1 * np.median(raw)

    # An animal that moves 3 px in x and 4 px in y on each frame keeps its speed.
    set_body(3.0 * frames, 4.0 * frames)
    speed = tracking.get_speed("body", smooth=True)[0]
    np.testing.assert_allclose(speed[200:300], 5 * tracking.fps)


def test_mock_methods(tracking: Tracking):
    tracking.get_direction_array()
    tracking.get_position_x("body")
    tracking.get_position_y("body")
    tracking.get_proximity_from_corner()
    tracking.get_proximity_from_center()
    tracking.get_speed("body")
    tracking.get_proximity_from_wall()
    tracking.get_acceleration()
    tracking.get_angular_acceleration()
