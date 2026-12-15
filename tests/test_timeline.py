from transcribator_mcp import timeline
from transcribator_mcp.errors import TranscribatorError
from transcribator_mcp.timefmt import format_time, parse_time

import pytest

SEGMENTS = [
    {"start": 0.5, "end": 3.0, "text": "Hello there"},
    {"start": 42.0, "end": 45.0, "text": 'Click "Save"'},
]
SCENES = [0.6, 20.0]


def test_plan_frame_times_merges_close_points():
    assert timeline.plan_frame_times(SEGMENTS, SCENES) == [0.5, 20.0, 42.0]


def test_merge_orders_events_and_picks_nearest_frame():
    frames = [{"time": 0.5, "path": "a.jpg"}, {"time": 20.0, "path": "b.jpg"}, {"time": 42.0, "path": "c.jpg"}]
    events = timeline.merge_timeline(SEGMENTS, SCENES, frames)
    assert [e["t"] for e in events] == [0.5, 0.6, 20.0, 42.0]
    assert [e["kind"] for e in events] == ["speech", "scene", "scene", "speech"]
    assert events[1]["frame"] == "a.jpg"
    assert events[3]["frame"] == "c.jpg"


def test_render_markdown():
    frames = [{"time": 42.0, "path": "c.jpg"}]
    events = timeline.merge_timeline(SEGMENTS[1:], [], frames)
    assert timeline.render_markdown(events) == "0:42 — says: \"Click 'Save'\" — frame: c.jpg"


def test_format_and_parse_time():
    assert format_time(42.9) == "0:42"
    assert format_time(3725) == "1:02:05"
    assert parse_time("1:02:05") == 3725
    assert parse_time("0:42.5") == 42.5
    assert parse_time(7) == 7.0
    with pytest.raises(TranscribatorError):
        parse_time("abc")


def test_thin_times_spreads_evenly():
    times = [float(i) for i in range(100)]
    thinned = timeline.thin_times(times, 10)
    assert len(thinned) == 10 and thinned[0] == 0.0 and thinned[-1] == 99.0
    assert timeline.thin_times(times, 200) == times


def test_far_frame_is_not_attached():
    frames = [{"time": 0.5, "path": "a.jpg"}]
    events = timeline.merge_timeline([{"start": 42.0, "end": 45.0, "text": "late"}], [], frames)
    assert events[0]["frame"] is None
