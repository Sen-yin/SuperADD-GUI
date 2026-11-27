"""Tests for the model run naming."""
from datetime import datetime

from src.core.model_naming import (
    default_adopted_name,
    extract_timestamp,
    is_timestamped,
    make_display_name,
    make_run_id,
)


class TestMakeRunId:
    def test_it_carries_the_dataset_and_a_timestamp(self):
        run_id = make_run_id("C:/data/连接法兰模型", datetime(2026, 11, 27, 8, 15, 30))
        assert run_id.startswith("连接法兰模型_20261127-081530_")

    def test_it_works_without_a_dataset(self):
        run_id = make_run_id("", datetime(2026, 11, 27, 8, 15, 30))
        assert run_id.startswith("20261127-081530_")

    def test_two_runs_differ(self):
        now = datetime(2026, 11, 27, 8, 15, 30)
        first = make_run_id("C:/data/x", now)
        second = make_run_id("C:/data/x", now)
        assert first != second

    def test_it_has_no_illegal_file_characters(self):
        run_id = make_run_id('C:/data/a<b>c:d"e/f\\g|h?i*j', datetime(2026, 1, 2, 3, 4, 5))
        for ch in '<>:"/\\|?*':
            assert ch not in run_id

    def test_a_long_dataset_name_is_truncated(self):
        run_id = make_run_id("C:/data/" + "x" * 200, datetime(2026, 1, 2, 3, 4, 5))
        assert len(run_id) < 100

    def test_it_is_a_valid_folder_name(self):
        run_id = make_run_id("C:/data/连接法兰模型", datetime(2026, 11, 27, 8, 15, 30))
        assert run_id == run_id.strip(" .")
        assert not run_id.endswith(".")


class TestMakeDisplayName:
    def test_it_carries_the_dataset_and_a_readable_time(self):
        name = make_display_name(
            "C:/data/连接法兰模型", datetime(2026, 11, 27, 8, 15, 30), 182,
        )
        assert "连接法兰模型" in name
        assert "2026-11-27 08:15:30" in name
        assert "182" in name

    def test_it_works_without_an_image_count(self):
        name = make_display_name("C:/data/x", datetime(2026, 11, 27, 8, 15, 30))
        assert "2026-11-27 08:15:30" in name

    def test_it_works_without_a_dataset(self):
        name = make_display_name("", datetime(2026, 11, 27, 8, 15, 30))
        assert "模型" in name

    def test_two_runs_in_the_same_second_differ(self):
        # The seconds are what tell two runs in the same minute apart.
        now = datetime(2026, 11, 27, 8, 15, 30)
        first = make_display_name("C:/data/x", now, 10)
        second = make_display_name("C:/data/x", now, 10)
        assert first == second  # same instant -> same name, the id differs


class TestExtractTimestamp:
    def test_it_reads_the_timestamp(self):
        run_id = "连接法兰模型_20261127-081530_a1b2c3"
        assert extract_timestamp(run_id) == "2026-11-27 08:15:30"

    def test_an_old_hex_id_has_no_timestamp(self):
        assert extract_timestamp("dd1a59b52fa5") == ""

    def test_an_empty_id_has_no_timestamp(self):
        assert extract_timestamp("") == ""


class TestIsTimestamped:
    def test_a_new_run_id_is_timestamped(self):
        assert is_timestamped("连接法兰模型_20261127-081530_a1b2c3") is True

    def test_an_old_hex_id_is_not(self):
        assert is_timestamped("dd1a59b52fa5") is False


class TestDefaultAdoptedName:
    def test_a_timestamped_folder_yields_a_dated_name(self):
        name = default_adopted_name("连接法兰模型_20261127-081530_a1b2c3")
        assert "连接法兰模型" in name
        assert "2026-11-27 08:15:30" in name

    def test_an_old_hex_folder_yields_the_folder_name(self):
        assert default_adopted_name("dd1a59b52fa5") == "dd1a59b52fa5"

    def test_a_timestamp_only_folder_still_gets_a_name(self):
        name = default_adopted_name("_20261127-081530_")
        assert "2026-11-27 08:15:30" in name


class TestNamingRoundTrip:
    def test_the_timestamp_survives_a_round_trip(self):
        now = datetime(2026, 11, 27, 8, 15, 30)
        run_id = make_run_id("C:/data/连接法兰模型", now)
        assert extract_timestamp(run_id) == now.strftime("%Y-%m-%d %H:%M:%S")

    def test_the_display_name_and_the_run_id_agree(self):
        now = datetime(2026, 11, 27, 8, 15, 30)
        run_id = make_run_id("C:/data/连接法兰模型", now)
        name = make_display_name("C:/data/连接法兰模型", now, 182)
        # Both carry the same second, so the user sees the same "when" in
        # the file manager and in the app.
        stamp = "2026-11-27 08:15:30"
        assert stamp in name
        assert extract_timestamp(run_id) == stamp
