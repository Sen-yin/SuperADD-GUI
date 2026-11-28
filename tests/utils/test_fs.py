"""Tests for the filesystem helpers."""

import pytest

from src.utils.fs import (
    count_images,
    ensure_dir,
    human_size,
    iter_images,
    read_json,
    unique_path,
    write_json,
)


class TestEnsureDir:
    def test_creates_the_directory(self, tmp_path):
        p = ensure_dir(tmp_path / "a" / "b")
        assert p.is_dir()

    def test_is_idempotent(self, tmp_path):
        p = ensure_dir(tmp_path / "a")
        assert ensure_dir(p) == p


class TestJsonHelpers:
    def test_write_then_read(self, tmp_path):
        path = tmp_path / "data.json"
        write_json(path, {"key": "value"})
        assert read_json(path) == {"key": "value"}

    def test_write_creates_parent_directories(self, tmp_path):
        path = tmp_path / "x" / "y" / "data.json"
        write_json(path, [])
        assert path.exists()

    def test_read_missing_returns_none(self, tmp_path):
        assert read_json(tmp_path / "missing.json") is None

    def test_read_corrupt_returns_none(self, tmp_path):
        path = tmp_path / "bad.json"
        path.write_text("{not json", encoding="utf-8")
        assert read_json(path) is None

    def test_unicode_is_preserved(self, tmp_path):
        path = tmp_path / "cn.json"
        write_json(path, {"名称": "正常"})
        assert "正常" in path.read_text(encoding="utf-8")
        assert read_json(path)["名称"] == "正常"

    def test_the_write_leaves_no_temporary_file(self, tmp_path):
        path = tmp_path / "data.json"
        write_json(path, {"key": "value"})
        assert [p.name for p in tmp_path.iterdir()] == ["data.json"]

    def test_the_previous_file_survives_a_failed_write(self, tmp_path, monkeypatch):
        """A write that blows up must not leave a truncated file behind."""
        path = tmp_path / "data.json"
        write_json(path, {"key": "old"})

        def boom(*args, **kwargs):
            raise OSError("disk full")

        monkeypatch.setattr("src.utils.fs.os.replace", boom)
        with pytest.raises(OSError):
            write_json(path, {"key": "new"})

        assert read_json(path) == {"key": "old"}
        assert not (tmp_path / "data.json.tmp").exists()

    def test_the_write_replaces_an_existing_file(self, tmp_path):
        path = tmp_path / "data.json"
        write_json(path, {"key": "old"})
        write_json(path, {"key": "new"})
        assert read_json(path) == {"key": "new"}


class TestIterImages:
    def test_finds_images(self, tmp_path, make_image):
        make_image(tmp_path / "a.png")
        make_image(tmp_path / "b.jpg")
        (tmp_path / "notes.txt").write_text("x", encoding="utf-8")

        found = list(iter_images(tmp_path))
        assert len(found) == 2

    def test_non_recursive_by_default(self, tmp_path, make_image):
        make_image(tmp_path / "top.png")
        make_image(tmp_path / "sub" / "deep.png")

        assert len(list(iter_images(tmp_path))) == 1
        assert len(list(iter_images(tmp_path, recursive=True))) == 2

    def test_missing_folder_yields_nothing(self, tmp_path):
        assert list(iter_images(tmp_path / "nope")) == []

    def test_results_are_sorted(self, tmp_path, make_image):
        make_image(tmp_path / "c.png")
        make_image(tmp_path / "a.png")
        make_image(tmp_path / "b.png")

        names = [p.name for p in iter_images(tmp_path)]
        assert names == sorted(names)

    def test_count_images(self, tmp_path, make_image):
        make_image(tmp_path / "a.png")
        make_image(tmp_path / "sub" / "b.png")
        assert count_images(tmp_path) == 2


class TestUniquePath:
    def test_free_path_is_returned_as_is(self, tmp_path):
        p = tmp_path / "new.png"
        assert unique_path(p) == p

    def test_existing_path_gets_a_suffix(self, tmp_path):
        p = tmp_path / "taken.png"
        p.write_text("x", encoding="utf-8")
        result = unique_path(p)
        assert result != p
        assert result.name == "taken (1).png"


class TestHumanSize:
    def test_bytes(self):
        assert human_size(512) == "512 B"

    def test_megabytes(self):
        assert "MB" in human_size(5 * 1024 * 1024)

    def test_gigabytes(self):
        assert "GB" in human_size(3 * 1024 ** 3)
