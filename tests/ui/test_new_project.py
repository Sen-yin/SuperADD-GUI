"""Tests for the new-project dialog and the auto-generated project files."""
import json

import pytest

from src.ui.views.new_project import NewProjectDialog, sanitize_project_name


@pytest.fixture
def dataset(tmp_path):
    """A dataset folder with a few images."""
    from PIL import Image

    root = tmp_path / "连接法兰模型"
    good = root / "train" / "good"
    good.mkdir(parents=True)
    for i in range(3):
        Image.new("RGB", (700, 700)).save(good / f"s{i:04d}.png")
    return root


@pytest.fixture
def location(tmp_path):
    """An empty folder to hold the new project."""
    folder = tmp_path / "projects"
    folder.mkdir()
    return folder


class TestSanitizeProjectName:
    def test_keeps_a_normal_name(self):
        assert sanitize_project_name("连接法兰模型") == "连接法兰模型"

    def test_replaces_illegal_characters(self):
        assert sanitize_project_name("a/b:c*d") == "a_b_c_d"

    def test_strips_trailing_dots_and_spaces(self):
        assert sanitize_project_name("name.  ") == "name"

    def test_falls_back_for_an_empty_name(self):
        assert sanitize_project_name("   ") == "项目"

    def test_falls_back_when_everything_is_illegal(self):
        assert sanitize_project_name("///") == "项目"

    def test_escapes_a_reserved_name(self):
        assert sanitize_project_name("CON") != "CON"

    def test_a_reserved_name_stays_usable(self):
        assert "CON" in sanitize_project_name("CON")


class TestNewProjectDialog:
    def test_starts_empty(self, qapp):
        dialog = NewProjectDialog()
        assert dialog.is_valid() is False

    def test_the_location_defaults_to_the_dataset_parent(
        self, qapp, dataset, location
    ):
        dialog = NewProjectDialog()
        dialog._dataset_edit.setText(str(dataset))
        dialog._location_edit.setText(str(location))

        assert dialog.is_valid() is True

    def test_the_name_defaults_to_the_dataset_folder_name(
        self, qapp, dataset
    ):
        dialog = NewProjectDialog()
        dialog._dataset_edit.setText(str(dataset))
        assert dialog._name_edit.text() == "连接法兰模型"

    def test_the_project_path_is_generated(self, qapp, dataset, location):
        dialog = NewProjectDialog()
        dialog._dataset_edit.setText(str(dataset))
        dialog._location_edit.setText(str(location))
        dialog._name_edit.setText("我的项目")

        _dataset, name, project_dir = dialog.values()
        assert name == "我的项目"
        assert project_dir == str(location / "我的项目")

    def test_an_empty_dataset_blocks_creation(self, qapp, location):
        dialog = NewProjectDialog()
        dialog._location_edit.setText(str(location))
        assert dialog.is_valid() is False

    def test_a_dataset_without_images_blocks_creation(
        self, qapp, tmp_path, location
    ):
        empty = tmp_path / "empty"
        empty.mkdir()

        dialog = NewProjectDialog()
        dialog._dataset_edit.setText(str(empty))
        dialog._location_edit.setText(str(location))

        assert dialog.is_valid() is False

    def test_a_missing_dataset_blocks_creation(self, qapp, tmp_path, location):
        dialog = NewProjectDialog()
        dialog._dataset_edit.setText(str(tmp_path / "nope"))
        dialog._location_edit.setText(str(location))
        assert dialog.is_valid() is False

    def test_a_missing_location_blocks_creation(self, qapp, dataset):
        dialog = NewProjectDialog()
        dialog._dataset_edit.setText(str(dataset))
        dialog._location_edit.setText("")
        assert dialog.is_valid() is False

    def test_a_project_inside_the_dataset_blocks_creation(
        self, qapp, dataset
    ):
        """The mistake the user made: project nested in the dataset."""
        dialog = NewProjectDialog()
        dialog._dataset_edit.setText(str(dataset))
        dialog._location_edit.setText(str(dataset / "train"))
        dialog._name_edit.setText("项目")

        assert dialog.is_valid() is False

    def test_an_existing_project_blocks_creation(
        self, qapp, dataset, location
    ):
        existing = location / "连接法兰模型"
        existing.mkdir()
        (existing / "project.json").write_text("{}", encoding="utf-8")

        dialog = NewProjectDialog()
        dialog._dataset_edit.setText(str(dataset))
        dialog._location_edit.setText(str(location))

        assert dialog.is_valid() is False

    def test_an_illegal_name_is_sanitized_but_still_creatable(
        self, qapp, dataset, location
    ):
        dialog = NewProjectDialog()
        dialog._dataset_edit.setText(str(dataset))
        dialog._location_edit.setText(str(location))
        dialog._name_edit.setText("a/b")

        assert dialog.is_valid() is True
        _dataset, name, _project = dialog.values()
        assert "/" not in name


class TestGeneratedProjectFiles:
    """Creating a project must produce everything the app needs."""

    def test_the_whole_structure_is_created(self, tmp_path, dataset):
        from src.core.project import ProjectManager

        project = tmp_path / "proj"
        ProjectManager.create(project, "p", str(dataset))

        assert (project / "project.json").exists()
        assert (project / "models").is_dir()
        assert (project / "results").is_dir()
        assert (project / "results" / "latest").is_dir()

    def test_the_registry_is_written(self, tmp_path, dataset):
        from src.core.project import ProjectManager

        project = tmp_path / "proj"
        ProjectManager.create(project, "p", str(dataset))

        registry = project / "models" / "registry.json"
        assert registry.exists()

        payload = json.loads(registry.read_text(encoding="utf-8"))
        assert payload == {"models": []}

    def test_the_configuration_records_the_dataset(self, tmp_path, dataset):
        from src.core.project import ProjectManager

        project = tmp_path / "proj"
        pm = ProjectManager.create(project, "我的项目", str(dataset))

        assert pm.config.name == "我的项目"
        assert pm.config.dataset_dir == str(dataset)

    def test_the_configuration_records_the_layout(self, tmp_path, dataset):
        from src.core.dataset import discover_dataset
        from src.core.project import ProjectManager

        layout = discover_dataset(dataset)
        project = tmp_path / "proj"
        pm = ProjectManager.create(project, "p", str(dataset), layout=layout)

        assert pm.config.train_image_count == 3
        assert pm.config.dataset_summary != ""

    def test_the_configuration_survives_a_reopen(self, tmp_path, dataset):
        from src.core.project import ProjectManager

        project = tmp_path / "proj"
        ProjectManager.create(project, "我的项目", str(dataset))

        reopened = ProjectManager.open(project)
        assert reopened.config.name == "我的项目"
        assert reopened.config.dataset_dir == str(dataset)

    def test_a_corrupt_count_does_not_break_the_open(self, tmp_path, dataset):
        from src.core.project import ProjectManager

        project = tmp_path / "proj"
        ProjectManager.create(project, "p", str(dataset))

        config_path = project / "project.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        payload["train_image_count"] = "not a number"
        config_path.write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8"
        )

        reopened = ProjectManager.open(project)
        assert reopened.config.train_image_count == 0
