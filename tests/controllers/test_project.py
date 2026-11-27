"""Tests for the project controller."""
from src.controllers.project import ProjectController


class TestProjectController:
    def test_starts_with_nothing_open(self):
        ctrl = ProjectController()
        assert ctrl.project is None
        assert ctrl.layout is None
        assert ctrl.registry is None

    def test_create_scans_the_dataset(self, tmp_path, dataset_dir):
        root, _train, _heldout = dataset_dir
        ctrl = ProjectController()
        ctrl.create(tmp_path / "proj", "p", root)

        assert ctrl.project is not None
        assert ctrl.layout is not None
        assert len(ctrl.training_images()) == 3

    def test_create_builds_a_registry(self, tmp_path, dataset_dir):
        root, _train, _heldout = dataset_dir
        ctrl = ProjectController()
        ctrl.create(tmp_path / "proj", "p", root)
        assert ctrl.registry is not None
        assert ctrl.registry.models == []

    def test_open_rescans_the_dataset(self, tmp_path, dataset_dir):
        root, _train, _heldout = dataset_dir
        creator = ProjectController()
        creator.create(tmp_path / "proj", "p", root)

        opener = ProjectController()
        opener.open(tmp_path / "proj")
        assert opener.project.config.name == "p"
        assert len(opener.training_images()) == 3

    def test_close_clears_everything(self, tmp_path, dataset_dir):
        root, _train, _heldout = dataset_dir
        ctrl = ProjectController()
        ctrl.create(tmp_path / "proj", "p", root)
        ctrl.close()
        assert ctrl.project is None
        assert ctrl.layout is None
        assert ctrl.registry is None

    def test_refresh_layout_without_a_project_returns_none(self):
        assert ProjectController().refresh_layout() is None

    def test_small_images_are_filtered_out(self, tmp_path, make_image):
        root = tmp_path / "small_dataset"
        make_image(root / "good" / "big.png", size=(1024, 1024))
        make_image(root / "good" / "tiny.png", size=(100, 100))

        ctrl = ProjectController()
        ctrl.create(tmp_path / "proj", "p", root)

        assert len(ctrl.training_images()) == 1
        assert any("过小" in w for w in ctrl.layout.warnings)


class TestDerivedViews:
    def test_normal_paths_are_the_training_set(self, tmp_path, dataset_dir):
        root, train, _heldout = dataset_dir
        ctrl = ProjectController()
        ctrl.create(tmp_path / "proj", "p", root)

        assert ctrl.normal_paths() == {str(p) for p in train}

    def test_all_images_covers_train_and_holdout(self, tmp_path, dataset_dir):
        root, train, heldout = dataset_dir
        ctrl = ProjectController()
        ctrl.create(tmp_path / "proj", "p", root)

        assert len(ctrl.all_images()) == len(train) + len(heldout)

    def test_anomaly_path_set_is_empty_for_a_split_layout(self, tmp_path, dataset_dir):
        root, _train, _heldout = dataset_dir
        ctrl = ProjectController()
        ctrl.create(tmp_path / "proj", "p", root)
        assert ctrl.anomaly_path_set() == set()

    def test_anomaly_paths_are_reported(self, tmp_path, make_image):
        root = tmp_path / "labelled"
        make_image(root / "正常" / "a.png")
        make_image(root / "异常" / "b.png")

        ctrl = ProjectController()
        ctrl.create(tmp_path / "proj", "p", root)
        assert len(ctrl.anomaly_path_set()) == 1

    def test_views_are_empty_without_a_project(self):
        ctrl = ProjectController()
        assert ctrl.training_images() == []
        assert ctrl.holdout_images() == []
        assert ctrl.anomaly_images() == []
        assert ctrl.all_images() == []
        assert ctrl.normal_paths() == set()
