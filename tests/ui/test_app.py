"""Tests for the main window — the composition root."""
import json
from pathlib import Path

import pytest


@pytest.fixture
def window(qapp, tmp_path):
    """A MainWindow with an isolated config file."""
    from src.app import MainWindow

    win = MainWindow(config_path=tmp_path / "config.json")
    yield win
    win.close()


class TestMainWindow:
    def test_constructs(self, window):
        assert window is not None

    def test_has_five_tabs(self, window):
        assert window.tab_widget.count() == 5

    @staticmethod
    def _labels(window):
        """The visible label of every tab."""
        return [
            window.tab_widget.tabText(i)
            for i in range(window.tab_widget.count())
        ]

    def test_tabs_are_labelled_in_workflow_order(self, window):
        labels = self._labels(window)
        assert labels == ["欢迎", "数据", "训练", "测试", "模型"]

    def test_there_is_no_results_tab(self, window):
        """The test bench replaced the results page."""
        assert "结果" not in self._labels(window)

    def test_there_is_no_detection_toolbar(self, window):
        """The top-right detection controls were removed."""
        assert not hasattr(window, "_btn_detect_all")
        assert not hasattr(window, "_btn_rethreshold")
        assert not hasattr(window, "_threshold_spin")


class TestMainWindowIntegration:
    def test_populates_the_dataset(self, window, tmp_path, dataset_dir):
        root, train, heldout = dataset_dir
        window._project_ctrl.create(tmp_path / "proj", "p", root)
        window._after_project_changed()

        visible = window._dataset_panel.visible_paths()
        assert len(visible) == len(train) + len(heldout)

    def test_populates_the_models_view(self, window, tmp_path, dataset_dir):
        from src.core.model_registry import ModelInfo

        root, _train, _heldout = dataset_dir
        window._project_ctrl.create(tmp_path / "proj", "p", root)
        window._project_ctrl.registry.add(ModelInfo(run_id="m1", name="first"))
        window._after_project_changed()

        assert window._models_panel.model_info("m1") is not None

    def test_the_train_view_receives_the_dataset_summary(
        self, window, tmp_path, dataset_dir
    ):
        root, _train, _heldout = dataset_dir
        window._project_ctrl.create(tmp_path / "proj", "p", root)
        window._after_project_changed()

        expected = tmp_path / "proj" / "models" / "latest"
        assert window._train_panel.output_dir() == expected

    def test_a_project_without_a_dataset_leaves_the_views_empty(self, window, tmp_path):
        window._project_ctrl.create(tmp_path / "proj", "p", "")
        window._after_project_changed()
        assert window._dataset_panel.visible_paths() == []

    def test_the_test_view_receives_the_registry(self, window, tmp_path, dataset_dir):
        from src.core.model_registry import ModelInfo

        root, _train, _heldout = dataset_dir
        window._project_ctrl.create(tmp_path / "proj", "p", root)
        window._project_ctrl.registry.add(
            ModelInfo(run_id="m1", name="first", threshold=0.6)
        )
        window._after_project_changed()

        assert window._test_panel.set_selected_model("m1") is True
        assert window._test_panel.selected_model_id() == "m1"

    def test_the_test_view_falls_back_to_the_model_threshold(
        self, window, tmp_path, dataset_dir
    ):
        from src.core.model_registry import ModelInfo

        root, _train, _heldout = dataset_dir
        window._project_ctrl.create(tmp_path / "proj", "p", root)
        window._project_ctrl.registry.add(
            ModelInfo(run_id="m1", name="first", threshold=0.6)
        )
        window._after_project_changed()
        window._test_panel.set_selected_model("m1")

        assert window._test_panel.threshold() == pytest.approx(0.6)


class TestTrainingRegistersTheModel:
    """A trained model must show up on the test page.

    The training controller needs the project's registry to write into.
    If the window forgets to hand it over, the model is trained but never
    registered — and the user sees an empty model dropdown.
    """

    def test_the_train_controller_gets_the_registry(self, window, tmp_path):
        window._project_ctrl.create(tmp_path / "proj", "p", "")
        window._after_project_changed()

        assert window._train_ctrl._registry is window._project_ctrl.registry

    def test_a_trained_model_becomes_selectable(self, window, tmp_path):
        """End-to-end: train, then the model is on the test page."""
        window._project_ctrl.create(tmp_path / "proj", "p", "")
        window._after_project_changed()

        # Stand in for the training worker finishing.
        class _StubModel:
            threshold = 0.77

            def to_dict(self):
                return {}

        info = window._train_ctrl.register_result(_StubModel(), tmp_path)
        assert info is not None

        window._models_panel.set_registry(window._project_ctrl.registry)
        window._test_panel.set_registry(window._project_ctrl.registry)

        assert window._test_panel.set_selected_model(info.run_id) is True
        assert window._test_panel.selected_model_id() == info.run_id

    def test_the_registry_actually_persists_the_model(self, window, tmp_path):
        """The registered model must survive a reload from disk."""
        from src.core.model_registry import ModelRegistry

        window._project_ctrl.create(tmp_path / "proj", "p", "")
        window._after_project_changed()

        class _StubModel:
            threshold = 0.77

            def to_dict(self):
                return {}

        info = window._train_ctrl.register_result(_StubModel(), tmp_path)

        reloaded = ModelRegistry(window._project_ctrl.registry.models_dir)
        reloaded.load()
        assert [m.run_id for m in reloaded.models] == [info.run_id]

    def test_the_test_view_reports_when_no_model_exists(self, window, tmp_path):
        """An empty registry must explain itself, not just look broken."""
        window._project_ctrl.create(tmp_path / "proj", "p", "")
        window._after_project_changed()

        assert window._test_panel.selected_model_id() == ""
        assert window._test_panel._model_combo.isEnabled() is False
        assert window._test_panel._empty_hint.isHidden() is False

    def test_picking_a_model_in_the_models_tab_selects_it_for_testing(
        self, window, tmp_path
    ):
        """Double-clicking a model row picks it on the test bench."""
        from src.core.model_registry import ModelInfo

        window._project_ctrl.create(tmp_path / "proj", "p", "")
        window._project_ctrl.registry.add(
            ModelInfo(run_id="m1", name="first", threshold=0.6)
        )
        window._project_ctrl.registry.add(
            ModelInfo(run_id="m2", name="second", threshold=0.4)
        )
        window._after_project_changed()

        window._on_model_selected("m2")

        assert window._test_panel.selected_model_id() == "m2"


class TestProjectLayout:
    """The project folder and the dataset folder must stay separate."""

    def test_a_dataset_folder_without_images_is_detected(self, window, tmp_path):
        empty = tmp_path / "empty"
        empty.mkdir()
        assert window._dataset_has_images(empty) is False

    def test_a_folder_with_images_is_detected(self, window, tmp_path):
        from PIL import Image

        folder = tmp_path / "images"
        folder.mkdir()
        Image.new("RGB", (700, 700)).save(folder / "a.png")
        assert window._dataset_has_images(folder) is True

    def test_images_are_found_in_nested_folders(self, window, tmp_path):
        from PIL import Image

        folder = tmp_path / "train" / "good"
        folder.mkdir(parents=True)
        Image.new("RGB", (700, 700)).save(folder / "a.png")
        assert window._dataset_has_images(tmp_path / "train") is True

    def test_the_model_output_never_lands_in_the_dataset(
        self, window, tmp_path, dataset_dir
    ):
        """A custom output folder inside the dataset is redirected."""
        root, _train, _heldout = dataset_dir
        window._project_ctrl.create(tmp_path / "proj", "p", root)
        window._after_project_changed()

        inside_dataset = Path(root) / "models"
        chosen = window._safe_output_dir(inside_dataset)

        assert chosen == tmp_path / "proj" / "models" / "latest"

    def test_the_dataset_folder_itself_is_redirected(
        self, window, tmp_path, dataset_dir
    ):
        root, _train, _heldout = dataset_dir
        window._project_ctrl.create(tmp_path / "proj", "p", root)
        window._after_project_changed()

        chosen = window._safe_output_dir(Path(root))
        assert chosen == tmp_path / "proj" / "models" / "latest"

    def test_an_output_folder_outside_the_dataset_is_kept(
        self, window, tmp_path, dataset_dir
    ):
        root, _train, _heldout = dataset_dir
        window._project_ctrl.create(tmp_path / "proj", "p", root)
        window._after_project_changed()

        outside = tmp_path / "elsewhere"
        assert window._safe_output_dir(outside) == outside

    def test_the_dataset_folder_itself_counts_as_inside(self, window, tmp_path):
        dataset = tmp_path / "data"
        dataset.mkdir()
        assert window._project_inside_dataset(dataset, dataset) is True

    def test_a_nested_project_counts_as_inside(self, window, tmp_path):
        """The mistake the user actually made: project inside the dataset."""
        dataset = tmp_path / "data"
        nested = dataset / "train" / "good"
        nested.mkdir(parents=True)
        assert window._project_inside_dataset(dataset, nested) is True

    def test_a_sibling_project_is_not_inside(self, window, tmp_path):
        dataset = tmp_path / "data"
        dataset.mkdir()
        sibling = tmp_path / "data_project"
        sibling.mkdir()
        assert window._project_inside_dataset(dataset, sibling) is False

    def test_a_folder_that_merely_shares_a_prefix_is_not_inside(
        self, window, tmp_path
    ):
        """``data`` and ``data_project`` are different folders."""
        dataset = tmp_path / "data"
        dataset.mkdir()
        sibling = tmp_path / "data_project"
        sibling.mkdir()
        assert window._project_inside_dataset(dataset, sibling) is False


class TestTheReportIsNotPoppedUp:
    """Training must not interrupt the user with a modal dialog.

    The report is still written to disk and is still reachable from the
    training page and the models page — but a dialog that appears on its
    own, on top of the page the user is already looking at, is an
    interruption rather than a help.
    """

    def test_finishing_a_training_does_not_open_a_dialog(
        self, window, tmp_path, monkeypatch
    ):
        window._project_ctrl.create(tmp_path / "proj", "p", "")
        window._after_project_changed()

        opened = []
        monkeypatch.setattr(
            "src.app.TrainingReportDialog",
            lambda *args, **kwargs: opened.append(args) or None,
        )

        class _StubModel:
            threshold = 0.77

            def to_dict(self):
                return {}

        info = window._train_ctrl.register_result(_StubModel(), tmp_path)
        assert info is not None

        window._on_training_finished(
            {
                "model": _StubModel(),
                "output_dir": str(tmp_path),
                "history": [],
                "duration": 1.0,
            }
        )

        assert opened == []

    def test_the_report_is_still_attached_to_the_training_page(
        self, window, tmp_path
    ):
        """The button on the training page still opens the report."""
        window._project_ctrl.create(tmp_path / "proj", "p", "")
        window._after_project_changed()

        class _StubModel:
            threshold = 0.77

            def to_dict(self):
                return {}

        info = window._train_ctrl.register_result(_StubModel(), tmp_path)
        assert info is not None

        window._on_training_finished(
            {
                "model": _StubModel(),
                "output_dir": str(tmp_path),
                "history": [],
                "duration": 1.0,
            }
        )

        assert window._train_panel._report is not None
        assert window._train_panel._btn_report.isEnabled() is True

    def test_the_report_is_still_written_to_disk(self, window, tmp_path):
        """No popup, but the report files are still produced."""
        window._project_ctrl.create(tmp_path / "proj", "p", "")
        window._after_project_changed()

        class _StubModel:
            threshold = 0.77

            def to_dict(self):
                return {}

        info = window._train_ctrl.register_result(_StubModel(), tmp_path)
        assert info is not None

        run_dir = window._project_ctrl.registry.model_dir(info.run_id)
        assert (run_dir / "report.json").exists()
        assert (run_dir / "report.md").exists()


class TestTestResultsAreSaved:
    """A finished test must leave its evidence in the project folder."""

    def test_a_finished_test_is_written_to_the_results_folder(
        self, window, tmp_path
    ):
        from src.core.results import results_dir
        from src.core.types import DetectionResult

        window._project_ctrl.create(tmp_path / "proj", "p", "")
        window._after_project_changed()

        result = DetectionResult(
            image_path=str(tmp_path / "a.png"),
            image_size=(1024, 1024),
            max_score=0.95,
            threshold=0.8,
            is_anomalous=True,
        )
        window._on_test_finished_with_overlay(result, b"\x89PNG fake")

        out = results_dir(tmp_path / "proj")
        assert out.exists()
        assert len(list((out / "images").glob("*.json"))) == 1

    def test_the_save_button_is_enabled_once_a_result_arrives(
        self, window, tmp_path
    ):
        from src.core.types import DetectionResult

        window._project_ctrl.create(tmp_path / "proj", "p", "")
        window._after_project_changed()

        assert window._test_panel._btn_save.isEnabled() is False

        window._test_panel.set_result(
            DetectionResult(
                image_path=str(tmp_path / "a.png"),
                image_size=(1024, 1024),
                max_score=0.95,
                threshold=0.8,
                is_anomalous=True,
            )
        )
        assert window._test_panel._btn_save.isEnabled() is True

    def test_the_session_summary_lists_every_result(self, window, tmp_path):
        from src.core.types import DetectionResult

        window._project_ctrl.create(tmp_path / "proj", "p", "")
        window._after_project_changed()

        for name, score in (("a.png", 0.9), ("b.png", 0.1)):
            window._test_panel.set_result(
                DetectionResult(
                    image_path=str(tmp_path / name),
                    image_size=(1024, 1024),
                    max_score=score,
                    threshold=0.8,
                    is_anomalous=score > 0.8,
                )
            )

        results = window._test_panel.results()
        assert len(results) == 2


class TestRecentProjectRemoval:
    """Right-clicking a recent project offers to forget it."""

    def test_the_entry_has_a_context_menu_policy(self, window):
        from PyQt5.QtCore import Qt

        window._app_config.recent_projects = [str(Path("C:/tmp/proj"))]
        window._welcome.refresh()

        buttons = window._welcome.recent_buttons()
        assert len(buttons) == 1
        assert buttons[0].contextMenuPolicy() == Qt.CustomContextMenu

    def test_removing_an_entry_drops_it_from_the_list(self, window, tmp_path):
        path = str(tmp_path / "proj")
        window._app_config.recent_projects = [path]
        window._welcome.refresh()

        window._on_recent_remove_confirmed(path)

        assert path not in window._app_config.recent_projects

    def test_removing_an_entry_leaves_the_files_alone(self, window, tmp_path):
        """Only the bookmark goes — the project's files must survive."""
        project = tmp_path / "proj"
        project.mkdir()
        (project / "project.json").write_text("{}", encoding="utf-8")

        path = str(project)
        window._app_config.recent_projects = [path]
        window._on_recent_remove_confirmed(path)

        assert (project / "project.json").exists()

    def test_removing_an_unknown_path_is_harmless(self, window):
        window._app_config.recent_projects = ["C:/tmp/other"]
        window._on_recent_remove_confirmed("C:/tmp/missing")
        assert window._app_config.recent_projects == ["C:/tmp/other"]

    def test_the_list_is_rebuilt_after_removal(self, window, tmp_path):
        path = str(tmp_path / "proj")
        window._app_config.recent_projects = [path]
        window._welcome.refresh()
        assert len(window._welcome.recent_buttons()) == 1

        window._on_recent_remove_confirmed(path)

        assert window._welcome.recent_buttons() == []


class TestTheConfigIsWrittenWhereItBelongs:
    """The window must only ever write to its own config file.

    The bug this guards against: the removal handler called
    ``AppConfig.save()`` without a path, which fell back to the global
    ``~/.superadd/config.json``. Every test run — and every tool that
    opened a window — therefore overwrote the real user's settings,
    which is how the recent-project list kept disappearing.
    """

    def test_removing_an_entry_does_not_touch_the_global_config(
        self, window, tmp_path, monkeypatch
    ):
        global_path = tmp_path / "global.json"
        global_path.write_text(
            '{"recent_projects": ["C:/real/user/project"]}', encoding="utf-8"
        )
        monkeypatch.setattr("src.core.config.CONFIG_PATH", global_path)

        window._app_config.recent_projects = ["C:/tmp/some_test_project"]
        window._on_recent_remove_confirmed("C:/tmp/some_test_project")

        data = json.loads(global_path.read_text(encoding="utf-8"))
        assert data["recent_projects"] == ["C:/real/user/project"]

    def test_the_window_writes_to_its_own_config_file(self, window, tmp_path):
        own = tmp_path / "config.json"
        window._app_config.recent_projects = ["C:/tmp/kept"]
        window._save_config()

        data = json.loads(own.read_text(encoding="utf-8"))
        assert data["recent_projects"] == ["C:/tmp/kept"]

    def test_the_global_config_is_never_the_default_target(self, window, tmp_path):
        """The window's own path is never the global default."""
        from src.core.config import CONFIG_PATH

        assert window._config_path != CONFIG_PATH

    def test_opening_a_project_is_persisted_immediately(self, window, tmp_path):
        """The list is written at once, not only when the window closes.

        A crash or a forced quit between opening the project and closing
        the window must not lose the entry.
        """
        project = tmp_path / "proj"
        project.mkdir()
        (project / "project.json").write_text("{}", encoding="utf-8")

        window._open_project_path(str(project))

        saved = json.loads(window._config_path.read_text(encoding="utf-8"))
        assert str(project) in saved["recent_projects"]

    def test_opening_a_project_updates_the_welcome_list(self, window, tmp_path):
        project = tmp_path / "proj"
        project.mkdir()
        (project / "project.json").write_text("{}", encoding="utf-8")

        window._open_project_path(str(project))

        assert len(window._welcome.recent_buttons()) == 1
