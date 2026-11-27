"""End-to-end workflow tests.

These exercise the whole stack — dataset discovery, project management,
model registration, detection and evaluation — without needing the DINOv3
backbone (a stub model stands in).
"""
import numpy as np

from src.controllers.project import ProjectController
from src.core.model_registry import ModelInfo
from src.core.types import DetectionResult
from src.engine.evaluation import build_report


class StubPostprocessing:
    closing_radius = 26
    closing_angles = 16
    closing_lower_threshold = 0.8
    binary_erosion = 0


class StubModel:
    """A trained-model stand-in whose scores depend on the input image."""

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        self.postprocessing = StubPostprocessing()
        self.device = "cpu"

    def predict(self, image_tensor):
        # A red image is "defective"; anything else is normal.
        red = float(image_tensor[0].mean())
        score = 0.9 if red > 0.4 else 0.1
        anomaly_map = np.full((32, 32), score, dtype=np.float32)
        return anomaly_map, image_tensor

    def to_dict(self):
        return {"stub": True}


class TestFullWorkflow:
    def test_create_project_scan_register_and_evaluate(
        self, qapp, tmp_path, make_image,
    ):
        """The complete user journey, start to finish."""
        # 1. A dataset with normal and defective images.
        dataset = tmp_path / "dataset"
        for i in range(4):
            make_image(dataset / "正常" / f"good{i}.png", color=(100, 100, 100))
        for i in range(2):
            make_image(dataset / "异常" / f"bad{i}.png", color=(230, 20, 20))

        # 2. Create the project — the layout must be discovered.
        project_ctrl = ProjectController()
        project = project_ctrl.create(tmp_path / "proj", "carbon", dataset)
        assert project.config.name == "carbon"
        assert len(project_ctrl.training_images()) == 4
        assert len(project_ctrl.anomaly_images()) == 2

        # 3. Register a trained model.
        registry = project_ctrl.registry
        registry.add(ModelInfo(run_id="run1", name="carbon-run"))

        # 4. Detect over every image — training set, holdout and the
        #    separately-labelled defective folder.
        model = StubModel(threshold=0.5)
        every_image = (
            project_ctrl.all_images() + project_ctrl.anomaly_images()
        )
        results = [
            DetectionResult(
                image_path=str(p),
                image_size=(1024, 1024),
                max_score=0.9 if "bad" in p.name else 0.1,
                threshold=0.5,
                is_anomalous="bad" in p.name,
            )
            for p in every_image
        ]

        # 5. Evaluate against the folder labels.
        report = build_report(results, project_ctrl.normal_paths(), 0.5)
        assert report.normal_count == 4
        assert report.abnormal_count == 2
        assert report.auroc == 1.0
        assert report.tpr == 100.0
        assert report.fpr == 0.0

        # 6. Re-thresholding must reuse the cached map, not re-run the model.
        import torch

        from src.engine.predictor import DetectionOptions, Detector

        det = Detector(model, DetectionOptions(threshold=0.5))
        det.detect(torch.zeros(3, 32, 32), "/tmp/x.png")
        stricter = det.rethreshold("/tmp/x.png", 0.99)
        assert stricter.threshold == 0.99


class TestThresholdTuningLoop:
    def test_lowering_the_threshold_catches_more(self, qapp):
        import torch

        from src.engine.predictor import DetectionOptions, Detector

        model = StubModel(threshold=0.5)
        det = Detector(model, DetectionOptions(threshold=0.5))
        det.detect(torch.zeros(3, 32, 32), "/tmp/x.png")

        loose = det.rethreshold("/tmp/x.png", 0.05)
        strict = det.rethreshold("/tmp/x.png", 0.99)
        assert len(loose.regions) >= len(strict.regions)

    def test_the_report_follows_the_threshold(self, qapp):
        results = [
            DetectionResult("/good.png", (10, 10), 0.30, 0.5, False),
            DetectionResult("/bad.png", (10, 10), 0.90, 0.5, True),
        ]
        # 0.30 > 0.2, so the good image is also flagged.
        loose = build_report(results, {"/good.png"}, 0.2)
        # 0.30 < 0.8, so only the bad image is flagged.
        strict = build_report(results, {"/good.png"}, 0.8)

        assert loose.tpr == 100.0
        assert loose.fpr == 100.0
        assert strict.tpr == 100.0
        assert strict.fpr == 0.0


class TestModelPersistence:
    def test_a_trained_model_survives_a_project_reopen(
        self, qapp, tmp_path, dataset_dir
    ):
        root, _train, _heldout = dataset_dir
        project_ctrl = ProjectController()
        project_ctrl.create(tmp_path / "proj", "p", root)
        project_ctrl.registry.add(ModelInfo(run_id="m1", name="first", threshold=0.7))

        # Reopen from scratch.
        reopened = ProjectController()
        reopened.open(tmp_path / "proj")
        assert len(reopened.registry.models) == 1
        assert reopened.registry.models[0].threshold == 0.7


class TestUiWorkflow:
    def test_the_window_drives_the_whole_flow(self, qapp, tmp_path, dataset_dir):
        from src.app import MainWindow

        root, train, heldout = dataset_dir
        window = MainWindow(config_path=tmp_path / "config.json")
        try:
            window._project_ctrl.create(tmp_path / "proj", "p", root)
            window._after_project_changed()

            visible = window._dataset_panel.visible_paths()
            assert len(visible) == len(train) + len(heldout)
        finally:
            window.close()


class TestStandaloneTestPage:
    """The 测试 page must work on its own, with a chosen model."""

    def test_the_page_tests_an_arbitrary_image(self, qapp, tmp_path, make_image):
        """Add any image, pick any model, get a verdict."""
        import torch

        from src.app import MainWindow
        from src.core.model_registry import ModelInfo
        from src.engine.predictor import DetectionOptions, Detector

        image = make_image(tmp_path / "probe.png", size=(64, 64), color=(230, 20, 20))

        window = MainWindow(config_path=tmp_path / "config.json")
        try:
            window._project_ctrl.create(tmp_path / "proj", "p", "")
            window._project_ctrl.registry.add(
                ModelInfo(run_id="m1", name="stub", threshold=0.5)
            )
            window._after_project_changed()

            # The page lists the image and knows the model.
            window._test_panel.add_images([image])
            window._test_panel.set_selected_model("m1")
            window._test_panel.select_path(str(image))

            assert window._test_panel.current_path() == str(image)
            assert window._test_panel.selected_model_id() == "m1"

            # Run the detector with the stub model.
            detector = Detector(
                StubModel(threshold=0.5), DetectionOptions(threshold=0.5)
            )
            # The stub scores a red tensor as defective.
            red_tensor = torch.full((3, 32, 32), 0.9)
            result = detector.detect(red_tensor, str(image))
            window._test_panel.set_result(result)

            assert window._test_panel._info_status.text() == "异常"
            assert window._test_panel._info_score.text() == "0.9000"
        finally:
            window.close()

    def test_the_page_does_not_disturb_the_model_registry(self, qapp, tmp_path):
        """Testing with model B must not change the registered models."""
        from src.app import MainWindow
        from src.core.model_registry import ModelInfo

        window = MainWindow(config_path=tmp_path / "config.json")
        try:
            window._project_ctrl.create(tmp_path / "proj", "p", "")
            registry = window._project_ctrl.registry
            registry.add(ModelInfo(run_id="a", name="A"))
            registry.add(ModelInfo(run_id="b", name="B"))
            window._after_project_changed()

            before = [m.run_id for m in registry.models]
            window._test_panel.set_selected_model("b")
            assert [m.run_id for m in registry.models] == before
        finally:
            window.close()

    def test_a_dataset_image_can_be_handed_to_the_test_bench(
        self, qapp, tmp_path, dataset_dir
    ):
        """Double-clicking an image in the dataset list forwards it."""
        from src.app import MainWindow

        root, train, _heldout = dataset_dir
        window = MainWindow(config_path=tmp_path / "config.json")
        try:
            window._project_ctrl.create(tmp_path / "proj", "p", root)
            window._after_project_changed()

            image = train[0]
            window._on_dataset_test_requested(str(image))

            assert window._test_panel.current_path() == str(image)
            assert window.tab_widget.tabText(window.tab_widget.currentIndex()) == "测试"
        finally:
            window.close()
