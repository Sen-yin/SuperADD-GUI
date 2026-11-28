"""Main window — the composition root.

Owns the controllers and the panels, and wires the signals between them.
Business logic lives in the controllers; the panels are pure views.

Layout: a tabbed workspace with a welcome page, plus tabs for the dataset
browser, the standalone test bench, training and the model registry.
"""

from __future__ import annotations

import logging
from pathlib import Path

from PyQt5.QtWidgets import (
    QAction,
    QDialog,
    QFileDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QTabWidget,
)

from src.controllers.project import ProjectController
from src.controllers.test import TestController
from src.controllers.train import TrainController
from src.core.config import CONFIG_PATH, AppConfig
from src.core.results import results_dir, save_result, save_session
from src.core.train_report import load_report
from src.ui.icons import icon
from src.ui.theme import text_style
from src.ui.views.dataset import DatasetPanel
from src.ui.views.models import ModelsPanel
from src.ui.views.new_project import NewProjectDialog
from src.ui.views.report import TrainingReportDialog
from src.ui.views.testing import TestPanel
from src.ui.views.train import TrainPanel
from src.ui.views.welcome import WelcomePage
from src.utils.fs import safe_rmtree

logger = logging.getLogger(__name__)


class MainWindow(QMainWindow):
    """Application main window.

    Business logic is delegated to controllers:
    - ProjectController: create, open, refresh the dataset
    - TrainController: start, stop and register a training run
    - TestController: single-image testing with an explicitly chosen model
    """

    def __init__(self, config_path: Path | str = CONFIG_PATH, parent=None):
        super().__init__(parent)
        self.setWindowTitle("SuperADD · 工业异常检测平台")
        self.resize(1500, 940)

        self._config_path = Path(config_path)
        self._app_config = AppConfig.load(self._config_path)
        geo = self._app_config.window_geometry
        self.setGeometry(geo["x"], geo["y"], geo["width"], geo["height"])

        # ── Controllers ──────────────────────────────────────────────────
        self._project_ctrl = ProjectController()
        self._train_ctrl = TrainController()
        self._test_ctrl = TestController()

        self._init_ui()
        self._setup_menus()

    # ── UI construction ──────────────────────────────────────────────────
    def _init_ui(self) -> None:
        self.tab_widget = QTabWidget()
        self.setCentralWidget(self.tab_widget)

        # ── Welcome ──────────────────────────────────────────────────────
        self._welcome = WelcomePage(self._app_config)
        self._welcome.btn_new.clicked.connect(self._on_new_project)
        self._welcome.btn_open.clicked.connect(self._on_open_project)
        self._welcome.open_requested.connect(self._on_recent_clicked)
        self._welcome.remove_requested.connect(self._on_recent_remove)
        self.tab_widget.addTab(self._welcome, icon("welcome"), "欢迎")

        # ── Dataset ──────────────────────────────────────────────────────
        self._dataset_panel = DatasetPanel()
        self._dataset_panel.test_requested.connect(self._on_dataset_test_requested)
        self.tab_widget.addTab(self._dataset_panel, icon("dataset"), "数据")

        # ── Train ────────────────────────────────────────────────────────
        # The training page comes before the test bench: the normal
        # workflow is to train a model first and then test it.
        self._train_panel = TrainPanel()
        self._train_panel.start_requested.connect(self._on_start_training)
        self._train_panel.cancel_requested.connect(self._on_stop_training)
        self._train_panel.browse_output_requested.connect(
            self._on_browse_output
        )
        self.tab_widget.addTab(self._train_panel, icon("train"), "训练")

        # ── Test ─────────────────────────────────────────────────────────
        # The standalone testing page: pick any image, pick any model,
        # get an answer. Independent of the dataset browser.
        self._test_panel = TestPanel()
        self._test_panel.test_requested.connect(self._on_test_requested)
        self._test_panel.add_files_requested.connect(self._on_test_add_files)
        self._test_panel.add_folder_requested.connect(self._on_test_add_folder)
        self._test_panel.save_requested.connect(self._on_test_save_requested)
        self.tab_widget.addTab(self._test_panel, icon("test"), "测试")

        # ── Models ───────────────────────────────────────────────────────
        self._models_panel = ModelsPanel()
        self._models_panel.model_selected.connect(self._on_model_selected)
        self._models_panel.delete_requested.connect(self._on_delete_model)
        self._models_panel.rename_requested.connect(self._on_rename_model)
        self._models_panel.adopt_requested.connect(self._on_models_adopted)
        self._models_panel.report_requested.connect(self._on_model_report)
        self.tab_widget.addTab(self._models_panel, icon("model"), "模型")

        # ── Status bar ───────────────────────────────────────────────────
        self._project_label = QLabel("未打开项目")
        self._project_label.setStyleSheet(text_style("hint"))
        self.statusBar().addWidget(self._project_label, 1)

        self._status_label = QLabel("就绪")
        self.statusBar().addPermanentWidget(self._status_label)

    def _setup_menus(self) -> None:
        """Build the menu bar."""
        file_menu = self.menuBar().addMenu("文件")

        act_new = QAction(icon("new_project"), "新建项目", self)
        act_new.setShortcut("Ctrl+N")
        act_new.triggered.connect(self._on_new_project)
        file_menu.addAction(act_new)

        act_open = QAction(icon("open_project"), "打开项目", self)
        act_open.setShortcut("Ctrl+O")
        act_open.triggered.connect(self._on_open_project)
        file_menu.addAction(act_open)

        file_menu.addSeparator()

        act_quit = QAction("退出", self)
        act_quit.setShortcut("Ctrl+Q")
        act_quit.triggered.connect(self.close)
        file_menu.addAction(act_quit)

        view_menu = self.menuBar().addMenu("视图")
        for index, name in enumerate(["欢迎", "数据", "训练", "测试", "模型"]):
            action = QAction(name, self)
            action.setShortcut(f"Ctrl+{index + 1}")
            action.triggered.connect(
                lambda _checked=False, label=name: self._goto_tab(label)
            )
            view_menu.addAction(action)

    # ── Project lifecycle ────────────────────────────────────────────────
    def _on_new_project(self) -> None:
        """Create a new project through the new-project dialog.

        The dialog collects the dataset folder, the project name and
        where the project should live, then generates the whole
        project structure on disk — the user never has to
        create folders or files by hand.
        """
        dialog = NewProjectDialog(
            self,
            last_dataset_dir=self._app_config.last_dataset_dir,
        )
        if dialog.exec_() != QDialog.Accepted:
            return

        dataset_dir, name, project_dir = dialog.values()
        if not dataset_dir or not project_dir:
            return

        project_path = Path(project_dir)

        # Guard against a project folder nested in the dataset: that
        # buries project.json and models/ among the user's images.
        if self._project_inside_dataset(Path(dataset_dir), project_path):
            QMessageBox.warning(
                self,
                "项目位置无效",
                "项目文件夹不能放在数据集文件夹里面。"
                "请选择一个数据集之外、单独的空文件夹来存放模型和结果。",
            )
            return

        # The folder may already hold a project — open it
        # rather than overwriting it.
        if (project_path / "project.json").exists():
            answer = QMessageBox.question(
                self,
                "项目已存在",
                f"「{project_path}」已经是一个项目了。\n\n"
                "要打开它吗？",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.Yes,
            )
            if answer == QMessageBox.Yes:
                self._open_project_path(str(project_path))
                return

        try:
            self._project_ctrl.create(project_path, name, dataset_dir)
        except Exception as exc:
            logger.exception("Failed to create project")
            QMessageBox.critical(self, "创建项目失败", str(exc))
            return

        self._app_config.add_recent_project(str(project_path))
        self._app_config.last_dataset_dir = dataset_dir
        self._save_config()
        self._after_project_changed()
        self._welcome.refresh()
        self._goto_tab("数据")
        self._set_status(f"项目已创建：{project_path}")

    @staticmethod
    def _dataset_has_images(folder: Path) -> bool:
        """Whether a folder holds any image, at any depth."""
        from src.utils.fs import iter_images

        try:
            return any(True for _ in iter_images(folder, recursive=True))
        except OSError:
            return False

    @staticmethod
    def _project_inside_dataset(dataset_dir: Path, project_dir: Path) -> bool:
        """Whether the project folder sits inside the dataset folder.

        A project nested in the dataset buries ``project.json`` and
        ``models/`` among the user's images, which is never what was meant.
        """
        dataset = Path(dataset_dir).resolve()
        project = Path(project_dir).resolve()
        return project == dataset or dataset in project.parents

    def _on_open_project(self) -> None:
        """Open an existing project."""
        project_dir = QFileDialog.getExistingDirectory(self, "选择项目目录")
        if not project_dir:
            return
        self._open_project_path(project_dir)

    def _on_recent_clicked(self, path: str) -> None:
        """Open a project from the recent list."""
        self._open_project_path(path)

    def _on_recent_remove(self, path: str) -> None:
        """Forget a recent-project entry.

        Only the bookmark is removed — the project's files on disk are left
        alone. The confirmation says so explicitly, because "删除" on a
        project path is otherwise easy to misread as "delete the project".
        """
        name = Path(path).name or path
        answer = QMessageBox.question(
            self,
            "从最近列表移除",
            f"要把「{name}」从最近项目列表里移除吗？\n\n"
            "只移除列表里的记录，项目文件不会被删除。",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if answer != QMessageBox.Yes:
            return

        self._on_recent_remove_confirmed(path)

    def _on_recent_remove_confirmed(self, path: str) -> None:
        """Drop a recent-project entry and persist the change."""
        name = Path(path).name or path
        if not self._app_config.remove_recent_project(path):
            return

        self._save_config()
        self._welcome.refresh()
        self._set_status(f"已从最近列表移除 {name}")

    def _open_project_path(self, path: str) -> None:
        """Open a project directory, reporting failures."""
        try:
            self._project_ctrl.open(path)
        except Exception as exc:
            logger.exception("Failed to open project")
            QMessageBox.critical(self, "打开项目失败", str(exc))
            return

        self._app_config.add_recent_project(path)
        # Persist right away: the recent list is a promise that the project
        # stays reachable, and a crash or a forced quit before the window
        # closes must not lose it.
        self._save_config()
        self._welcome.refresh()
        self._after_project_changed()
        self._goto_tab("数据")

    def _after_project_changed(self) -> None:
        """Refresh every view after the project changed."""
        project = self._project_ctrl.project
        layout = self._project_ctrl.layout

        if project is not None:
            self._project_label.setText(
                f"项目: {project.config.name or project.project_dir.name}"
                f"  ·  {project.project_dir}"
            )
        else:
            self._project_label.setText("未打开项目")

        # The registry is the single source of truth for trained models.
        # Every consumer has to be re-pointed at it, or a model trained
        # now would be registered somewhere nobody looks.
        registry = self._project_ctrl.registry
        self._train_ctrl.set_registry(registry)
        self._models_panel.set_registry(registry)
        self._test_panel.set_registry(registry)

        if layout is None:
            self._dataset_panel.set_images([])
            self._train_panel.set_dataset("未选择数据集", "", None)
            return

        # Dataset panel.
        self._dataset_panel.set_images(
            self._project_ctrl.all_images(),
            self._project_ctrl.anomaly_path_set(),
        )

        # Train panel.
        output_dir = self._default_output_dir()
        detail = layout.summary()
        if layout.warnings:
            detail += "\n" + "⚠ " + "\n⚠ ".join(layout.warnings[:4])
        self._train_panel.set_dataset(
            layout.description, detail, output_dir
        )

        self._set_status("就绪")

    def _default_output_dir(self) -> Path:
        """Where a newly trained model is written."""
        project = self._project_ctrl.project
        if project is None:
            return Path.cwd()
        return project.models_dir / "latest"

    def _safe_output_dir(self, output_dir: Path) -> Path:
        """Clamp a custom output folder so it never lands in the dataset.

        A model written into the dataset folder ends up next to the user's
        images and is easy to lose. If the chosen folder is inside the
        dataset, the model's own folder under the project is used instead.
        """
        project = self._project_ctrl.project
        if project is None:
            return output_dir

        dataset_dir = project.config.dataset_dir
        if not dataset_dir:
            return output_dir

        try:
            candidate = Path(output_dir).resolve()
            dataset = Path(dataset_dir).resolve()
        except OSError:
            return output_dir

        if candidate == dataset or dataset in candidate.parents:
            logger.info(
                "Output folder %s is inside the dataset; using the project "
                "folder instead",
                candidate,
            )
            return self._default_output_dir()

        return output_dir

    # ── Training ─────────────────────────────────────────────────────────
    def _on_start_training(self, config) -> None:
        """Start a training run."""
        layout = self._project_ctrl.layout
        if layout is None:
            QMessageBox.warning(self, "无法开始", "请先创建或打开项目。")
            return

        if self._train_ctrl.is_running:
            QMessageBox.warning(self, "训练进行中", "已有训练任务正在运行。")
            self._train_panel.set_running(True)
            return

        output_dir = self._train_panel.output_dir()
        if not output_dir.is_absolute():
            output_dir = self._default_output_dir()
        else:
            # Keep the model inside the project. A custom output folder is
            # fine, but it must not be the dataset folder itself — writing
            # model files among the user's images is never what they meant.
            output_dir = self._safe_output_dir(output_dir)
        try:
            worker = self._train_ctrl.start(config, layout, output_dir, parent=self)
        except (OSError, ValueError, RuntimeError) as exc:
            logger.exception("Failed to start training")
            QMessageBox.warning(self, "无法开始训练", str(exc))
            return

        worker.progress.connect(self._train_panel.append_log)
        worker.stage.connect(self._train_panel.update_stage)
        worker.metric.connect(self._train_panel.update_metric)
        worker.finished_ok.connect(self._on_training_finished)
        worker.cancelled.connect(self._on_training_cancelled)
        worker.error.connect(self._on_training_error)

        self._train_panel.set_running(True)
        self._train_panel.reset_progress()
        self._train_panel.append_log(
            f"开始训练：{len(layout.train_images)} 张正常样本 | "
            f"切图 {config.patch_size} | 记忆库 {config.max_database_size}"
        )
        self._set_status("训练中…")
        self._goto_tab("训练")

    def _on_stop_training(self) -> None:
        """Stop a running training."""
        self._train_ctrl.stop()
        self._train_panel.append_log("正在停止训练…")
        self._train_panel.set_status("正在取消…")

    def _on_training_finished(self, payload: dict) -> None:
        """Handle a successful training run."""
        model = payload["model"]
        output_dir = payload["output_dir"]
        history = payload.get("history") or []
        duration = float(payload.get("duration") or 0.0)

        self._train_panel.set_running(False)
        self._train_panel.set_progress(100)
        self._train_panel.set_status("训练完成")
        self._train_panel.append_log(
            f"训练完成！自动阈值 {model.threshold:.4f}，模型已保存到 {output_dir}"
        )

        # ── Evaluate on the hold-out split ───────────────────────────────
        # Without this the user has a model but no idea how good it is.
        self._train_panel.append_log("正在用留出集评估模型…")
        metrics = self._train_ctrl.evaluate_holdout(model)
        if metrics:
            self._train_panel.append_log(
                f"评估完成：AUROC {metrics.get('auroc', 0.0):.4f} | "
                f"检出率 {metrics.get('tpr', 0.0):.1f}% | "
                f"误报率 {metrics.get('fpr', 0.0):.1f}%"
            )
        else:
            self._train_panel.append_log("没有可用的留出集，跳过评估。")

        info = self._train_ctrl.register_result(
            model, output_dir, metrics=metrics, history=history, duration=duration,
        )
        if info is not None:
            # Refresh every view that lists models, so the freshly trained
            # model is immediately selectable on the test page.
            registry = self._project_ctrl.registry
            self._models_panel.set_registry(registry)
            self._models_panel.set_active(info.run_id)
            self._test_panel.set_registry(registry)
            # Pre-select the new model on the test page: the user's next
            # step is almost always to test what they just trained.
            self._test_panel.set_selected_model(info.run_id)
            # The report is attached to the panel so the "查看训练报告"
            # button works, but it is *not* popped up: the user is already
            # looking at the training page, where the live charts and the
            # log tell the story. A modal dialog on top of that is an
            # interruption, not a help.
            self._attach_training_report(info.run_id)
            self._set_status(
                f"训练完成（阈值 {model.threshold:.4f}），已可在测试页使用"
            )
        else:
            self._set_status(f"训练完成（阈值 {model.threshold:.4f}）")

    def _attach_training_report(self, run_id: str) -> None:
        """Load a finished run's report and hand it to the training panel.

        The report is written to disk either way; this only makes it
        available from the training page's "查看训练报告" button.
        """
        registry = self._project_ctrl.registry
        if registry is None:
            return

        report = load_report(registry.model_dir(run_id))
        if report is not None:
            self._train_panel.set_report(report)

    def _on_training_cancelled(self) -> None:
        """Handle a cancelled training run."""
        self._train_panel.set_running(False)
        self._train_panel.set_status("已取消")
        self._train_panel.append_log("训练已取消。")
        self._set_status("训练已取消")

    def _on_training_error(self, message: str) -> None:
        """Handle a failed training run."""
        self._train_panel.set_running(False)
        self._train_panel.set_status("训练失败")
        self._train_panel.append_log(f"训练失败：{message}")
        self._set_status("训练失败")
        QMessageBox.critical(self, "训练失败", message)

    def _on_browse_output(self) -> None:
        """Pick a custom output folder for the next training run."""
        directory = QFileDialog.getExistingDirectory(
            self, "选择模型输出目录", str(self._train_panel.output_dir())
        )
        if directory:
            self._train_panel.set_output_dir(directory)

    # ── Models ───────────────────────────────────────────────────────────
    def _on_models_adopted(self) -> None:
        """Refresh the test page after adopting models from disk."""
        registry = self._project_ctrl.registry
        if registry is None:
            return

        self._test_panel.set_registry(registry)
        self._set_status(f"已导入 {len(registry.models)} 个模型")

    def _on_model_selected(self, run_id: str) -> None:
        """Pick a model for the test bench.

        There is no global "active model" any more — the test page owns the
        model choice. Double-clicking a row in the model list therefore
        selects that model there.
        """
        if not self._test_panel.set_selected_model(run_id):
            return

        info = (
            self._project_ctrl.registry.get(run_id)
            if self._project_ctrl.registry
            else None
        )
        name = info.name if info else run_id
        self._set_status(f"已选择模型：{name}（在测试页使用）")

    def _on_model_report(self, run_id: str) -> None:
        """Open the training report of a registered model."""
        registry = self._project_ctrl.registry
        if registry is None:
            return

        model_dir = registry.model_dir(run_id)
        report = load_report(model_dir)
        if report is None:
            QMessageBox.information(
                self,
                "没有训练报告",
                "该模型没有训练报告。\n\n"
                "报告在训练完成时自动生成，保存于模型目录下的 "
                "report.json / report.md。\n"
                "如果模型是在加入报告功能之前训练的，请重新训练一次。",
            )
            return

        dialog = TrainingReportDialog(report, str(model_dir), self)
        dialog.exec_()

    def _on_delete_model(self, run_id: str) -> None:
        """Delete a model and its artifacts."""
        registry = self._project_ctrl.registry
        if registry is None:
            return

        registry.remove(run_id)

        model_dir = registry.model_dir(run_id)
        if model_dir.exists() and not safe_rmtree(model_dir):
            logger.warning("Failed to delete %s", model_dir)

        # The test page caches models in memory — a deleted model must not
        # linger there, or the user could run a model whose files are gone.
        self._test_ctrl.forget_model(run_id)

        self._models_panel.set_registry(registry)
        self._test_panel.set_registry(registry)
        self._set_status("模型已删除")

    def _on_rename_model(self, run_id: str, new_name: str) -> None:
        """Rename a registered model."""
        registry = self._project_ctrl.registry
        if registry is None:
            return
        info = registry.get(run_id)
        if info is None:
            return
        info.name = new_name
        registry.add(info)
        self._models_panel.set_registry(registry)
        self._test_panel.set_registry(registry)

    # ── Standalone testing ───────────────────────────────────────────────
    def _on_dataset_test_requested(self, path: str) -> None:
        """Forward a dataset image to the test bench.

        The dataset browser no longer detects anything itself — the test
        bench is the one place detection happens. A double-click in the
        dataset list therefore hands the image over, adding it to the test
        list if it is not there yet.
        """
        image = Path(path)
        if not self._test_panel.select_path(path):
            self._test_panel.add_images([image])
            self._test_panel.select_path(path)

        self._goto_tab("测试")
        self._set_status(f"已选中 {image.name}，可在测试页开始测试")

    def _on_test_add_files(self) -> None:
        """Add individual image files to the test page."""
        paths, _selected = QFileDialog.getOpenFileNames(
            self,
            "选择测试图片",
            str(Path.home()),
            "图片文件 (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp);;所有文件 (*)",
        )
        if paths:
            self._test_panel.add_images([Path(p) for p in paths])

    def _on_test_add_folder(self) -> None:
        """Add every image in a folder to the test page."""
        directory = QFileDialog.getExistingDirectory(
            self, "选择测试图片文件夹", str(Path.home())
        )
        if not directory:
            return

        from src.utils.fs import iter_images

        images = [Path(p) for p in iter_images(Path(directory), recursive=True)]
        if not images:
            QMessageBox.information(
                self, "没有图片", "所选文件夹中没有找到图片文件。"
            )
            return

        self._test_panel.add_images(images)
        self._set_status(f"已添加 {len(images)} 张测试图片")

    def _on_test_requested(
        self, image_path: str, run_id: str, threshold: float
    ) -> None:
        """Run a single-image test with the model chosen on the test page."""
        registry = self._project_ctrl.registry
        if registry is None:
            QMessageBox.warning(self, "无法测试", "请先打开或创建一个项目。")
            return

        if not run_id:
            QMessageBox.warning(self, "无法测试", "请先选择一个模型。")
            return

        if self._test_ctrl.is_running:
            QMessageBox.warning(self, "测试进行中", "已有测试任务正在运行。")
            return

        # Load the model in the GUI thread: loading touches the filesystem
        # and the GPU and can take seconds, but the worker thread is
        # reserved for the inference itself so the page stays responsive
        # during the actual test.
        try:
            model_dir = registry.model_dir(run_id)
            model = self._test_ctrl.load_model(run_id, model_dir)
        except Exception as exc:
            logger.exception("Failed to load test model")
            QMessageBox.critical(self, "模型加载失败", str(exc))
            return

        self._test_ctrl.remember(run_id)
        self._test_panel.set_running(True)
        self._set_status(f"正在测试 {Path(image_path).name}…")

        # Create the worker first, wire its signals, and only then let it
        # run — a fast test must not finish before the handler is attached.
        worker = self._test_ctrl.create(
            model, image_path, threshold, parent=self
        )
        self._connect_test_worker(worker, run_id)
        worker.start()

    def _connect_test_worker(self, worker, run_id: str) -> None:
        """Wire a test worker's signals to the page and the status bar."""
        worker.progress.connect(self._set_status)
        worker.finished_ok.connect(
            lambda result, rid=run_id: self._on_test_finished(result, rid)
        )
        worker.finished_with_overlay.connect(self._on_test_finished_with_overlay)
        worker.cancelled.connect(self._on_test_cancelled)
        worker.error.connect(self._on_test_failed)

    def _on_test_finished(self, result, run_id: str) -> None:
        """Show the result of a finished test."""
        self._test_panel.set_running(False)
        self._test_panel.set_result(result)
        self._set_status(
            f"{Path(result.image_path).name}: 峰值 {result.max_score:.4f} "
            f"({'异常' if result.is_anomalous else '正常'})"
        )

    def _on_test_finished_with_overlay(self, result, overlay) -> None:
        """Persist a finished test to the project's results folder.

        The annotated image and the numbers land in ``<project>/results/``,
        so the evidence of a test survives the session.
        """
        project = self._project_ctrl.project
        if project is None:
            return

        try:
            save_result(result, project.project_dir, overlay=overlay)
        except OSError as exc:
            logger.warning("Failed to save result: %s", exc)
            self._set_status("结果保存失败")
            return

        self._test_panel.set_result(result)
        self._set_status(
            f"{Path(result.image_path).name}: 峰值 {result.max_score:.4f} "
            f"({'异常' if result.is_anomalous else '正常'}) · "
            f"已保存到 {results_dir(project.project_dir)}"
        )

    def _on_test_cancelled(self) -> None:
        """Handle a cancelled test."""
        self._test_panel.set_running(False)
        self._set_status("测试已取消")

    def _on_test_save_requested(self) -> None:
        """Write the session's results to the project's results folder."""
        project = self._project_ctrl.project
        if project is None:
            QMessageBox.warning(self, "无法保存", "请先打开或创建一个项目。")
            return

        results = self._test_panel.results()
        if not results:
            QMessageBox.information(self, "无法保存", "还没有测试结果。")
            return

        registry = self._project_ctrl.registry
        run_id = self._test_panel.selected_model_id()
        info = registry.get(run_id) if registry and run_id else None
        threshold = results[-1].threshold if results else None

        try:
            out = save_session(
                results,
                project.project_dir,
                model_run_id=run_id,
                model_name=info.name if info else "",
                threshold=threshold,
            )
        except OSError as exc:
            logger.exception("Failed to save results")
            QMessageBox.critical(self, "保存失败", str(exc))
            return

        anomalous = sum(1 for r in results if r.is_anomalous)
        self._set_status(
            f"已保存 {len(results)} 张结果（{anomalous} 张异常）到 {out}"
        )
        QMessageBox.information(
            self,
            "保存完成",
            f"已保存 {len(results)} 张结果到:\n{out}\n\n"
            f"其中 {anomalous} 张判定为异常。",
        )

    def _on_test_failed(self, message: str) -> None:
        """Handle a failed test."""
        self._test_panel.set_running(False)
        self._set_status("测试失败")
        QMessageBox.critical(self, "测试失败", message)

    # ── Helpers ──────────────────────────────────────────────────────────
    def _set_status(self, text: str) -> None:
        """Update the status bar text."""
        self._status_label.setText(text)

    def _goto_tab(self, label: str) -> None:
        """Switch to the tab with the given label.

        The tabs are addressed by their visible label rather than by
        index, so reordering them can never silently point a jump at
        the wrong page.
        """
        for index in range(self.tab_widget.count()):
            if self.tab_widget.tabText(index) == label:
                self.tab_widget.setCurrentIndex(index)
                return
        logger.warning("No tab named %r", label)

    def closeEvent(self, event) -> None:
        """Stop any running job and persist the window state."""
        if self._train_ctrl.is_running:
            reply = QMessageBox.question(
                self,
                "训练进行中",
                "训练正在进行，是否取消训练并退出？",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                event.ignore()
                return
            self._train_ctrl.stop()
            worker = self._train_ctrl.worker
            if worker is not None:
                worker.wait(10000)

        if self._test_ctrl.is_running:
            self._test_ctrl.stop()
            worker = self._test_ctrl.worker
            if worker is not None:
                worker.wait(10000)

        geo = self.geometry()
        self._app_config.window_geometry = {
            "x": geo.x(),
            "y": geo.y(),
            "width": geo.width(),
            "height": geo.height(),
        }
        self._save_config()

        super().closeEvent(event)

    def _save_config(self) -> None:
        """Write the app configuration to *this* window's config file.

        The path matters: ``AppConfig.save()`` falls back to the global
        ``~/.superadd/config.json``, which is not the file this window was
        opened with. Saving to the wrong file would write the *test* or
        *tool* window's state over the real user's settings — which is how
        the recent-project list used to disappear.
        """
        self._app_config.save(self._config_path)
