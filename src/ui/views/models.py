"""Models panel — the registry of trained anomaly models.

Shows every trained model with its threshold, dataset size and metrics, and
lets the user pick the active model or delete an old one.
"""

from __future__ import annotations

import logging
from pathlib import Path

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from src.core.model_registry import ModelInfo, ModelRegistry
from src.ui.icons import icon
from src.ui.theme import set_button_role, text_style

logger = logging.getLogger(__name__)

COLUMNS = ["模型名称", "训练样本", "阈值", "AUROC", "检出率", "误报率", "训练时间"]


class ModelsPanel(QWidget):
    """Lists the trained models and exposes the active selection.

    Signals:
        model_selected(str): The user picked a model by ``run_id`` to use
            on the test bench.
        delete_requested(str): The user asked to delete a model by ``run_id``.
        rename_requested(str, str): The user asked to rename a model.
        adopt_requested(): Models found on disk were registered.
        report_requested(str): The user asked to see a model's training report.
    """

    model_selected = pyqtSignal(str)
    delete_requested = pyqtSignal(str)
    rename_requested = pyqtSignal(str, str)
    adopt_requested = pyqtSignal()
    report_requested = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._registry: ModelRegistry | None = None
        self._models: list[ModelInfo] = []
        #: Model folders on disk that the registry does not list yet.
        self._unregistered: list[Path] = []
        self._active_id = ""
        self._init_ui()

    # ── UI construction ──────────────────────────────────────────────────
    def _init_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(10)

        header = QHBoxLayout()
        title = QLabel("已训练模型")
        title.setStyleSheet(text_style("title"))
        header.addWidget(title)
        header.addStretch(1)

        self._btn_refresh = QPushButton(icon("refresh"), "刷新")
        set_button_role(self._btn_refresh, "ghost")
        header.addWidget(self._btn_refresh)

        # Shown when model folders exist on disk that the registry does
        # not list — the user can adopt them instead of retraining.
        self._btn_adopt = QPushButton(icon("plus"), "导入已有模型")
        set_button_role(self._btn_adopt, "ghost")
        self._btn_adopt.setVisible(False)
        header.addWidget(self._btn_adopt)

        self._btn_rename = QPushButton(icon("settings"), "重命名")
        set_button_role(self._btn_rename, "ghost")
        header.addWidget(self._btn_rename)

        # The training report is the record of how the model was trained and
        # how it scored — the model list's "打开报告" button.
        self._btn_report = QPushButton(icon("info"), "训练报告")
        set_button_role(self._btn_report, "ghost")
        header.addWidget(self._btn_report)

        self._btn_delete = QPushButton(icon("trash"), "删除")
        set_button_role(self._btn_delete, "danger")
        header.addWidget(self._btn_delete)
        layout.addLayout(header)

        self._table = QTableWidget(0, len(COLUMNS))
        self._table.setHorizontalHeaderLabels(COLUMNS)
        self._table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.SingleSelection)
        self._table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._table.verticalHeader().setVisible(False)
        self._table.setAlternatingRowColors(True)
        header_view = self._table.horizontalHeader()
        header_view.setSectionResizeMode(QHeaderView.Stretch)
        layout.addWidget(self._table, 1)

        # Detail box
        detail_box = QGroupBox("模型详情")
        detail_form = QFormLayout(detail_box)
        detail_form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        detail_form.setLabelAlignment(Qt.AlignRight | Qt.AlignVCenter)

        self._detail_name = QLabel("—")
        self._detail_run_id = QLabel("—")
        self._detail_run_id.setWordWrap(True)
        self._detail_dataset = QLabel("—")
        self._detail_dataset.setWordWrap(True)
        self._detail_samples = QLabel("—")
        self._detail_threshold = QLabel("—")
        self._detail_trained_at = QLabel("—")
        self._detail_params = QLabel("—")
        self._detail_params.setWordWrap(True)
        self._detail_metrics = QLabel("—")
        self._detail_report = QLabel("—")
        self._detail_report.setWordWrap(True)

        detail_form.addRow("名称", self._detail_name)
        detail_form.addRow("运行 ID", self._detail_run_id)
        detail_form.addRow("数据集", self._detail_dataset)
        detail_form.addRow("样本数", self._detail_samples)
        detail_form.addRow("自动阈值", self._detail_threshold)
        detail_form.addRow("训练时间", self._detail_trained_at)
        detail_form.addRow("超参数", self._detail_params)
        detail_form.addRow("评估指标", self._detail_metrics)
        detail_form.addRow("训练报告", self._detail_report)
        layout.addWidget(detail_box)

        self._btn_refresh.clicked.connect(self.reload)
        self._btn_delete.clicked.connect(self._on_delete)
        self._btn_rename.clicked.connect(self._on_rename)
        self._btn_report.clicked.connect(self._on_report)
        self._btn_adopt.clicked.connect(self._on_adopt)
        self._table.itemSelectionChanged.connect(self._on_selection_changed)
        self._table.itemDoubleClicked.connect(self._on_activate)

    # ── Public API ───────────────────────────────────────────────────────
    def set_registry(self, registry: ModelRegistry | None) -> None:
        """Attach a registry and reload the table."""
        self._registry = registry
        self.reload()

    def reload(self) -> None:
        """Reload the model list from the registry."""
        if self._registry is None:
            self._models = []
            self._unregistered = []
        else:
            self._registry.load()
            self._models = self._registry.models
            self._unregistered = self._registry.discover_unregistered()

        # Offer to adopt any model folder the registry does not list.
        self._btn_adopt.setVisible(bool(self._unregistered))
        if self._unregistered:
            names = ", ".join(p.name for p in self._unregistered[:3])
            self._btn_adopt.setText(
                f"导入已有模型 ({len(self._unregistered)})"
            )
            self._btn_adopt.setToolTip(
                f"磁盘上有未注册的模型：{names}\n点击将它们加入列表"
            )

        self._table.setRowCount(len(self._models))
        for row, info in enumerate(self._models):
            metrics = info.metrics or {}
            values = [
                info.display_name,
                str(info.train_image_count),
                f"{info.threshold:.4f}",
                f"{metrics.get('auroc', 0.0):.4f}" if metrics else "—",
                f"{metrics.get('tpr', 0.0):.1f}%" if metrics else "—",
                f"{metrics.get('fpr', 0.0):.1f}%" if metrics else "—",
                info.trained_at.replace("T", " "),
            ]
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                if col == 0:
                    item.setData(Qt.UserRole, info.run_id)
                    # The run id is the model's folder name — it carries the
                    # timestamp, so it is the reliable "which one is new"
                    # signal even for models renamed by hand.
                    item.setToolTip(f"运行 ID: {info.run_id}")
                    if info.run_id == self._active_id:
                        item.setForeground(Qt.white)
                        font = item.font()
                        font.setBold(True)
                        item.setFont(font)
                self._table.setItem(row, col, item)

        if not self._models:
            self._table.setRowCount(0)
            self._clear_detail()

    def set_active(self, run_id: str) -> None:
        """Mark a model as the active one."""
        self._active_id = run_id
        self.reload()
        for row in range(self._table.rowCount()):
            item = self._table.item(row, 0)
            if item is not None and item.data(Qt.UserRole) == run_id:
                self._table.selectRow(row)
                break

    def active_id(self) -> str:
        return self._active_id

    def current_id(self) -> str:
        """The ``run_id`` of the selected row, or an empty string."""
        row = self._table.currentRow()
        if row < 0:
            return ""
        item = self._table.item(row, 0)
        return item.data(Qt.UserRole) if item is not None else ""

    def model_info(self, run_id: str) -> ModelInfo | None:
        """Look up a registered model by id."""
        for m in self._models:
            if m.run_id == run_id:
                return m
        return None

    def model_dir(self, run_id: str) -> Path | None:
        """The artifact directory of a registered model."""
        if self._registry is None:
            return None
        return self._registry.model_dir(run_id)

    # ── Internals ────────────────────────────────────────────────────────
    def _on_selection_changed(self) -> None:
        """Show the details of the selected model."""
        run_id = self.current_id()
        info = self.model_info(run_id) if run_id else None
        if info is None:
            self._clear_detail()
            return

        self._detail_name.setText(info.display_name)
        self._detail_run_id.setText(info.run_id)
        self._detail_dataset.setText(info.dataset_dir or "—")
        self._detail_samples.setText(
            f"训练 {info.train_image_count} 张 / 验证 {info.val_image_count} 张"
            + (
                f" / 异常 {info.anomaly_image_count} 张"
                if info.anomaly_image_count
                else ""
            )
        )
        self._detail_threshold.setText(f"{info.threshold:.4f}")
        self._detail_trained_at.setText(info.timestamp_label() or "—")

        params = info.params or {}
        if params:
            keys = [
                "patch_size", "patch_overlap", "layers", "max_database_size",
                "threshold_percentile", "threshold_factor",
            ]
            parts = [f"{k}={params[k]}" for k in keys if k in params]
            self._detail_params.setText(", ".join(parts) or "—")
        else:
            self._detail_params.setText("—")

        metrics = info.metrics or {}
        if metrics:
            parts = []
            for key, label in (
                ("auroc", "AUROC"), ("tpr", "检出率"), ("fpr", "误报率"),
            ):
                if key in metrics:
                    value = metrics[key]
                    if key == "auroc":
                        parts.append(f"{label} {value:.4f}")
                    else:
                        parts.append(f"{label} {value:.1f}%")
            self._detail_metrics.setText(", ".join(parts) or "—")
        else:
            self._detail_metrics.setText("—")

        # Point at the report artifact, so the user knows the record exists
        # and where it lives.
        model_dir = self.model_dir(run_id)
        report_path = model_dir / "report.json" if model_dir else None
        if report_path is not None and report_path.exists():
            self._detail_report.setText(str(model_dir))
            self._btn_report.setEnabled(True)
        else:
            self._detail_report.setText("（没有训练报告）")
            self._btn_report.setEnabled(False)

    def _on_activate(self, item: QTableWidgetItem) -> None:
        """Double-clicking a row hands that model to the test bench."""
        run_id = item.data(Qt.UserRole)
        if run_id:
            self.model_selected.emit(run_id)

    def _on_adopt(self) -> None:
        """Register the model folders found on disk."""
        if self._registry is None or not self._unregistered:
            return

        reply = QMessageBox.question(
            self,
            "导入已有模型",
            f"磁盘上找到 {len(self._unregistered)} 个未注册的模型：\n\n"
            + "\n".join(f"· {p.name}" for p in self._unregistered[:5])
            + "\n\n要把它们加入模型列表吗？",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.Yes,
        )
        if reply != QMessageBox.Yes:
            return

        for directory in self._unregistered:
            self._registry.adopt(directory)

        self.reload()
        self.adopt_requested.emit()

    def _on_report(self) -> None:
        """Ask to see the selected model's training report."""
        run_id = self.current_id()
        if not run_id:
            return
        self.report_requested.emit(run_id)

    def _on_delete(self) -> None:
        """Ask for confirmation, then request deletion."""
        run_id = self.current_id()
        if not run_id:
            return
        info = self.model_info(run_id)
        name = info.name if info else run_id
        reply = QMessageBox.question(
            self,
            "删除模型",
            f"确定要删除模型「{name}」吗？\n该操作会同时删除模型文件，无法撤销。",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply == QMessageBox.Yes:
            self.delete_requested.emit(run_id)

    def _on_rename(self) -> None:
        """Ask for a new name, then request the rename."""
        from PyQt5.QtWidgets import QInputDialog

        run_id = self.current_id()
        if not run_id:
            return
        info = self.model_info(run_id)
        current = info.name if info else ""
        new_name, ok = QInputDialog.getText(
            self, "重命名模型", "模型名称:", QLineEdit.Normal, current,
        )
        if ok and new_name.strip():
            self.rename_requested.emit(run_id, new_name.strip())

    def _clear_detail(self) -> None:
        """Reset the detail fields."""
        for label in (
            self._detail_name, self._detail_run_id, self._detail_dataset,
            self._detail_samples, self._detail_threshold, self._detail_trained_at,
            self._detail_params, self._detail_metrics, self._detail_report,
        ):
            label.setText("—")
        self._btn_report.setEnabled(False)
