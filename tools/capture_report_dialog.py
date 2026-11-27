"""Capture a screenshot of the training report dialog."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Torch must be imported before Qt: loading the CUDA DLLs after the Qt
# libraries fail with "DLL initialization routine failed" on Windows.
import torch  # noqa: E402, F401

from PyQt5.QtWidgets import QApplication  # noqa: E402

from src.core.train_report import StageMetrics, build_report  # noqa: E402


def main() -> int:
    app = QApplication.instance() or QApplication([])

    from src.ui.theme import apply_theme
    from src.ui.views.report import TrainingReportDialog

    apply_theme(app)

    report = build_report(
        run_id="7df5fb22f657",
        name="连接法兰模型 (182 张)",
        dataset_dir="<your dataset folder>",
        threshold=0.8487,
        params={
            "backbone": "dinov3_vith16plus",
            "layers": [7, 15, 23, 31],
            "patch_size": 640,
            "patch_overlap": 128,
            "max_database_size": 1000,
            "threshold_percentile": 95.0,
            "threshold_factor": 1.5,
        },
        metrics={
            "auroc": 0.0,
            "auroc_defined": 0.0,
            "tpr": 100.0,
            "fpr": 0.0,
            "normal_count": 0.0,
            "abnormal_count": 5.0,
            "threshold": 0.8487,
        },
        history=[
            StageMetrics(stage="prototype", index=i, total=23,
                         value=1000.0 * (i + 1), label="已提取的特征块数")
            for i in range(23)
        ] + [
            StageMetrics(stage="subsample", index=i, total=4,
                         value=1000.0, label=f"层 {l} 的记忆库大小")
            for i, l in enumerate([7, 15, 23, 31])
        ] + [
            StageMetrics(stage="threshold", index=i, total=3,
                         value=v, label="当前峰值分数")
            for i, v in enumerate([0.89, 0.97, 1.08])
        ],
        train_image_count=182,
        val_image_count=0,
        anomaly_image_count=5,
        dataset_summary="split | 训练 182 张 | 验证 5 张 | 异常 0 张",
        duration=842.3,
        started_at="2026-11-26T16:52:10",
        device="cuda",
        model_size=2048000964,
        abnormal_scores=[0.8904, 0.9755, 1.0848, 1.0695, 1.0440],
    )

    dialog = TrainingReportDialog(report, str(ROOT / "data" / "连接法兰模型"))
    dialog.resize(940, 760)
    dialog.show()
    app.processEvents()

    out = ROOT / ".downloads" / "report_dialog.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    dialog.grab().save(str(out))
    print("saved:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
