"""Training reports — Qt-free.

A trained model without a report is a black box: the user cannot tell how
good it is, on what data it was trained, or which threshold it uses. This
module provides the reporting layer, mirroring the structure the sibling
``autolabel-dock`` project uses for YOLO runs:

* a **metrics history** — one dict per training stage, so the UI can draw
  live curves;
* a **report** — a dataclass capturing the whole run: the parameters, the
  dataset, the evaluation numbers and the timing;
* **writers** — the report is persisted next to the model as
  ``report.json`` (machine-readable) and ``report.md`` (human-readable).

The evaluation itself is image-level: the hold-out split is scored with
the trained model, known-good images give the negative scores and the
labelled defective images give the positive ones. AUROC, TPR and FPR then
describe how the model separates the two.
"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from src.utils.fs import write_json

logger = logging.getLogger(__name__)

#: Name of the machine-readable report.
REPORT_JSON = "report.json"

#: Name of the human-readable report.
REPORT_MARKDOWN = "report.md"


@dataclass
class StageMetrics:
    """Metrics recorded for one training stage.

    SuperADD's training is not epoch-based like YOLO's — it runs through a
    fixed sequence of stages (extract features, build the memory bank,
    calibrate the threshold). Each stage reports how far along it is and,
    where meaningful, a numeric value such as the running peak score.

    Attributes:
        stage: The stage name (``"prototype"``, ``"subsample"``, ...).
        index: The stage's 1-based position.
        total: How many steps the stage has.
        value: The stage's headline number, when it has one.
        label: A short human-readable description.
        elapsed: Seconds since the run started when this entry was
            recorded. The *duration* of a stage is the span between its
            first and its last entry.
        extra: Stage-specific extras the charts need — the feature layer
            a memory-bank entry belongs to, the running threshold
            estimate, the peak GPU allocation, and so on.
    """

    stage: str = ""
    index: int = 0
    total: int = 0
    value: float | None = None
    label: str = ""
    elapsed: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> StageMetrics:
        known = {f for f in cls.__dataclass_fields__}
        payload = {k: v for k, v in d.items() if k in known}
        value = payload.get("value")
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            payload["value"] = None
        extra = payload.get("extra")
        payload["extra"] = extra if isinstance(extra, dict) else {}
        return cls(**payload)


@dataclass
class TrainReport:
    """The full report of one training run.

    Attributes:
        run_id: The model's ``run_id`` in the registry.
        name: The model's display name.
        dataset_dir: The dataset the model was trained on.
        dataset_summary: A one-line description of the dataset layout.
        train_image_count: Normal images used to build the memory bank.
        val_image_count: Held-out images used to score the model.
        anomaly_image_count: Known-defective images used for scoring.
        threshold: The auto-detected detection threshold.
        params: The training hyper-parameters.
        metrics: The evaluation numbers (AUROC, TPR, FPR, ...).
        normal_scores: Peak scores of the held-out normal images.
        abnormal_scores: Peak scores of the held-out defective images.
        history: The per-stage metrics, in order.
        duration: Wall-clock seconds the run took.
        started_at: When the run started.
        finished_at: When it finished.
        device: The device the training ran on.
        model_size: Size of the saved model on disk, in bytes.
    """

    run_id: str = ""
    name: str = ""
    dataset_dir: str = ""
    dataset_summary: str = ""
    train_image_count: int = 0
    val_image_count: int = 0
    anomaly_image_count: int = 0
    threshold: float = 0.0
    params: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    normal_scores: list[float] = field(default_factory=list)
    abnormal_scores: list[float] = field(default_factory=list)
    history: list[StageMetrics] = field(default_factory=list)
    duration: float = 0.0
    started_at: str = ""
    finished_at: str = ""
    device: str = ""
    model_size: int = 0

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["history"] = [
            h.to_dict() if isinstance(h, StageMetrics) else dict(h)
            for h in self.history
        ]
        return payload

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> TrainReport:
        known = {f for f in cls.__dataclass_fields__}
        payload = {k: v for k, v in d.items() if k in known}
        history = payload.get("history")
        payload["history"] = (
            [StageMetrics.from_dict(h) for h in history]
            if isinstance(history, list)
            else []
        )
        for key in ("params", "metrics"):
            value = payload.get(key)
            payload[key] = value if isinstance(value, dict) else {}
        return cls(**payload)


#: Friendly display names for the metric keys.
#:
#: A report is read by a person, not a parser — ``auroc`` should read
#: ``AUROC``.
METRIC_LABELS: dict[str, str] = {
    "auroc": "AUROC",
    "tpr": "检出率 (TPR)",
    "fpr": "误报率 (FPR)",
    "threshold": "检测阈值",
    "normal_count": "正常样本数",
    "abnormal_count": "异常样本数",
}

#: Human-readable titles for the training stages.
#:
#: They live here rather than in :mod:`src.core.train_charts` because the
#: Markdown report needs them too, and the charts module imports this one.
STAGE_TITLES: dict[str, str] = {
    "download": "下载权重",
    "init": "初始化",
    "prototype": "特征提取",
    "subsample": "记忆库构建",
    "threshold": "阈值标定",
    "memory": "显存采样",
    "done": "完成",
}

#: Metrics that are counts, not scores, and should not get a percentage.
COUNT_METRICS = frozenset({"normal_count", "abnormal_count"})

#: The auxiliary telemetry stream, not part of the run's progress.
#:
#: The GPU-memory samples are taken many times per training image, so
#: counting them as progress would make the bar jump to 100% immediately,
#: and listing them all in the history table would bury the real stages.
MEMORY_STAGE = "memory"


@dataclass
class MetricHistory:
    """The per-stage metrics of a run, as a growing list.

    The training worker appends to this as the run progresses; the panel
    reads it to draw the curves. Kept separate from :class:`TrainReport`
    because it is live data, whereas the report is the final artifact.
    """

    entries: list[StageMetrics] = field(default_factory=list)
    #: Wall-clock start, used to compute per-stage durations.
    _started: float = field(default_factory=time.perf_counter)

    def add(self, metrics: StageMetrics) -> None:
        """Record one stage's metrics.

        The entry's ``elapsed`` is stamped here rather than by the
        caller, so every entry in the history carries a timestamp from the
        same clock — the stage durations are then simply the span between
        an entry and the previous one.
        """
        if not metrics.elapsed:
            metrics.elapsed = self.elapsed()
        self.entries.append(metrics)

    def clear(self) -> None:
        """Forget every recorded entry and restart the clock."""
        self.entries.clear()
        self._started = time.perf_counter()

    def elapsed(self) -> float:
        """Seconds since the history was created or cleared."""
        return time.perf_counter() - self._started

    def stage_durations(self) -> dict[str, float]:
        """How many seconds each stage took.

        A stage's duration is the span between its first and its last
        entry, which is what the user perceives as "how long did this
        stage take".
        """
        spans: dict[str, list[float]] = {}
        for entry in self.entries:
            spans.setdefault(entry.stage, []).append(entry.elapsed)

        return {
            stage: max(stamps) - min(stamps)
            for stage, stamps in spans.items()
            if stamps
        }

    def as_dicts(self) -> list[dict[str, Any]]:
        """The entries as plain dicts, for serialization."""
        return [e.to_dict() for e in self.entries]

    def stage_names(self) -> list[str]:
        """The distinct stage names, in the order they first appeared."""
        names: list[str] = []
        for entry in self.entries:
            if entry.stage and entry.stage not in names:
                names.append(entry.stage)
        return names

    def values_for(self, stage: str) -> list[float]:
        """The headline values recorded for one stage."""
        return [
            e.value for e in self.entries
            if e.stage == stage and e.value is not None
        ]

    def progress_series(self) -> tuple[list[int], list[float]]:
        """Overall completion as ``(step, fraction)`` pairs.

        Each stage contributes its own steps, so the series runs from 0 to
        1 across the whole run rather than restarting per stage.

        The telemetry stream (the GPU-memory samples) is left out: it is
        not progress, and counting it would make the series jump around
        instead of climbing.
        """
        entries = [e for e in self.entries if e.stage != MEMORY_STAGE]
        if not entries:
            return [], []

        # The total number of steps is the sum of every stage's length.
        # Stages are counted once, by their first appearance, so a stage
        # reported repeatedly does not inflate the total.
        totals: dict[str, int] = {}
        for entry in entries:
            totals[entry.stage] = max(totals.get(entry.stage, 0), entry.total)

        grand_total = sum(totals.values()) or 1

        # Progress is tracked per stage and summed, rather than adding each
        # entry's index. The trainer reports an entry's *cumulative* step
        # count, so adding them directly would count a stage's steps
        # several times over.
        reached: dict[str, int] = {}
        steps: list[int] = []
        fractions: list[float] = []
        for entry in entries:
            stage_total = totals.get(entry.stage, 0)
            reached[entry.stage] = max(
                reached.get(entry.stage, 0), min(entry.index, stage_total)
            )
            done = sum(reached.values())
            steps.append(len(steps) + 1)
            fractions.append(min(1.0, done / grand_total))
        return steps, fractions


def build_report(
    run_id: str,
    name: str,
    dataset_dir: str,
    threshold: float,
    params: dict[str, Any],
    metrics: dict[str, float] | None = None,
    history: list[StageMetrics] | None = None,
    train_image_count: int = 0,
    val_image_count: int = 0,
    anomaly_image_count: int = 0,
    dataset_summary: str = "",
    duration: float = 0.0,
    started_at: str = "",
    device: str = "",
    model_size: int = 0,
    normal_scores: list[float] | None = None,
    abnormal_scores: list[float] | None = None,
) -> TrainReport:
    """Assemble a :class:`TrainReport`.

    Args:
        run_id: The model's registry id.
        name: The model's display name.
        dataset_dir: The dataset folder.
        threshold: The auto-detected threshold.
        params: The training hyper-parameters.
        metrics: The evaluation numbers.
        history: The per-stage metrics.
        train_image_count: Normal images used for training.
        val_image_count: Held-out images scored.
        anomaly_image_count: Known-defective images scored.
        dataset_summary: A one-line description of the dataset.
        duration: Wall-clock seconds.
        started_at: ISO timestamp of the start.
        device: The device used.
        model_size: Size of the saved model, in bytes.
        normal_scores: Peak scores of the held-out normal images.
        abnormal_scores: Peak scores of the held-out defective images.

    Returns:
        The assembled report.
    """
    return TrainReport(
        run_id=run_id,
        name=name,
        dataset_dir=dataset_dir,
        dataset_summary=dataset_summary,
        train_image_count=train_image_count,
        val_image_count=val_image_count,
        anomaly_image_count=anomaly_image_count,
        threshold=float(threshold),
        params=dict(params),
        metrics=dict(metrics or {}),
        normal_scores=list(normal_scores or []),
        abnormal_scores=list(abnormal_scores or []),
        history=_as_stage_metrics(history),
        duration=duration,
        started_at=started_at,
        finished_at=datetime.now().isoformat(timespec="seconds"),
        device=device,
        model_size=model_size,
    )


    # ── Persistence ───────────────────────────────────────────────────────────

def _as_stage_metrics(history: list | None) -> list[StageMetrics]:
    """Normalize a history into :class:`StageMetrics` objects.

    The history reaches this module in two shapes: as dataclass objects
    from the training worker, and as plain dicts once it has been through
    JSON. Both have to end up as dataclasses, or writing the report fails.
    """
    entries: list[StageMetrics] = []
    for item in history or []:
        if isinstance(item, StageMetrics):
            entries.append(item)
        elif isinstance(item, dict):
            entries.append(StageMetrics.from_dict(item))
    return entries

def write_report(report: TrainReport, model_dir: Path | str) -> Path:
    """Write the report next to the model.

    Two files are produced:

        <model_dir>/report.json   # machine-readable
        <model_dir>/report.md     # human-readable

    Args:
        report: The report to write.
        model_dir: The model's artifact folder.

    Returns:
        The JSON report's path.
    """
    directory = Path(model_dir)
    directory.mkdir(parents=True, exist_ok=True)

    json_path = directory / REPORT_JSON
    write_json(json_path, report.to_dict())

    md_path = directory / REPORT_MARKDOWN
    md_path.write_text(render_markdown(report), encoding="utf-8")

    logger.info("Wrote training report to %s", directory)
    return json_path


def load_report(model_dir: Path | str) -> TrainReport | None:
    """Read a report from a model's folder.

    Returns ``None`` when there is no report, or when it is unreadable.
    """
    from src.utils.fs import read_json

    path = Path(model_dir) / REPORT_JSON
    data = read_json(path)
    if not isinstance(data, dict):
        return None
    try:
        return TrainReport.from_dict(data)
    except TypeError:
        logger.warning("Malformed report at %s", path)
        return None


def render_markdown(report: TrainReport) -> str:
    """Render a report as Markdown.

    The layout mirrors the CLI's score table: the headline numbers first,
    then the dataset and the parameters, then the per-stage history.
    """
    lines: list[str] = []
    add = lines.append

    add(f"# 训练报告 · {report.name or report.run_id}")
    add("")
    add(f"- **运行 ID**: `{report.run_id}`")
    add(f"- **数据集**: `{report.dataset_dir or '—'}`")
    if report.dataset_summary:
        add(f"- **数据集结构**: {report.dataset_summary}")
    add(f"- **设备**: {report.device or '—'}")
    if report.started_at:
        add(f"- **开始时间**: {report.started_at}")
    if report.finished_at:
        add(f"- **结束时间**: {report.finished_at}")
    add(f"- **耗时**: {report.duration:.1f} 秒")
    if report.model_size:
        add(f"- **模型大小**: {report.model_size / (1024 * 1024):.1f} MB")
    add("")

    add("## 评估指标")
    add("")
    if report.metrics:
        auroc_defined = report.metrics.get("auroc_defined", 1.0)

        add("| 指标 | 数值 |")
        add("|------|------|")
        for key, value in report.metrics.items():
            if key == "auroc_defined":
                # A bookkeeping flag, not a metric the user reads.
                continue
            if key == "auroc" and not auroc_defined:
                # The metric is undefined without both classes — showing
                # a zero would read as "the model scored zero".
                continue
            label = METRIC_LABELS.get(key, key)
            if key in COUNT_METRICS:
                add(f"| {label} | {int(value)} |")
            else:
                add(f"| {label} | {value:.4f} |")
        if not auroc_defined:
            add("")
            add(
                "> AUROC 需要同时有正常样本和缺陷样本才能计算，"
                "本次评估只有其中一类，因此不显示该指标。"
            )
    else:
        add("本次训练没有可用的评估指标（没有留出集或已知缺陷样本）。")
    add("")

    add("## 样本数量")
    add("")
    add("| 用途 | 数量 |")
    add("|------|------|")
    add(f"| 训练（正常样本） | {report.train_image_count} |")
    add(f"| 留出（正常样本） | {report.val_image_count} |")
    add(f"| 留出（已知缺陷） | {report.anomaly_image_count} |")
    add("")

    add(f"**自动阈值**: `{report.threshold:.4f}`")
    add("")

    add("## 训练参数")
    add("")
    if report.params:
        add("| 参数 | 值 |")
        add("|------|-----|")
        for key, value in report.params.items():
            add(f"| {key} | {value} |")
    else:
        add("（无记录）")
    add("")

    add("## 训练过程")
    add("")
    if report.history:
        # The telemetry stream is not a training stage — it would bury the
        # real ones in the table.
        stages = [e for e in report.history if e.stage != MEMORY_STAGE]
        if stages:
            add("| 阶段 | 步骤 | 数值 | 说明 | 累计耗时(s) |")
            add("|--------|------|------|------|---------|")
            for entry in stages:
                value = "—" if entry.value is None else f"{entry.value:.4f}"
                add(
                    f"| {entry.stage} | {entry.index}/{entry.total} | {value} | "
                    f"{entry.label} | {entry.elapsed:.1f} |"
                )
            add("")

        durations = _stage_durations(report.history)
        if durations:
            add("**各阶段耗时**")
            add("")
            add("| 阶段 | 耗时(s) |")
            add("|------|---------|")
            for stage, seconds in durations.items():
                title = STAGE_TITLES.get(stage, stage)
                add(f"| {title} | {seconds:.1f} |")
            add("")

        peak_gpu = _peak_gpu_memory(report.history)
        if peak_gpu:
            add(f"**峰值显存占用**: `{peak_gpu:.0f} MB`")
            add("")
    else:
        add("（无记录）")
    add("")

    return "\n".join(lines)


def _stage_durations(history: list[StageMetrics]) -> dict[str, float]:
    """How long each stage took, from the entries' timestamps."""
    spans: dict[str, list[float]] = {}
    for entry in history:
        if entry.stage == MEMORY_STAGE:
            continue
        spans.setdefault(entry.stage, []).append(entry.elapsed)

    return {
        stage: max(stamps) - min(stamps)
        for stage, stamps in spans.items()
        if stamps
    }


def _peak_gpu_memory(history: list[StageMetrics]) -> float | None:
    """The peak GPU allocation of the run, in MB."""
    peaks = [
        float(e.extra["peak"])
        for e in history
        if e.stage == MEMORY_STAGE and e.extra.get("peak") is not None
    ]
    return max(peaks) if peaks else None
