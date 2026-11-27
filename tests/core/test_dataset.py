"""Tests for dataset discovery and validation."""
import torch

from src.core.dataset import (
    ANOMALY_KEYWORDS,
    NORMAL_KEYWORDS,
    ImageDataset,
    discover_dataset,
    validate_images,
)


class TestDiscoverSplitLayout:
    def test_finds_train_split(self, dataset_dir):
        root, train_images, heldout = dataset_dir
        layout = discover_dataset(root)
        assert layout.mode == "split"
        assert len(layout.train_images) == len(train_images)
        assert len(layout.val_images) == len(heldout)

    def test_excludes_test_private_from_training(self, dataset_dir):
        root, _train_images, heldout = dataset_dir
        layout = discover_dataset(root)
        train_names = {p.name for p in layout.train_images}
        heldout_names = {p.name for p in heldout}
        assert train_names.isdisjoint(heldout_names)

    def test_holds_out_the_expected_count(self, dataset_dir):
        root, _train, heldout = dataset_dir
        layout = discover_dataset(root)
        assert len(layout.val_images) == len(heldout)

    def test_reports_the_holdout_as_a_warning(self, dataset_dir):
        root, _train, _heldout = dataset_dir
        layout = discover_dataset(root)
        assert any("留出" in w for w in layout.warnings)

    def test_a_test_split_is_treated_as_defective(self, dataset_dir):
        # The MVTec-style layout holds the defects in `test_private` and the
        # good samples in `train/good/`. Scoring the hold-out as if it were
        # normal would report a 100% false-positive rate for a model that
        # works perfectly.
        root, _train, _heldout = dataset_dir
        layout = discover_dataset(root)
        assert layout.holdout_is_defective is True

    def test_a_defect_split_is_announced(self, dataset_dir):
        root, _train, _heldout = dataset_dir
        layout = discover_dataset(root)
        assert any("已知缺陷" in w for w in layout.warnings)


class TestDiscoverTrainValLayout:
    def test_a_val_split_is_normal(self, tmp_path, make_image):
        root = tmp_path / "dataset"
        make_image(root / "train" / "s000.png")
        make_image(root / "val" / "v000.png")
        layout = discover_dataset(root)
        assert layout.mode == "split"
        assert layout.holdout_is_defective is False


class TestDiscoverNormalAnomalyLayout:
    def test_splits_normal_and_anomalous(self, tmp_path, make_image):
        normal = tmp_path / "正常"
        abnormal = tmp_path / "异常"
        make_image(normal / "a.png")
        make_image(normal / "b.png")
        make_image(abnormal / "c.png")

        layout = discover_dataset(tmp_path)
        assert len(layout.train_images) == 2
        assert len(layout.anomaly_images) == 1

    def test_english_keywords(self, tmp_path, make_image):
        make_image(tmp_path / "good" / "a.png")
        make_image(tmp_path / "bad" / "b.png")

        layout = discover_dataset(tmp_path)
        assert len(layout.train_images) == 1
        assert len(layout.anomaly_images) == 1

    def test_numbered_folder_is_treated_as_normal_with_warning(
        self, tmp_path, make_image,
    ):
        make_image(tmp_path / "正常" / "a.png")
        make_image(tmp_path / "091534" / "b.png")

        layout = discover_dataset(tmp_path)
        assert len(layout.train_images) == 2
        assert any("091534" in w for w in layout.warnings)

    def test_warns_when_no_anomaly_folder(self, tmp_path, make_image):
        make_image(tmp_path / "正常" / "a.png")
        layout = discover_dataset(tmp_path)
        assert any("检出率" in w for w in layout.warnings)


class TestDiscoverFlatLayout:
    def test_single_folder_of_images(self, flat_dataset_dir):
        root, images = flat_dataset_dir
        layout = discover_dataset(root)
        assert layout.mode == "flat"
        assert len(layout.train_images) == len(images)

    def test_empty_folder_reports_no_images(self, tmp_path):
        layout = discover_dataset(tmp_path)
        assert layout.total_images == 0
        assert any("没有找到" in w for w in layout.warnings)

    def test_missing_folder_does_not_raise(self, tmp_path):
        layout = discover_dataset(tmp_path / "nope")
        assert layout.total_images == 0
        assert any("不存在" in w for w in layout.warnings)

    def test_file_instead_of_folder_does_not_raise(self, tmp_path):
        f = tmp_path / "a.txt"
        f.write_text("x", encoding="utf-8")
        layout = discover_dataset(f)
        assert layout.total_images == 0
        assert any("不是目录" in w for w in layout.warnings)


class TestValidateImages:
    def test_accepts_large_images(self, tmp_path, make_image):
        good = make_image(tmp_path / "big.png", size=(1024, 1024))
        valid, warnings = validate_images([good])
        assert valid == [good]
        assert warnings == []

    def test_rejects_small_images(self, tmp_path, make_image):
        small = make_image(tmp_path / "small.png", size=(320, 320))
        valid, warnings = validate_images([small])
        assert valid == []
        assert len(warnings) == 1
        assert "过小" in warnings[0]

    def test_skips_unreadable_files(self, tmp_path):
        broken = tmp_path / "broken.png"
        broken.write_text("not an image", encoding="utf-8")
        valid, warnings = validate_images([broken])
        assert valid == []
        assert len(warnings) == 1
        assert "无法读取" in warnings[0]

    def test_custom_min_side(self, tmp_path, make_image):
        img = make_image(tmp_path / "mid.png", size=(512, 512))
        valid, _ = validate_images([img], min_side=256)
        assert valid == [img]


class TestKeywordTables:
    def test_normal_keywords_cover_chinese_and_english(self):
        assert "正常" in NORMAL_KEYWORDS
        assert "good" in NORMAL_KEYWORDS

    def test_anomaly_keywords_cover_chinese_and_english(self):
        assert "异常" in ANOMALY_KEYWORDS
        assert "ng" in ANOMALY_KEYWORDS


class TestImageDataset:
    def test_loads_every_image_in_order(self, tmp_path, make_image):
        paths = [make_image(tmp_path / f"i{i}.png", size=(32, 32)) for i in range(5)]
        dataset = ImageDataset(paths)
        tensors = dataset.load_all()
        assert len(tensors) == 5
        assert all(t.shape == (3, 32, 32) for t in tensors)

    def test_parallel_load_matches_sequential_load(self, tmp_path, make_image):
        """The threaded loader must be bit-identical to the serial one.

        The order of the results must also match the input order, because
        the detection worker pairs tensors with paths by index.
        """
        paths = [
            make_image(tmp_path / f"i{i}.png", size=(24, 24), color=(i, 10, 20))
            for i in range(6)
        ]
        sequential = ImageDataset(paths, workers=1).load_all()
        parallel = ImageDataset(paths, workers=4).load_all()

        assert len(sequential) == len(parallel) == 6
        for a, b in zip(sequential, parallel, strict=False):
            assert torch.equal(a, b)

    def test_progress_callback_reports_each_image(self, tmp_path, make_image):
        paths = [make_image(tmp_path / f"i{i}.png", size=(16, 16)) for i in range(3)]
        seen = []
        ImageDataset(paths).load_all(progress=lambda i, total: seen.append((i, total)))
        assert seen[0] == (0, 3)
        assert seen[-1] == (3, 3)

    def test_unreadable_images_are_skipped_not_fatal(self, tmp_path, make_image):
        good = make_image(tmp_path / "good.png", size=(16, 16))
        broken = tmp_path / "broken.png"
        broken.write_text("not an image", encoding="utf-8")
        tensors = ImageDataset([good, broken]).load_all()
        assert len(tensors) == 1

    def test_empty_dataset_returns_empty_list(self):
        assert ImageDataset([]).load_all() == []

    def test_worker_count_never_exceeds_the_image_count(self):
        dataset = ImageDataset([], workers=8)
        assert dataset._worker_count(3) == 3
        assert dataset._worker_count(20) == 8
