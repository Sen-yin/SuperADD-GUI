"""Tests for the backbone catalog and the layer presets."""
from src.core.backbones import (
    BACKBONES,
    DEFAULT_BACKBONE,
    LAYER_PRESETS,
    backbone_keys,
    default_layers,
    get_backbone,
    layers_for_preset,
    preset_label,
    valid_layers,
)

#: The layer selections the UI used to offer, hard-coded for ViT-H/16+.
ORIGINAL_LAYER_PRESETS = {
    0: [7, 15, 23, 31],
    1: [5, 11, 17, 23],
    2: [11, 17, 23],
    3: [23],
}


class TestCatalog:
    def test_the_default_backbone_exists(self):
        assert get_backbone(DEFAULT_BACKBONE) is not None

    def test_every_backbone_is_looked_up_by_its_key(self):
        for spec in BACKBONES:
            assert get_backbone(spec.key) is spec

    def test_an_unknown_backbone_is_not_found(self):
        assert get_backbone("dinov3_vitb16plus") is None

    def test_the_keys_are_largest_first(self):
        blocks = [s.blocks for s in BACKBONES]
        assert blocks == sorted(blocks, reverse=True)

    def test_the_keys_match_the_specs(self):
        assert set(backbone_keys()) == {s.key for s in BACKBONES}

    def test_every_backbone_names_its_weight_file(self):
        for spec in BACKBONES:
            assert spec.weights_file.startswith(spec.key)
            assert spec.weights_file.endswith(".pth")

    def test_the_default_is_the_biggest(self):
        assert get_backbone(DEFAULT_BACKBONE).blocks == max(
            s.blocks for s in BACKBONES
        )


class TestLayerPresets:
    def test_they_stay_inside_the_model(self):
        # The whole point: an index past the last block crashes the run.
        for spec in BACKBONES:
            for index in range(len(LAYER_PRESETS)):
                layers = layers_for_preset(index, spec.blocks)
                assert layers, f"{spec.key} preset {index} produced nothing"
                for layer in layers:
                    assert 0 <= layer < spec.blocks

    def test_they_are_ascending(self):
        for spec in BACKBONES:
            for index in range(len(LAYER_PRESETS)):
                layers = layers_for_preset(index, spec.blocks)
                assert layers == sorted(layers)

    def test_they_have_no_duplicates(self):
        for spec in BACKBONES:
            for index in range(len(LAYER_PRESETS)):
                layers = layers_for_preset(index, spec.blocks)
                assert len(layers) == len(set(layers))

    def test_the_vit_h_presets_are_unchanged(self):
        # Existing models were trained with these exact layers, so the
        # presets must not drift.
        spec = get_backbone("dinov3_vith16plus")
        for index, expected in ORIGINAL_LAYER_PRESETS.items():
            assert layers_for_preset(index, spec.blocks) == expected

    def test_the_shallow_presets_stay_distinct(self):
        # On a 12-block model the fractions used to collapse onto each
        # other, leaving two presets that meant the same thing.
        spec = get_backbone("dinov3_vitb16")
        seen = set()
        for index in range(len(LAYER_PRESETS)):
            layers = tuple(layers_for_preset(index, spec.blocks))
            seen.add(layers)
        assert len(seen) == len(LAYER_PRESETS)

    def test_a_deeper_model_gets_deeper_layers(self):
        shallow = layers_for_preset(0, get_backbone("dinov3_vitb16").blocks)
        deep = layers_for_preset(0, get_backbone("dinov3_vith16plus").blocks)
        assert deep[-1] > shallow[-1]

    def test_the_single_layer_preset_is_the_original_one(self):
        for spec in BACKBONES:
            single = layers_for_preset(len(LAYER_PRESETS) - 1, spec.blocks)
            assert len(single) == 1
            assert 0 <= single[0] < spec.blocks

    def test_an_out_of_range_preset_falls_back(self):
        spec = get_backbone("dinov3_vith16plus")
        assert layers_for_preset(99, spec.blocks) == layers_for_preset(0, spec.blocks)

    def test_a_model_without_blocks_yields_nothing(self):
        assert layers_for_preset(0, 0) == []


class TestHelpers:
    def test_the_default_layers_are_the_first_preset(self):
        spec = get_backbone(DEFAULT_BACKBONE)
        assert default_layers(spec.blocks) == layers_for_preset(0, spec.blocks)

    def test_the_label_lists_the_layers(self):
        spec = get_backbone("dinov3_vith16plus")
        assert preset_label(0, spec.blocks) == "7, 15, 23, 31"

    def test_the_valid_layers_cover_the_model(self):
        assert valid_layers(12) == list(range(12))
        assert valid_layers(0) == []


class TestConfigValidation:
    """A bad layer index must be caught before the run dies."""

    def _config(self, **kwargs):
        from src.engine.trainer import TrainConfig

        base = {"device": "cpu", "patch_size": 640, "patch_overlap": 128}
        base.update(kwargs)
        return TrainConfig(**base)

    def test_a_valid_config_has_no_problems(self):
        config = self._config(backbone="dinov3_vitb16", layers=[2, 5, 8, 11])
        assert config.validate() == []

    def test_a_layer_past_the_end_is_reported(self):
        config = self._config(backbone="dinov3_vitb16", layers=[7, 15, 23, 31])
        problems = config.validate()
        assert any("特征层" in p for p in problems)

    def test_an_unknown_backbone_is_reported(self):
        config = self._config(backbone="dinov3_vitb16plus", layers=[7])
        problems = config.validate()
        assert any("骨干网络" in p for p in problems)

    def test_a_negative_layer_is_reported(self):
        config = self._config(backbone="dinov3_vith16plus", layers=[-1])
        problems = config.validate()
        assert any("特征层" in p for p in problems)

    def test_the_default_config_is_valid(self):
        from src.engine.trainer import TrainConfig

        config = TrainConfig(device="cpu")
        assert config.validate() == []
