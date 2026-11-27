from industrial.dataset import MVTecAD2Dataset
from industrial.model import SuperADD
import numpy as np
from torchvision import transforms
from industrial.paths import get_root_config, get_dataset_path, get_model_path

#: How many transformer blocks each DINOv3 backbone has.
#:
#: A feature layer past the end of the backbone makes the model fail
#: halfway through the run, so it is checked up front.
BACKBONE_BLOCKS = {
    'dinov3_vits16plus': 12,
    'dinov3_vitb16': 12,
    'dinov3_vitl16': 24,
    'dinov3_vitl16plus': 24,
    'dinov3_vith16plus': 32,
}


def validate_config(config: dict) -> list[str]:
    """Return the problems with the config (empty means valid)."""
    problems = []

    backbone = config.get('backbone')
    blocks = BACKBONE_BLOCKS.get(backbone)
    if blocks is None:
        problems.append(
            f'未知的骨干网络 {backbone!r}，可用：{", ".join(BACKBONE_BLOCKS)}')
        return problems

    layers = config.get('layers') or []
    too_high = [x for x in layers if x >= blocks]
    if too_high:
        problems.append(
            f'特征层 {too_high} 超出 {backbone} 的层数范围（0-{blocks - 1}）')

    return problems


def main() -> None:

    config = get_root_config()

    problems = validate_config(config)
    if problems:
        raise SystemExit('配置有误：\n  - ' + '\n  - '.join(problems))

    dataset_path = get_dataset_path('mvtec_ad_2')

    for category in config['categories']:
        print(f'processing category {category}')

        # reproducible seed
        np.random.seed(42)

        train_data = MVTecAD2Dataset(dataset_path, category, 'train', transform=transforms.ToTensor())

        # access subsampled fraction of train data
        train_images = [train_data[i].image for i in range(0, len(train_data), config['train_fraction'])]

        # create model
        model = SuperADD(backbone=config['backbone'],
                         layers=config['layers'],
                         resize_factor=config['patch_size'] / 1024,
                         patch_size=config['patch_size'],
                         patch_overlap=config['patch_overlap'],
                         max_database_size=config['max_database_size'],
                         threshold_fraction=config['threshold_fraction'],
                         subsampling_iterations=config['subsampling_iterations'],
                         threshold_percentile=config['threshold_percentile'],
                         threshold_factor=config['threshold_factor'],
                         evaluation_downscale=config['evaluation_downscale'],
                         closing_radius=config['closing_radius'],
                         closing_angles=config['closing_angles'],
                         closing_lower_threshold=config['closing_lower_threshold'],
                         binary_erosion=config['binary_erosion'],
                         brightness_augmentation=config['brightness_augmentation'],
                         device='cuda')

        # train model on anomaly free images
        model.train(train_images)

        # store model to disk
        model_path = get_model_path(category)
        model.to_disk(model_path)

if __name__ == "__main__":
    main()
