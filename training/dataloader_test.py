import os
import sys
import cv2
import numpy as np
from torch.utils.data import DataLoader, Dataset, DistributedSampler, IterableDataset, Sampler

# Add parent directory to Python path to import pi3 module
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import argparse
from hydra import initialize, compose
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from data.worker_fn import get_worker_init_fn

from pi3.utils.basic import load_images_as_tensor, write_ply


os.environ["HYDRA_FULL_ERROR"] = "1"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train model with configurable YAML file")
    
    parser.add_argument(
        "--config", 
        type=str, 
        default="default",
        help="Name of the config file (without .yaml extension, default: default)"
    )
    args = parser.parse_args()
    
    with initialize(version_base=None, config_path="config"):
        cfg = compose(config_name=args.config)

    train_conf = cfg.data.train

    dataset = instantiate(train_conf.dataset, common_config=train_conf.common_config, _recursive_=False)

    images = dataset[(0, 2, 1.0)]['images']
    dynamic_masks = dataset[(0, 2, 1.0)]['dynamic_masks']

    # world_points = dataset[(0, 2, 1.0)]['world_points']
    # for idx, points in enumerate(world_points):
    #     write_ply(points.cpu(), path=f'world_points_{idx}.ply')

    for idx, (image, mask) in enumerate(zip(images, dynamic_masks)):
        # Convert tensor to numpy array and then to uint8
        mask_np = mask.numpy().astype(np.uint8)
        mask_vis = mask_np * 255
        cv2.imshow(f"dynamic_mask_{idx}", mask_vis)
        
        # Display image
        image_vis = image.numpy() if not isinstance(image, np.ndarray) else image.copy()
        image_vis = np.transpose(image_vis, (1, 2, 0))  # (C, H, W) -> (H, W, C)
        image_vis = (image_vis * 255).astype(np.uint8)  # float32 -> uint8
        image_vis = cv2.cvtColor(image_vis, cv2.COLOR_RGB2BGR)  # RGB -> BGR
        cv2.imshow(f"image_{idx}", image_vis)
    
    print("Press any key in the image window to close.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


