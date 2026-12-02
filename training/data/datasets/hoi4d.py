import os
import os.path as osp
import logging
import random
from glob import glob

import cv2
import numpy as np

from data.dataset_util import *
from data.base_dataset import BaseDataset


class HOI4DDataset(BaseDataset):
    def __init__(
        self,
        common_conf,
        HOI4D_DIR: str = "/home/starry/Data/HOI4D/",
        min_num_images: int = 24,
        len_train: int = 100000,
        len_test: int = 10000,
        expand_ratio: int = 4,
    ):
        """
        Initialize the HOI4D Dataset.

        Args:
            common_conf: Configuration object with common settings.
            HOI4D_DIR (str): Directory path to the data.
            min_num_images (int): Minimum number of images per sequence.
            len_train (int): Length of the training dataset.
            len_test (int): Length of the test dataset.
            expand_range (int): Range for expanding nearby image selection.
            get_nearby_thres (int): Threshold for nearby image selection.
        """
        super().__init__(common_conf=common_conf)

        self.debug = common_conf.debug
        self.training = common_conf.training
        self.get_nearby = common_conf.get_nearby
        self.inside_random = common_conf.inside_random
        self.allow_duplicate_img = common_conf.allow_duplicate_img
        
        self.expand_ratio = expand_ratio
        self.HOI4D_DIR = HOI4D_DIR
        self.min_num_images = min_num_images

        self.len_train = len_train
        
        logging.info(f"HOI4D_DIR is {self.HOI4D_DIR}")

        if not osp.exists(self.HOI4D_DIR):
            raise FileNotFoundError(f"{self.HOI4D_DIR} does not exist.")

        self.img_dir = osp.join(self.HOI4D_DIR, 'images')
        self.dynamic_mask_dir = osp.join(self.HOI4D_DIR, 'dynamic_masks')

        self.sequence_list = [
            d for d in os.listdir(self.img_dir)
            if osp.isdir(osp.join(self.img_dir, d))
        ]

        self.sequence_list_len = len(self.sequence_list)

        self.depth_max = 80

        logging.info(f"{'Training'}: HOI4D Data size: {self.sequence_list_len}")
        logging.info(f"{'Training'}: HOI4D dataset length: {len(self)}")

    def get_data(
        self,
        seq_index: int = None,
        img_per_seq: int = None,
        seq_name: str = None,
        ids: list = None,
        aspect_ratio: float = 1.0,
    ) -> dict:
        """
        Retrieve data for a specific sequence.

        Args:
            seq_index (int): Index of the sequence to retrieve.
            img_per_seq (int): Number of images per sequence.
            seq_name (str): Name of the sequence.
            ids (list): Specific IDs to retrieve.
            aspect_ratio (float): Aspect ratio for image processing.

        Returns:
            dict: A batch of data including images, dynamic masks.
            HOI4D dataset doesn't provide camera poses, so we only use its imgs and dynamic masks to train the dynamic prediction head.
        """

        if self.inside_random and (self.training or seq_index is not None):
            seq_index = random.randint(0, self.sequence_list_len - 1)

        if seq_name is None:
            seq_name = self.sequence_list[seq_index]
        
        img_dir_path = osp.join(self.img_dir, seq_name)

        img_list = sorted(glob(osp.join(img_dir_path, "*.png")))
        num_images = len(img_list)
        
        if ids is None:
            ids = np.random.choice(num_images, img_per_seq, replace=self.allow_duplicate_img)

        if self.get_nearby:
            ids = self.get_nearby_ids(ids, num_images, expand_ratio=self.expand_ratio)

        target_image_shape = self.get_target_shape(aspect_ratio)

        seq_intrisics = np.load(osp.join(img_dir_path, 'intrin.npy'))

        images = []
        depths = []
        dynamic_masks = []
        cam_points = []
        world_points = []
        point_masks = []
        extrinsics = []
        intrinsics = []
        original_sizes = []

        for image_idx in ids:
            rgb_file_name =  f'{image_idx:05d}.png'
            mask_file_name = rgb_file_name
            image_filepath = osp.join(self.img_dir, seq_name, rgb_file_name)
            dynamic_mask_filepath = osp.join(self.dynamic_mask_dir, seq_name.replace('images','masks'), mask_file_name)

            intri_opencv = seq_intrisics

            image = read_image_cv2(image_filepath)

            dynamic_mask = cv2.imread(dynamic_mask_filepath, cv2.IMREAD_GRAYSCALE)
            dynamic_mask = dynamic_mask > 0  # Convert to boolean mask

            original_size = np.array(image.shape[:2])

            (
                image,
                depth_map,
                extri_opencv,
                intri_opencv,
                world_coords_points,
                cam_coords_points,
                point_mask,
                _,
                dynamic_mask
            ) = self.process_one_image(
                image,
                None,
                None,
                intri_opencv,
                original_size,
                target_image_shape,
                dynamic_mask=dynamic_mask,
                filepath=image_filepath,
            )

            if (image.shape[:2] != target_image_shape).any():
                logging.error(f"Wrong shape for {seq_name}: expected {target_image_shape}, got {image.shape[:2]}")
                continue

            images.append(image)
            dynamic_masks.append(dynamic_mask)
            intrinsics.append(intri_opencv)
            original_sizes.append(original_size)
            
            # For HOI4D, we don't have depth, extrinsics, etc., so we provide default values
            # Create identity matrix for extrinsics (4x4)
            extri_identity = np.eye(4)[:3]  # Take first 3 rows to make it 3x4
            extrinsics.append(extri_identity)
            
            # Create zero depth map
            zero_depth = np.zeros(image.shape[:2], dtype=np.float32)
            depths.append(zero_depth)
            
            # Create zero tensors for 3D points
            zero_points = np.zeros((*image.shape[:2], 3), dtype=np.float32)
            cam_points.append(zero_points)
            world_points.append(zero_points)
            
            # Create zero mask for points
            zero_mask = np.zeros(image.shape[:2], dtype=bool)
            point_masks.append(zero_mask)

        set_name = "hoi4d"
        batch = {
            "seq_name": set_name + "_" + seq_name,
            "ids": ids,
            "frame_num": len(images),
            "images": images,
            "depths": depths,
            "dynamic_masks": dynamic_masks,
            "extrinsics": extrinsics,
            "intrinsics": intrinsics,
            "cam_points": cam_points,
            "world_points": world_points,
            "point_masks": point_masks,
            "original_sizes": original_sizes,
        }
        return batch