import os
import os.path as osp
import logging
import random
from glob import glob

import cv2
import numpy as np

from data.dataset_util import *
from data.base_dataset import BaseDataset


class RealEstate10KDataset(BaseDataset):
    def __init__(
        self,
        common_conf,
        RealEstate10K_DIR: str = "/home/starry/Data/RealEstate10K_Downloader/dataset",
        split: str = "test",
        min_num_images: int = 24,
        len_train: int = 100000,
        len_test: int = 10000,
        expand_ratio: int = 4,
    ):
        """
        Initialize the RealEstate10K Dataset.

        Args:
            common_conf: Configuration object with common settings.
            RealEstate10K_DIR (str): Directory path to the data.
            split (str): Dataset split ('train', 'test', 'validation').
            min_num_images (int): Minimum number of images per sequence.
            len_train (int): Length of the training dataset.
            len_test (int): Length of the test dataset.
            expand_ratio (int): Range for expanding nearby image selection.
        """
        super().__init__(common_conf=common_conf)

        self.debug = common_conf.debug
        self.training = common_conf.training
        self.get_nearby = common_conf.get_nearby
        self.inside_random = common_conf.inside_random
        self.allow_duplicate_img = common_conf.allow_duplicate_img
        
        self.expand_ratio = expand_ratio
        self.RealEstate10K_DIR = RealEstate10K_DIR
        self.split = split
        self.min_num_images = min_num_images

        if self.training:
            self.len_train = len_train
        else:
            self.len_train = len_test
        
        logging.info(f"RealEstate10K_DIR is {self.RealEstate10K_DIR}")
        logging.info(f"Split is {self.split}")

        if not osp.exists(self.RealEstate10K_DIR):
            raise FileNotFoundError(f"{self.RealEstate10K_DIR} does not exist.")

        self.img_dir = osp.join(self.RealEstate10K_DIR, self.split, 'images')
        self.camera_params_dir = osp.join(self.RealEstate10K_DIR, self.split, 'camera_params')

        self.sequence_list = [
            d for d in os.listdir(self.img_dir)
            if osp.isdir(osp.join(self.img_dir, d))
        ]

        self.sequence_list_len = len(self.sequence_list)

        # RealEstate10K typically has depth up to 100 meters
        self.depth_max = 100

        logging.info(f"{'Training' if self.training else 'Testing'}: RealEstate10K Data size: {self.sequence_list_len}")
        logging.info(f"{'Training' if self.training else 'Testing'}: RealEstate10K dataset length: {len(self)}")

    def parse_camera_params(self, camera_params_file):
        """
        Parse camera parameters from the text file.
        
        Args:
            camera_params_file (str): Path to camera parameters file.
            
        Returns:
            numpy.ndarray: 3x3 intrinsic matrix
        """
        with open(camera_params_file, 'r') as f:
            lines = f.readlines()
        
        # Read first valid line as sequence intrinsic (all frames have same intrinsic)
        for line in lines:
            if line.startswith('#'):
                continue
            
            if not line.strip():  # Skip empty lines
                continue
                
            parts = line.strip().split()
            # Extract normalized intrinsic parameters (fx, fy, cx, cy)
            # These are in normalized image coordinates (0,0) to (1,1)
            fx_norm, fy_norm, cx_norm, cy_norm = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
            
            # Build normalized intrinsic matrix
            intrinsic = np.array([
                [fx_norm, 0, cx_norm],
                [0, fy_norm, cy_norm],
                [0, 0, 1]
            ])

            break
            
        return intrinsic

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
            dict: A batch of data including images, camera parameters, etc.
        """

        if self.inside_random and (self.training or seq_index is not None):
            seq_index = random.randint(0, self.sequence_list_len - 1)

        if seq_name is None:
            seq_name = self.sequence_list[seq_index]
        
        img_dir_path = osp.join(self.img_dir, seq_name)
        camera_params_file = osp.join(self.camera_params_dir, seq_name, 'camera_params.txt')
        
        # Get image files and their timestamps
        img_files = sorted(glob(osp.join(img_dir_path, "*.png")))
        num_images = len(img_files)
        
        if ids is None:
            ids = np.random.choice(num_images, img_per_seq, replace=self.allow_duplicate_img)

        if self.get_nearby:
            ids = self.get_nearby_ids(ids, num_images, expand_ratio=self.expand_ratio)

        target_image_shape = self.get_target_shape(aspect_ratio)
        
        # Parse camera parameters
        norm_seq_intrisics = self.parse_camera_params(camera_params_file)
        # Extract timestamps from filenames
        timestamps = []
        for img_file in img_files:
            filename = osp.basename(img_file)
            timestamp = int(filename.replace('.png', ''))
            timestamps.append(timestamp)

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

            img_file_path = osp.join(img_dir_path, img_files[image_idx])
            image = read_image_cv2(img_file_path)
            
            # Scale normalized intrinsic parameters to actual image size
            height, width = image.shape[:2]
            intri_opencv = norm_seq_intrisics * np.array([[width, 1, width], [1, height, height], [1, 1, 1]])
            
            # RealEstate10K doesn't provide dynamic masks, so we create a placeholder
            dynamic_mask = np.zeros(image.shape[:2], dtype=bool)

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
                filepath=img_file,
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

        set_name = "realestate10k"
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
