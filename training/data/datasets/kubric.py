import os
import os.path as osp
import logging
import random
import glob

import cv2
import numpy as np

from data.dataset_util import *
from data.base_dataset import BaseDataset


class KubricDataset(BaseDataset):
    def __init__(
        self,
        common_conf,
        split: str = "train",
        Kubric_DIR: str = "/data/kubric/movi-f/",
        min_num_images: int = 24,
        len_train: int = 100000,
        len_test: int = 10000,
        expand_ratio: int = 8,
    ):
        """
        Initialize the KubricDataset.

        Args:
            common_conf: Configuration object with common settings.
            split (str): Dataset split, either 'train' or 'validation'.
            Kubric_DIR (str): Directory path to VKitti data.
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
        self.Kubric_DIR = Kubric_DIR
        self.min_num_images = min_num_images

        if split == "train":
            self.len_train = len_train
        elif split == "validation":
            self.len_train = len_test
        else:
            raise ValueError(f"Invalid split: {split}")
        
        logging.info(f"Kubric_DIR is {self.Kubric_DIR}")

        self.split_dir = osp.join(self.Kubric_DIR, split)
        if not osp.exists(self.split_dir):
            raise FileNotFoundError(f"{self.split_dir} does not exist.")

        self.sequence_list = [
            d for d in os.listdir(self.split_dir)
            if osp.isdir(osp.join(self.split_dir, d))
        ]

        self.sequence_list_len = len(self.sequence_list)

        self.depth_max = 80

        status = "Training" if self.training else "Testing"
        logging.info(f"{status}: Kubric Real Data size: {self.sequence_list_len}")
        logging.info(f"{status}: Kubric Data dataset length: {len(self)}")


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
            dict: A batch of data including images, depths, and other metadata.
        """

        if self.inside_random and (self.training or seq_index is not None):
            seq_index = random.randint(0, self.sequence_list_len - 1)

        if seq_name is None:
            seq_name = self.sequence_list[seq_index]

        # Load camera parameters
        try:
            camera_intrinsic = np.load(osp.join(self.split_dir, seq_name, 'intrinsics.npy'))
            camera_extrinsics = np.loadtxt(osp.join(self.split_dir, seq_name, 'extrinsics.txt'))
            camera_extrinsics = camera_extrinsics.reshape(-1, 4, 4)

        except Exception as e:
            logging.error(f"Error loading camera parameters for {seq_name}: {e}")
            raise

        # Load Dynamic IDs
        dynamic_ids_all = []
        dynamic_id_path = osp.join(self.split_dir, seq_name, 'dynamic_ids.txt')
        with open(dynamic_id_path, 'r') as f:
            for line in f:
                dynamic_ids = [int(x) for x in line.strip().split()]
                dynamic_ids_all.append(dynamic_ids)

        # Load segmentation
        segmentations = np.load(osp.join(self.split_dir, seq_name, 'segmentations.npy'))

        num_images = camera_extrinsics.shape[0]

        if ids is None:
            ids = np.random.choice(num_images, img_per_seq, replace=self.allow_duplicate_img)

        if self.get_nearby:
            ids = self.get_nearby_ids(ids, num_images, expand_ratio=self.expand_ratio)

        # 1. Find all object IDs that moved during the given time range [min_id, max_id]
        #    We iterate over each frame in the range and add its dynamic IDs into a set (no duplicates).
        min_id = min(ids)
        max_id = max(ids)
        active_ids = set()
        for frame_idx in range(min_id, max_id + 1):
            active_ids.update(dynamic_ids_all[frame_idx])
        active_ids = np.array(list(active_ids))


        target_image_shape = self.get_target_shape(aspect_ratio)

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
            image_filepath = osp.join(self.split_dir, seq_name, 'rgb', f"{image_idx:05d}.png")
            depth_filepath = osp.join(self.split_dir, seq_name, 'depth', f"{image_idx:05d}.tiff")

            image = read_image_cv2(image_filepath)
            depth_map = cv2.imread(depth_filepath, cv2.IMREAD_UNCHANGED)

            depth_map = threshold_depth_map(depth_map, max_percentile=-1, min_percentile=-1, max_depth=self.depth_max)
            
            # caculate dynamic mask
            seg = segmentations[image_idx, ..., 0]
            dynamic_mask = np.isin(seg, active_ids).astype(np.uint8)

            assert image.shape[:2] == depth_map.shape, f"Image and depth shape mismatch: {image.shape[:2]} vs {depth_map.shape}"

            original_size = np.array(image.shape[:2])

            # Process camera matrices
            extri_opencv = camera_extrinsics[image_idx]
            extri_opencv = extri_opencv[:3]

            intri_opencv = camera_intrinsic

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
                depth_map,
                extri_opencv,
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
            depths.append(depth_map)
            dynamic_masks.append(dynamic_mask)
            extrinsics.append(extri_opencv)
            intrinsics.append(intri_opencv)
            cam_points.append(cam_coords_points)
            world_points.append(world_coords_points)
            point_masks.append(point_mask)
            original_sizes.append(original_size)

        set_name = "Kubric"
        batch = {
            "seq_name": set_name + '_' + seq_name,
            "ids": ids,
            "frame_num": len(extrinsics),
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