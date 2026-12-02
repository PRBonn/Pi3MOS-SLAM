
"""
VKITTI Dataset Dynamic Mask Generation Script

This script generates dynamic object masks for the VKITTI dataset using scene flow
and ground truth camera poses. It identifies dynamic objects by comparing the
actual scene flow with the expected motion for static points.

Usage:
    python preprocess_vkitti.py --root_dir /path/to/vkitti/data [--threshold 0.05] [--kernel_size 3] [--num_processes 8]

Parameters:
    --root_dir: Root directory of the VKITTI dataset
    --threshold: Motion difference threshold for dynamic object detection (default: 0.05)
    --kernel_size: Morphological kernel size for noise removal (default: 3)
    --num_processes: Number of parallel processes (default: CPU core count)

Note:
    The script uses forward scene flow for all frames except the last one, and backward scene flow for the last frame
    to ensure complete coverage of all frames in the sequence.
"""

import argparse
import os
import os.path as osp
import glob
from multiprocessing import Pool, cpu_count
from tqdm import tqdm

import cv2
import numpy as np

import sys
import os

# Add the parent directory to the path to allow imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dataset_util import depth_to_world_coords_points
from pi3.utils.basic import write_ply
from pi3.utils.geometry import closed_form_inverse_se3

def process_single_sequence(args_tuple):
    """
    Process a single sequence to generate dynamic masks.
    This function is designed to be used with multiprocessing.
    
    Args:
        args_tuple: Tuple containing (rgb_path, root_dir, threshold, kernel_size)
    
    Returns:
        str: Status message
    """
    rgb_path, root_dir, threshold, kernel_size = args_tuple
    
    try:
        parts = rgb_path.split('/')
        rgb_idx = parts.index("rgb")
        scene_dir = osp.join(root_dir, *parts[:rgb_idx])
        dynamic_dir = osp.join(scene_dir, "dynamic")
        
        # Check if the dynamic directory exists before creating it
        if not os.path.exists(dynamic_dir):
            os.makedirs(dynamic_dir)

        # Parse camera_id, assuming the last part contains the id
        try:
            camera_id = int(parts[rgb_idx + 1].split('_')[-1])
        except Exception as e:
            return f"Failed to parse camera_id: {rgb_path}, error: {e}"

        camera_subdir = osp.join(dynamic_dir, f'Camera_{camera_id}')
        if not os.path.exists(camera_subdir):
            os.makedirs(camera_subdir)

        # Get the base path for the scene
        seq_base = "/".join(parts[:2])
        extrinsic_path = osp.join(root_dir, seq_base, "extrinsic.txt")
        intrinsic_path = osp.join(root_dir, seq_base, "intrinsic.txt")

        # Load camera parameters
        try:
            camera_parameters = np.loadtxt(
                extrinsic_path,
                delimiter=" ",
                skiprows=1
            )
            camera_parameters = camera_parameters[camera_parameters[:, 1] == camera_id]

            camera_intrinsic = np.loadtxt(
                intrinsic_path,
                delimiter=" ",
                skiprows=1
            )
            camera_intrinsic = camera_intrinsic[camera_intrinsic[:, 1] == camera_id]
        except Exception as e:
            return f"Error loading camera parameters for {rgb_path}: {e}"

        num_images = len(camera_parameters)
        processed_frames = 0
        
        for idx in range(num_images):
            # Build depth image paths
            depth_path = osp.join(root_dir, rgb_path, f"depth_{idx:05d}.png").replace("/rgb", "/depth")

            # using_forward_flow = True
            if idx< num_images - 1:
                using_forward_flow = True
                sf_path = osp.join(root_dir, rgb_path, f"sceneFlow_{idx:05d}.png").replace("/rgb", "/forwardSceneFlow")
            else:
                using_forward_flow = False
                sf_path = osp.join(root_dir, rgb_path, f"backwardSceneFlow_{idx:05d}.png").replace("/rgb", "/backwardSceneFlow")

            # using_forward_flow = True
            # if idx < 1:
            #     using_forward_flow = True
            #     sf_path = osp.join(root_dir, rgb_path, f"sceneFlow_{idx:05d}.png").replace("/rgb", "/forwardSceneFlow")
            # else:
            #     using_forward_flow = False
            #     sf_path = osp.join(root_dir, rgb_path, f"backwardSceneFlow_{idx:05d}.png").replace("/rgb", "/backwardSceneFlow")

            # Load depth images
            depth = cv2.imread(depth_path, cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH)
            depth = depth / 100
            # use valid depth only
            depth_mask = depth > 100.0

            # Load scene flow
            sceneflow = cv2.imread(sf_path, cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH)
            sceneflow = ((sceneflow * 2.0 / 65535.0) - 1.0) * 10.0
            # bgr -> rgb
            sceneflow = sceneflow[:, :, [2, 1, 0]]
            
            # Load camera extrinsics
            extri0 = camera_parameters[idx][2:].reshape(4, 4)[:3]
            if using_forward_flow:
                extri1 = camera_parameters[idx+1][2:].reshape(4, 4)[:3]
            else:
                extri1 = camera_parameters[idx-1][2:].reshape(4, 4)[:3]

            # Load camera intrinsics
            intri0 = np.eye(3)
            intri0[0, 0] = camera_intrinsic[idx][-4]
            intri0[1, 1] = camera_intrinsic[idx][-3]
            intri0[0, 2] = camera_intrinsic[idx][-2]
            intri0[1, 2] = camera_intrinsic[idx][-1]

            # Get points for both frames
            world_coords_points_0, cam_coords_points_0, point_mask_0 = (
                depth_to_world_coords_points(depth, extri0, intri0)
            )

            # Calculate camera motion from frame 0 to frame 1
            world_from_camera0 = closed_form_inverse_se3(extri0[None])[0]
            camera1_from_camera0 = np.dot(extri1, world_from_camera0)
            
            # Extract rotation and translation
            R_0to1 = camera1_from_camera0[:3, :3]
            t_0to1 = camera1_from_camera0[:3, 3]

            # Calculate expected motion for static points
            # For static points: expected_motion = R * p0 + t - p0
            # where p0 is the 3D point in camera0 coordinates
            expected_motion = np.zeros_like(cam_coords_points_0)
            
            expected_motion = np.dot(cam_coords_points_0, R_0to1.T) + t_0to1 - cam_coords_points_0

            # Calculate motion difference
            motion_diff = np.linalg.norm(sceneflow - expected_motion, axis=2)
            
            # Threshold to identify dynamic objects
            dynamic_mask = motion_diff > threshold
            dynamic_mask[depth_mask] = 0

            # Remove noise using morphological operations
            # Convert to uint8 for morphological operations
            dynamic_mask_uint8 = dynamic_mask.astype(np.uint8)
            
            # Create a kernel for morphological operations
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
            
            # Remove small noise by opening (erosion followed by dilation)
            # This removes small isolated pixels
            dynamic_mask_cleaned = cv2.morphologyEx(dynamic_mask_uint8, cv2.MORPH_OPEN, kernel)
            
            # Fill small gaps and holes using closing (dilation followed by erosion)
            # This fills small holes and connects nearby regions
            dynamic_mask_cleaned = cv2.morphologyEx(dynamic_mask_cleaned, cv2.MORPH_CLOSE, kernel)
            
            # Convert back to boolean
            dynamic_mask = dynamic_mask_cleaned.astype(bool)

            # Save the dynamic mask
            mask_save_path = osp.join(camera_subdir, f"dynamic_{idx:05d}.png")
            dynamic_mask_vis = (dynamic_mask.astype(np.uint8)) * 255
            cv2.imwrite(mask_save_path, dynamic_mask_vis)
            
            processed_frames += 1
        
        return f"Successfully processed {rgb_path}: {processed_frames} frames"
        
    except Exception as e:
        return f"Error processing {rgb_path}: {str(e)}"


class VkittiDataset:
    def __init__(
        self,
        cfg
    ):
        txt_path = osp.join(cfg.root_dir, "sequence_list.txt")

        if osp.exists(txt_path):
            with open(txt_path, 'r') as f:
                sequence_list = [line.strip() for line in f.readlines()]
        else:
            # Generate sequence list and save to txt            
            sequence_list = glob.glob(osp.join(cfg.root_dir, "*/*/*/rgb/*"))            
            sequence_list = [file_path.split(cfg.root_dir)[-1].lstrip('/') for file_path in sequence_list]
            sequence_list = sorted(sequence_list)

            # Save to txt file
            with open(txt_path, 'w') as f:
                f.write('\n'.join(sequence_list))
        
        self.root_dir = cfg.root_dir
        self.sequence_list = sequence_list
        self.sequence_list_len = len(self.sequence_list)

    def getDynamicMask(self, num_processes=None, threshold=0.05, kernel_size=3):
        """
        Generate dynamic masks for each sequence using multiprocessing.
        
        Args:
            num_processes: Number of processes to use. If None, uses all CPU cores.
            threshold: Threshold for motion difference to identify dynamic objects (default: 0.05)
            kernel_size: Size of morphological kernel (default: 3)
        """
        if num_processes is None:
            num_processes = cpu_count()
        
        print(f"Processing {len(self.sequence_list)} sequences using {num_processes} processes...")
        print(f"Parameters: threshold={threshold}, kernel_size={kernel_size}")
        
        # Prepare arguments for multiprocessing
        args_list = [(rgb_path, self.root_dir, threshold, kernel_size) for rgb_path in self.sequence_list]
        
        # Use multiprocessing to process sequences in parallel with progress bar
        with Pool(processes=num_processes) as pool:
            results = list(tqdm(
                pool.imap(process_single_sequence, args_list),
                total=len(args_list),
                desc="Processing sequences",
                unit="seq"
            ))
        
        # Print results
        print("\nProcessing Results:")
        for result in results:
            print(result)




if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Preprocess vkitti dataset: Generate masks for dynamic objects from scene flow and GT poses" 
    )
    parser.add_argument(
        "--root_dir",
        type=str,
        required=True,
        help="Root directory of the vkitti data.",
    )
    parser.add_argument(
        "--num_processes",
        type=int,
        default=None,
        help="Number of processes to use (default: number of CPU cores).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.05,
        help="Threshold for motion difference to identify dynamic objects (default: 0.05).",
    )
    parser.add_argument(
        "--kernel_size",
        type=int,
        default=3,
        help="Size of morphological kernel for noise removal (default: 3).",
    )

    args = parser.parse_args()

    dataset = VkittiDataset(args)
    dataset.getDynamicMask(
        num_processes=args.num_processes,
        threshold=args.threshold,
        kernel_size=args.kernel_size
    )
