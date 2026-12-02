# Usage:
#     python preprocess_kubric.py --root_dir /path/to/kubric/movi-f [--split train] [--num_processes 4]
#     preprocessed data will be stored in /path/to/kubric/movi-f/preprocessed

import argparse
import os
import os.path as osp
from multiprocessing import Pool, cpu_count
from torch._dynamo.convert_frame import fx_forward_from_src_skip_result
from tqdm import tqdm
from pyquaternion import Quaternion
import numpy as np
import cv2
from PIL import Image
import shutil

def dynamic_instance_list(instance_v, instace_ang_v, v_threshold, palette):
    # only pixels belong to dynamic objects are not zero, but sequence consistent ID.
    # 'dynamic' means the object's velocity is larger than a threshold at this moment.
    # retrun a list of dynamic object ids at this moment.
    dynamic_id_list = []
    for i, _ in enumerate(palette):
        if i>0:
            norm_v = np.sum(instance_v[i-1] ** 2)
            norm_a_v = np.sum(instace_ang_v[i-1] ** 2)
            if (norm_v > v_threshold) or (norm_a_v > 0.1):
                dynamic_id_list.append(i)
    return dynamic_id_list

def dynamic_instance_to_npy(seg, instance_v, instace_ang_v, v_threshold, palette):
    # only pixels belong to dynamic objects are not zero, but sequence consistent ID.
    # 'dynamic' means the object's velocity is larger than a threshold at this moment.
    seg = seg[..., 0]
    seg_dynamic = np.zeros(seg.shape, dtype=np.uint8)
    for i, _ in enumerate(palette):
        # print(i)
        if i>0:
            norm_v = np.sum(instance_v[i-1] ** 2)
            norm_a_v = np.sum(instace_ang_v[i-1] ** 2)
            if (norm_v > v_threshold) or (norm_a_v > 0.1):
                seg_dynamic[seg == i] = i
        else:
            seg_dynamic[seg == i] = 0
    return seg_dynamic

def dynamic_instance_to_rgb(seg, instance_v, instace_ang_v, v_threshold, palette):
    seg = seg[..., 0]
    seg_rgb = np.zeros(seg.shape + (3,), dtype=np.uint8)
    for i, color in enumerate(palette):
        # print(i)
        if i>0:
            norm_v = np.sum(instance_v[i-1] ** 2)
            norm_a_v = np.sum(instace_ang_v[i-1] ** 2)
            if (norm_v > v_threshold) or (norm_a_v > 0.1):
                seg_rgb[seg == i] = color
        else:
            seg_rgb[seg == i] = color
    return seg_rgb

def build_K_from_f_mm(f_mm, sensor_width_mm, image_size, sensor_height_mm=None):
    W, H = image_size
    fx = f_mm * (W / float(sensor_width_mm))
    if sensor_height_mm is not None:
        fy = f_mm * (H / float(sensor_height_mm))
    else:
        fy = fx
    cx = W / 2.0
    cy = H / 2.0
    K = np.array([[fx, 0.0, cx],
                  [0.0, fy, cy],
                  [0.0, 0.0, 1.0]], dtype=float)
    return K

def radial_to_z(D, K):
    # kubric's depth is not the depth from image plane, but from camera center.
    if D.ndim == 3 and D.shape[2] == 1:
        D = D.squeeze(-1)  # (h,w)

    h, w = D.shape
    fx, fy = K[0,0], K[1,1]
    cx, cy = K[0,2], K[1,2]

    u, v = np.meshgrid(np.arange(w), np.arange(h))
    x = (u - cx) / fx
    y = (v - cy) / fy

    norm = np.sqrt(x**2 + y**2 + 1.0)  # (h,w)
    Z = D / norm  # (h,w)
    return Z[..., None]


def convert_pose(pose):
    """
    kubric returns cameras in Z back convention
    Converts the cameras to Z front
    """
    Ts_cw = np.linalg.inv(pose)  # (T, 4, 4)
    T_ca = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    Ts_aw = np.einsum("ij,jk->ik", T_ca, Ts_cw)
    return Ts_aw

def process_single_sequence(args_tuple):
    """
    Process a single sequence to generate dynamic masks.
    This function is designed to be used with multiprocessing.
    
    Args:
        args_tuple: Tuple containing (seq_name, split_dir, threshold)
    
    Returns:
        str: Status message
    """
    seq_name, split_dir, output_root_dir, v_threshold = args_tuple
    output_seq_dir = osp.join(output_root_dir, seq_name)
    os.makedirs(output_seq_dir, exist_ok=True)
    seq_path = osp.join(split_dir, seq_name)

    video = np.load(osp.join(seq_path, 'video.npy'))
    depth = np.load(osp.join(seq_path, 'depth.npy'))
    min_d, max_d = np.load(osp.join(seq_path, 'depth_range.npy'))

    # copy segmentations to the target folder
    shutil.copy(osp.join(seq_path, 'segmentations.npy'), osp.join(output_seq_dir, 'segmentations.npy'))

    velocities = np.load(osp.join(seq_path, 'instances_velocities.npy')).swapaxes(0, 1)
    angular_velocities = np.load(osp.join(seq_path, 'instances_angular_velocities.npy')).swapaxes(0, 1)

    # camera info
    camera = np.load(osp.join(seq_path, 'camera.npz'))

    intrinsic = build_K_from_f_mm(camera['focal_length'], camera['sensor_width'], 
                                  image_size = [depth.shape[1], depth.shape[2]])
    
    np.save(osp.join(output_seq_dir,'intrinsics.npy'), intrinsic)
    cam_positions = np.load(osp.join(seq_path, 'camera_positions.npy'))
    cam_quaternions = np.load(osp.join(seq_path, 'camera_quaternions.npy'))

    # save pose
    c2w_mats = []
    for pos, quat in zip(cam_positions, cam_quaternions):
        q = Quaternion(quat)  
        rot = q.rotation_matrix  # 3×3
        c2w = np.eye(4)
        c2w[:3, :3] = rot
        c2w[:3, 3] = pos
        # c2w_inv = closed_form_inverse_se3(c2w[None])[0]
        c2w = convert_pose(c2w)
        c2w_mats.append(c2w)

    extrinsics_path = osp.join(output_seq_dir, 'extrinsics.txt')
    with open(extrinsics_path, 'w') as f:
        for m in c2w_mats:
            f.write(' '.join(f'{v:.6f}' for v in m.reshape(-1)) + '\n')

    frame_num = video.shape[0]
    num_objects = velocities.shape[1]

    seg_palette = [(0,0,0)] + [tuple(np.random.randint(0, 255, size=3)) for _ in range(num_objects)]

    output_rgb_dir = os.path.join(output_seq_dir, 'rgb')
    os.makedirs(output_rgb_dir, exist_ok=True)
    output_depth_dir = os.path.join(output_seq_dir, 'depth')
    os.makedirs(output_depth_dir, exist_ok=True)

    dynamic_id_list_path = osp.join(output_seq_dir, 'dynamic_ids.txt')
    for i in range(frame_num):
        img = Image.fromarray(video[i])  # RGB
        img.save(os.path.join(output_rgb_dir, f"{i:05d}.png"))
        depth_raw = depth[i]
        depth_scaled = depth_raw / 65535 * (max_d - min_d) + min_d
        depth_z = radial_to_z(depth_scaled, intrinsic)
        cv2.imwrite(os.path.join(output_depth_dir, f"{i:05d}.tiff"), depth_z)

        dynamic_id_list = dynamic_instance_list(velocities[i], angular_velocities[i], v_threshold, seg_palette)
        with open(dynamic_id_list_path, 'a') as f:
                f.write(' '.join(f'{id}' for id in dynamic_id_list) + '\n')

        # dynamic_npy = dynamic_instance_to_npy(segmentations[i], velocities[i], angular_velocities[i], v_threshold, seg_palette)
        # dynamic_rgb = dynamic_instance_to_rgb(segmentations[i], velocities[i], angular_velocities[i], v_threshold, seg_palette)
        # cv2.imwrite(os.path.join(output_dynamic_dir, f"{i:05d}.png"), dynamic_rgb)
        # np.save(osp.join(output_dynamic_dir,f"{i:05d}.npy"), dynamic_npy)


class KubricDataset:
    def __init__(
        self,
        cfg
    ):
        self.root_dir = cfg.root_dir
        self.split = cfg.split
        self.split_dir = osp.join(self.root_dir, cfg.split)
        if not osp.exists(self.split_dir):
            raise FileNotFoundError(f"{self.split_dir} does not exist.")

        self.sequence_list = [
            d for d in os.listdir(self.split_dir)
            if osp.isdir(osp.join(self.split_dir, d))
        ]

        self.sequence_list_len = len(self.sequence_list)


    def process_seq(self, num_processes=None, threshold=0.01):
        """
        Generate dynamic masks for each sequence using multiprocessing.
        
        Args:
            num_processes: Number of processes to use. If None, uses all CPU cores.
            Threshold for instance velocity to identify dynamic objects (default: 0.01).
        """
        if num_processes is None:
            num_processes = cpu_count()
        
        print(f"Processing {len(self.sequence_list)} sequences using {num_processes} processes...")

        output_root_dir = osp.join(self.root_dir, 'preprocessed', self.split)
        os.makedirs(output_root_dir, exist_ok=True)
        
        # Prepare arguments for multiprocessing
        args_list = [(seq_name, self.split_dir, output_root_dir, threshold) for seq_name in self.sequence_list]
        
        # Use multiprocessing to process sequences in parallel with progress bar
        with Pool(processes=num_processes) as pool:
            results = list(tqdm(
                pool.imap(process_single_sequence, args_list),
                total=len(args_list),
                desc="Processing sequences",
                unit="seq"
            ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Preprocess kubric dataset: Generate masks for dynamic objects from instance velocities" 
    )
    parser.add_argument(
        "--root_dir",
        type=str,
        required=True,
        help="Root directory of the kubric data.",
    )

    parser.add_argument(
        "--split",
        type=str,
        default='train',
        help="train, test.",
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
        default=0.01,
        help="Threshold for instance velocity to identify dynamic objects (default: 0.01).",
    )

    args = parser.parse_args()

    dataset = KubricDataset(args)
    dataset.process_seq(
        num_processes=args.num_processes,
        threshold=args.threshold
    )
