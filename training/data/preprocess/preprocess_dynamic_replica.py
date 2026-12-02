import argparse
import os
import os.path as osp
from glob import glob
import pickle
import json
import shutil
import gzip
import torch
from torchvision import transforms
from collections import defaultdict

import numpy as np
import cv2
from PIL import Image
from tqdm import tqdm
from dataclasses import dataclass
from typing import List, Optional

from multiprocessing import Pool, cpu_count

from pytorch3d.implicitron.dataset.types import (
    FrameAnnotation as ImplicitronFrameAnnotation,
    load_dataclass
)

def process_single_sequence(args_tuple):
    """
    Process a single sequence to generate dynamic masks.
    This function is designed to be used with multiprocessing.
    
    Args:
        args_tuple: Tuple containing (rgb_path, root_dir, threshold, kernel_size)
    
    Returns:
        str: Status message
    """
    seq_path, threshold = args_tuple

    # load 3d track, camera, depth, 2d track -> 3d trac
    instance_dir = osp.join(seq_path, "instance_id_maps")
    map_png = sorted(glob(osp.join(instance_dir, "*.png")))
    map_pkl = sorted(glob(osp.join(instance_dir, "*.pkl")))
    transform = transforms.ToTensor()

    obj_list = []
    for png_path in map_png:
        with Image.open(png_path) as img:
            tensor_image = transform(img)
            obj_list.append(tensor_image)
            
    pkl_list = []
    for pkl_path in map_pkl:
        with open(pkl_path, 'rb') as file:
            data = pickle.load(file)
            pkl_list.append(data)
    # only left camera have trajs, so 
    directory_record_path = osp.join(osp.dirname(seq_path), "processed_dir.json")
    if "right" in seq_path:
        if osp.exists(directory_record_path):
            name = osp.basename(seq_path.replace("right", "left"))
            with open(directory_record_path, 'r') as file:
                data = json.load(file)
            if name in data:
                all_dynamic = False
                dynamic_id = torch.tensor(data[name], dtype=torch.int16)
            else:
                all_dynamic = True
        else:
            all_dynamic = True
    else:
        obj_masks = torch.stack(obj_list, dim=0)
        
        # load track and find dynamic
        track_dir = osp.join(seq_path, "trajectories")
        track_paths = sorted(glob(osp.join(track_dir, "*.pth")))

        trajs_2d, trajs_3d, imgs, visibles, instances = [],[],[],[],[]
        for path in track_paths:
            # [N,3],[H,W,3],[N]
            info = torch.load(path)
            traj_3d = info['traj_3d_world']
            traj_2d = info['traj_2d']
            # only for the left view
            img = info['img']
            visible = info['verts_inds_vis']
            instance = info['instances']
            trajs_2d.append(traj_2d)
            trajs_3d.append(traj_3d)
            imgs.append(img)
            visibles.append(visible)
            instances.append(instance)
        trajs_2d = torch.stack(trajs_2d, dim=0)
        trajs_3d = torch.stack(trajs_3d, dim=0)
        imgs = torch.stack(imgs, dim=0)
        visibles = torch.stack(visibles, dim=0)
        instances = torch.stack(instances, dim=0)

        # calculate distance
        distances = torch.sqrt(torch.sum(torch.diff(trajs_3d, dim=0) ** 2, dim=2))
        # Determine whether the maximum moving distance of each point between all time frames is greater than the threshold
        is_dynamic = (torch.max(distances, dim=0).values) >= threshold
        d_instance = instances[:, is_dynamic]
        # Determine whether an obj is dynamic
        total_counts = torch.bincount(instances.view(-1).to(torch.int64))
        counts = torch.bincount(d_instance.view(-1).to(torch.int64), minlength=total_counts.shape[0])
            
        half_total_counts = total_counts / 2
        id_mask = (counts > half_total_counts)[total_counts != 0]
    
        # obj id image -> dynamic mask
        obj_id = torch.unique(obj_masks)
        if id_mask.shape[0] == obj_id.shape[0]:
            dynamic_id = obj_id[id_mask]
            all_dynamic = (dynamic_id.shape[0] == (obj_id.shape[0]-1))
        else:
            all_dynamic = False
            if all(id_mask[1:]):
                all_dynamic = True
    
    # [1, H, W]
    save_dir = osp.join(seq_path, "dynamic_masks")
    if all_dynamic:
        src_dir = osp.join(seq_path, "masks")
        # Copy the masks directory instead of renaming to preserve original
        if osp.exists(save_dir):
            shutil.rmtree(save_dir)
        shutil.copytree(src_dir, save_dir)
    else:
        dirname = osp.basename(seq_path)
        os.makedirs(save_dir, exist_ok=True)
        for i, obj_mask in enumerate(obj_list):
            obj_mask = obj_mask.squeeze(0)
            dynamic_mask = torch.zeros_like(obj_mask, dtype=torch.bool)

            for d_id in dynamic_id:
                dynamic_mask |= (obj_mask == d_id)      
                
            base_name = osp.basename(map_png[i])
            save_path = osp.join(save_dir, base_name)
            dynamic_mask_img = dynamic_mask.to(torch.uint8) * 255
            img = Image.fromarray(dynamic_mask_img.cpu().numpy(), 'L')
            img.save(save_path)
            
        if osp.exists(directory_record_path):
            with open(directory_record_path, 'r') as json_file:
                existing_data = json.load(json_file)
        else:
            existing_data = {}
        
        existing_data[dirname] = dynamic_id.tolist()
        with open(directory_record_path, 'w') as json_file:
            json.dump(existing_data, json_file)            


@dataclass
class DynamicReplicaFrameAnnotation(ImplicitronFrameAnnotation):
    """A dataclass used to load annotations from .json for Dynamic Replica."""

    camera_name: Optional[str] = None
    instance_id_map_path: Optional[str] = None
    flow_forward: Optional[str] = None
    flow_forward_mask: Optional[str] = None
    flow_backward: Optional[str] = None
    flow_backward_mask: Optional[str] = None
    trajectories: Optional[str] = None

def _get_pytorch3d_camera(entry_viewpoint, image_size, scale: float):
    """
    Convert the camera parameters stored in an annotation to PyTorch3D convention.

    Returns:
        R, tvec, focal, principal_point
    """
    assert entry_viewpoint is not None
    principal_point = torch.tensor(entry_viewpoint.principal_point, dtype=torch.float)
    focal_length = torch.tensor(entry_viewpoint.focal_length, dtype=torch.float)
    half_image_size_wh_orig = (
        torch.tensor(list(reversed(image_size)), dtype=torch.float) / 2.0
    )

    fmt = entry_viewpoint.intrinsics_format
    if fmt.lower() == "ndc_norm_image_bounds":
        rescale = half_image_size_wh_orig
    elif fmt.lower() == "ndc_isotropic":
        rescale = half_image_size_wh_orig.min()
    else:
        raise ValueError(f"Unknown intrinsics format: {fmt}")

    principal_point_px = half_image_size_wh_orig - principal_point * rescale
    focal_length_px = focal_length * rescale

    # Prepare rotation and translation for PyTorch3D
    R = torch.tensor(entry_viewpoint.R, dtype=torch.float)
    T = torch.tensor(entry_viewpoint.T, dtype=torch.float)
    R_pytorch3d = R.clone()
    T_pytorch3d = T.clone()
    T_pytorch3d[..., :2] *= -1
    R_pytorch3d[..., :, :2] *= -1
    tvec = T_pytorch3d
    R = R_pytorch3d

    return R, tvec, focal_length_px, principal_point_px


class DynamicReplicaDataset:
    def __init__(
        self,
        cfg
    ):
        self.split_dir = osp.join(cfg.root_dir, cfg.split)
        if not osp.exists(self.split_dir):
            raise FileNotFoundError(f"{self.split_dir} does not exist.")

        frame_annotations_file = osp.join(self.split_dir, f"frame_annotations_{cfg.split}.jgz")
        with gzip.open(frame_annotations_file, "rt", encoding="utf8") as zipfile:
            frame_annots_list = load_dataclass(zipfile, List[DynamicReplicaFrameAnnotation])

        # Group frames by sequence and camera
        self.seq_annot = defaultdict(lambda: defaultdict(list))
        for frame_annot in frame_annots_list:
            self.seq_annot[frame_annot.sequence_name][frame_annot.camera_name].append(
                frame_annot
            )
            
        self.sequence_list = [
            d for d in os.listdir(self.split_dir)
            if osp.isdir(osp.join(self.split_dir, d))
        ]

        self.sequence_list_len = len(self.sequence_list)

    # obtain camera poses and intrinsics from frame_annotations file
    def obtainCamera(self):
        for seq in tqdm(self.sequence_list, desc=f"obtain camera meta data...."):
            parts = seq.split('_')
            seq_id = parts[0] + '_obj'
            cam = parts[-1]

            out_cam_dir = osp.join(self.split_dir, seq, "cameras")
            if not osp.exists(out_cam_dir):
                os.makedirs(out_cam_dir)

            for framedata in self.seq_annot[seq_id][cam]:
                timestamp = framedata.frame_timestamp
                viewpoint = framedata.viewpoint
                R, t, focal, pp = _get_pytorch3d_camera(
                    viewpoint, framedata.image.size, scale=1.0
                )
                intrinsics = np.eye(3)
                intrinsics[0, 0] = focal[0].item()
                intrinsics[1, 1] = focal[1].item()
                intrinsics[0, 2] = pp[0].item()
                intrinsics[1, 2] = pp[1].item()
                pose = np.eye(4)
                # Invert the camera pose.
                # pose[:3, :3] = R.numpy().T
                # pose[:3, 3] = -R.numpy().T @ t.numpy()
                pose[:3, :3] = R.numpy()
                pose[:3, 3] = t.numpy()

                out_cam_path = osp.join(out_cam_dir, f"{timestamp}.npz")
                np.savez(out_cam_path, intrinsics=intrinsics, pose=pose)
    
    

    def getDynamicMask(self, num_processes=None, threshold=0.0001):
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
        print(f"Parameters: threshold={threshold}")
        
        # Prepare arguments for multiprocessing
        args_list = [(osp.join(self.split_dir, seq), threshold) for seq in self.sequence_list]
        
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
        description="Preprocess dynamic replica dataset: Generate masks for dynamic objects from object mask and 3d traj" 
    )

    parser.add_argument(
        "--root_dir",
        type=str,
        required=True,
        help="Root directory of the dataset.",
    )

    parser.add_argument(
        "--split",
        type=str,
        default='train',
        help="train, test, valid, real.",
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
        default=0.001,
        help="Threshold for motion difference to identify dynamic objects (default: 0.05).",
    )

    args = parser.parse_args()

    dataset = DynamicReplicaDataset(args)
    dataset.obtainCamera()
    dataset.getDynamicMask(
        num_processes=args.num_processes,
        threshold=args.threshold,
    )



'''
some sequence have problem, obj list lacks an id
    img_names = [
        "2960d2-7_obj_source_left",
        "746af7-7_obj_source_left",
        "174239-7_obj_source_left",
        "4e331d-7_obj_source_left",
        "2960d2-7_obj_source_right",
        "746af7-7_obj_source_right",
        "174239-7_obj_source_right",
        "4e331d-7_obj_source_right",
    ]
'''