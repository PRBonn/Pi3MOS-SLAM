# HOI4D dataset does not provide camera poses.
# Usage:
#     python preprocess_HOI4D.py --root_dir /path/to/HOI4D [--num_processes 4] [--interval 5] 

import argparse

import cv2
import os
import os.path as osp
from glob import glob
from tqdm import tqdm
import shutil

import numpy as np

from multiprocessing import Pool, cpu_count


def process_single_sequence(args_tuple):
    seq_video_path, output_img_root_dir, output_dmask_root_dir, interval, seq_id = args_tuple

    output_img_dir = osp.join(output_img_root_dir, f'images_{seq_id:05d}')
    output_dmask_dir = osp.join(output_dmask_root_dir, f'masks_{seq_id:05d}')

    # find corrsponding intrinsics and copy to output_img_dir
    parts = seq_video_path.split(os.sep)
    idx = parts.index("HOI4D_release")
    date_id = parts[idx + 1]
    intrinsics_path = osp.join(osp.dirname(output_img_root_dir), 'camera_params', date_id, 'intrin.npy')

    seq_dir_name = osp.dirname(osp.dirname(seq_video_path))
    seq_seg_mask_r_dir = seq_dir_name.replace('HOI4D_release',"HOI4D_annotations")
    seq_seg_mask_dir = osp.join(seq_seg_mask_r_dir, '2Dseg', 'mask')

    frame_masks_path = sorted(glob(osp.join(seq_seg_mask_dir, "*.png")))
    if not frame_masks_path or len(frame_masks_path) == 0:
        seq_seg_mask_dir = osp.join(seq_seg_mask_r_dir, '2Dseg', 'shift_mask')
        frame_masks_path = sorted(glob(osp.join(seq_seg_mask_dir, "*.png")))

    jump = 12  # jump over first 10 frames
    if len(frame_masks_path) < jump:
        return

    os.makedirs(output_img_dir, exist_ok=True)
    os.makedirs(output_dmask_dir, exist_ok=True)
    shutil.copy(intrinsics_path, osp.join(output_img_dir, 'intrin.npy'))

    video_capture = cv2.VideoCapture(seq_video_path)
    success, frame = video_capture.read()
    frame_save_id = 0
    for frame_count, (success, frame) in enumerate(iter(video_capture.read, (False, None))):
        if not success:
            break
        if frame_count < jump or frame_count % interval != 0:
            continue

        cv2.imwrite(osp.join(output_img_dir, f'{frame_save_id:05d}.png'), frame)

        mask = cv2.imread(frame_masks_path[frame_count])
        binary = (~np.all(mask == [0, 0, 0], axis=-1)).astype(np.uint8) * 255
        cv2.imwrite(osp.join(output_dmask_dir, f'{frame_save_id:05d}.png'), binary)

        frame_save_id += 1

    video_capture.release()


class HOI4DDataset:
    def __init__(
        self,
        cfg
    ):
        self.root_dir = cfg.root_dir
        video_folder = osp.join(self.root_dir, 'HOI4D_release')
        self.video_path_list = sorted(glob(f'{video_folder}/**/*.mp4', recursive=True))
        self.video_path_list_len = len(self.video_path_list)

        self.output_img_root_dir = osp.join(self.root_dir, 'images')
        self.output_dmask_root_dir = osp.join(self.root_dir, 'dynamic_masks')
        os.makedirs(self.output_img_root_dir, exist_ok=True)
        os.makedirs(self.output_dmask_root_dir, exist_ok=True)

    
    def run(self, num_processes=None, interval=4):

        if num_processes is None:
            num_processes = cpu_count()
        
        print(f"Processing {self.video_path_list_len} sequences using {num_processes} processes...")
        print(f"Parameters: interval={interval}")
        
        # Prepare arguments for multiprocessing
        args_list = []
        for i, video_path in enumerate(self.video_path_list):
            if i < 1000:
                continue
            args_list.append([video_path, self.output_img_root_dir, self.output_dmask_root_dir, interval, i])
        
        # Use multiprocessing to process sequences in parallel with progress bar
        with Pool(processes=num_processes) as pool:
            results = list(tqdm(
                pool.imap(process_single_sequence, args_list),
                total=len(args_list),
                desc="Processing sequences",
                unit="seq"
            ))
        
        print('Done')



if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Preprocess HOI4D dataset, extract frames from videos and generate dynamic masks." 
    )

    parser.add_argument(
        "--root_dir",
        type=str,
        required=True,
        help="Root directory of the data.  /path/to/HOI4D, HOI4D folder should include HOI4D_release, HOI4D_annotations and camera_params",
    )

    parser.add_argument(
        "--num_processes",
        type=int,
        default=None,
        help="Number of processes to use (default: number of CPU cores).",
    )

    parser.add_argument(
        "--interval",
        type=int,
        default='4',
        help="interval for frames from video",
    )

    args = parser.parse_args()
    dataset = HOI4DDataset(args)
    dataset.run(
        num_processes=args.num_processes,
        interval=args.interval,
        )