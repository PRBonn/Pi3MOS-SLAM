#!/bin/bash

#python preprocess_kubric.py --root_dir /home/s92xzhon_hpc/data/kubric --split validation --num_processes 12 
#python preprocess_HOI4D.py --root_dir /home/s92xzhon_hpc/data/HOI4D --num_processes 12 --interval 5
python preprocess_dynamic_replica.py --root_dir /home/s92xzhon_hpc/data/dynamic_replica --split train --num_processes 12
