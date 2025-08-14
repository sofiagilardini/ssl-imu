import os
import argparse
import yaml
import numpy as np
from dataset import Dataset

import hashlib

"""
Data Splitting Strategy for Standard (Non-Augmented) Experiments

This script implements the same contiguous random splitting approach as the augmented version,
but with key differences in data handling:

1. CONTIGUOUS SPLITTING: Each trial is split into 4 contiguous temporal segments
   - Pretrain: 60% 
   - Finetune: 20% 
   - Test: 15%
   - Validation: 5% 

2. USE CASE:
   - Baseline experiments without augmentation
   - Comparison studies between augmented vs. non-augmented approaches
"""

def split_trial_random_contiguous(raw_imu, raw_joints, trial_id, ratios=(0.6, 0.2, 0.15, 0.05), salt: str = ""):
    assert len(raw_imu) == len(raw_joints)
    T = len(raw_imu)
    r_pre, r_finetune, r_test, r_val = ratios
    len_pre   = int(T * r_pre)
    len_finet = int(T * r_finetune)
    len_test  = int(T * r_test)
    len_val   = T - len_pre - len_finet - len_test  # handle rounding error

    total_len = len_pre + len_finet + len_test + len_val
    max_start = T - total_len
    if max_start < 0:
        raise ValueError(f"Trial too short ({T} timesteps) to split with ratios {ratios}")

    # Deterministic per-trial random offset
    seed_input = (trial_id + salt).encode()
    seed = int(hashlib.md5(seed_input).hexdigest(), 16) % (2**32)
    rng = np.random.default_rng(seed)
    start_idx = rng.integers(0, max_start + 1)

    idx_pre    = slice(start_idx, start_idx + len_pre)
    idx_finet  = slice(idx_pre.stop, idx_pre.stop + len_finet)
    idx_test   = slice(idx_finet.stop, idx_finet.stop + len_test)
    idx_val    = slice(idx_test.stop, idx_test.stop + len_val)

    return (
        (raw_imu[idx_pre], raw_joints[idx_pre]),
        (raw_imu[idx_finet], raw_joints[idx_finet]),
        (raw_imu[idx_test], raw_joints[idx_test]),
        (raw_imu[idx_val], raw_joints[idx_val])
    )


def process_and_save_splits(config_path):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    users = config['users']
    if isinstance(users, str) and users.lower() == "all":
        users = [f"{i:02d}" for i in range(1, 12)]

    activities = config['activities']
    data_dir = config['data_dir']
    split_save_dir = config['split_save_dir']
    window = config['window']
    stride = config['stride']
    batch_size = config['batch_size']
    split_ratios = config['split_ratios']
    SALT = config.get("SALT", "")  # Read from config, default to empty string

    os.makedirs(split_save_dir, exist_ok=True)

    for user in users:
        for activity in activities:
            print(f"Processing user {user}, activity {activity}")
            dataset = Dataset(user=user, data_dir=data_dir, window=window, stride=stride, batch_size=batch_size)
            trial_files = dataset.getFilenames(activity)

            all_pre_X, all_finet_X, all_val_X, all_test_X = [], [], [], []
            all_pre_y, all_finet_y, all_val_y, all_test_y = [], [], [], []

            for i, trial_path in enumerate(trial_files):
                imu, joints = dataset.loadTrial(trial_path)

                ((pre_imu, pre_joints), 
                (finet_imu, finet_joints), 
                (test_imu, test_joints), 
                (val_imu, val_joints)) = split_trial_random_contiguous(imu, joints, trial_id=trial_path, ratios=split_ratios, salt=SALT)

                # Normalise all using pretrain stats
                pre_imu, finet_imu, test_imu, val_imu, mean, std = dataset.scale_by_training_stats(
                    pre_imu, finet_imu, test_imu, val_imu
                )
                pre_joints, finet_joints, test_joints, val_joints, mean, std = dataset.scale_by_training_stats(
                    pre_joints, finet_joints, test_joints, val_joints
                )

                # if we are in an AUGMENTED file, ONLY append to pretraining     

                all_pre_X.append(dataset.sliding_window_sequences(pre_imu, window, stride))
                all_finet_X.append(dataset.sliding_window_sequences(finet_imu, window, stride))

                all_pre_y.append(dataset.sliding_window_sequences(pre_joints, window, stride))
                all_finet_y.append(dataset.sliding_window_sequences(finet_joints, window, stride))

                # test and val = raw (per-trial)
                all_val_X.append(val_imu)
                all_val_y.append(val_joints)

                # For test: only save from the FIRST trial
                if i == 0:
                    all_test_X.append(test_imu)
                    all_test_y.append(test_joints)

                
                out_dir = os.path.join(split_save_dir, f"user{user}_{activity}")
                # print("Made", out_dir)
                os.makedirs(out_dir, exist_ok=True)
                
                np.save(os.path.join(out_dir, f"test_X_trial{i}.npy"), test_imu)
                np.save(os.path.join(out_dir, f"test_y_trial{i}.npy"), test_joints)



            pre_X    = np.concatenate(all_pre_X)
            finet_X  = np.concatenate(all_finet_X)
            val_X    = np.concatenate(all_val_X)
            test_X   = np.concatenate(all_test_X)

            pre_y    = np.concatenate(all_pre_y)
            finet_y  = np.concatenate(all_finet_y)
            val_y    = np.concatenate(all_val_y)
            test_y   = np.concatenate(all_test_y)


            # Save
            np.save(os.path.join(out_dir, "pretrain_X.npy"), pre_X)
            np.save(os.path.join(out_dir, "pretrain_y.npy"), pre_y)
            np.save(os.path.join(out_dir, "finet_X.npy"), finet_X)
            np.save(os.path.join(out_dir, "finet_y.npy"), finet_y)
            np.save(os.path.join(out_dir, "val_X.npy"), val_X)
            np.save(os.path.join(out_dir, "val_y.npy"), val_y)
            np.save(os.path.join(out_dir, "test_X.npy"), test_X)
            np.save(os.path.join(out_dir, "test_y.npy"), test_y)
            np.save(os.path.join(out_dir, "train_mean.npy"), mean)
            np.save(os.path.join(out_dir, "train_std.npy"), std)

            print(f"Saved {pre_X.shape[0]} pretrain, {finet_X.shape[0]} finetune, {val_X.shape[0]} val, {test_X.shape[0]} test windows to {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()
    process_and_save_splits(args.config)

