import pandas as pd
import numpy as np
import os
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn import preprocessing
from torch.utils.data import Subset
import glob
import aux
from pathlib import Path


SEED = 42

class Dataset():

    def __init__(self, user:str, data_dir:str, window:int, stride:int, batch_size:int):

        self.jogging_path = f"{data_dir}/jogging/P{user}"
        self.walking_path = f"{data_dir}/walking/P{user}"
        self.window = window
        self.stride = stride
        self.batch_size = batch_size
        self.user = user
        self.data_dir = data_dir
        self.ORIGINAL_DATA_DIR = './data/og/walking'

    def getUserSequences(self, activity:str):
        """
        Given an activity, take the data from all the trials and split into 
        fixed-length sequences (done by trial and within user).
        """
        
        if activity == 'walking':
            path = self.walking_path
        elif activity == 'jogging':
            path = self.jogging_path

        imu_array_list = []
        joints_array_list = []
        
        for fname in sorted(os.listdir(path)):
            csv_path = os.path.join(path, fname)
            imu_seq_array = self.slidingWindow(csv_path, 'imu')
            imu_array_list.append(imu_seq_array)
            joints_seq_array = self.slidingWindow(csv_path, 'joints')
            joints_array_list.append(joints_seq_array)

        self.user_imu = np.concatenate(imu_array_list, axis=0)
        self.user_joints = np.concatenate(joints_array_list, axis=0)

        return self.user_imu, self.user_joints
    
    def loadTrial(self, csv_path):
        """
        Loads one trial from a CSV file and splits into IMU and joint arrays.
        Returns:
            imu_array: shape (T, D_imu)
            joint_array: shape (T, D_joint)
        """
        trial = pd.read_csv(csv_path)

        imu_df = trial.filter(regex=r'^S[1-4]-(Acc|Gyro)[XYZ]$')
        joints_df = trial[[
            "RKnee_X(flexion)", "RKnee_Y", "RKnee_Z",
            "RHFTBA_X(flexion)", "RHFTBA_Y", "RHFTBA_Z(inversion)"
        ]]

        return imu_df.values, joints_df.values

    
    @staticmethod
    def sliding_window_sequences(data_array, window, stride):
        sequences = []
        start = 0
        while start + window <= len(data_array):
            segment = data_array[start:start+window]
            sequences.append(segment)
            start += stride
        return np.stack(sequences)
    
    @staticmethod
    def scale_by_training_stats(train_X, finet_X, test_X, val_X):
        """
        Scale by training data. (before sequence splitting).
        """
        mean = train_X.mean(axis=0)
        std = train_X.std(axis=0) + 1e-6

        def apply(x):
            return (x - mean) / std

        return apply(train_X), apply(finet_X), apply(test_X), apply(val_X), mean, std
    

    def getFilenames(self, activity):
        """
        Returns a list of CSV file paths for the specified activity and user.
        Assumes files are located at: {data_dir}/{activity}/P{user}/*.csv
        """
        user_folder = f"P{self.user}"
        search_path = os.path.join(self.data_dir, activity, user_folder, "*.csv")
        trial_files = sorted(glob.glob(search_path))
        if not trial_files:
            raise FileNotFoundError(f"No files found for activity '{activity}' and user '{self.user}' in path: {search_path}")
        return trial_files
    
    def getFilenamesAug(self, activity):
        """
        Returns a list of CSV file paths for the specified activity and user.
        Assumes files are located at: {data_dir}/{activity}/P{user}/*.csv
        """

        user_folder = f"P{self.user}"
        search_path = os.path.join(self.data_dir, user_folder, "*.csv")
        trial_files = sorted(glob.glob(search_path))
        if not trial_files:
            raise FileNotFoundError(f"No files found for activity '{activity}' and user '{self.user}' in path: {search_path}")
        return trial_files


    @staticmethod
    def toTorchDataset(dataset:np.array):
        """
        Turn a dataset in the form of (#seq, len(seq), features)
        into a torch dataset
        """

        tensor_seq = torch.tensor(dataset, dtype=torch.float32)
        torch_dataset = TensorDataset(tensor_seq)
        return torch_dataset


    def toLoader(self, torch_dataset, shuffle:bool):
        """
        return a loader for a TorchDataset
        """
        return DataLoader(torch_dataset, batch_size=self.batch_size, shuffle=shuffle)

    
    def fitScaler(self, train_data):
        X = train_data

        B, T, D = X.shape
        train_2D = X.reshape(-1, D)

        self.scaler = preprocessing.StandardScaler().fit(train_2D)
        self.train_scaled = self.scaler.transform(train_2D).reshape(B, T, D)

        return self.scaler

    
    @staticmethod
    def scale_3D(scaler, X_3D):
        if isinstance(X_3D, torch.utils.data.Subset):
            X = X_3D.dataset.tensors[0][X_3D.indices]
        else:
            X = X_3D

        B, T, D = X.shape
        X_2D = X.reshape(-1, D)
        X_scaled = scaler.transform(X_2D).reshape(B, T, D)

        return X_scaled


    def scale(self, data):
        """
        Using a scaler which has been fit on the training data, return scaled training data, finet data, and test data
        """

        scaled_data = self.scale_3D(self.scaler, data)

        return scaled_data


    # currently not using.
    def processIMU(self, trial_files):
        
        for trial_path in trial_files:
            trial = pd.read_csv(trial_path)
            acc_df = trial.filter(regex=r'^S[1-4]-(Acc)[XYZ]$')
            gyro_df = trial.filter(regex=r'^S[1-4]-(Gyro)[XYZ]$')

            # convert to m/s

            acc_mpers = acc_df * (9.81/1000.0)
            gyro_radpersec = gyro_df / 16.0

            return acc_mpers, gyro_radpersec


    def augmentIMUfiles(self, trial_paths, rotations, sample_per_trial=None):

        augmented_trial_paths = []
        sensors = ['S1', 'S2', 'S3', 'S4']

        min_deg, max_deg = rotations

        for trial_path in trial_paths:
            augmented_trial_paths.append(trial_path)  # original

            if sample_per_trial is not None:
                sampled_rots = np.random.uniform(low=min_deg, high=max_deg, size=sample_per_trial)
                print("ROTATIONS", rotations)
                print("SAMPLED ROTS", sampled_rots)
            else:
                raise ValueError("Check config file for splits - no augmentations included.")

            for degrees in sampled_rots:
                trial = pd.read_csv(trial_path).copy()
                R = aux.rotation_matrix_z(theta_degrees=degrees)

                for s in sensors:
                    acc_cols = [f"{s}-AccX", f"{s}-AccY", f"{s}-AccZ"]
                    gyro_cols = [f"{s}-GyroX", f"{s}-GyroY", f"{s}-GyroZ"]
                    trial[acc_cols] = trial[acc_cols].values @ R.T
                    trial[gyro_cols] = trial[gyro_cols].values @ R.T

                base = os.path.basename(trial_path)
                dir_ = os.path.dirname(trial_path)
                aug_name = f"aug{int(degrees)}_{base}"
                aug_path = os.path.join(dir_, aug_name)

                trial.to_csv(aug_path, index=False)
                augmented_trial_paths.append(aug_path)

        return augmented_trial_paths

