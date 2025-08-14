import os
import argparse
import yaml
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime
import math

import sys

sys.path.append('./')
sys.path.append(str(Path(__file__).resolve().parent.parent))


import aux
import encoderZoo
import finetuneZoo
import plot_aux as plt_aux



JOINT_NAMES = [
    "RKnee_X(flexion)", "RKnee_Y", "RKnee_Z",
    "RHFTBA_X(flexion)", "RHFTBA_Y", "RHFTBA_Z(inversion)"
]


REGSTAT_COLUMNS = [
    'user','RKnee_X(flexion)','RKnee_Y','RKnee_Z','RHFTBA_X(flexion)','RHFTBA_Y','RHFTBA_Z(inversion)','mean','std'
]

SEEDS = [42, 123, 999]

OG_DATA_DIR = './data/og/walking/splits/withval'


class Finetuner:
    def __init__(self, config_path: str, seeds=None):
        # Load config
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Setup
        self.activity = self.config['activity']
        self.data_dir = self.config['data_splits_dir']
        # Encoder model name; 'none' means pure regression baseline
        self.encoder_model_name = self.config.get('encoder_model')
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

        # Seeds for reproducibility
        self.seeds = seeds if seeds is not None else self.config.get('seeds', SEEDS)

        # Experiment identifiers
        self.exp_id = self.config['exp_id']
        self.exp_batch = self.config['exp_batch']
        self.subj_type = self.config['subj_type']  # 'intra' or 'inter' or 'LOSO'
        self.encoder_hash = self.config['encoder_hash']

        # Output paths
        self.output_base = Path(self.config.get('output_dir', f'./outputs/finetune/{self.exp_batch}/{self.subj_type}'))
        self.general_output_dir = Path('./outputs')
        self.results_base = Path(self.config.get('results_dir', f'./results/{self.exp_batch}/{self.subj_type}'))
        self.output_base.mkdir(parents=True, exist_ok=True)
        self.results_base.mkdir(parents=True, exist_ok=True)

        self.baseline_regression = self.config['encoder_model'] is None
        self.test_data_dir = OG_DATA_DIR # not using augmented for test

        # Users list
        user_list = np.arange(1, 12)
        # self.users = aux.getUserList(user_list)
        self.users = [u for u in aux.getUserList(user_list) if u != '03']


    def set_seed(self, seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def get_encoder(self, user=None):
        """Load the pretrained encoder, or return None for regression baseline."""
        if self.encoder_model_name is None or self.encoder_model_name.lower() == 'none':
            return None
        # existing encoder loading
        # sig = aux.getEncoderSig(self.config)

        if user: 
            id = f"{self.encoder_hash}_U{user}"
        else: 
            id = self.encoder_hash


        if self.subj_type == 'intra':
            # user_sig = aux.getEncoderSigUser(self.config, user)
            path = self.general_output_dir /'pretrain' / self.exp_batch / self.subj_type / id / 'encoder.pth'
        else:
            path = self.general_output_dir /  'pretrain' / self.exp_batch / self.subj_type / id / 'encoder.pth'
        if not path.is_file():
            raise FileNotFoundError(f"Encoder not found: {path}")
        encoder_cls = getattr(encoderZoo, self.encoder_model_name)
        encoder = encoder_cls(
            input_dim=self.config['input_dim'],
            hidden_dim=self.config['hidden_dim']
        )
        encoder.load_state_dict(torch.load(path, map_location=self.device))
        return encoder.to(self.device)


    def prepare_loaders(self, user):
        """Prepare train, val, and test loaders for fine-tuning.
        
        For inter, intra: finetune on only one user. 

        For LOSO: finetune on all users except one. 
        
        """

        if self.subj_type != 'LOSO':
            cfg = self.config
            data_folder = Path(self.data_dir) / f'user{user}_{self.activity}'

            # Load arrays
            # X_finet = np.load(data_folder / 'finet_X.npy')
            # y_finet = np.load(data_folder / 'finet_y.npy')
            raw_X_finet = np.load(data_folder / 'finet_X.npy')
            raw_y_finet = np.load(data_folder / 'finet_y.npy')


            X_val   = np.load(data_folder / 'val_X.npy')
            y_val   = np.load(data_folder / 'val_y.npy')
            X_test  = np.load(data_folder / 'test_X.npy')
            y_test  = np.load(data_folder / 'test_y.npy')

            # Convert to tensors
            def to_tensor(arr): return torch.tensor(arr, dtype=torch.float32)
            # X_train = to_tensor(X_finet)
            # y_train = to_tensor(y_finet)
            # Subsample finetune set to exactly cfg['finetune_batches']
            n_total = len(raw_X_finet)
            k = cfg['finetune_batches']
            if k < n_total:
                idx = np.random.default_rng(cfg.get('seed', 42)).choice(n_total, size=k, replace=False)
            else:
                idx = np.arange(n_total)

            X_finet = raw_X_finet[idx]
            y_finet = raw_y_finet[idx]

            # print('***** length finetuning : ', len(X_finet))

        elif self.subj_type == 'LOSO':

            finet_X_list = []
            finet_y_list = []
            val_X_list = []
            val_y_list = []
            test_X_list = []
            test_y_list = []

            for u in self.users:
                if u != user:
                    cfg = self.config
                    data_folder = Path(self.data_dir) / f'user{user}_{self.activity}'
                    test_data_dir = Path(self.test_data_dir) / f'user{user}_{self.activity}'

                    # Load arrays
                    # X_finet = np.load(data_folder / 'finet_X.npy')
                    # y_finet = np.load(data_folder / 'finet_y.npy')
                    raw_X_finet = np.load(data_folder / 'finet_X.npy')
                    raw_y_finet = np.load(data_folder / 'finet_y.npy')


                    X_val   = np.load(test_data_dir / 'val_X.npy')
                    y_val   = np.load(test_data_dir / 'val_y.npy')
                    X_test  = np.load(test_data_dir / 'test_X.npy')
                    y_test  = np.load(test_data_dir / 'test_y.npy')

                    # Convert to tensors
                    def to_tensor(arr): return torch.tensor(arr, dtype=torch.float32)
                    # X_train = to_tensor(X_finet)
                    # y_train = to_tensor(y_finet)
                    # Subsample finetune set to exactly cfg['finetune_batches']
                    n_total = len(raw_X_finet)
                    k = cfg['finetune_batches']
                    if k < n_total:
                        idx = np.random.default_rng(cfg.get('seed', 42)).choice(n_total, size=k, replace=False)
                    else:
                        idx = np.arange(n_total)

                    X_finet = raw_X_finet[idx]
                    y_finet = raw_y_finet[idx]

                    finet_X_list.append(X_finet)
                    finet_y_list.append(y_finet)

                    val_X_list.append(X_val)
                    val_y_list.append(y_val)

                    test_X_list.append(X_test)
                    test_y_list.append(y_test)

            
            # concatenate all users (except user)

            X_finet = np.concatenate(finet_X_list) 
            y_finet = np.concatenate(finet_y_list)

            X_val = np.concatenate(val_X_list)
            y_val = np.concatenate(val_y_list)

            X_test = np.concatenate(test_X_list)
            y_test = np.concatenate(test_y_list)

        

        # -- common for all subj_type ---- #

        # Now convert to tensors
        def to_tensor(a): return torch.tensor(a, dtype=torch.float32)
        X_train = to_tensor(X_finet)
        y_train = to_tensor(y_finet)
        X_val   = to_tensor(X_val)
        y_val   = to_tensor(y_val)
        X_test  = to_tensor(X_test)
        y_test  = to_tensor(y_test)


        def get_next_smallest_power_of_two(n):
            """Get the largest power of 2 that is <= n"""
            if n <= 0:
                return 1
            return 2 ** int(math.log2(n))

        # Replace the existing batch size logic with:
        if len(X_finet) < cfg['batch_size']:
            batch_size = get_next_smallest_power_of_two(len(X_finet))
        else:
            batch_size = cfg['batch_size']

        val_batch_size = 4

        # Build loaders
        train_loader = DataLoader(TensorDataset(X_train, y_train),
                                batch_size=batch_size, shuffle=True, drop_last=True)

        val_loader = DataLoader(TensorDataset(X_val, y_val),
                                batch_size=val_batch_size, shuffle=False, drop_last=False)

        test_loader = DataLoader(TensorDataset(X_test, y_test),
                                batch_size=len(X_test), shuffle=False)

        return train_loader, val_loader, test_loader


    def run_training(self, model, train_loader, val_loader):
        """Train the finetuning model and return history."""
        epochs = self.config['finetune_epochs'] if not self.baseline_regression else self.config['epochs']

        lr = self.config['finetune_lr'] if not self.baseline_regression else self.config['lr']

        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        criterion = nn.MSELoss()

        train_hist, val_hist = [], []
        model.train()
        for _ in range(epochs):
            train_loss = 0
            for X, y in train_loader:
                X, y = X.to(self.device), y.to(self.device)

                preds = model(X)
                loss = criterion(preds, y)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
            train_hist.append(train_loss / len(train_loader))

            if val_loader:
                val_loss = 0
                model.eval()
                with torch.no_grad():
                    for Xv, yv in val_loader:
                        if Xv.ndim==2:
                            Xv = Xv.unsqueeze(0)
                            yv = yv.unsqueeze(0)

                        Xv, yv = Xv.to(self.device), yv.to(self.device)

                        val_loss += criterion(model(Xv), yv).item()
                val_hist.append(val_loss / len(val_loader))
                model.train()
        return train_hist, val_hist


    def evaluate_and_save(self, model, test_loader, user_int, fortytwo, model_output_dir):
        """Evaluate the model, save plots and stats for our final model (seed 42)"""
        model.eval()

        torch.save(model.state_dict(), model_output_dir / 'finetuned_model.pth')

        X_test, y_test = next(iter(test_loader))

        if X_test.ndim == 2:
        
            # reshape from (N, D) -> (1, N, D) assuming single sequence
            # test seq is 2D but CNN expects 3D tensor

            X_test = X_test.unsqueeze(0)

        preds = model(X_test.to(self.device)).cpu().detach().numpy()

        # output of CNN is 3D but we need 2D for saving/plotting
        if preds.ndim == 3:
            preds = preds.squeeze(0)

        target = y_test.numpy()

        if fortytwo:
        # Save raw sequences and state

            plt_aux.saveRawTestSeq(target_seq=target, pred_seq=preds,
                                exp_id=self.exp_id, user=user_int,
                                results_dir=str(self.results_base))
            scores = aux.getRegrStats(gt=target, preds=preds, user=user_int)

            plt_aux.plotTestSeq(target_seq=target, pred_seq=preds,
                                exp_id=self.exp_id, user=user_int,
                                results_dir=str(self.results_base))
            
        else: 
            scores = aux.getRegrStats(gt=target, preds=preds, user=user_int)

        return scores


    def run(self):
        # Store per-seed stats
        summary_stats = {seed: {'r2': [], 'mae': [], 'rmse': []} for seed in self.seeds}

        for seed in self.seeds:
            print(f"Running seed {seed}")
            self.set_seed(seed)
            self.results_batch = self.output_base / self.exp_id
            seed_output = self.output_base / self.exp_id / f"seed_{seed}"
            seed_results = self.results_base / self.exp_id / 'per_seed_stats' /f"seed_{seed}"
            seed_output.mkdir(parents=True, exist_ok=True)
            seed_results.mkdir(parents=True, exist_ok=True)

            for user in self.users:
                if user == '03':
                    continue

                encoder = self.get_encoder(user if self.subj_type in ['intra', 'LOSO'] else None)

                train_loader, val_loader, test_loader = self.prepare_loaders(user)

                if encoder is None:
                # Baseline: direct regression on input features
                    input_dim = train_loader.dataset.tensors[0].shape[-1]
                    output_dim = train_loader.dataset.tensors[1].shape[-1]
                    model = finetuneZoo.LSTMFinetuneHead(input_dim).to(self.device)
                else:
                    # freeze encoder
                    for param in encoder.parameters():
                        param.requires_grad = False
                    encoder_output_dim = getattr(encoder, 'output_dim', self.config['hidden_dim'])
                    output_dim = train_loader.dataset.tensors[1].shape[-1]
                    regressor = finetuneZoo.LSTMFinetuneHead(encoder_output_dim).to(self.device)
                    model = finetuneZoo.FineTuningModel(encoder, regressor).to(self.device)

                # --------- time logging start --------- #

                start_dt = aux.log_experiment_from_config(
                    config=self.config, 
                    stage='finetune', 
                    user=user,
                    seed=seed, 
                    notes=''
                )

                t0 = datetime.utcnow()


                # Train
                train_hist, val_hist = self.run_training(model, train_loader, val_loader)

                # --------- time logging end --------- #

                t1 = datetime.utcnow()
                duration = (t1 - t0).total_seconds()
                aux.update_last_run(end_dt=t1, duration_s=duration)

                # Save training curves per seed/user
                out_dir = seed_output / f"{user}_{self.activity}"
                out_dir.mkdir(parents=True, exist_ok=True)
                np.save(out_dir / f'train_losses.npy', np.array(train_hist))
                if val_hist:
                    np.save(out_dir / 'val_losses.npy', np.array(val_hist))
                plt.figure()
                plt.plot(train_hist, label='Train')
                if val_hist:
                    plt.plot(val_hist, label='Val')
                plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.legend(); plt.tight_layout()
                plt.savefig(out_dir / f'loss_curve.png'); plt.close()

                

                # Evaluate
                user_sig = aux.getUserInt(user=user)
                if seed == 42:
                    r2, mae, rmse = self.evaluate_and_save(model, test_loader, user_sig, fortytwo=True, model_output_dir=out_dir)
                else: 
                    r2, mae, rmse = self.evaluate_and_save(model, test_loader, user_sig, fortytwo=False, model_output_dir=out_dir)
                summary_stats[seed]['r2'].append(r2)
                summary_stats[seed]['mae'].append(mae)
                summary_stats[seed]['rmse'].append(rmse)

                # print(f"[DEBUG] R²: {r2}")
                # print(f"[DEBUG] MAE: {mae}")
                # print(f"[DEBUG] RMSE: {rmse}")
                # print(f"[DEBUG] Appending to summary_stats for seed {seed}")


            if seed == 42:
                plt_aux.saveRegStats(
                r2_scores=np.vstack(summary_stats[seed]['r2']),
                mae_scores=np.vstack(summary_stats[seed]['mae']),
                rmse_scores=np.vstack(summary_stats[seed]['rmse']),
                columns = REGSTAT_COLUMNS,
                exp_id=f"{self.exp_id}",
                results_dir=self.results_base, 
                fortytwo=True
            )
                plt_aux.plotRegStats(
                exp_id=f"{self.exp_id}",
                results_dir=self.results_base
            )
                plt_aux.saveRegStats(
                r2_scores=np.vstack(summary_stats[seed]['r2']),
                mae_scores=np.vstack(summary_stats[seed]['mae']),
                rmse_scores=np.vstack(summary_stats[seed]['rmse']),
                columns = REGSTAT_COLUMNS,
                exp_id=f"{self.exp_id}",
                results_dir=seed_results, 
                fortytwo=False
            )
                
                
            else: 
                plt_aux.saveRegStats(
                r2_scores=np.vstack(summary_stats[seed]['r2']),
                mae_scores=np.vstack(summary_stats[seed]['mae']),
                rmse_scores=np.vstack(summary_stats[seed]['rmse']),
                columns = REGSTAT_COLUMNS,
                exp_id=f"{self.exp_id}",
                results_dir=seed_results, 
                fortytwo=False
            )
                

        # Aggregate across seeds: compute mean metrics per user
        # Stack per-seed arrays: shape (n_seeds, n_users, n_metrics)
        r2_stack = np.stack([np.vstack(summary_stats[s]['r2']) for s in self.seeds], axis=0)
        mae_stack = np.stack([np.vstack(summary_stats[s]['mae']) for s in self.seeds], axis=0)
        rmse_stack = np.stack([np.vstack(summary_stats[s]['rmse']) for s in self.seeds], axis=0)

        # Compute mean and std across seeds (axis=0)
        mean_r2 = r2_stack.mean(axis=0)
        std_r2 = r2_stack.std(axis=0)
        mean_mae = mae_stack.mean(axis=0)
        std_mae = mae_stack.std(axis=0)
        mean_rmse = rmse_stack.mean(axis=0)
        std_rmse = rmse_stack.std(axis=0)

        # Save aggregated stats
        agg_stats_dir = self.output_base / self.exp_id / 'stats'
        agg_stats_dir.mkdir(parents=True, exist_ok=True)
        # Save mean as the primary summary for analysis compatibility
        plt_aux.saveRegStats(
            r2_scores=mean_r2,
            mae_scores=mean_mae,
            rmse_scores=mean_rmse,
            columns=REGSTAT_COLUMNS,
            exp_id=f"{self.exp_id}_across_seeds",
            results_dir=str(agg_stats_dir)
        )
        # Also save std arrays for reference
        np.save(agg_stats_dir / 'r2_std_across_seeds.npy', std_r2)
        np.save(agg_stats_dir / 'mae_std_across_seeds.npy', std_mae)
        np.save(agg_stats_dir / 'rmse_std_across_seeds.npy', std_rmse)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    args = parser.parse_args()
    finetuner = Finetuner(args.config)
    finetuner.run()
