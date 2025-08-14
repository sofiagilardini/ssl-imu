import os
import argparse
import yaml
import random
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt
from pathlib import Path
import re
from datetime import datetime

import sys

sys.path.append('./')
sys.path.append(str(Path(__file__).resolve().parent.parent))


import aux
import encoderZoo
import seaborn as sns
import plot_aux as plt_aux

"""
Leave-One-Subject-Out pretraining. IMU data pooled for ALL bar 1 subject. 

"""

sns.set_style('darkgrid')
plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Computer Modern"],
    "axes.labelsize": 14,
    "axes.titlesize": 16,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12,
    "grid.linestyle": "--"
})

class Pretrainer:
    def __init__(self, config_path: str):
        # Load config
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)


        self.encoder_model   = self.config['encoder_model']

        self.baseline_regression = self.encoder_model is None

        # Basic settings
        self.activity        = self.config['activity']
        self.data_splits_dir = Path(self.config['data_splits_dir'])
        self.input_dim       = self.config['input_dim']
        self.hidden_dim      = self.config['hidden_dim']
        self.batch_size      = self.config['batch_size']
        self.epochs          = self.config['pretrain_epochs'] if not self.baseline_regression else None
        self.masking_ratio   = self.config['masking_ratio'] if not self.baseline_regression else None
        self.lr              = self.config['pretrain_lr'] if not self.baseline_regression else None
        self.strategy        = self.config['pretrain_strategy'] if not self.baseline_regression else None
        self.val_ratio       = self.config['val_ratio'] if not self.baseline_regression else None
        self.subj_type       = self.config['subj_type']  # 'intra' or 'inter' or 'LOSO'
        self.exp_id          = self.config['exp_id']
        self.encoder_hash    = self.config['encoder_hash']

        # Extract exp_batch from exp_id (e.g. 'expC_foo' → 'C')
        m = re.search(r'exp([A-Z])', self.exp_id, re.IGNORECASE)
        if m:
            self.exp_batch = m.group(1).upper()
        else:
            raise ValueError(f"Cannot parse exp_batch from exp_id={self.exp_id}")

        # Paths
        self.output_base = Path(self.config.get('output_dir', './outputs/pretrain'))
        self.output_base.mkdir(parents=True, exist_ok=True)

        # Users
        user_list = np.arange(1, 12)
        self.users = [u for u in aux.getUserList(user_list) if u != '03']

        # Device
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

    def contig_mask(self, batch_size, seq_len):
        mask = torch.zeros((batch_size, seq_len), dtype=torch.bool, device=self.device)
        block_len = int(self.masking_ratio * seq_len)
        for i in range(batch_size):
            start = torch.randint(0, seq_len - block_len + 1, (1,), device=self.device).item()
            mask[i, start:start + block_len] = True
        return mask

    def _make_output_dir(self, user=None):
        """Return the folder where this run’s encoder and logs are saved."""

        if user: 
            id = f"{self.encoder_hash}_U{user}"
        else: 
            id = self.encoder_hash


        if self.subj_type == 'intra':
            # sig = aux.getEncoderSig(self.config)
            print("EXPID", self.exp_id)

            return self.output_base / self.exp_batch /self.subj_type / id
        else:
            # sig = aux.getEncoderSig(self.config)
            print("EXPID", self.exp_id)
            return self.output_base / self.exp_batch / self.subj_type / id

    def prepare_loaders(self, user: str = None):
        """

        Prepare loaders. 

        Intra: only one users' data (user in argument).

        Inter: all users data. 

        LOSO: all users - bar one - (user in argument).
        
        """


        def pad_if_too_short(x: np.ndarray, target_len: int) -> np.ndarray:
            """Pad a [T, D] array to shape [1, target_len, D] with zeros if T < target_len."""
            T, D = x.shape
            if T >= target_len:
                return x[:target_len][None, ...]  # [1, target_len, D]
            pad_len = target_len - T
            pad = np.zeros((pad_len, D), dtype=x.dtype)
            return np.concatenate([x, pad], axis=0)[None, ...]  # [1, target_len, D]

        if self.subj_type == 'intra':
            data_dir = self.data_splits_dir / f"user{user}_{self.activity}"
            Xt = torch.tensor(np.load(data_dir / 'pretrain_X.npy'), dtype=torch.float32)

            val_raw = np.load(data_dir / 'val_X.npy')
            if val_raw.ndim == 2:
                window_len = Xt.shape[1]  # infer from pretrain set
                val_raw = pad_if_too_short(val_raw, window_len)
            elif val_raw.ndim != 3:
                raise ValueError(f"Unexpected shape in val_X.npy: {val_raw.shape}")
            Xv = torch.tensor(val_raw, dtype=torch.float32)

            train_loader = DataLoader(TensorDataset(Xt), batch_size=self.batch_size, shuffle=True)
            val_loader   = DataLoader(TensorDataset(Xv), batch_size=self.batch_size, shuffle=False)

        elif self.subj_type == 'inter':
            tr_list, vl_list = [], []
            for u in self.users:
                data_dir = self.data_splits_dir / f"user{u}_{self.activity}"
                tr = torch.tensor(np.load(data_dir / 'pretrain_X.npy'), dtype=torch.float32)
                val_raw = np.load(data_dir / 'val_X.npy')
                if val_raw.ndim == 2:
                    window_len = tr.shape[1]
                    val_raw = pad_if_too_short(val_raw, window_len)
                elif val_raw.ndim != 3:
                    raise ValueError(f"Unexpected shape in val_X.npy: {val_raw.shape}")
                vl = torch.tensor(val_raw, dtype=torch.float32)

                tr_list.append(tr)
                vl_list.append(vl)

        elif self.subj_type == 'LOSO':
            tr_list, vl_list = [], []
            for u in self.users:
                if u != user:
                    data_dir = self.data_splits_dir / f"user{u}_{self.activity}"
                    tr = torch.tensor(np.load(data_dir / 'pretrain_X.npy'), dtype=torch.float32)
                    val_raw = np.load(data_dir / 'val_X.npy')
                    if val_raw.ndim == 2:
                        window_len = tr.shape[1]
                        val_raw = pad_if_too_short(val_raw, window_len)
                    elif val_raw.ndim != 3:
                        raise ValueError(f"Unexpected shape in val_X.npy: {val_raw.shape}")
                    vl = torch.tensor(val_raw, dtype=torch.float32)

                    tr_list.append(tr)
                    vl_list.append(vl)

            train_X = torch.cat(tr_list, dim=0)
            val_X   = torch.cat(vl_list, dim=0)

            train_loader = DataLoader(TensorDataset(train_X), batch_size=self.batch_size, shuffle=True)
            val_loader   = DataLoader(TensorDataset(val_X),   batch_size=self.batch_size, shuffle=False)

        return train_loader, val_loader


    def run_training(self, model, train_loader, val_loader, out_dir: Path):
        """Train for self.epochs, save losses & plot."""
        optimizer = torch.optim.Adam(model.parameters(), lr=self.lr)
        loss_hist, val_hist = [], []

        model.train()
        for ep in range(self.epochs):
            total_loss = 0.0
            for (x,) in train_loader:
                x = x.to(self.device)
                mask = self.contig_mask(x.size(0), x.size(1))
                mask_exp = mask.unsqueeze(-1).expand_as(x)
                out = model(x, mask_exp)
                tgt = x.masked_select(mask_exp)
                pred = out.masked_select(mask_exp)
                loss = F.mse_loss(pred, tgt)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            loss_hist.append(total_loss / len(train_loader))

            # validation
            model.eval()
            total_v = 0.0
            with torch.no_grad():
                for (x,) in val_loader:
                    x = x.to(self.device)
                    mask = self.contig_mask(x.size(0), x.size(1))
                    mask_exp = mask.unsqueeze(-1).expand_as(x)
                    out = model(x, mask_exp)
                    total_v += F.mse_loss(out.masked_select(mask_exp), x.masked_select(mask_exp)).item()
            val_hist.append(total_v / len(val_loader))
            model.train()

        # save
        np.save(out_dir / 'train_losses.npy', np.array(loss_hist))
        np.save(out_dir / 'val_losses.npy',   np.array(val_hist))
        plt.figure(figsize=(8,4))
        plt.plot(loss_hist, label='Train')
        # plt.plot(val_hist, label='Val', linestyle='--')
        plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend(); plt.tight_layout()
        plt.savefig(out_dir / 'loss_plot.png')
        plt.close()

    def run(self):
        """Orchestrate intra- or inter-user pretraining."""

        # skip pretraining if regression baseline
        if self.encoder_model is None:
            print("[REGRESSION BASELINE: skipping pretraining.]")
            return

        # for user in (self.users if self.subj_type=='intra' else [None]): 
        for user in (self.users if self.subj_type in ['intra', 'LOSO'] else [None]): # you need to iterate over users for LOSO as well

            if user == '03':  # skip if needed
                continue

            # user_sig = aux.getEncoderSigUser(self.config, user) if user else None
            out_dir = self._make_output_dir(user if user else None)
            out_dir.mkdir(parents=True, exist_ok=True)
            ckpt_path = out_dir / 'encoder.pth'

            if ckpt_path.exists():
                print(f"[SKIP] Found pretrained encoder for {self.exp_id or 'inter'} → {ckpt_path}")
                continue

            print(f"[PRETRAIN] {self.subj_type} user={user or 'all'} → epochs={self.epochs}")
            

            train_loader, val_loader = self.prepare_loaders(user)

            # instantiate model
            enc_cls = getattr(encoderZoo, self.encoder_model)
            if self.strategy.lower() == 'masking':
                model = encoderZoo.MaskedPretrain(
                    encoder=enc_cls,
                    input_dim = self.input_dim,
                    hidden_dim= self.hidden_dim
                ).to(self.device)
            else:
                raise ValueError(f"Unknown pretrain_strategy={self.strategy}")

            # ---- time logging start ---- #


            start_dt = aux.log_experiment_from_config(
                config=self.config, 
                stage='pretrain', 
                user=user,
                seed='', 
                notes=''
            )

            t0 = datetime.utcnow()

            # train & save
            self.run_training(model, train_loader, val_loader, out_dir)
            torch.save(model.encoder.state_dict(), ckpt_path)

            t1 = datetime.utcnow()
            duration = (t1 - t0).total_seconds()
            aux.update_last_run(end_dt=t1, duration_s=duration)

            # save config copy
            with open(out_dir / 'config_used.yaml', 'w') as f:
                yaml.dump(self.config, f)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True, help="path to pretrain config")
    args = p.parse_args()
    trainer = Pretrainer(args.config)
    trainer.run()
