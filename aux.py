import os
import pandas as pd
import numpy as np
import sklearn 
from sklearn.metrics import r2_score, mean_absolute_error, root_mean_squared_error
import csv
import re 
from pathlib import Path
from datetime import datetime
from typing import Optional, Union
import hashlib
import json

def createDir(path:str):

    """
    If the path does not exist, create a directory. Else, continue.
    """
    
    if not os.path.exists(path=path):
        os.makedirs(path)


def getUserList(user_list:list):
    last_user = 11
    width = len(str(last_user))
    user_list_padded = [str(i).zfill(width) for i in user_list]
    
    return user_list_padded

def getPlotParams():
    params = {
    "text.usetex": True,  # Use LaTeX for font rendering
    "font.family": "serif",  # Use serif font
    "font.serif": ["Computer Modern"],  # Use LaTeX default serif font
    "axes.labelsize": 14,  # Font size for x and y labels
    "axes.titlesize": 16,  # Font size for plot titles
    "xtick.labelsize": 12,  # Font size for x-axis ticks
    "ytick.labelsize": 12,  # Font size for y-axis ticks
    "legend.fontsize": 12,  # Font size for legends
    "grid.linestyle": "--"  # Dashed grid lines
}
    return params

def getPlotParams_no_tex():
    return {
        'text.usetex': False,
        'font.family': 'serif',
        'font.serif': ['Computer Modern Roman', 'DejaVu Serif', 'Times New Roman'],
        'mathtext.fontset': 'cm',
        'mathtext.rm': 'serif',
        'axes.labelsize': 14,
        'axes.titlesize': 16,
        'xtick.labelsize': 12,
        'ytick.labelsize': 12,
        'legend.fontsize': 12,
        'figure.titlesize': 18,
        'axes.linewidth': 1.2,
        'lines.linewidth': 2,
        'axes.grid': True,
        'grid.alpha': 0.5,
        'grid.linestyle': '--',
        'figure.dpi': 150,
        'savefig.dpi': 300,
    }



def slidingWindow(window_size:int, stride:int, csv_path:str):
    
    trial = pd.read_csv(csv_path)

    trial_sequences = []
    start_idx = 0
    end_idx = start_idx + window_size
    seq_idx = 0

    while end_idx < len(trial):

        trial_seq = trial[start_idx:end_idx]
        trial_seq = trial[start_idx:end_idx].filter(regex=r'^S[1-4]-(Acc|Gyro)[XYZ]$')
        trial_seq = trial_seq.reset_index(drop=True)
        trial_seq = (trial_seq - trial_seq.mean()) / (trial_seq.std() + 1e-6)
        trial_sequences.append(trial_seq.values)  # convert to np.array for consistency
        start_idx += stride
        end_idx = start_idx + window_size
        seq_idx += 1

        if (end_idx-start_idx) != 100:
            print(start_idx - end_idx)
            raise ValueError("Window size not consistent")
        

    return np.array(trial_sequences)


def getRegrStats(gt, preds, user: int):

    """
    Return regression statistics for a user.
    """

    assert gt.shape == preds.shape

    r2s = [r2_score(gt[:, i], preds[:, i]) for i in range(gt.shape[1])]
    maes = [mean_absolute_error(gt[:, i], preds[:, i]) for i in range(gt.shape[1])]
    rmses = [root_mean_squared_error(gt[:, i], preds[:, i]) for i in range(gt.shape[1])]

    r2_scores = np.array([user] + r2s + [np.mean(r2s), np.std(r2s)])
    mae_scores = np.array([user] + maes + [np.mean(maes), np.std(maes)])
    rmse_scores = np.array([user] + rmses + [np.mean(rmses), np.std(rmses)])

    
    return r2_scores.reshape(1, -1), mae_scores.reshape(1, -1), rmse_scores.reshape(1, -1)



def getUserInt(user:str) -> int:

    user_int = int(user.strip("0"))
    
    return user_int

    
def log_experiment_from_config(
        config: dict, 
        run_log: Union[str, Path] = './outputs/experiment_times.csv', 
        stage: str = '',
        user: str = '',
        seed: Optional[int] = None, 
        notes: str = ''
) -> datetime:
    
    """
    Append one row to run_log CSV, pulling exp_id, exp_batch, subj_type from config. 
    Returns the UTC start time for downstream duration computation.
    """
    
    run_log = Path(run_log)
    run_log.parent.mkdir(parents=True, exist_ok=True)

    exp_id = config['exp_id']
    subj_type = config.get("subj_type", '')
    exp_batch = config.get('exp_batch')

    if not exp_batch:
        m = re.search(r'exp([A-Z])', exp_id, re.IGNORECASE)
        if m: 
            exp_batch = m.group(1).upper()
        else:
            raise KeyError(f"No experiment batch defined for {exp_id}")
        
    
    first_time = not run_log.exists()

    with open(run_log, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=[
            'exp_id','exp_batch','stage','user','seed','subj_type',
            'start_time','end_time','duration_s','notes'
        ])
        if first_time:
            writer.writeheader()

        start_dt = datetime.utcnow()

        writer.writerow({
            'exp_id'     : exp_id,
            'exp_batch'  : exp_batch,
            'stage'      : stage,
            'user'       : user or '',
            'seed'       : seed if seed is not None else '',
            'subj_type'  : subj_type,
            'start_time' : start_dt.isoformat(),
            'end_time'   : '',
            'duration_s' : '',
            'notes'      : notes
        })
    return start_dt



def update_last_run(
        run_log: Union[str, Path] = './outputs/experiment_times.csv', 
        end_dt: Optional[datetime] = None, 
        duration_s: Optional[float] = None
        ):
    """
    Fill in the last row's end_time and duration_s.
    """

    from pathlib import Path 
    import pandas as pd 
    from datetime import datetime 

    run_log = Path(run_log)
    df = pd.read_csv(run_log)
    end_dt = end_dt or datetime.utcnow()
    duration_s = duration_s or 0.0

    df.loc[df.index[-1], ['end_time','duration_s']] = [
        end_dt.isoformat(), duration_s
    ]
    df.to_csv(run_log, index=False)


def generate_uid_from_config(cfg: dict, length: int = 8) -> str:
    import hashlib, json
    frozen = json.dumps(cfg, sort_keys=True)
    return hashlib.sha1(frozen.encode()).hexdigest()[:length]



def generate_encoder_hash(config: dict) -> str:
    keys = [
        "encoder_model",
        "input_dim",
        "hidden_dim",
        "masking_ratio",
        "pretrain_strategy",
        "pretrain_epochs",
        "pretrain_lr",
        "activity",
        "subj_type",
        "data_splits_dir",
    ]
    encoder_subset = {k: config[k] for k in keys if k in config}
    json_str = json.dumps(encoder_subset, sort_keys=True)
    return hashlib.md5(json_str.encode()).hexdigest()[:8]



def rotation_matrix_z(theta_degrees):

    theta = np.radians(theta_degrees)

    return np.array([[np.cos(theta), -np.sin(theta), 0], 
                     [np.sin(theta), np.cos(theta), 0],
                     [0, 0, 1]])