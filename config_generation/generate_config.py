# scripts/generate_configs.py
"""
Generate experiment YAML configs + CSV manifest for NON-augmented data.

Quickstart
----------
# Pretrain+Finetune on original splits (no augmentation), batch "N"
python scripts/generate_configs.py --stage pretr_finet --exp-batch N

# Baseline regression (no encoder), custom batches
python scripts/generate_configs.py --stage baseline --exp-batch B

# Preview without writing files
python scripts/generate_configs.py --stage pretr_finet --exp-batch Z --dry-run

Notes
-----
- Data is assumed to live under a single, non-augmented splits directory.
- You can override the default path with --splits <path>.
- Requires aux.py with:
    - generate_uid_from_config(cfg: dict) -> str
    - generate_encoder_hash(cfg: dict) -> str
"""

from __future__ import annotations

import argparse
from pathlib import Path
from itertools import product
from typing import Dict, Any, Iterable, List, Optional

import yaml
import pandas as pd

import sys

sys.path.append('./')
sys.path.append(str(Path(__file__).resolve().parent.parent))


try:
    import aux
    assert hasattr(aux, "generate_uid_from_config")
    assert hasattr(aux, "generate_encoder_hash")
except Exception as e:
    raise ImportError(
        "aux.py must define generate_uid_from_config() and generate_encoder_hash()."
    ) from e

# Defaults 

DEFAULT_OUTPUT_DIR = Path("./config/experiments/todo")
DEFAULT_SUBJ_TYPE  = "LOSO" # options ['inter', 'intra', 'LOSO']
DEFAULT_ACTIVITY   = "walking"

# Data: single, NON-augmented splits dir
DEFAULT_SPLITS_DIR = "./data/og/walking/splits/withval_dolor"

# Training defaults
PRETRAIN_EPOCHS = 100
FINETUNE_EPOCHS = 150
DEFAULT_MASKING = 0.15

# Fine-tune batches to sweep by default
DEFAULT_FT_BATCHES = [5,10,20,30,45,60,75,100,115,135] # 1 batch = 2 seconds

DEFAULT_ES_PATIENCE = 10
DEFAULT_ES_MIN_DELTA = 0.001 


# Templates

TEMPLATES: Dict[str, Dict[str, Any]] = {
    "pretr_finet": {
        # Pretrain
        "data_splits_dir"   : DEFAULT_SPLITS_DIR,
        "activity"          : DEFAULT_ACTIVITY,
        "encoder_model"     : None,        # swept
        "input_dim"         : 24,
        "hidden_dim"        : 64,
        "batch_size"        : 32,
        "pretrain_epochs"   : PRETRAIN_EPOCHS,
        "masking_ratio"     : DEFAULT_MASKING,  # swept
        "pretrain_lr"       : 1e-3,
        "val_ratio"         : 0.1,
        "pretrain_strategy" : "masking",
        # Finetune
        "optimizer"         : "Adam",
        "finetune_lr"       : 1e-3,
        "finetune_model"    : "FineTuningModel",
        "finetune_batches"  : None,        # swept
        "finetune_epochs"   : FINETUNE_EPOCHS,
        # Common
        "exp_id"            : None,        # filled later
        "exp_batch"         : None,        # CLI
        "subj_type"         : DEFAULT_SUBJ_TYPE,
        "early_stopping_patience": DEFAULT_ES_PATIENCE,
        "early_stopping_min_delta": DEFAULT_ES_MIN_DELTA,
    },
    "baseline": {
        "activity"          : DEFAULT_ACTIVITY,
        "data_splits_dir"   : DEFAULT_SPLITS_DIR,
        "encoder_model"     : None,        # None -> pure regression
        "input_dim"         : 24,
        "hidden_dim"        : 64,
        "batch_size"        : 32,
        "optimizer"         : "Adam",
        "lr"                : 1e-3,
        "epochs"            : FINETUNE_EPOCHS,
        "finetune_batches"  : None,        # swept
        "val_ratio"         : 0.1,
        "exp_id"            : None,        # filled later
        "exp_batch"         : None,        # CLI
        "subj_type"         : DEFAULT_SUBJ_TYPE,
    },
}

# Sweep spaces 

DEFAULT_SWEEPS: Dict[str, Dict[str, Iterable[Any]]] = {
    "pretr_finet": {
        "encoder_model"     : ["TCNEncoder"],         # change or add encoders here
        "finetune_batches"  : DEFAULT_FT_BATCHES,
        "masking_ratio"     : [0.15],                 # override with --masking
        # data_splits_dir is fixed to non-augmented DEFAULT_SPLITS_DIR; override with --splits
    },
    "baseline": {
        "finetune_batches"  : DEFAULT_FT_BATCHES,
        # data_splits_dir can be overridden with --splits if needed
    }
}

# Helpers

def validate_stage(stage: str) -> None:
    if stage not in TEMPLATES:
        raise ValueError(f"Unknown stage '{stage}'. Choose from: {list(TEMPLATES)}")
    if stage not in DEFAULT_SWEEPS:
        raise ValueError(f"No sweep defined for stage '{stage}'.")

def ensure_dir_exists(path: str) -> None:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Splits directory does not exist: {p}")

def materialize_grid(grid: Dict[str, Iterable[Any]]) -> List[Dict[str, Any]]:
    keys = list(grid.keys())
    values = [list(grid[k]) for k in keys]
    out: List[Dict[str, Any]] = []
    for combo in product(*values):
        out.append({k: v for k, v in zip(keys, combo)})
    return out

# Core generation

def generate_configs(
    stage: str,
    exp_batch: str,
    output_dir: Path,
    dry_run: bool = False,
    subj_type: Optional[str] = None,
    override_ft_batches: Optional[List[int]] = None,
    override_masking: Optional[List[float]] = None,
    override_splits: Optional[str] = None,
    encoders: Optional[List[str]] = None,
    es_patience: Optional[int] = None,
    es_min_delta: Optional[float] = None,
) -> pd.DataFrame:
    """
    Expand sweeps for NON-augmented data into YAML configs + CSV manifest.
    """
    validate_stage(stage)

    # Build sweep
    sweep = dict(DEFAULT_SWEEPS[stage])  # shallow copy
    if override_ft_batches is not None:
        sweep["finetune_batches"] = override_ft_batches
    if override_masking is not None and stage == "pretr_finet":
        sweep["masking_ratio"] = override_masking
    if encoders is not None and stage == "pretr_finet":
        sweep["encoder_model"] = encoders

    # Prepare template
    template = dict(TEMPLATES[stage])
    if subj_type is not None:
        template["subj_type"] = subj_type
    if es_patience is not None and "early_stopping_patience" in template:
        template["early_stopping_patience"] = es_patience
    if es_min_delta is not None and "early_stopping_min_delta" in template:
        template["early_stopping_min_delta"] = es_min_delta
    if override_splits is not None:
        template["data_splits_dir"] = override_splits

    # Validate splits path (single non-augmented dir)
    ensure_dir_exists(template["data_splits_dir"])

    # IO setup
    if not dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    grid_rows = materialize_grid(sweep)

    for params in grid_rows:
        cfg = dict(template)
        cfg.update(params)
        cfg["exp_batch"] = exp_batch

        uid = aux.generate_uid_from_config(cfg)
        encoder_hash = aux.generate_encoder_hash(cfg)
        encoder_tag = cfg.get("encoder_model") or "None"
        stage_tag = "PF" if stage == "pretr_finet" else "R"

        exp_id = f"exp{exp_batch}_{stage_tag}_{encoder_tag}_{uid}"
        cfg["exp_id"] = exp_id
        cfg["encoder_hash"] = encoder_hash

        yaml_path = output_dir / f"{exp_id}.yaml"
        if not dry_run:
            with open(yaml_path, "w") as f:
                yaml.safe_dump(cfg, f, sort_keys=False)
            print(f"✅ wrote {yaml_path}")
        else:
            print(f"[dry-run] would write {yaml_path}")

        row = dict(cfg)
        row.update({"uid": uid, "yaml_path": str(yaml_path)})
        rows.append(row)

    csv_out = output_dir / f"experiments_{stage}_batch{exp_batch}.csv"
    df = pd.DataFrame(rows)
    if not dry_run:
        df.to_csv(csv_out, index=False)
        print(f"📄 CSV summary saved → {csv_out}")
    else:
        print(f"[dry-run] would write CSV → {csv_out}")

    return df

# --- CLI --- 

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate YAML configs + CSV manifest for NON-augmented data.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    p.add_argument("--stage", choices=["pretr_finet", "baseline"], required=True)
    p.add_argument("--exp-batch", dest="exp_batch", type=str, required=True,
                   help="Experiment batch tag (e.g., 'N', 'B').")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                   help="Where to write YAMLs and the CSV manifest.")
    p.add_argument("--dry-run", action="store_true",
                   help="Print what would be written without creating files.")
    p.add_argument("--subj-type", type=str, default=None,
                   help=f"Override subj_type (default: {DEFAULT_SUBJ_TYPE}).")
    p.add_argument("--ft-batches", type=int, nargs="+", default=None,
                   help=f"Override fine-tuning batches (default: {DEFAULT_FT_BATCHES}).")
    p.add_argument("--masking", type=float, nargs="+", default=None,
                   help="Override masking ratios (pretr_finet only).")
    p.add_argument("--splits", type=str, default=None,
                   help=f"Override NON-augmented splits dir (default: {DEFAULT_SPLITS_DIR}).")
    p.add_argument("--encoders", type=str, nargs="+", default=None,
                   help="Override encoder list (pretr_finet only), e.g. --encoders TCNEncoder GRUEncoder.")
    p.add_argument("--es-patience", type=int, default=None,
                   help=f"Override early_stopping_patience (default: {DEFAULT_ES_PATIENCE}).")
    p.add_argument("--es-min-delta", type=float, default=None,
                   help=f"Override early_stopping_min_delta (default: {DEFAULT_ES_MIN_DELTA}).")
    return p.parse_args()

def main() -> None:
    args = parse_args()
    generate_configs(
        stage=args.stage,
        exp_batch=args.exp_batch,
        output_dir=args.output_dir,
        dry_run=args.dry_run,
        subj_type=args.subj_type,
        override_ft_batches=args.ft_batches,
        override_masking=args.masking,
        override_splits=args.splits,
        encoders=args.encoders,
        es_patience=args.es_patience,
        es_min_delta=args.es_min_delta,
    )

if __name__ == "__main__":
    main()
