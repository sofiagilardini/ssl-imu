"""
Generate experiment YAML configs and a CSV from sweep definitions.

----------
# 1) Pretrain+Finetune sweep (stage=pretr_finet) for batch "G"
python scripts/generate_configs.py --stage pretr_finet --exp-batch G

# 2) Customize the output directory and do a dry run (no files written)
python config_generation/generate_configs_aug.py --stage pretr_finet --exp-batch Z 

The output dir by default is ./config/experiments/todo 

What this script does
---------------------
- Expands a small sweep spec (encoder(s), finetune_batches, masking_ratio, data_splits_dir)
  into individual YAML files (one per experiment).
- Adds a unique exp_id (stable UID + hash) so results remain traceable.
- Produces a CSV summary listing all generated experiments for the stage/batch.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from itertools import product
from typing import Dict, Any, List, Iterable

import yaml
import pandas as pd

import sys

sys.path.append('./')
sys.path.append(str(Path(__file__).resolve().parent.parent))

try:
    import aux  # must expose: generate_uid_from_config(), generate_encoder_hash()
    assert hasattr(aux, "generate_uid_from_config"), "aux.generate_uid_from_config() is missing"
    assert hasattr(aux, "generate_encoder_hash"), "aux.generate_encoder_hash() is missing"
except Exception as e:
    raise ImportError(
        "Failed to import required helpers from aux.py. "
        "Ensure aux.py is importable and defines "
        "`generate_uid_from_config` and `generate_encoder_hash`."
    ) from e



# Defaults (can be overridden by CLI)

DEFAULT_OUTPUT_DIR = Path("./config/experiments/todo")
DEFAULT_SUBJ_TYPE = "LOSO"  
DEFAULT_ACTIVITY  = "walking"


# Training defaults
PRETRAIN_EPOCHS = 100
FINETUNE_EPOCHS = 250
MASKING_RATIO   = 0.15

DEFAULT_FT_BATCHES = [5,10,20,30,45,60,75,100,115,135] # 1 batch = 2 seconds


DEFAULT_SPLITS = [f"data/augmented/rot{num}/splits" for num in [2, 6, 10]] # change to [1-10] if doing first augmentation experiment

# Templates

TEMPLATES: Dict[str, Dict[str, Any]] = {
    "pretr_finet": {
        # ↳ Pretrain params
        "data_splits_dir": None,          # swept
        "activity"       : DEFAULT_ACTIVITY,
        "encoder_model"  : None,          # swept
        "input_dim"      : 24,
        "hidden_dim"     : 64,
        "batch_size"     : 32,
        "pretrain_epochs": PRETRAIN_EPOCHS,
        "masking_ratio"  : MASKING_RATIO, # swept
        "pretrain_lr"    : 1e-3,
        "val_ratio"      : 0.1,
        "pretrain_strategy": "masking",
        # ↳ Finetune params
        "optimizer"        : "Adam",
        "finetune_lr"      : 1e-3,
        "finetune_model"   : "FineTuningModel",
        "finetune_batches" : None,        # swept
        "finetune_epochs"  : FINETUNE_EPOCHS,
        # ↳ Common
        "exp_id"     : None,              # filled later
        "exp_batch"  : None,              # CLI
        "subj_type"  : DEFAULT_SUBJ_TYPE,
        "early_stopping_patience": 10,
        "early_stopping_min_delta": 0.001,
    },
}


DEFAULT_SWEEPS: Dict[str, Dict[str, Iterable[Any]]] = {
    "pretr_finet": {
        "encoder_model"   : ["TCNEncoder"],
        "finetune_batches": DEFAULT_FT_BATCHES,
        "masking_ratio"   : [0.15],      
        "data_splits_dir" : DEFAULT_SPLITS
    },
}

# Implementation


def validate_stage(stage: str) -> None:
    if stage not in TEMPLATES:
        raise ValueError(f"Unknown stage '{stage}'. Choose from: {list(TEMPLATES)}")
    if stage not in DEFAULT_SWEEPS:
        raise ValueError(f"No sweep defined for stage '{stage}'.")

def ensure_dirs_exist(paths: Iterable[str]) -> None:
    missing = [p for p in paths if p is not None and not Path(p).exists()]
    if missing:
        raise FileNotFoundError(
            "Some data_splits_dir paths do not exist:\n" + "\n".join(f" - {m}" for m in missing)
        )

def materialize_grid(grid: Dict[str, Iterable[Any]]) -> List[Dict[str, Any]]:
    """Return list of dicts, each being one combination from the sweep grid."""
    keys = list(grid.keys())
    values = [list(grid[k]) for k in keys]
    combos = []
    for combo in product(*values):
        combos.append({k: v for k, v in zip(keys, combo)})
    return combos

def generate_configs(
    stage: str,
    exp_batch: str,
    output_dir: Path,
    dry_run: bool = False,
    override_ft_batches: List[int] | None = None,
    override_splits: List[str] | None = None,
    override_masking: List[float] | None = None,
    subj_type: str | None = None,
) -> pd.DataFrame:
    """
    Expand the sweep for a given stage into YAML configs + CSV manifest.

    Returns
    -------
    pandas.DataFrame
        A manifest of all generated experiment rows.
    """
    validate_stage(stage)

    # Build the sweep spec (with optional CLI overrides)
    sweep = dict(DEFAULT_SWEEPS[stage])  # shallow copy
    if override_ft_batches is not None:
        sweep["finetune_batches"] = override_ft_batches
    if override_splits is not None:
        sweep["data_splits_dir"] = override_splits
    if override_masking is not None and stage == "pretr_finet":
        sweep["masking_ratio"] = override_masking

    # Validate split paths if present
    if "data_splits_dir" in sweep:
        ensure_dirs_exist(sweep["data_splits_dir"])

    template = dict(TEMPLATES[stage])  # shallow copy
    if subj_type is not None:
        template["subj_type"] = subj_type

    # Prepare IO
    if not dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    grid_rows = materialize_grid(sweep)

    for row_params in grid_rows:
        cfg = dict(template)
        cfg.update(row_params)
        cfg["exp_batch"] = exp_batch

        # UID + encoder hash must be computed from the *final* cfg
        uid = aux.generate_uid_from_config(cfg)
        encoder_hash = aux.generate_encoder_hash(cfg)
        encoder_tag = cfg.get("encoder_model") or "None"
        stage_tag = "PF" if stage == "pretr_finet" else "R"

        exp_id = f"exp{exp_batch}_{stage_tag}_{encoder_tag}_{uid}"
        cfg["exp_id"] = exp_id
        cfg["encoder_hash"] = encoder_hash

        # Write YAML
        yaml_path = output_dir / f"{exp_id}.yaml"
        if not dry_run:
            with open(yaml_path, "w") as f:
                yaml.safe_dump(cfg, f, sort_keys=False)
            print(f"wrote {yaml_path}")
        else:
            print(f"[dry-run] would write {yaml_path}")

        # Collect manifest row
        manifest_row = dict(cfg)
        manifest_row.update({
            "uid": uid,
            "yaml_path": str(yaml_path),
        })
        rows.append(manifest_row)

    # Write CSV manifest once per stage/batch
    csv_out = output_dir / f"experiments_{stage}_batch{exp_batch}.csv"
    df = pd.DataFrame(rows)
    if not dry_run:
        df.to_csv(csv_out, index=False)
        print(f"CSV summary saved → {csv_out}")
    else:
        print(f"[dry-run] would write CSV → {csv_out}")

    return df

# ---- CLI ----

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate experiment YAML configs and a CSV manifest from sweep definitions.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    p.add_argument(
        "--stage",
        choices=["pretr_finet"],
        required=True,
        help="Experiment stage to expand into configs."
    )
    p.add_argument(
        "--exp-batch",
        dest="exp_batch",
        type=str,
        required=True,
        help="Experiment batch tag (e.g., 'F', 'G', 'H'). Appears in exp_id."
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to write YAML configs and the CSV manifest."
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would be written without creating files."
    )
    p.add_argument(
        "--subj-type",
        type=str,
        default=None,
        help=f"Subject testing type: 'inter', 'intra', or 'LOSO'. Default: {DEFAULT_SUBJ_TYPE}."
    )
    # Common sweep overrides
    p.add_argument(
        "--ft-batches",
        type=int,
        nargs="+",
        default=None,
        help=f"Override finetune batches (e.g. --ft-batches 5 10 20). Default: {DEFAULT_FT_BATCHES}"
    )
    p.add_argument(
        "--splits",
        type=str,
        nargs="+",
        default=None,
        help=f"Override data splits dirs. Default: {DEFAULT_SPLITS}"
    )
    return p.parse_args()

def main() -> None:
    args = parse_args()
    generate_configs(
        stage=args.stage,
        exp_batch=args.exp_batch,
        output_dir=args.output_dir,
        dry_run=args.dry_run,
        override_ft_batches=args.ft_batches,
        override_splits=args.splits,
        subj_type=args.subj_type,
    )

if __name__ == "__main__":
    main()
