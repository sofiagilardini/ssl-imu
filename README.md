# MPhil Thesis: Self-Supervised Learning for IMU-Based Joint Angle Prediction

This repository contains the implementation and experiments for my MPhil thesis on self-supervised learning approaches for predicting joint angles from IMU sensor data.

## Repository Overview

The work investigates different encoder architectures (TCN, GRU, BiGRU, BiLSTM, CNN) and training strategies (masked pretraining, regression baselines) for predicting knee and ankle joint angles from wearable IMU sensors during walking activities.

## Key Components

### 1. Training Pipeline

The repository implements a two-stage training approach:

#### Pretraining Stage (`training/pretrain.py`)
- **Purpose**: Self-supervised pretraining using masked reconstruction
- **Strategy**: Random masking of input sequences (default: 15% masking ratio)
- **Architectures**: TCN, GRU, BiGRU, BiLSTM, CNN encoders
- **Output**: Pretrained encoder weights saved to `outputs/pretrain/{exp_batch}/{subj_type}/{encoder_hash}/`

#### Finetuning Stage (`training/finetune.py`)
- **Purpose**: Supervised finetuning for joint angle prediction
- **Input**: Pretrained encoder + regression head
- **Target**: 6 joint angles (3 knee + 3 ankle)
- **Output**: Finetuned model and results saved to `results/{exp_batch}/{subj_type}/`

#### LOSO (Leave-One-Subject-Out) Training (`training/LOSO/`)
- **Purpose**: Cross-subject generalization evaluation
- **Strategy**: Train on all subjects except one, test on held-out subject
- **Files**: `pretrain.py`, `finetune_earlystop.py`

### 2. Configuration System

#### Experiment Configuration Files
Located in `config/experiments/done/`, each config file defines:

```yaml
# Example: expC_PF_TCNEncoder_0ee28910.yaml
activity: walking                    # Activity type
encoder_model: TCNEncoder           # Encoder architecture
encoder_hash: c0205387              # Unique encoder identifier
exp_batch: C                        # Experiment batch (A-J)
subj_type: intra                    # intra/inter/LOSO (equivalent to personalised/pooled/LOSO)
pretrain_epochs: 100                # Pretraining epochs (max)
finetune_epochs: 150                # Finetuning epochs (max)
masking_ratio: 0.15                 # Masking ratio for pretraining
hidden_dim: 64                      # Encoder hidden dimension
input_dim: 24                       # Input dimension (6 sensors × 4 channels)
```

#### Data Split Configuration
- **Original data**: `config/split_config_withval.yaml` (60/20/15/5 split)
- **Augmented data**: `config/augmented_datasplits/split_config_rot*.yaml`
- **Window size**: 100 timesteps, stride 20

### 3. Encoder Hashing System

#### How Encoder Hashes Work
The `encoder_hash` field provides a unique identifier for each encoder configuration:

1. **Hash Generation**: Based on encoder architecture and hyperparameters
2. **Personalized vs Pooled**: 
   - **Personalized**: `{encoder_hash}_U{user}` (e.g., `c0205387_U01`)
   - **Pooled**: `{encoder_hash}` (e.g., `c0205387`)
3. **Storage Structure**:
   ```
   outputs/pretrain/{exp_batch}/{subj_type}/{encoder_hash}/
   ├── encoder.pth                    # Pooled encoder
   └── U{user}/encoder.pth           # Personalized encoder
   ```

#### Encoder Architectures (`encoderZoo.py`)
- **TCNEncoder**: Temporal Convolutional Network with residual connections
- **GRUEncoder**: Gated Recurrent Unit (unidirectional)
- **BiGRUEncoder**: Bidirectional GRU with normalization
- **BiLSTMEncoder**: Bidirectional LSTM with normalization
- **CNNEncoder**: 1D Convolutional Neural Network

#### Finetuning Models (`finetuneZoo.py`)
- **FineTuningModel**: Combines pretrained encoder with regression head
- **LSTMFinetuneHead**: LSTM-based regression head for joint angle prediction

### 4. Data Structure

Private dataset is not uploaded.

#### Input Data
- **Sensors**: 6 IMU sensors (S1-S4: Acc/Gyro)
- **Channels**: 4 channels per sensor (Acc X/Y/Z, Gyro X/Y/Z)
- **Total input**: 24 dimensions
- **Sequence length**: 100 timesteps

#### Output Targets
6 joint angles:
- **Knee**: X, Y, Z
- **Ankle**: X, Y, Z 


## Reproduction Steps

### 1. Environment Setup
```bash
# Install dependencies (create requirements.txt based on imports)
pip install -r requirements.txt


### 2. Data Preparation
```bash
# Place your IMU data in data/og/walking/
# Run data splitting (if not already done)
python -c "
import aux
# Configure split parameters in config/split_config_withval.yaml
# Run splitting process
"
```

### 3. Pretraining

Example pretraining for target-user config and LOSO config.

```bash
# For a specific experiment
python training/pretrain.py config/experiments/done/expC_PF_TCNEncoder_0ee28910.yaml

# For LOSO pretraining
python training/LOSO/pretrain.py config/experiments/done/expI_PF_TCNEncoder_3ef83076.yaml
```

### 4. Finetuning

Example finetuning for target-user config and LOSO config.


```bash
# Standard finetuning
python training/finetune.py config/experiments/done/expC_PF_TCNEncoder_0ee28910.yaml

# LOSO finetuning with early stopping
python training/LOSO/finetune_earlystop.py config/experiments/done/expI_PF_TCNEncoder_3ef83076.yaml
```

## Key Files and Directories

- **`training/`**: Core training scripts
- **`config/`**: Configuration files and data split settings
- **`analysis/`**: Results analysis and visualization
- **`results/`**: Experiment results organized by batch: updated at run-time but not uploaded due to data constraints.
- **`outputs/`**: Model checkpoints and training logs: updated at run-time but not uploaded due to data constraints.
- **`encoderZoo.py`**: Encoder architecture definitions
- **`finetuneZoo.py`**: Finetuning model definitions
- **`aux.py`**: Utility functions and helpers


## Results Structure

Results are organized hierarchically and updated at run-time.
```
results/
├── {exp_batch}/           # Experiment batch (C, F, G, H, I, J)
    ├── {subj_type}/       # intra, inter, or LOSO
        ├── test_results.csv           # Overall performance
        ├── test_results_perjoint.csv  # Per-joint performance
        └── plots/                     # Visualization outputs
```

## Notes

- **Reproducibility**: Seeds are set to 42 by default
- **Early Stopping**: LOSO experiments use early stopping with patience=10
- **Data Augmentation**: Applied during training, not testing
- **Personalization**: User-specific encoders can be trained for intra-subject scenarios

## Contact

For questions about this repository, please contact sg2169@cam.ac.uk