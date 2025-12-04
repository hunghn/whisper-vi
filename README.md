# Whisper Vietnamese - Speech-to-Text Fine-tuning

A toolkit for fine-tuning OpenAI's Whisper model on Vietnamese speech data using **standard PyTorch patterns**. This implementation strictly follows the methodologies from "[Robust Speech Recognition via Large-Scale Weak Supervision](https://arxiv.org/pdf/2212.04356)" (Radford et al., 2022).

## 📊 Datasets for fine-tuning Vietnamese ASR

| Dataset | Source | Description |
| :--- | :--- | :--- |
| **VIVOS** | [Kaggle](https://www.kaggle.com/datasets/kynthesis/vivos-vietnamese-speech-corpus-for-asr) | VIVOS Vietnamese Speech Corpus |
| **FOSD** | [Kaggle](https://www.kaggle.com/datasets/thinh127/fpt-open-speech-dataset-fosd-vietnamese) | FPT Open Speech Dataset |
| **VINAI** | [HuggingFace](https://huggingface.co/datasets/doof-ferb/vlsp2020_vinai_100h) | VLSP 2020 VinAI (~100h) |


## 🏆 Benchmark Results (Small Model)

| Dataset | Pipeline (WER) | WER (%) | CER (%) |
| :--- | :--- | :--- | :--- |
| [FOSD](https://www.kaggle.com/datasets/thinh127/fpt-open-speech-dataset-fosd-vietnamese) | 35.20 | 2.78 | 1.86 |
| [VIVOS](https://www.kaggle.com/datasets/kynthesis/vivos-vietnamese-speech-corpus-for-asr) | 24.06 | 7.06 | 3.07 |
| [VINAI](https://huggingface.co/datasets/doof-ferb/vlsp2020_vinai_100h) | 27.41 | 25.95 | 17.30 |
| [VIET_VLSP](https://huggingface.co/datasets/linhtran92/viet_vlsp) | 25.92 | 7.76 | 4.52 |
| [VLSP_ADEMAX](https://huggingface.co/datasets/ademax/vlsp-vie-speech2text) | 23.7 | 3.27 | 2.46 |
| [VIET_BUD500](https://huggingface.co/datasets/linhtran92/viet_bud500) | 39.71 | 8.39 | 4.84 |


## 🎯 Key Features

### Core Implementation
- ✅ **Standard PyTorch Pattern**: Single `VietnameseASR` dataset class with `(mel, text)` tuple interface
- ✅ **Paper-Compliant**: Follows Whisper paper specifications (Section 2.1, 2.3, Appendix F, Table 19)
- ✅ **Native Whisper**: Direct OpenAI Whisper API
- ✅ **Vietnamese-Optimized**: Designed specifically for Vietnamese ASR with VIVOS, FOSD, Vinai, Viet_bud500, Viet_VLSP, VLSP_Ademax support
- ✅ **Memory Efficient**: Optimized for 12-48GB GPU memory with smart batching
- ✅ **Multi-Dataset Union**: Train across multiple datasets seamlessly (`vivos+fosd`, lists, or `all`)

### Training Optimizations
- ⚡ **Optimized Training Loop**: Gradient accumulation overhead eliminated when not needed (~5-10% faster)
- 🎓 **Dynamic Learning Rate**: 5 scheduler types (cosine, cosine_with_restarts, reduce_on_plateau, linear, constant)
- 🧠 **Convergence Detection**: Automatic training stop based on gradient norm monitoring
- ⏹️ **Smart Early Stopping**: WER/CER-based with dynamic patience and best model restoration
- 🔄 **Full Checkpoint Resume**: Preserves optimizer state and training progress

### Audio Processing & Augmentation
- ⏱️ **30-Second Chunking**: Uses Whisper's standard `pad_or_trim()` preprocessing
- 🎵 **SpecAugment**: Frequency and time masking for robust training
- 🔁 **BPE Dropout**: Subword-level regularization for better generalization
- 🔤 **Minimal Text Normalization**: Follows paper's minimal standardization approach

### Monitoring & Visualization
- 📊 **Automatic Metrics Tracking**: Loss, WER, CER, LR, gradient norms
- 📈 **Beautiful Visualizations**: 9-panel comprehensive dashboard auto-generated after training
- 🗂️ **Individual Plots**: Separate detailed plots for each metric
- 📦 **JSON Export**: Complete metrics saved for custom analysis

## Quick Start

### 1. Setup Environment

```bash
# Clone and navigate to repository
git clone git@github.com:hunghn/whisper-vi.git
cd whisper-vi

# Create and activate virtual environment
# x: Current version python
python3.x -m venv .venv
source .venv/bin/activate

# Optional: Install system dependencies
sudo apt update && sudo apt install ffmpeg

# Install Python dependencies
pip3 install -r requirements.txt
```

### 2. Configure Credentials

#### Option 1
```bash
echo '{"username":"your_username","key":"your_api_key"}' > ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json
```
#### Option 2
```bash
# Change on configs/config.yaml
kaggle_username: <your_username>
kaggle_key: <your_api_key>
```

Get your Kaggle API key from: https://www.kaggle.com/account

### 3. Download Dataset

```bash
# Download specific dataset (required first step)
python3 scripts/download_data.py --dataset vivos

# Download all available datasets
python3 scripts/download_data.py --dataset all

# Download to custom directory
python3 scripts/download_data.py --dataset vivos --data-dir /path/to/data

# Force re-download even if data exists
python3 scripts/download_data.py --dataset vivos --force
```

**Parameters:**
- `--dataset`: Dataset to download (choices: vivos, fosd, vinai, viet_bud500, viet_vlsp, vlsp_ademax, all) - default: vivos
- `--data-dir`: Directory to save downloaded data - default: data/raw
- `--force`: Force re-download even if data already exists (useful for corrupted downloads)


- `all`: Download all available datasets

```bash
# Verify dataset loading (optional)
python3 - <<'PY'
from src.data.dataset import VietnameseASR
ds = VietnameseASR(dataset="vivos", split="train", root="data/raw")
print(f"Samples: {len(ds)}")
mel, text = ds[0]
print("First mel shape:", mel.shape)
print("First text:", text[:80], "...")
PY
```

### 4. Start Training

```bash
# Verify setup without training (recommended first)
python3 scripts/train.py --dry-run

# Start training with default configuration
python3 scripts/train.py

# Start training with custom config file
python3 scripts/train.py --config configs/custom_config.yaml

# Override model size from command line
python3 scripts/train.py --model-name base

# Train with custom data and output directories
python3 scripts/train.py --data-dir /path/to/data --output-dir /path/to/output

# Skip evaluation during training (faster)
python3 scripts/train.py --no-eval

# Disable checkpoint saving (saves disk space)
python3 scripts/train.py --no-checkpoints

# Optional: Start training with log
python3 scripts/train.py 2>&1 | tee outputs/logs/training.log

# Resume from checkpoint (preserves optimizer state)
python3 scripts/train.py --resume-from-checkpoint outputs/models/whisper_vietnamese_TIMESTAMP/checkpoint-1000

# Continue from best model with more epochs (fresh optimizer)
python3 scripts/train.py --load-best-model outputs/models/whisper_vietnamese_TIMESTAMP
```

**Parameters:**
- `--config`: Path to YAML configuration file - default: configs/config.yaml
- `--model-name`: Whisper model size (tiny, base, small, medium, large) - overrides config
- `--data-dir`: Directory containing raw dataset files - overrides config, default: data/raw
- `--output-dir`: Directory for saving models and logs - overrides config
- `--resume-from-checkpoint`: Path to checkpoint directory to resume training (preserves optimizer state)
- `--load-best-model`: Path to model directory to continue training from best model (resets optimizer)
- `--no-eval`: Skip evaluation during training (faster training, no WER/CER tracking)
- `--dry-run`: Setup and validate everything without starting training (useful for testing)
- `--force-reprocess`: Force reprocessing of datasets even if cached (rarely needed)
- `--no-cache`: Disable dataset caching completely
- `--no-checkpoints`: Disable checkpoint saving to save disk space (only final model saved)

**Key Differences:**
- `--resume-from-checkpoint`: Full resume with optimizer state (for interrupted training)
- `--load-best-model`: Load weights only, reset training state (for continued training with more epochs)


### 5. View Results & Visualizations

After training, automatic visualizations are generated:

```bash
# View outputs
ls outputs/models/whisper_vietnamese_TIMESTAMP/
# → training_metrics_all.png (9-panel dashboard)
# → training_summary.txt (best metrics)
# → training_metrics.json (complete data)
# → Individual metric plots

# Regenerate plots from run directory (auto-finds metrics file)
python3 scripts/plot_metrics.py --output-dir outputs/models/whisper_vietnamese_TIMESTAMP

# Regenerate plots from specific metrics file
python3 scripts/plot_metrics.py --metrics-file outputs/models/run_123/training_metrics.json

# Save plots to different directory
python3 scripts/plot_metrics.py --metrics-file outputs/models/run_123/training_metrics.json --output-dir custom_plots/

# Disable grid lines in plots
python3 scripts/plot_metrics.py --output-dir outputs/models/whisper_vietnamese_TIMESTAMP --no-grid

# List all training runs with available metrics
python3 scripts/plot_metrics.py --list-runs
```

**Parameters:**
- `--metrics-file`: Path to training_metrics.json file to plot (optional if --output-dir specified)
- `--output-dir`: Directory to save plots or auto-find metrics file (optional if --metrics-file specified)
- `--list-runs`: List all training runs in outputs/models/ with available metrics files
- `--no-grid`: Disable grid lines in plots for cleaner appearance

**Usage Modes:**
1. **Auto-find mode**: `--output-dir` only (searches for training_metrics.json in directory)
2. **Explicit mode**: `--metrics-file` only (saves plots in same directory as metrics file)
3. **Custom output**: Both `--metrics-file` and `--output-dir` (read from one, save to another)
4. **List mode**: `--list-runs` only (shows available training runs)

**Generated Outputs:**
- `training_metrics_all.png`: 9-panel comprehensive dashboard
- `metrics_*.png`: Individual plots for each metric
- `training_summary.txt`: Text summary with best metrics


### 6. Evaluate Model

```bash
# Full evaluation on test set
python3 scripts/evaluate_model.py --model-path outputs/models/whisper_vietnamese_TIMESTAMP

# Evaluate specific checkpoint type (best model)
python3 scripts/evaluate_model.py --model-path outputs/models/whisper_vietnamese_TIMESTAMP --checkpoint-type best

# Evaluate final model
python3 scripts/evaluate_model.py --model-path outputs/models/whisper_vietnamese_TIMESTAMP --checkpoint-type final

# Evaluate specific checkpoint
python3 scripts/evaluate_model.py --model-path outputs/models/whisper_vietnamese_TIMESTAMP/checkpoint-1000

# Quick test (10 samples)
python3 scripts/evaluate_model.py --model-path outputs/models/whisper_vietnamese_TIMESTAMP --max-samples 10

# Evaluate on training set (check overfitting)
python3 scripts/evaluate_model.py --model-path outputs/models/whisper_vietnamese_TIMESTAMP --split train

# Evaluate on specific dataset (overrides config)
python3 scripts/evaluate_model.py --model-path outputs/models/whisper_vietnamese_TIMESTAMP --dataset fosd

# Custom output directory for results
python3 scripts/evaluate_model.py --model-path outputs/models/whisper_vietnamese_TIMESTAMP --output-dir /path/to/results

# Use strict mode for weight loading (fails on key mismatch)
python3 scripts/evaluate_model.py --model-path outputs/models/whisper_vietnamese_TIMESTAMP --strict
```

**Parameters:**
- `--model-path`: Path to trained model (required) - can be run directory, best_model/, final_model/, checkpoint-*/ or direct .pt file
- `--checkpoint-type`: How to resolve model path when pointing to run directory (choices: auto, best, final, checkpoint) - default: auto
  - `auto`: Try best_model/, then final_model/, then latest checkpoint
  - `best`: Load from best_model/ subdirectory
  - `final`: Load from final_model/ subdirectory
  - `checkpoint`: Find latest checkpoint-* directory
- `--config`: Path to YAML configuration file - default: configs/config.yaml
- `--data-dir`: Directory containing raw dataset files - overrides config
- `--dataset`: Dataset to evaluate on (choices: vivos, fosd, viet_bud500, viet_vlsp, vinai) - overrides config if specified
- `--output-dir`: Directory to save evaluation results JSON - default: outputs/evaluation
- `--split`: Dataset split to evaluate on (choices: train, test, validation) - default: test
- `--max-samples`: Maximum samples to evaluate for quick testing - evaluates all if not specified
- `--strict`: Use strict mode when loading weights (fails on key mismatch) - default: False for compatibility

**Evaluation Outputs:**
- Results saved to `{output-dir}/evaluation_results.json` with:
  - `wer`, `cer`: Word/Character Error Rates
  - `total_samples`, `successful_samples`, `failed_samples`: Processing statistics
  - `predictions`: Array of reference/prediction pairs for error analysis


### 7. Baseline (Pre-training) Evaluation

Run a quick baseline WER/CER using the native OpenAI Whisper model on Vietnamese datasets before any fine-tuning. This uses the same normalization and metric computation as training-time and post-training evaluations for consistency.

```bash
# Evaluate a specific Whisper size on a dataset (subset)
python3 scripts/baseline_evaluation.py --dataset vivos --model small --max-samples 50

# Evaluate all supported sizes (tiny, base, small) quickly for comparison
python3 scripts/baseline_evaluation.py --dataset vivos --compare-all --max-samples 50

# Evaluate the full test set (set 0 or a negative value to use all available samples)
python3 scripts/baseline_evaluation.py --dataset vivos --model small --max-samples 0
```

**Parameters:**
- `--dataset`: Dataset to evaluate (choices: vivos, fosd, vinai, viet_bud500)
- `--model`: Whisper model size (choices: tiny, base, small, medium, large)
- `--max-samples`: Maximum samples to evaluate - use 50-100 for quick testing, 0 or negative for full test set (default: 50)
- `--compare-all`: Compare multiple model sizes (evaluates tiny, base, small only)

Notes:
- Datasets: vivos, fosd, vinai, viet_bud500
- Models: tiny, base, small, medium, large
- Compare-all mode evaluates: tiny, base, small (subset for faster comparison)
- Outputs are saved to `outputs/evaluation/baseline_{dataset}_{model}_{TIMESTAMP}.json` with fields:
  - `total_available`, `attempted_samples`, `samples_evaluated`, `skipped_missing_files`, `decode_errors`
  - `wer`, `cer`, and their percentages
  - `total_duration_hours`

Tip: Keep `--max-samples` modest (e.g., 30–100) for quick sanity checks; use 0 to process the full test split.

## Configuration & Optimization

### Training Configuration

The project uses a single comprehensive configuration file: `configs/config.yaml`

#### Key Settings

**Model Selection:**
```yaml
model:
  name: "small"  # Options: tiny, base, small, medium, large
  language: "vietnamese"
  freeze_encoder: false
```

**Batch Size & Memory:**
```yaml
training:
  per_device_train_batch_size: 4    # Adjust based on GPU memory
  per_device_eval_batch_size: 4
  gradient_accumulation_steps: 1    # Keep at 1 for fastest training
```

**Gradient Accumulation Optimization:**
- **Set to 1** for fastest training (5-10% speed improvement)
- **Only increase** if you get GPU out-of-memory errors
- The training loop automatically optimizes when accumulation is not needed

**Handling OOM Errors:**
```yaml
# Step 1: Reduce batch size
per_device_train_batch_size: 2
gradient_accumulation_steps: 1

# Step 2: If still OOM, use accumulation
per_device_train_batch_size: 2
gradient_accumulation_steps: 2  # Effective batch = 4

# Step 3: Last resort
per_device_train_batch_size: 1
gradient_accumulation_steps: 4  # Effective batch = 4
```

**Learning Rate Schedulers:**
```yaml
training:
  learning_rate: 5.0e-4
  lr_scheduler:
    type: "cosine_with_restarts"  # Options: cosine, cosine_with_restarts, 
                                   #          reduce_on_plateau, linear, constant
    T_max: 15
    eta_min: 5.0e-6
```

**Early Stopping:**
```yaml
training:
  early_stopping:
    enabled: true
    patience: 8
    metric: "wer"
    min_delta: 0.0005
    restore_best_weights: true
```

**Convergence Detection:**
```yaml
training:
  convergence_detection:
    enabled: true
    min_grad_norm: 1.0e-5
    grad_norm_window: 10
    check_every_n_steps: 100
```

### Performance Optimizations

#### Recent Optimization: Gradient Accumulation
The training loop has been optimized to eliminate overhead when gradient accumulation is not needed:

- **Before**: Always performed accumulation calculations (divide/multiply loss, modulo checks)
- **After**: Skips accumulation logic entirely when `gradient_accumulation_steps = 1`
- **Result**: ~5-10% faster training with identical results

**Technical Details:**
```python
# Optimized approach
use_gradient_accumulation = gradient_accumulation_steps > 1  # Check once
if use_gradient_accumulation:
    loss = loss / gradient_accumulation_steps  # Only when needed
should_step = (not use_gradient_accumulation) or (...)  # Clean condition
if should_step:
    optimizer.step()
```

#### Memory Optimizations
- Direct Whisper API
- Efficient audio processing pipeline
- Smart checkpoint saving with disk space checks
- Gradient checkpointing support

### Visualization & Metrics

After training, the following are automatically generated:

**Comprehensive Dashboard** (`training_metrics_all.png`):
- 9-panel overview showing all metrics
- High-resolution 300 DPI output
- Professional grid layout

**Individual Plots:**
- Training loss over steps
- Evaluation loss per epoch
- Train vs eval loss comparison (overfitting detection)
- WER progression with best epoch marked
- CER progression
- Combined WER/CER plot
- Learning rate schedule
- Gradient norm (convergence indicator)

**Summary Reports:**
- `training_summary.txt` - Best metrics, improvements, LR info
- `training_metrics.json` - Complete metrics data for custom analysis

## Project Structure

```
whisper-vi/
├── src/                          # Source code modules
│   ├── config/                   # Configuration system
│   │   ├── config_loader.py      # ConfigLoader class
│   │   └── __init__.py
│   ├── data/                     # Data processing and loading
│   │   ├── dataset.py            # VietnameseASR, whisper_collate_fn
│   │   ├── preprocessing.py      # Audio/text processing utilities
│   │   └── download.py           # Dataset download utilities
│   ├── models/                   # Model definitions and training
│   │   ├── whisper_model.py      # WhisperModel wrapper
│   │   └── trainer.py            # WhisperTrainer with optimizations
│   └── utils/                    # Utility functions
│       ├── visualization.py      # Metrics tracking & plotting
│       ├── evaluation.py         # Evaluation utilities (WER, CER)
│       └── hardware.py           # GPU detection & optimization
├── scripts/                      # Executable scripts
│   ├── download_data.py          # Data download utility
|   ├── baseline_evaluation.py    # Baseline (pre-training) evaluation script
│   ├── training_monitor.py       # Live training monitor (optional)
│   ├── train.py                  # Main training script
│   ├── evaluate_model.py         # Model evaluation
│   ├── plot_metrics.py           # Standalone plotting tool
├── configs/                      # Configuration files
│   └── config.yaml               # Comprehensive config with all settings
├── data/                         # Data directories
│   ├── raw/                      # Raw downloaded data
│   ├── processed/                # Optional: evaluation artifacts, exports
│   └── cache/                    # Optional caches
├── outputs/                      # Training outputs
│   ├── models/                   # Saved models & checkpoints
│   ├── logs/                     # Training logs
│   └── evaluation/               # Evaluation results
├── requirements.txt              # Python dependencies
└── README.md                     # This file

## Whisper Architecture

### Core Components

**1. WhisperModel (`src/models/whisper_model.py`)**
```python
# OpenAI Whisper model wrapper
model = WhisperModel("base")  # Loads whisper.load_model()
features = model.forward(input_features, labels)  # Direct encoder/decoder access
tokens = model.generate(input_features)  # Whisper generation
```

**2. VietnameseASR Dataset (`src/data/dataset.py`)**
```python
# Standard PyTorch pattern: Single Dataset class, tuple interface
dataset = VietnameseASR(dataset="vivos", split="train", root="data")
mel, text = dataset[0]  # Returns (mel_spectrogram, text) like standard audio datasets

# mel: torch.Tensor shape (80, 3000) - whisper.log_mel_spectrogram()
# text: str - Vietnamese transcript (tokenized in collate_fn)
```

**3. PyTorch Training (`src/models/trainer.py`)**
```python
# Standard PyTorch training with DataLoader
trainer = WhisperTrainer(model, config, output_dir)
results = trainer.train(train_dataloader, eval_dataloader)
```

**4. Standard DataLoader (`scripts/train.py`)**
```python
# Standard PyTorch DataLoader with collate function
train_dataloader = torch.utils.data.DataLoader(
    train_dataset,                # VietnameseASR dataset
    batch_size=4,
    shuffle=True,
    collate_fn=whisper_collate_fn, # Handles tokenization in standard pattern
    num_workers=2
)
```

## Dependencies

### Required Dependencies
```bash
# Core Whisper dependencies
torch>=2.0.0                    # PyTorch for training
openai-whisper>=20231117        # Whisper implementation
librosa>=0.10.0                 # Audio processing
datasets                        # Dataset handling utilities
jiwer                           # Word Error Rate calculation
```

## Configuration

The project uses a **single-YAML configuration system** following Whisper standards:

### Key Configuration Options

**Model Settings:**
```yaml
model:
  name: "small"  # tiny, base, small, medium, large
  language: "vietnamese"
  freeze_encoder: false
```

**Training Settings:**
```yaml
training:
  learning_rate: 5.0e-4
  per_device_train_batch_size: 4
  gradient_accumulation_steps: 64
  num_train_epochs: 200
  max_grad_norm: 1.0
  save_steps: 1000
```

**Data Settings:**
```yaml
data:
  dataset_name: "vivos"            # vivos, fosd, vinai, or union: "vivos+fosd"
  target_sampling_rate: 16000      # Whisper standard
  max_audio_duration: 30.0         # 30-second chunks
  normalize_text: false            # Minimal normalization per paper

  # SpecAugment configuration
  specaugment:
    enabled: true
    freq_mask_param: 30            # Maximum frequency mask size
    time_mask_param: 40            # Maximum time mask size
    num_freq_masks: 2              # Number of frequency masks
    num_time_masks: 2              # Number of time masks

  # BPE Dropout configuration
  bpe_dropout:
    enabled: true
    rate: 0.1                      # 10% dropout rate
  
### Multi-Dataset Union Support (NEW)

Train on a UNION of multiple datasets without manual merging. The loader instantiates one `VietnameseASR` per dataset and concatenates them via PyTorch `ConcatDataset`.

Supported `data.dataset_name` formats:

| Format | Example | Effect |
|--------|---------|--------|
| Plus-separated string | `"vivos+fosd"` | vivos ∪ fosd |
| Comma-separated string | `"vivos,vinai"` | vivos ∪ vinai |
| YAML list | `["vivos", "fosd"]` | vivos ∪ fosd |
| Keyword | `"all"` | All existing supported datasets under `data/raw/` |

**Currently supported datasets:** `vivos`, `fosd`, `vinai`

Examples:
```yaml
data:
  dataset_name: "vivos+fosd"
```
```yaml
data:
  dataset_name: ["vivos", "fosd", "vinai"]
```
```yaml
data:
  dataset_name: "all"   # Uses every supported dataset that has been downloaded
```

CLI (using config):
```bash
python3 scripts/train.py   # config contains vivos+vinai
```

Sample log output:
```
🔍 Loading dataset 'vivos' (train/test)...
  ✔ vivos train samples: 12060
🔍 Loading dataset 'fosd' (train/test)...
  ✔ fosd train samples: 25000
🧪 UNION training set size: 37060 (vivos:12060, fosd:25000)
```

Behavior:
- Per-dataset sample counts logged
- Unified training & (optionally) evaluation sets
- Augmentations & collate applied uniformly

Edge cases:
- Invalid names → `ValueError` listing supported datasets
- `all` with none present → `RuntimeError`

Migrating from single dataset:
```diff
-data:
-  dataset_name: "vivos"
data:
  dataset_name: "vivos+fosd"
```

No other changes required—trainer & visualization work unchanged.
```

**Training Settings (Advanced):**
```yaml
training:
  # Early stopping configuration
  early_stopping:
    enabled: true
    patience: 15                   # Wait 15 evaluations without improvement
    min_delta: 0.001              # Minimum improvement threshold (0.1% WER)
    restore_best_weights: true    # Restore best model when stopping
```

## Advanced Training Features

### Dynamic Learning Rate & Convergence Detection ✨ NEW!

The training system now includes intelligent learning rate scheduling and automatic convergence detection:

#### Learning Rate Schedulers

Choose from 5 different scheduler types in [configs/config.yaml](configs/config.yaml):

```yaml
training:
  lr_scheduler:
    type: "cosine_with_restarts"  # Default, optimal for VIVOS
    # Options: cosine, cosine_with_restarts, reduce_on_plateau, linear, constant
    T_max: 15                       # Epochs for cosine cycle
    eta_min: 5.0e-6                 # Minimum learning rate
```

**Features:**
- 🔥 **LR Warmup**: Linear warmup over 1000 steps prevents early instability
- 📉 **Dynamic Decay**: LR automatically decreases from 5e-4 → 1e-5
- 📊 **Tracked & Visualized**: LR progression plotted automatically
- ⚙️ **Configurable**: Easy to switch between scheduler types

**Example LR Progression (15 epochs):**
```
Step 0-1000:  Warmup (0 → 5e-4)
Epoch 1:      5.00e-04 (100%)
Epoch 5:      4.18e-04 (84%)
Epoch 10:     1.76e-04 (35%)
Epoch 15:     1.04e-05 (2%)
```

#### Automatic Convergence Detection

Training automatically stops when the model has converged:

```yaml
training:
  convergence_detection:
    enabled: true
    min_grad_norm: 1.0e-5           # Convergence threshold
    grad_norm_window: 10            # Averaging window
    check_every_n_steps: 100        # Check frequency
```

**How it works:**
- Tracks gradient norms over sliding window
- Detects when gradients become too small (model converged)
- Automatically stops training (saves time & resources)
- Logged in gradient norm plot

#### Dynamic Early Stopping Patience

Early stopping patience automatically adjusts based on dataset size:

```yaml
training:
  early_stopping:
    patience: 8                     # Base patience
    dynamic_patience:
      enabled: true
      base_patience: 5              # For small datasets (< 20 hours)
      large_patience: 12            # For large datasets (≥ 20 hours)
```

**Auto-adapts to:**
- VIVOS (15 hours) → patience = 5 epochs
- FOSD (25 hours) → patience = 12 epochs
- VinAI (420 hours) → patience = 12 epochs

### Checkpoint Resume and Continued Training

The project supports two modes for resuming/continuing training:

#### 1. Full Checkpoint Resume (`--resume-from-checkpoint`)

Use this when training was interrupted and you want to continue from the exact same state:

```bash
# Resume from specific checkpoint (preserves all training state)
python3 scripts/train.py --resume-from-checkpoint outputs/models/run_123/checkpoint-1000
```

**What gets restored:**
- ✅ Model weights (exact state)
- ✅ Optimizer state (learning rate, momentum, etc.)
- ✅ Training progress (epoch, global step)
- ✅ Best metrics (WER, CER scores)
- ✅ Early stopping state (patience counter, best model)

**When to use:**
- Training was interrupted (power outage, system crash, etc.)
- You want to continue from exactly where training stopped
- Preserving optimizer momentum and learning rate schedule is important

#### 2. Best Model Continued Training (`--load-best-model`)

Use this when you want to train the best model for more epochs with fresh optimizer state:

```bash
# Continue training from best model (fresh training state)
python3 scripts/train.py --load-best-model outputs/models/whisper_vietnamese_20240101
```

**What gets loaded:**
- ✅ Best model weights (from `best_model/` directory)
- 🔄 Fresh optimizer state (reset learning rate, momentum)
- 🔄 Reset training progress (epoch 0, step 0)
- 🔄 Reset early stopping (fresh patience counter)

**When to use:**
- Training completed successfully, but you want more epochs
- You want to experiment with different learning rates
- The model can benefit from additional training cycles
- You want to fine-tune further with different hyperparameters

#### Checkpoint Structure

```
outputs/models/whisper_vietnamese_TIMESTAMP/
├── best_model/              # Best performing model (for --load-best-model)
│   ├── config.json         # Model configuration
│   └── pytorch_model.bin   # Model weights only
├── final_model/             # Final model at training end
├── checkpoint-1000/         # Training checkpoints (for --resume-from-checkpoint)
│   └── pytorch_model.bin   # Full training state
├── checkpoint-2000/
└── training_results.json   # Final training metrics
```

#### Configuration for Checkpointing

```yaml
training:
  save_steps: 1000              # Save checkpoint every 1000 steps
  load_best_model_at_end: true  # Load best model for final evaluation
  save_total_limit: 5           # Keep only the most recent 5 checkpoints (older ones pruned)

  # Resume training - automatic checkpoint recovery
  auto_resume: true             # Automatically resume from latest checkpoint
```

#### Example Workflow

```bash
# 1. Start initial training
python3 scripts/train.py --config configs/config.yaml

# 2. Training runs for 50 epochs, saves best model at epoch 35
# Training completes successfully

# 3. Continue training for more epochs from best model
# Edit configs/config.yaml to increase num_train_epochs first
python3 scripts/train.py --load-best-model outputs/models/whisper_vietnamese_20240101

# 4. If interrupted, resume from exact checkpoint
python3 scripts/train.py --resume-from-checkpoint outputs/models/whisper_vietnamese_20240101/checkpoint-3500
```

#### Checkpoint Retention (NEW)

To avoid disk bloat, set `training.save_total_limit` in `configs/config.yaml`:

```yaml
training:
  save_steps: 1000
  save_total_limit: 5   # Keeps last 5 checkpoints only
```

Behavior:
- After saving a new checkpoint, older `checkpoint-*` directories beyond the limit are removed.
- Best model (`best_model/`) and final model (`final_model/`) are never pruned.
- If `save_total_limit` is 0 or unset, all checkpoints are retained.

Recommendation: For long runs with frequent saves, set limit to 3–10 depending on storage.

### SpecAugment Audio Augmentation

SpecAugment applies frequency and time masking to mel spectrograms during training, improving model robustness as described in the Whisper Large V2 paper.

**Configuration:**
```yaml
data:
  specaugment:
    enabled: true
    freq_mask_param: 30        # Maximum frequency mask size (F parameter)
    time_mask_param: 40        # Maximum time mask size (T parameter)
    num_freq_masks: 2          # Number of frequency masks (mF parameter)
    num_time_masks: 2          # Number of time masks (mT parameter)
```

**Implementation Details:**
- Applied only during training (disabled for evaluation)
- Masks random frequency and time regions in mel spectrograms
- Helps model generalize to noisy and degraded audio conditions
- Parameters follow Whisper Large V2 specifications

### BPE Dropout for Subword Regularization

BPE (Byte Pair Encoding) dropout randomly corrupts subword tokenization during training, forcing the model to be more robust to tokenization variations.

**Configuration:**
```yaml
data:
  bpe_dropout:
    enabled: true
    rate: 0.1                  # 10% chance of dropout per token
```

**How it works:**
- During training, randomly drops out BPE merge operations
- Forces model to handle multiple tokenization variants of the same text
- Improves generalization to out-of-vocabulary words and spelling variations
- Particularly beneficial for Vietnamese with its complex diacritics

### Early Stopping with Validation Monitoring

Intelligent training termination based on validation metrics prevents overfitting and saves computational resources.

**Configuration:**
```yaml
training:
  early_stopping:
    enabled: true
    patience: 15                    # Wait 15 evaluations without improvement
    min_delta: 0.001               # Minimum improvement threshold (0.1% WER)
    restore_best_weights: true     # Restore best model when stopping
    metric: "wer"                  # Monitor Word Error Rate
```

**Features:**
- **Metric Monitoring**: Tracks WER, CER, or custom evaluation metrics
- **Patience Control**: Configurable number of evaluations to wait without improvement
- **Minimum Delta**: Prevents stopping on tiny fluctuations
- **Best Model Restoration**: Automatically loads the best performing checkpoint
- **Memory of Best Performance**: Keeps track of best validation scores

**Example Training Log:**
```
Epoch 45 - WER: 0.234, CER: 0.156 (Best WER: 0.231 at epoch 42)
Epoch 46 - WER: 0.238, CER: 0.158 (Patience: 4/15)
Epoch 47 - WER: 0.241, CER: 0.161 (Patience: 5/15)
...
Epoch 57 - WER: 0.247, CER: 0.165 (Patience: 15/15)
Early stopping triggered at epoch 57
Best WER: 0.231 at epoch 42
Restoring best model weights...
```

### Training Optimization Tips

**For Small Datasets (like VIVOS ~15 hours):**
```yaml
training:
  num_train_epochs: 200          # High limit
  early_stopping:
    patience: 15                 # Higher patience for small datasets
    min_delta: 0.001            # Sensitive to small improvements

data:
  specaugment:
    enabled: true               # Essential for small datasets
  bpe_dropout:
    enabled: true               # Helps with generalization
    rate: 0.1                   # Conservative rate
```

**For Large Datasets (100+ hours):**
```yaml
training:
  num_train_epochs: 50           # Lower limit
  early_stopping:
    patience: 5                  # Lower patience for large datasets
    min_delta: 0.005            # Less sensitive to fluctuations

data:
  specaugment:
    enabled: true
    freq_mask_param: 40          # More aggressive masking
    time_mask_param: 50
  bpe_dropout:
    rate: 0.15                   # Higher dropout rate
```

## Architecture Benefits

### Standard PyTorch Pattern Implementation

This project follows standard PyTorch Audio patterns:

| Component | Standard Pattern | Our Implementation | Status |
|-----------|------------------|-------------------|---------|
| **Dataset Classes** | Single dataset class | Single `VietnameseASR` | ✅ Clean Architecture |
| **Dataset Returns** | Tuples `(features, labels)` | `(mel_spectrogram, text)` | ✅ Standard Interface |
| **Tokenization** | In collate function | In `whisper_collate_fn` | ✅ Standard Pattern |
| **Training Interface** | `DataLoader` → trainer | `DataLoader` → `WhisperTrainer` | ✅ PyTorch Standard |
| **Evaluation** | Direct dataset iteration | Direct `VietnameseASR` iteration | ✅ Standard Pattern |

**Key Benefits:**
- 🧹 **No Confusion**: Single, clear dataset class (no dual Dataset confusion)
- 📚 **Standard Pattern**: Follows PyTorch conventions - any PyTorch developer will understand
- 🔧 **Maintainable**: Clean separation: raw data in Dataset, tokenization in collate function
- 🚀 **Performance**: Standard PyTorch patterns, no wrapper overhead

### Native vs HuggingFace Comparison

| Aspect | Native Whisper | HuggingFace Implementation |
|--------|----------------|---------------------------|
| **Dependencies** | 3 core libraries | 15+ libraries |
| **Memory Usage** | Lower (no conversion overhead) | Higher (multiple abstractions) |
| **Training Speed** | Faster (direct access) | Slower (wrapper overhead) |
| **Code Complexity** | Simpler (direct API) | Complex (multiple abstractions) |
| **Paper Compliance** | Exact implementation | Approximation through wrappers |
| **Model Loading** | `whisper.load_model()` | Multiple HF components |
| **Feature Extraction** | `whisper.log_mel_spectrogram()` | HF feature extractor |
| **Tokenization** | `whisper.tokenizer` | HF tokenizer |
| **Training** | Pure PyTorch | HF Seq2SeqTrainer |

### Memory Optimizations

1. **Direct Audio Processing**: `whisper.load_audio()` → `whisper.pad_or_trim()` → `whisper.log_mel_spectrogram()`
2. **Native DataLoader**: Custom batching
3. **Pickle Serialization**: Simple Python data structures
4. **No Conversion Overhead**: Direct tensor operations without format conversions

## Advanced Usage

### Standard PyTorch Training Loop

The implementation follows standard PyTorch patterns:

```python
# Load Whisper model
model = WhisperModel("small")

# Create datasets (standard pattern: single class, tuple interface)
train_dataset = VietnameseASR(dataset="vivos", split="train", root="data")
eval_dataset = VietnameseASR(dataset="vivos", split="test", root="data")

# Create DataLoaders (standard pattern: collate handles tokenization)
train_dataloader = torch.utils.data.DataLoader(
    train_dataset, batch_size=4, shuffle=True, collate_fn=whisper_collate_fn
)
eval_dataloader = torch.utils.data.DataLoader(
    eval_dataset, batch_size=4, shuffle=False, collate_fn=whisper_collate_fn
)

# Train with standard trainer (standard pattern: accepts DataLoaders)
trainer = WhisperTrainer(model, config, output_dir)
results = trainer.train(train_dataloader, eval_dataloader)
```

### Model Access

```python
# Access to Whisper components
encoder_output = model.encoder(input_features)
decoder_output = model.decoder(labels, encoder_output)
tokens = model.generate(input_features, max_length=448)
```

### Evaluation

```python
# WER calculation with Whisper tokenizer
predictions = model.tokenizer.batch_decode(generated_tokens)
references = model.tokenizer.batch_decode(label_tokens)
wer = compute_wer(predictions, references)
```

## Hardware Requirements

### Minimum Requirements
- Python 3.8+
- 8GB RAM  
- 4GB GPU memory (for Whisper-tiny)

### Recommended Requirements
- Python 3.9+
- 16GB RAM
- 8GB+ GPU memory (for Whisper-base/small)
- CUDA-compatible GPU

## Troubleshooting

### Common Issues

**Import Errors:**
```bash
# Install Whisper dependencies
pip install openai-whisper torch librosa datasets jiwer
```

**Memory Issues:**
- Reduce `per_device_train_batch_size` in config
- Use smaller model size (`tiny` instead of `small`)
- Increase `gradient_accumulation_steps` to maintain effective batch size

**Model Loading:**
```python
# Correct: Whisper model wrapper
model = WhisperModel("small")
```

## Development

### Code Quality

```bash
# Format code
black src/ scripts/

# Lint code  
flake8 src/ scripts/

# Run tests
pytest tests/
```

### Testing Implementation

```bash
# Test model loading
python -c "from src.models.whisper_model import WhisperModel; m = WhisperModel('tiny')"

# Test VietnameseASR dataset (quick smoke test)
python - <<'PY'
from src.data.dataset import VietnameseASR
ds = VietnameseASR(dataset="vivos", split="train", root="data/raw")
print("OK: ", len(ds), "samples")
mel, text = ds[0]
print(mel.shape, text[:60])
PY

# Test training setup (validates config, data, model without training)
python3 scripts/train.py --dry-run
```

## Documentation

This comprehensive README contains all project documentation, including:
- **Quick Start Guide** - Setup, download, training, evaluation
- **Configuration Reference** - All YAML settings explained
- **Advanced Features** - LR scheduling, early stopping, convergence detection
- **Performance Optimizations** - Memory management, gradient accumulation
- **Visualization & Metrics** - Automatic plot generation
- **Multi-Dataset Support** - Union training across datasets
- **Paper Compliance** - Whisper paper specifications
- **Troubleshooting** - Common issues and solutions

## Advanced Usage

### Standard PyTorch Training Pattern

```python
from src.models.whisper_model import WhisperModel
from src.models.trainer import WhisperTrainer
from src.data.dataset import VietnameseASR, create_native_dataloader
from src.config.config_loader import ConfigLoader

# Load configuration
config = ConfigLoader("configs/config.yaml")

# Load Whisper model
model = WhisperModel("small")

# Create datasets (standard PyTorch pattern)
train_dataset = VietnameseASR(dataset="vivos", split="train", root="data/raw")
eval_dataset = VietnameseASR(dataset="vivos", split="test", root="data/raw")

# Create DataLoaders
train_dataloader = create_native_dataloader(
    train_dataset, batch_size=4, shuffle=True
)
eval_dataloader = create_native_dataloader(
    eval_dataset, batch_size=4, shuffle=False
)

# Train
trainer = WhisperTrainer(model, config, output_dir)
results = trainer.train(train_dataloader, eval_dataloader)
```

### Model Access

```python
# Access Whisper components
model = WhisperModel("small")

# Encoder output
encoder_output = model.encoder(input_features)

# Decoder output
decoder_output = model.decoder(labels, encoder_output)

# Generate tokens
tokens = model.generate(input_features, max_length=448)

# Transcribe audio
text = model.transcribe("audio.wav")
```

### Custom Training Loop

```python
# Setup
model = WhisperModel("small")
trainer = WhisperTrainer(model, config, output_dir)

# Train for specific epochs
results = trainer.train(train_loader, eval_loader, num_epochs=10)

# Resume from checkpoint
trainer.load_checkpoint(checkpoint_path)
results = trainer.train(train_loader, eval_loader, num_epochs=5)

# Continue from best model
trainer.load_best_model_for_continued_training(model_dir)
results = trainer.train(train_loader, eval_loader, num_epochs=10)
```

## Hardware Requirements

### Minimum Requirements
- Python 3.8+
- 8GB RAM
- 4GB GPU memory (for Whisper-tiny)
- CUDA-compatible GPU (optional, CPU supported)

### Recommended Requirements
- Python 3.9+
- 16GB RAM
- 8GB+ GPU memory (for Whisper-small)
- NVIDIA GPU with CUDA support

### Model Size vs Memory

| Model | Parameters | GPU Memory (Training) | GPU Memory (Inference) |
|-------|-----------|----------------------|------------------------|
| tiny  | 39M       | 4-6 GB              | 1-2 GB                |
| base  | 74M       | 6-8 GB              | 2-3 GB                |
| small | 244M      | 8-12 GB             | 3-4 GB                |
| medium| 769M      | 12-20 GB            | 5-6 GB                |
| large | 1550M     | 20-40 GB            | 10-12 GB              |

## Troubleshooting

### Common Issues

**GPU Out of Memory:**
```yaml
# Solution 1: Reduce batch size
per_device_train_batch_size: 2

# Solution 2: Use gradient accumulation
per_device_train_batch_size: 2
gradient_accumulation_steps: 2

# Solution 3: Use smaller model
model:
  name: "tiny"  # or "base" instead of "small"
```

**Import Errors:**
```bash
# Ensure all dependencies are installed
pip install -r requirements.txt

# Or install core dependencies manually
pip install openai-whisper torch torchaudio librosa datasets jiwer
```

**Dataset Download Issues:**
```bash
# Verify Kaggle credentials
cat ~/.kaggle/kaggle.json

# Download specific dataset with force flag
python3 scripts/download_data.py --dataset vivos --force

# Try downloading to a different directory
python3 scripts/download_data.py --dataset vivos --data-dir /tmp/whisper-data

# Download all datasets
python3 scripts/download_data.py --dataset all
```

**Training Not Starting:**
```bash
# Check dataset exists
ls data/raw/vivos/

# Verify setup with dry run (tests config, data loading, model initialization)
python3 scripts/train.py --dry-run

# Check GPU availability
python -c "import torch; print(torch.cuda.is_available())"

# Train without evaluation if test set is missing
python3 scripts/train.py --no-eval

# Use custom config file
python3 scripts/train.py --config configs/config.yaml
```

**Slow Training:**
- Ensure `gradient_accumulation_steps: 1` in config (unless you need it for memory)
- Verify GPU is being used: check logs for "cuda" device
- Reduce `num_workers` in DataLoader if CPU is bottleneck
- Consider using smaller model or fewer training epochs

### Performance Tips

1. **Fastest Training**: Keep `gradient_accumulation_steps: 1`
2. **Memory Limited**: Increase `gradient_accumulation_steps` instead of reducing batch size
3. **Small Dataset**: Use early stopping to prevent overfitting
4. **Large Dataset**: Use dynamic patience and convergence detection

## Paper Compliance

This implementation strictly follows **"Robust Speech Recognition via Large-Scale Weak Supervision"** (Radford et al., 2022)
- Paper: arXiv:2212.04356v1
- GitHub: https://github.com/openai/whisper

```bash
  # Model size configurations - Paper Table 19: model-specific learning rates
  sizes:
    tiny:
      model_name: "openai/whisper-tiny"
      learning_rate: 1.5e-3  # Paper Table 19
      min_memory_gb: 4
      max_memory_gb: 8
    base:
      model_name: "openai/whisper-base"
      learning_rate: 1.0e-3  # Paper Table 19
      min_memory_gb: 6
      max_memory_gb: 10
    small:
      model_name: "openai/whisper-small"
      learning_rate: 1.86e-5 # 5.23e-05  # native (5.0e-4  # Paper Table 19)
      min_memory_gb: 8 
      max_memory_gb: 12
    medium:
      model_name: "openai/whisper-medium"
      learning_rate: 2.5e-4  # Paper Table 19
      min_memory_gb: 12
      max_memory_gb: 20
    large:
      model_name: "openai/whisper-large"
      learning_rate: 1.75e-4  # Paper Table 19
      min_memory_gb: 20
      max_memory_gb: 40
```
### Implemented Specifications

| Specification | Paper Reference | Implementation |
|--------------|----------------|----------------|
| **Audio Segments** | Section 2.1 | 30-second chunks with `whisper.pad_or_trim()` |
| **Feature Extraction** | Section 2.1 | 80-channel log-mel spectrograms |
| **Multitask Format** | Section 2.3 | Task/language/timestamp tokens |
| **Text Normalization** | Section 2.3 | Minimal standardization (whitespace only) |
| **Learning Rates** | Table 19 | Model-specific LRs (5e-4 for small) |
| **Optimizer** | Appendix F | AdamW with weight decay 0.1 |
| **Gradient Clipping** | Appendix F | Max gradient norm 1.0 |
| **SpecAugment** | Whisper Large V2 | Frequency & time masking |
| **BPE Dropout** | Whisper Large V2 | Subword regularization (0.1 rate) |

### Key Compliance Features

✅ **Native Whisper API**: Direct use of OpenAI Whisper (no approximations)  
✅ **Standard Audio Processing**: `whisper.load_audio()` → `whisper.log_mel_spectrogram()`  
✅ **Paper Hyperparameters**: Exact optimizer settings from Appendix F  
✅ **Model-Specific Learning Rates**: Following Table 19 specifications  
✅ **Minimal Text Processing**: No aggressive normalization (preserves naturalness)  
✅ **30-Second Segments**: Standard Whisper audio chunk size  
✅ **SpecAugment & BPE Dropout**: Data augmentation from Large V2 training

## Development

## Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is licensed under the **GNU Lesser General Public License v2.1 (LGPL-2.1)**.

## Acknowledgments

- **OpenAI** for the Whisper model and research paper
- **VIVOS** dataset creators for Vietnamese speech data
- **FPT AI** team for the Open Speech Dataset (FOSD)
- **PyTorch** community for the excellent framework
- **Open-source community** for various tools and libraries

## Citation

If you use this project, please cite the original Whisper paper:

```bibtex
@article{radford2022whisper,
  title={Whisper Vietnamese - Speech-to-Text Fine-tuning},
  author={Hung Huynh Ngoc},
  journal={https://arxiv.org/pdf/2212.04356},
  year={2022}
}
```

## Contact & Support

For issues, questions, or contributions:
- Open an issue on GitHub
- Check existing documentation in this README
- Review the code comments in `src/` modules

---

**Last Updated**: November 2025  
**Version**: 2.0  
**Status**: Under Construction