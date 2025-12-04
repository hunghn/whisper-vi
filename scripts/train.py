#!/usr/bin/env python3
"""Main training script for Whisper Vietnamese fine-tuning with VietnameseASR."""

import argparse
import logging
import torch
from pathlib import Path
import sys
from datetime import datetime

# Add project root and src to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src"))

from data.dataset import VietnameseASR, whisper_collate_fn, create_whisper_collate_fn
from torch.utils.data import ConcatDataset
from models.trainer import WhisperTrainer
from models.whisper_model import WhisperModel
from config.config_loader import ConfigLoader
from utils.hardware import select_optimal_whisper_model


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Train Whisper model for Vietnamese")

    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/config.yaml"),
        help="Path to configuration file"
    )

    parser.add_argument(
        "--model-name",
        type=str,
        help="Whisper model name (overrides config)"
    )

    parser.add_argument(
        "--data-dir",
        type=Path,
        help="Directory containing processed data (overrides config)"
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Output directory for model and logs (overrides config)"
    )

    parser.add_argument(
        "--resume-from-checkpoint",
        type=str,
        help="Path to checkpoint to resume from"
    )

    parser.add_argument(
        "--load-best-model",
        type=str,
        help="Path to model directory containing best_model/ to continue training from"
    )

    parser.add_argument(
        "--no-eval",
        action="store_true",
        help="Skip evaluation during training"
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Setup everything but don't start training"
    )

    parser.add_argument(
        "--force-reprocess",
        action="store_true",
        help="Force reprocessing of datasets even if cached versions exist"
    )

    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable dataset caching"
    )

    parser.add_argument(
        "--no-checkpoints",
        action="store_true",
        help="Disable checkpoint saving to avoid disk issues"
    )

    args = parser.parse_args()

    # Load configuration
    logger.info(f"Loading configuration from {args.config}")
    config = ConfigLoader(str(args.config))
    
    # Setup environment variables and directories
    config.setup_environment()
    config.create_directories()

    # Override with command line arguments
    if args.data_dir:
        data_dir = args.data_dir
    else:
        # Use raw data directory for VietnameseASR
        data_dir = Path(config.get('data.raw_data_dir'))
    
    # Disable checkpointing if requested
    if args.no_checkpoints:
        config.set('training.save_steps', 0)
        logger.info("🚫 Checkpoint saving disabled")

    # Determine model size with hardware optimization
    if args.model_name:
        # Extract model size from full model name (e.g., "openai/whisper-base" -> "base")
        if "/" in args.model_name:
            model_size = args.model_name.split("/")[-1].replace("whisper-", "")
        else:
            model_size = args.model_name
    else:
        # Get model size from config or auto-select based on hardware
        config_model = config.get('model.name')
        if config_model == "auto":
            model_sizes_config = config.get('model.sizes', {})
            model_size = select_optimal_whisper_model(model_sizes_config)
        else:
            model_size = config_model

    # Setup output directory
    if args.output_dir:
        output_dir = args.output_dir
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = Path(config.get('output.models_dir')) / f"{model_size}_whisper_vietnamese_{timestamp}"

    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"🤖 Using model size: {model_size}")
    logger.info(f"📁 Output directory: {output_dir}")
    logger.info(f"📊 Data directory: {data_dir}")

    try:
        # Get dataset configuration (can be single or union: vivos+fosd, [vivos,fosd], all)
        raw_dataset_spec = config.get('data.dataset_name', 'vivos')
        logger.info(f"📚 Dataset specification: {raw_dataset_spec}")

        def _parse_union(spec):
            if isinstance(spec, (list, tuple)):
                return [str(s).lower() for s in spec]
            if isinstance(spec, str):
                if spec.lower() == 'all':
                    return VietnameseASR.SUPPORTED_DATASETS
                parts = [p for p in spec.replace('+', ',').split(',') if p.strip()]
                return [p.lower() for p in parts]
            return [str(spec).lower()]

        dataset_names = _parse_union(raw_dataset_spec)
        invalid = [d for d in dataset_names if d not in VietnameseASR.SUPPORTED_DATASETS]
        if invalid:
            raise ValueError(f"Invalid dataset names {invalid}. Supported: {VietnameseASR.SUPPORTED_DATASETS}")

        # Build individual datasets
        train_datasets = []
        eval_datasets = []
        for name in dataset_names:
            logger.info(f"🔍 Loading dataset '{name}' (train/test)...")
            train_ds = VietnameseASR(
                dataset=name,
                split="train",
                root=str(data_dir),
                download=True
            )
            train_datasets.append(train_ds)
            if not args.no_eval:
                eval_ds = VietnameseASR(
                    dataset=name,
                    split="test",
                    root=str(data_dir),
                    download=True
                )
                eval_datasets.append(eval_ds)
            logger.info(f"  ✔ {name} train samples: {len(train_ds)}")
            if eval_datasets:
                logger.info(f"  ✔ {name} test samples: {len(eval_datasets[-1])}")

        # Concat when multiple datasets
        if len(train_datasets) == 1:
            train_dataset = train_datasets[0]
            eval_dataset = None if args.no_eval else (eval_datasets[0] if eval_datasets else None)
            logger.info(f"✅ Using single dataset '{dataset_names[0]}'")
        else:
            train_dataset = ConcatDataset(train_datasets)
            eval_dataset = None if args.no_eval else (ConcatDataset(eval_datasets) if eval_datasets else None)
            total_train = sum(len(d) for d in train_datasets)
            total_eval = sum(len(d) for d in eval_datasets) if eval_datasets else 0
            detail_train = ', '.join(f"{n}:{len(d)}" for n, d in zip(dataset_names, train_datasets))
            logger.info(f"🧪 UNION training set size: {total_train} ({detail_train})")
            if eval_dataset:
                detail_eval = ', '.join(f"{n}:{len(d)}" for n, d in zip(dataset_names, eval_datasets))
                logger.info(f"🧪 UNION eval set size: {total_eval} ({detail_eval})")

        # Create DataLoaders
        logger.info("🔄 Creating DataLoaders...")
        batch_size = config.get('training.per_device_train_batch_size', 4)
        num_workers = config.get('training.dataloader_num_workers', 2)

        # Fix CUDA multiprocessing issue - use 0 workers when CUDA is available
        if torch.cuda.is_available() and num_workers > 0:
            logger.warning("🔧 Setting num_workers=0 to avoid CUDA multiprocessing issues")
            num_workers = 0

        # Don't use pin_memory with CUDA tensors - only for CPU tensors going to GPU
        use_pin_memory = torch.cuda.is_available() and num_workers > 0

        train_dataloader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=whisper_collate_fn,
            num_workers=num_workers,
            pin_memory=use_pin_memory
        )

        eval_dataloader = None
        if eval_dataset:
            # Use test/eval collate with no SpecAugment or BPE dropout
            eval_collate = create_whisper_collate_fn(split='test')
            eval_dataloader = torch.utils.data.DataLoader(
                eval_dataset,
                batch_size=batch_size,
                shuffle=False,
                collate_fn=eval_collate,
                num_workers=num_workers,
                pin_memory=use_pin_memory
            )

        # Load Whisper model
        logger.info("🔄 Loading Whisper model...")
        model = WhisperModel(model_size=model_size)

        logger.info("✅ Dataset and model ready for training")

        if args.dry_run:
            logger.info("🏁 Dry run completed - setup successful!")
            return

        # Initialize trainer
        logger.info("🚀 Initializing trainer...")
        trainer = WhisperTrainer(model, config, output_dir)

        # Resume from checkpoint if specified
        if args.resume_from_checkpoint:
            checkpoint_path = Path(args.resume_from_checkpoint)
            if checkpoint_path.exists():
                logger.info(f"🔄 Resuming training from checkpoint: {checkpoint_path}")
                trainer.load_checkpoint(checkpoint_path)
            else:
                logger.error(f"❌ Checkpoint not found: {checkpoint_path}")
                sys.exit(1)

        # Load best model for continued training if specified
        elif args.load_best_model:
            model_dir = Path(args.load_best_model)
            if model_dir.exists():
                logger.info(f"🏆 Loading best model for continued training: {model_dir}")
                trainer.load_best_model_for_continued_training(model_dir)
            else:
                logger.error(f"❌ Model directory not found: {model_dir}")
                sys.exit(1)

        # Start training
        logger.info("🚀 Starting training...")
        train_result = trainer.train(
            train_dataloader=train_dataloader,
            eval_dataloader=eval_dataloader,
            num_epochs=config.get('training.num_train_epochs')
        )

        # Final model is already saved by the trainer during training
        final_model_path = output_dir / "final_model"
        logger.info(f"💾 Model saved to: {final_model_path}")

        # Save training results
        results_file = output_dir / "training_results.json"
        import json
        with open(results_file, 'w') as f:
            json.dump(train_result, f, indent=2)

        logger.info(f"📊 Training results saved to: {results_file}")

        logger.info("✅ Training completed successfully!")
        logger.info(f"📁 Model saved to: {final_model_path}")

    except Exception as e:
        logger.error(f"❌ Training failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
