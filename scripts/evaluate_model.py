#!/usr/bin/env python3
"""Script to evaluate trained Whisper model with VietnameseASR."""

import argparse
import logging
from pathlib import Path
import sys
import json
from typing import List, Dict, Any

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

import whisper
from jiwer import wer as _jiwer_wer  # keep local alias if needed
from tqdm import tqdm
from config.config_loader import ConfigLoader
from models.whisper_model import WhisperModel
from data.dataset import VietnameseASR
from data.preprocessing import VietnameseTextNormalizer
from utils.evaluation import normalize_for_metrics, compute_wer_cer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def evaluate_model(model: WhisperModel,
                   test_dataset: VietnameseASR, output_dir: Path,
                   max_samples: int = None,
                   model_size: str = None,
                   dataset_name: str = None
                   ) -> Dict[str, Any]:
    """Evaluate Whisper model on VietnameseASR test dataset.

    Args:
        model: WhisperModel instance
        test_dataset: VietnameseASR dataset instance
        output_dir: Directory to save evaluation results
        max_samples: Maximum number of samples to evaluate
        model_size: Model size identifier for filename
        dataset_name: Dataset name for filename

    Returns:
        Dictionary with evaluation results
    """
    predictions = []
    references = []
    failed_samples = 0

    # Limit samples if specified
    num_samples = min(len(test_dataset), max_samples) if max_samples else len(test_dataset)

    logger.info(f"Generating predictions for {num_samples} samples...")

    for i in tqdm(range(num_samples), desc="Evaluating"):
        try:
            # Get mel spectrogram and reference text
            mel, ref_text = test_dataset[i]

            # Convert mel to features format for transcription
            # mel is already in the right shape (80, 3000) for Whisper
            pred_text = model.transcribe_from_features(mel.unsqueeze(0))  # Add batch dimension

            if pred_text and ref_text:
                predictions.append(pred_text.strip())
                references.append(ref_text.strip())
            else:
                failed_samples += 1
                logger.warning(f"Empty prediction or reference for sample {i}")

        except Exception as e:
            failed_samples += 1
            logger.error(f"Failed to process sample {i}: {e}")
            continue

    if not predictions:
        raise ValueError("No valid predictions generated")

    # Normalize and compute metrics consistently
    try:
        config = ConfigLoader(str(Path("configs/config.yaml")))
        normalizer = VietnameseTextNormalizer()
        refs_n = normalize_for_metrics(references, config, normalizer)
        preds_n = normalize_for_metrics(predictions, config, normalizer)
        wer_score, cer_score = compute_wer_cer(refs_n, preds_n)
    except Exception:
        # Fallback: direct jiwer on raw strings
        wer_score = _jiwer_wer(references, predictions)
        cer_score = None

    logger.info(f"Processed {len(predictions)} samples successfully")
    logger.info(f"Failed samples: {failed_samples}")
    logger.info(f"WER: {wer_score * 100:.2f} %")
    if cer_score is not None:
        logger.info(f"CER: {cer_score * 100:.2f} %")

    # Create detailed results
    results = {
        'wer': float(wer_score),
        'cer': float(cer_score) if cer_score is not None else None,
        'total_samples': num_samples,
        'successful_samples': len(predictions),
        'failed_samples': failed_samples,
        'predictions': [
            {
                'reference': ref,
                'prediction': pred,
                'sample_index': i
            }
            for i, (ref, pred) in enumerate(zip(references, predictions))
        ]
    }

    # Save results to file
    filename = "evaluation_results.json"
    if model_size and dataset_name:
        filename = f"{model_size}_{dataset_name}_evaluation_results.json"
    results_file = output_dir / filename
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    logger.info(f"Results saved to {results_file}")
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate Whisper Vietnamese model")

    parser.add_argument(
        "--model-path",
        type=Path,
        required=True,
        help="Path to trained model directory or file. Can be: run dir, best_model/, final_model/, checkpoint-*/ or direct file."
    )
    parser.add_argument(
        "--checkpoint-type",
        choices=["auto", "best", "final", "checkpoint"],
        default="auto",
        help="How to resolve model-path when it's a run directory: auto tries best_model then final_model; checkpoint searches latest checkpoint-*."
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/config.yaml"),
        help="Path to configuration file"
    )

    parser.add_argument(
        "--data-dir",
        type=Path,
        help="Directory containing processed data"
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/evaluation"),
        help="Directory to save evaluation results"
    )

    parser.add_argument(
        "--dataset",
        type=str,
        choices=["vivos", "fosd", "viet_bud500", "viet_vlsp", "vinai", "vlsp_ademax"],
        help="Dataset to evaluate on (overrides config file if specified)"
    )

    parser.add_argument(
        "--split",
        choices=["train", "test", "validation"],
        default="test",
        help="Dataset split to evaluate on"
    )

    parser.add_argument(
        "--max-samples",
        type=int,
        help="Maximum number of samples to evaluate (for testing)"
    )

    parser.add_argument(
        "--strict",
        action="store_true",
        help="Use strict mode when loading model weights (default: False for compatibility)"
    )

    args = parser.parse_args()

    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Load configuration
    config = ConfigLoader(str(args.config))
    config.setup_environment()
    config.create_directories()

    # Set data directory
    if args.data_dir:
        data_dir = args.data_dir
    else:
        # Use raw data directory for VietnameseASR
        data_dir = Path(config.get('data.raw_data_dir'))

    try:
        # Get dataset configuration - use command line arg if provided, otherwise config
        if args.dataset:
            dataset_name = args.dataset
            logger.info(f"Using dataset from command line: {dataset_name}")
        else:
            dataset_name = config.get('data.dataset_name', 'vivos')
            logger.info(f"Using dataset from config: {dataset_name}")

        # Create VietnameseASR dataset
        logger.info(f"Loading {dataset_name} dataset...")
        eval_dataset = VietnameseASR(
            dataset=dataset_name,
            split=args.split,
            root=str(data_dir),
            download=True
        )

        logger.info(f"Evaluating on {len(eval_dataset)} samples from {args.split} split")

        # Load Whisper model
        logger.info(f"Loading Whisper model...")
        model_size = config.get('model.name', 'small')
        model = WhisperModel(model_size=model_size)

        # Load fine-tuned weights if model path exists
        if args.model_path.exists():
            logger.info(f"Resolving weights under: {args.model_path}")
            # Resolve according to checkpoint-type preference
            resolved_path = args.model_path
            if args.checkpoint_type in ("best", "final") and resolved_path.is_dir():
                sub = "best_model" if args.checkpoint_type == "best" else "final_model"
                candidate = resolved_path / sub
                if candidate.exists():
                    resolved_path = candidate
            elif args.checkpoint_type == "checkpoint" and resolved_path.is_dir():
                # Find latest checkpoint-* dir
                ckpts = []
                for d in resolved_path.iterdir():
                    if d.is_dir() and d.name.startswith("checkpoint-") and (d / "pytorch_model.pt").exists():
                        try:
                            step = int(d.name.split('-', 1)[1])
                        except Exception:
                            step = -1
                        ckpts.append((step, d / "pytorch_model.pt"))
                if ckpts:
                    ckpts.sort(key=lambda x: x[0], reverse=True)
                    resolved_path = ckpts[0][1]
            # Load weights (auto mode handles best/final/ckpt fallback)
            model.load_weights(resolved_path, strict=args.strict)
        else:
            logger.warning(f"Model path does not exist: {args.model_path}; evaluating base model weights")

        # Evaluate model
        logger.info("Starting evaluation...")
        results = evaluate_model(
            model,
            eval_dataset,
            args.output_dir,
            max_samples=args.max_samples,
            model_size=model_size,
            dataset_name=dataset_name
        )

        # Print summary
        logger.info("=" * 50)
        logger.info("EVALUATION RESULTS")
        logger.info("=" * 50)
        logger.info(f"WER: {results['wer']:.4f}")
        logger.info(f"Total samples: {results['total_samples']}")
        logger.info("=" * 50)

        # Show some examples
        logger.info("\nExample predictions:")
        for i, item in enumerate(results['predictions'][:5]):
            logger.info(f"\nExample {i+1}:")
            logger.info(f"  Reference: {item['reference']}")
            logger.info(f"  Prediction: {item['prediction']}")
            logger.info(f"  Sample index: {item['sample_index']}")

        logger.info("✅ Evaluation completed successfully!")

    except Exception as e:
        logger.error(f"❌ Evaluation failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
