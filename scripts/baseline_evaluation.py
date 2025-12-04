#!/usr/bin/env python3
"""Baseline evaluation of native Whisper on Vietnamese datasets (pre-finetune).

This script evaluates OpenAI Whisper checkpoints directly (no finetuning)
on supported Vietnamese ASR datasets using the VietnameseASR loader. It
computes WER/CER, supports multiple model sizes and datasets, and records
results to outputs/evaluation.
"""

import whisper
import logging
import sys
from pathlib import Path
from typing import Dict, List
import jiwer
import json
from datetime import datetime

# Add src to path for imports
sys.path.append('src')

from config.config_loader import ConfigLoader
from data.dataset import VietnameseASR
from data.preprocessing import VietnameseTextNormalizer
from utils.evaluation import normalize_for_metrics, compute_wer_cer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_test_data(config: ConfigLoader, dataset: str) -> List[Dict]:
    """Load test split metadata directly from the native dataset.

    Returns a list of dicts with keys: audio_path, text, duration (seconds).
    """
    raw_root = Path(config.get('data.raw_data_dir'))
    try:
        ds = VietnameseASR(dataset=dataset, split="test", root=str(raw_root))
    except Exception as e:
        logger.error(f"Failed to initialize VietnameseASR for {dataset} test: {e}")
        return []

    items: List[Dict] = []
    # Optional: get duration via torchaudio.info if available
    try:
        import torchaudio

        def _duration_seconds(p: Path) -> float:
            try:
                info = torchaudio.info(str(p))
                if info.sample_rate and info.num_frames:
                    return info.num_frames / float(info.sample_rate)
            except Exception:
                pass
            return 0.0
    except Exception:
        def _duration_seconds(p: Path) -> float:
            return 0.0

    for i in range(len(ds)):
        md = ds.get_metadata(i)
        items.append({
            "audio_path": str(md["audio_path"]),
            "text": md["transcript"],
            "duration": _duration_seconds(md["audio_path"]) if md.get("audio_path") else 0.0,
        })

    return items


def evaluate_native_whisper(model_size: str = "small",
                            dataset: str = "vivos",
                            max_samples: int = 50,
                            normalizer: VietnameseTextNormalizer | None = None,
                            cfg: ConfigLoader | None = None) -> Dict:
    """Evaluate native Whisper model on a test split for a dataset."""
    logger.info(f"🎯 Evaluating native Whisper {model_size} on {dataset.upper()} (baseline)")

    # Load native Whisper model
    logger.info(f"Loading native Whisper {model_size} model...")
    model = whisper.load_model(model_size)

    # Load config and test data
    config = cfg or ConfigLoader('configs/config.yaml')
    test_data = load_test_data(config, dataset)
    total_available = len(test_data)

    if not test_data:
        logger.error("No test data found")
        return {}

    # Limit samples for quick evaluation
    # Interpret non-positive max_samples as "use all available"
    if max_samples is not None and max_samples > 0 and len(test_data) > max_samples:
        test_data = test_data[:max_samples]
        logger.info(f"Limiting evaluation to {max_samples} samples (of {total_available} available)")

    # Prepare normalizer (applied after loop for consistency)
    vn_norm = normalizer or VietnameseTextNormalizer()

    attempted = len(test_data)
    logger.info(f"Evaluating {attempted} samples (available: {total_available})...")

    predictions = []  # raw predictions; normalized later
    references = []   # raw references; normalized later
    total_duration = 0

    skipped_missing = 0
    decode_errors = 0

    for i, sample in enumerate(test_data):
        try:
            # Get audio path and reference text
            audio_path = sample['audio_path']
            reference_text = sample['text']
            duration = sample.get('duration', 0)

            if not Path(audio_path).exists():
                skipped_missing += 1
                logger.warning(f"Audio file not found: {audio_path}")
                continue

            # Transcribe with native Whisper
            result = model.transcribe(
                audio_path,
                language="vi",
                task="transcribe",
                verbose=False
            )

            predicted_text = result["text"].strip()

            # Collect raw texts; normalize after the loop using shared helper
            predictions.append(predicted_text)
            references.append(reference_text)
            total_duration += duration

            if (i + 1) % 10 == 0:
                logger.info(f"Processed {i+1}/{len(test_data)} samples")
                logger.info(f"Sample - Ref: '{reference_text[:50]}...'")
                logger.info(f"Sample - Pred: '{predicted_text[:50]}...'")

        except Exception as e:
            decode_errors += 1
            logger.error(f"Error processing sample {i}: {e}")
            continue

    if not predictions:
        logger.error("No successful predictions")
        return {}

    # Normalize then compute metrics using shared helpers
    try:
        refs_n = normalize_for_metrics(references, config, vn_norm)
        preds_n = normalize_for_metrics(predictions, config, vn_norm)
        wer, cer = compute_wer_cer(refs_n, preds_n)
    except Exception as e:
        logger.error(f"Error computing metrics: {e}")
        try:
            wer = jiwer.wer(references, predictions)
            cer = jiwer.cer(references, predictions)
        except Exception:
            wer = float('inf')
            cer = float('inf')

    results = {
        'dataset': dataset,
        'model_size': model_size,
        'total_available': total_available,
        'attempted_samples': attempted,
        'samples_evaluated': len(predictions),
        'skipped_missing_files': skipped_missing,
        'decode_errors': decode_errors,
        'total_duration_hours': total_duration / 3600,
        'wer': wer,
        'cer': cer,
        'wer_percentage': wer * 100,
        'cer_percentage': cer * 100
    }

    # Log results
    logger.info("🎯 BASELINE EVALUATION RESULTS:")
    logger.info(f"Model: Whisper {model_size} (native, no fine-tuning)")
    logger.info(f"Dataset: {dataset.upper()} test set")
    logger.info(f"Available: {total_available} | Attempted: {attempted} | Successful: {len(predictions)} | Missing: {skipped_missing} | Errors: {decode_errors}")
    logger.info(f"Total duration: {total_duration/3600:.2f} hours")
    logger.info(f"WER: {wer:.4f} ({wer*100:.2f}%)")
    logger.info(f"CER: {cer:.4f} ({cer*100:.2f}%)")

    if wer > 1.0:
        logger.warning(f"⚠️ HIGH WER: {wer:.2f} - Model struggles significantly with Vietnamese")
    elif wer > 0.5:
        logger.info(f"📊 MODERATE WER: {wer:.2f} - Room for improvement with fine-tuning")
    else:
        logger.info(f"✅ GOOD WER: {wer:.2f} - Model has decent Vietnamese capability")

    # Save results
    out_dir = Path("outputs/evaluation")
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"baseline_{dataset}_{model_size}_{ts}.json"
    try:
        with open(out_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        logger.info(f"📝 Saved baseline results to {out_path}")
    except Exception as e:
        logger.error(f"Failed to save results: {e}")

    return results


def compare_model_sizes(dataset: str = "vivos", max_samples: int = 30):
    """Compare baseline performance across different model sizes."""
    model_sizes = ["tiny", "base", "small"]
    results = []

    for size in model_sizes:
        logger.info(f"\n{'='*50}")
        logger.info(f"Evaluating {size} model on {dataset}...")
        logger.info(f"{'='*50}")

        result = evaluate_native_whisper(size, dataset=dataset, max_samples=max_samples)  # Quick evaluation
        if result:
            results.append(result)

    # Summary comparison
    logger.info(f"\n{'='*60}")
    logger.info("📊 BASELINE COMPARISON SUMMARY")
    logger.info(f"{'='*60}")
    logger.info(f"{'Model':<10} {'WER':<10} {'CER':<10} {'WER %':<10}")
    logger.info(f"{'-'*40}")

    for result in results:
        logger.info(f"{result['model_size']:<10} {result['wer']:<10.3f} {result['cer']:<10.3f} {result['wer_percentage']:<10.1f}")

    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate native Whisper baseline on Vietnamese datasets")
    parser.add_argument(
        "--dataset",
        default="vivos",
        choices=["vivos", "fosd", "vinai", "viet_bud500", "viet_vlsp", "vlsp_ademax"],
        help="Dataset to evaluate"
    )
    parser.add_argument(
        "--model",
        default="small",
        choices=["tiny", "base", "small", "medium", "large"],
        help="Whisper model size"
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=50,
        help="Maximum samples to evaluate (for quick testing)"
    )
    parser.add_argument(
        "--compare-all",
        action="store_true",
        help="Compare all available model sizes"
    )

    args = parser.parse_args()

    if args.compare_all:
        compare_model_sizes(dataset=args.dataset, max_samples=args.max_samples)
    else:
        evaluate_native_whisper(args.model, dataset=args.dataset, max_samples=args.max_samples)