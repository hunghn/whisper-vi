#!/usr/bin/env python3
"""Plot training metrics from saved JSON files.

This script can be used to regenerate plots from training_metrics.json files
without needing to retrain the model.

Usage:
    python scripts/plot_metrics.py --metrics-file outputs/models/run_123/training_metrics.json
    python scripts/plot_metrics.py --output-dir outputs/models/run_123
    python scripts/plot_metrics.py --metrics-file metrics.json --output-dir plots/
"""

import argparse
import logging
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from utils.visualization import plot_training_metrics, MetricsTracker, MetricsVisualizer

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def find_metrics_file(directory: Path) -> Path:
    """Find training_metrics.json in a directory.

    Args:
        directory: Directory to search

    Returns:
        Path to metrics file

    Raises:
        FileNotFoundError: If metrics file not found
    """
    metrics_file = directory / "training_metrics.json"
    if metrics_file.exists():
        return metrics_file

    # Search in subdirectories
    for subdir in directory.iterdir():
        if subdir.is_dir():
            potential_file = subdir / "training_metrics.json"
            if potential_file.exists():
                return potential_file

    raise FileNotFoundError(f"No training_metrics.json found in {directory}")


def main():
    parser = argparse.ArgumentParser(
        description='Plot training metrics from JSON file',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Plot from specific metrics file
  python scripts/plot_metrics.py --metrics-file outputs/models/run_123/training_metrics.json

  # Auto-find metrics file in directory
  python scripts/plot_metrics.py --output-dir outputs/models/run_123

  # Save plots to different directory
  python scripts/plot_metrics.py --metrics-file metrics.json --output-dir plots/

  # List recent training runs
  python scripts/plot_metrics.py --list-runs
        """
    )

    parser.add_argument(
        '--metrics-file',
        type=Path,
        help='Path to training_metrics.json file'
    )

    parser.add_argument(
        '--output-dir',
        type=Path,
        help='Output directory (will auto-find metrics file if not specified)'
    )

    parser.add_argument(
        '--list-runs',
        action='store_true',
        help='List recent training runs with metrics files'
    )

    parser.add_argument(
        '--no-grid',
        action='store_true',
        help='Disable grid in plots'
    )

    args = parser.parse_args()

    # List runs mode
    if args.list_runs:
        logger.info("Searching for training runs with metrics...")
        models_dir = Path("outputs/models")
        if not models_dir.exists():
            logger.error(f"Models directory not found: {models_dir}")
            return 1

        runs = []
        for run_dir in models_dir.iterdir():
            if run_dir.is_dir():
                metrics_file = run_dir / "training_metrics.json"
                if metrics_file.exists():
                    runs.append((run_dir.name, metrics_file))

        if not runs:
            logger.info("No training runs with metrics found")
            return 0

        print("\n" + "=" * 80)
        print(f"Found {len(runs)} training run(s) with metrics:")
        print("=" * 80)
        for i, (run_name, metrics_file) in enumerate(sorted(runs), 1):
            print(f"{i}. {run_name}")
            print(f"   Metrics: {metrics_file}")
        print("=" * 80 + "\n")

        print("To plot a run, use:")
        print(f"  python scripts/plot_metrics.py --output-dir outputs/models/{runs[0][0]}")
        return 0

    # Determine metrics file and output directory
    metrics_file = args.metrics_file
    output_dir = args.output_dir

    if not metrics_file and not output_dir:
        logger.error("Please specify either --metrics-file or --output-dir")
        parser.print_help()
        return 1

    # If output_dir specified but no metrics_file, try to find it
    if output_dir and not metrics_file:
        try:
            metrics_file = find_metrics_file(output_dir)
            logger.info(f"Found metrics file: {metrics_file}")
        except FileNotFoundError as e:
            logger.error(str(e))
            return 1

    # If metrics_file specified but no output_dir, use same directory
    if metrics_file and not output_dir:
        output_dir = metrics_file.parent

    # Validate metrics file exists
    if not metrics_file.exists():
        logger.error(f"Metrics file not found: {metrics_file}")
        return 1

    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    # Plot metrics
    logger.info("=" * 80)
    logger.info("Plotting Training Metrics")
    logger.info("=" * 80)
    logger.info(f"Metrics file: {metrics_file}")
    logger.info(f"Output directory: {output_dir}")
    logger.info("")

    try:
        # Load metrics
        import json
        with open(metrics_file, 'r') as f:
            data = json.load(f)

        metrics = data['metrics']
        best_metrics = data['best']

        # Print summary
        logger.info("Training Summary:")
        logger.info(f"  Total Epochs: {len(metrics['epochs'])}")
        logger.info(f"  Total Steps: {len(metrics['train_loss'])}")
        logger.info(f"  Best WER: {best_metrics['best_wer']:.4f} (Epoch {best_metrics['best_wer_epoch']})")
        logger.info(f"  Best CER: {best_metrics['best_cer']:.4f} (Epoch {best_metrics['best_cer_epoch']})")
        logger.info("")

        # Create visualizations
        logger.info("Generating plots...")
        visualizer = MetricsVisualizer(metrics, best_metrics)
        plot_file = visualizer.plot_all_metrics(output_dir, show_grid=not args.no_grid)
        summary_file = visualizer.generate_summary_report(output_dir)

        logger.info("")
        logger.info("=" * 80)
        logger.info("✅ Success! Plots generated:")
        logger.info("=" * 80)
        logger.info(f"📊 Main plot: {plot_file}")
        logger.info(f"📄 Summary report: {summary_file}")
        logger.info(f"📁 All plots: {output_dir}")
        logger.info("=" * 80)

        # List generated files
        plot_files = list(output_dir.glob("metrics_*.png"))
        if plot_files:
            logger.info("\nIndividual plots generated:")
            for pf in sorted(plot_files):
                logger.info(f"  - {pf.name}")

        return 0

    except Exception as e:
        logger.error(f"Failed to plot metrics: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
