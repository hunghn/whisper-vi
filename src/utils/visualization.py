"""Training metrics visualization utilities."""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for server environments

logger = logging.getLogger(__name__)


class MetricsTracker:
    """Track training metrics throughout training."""

    def __init__(self, output_dir: Path):
        """Initialize metrics tracker.

        Args:
            output_dir: Directory to save metrics
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Metrics storage
        self.metrics = {
            'train_loss': [],           # Per-step training loss
            'train_loss_steps': [],     # Step numbers for training loss
            'epoch_avg_loss': [],       # Average loss per epoch
            'eval_loss': [],            # Validation loss per epoch
            'eval_wer': [],             # WER per epoch
            'eval_cer': [],             # CER per epoch
            'learning_rate': [],        # LR per epoch
            'gradient_norm': [],        # Gradient norm per step
            'gradient_norm_steps': [],  # Step numbers for gradient norm
            'epochs': [],               # Epoch numbers
        }

        # Best metrics
        self.best_metrics = {
            'best_wer': float('inf'),
            'best_wer_epoch': 0,
            'best_cer': float('inf'),
            'best_cer_epoch': 0,
            'best_loss': float('inf'),
            'best_loss_epoch': 0,
        }

        logger.info(f"Metrics tracker initialized: {self.output_dir}")

    def log_train_step(self, step: int, loss: float, grad_norm: Optional[float] = None):
        """Log training step metrics.

        Args:
            step: Global step number
            loss: Training loss for this step
            grad_norm: Gradient norm (optional)
        """
        self.metrics['train_loss'].append(loss)
        self.metrics['train_loss_steps'].append(step)

        if grad_norm is not None:
            self.metrics['gradient_norm'].append(grad_norm)
            self.metrics['gradient_norm_steps'].append(step)

    def log_epoch(self, epoch: int, avg_train_loss: float,
                  eval_metrics: Optional[Dict[str, float]] = None,
                  learning_rate: Optional[float] = None):
        """Log epoch-level metrics.

        Args:
            epoch: Epoch number
            avg_train_loss: Average training loss for the epoch
            eval_metrics: Evaluation metrics (wer, cer, eval_loss)
            learning_rate: Current learning rate
        """
        self.metrics['epochs'].append(epoch)
        self.metrics['epoch_avg_loss'].append(avg_train_loss)

        if eval_metrics:
            self.metrics['eval_wer'].append(eval_metrics.get('wer', 0))
            self.metrics['eval_cer'].append(eval_metrics.get('cer', 0))
            self.metrics['eval_loss'].append(eval_metrics.get('eval_loss', 0))

            # Update best metrics
            if eval_metrics.get('wer', float('inf')) < self.best_metrics['best_wer']:
                self.best_metrics['best_wer'] = eval_metrics['wer']
                self.best_metrics['best_wer_epoch'] = epoch

            if eval_metrics.get('cer', float('inf')) < self.best_metrics['best_cer']:
                self.best_metrics['best_cer'] = eval_metrics['cer']
                self.best_metrics['best_cer_epoch'] = epoch

            if eval_metrics.get('eval_loss', float('inf')) < self.best_metrics['best_loss']:
                self.best_metrics['best_loss'] = eval_metrics['eval_loss']
                self.best_metrics['best_loss_epoch'] = epoch

        if learning_rate is not None:
            self.metrics['learning_rate'].append(learning_rate)

    def save_metrics(self, filename: str = "training_metrics.json"):
        """Save metrics to JSON file.

        Args:
            filename: Output filename
        """
        output_file = self.output_dir / filename

        # Combine metrics and best metrics
        data = {
            'metrics': self.metrics,
            'best': self.best_metrics
        }

        with open(output_file, 'w') as f:
            json.dump(data, f, indent=2)

        logger.info(f"Metrics saved to {output_file}")
        return output_file

    def load_metrics(self, filename: str = "training_metrics.json"):
        """Load metrics from JSON file.

        Args:
            filename: Input filename
        """
        input_file = self.output_dir / filename

        if not input_file.exists():
            raise FileNotFoundError(f"Metrics file not found: {input_file}")

        with open(input_file, 'r') as f:
            data = json.load(f)

        self.metrics = data['metrics']
        self.best_metrics = data['best']

        logger.info(f"Metrics loaded from {input_file}")
        return self.metrics


class MetricsVisualizer:
    """Visualize training metrics with matplotlib."""

    def __init__(self, metrics: Dict[str, List], best_metrics: Dict[str, Any]):
        """Initialize visualizer.

        Args:
            metrics: Training metrics dictionary
            best_metrics: Best metrics dictionary
        """
        self.metrics = metrics
        self.best_metrics = best_metrics

        # Set style
        plt.style.use('seaborn-v0_8-darkgrid')

    def plot_all_metrics(self, output_dir: Path, show_grid: bool = True):
        """Create comprehensive metrics visualization.

        Args:
            output_dir: Directory to save plots
            show_grid: Whether to show grid on plots
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Create figure with subplots
        fig = plt.figure(figsize=(20, 12))

        # 1. Training Loss (per step)
        ax1 = plt.subplot(3, 3, 1)
        self._plot_train_loss(ax1, show_grid)

        # 2. Epoch Average Loss
        ax2 = plt.subplot(3, 3, 2)
        self._plot_epoch_avg_loss(ax2, show_grid)

        # 3. Evaluation Loss
        ax3 = plt.subplot(3, 3, 3)
        self._plot_eval_loss(ax3, show_grid)

        # 4. Train Loss vs Eval Loss
        ax4 = plt.subplot(3, 3, 4)
        self._plot_train_vs_eval_loss(ax4, show_grid)

        # 5. WER over epochs
        ax5 = plt.subplot(3, 3, 5)
        self._plot_wer(ax5, show_grid)

        # 6. CER over epochs
        ax6 = plt.subplot(3, 3, 6)
        self._plot_cer(ax6, show_grid)

        # 7. WER and CER combined
        ax7 = plt.subplot(3, 3, 7)
        self._plot_wer_cer_combined(ax7, show_grid)

        # 8. Learning Rate
        ax8 = plt.subplot(3, 3, 8)
        self._plot_learning_rate(ax8, show_grid)

        # 9. Gradient Norm
        ax9 = plt.subplot(3, 3, 9)
        self._plot_gradient_norm(ax9, show_grid)

        # Add title
        fig.suptitle('Training Metrics Overview', fontsize=16, fontweight='bold')

        # Adjust layout
        plt.tight_layout(rect=[0, 0.03, 1, 0.97])

        # Save figure
        output_file = output_dir / "training_metrics_all.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        logger.info(f"All metrics plot saved to {output_file}")
        plt.close()

        # Create individual plots
        self._save_individual_plots(output_dir, show_grid)

        return output_file

    def _plot_train_loss(self, ax, show_grid: bool = True):
        """Plot training loss per step."""
        if not self.metrics['train_loss']:
            return

        ax.plot(self.metrics['train_loss_steps'], self.metrics['train_loss'],
                'b-', alpha=0.6, linewidth=0.5, label='Train Loss')

        # Add smoothed line (moving average)
        if len(self.metrics['train_loss']) > 50:
            window = min(50, len(self.metrics['train_loss']) // 10)
            smoothed = self._moving_average(self.metrics['train_loss'], window)
            ax.plot(self.metrics['train_loss_steps'][:len(smoothed)], smoothed,
                   'r-', linewidth=2, label=f'Smoothed (window={window})')

        ax.set_xlabel('Training Step')
        ax.set_ylabel('Loss')
        ax.set_title('Training Loss (Per Step)')
        ax.legend()
        if show_grid:
            ax.grid(True, alpha=0.3)

    def _plot_epoch_avg_loss(self, ax, show_grid: bool = True):
        """Plot average loss per epoch."""
        if not self.metrics['epoch_avg_loss']:
            return

        epochs = self.metrics['epochs']
        ax.plot(epochs, self.metrics['epoch_avg_loss'],
               'b-o', linewidth=2, markersize=6, label='Avg Train Loss')

        # Mark best epoch
        if self.best_metrics.get('best_loss_epoch'):
            best_epoch = self.best_metrics['best_loss_epoch']
            best_loss = self.best_metrics['best_loss']
            ax.axvline(x=best_epoch, color='g', linestyle='--', alpha=0.5,
                      label=f'Best Epoch ({best_epoch})')
            ax.plot(best_epoch, best_loss, 'g*', markersize=15)

        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.set_title('Average Training Loss (Per Epoch)')
        ax.legend()
        if show_grid:
            ax.grid(True, alpha=0.3)

    def _plot_eval_loss(self, ax, show_grid: bool = True):
        """Plot evaluation loss per epoch."""
        if not self.metrics['eval_loss']:
            return

        epochs = self.metrics['epochs']
        ax.plot(epochs, self.metrics['eval_loss'],
               'r-s', linewidth=2, markersize=6, label='Eval Loss')

        # Mark best epoch
        if self.best_metrics.get('best_loss_epoch'):
            best_epoch = self.best_metrics['best_loss_epoch']
            best_loss = self.best_metrics['best_loss']
            ax.axvline(x=best_epoch, color='g', linestyle='--', alpha=0.5,
                      label=f'Best Epoch ({best_epoch})')
            ax.plot(best_epoch, best_loss, 'g*', markersize=15)

        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.set_title('Evaluation Loss (Per Epoch)')
        ax.legend()
        if show_grid:
            ax.grid(True, alpha=0.3)

    def _plot_train_vs_eval_loss(self, ax, show_grid: bool = True):
        """Plot training vs evaluation loss."""
        if not self.metrics['epoch_avg_loss'] or not self.metrics['eval_loss']:
            return

        epochs = self.metrics['epochs']
        ax.plot(epochs, self.metrics['epoch_avg_loss'],
               'b-o', linewidth=2, markersize=5, label='Train Loss', alpha=0.7)
        ax.plot(epochs, self.metrics['eval_loss'],
               'r-s', linewidth=2, markersize=5, label='Eval Loss', alpha=0.7)

        # Shade area between curves (overfitting indicator)
        if len(epochs) > 0:
            ax.fill_between(epochs, self.metrics['epoch_avg_loss'],
                           self.metrics['eval_loss'], alpha=0.2, color='yellow',
                           label='Generalization Gap')

        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.set_title('Train vs Eval Loss (Overfitting Detection)')
        ax.legend()
        if show_grid:
            ax.grid(True, alpha=0.3)

    def _plot_wer(self, ax, show_grid: bool = True):
        """Plot WER over epochs."""
        if not self.metrics['eval_wer']:
            return

        epochs = self.metrics['epochs']
        ax.plot(epochs, self.metrics['eval_wer'],
               'g-o', linewidth=2, markersize=6, label='WER')

        # Mark best WER
        if self.best_metrics.get('best_wer_epoch'):
            best_epoch = self.best_metrics['best_wer_epoch']
            best_wer = self.best_metrics['best_wer']
            ax.axvline(x=best_epoch, color='purple', linestyle='--', alpha=0.5,
                      label=f'Best WER at Epoch {best_epoch}')
            ax.plot(best_epoch, best_wer, 'r*', markersize=15)
            ax.text(best_epoch, best_wer, f'  {best_wer:.4f}',
                   fontsize=10, va='center')

        ax.set_xlabel('Epoch')
        ax.set_ylabel('WER (Word Error Rate)')
        ax.set_title('WER over Training')
        ax.legend()
        if show_grid:
            ax.grid(True, alpha=0.3)

    def _plot_cer(self, ax, show_grid: bool = True):
        """Plot CER over epochs."""
        if not self.metrics['eval_cer']:
            return

        epochs = self.metrics['epochs']
        ax.plot(epochs, self.metrics['eval_cer'],
               'm-s', linewidth=2, markersize=6, label='CER')

        # Mark best CER
        if self.best_metrics.get('best_cer_epoch'):
            best_epoch = self.best_metrics['best_cer_epoch']
            best_cer = self.best_metrics['best_cer']
            ax.axvline(x=best_epoch, color='purple', linestyle='--', alpha=0.5,
                      label=f'Best CER at Epoch {best_epoch}')
            ax.plot(best_epoch, best_cer, 'r*', markersize=15)
            ax.text(best_epoch, best_cer, f'  {best_cer:.4f}',
                   fontsize=10, va='center')

        ax.set_xlabel('Epoch')
        ax.set_ylabel('CER (Character Error Rate)')
        ax.set_title('CER over Training')
        ax.legend()
        if show_grid:
            ax.grid(True, alpha=0.3)

    def _plot_wer_cer_combined(self, ax, show_grid: bool = True):
        """Plot WER and CER together."""
        if not self.metrics['eval_wer'] or not self.metrics['eval_cer']:
            return

        epochs = self.metrics['epochs']

        # Create dual y-axis
        ax2 = ax.twinx()

        # Plot WER on primary axis
        line1 = ax.plot(epochs, self.metrics['eval_wer'],
                       'g-o', linewidth=2, markersize=5, label='WER', alpha=0.7)

        # Plot CER on secondary axis
        line2 = ax2.plot(epochs, self.metrics['eval_cer'],
                        'm-s', linewidth=2, markersize=5, label='CER', alpha=0.7)

        ax.set_xlabel('Epoch')
        ax.set_ylabel('WER', color='g')
        ax2.set_ylabel('CER', color='m')
        ax.set_title('WER and CER Comparison')
        ax.tick_params(axis='y', labelcolor='g')
        ax2.tick_params(axis='y', labelcolor='m')

        # Combine legends
        lines = line1 + line2
        labels = [l.get_label() for l in lines]
        ax.legend(lines, labels, loc='upper right')

        if show_grid:
            ax.grid(True, alpha=0.3)

    def _plot_learning_rate(self, ax, show_grid: bool = True):
        """Plot learning rate over epochs."""
        if not self.metrics['learning_rate']:
            return

        epochs = self.metrics['epochs']
        ax.plot(epochs, self.metrics['learning_rate'],
               'c-^', linewidth=2, markersize=6, label='Learning Rate')

        ax.set_xlabel('Epoch')
        ax.set_ylabel('Learning Rate')
        ax.set_title('Learning Rate Schedule')
        ax.set_yscale('log')  # Log scale for LR
        ax.legend()
        if show_grid:
            ax.grid(True, alpha=0.3)

    def _plot_gradient_norm(self, ax, show_grid: bool = True):
        """Plot gradient norm over training steps."""
        if not self.metrics['gradient_norm']:
            return

        ax.plot(self.metrics['gradient_norm_steps'], self.metrics['gradient_norm'],
               'orange', alpha=0.3, linewidth=0.5, label='Grad Norm')

        # Add smoothed line
        if len(self.metrics['gradient_norm']) > 50:
            window = min(50, len(self.metrics['gradient_norm']) // 10)
            smoothed = self._moving_average(self.metrics['gradient_norm'], window)
            ax.plot(self.metrics['gradient_norm_steps'][:len(smoothed)], smoothed,
                   'red', linewidth=2, label=f'Smoothed (window={window})')

        ax.set_xlabel('Training Step')
        ax.set_ylabel('Gradient Norm')
        ax.set_title('Gradient Norm (Convergence Indicator)')
        ax.legend()
        if show_grid:
            ax.grid(True, alpha=0.3)

    def _save_individual_plots(self, output_dir: Path, show_grid: bool = True):
        """Save individual metric plots."""
        plots = [
            ('train_loss', 'Training Loss', self._plot_train_loss),
            ('eval_loss', 'Evaluation Loss', self._plot_eval_loss),
            ('train_vs_eval', 'Train vs Eval Loss', self._plot_train_vs_eval_loss),
            ('wer', 'WER', self._plot_wer),
            ('cer', 'CER', self._plot_cer),
            ('wer_cer', 'WER and CER', self._plot_wer_cer_combined),
            ('learning_rate', 'Learning Rate', self._plot_learning_rate),
            ('gradient_norm', 'Gradient Norm', self._plot_gradient_norm),
        ]

        for name, title, plot_func in plots:
            fig, ax = plt.subplots(figsize=(10, 6))
            plot_func(ax, show_grid)
            plt.title(title, fontsize=14, fontweight='bold')
            plt.tight_layout()

            output_file = output_dir / f"metrics_{name}.png"
            plt.savefig(output_file, dpi=300, bbox_inches='tight')
            plt.close()

        logger.info(f"Individual plots saved to {output_dir}")

    @staticmethod
    def _moving_average(data: List[float], window: int) -> List[float]:
        """Calculate moving average.

        Args:
            data: Input data
            window: Window size

        Returns:
            Smoothed data
        """
        if len(data) < window:
            return data

        smoothed = []
        for i in range(len(data) - window + 1):
            smoothed.append(sum(data[i:i+window]) / window)
        return smoothed

    def generate_summary_report(self, output_dir: Path):
        """Generate text summary report of training metrics.

        Args:
            output_dir: Directory to save report
        """
        output_file = output_dir / "training_summary.txt"

        with open(output_file, 'w') as f:
            f.write("=" * 80 + "\n")
            f.write("TRAINING SUMMARY REPORT\n")
            f.write("=" * 80 + "\n\n")

            # Training overview
            f.write("Training Overview:\n")
            f.write(f"  Total Epochs: {len(self.metrics['epochs'])}\n")
            f.write(f"  Total Training Steps: {len(self.metrics['train_loss'])}\n")
            f.write("\n")

            # Best metrics
            f.write("Best Metrics:\n")
            f.write(f"  Best WER: {self.best_metrics['best_wer']:.4f} (Epoch {self.best_metrics['best_wer_epoch']})\n")
            f.write(f"  Best CER: {self.best_metrics['best_cer']:.4f} (Epoch {self.best_metrics['best_cer_epoch']})\n")
            f.write(f"  Best Eval Loss: {self.best_metrics['best_loss']:.4f} (Epoch {self.best_metrics['best_loss_epoch']})\n")
            f.write("\n")

            # Final metrics
            if self.metrics['epochs']:
                last_epoch = self.metrics['epochs'][-1]
                f.write(f"Final Metrics (Epoch {last_epoch}):\n")
                if self.metrics['eval_wer']:
                    f.write(f"  WER: {self.metrics['eval_wer'][-1]:.4f}\n")
                if self.metrics['eval_cer']:
                    f.write(f"  CER: {self.metrics['eval_cer'][-1]:.4f}\n")
                if self.metrics['eval_loss']:
                    f.write(f"  Eval Loss: {self.metrics['eval_loss'][-1]:.4f}\n")
                if self.metrics['epoch_avg_loss']:
                    f.write(f"  Train Loss: {self.metrics['epoch_avg_loss'][-1]:.4f}\n")
                f.write("\n")

            # Learning rate info
            if self.metrics['learning_rate']:
                f.write("Learning Rate:\n")
                f.write(f"  Initial: {self.metrics['learning_rate'][0]:.2e}\n")
                f.write(f"  Final: {self.metrics['learning_rate'][-1]:.2e}\n")
                f.write(f"  Reduction: {(1 - self.metrics['learning_rate'][-1]/self.metrics['learning_rate'][0])*100:.1f}%\n")
                f.write("\n")

            # Improvement metrics
            if len(self.metrics['eval_wer']) > 1:
                wer_improvement = (self.metrics['eval_wer'][0] - self.metrics['eval_wer'][-1]) / self.metrics['eval_wer'][0] * 100
                f.write("Training Improvements:\n")
                f.write(f"  WER Improvement: {wer_improvement:.2f}%\n")
                if len(self.metrics['eval_cer']) > 1:
                    cer_improvement = (self.metrics['eval_cer'][0] - self.metrics['eval_cer'][-1]) / self.metrics['eval_cer'][0] * 100
                    f.write(f"  CER Improvement: {cer_improvement:.2f}%\n")
                f.write("\n")

            f.write("=" * 80 + "\n")

        logger.info(f"Summary report saved to {output_file}")
        return output_file


def plot_training_metrics(metrics_file: Path, output_dir: Optional[Path] = None):
    """Convenience function to plot metrics from a JSON file.

    Args:
        metrics_file: Path to training_metrics.json
        output_dir: Output directory for plots (defaults to same dir as metrics_file)
    """
    metrics_file = Path(metrics_file)

    if output_dir is None:
        output_dir = metrics_file.parent

    # Load metrics
    with open(metrics_file, 'r') as f:
        data = json.load(f)

    metrics = data['metrics']
    best_metrics = data['best']

    # Create visualizer and plot
    visualizer = MetricsVisualizer(metrics, best_metrics)
    visualizer.plot_all_metrics(output_dir)
    visualizer.generate_summary_report(output_dir)

    logger.info(f"Metrics visualization complete: {output_dir}")
