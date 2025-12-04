"""Native Whisper trainer for Vietnamese fine-tuning."""

import logging
from pathlib import Path
from typing import Dict, Any, Optional, List
import torch
from tqdm import tqdm
"""
AMP compatibility helpers:
- Prefer torch.amp (PyTorch >= 2.0) to avoid deprecation warnings
- Fallback to torch.cuda.amp on older PyTorch versions
"""
try:
    # PyTorch >= 2.0 recommended API
    from torch.amp import autocast as _autocast_amp, GradScaler as _GradScaler

    def _autocast_ctx(enabled: bool, dtype: torch.dtype):
        # New API requires device type as first positional argument
        return _autocast_amp("cuda", dtype=dtype, enabled=enabled)

except Exception:
    # Backward-compatible fallback
    from torch.cuda.amp import autocast as _autocast_amp, GradScaler as _GradScaler

    def _autocast_ctx(enabled: bool, dtype: torch.dtype):
        # Older API does not accept device_type; pass dtype/ enabled only
        return _autocast_amp(dtype=dtype, enabled=enabled)
import copy

try:
    from ..config.config_loader import ConfigLoader
    from .whisper_model import WhisperModel
    from ..data.preprocessing import VietnameseTextNormalizer
    from ..utils.visualization import MetricsTracker, MetricsVisualizer
    from ..utils.evaluation import (
        strip_special_and_decode,
        normalize_for_metrics,
        compute_wer_cer,
    )
except ImportError:
    # Fallback for when running scripts from root directory
    from config.config_loader import ConfigLoader
    from models.whisper_model import WhisperModel
    from data.preprocessing import VietnameseTextNormalizer
    from utils.visualization import MetricsTracker, MetricsVisualizer
    from utils.evaluation import (
        strip_special_and_decode,
        normalize_for_metrics,
        compute_wer_cer,
    )

# Import DataLoader for type hints
from torch.utils.data import DataLoader

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EarlyStoppingCallback:
    """Early stopping callback for training with patience and metric monitoring."""

    def __init__(self, patience: int = 10, min_delta: float = 0.0005,
                 metric: str = "wer", restore_best_weights: bool = True):
        self.patience = patience
        self.min_delta = min_delta
        self.metric = metric
        self.restore_best_weights = restore_best_weights

        # State tracking
        self.best_score = float('inf') if metric in ['wer', 'cer', 'loss'] else float('-inf')
        self.wait_count = 0
        self.best_model_state = None
        self.best_epoch = 0
        self.stopped_epoch = 0

        # Determine if metric should be minimized or maximized
        self.minimize = metric in ['wer', 'cer', 'loss']

    def should_stop(self, current_score: float, epoch: int, model_state: Optional[Dict] = None) -> bool:
        """Check if training should stop based on metric improvement."""
        improved = False

        if self.minimize:
            if current_score < self.best_score - self.min_delta:
                improved = True
        else:
            if current_score > self.best_score + self.min_delta:
                improved = True

        if improved:
            self.best_score = current_score
            self.wait_count = 0
            self.best_epoch = epoch
            if model_state is not None and self.restore_best_weights:
                self.best_model_state = copy.deepcopy(model_state)
        else:
            self.wait_count += 1

        if self.wait_count >= self.patience:
            self.stopped_epoch = epoch
            return True

        return False

    def get_best_model_state(self) -> Optional[Dict]:
        """Get the best model state if restore_best_weights is enabled."""
        return self.best_model_state


class WhisperTrainer:
    """Native Whisper trainer for Vietnamese fine-tuning."""

    def __init__(self,
                 model: WhisperModel,
                 config: ConfigLoader,
                 output_dir: Path):
        self.model = model
        self.config = config
        self.output_dir = output_dir
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Enable cuDNN benchmark for fixed-size inputs (speeds up convs)
        if torch.cuda.is_available():
            try:
                torch.backends.cudnn.benchmark = True
            except Exception:
                pass
        
        # Move model to device
        self.model.to(self.device)
        
        # Enable gradient checkpointing if configured
        if config.get('training.gradient_checkpointing'):
            if hasattr(self.model.model, 'gradient_checkpointing_enable'):
                self.model.model.gradient_checkpointing_enable()
                logger.info("Gradient checkpointing enabled")
        
        # Training state
        self.global_step = 0
        self.epoch = 0
        self.best_wer = float('inf')
        self.best_cer = float('inf')

        # Learning-rate anchoring (keep LR near the value that achieved best WER)
        # Only active when enabled in config: training.lr_anchor.enabled: true
        self.lr_anchor_cfg = {
            'enabled': bool(config.get('training.lr_anchor.enabled', False)),
            'keep_factor': float(config.get('training.lr_anchor.keep_factor', 1.0)),
            'min_epoch': int(config.get('training.lr_anchor.min_epoch', 1)),
            'freeze_after_best': bool(config.get('training.lr_anchor.freeze_after_best', True)),
        }
        self.lr_anchor_active: bool = False
        self.best_metric_lr: Optional[float] = None

        # Initialize early stopping if enabled
        self.early_stopping = None
        if config.get('training.early_stopping.enabled', False):
            # Calculate dynamic patience based on dataset size if enabled
            patience = self._calculate_dynamic_patience()

            self.early_stopping = EarlyStoppingCallback(
                patience=patience,
                min_delta=config.get('training.early_stopping.min_delta', 0.0005),
                metric=config.get('training.early_stopping.metric', 'wer'),
                restore_best_weights=config.get('training.early_stopping.restore_best_weights', True)
            )
            logger.info(f"Early stopping patience: {patience}")
        
        # Setup optimizer
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.get('training.learning_rate'),
            weight_decay=config.get('training.weight_decay'),
            betas=(config.get('training.adam_beta1'),
                   config.get('training.adam_beta2')),
            eps=config.get('training.adam_epsilon')
        )

        # Setup learning rate scheduler
        # Allow disabling dynamic LR completely via config: training.lr_scheduler.enabled
        self.lr_dynamic_enabled = bool(config.get('training.lr_scheduler.enabled', True))
        self.scheduler = None
        self.warmup_steps = config.get('training.warmup_steps', 0)
        if not self.lr_dynamic_enabled:
            # Force warmup off when dynamic LR is disabled
            self.warmup_steps = 0
        self.initial_lr = config.get('training.learning_rate')
        self._setup_lr_scheduler()

        # Mixed precision (AMP) support
        self.use_amp = bool(
            config.get('training.mixed_precision', False)
            or config.get('training.fp16', False)
        ) and torch.cuda.is_available()
        self.scaler = _GradScaler(enabled=self.use_amp)

        # Gradient norm tracking for convergence detection
        self.grad_norm_history = []
        self.convergence_check_enabled = config.get('training.convergence_detection.enabled', False)

        # Initialize metrics tracker
        self.metrics_tracker = None
        if config.get('training.track_metrics', True):
            self.metrics_tracker = MetricsTracker(output_dir)
            logger.info("Metrics tracking enabled")

        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"Native Whisper trainer initialized on {self.device}")
        if self.lr_dynamic_enabled and self.scheduler:
            scheduler_type = self.config.get('training.lr_scheduler.type', 'none')
            logger.info(f"Learning rate scheduler: {scheduler_type}")
        elif not self.lr_dynamic_enabled:
            logger.info("Learning rate scheduler: disabled (constant LR)")
        if self.warmup_steps > 0:
            logger.info(f"LR warmup steps: {self.warmup_steps}")

    def _calculate_dynamic_patience(self) -> int:
        """Calculate dynamic patience based on dataset size.

        Returns:
            Calculated patience value based on configuration
        """
        # Check if dynamic patience is enabled
        if not self.config.get('training.early_stopping.dynamic_patience.enabled', False):
            # Return configured static patience
            return self.config.get('training.early_stopping.patience', 8)

        # Get dynamic patience configuration
        base_patience = self.config.get('training.early_stopping.dynamic_patience.base_patience', 5)
        large_patience = self.config.get('training.early_stopping.dynamic_patience.large_patience', 12)
        hours_threshold = self.config.get('training.early_stopping.dynamic_patience.hours_threshold', 20)

        # Compute total hours from data/raw based on dataset spec
        try:
            raw_root = Path(self.config.get('data.raw_data_dir', 'data/raw'))
            ds_spec = self.config.get('data.dataset_name', 'vivos')
            dataset_names = self._parse_union_spec(ds_spec, raw_root)
            total_hours = 0.0
            per_ds_hours = []
            for name in dataset_names:
                hrs = self._estimate_hours_for_dataset(name, raw_root, split='train')
                per_ds_hours.append((name, hrs))
                total_hours += hrs

            # Log details
            detail = ", ".join(f"{n}:{h:.1f}h" for n, h in per_ds_hours)
            logger.info(f"Estimated training hours from data/raw: {total_hours:.1f}h ({detail})")
            dataset_hours = total_hours
        except Exception as e:
            logger.warning(f"Failed to estimate dataset hours from data/raw, falling back to static patience: {e}")
            return self.config.get('training.early_stopping.patience', 8)

        # Calculate patience based on computed hours
        if dataset_hours < hours_threshold:
            patience = base_patience
            logger.info(f"Using base patience ({patience}) for small dataset (~{dataset_hours:.1f}h)")
        else:
            patience = large_patience
            logger.info(f"Using large patience ({patience}) for large dataset (~{dataset_hours:.1f}h)")

        return patience

    def _parse_union_spec(self, spec, root: Optional[Path] = None) -> List[str]:
        """Parse dataset union specification into a list of dataset names."""
        supported = {"vivos", "fosd", "vinai", "viet_bud500"}
        if isinstance(spec, (list, tuple)):
            names = [str(s).lower() for s in spec]
        elif isinstance(spec, str):
            s = spec.strip().lower()
            if s == 'all':
                names = [d for d in sorted(supported)]
                # If root provided, filter to those that actually exist on disk
                if root is not None:
                    existing = []
                    for d in names:
                        waves_dir = root / d / 'train' / 'waves'
                        if waves_dir.exists():
                            existing.append(d)
                    names = existing
            else:
                names = [p.strip() for p in s.replace('+', ',').split(',') if p.strip()]
        else:
            names = [str(spec).lower()]
        # Filter to supported only (silent drop of unsupported to avoid crash here)
        return [n for n in names if n in supported]

    def _estimate_hours_for_dataset(self, name: str, root: Path, split: str = 'train') -> float:
        """Estimate total hours by summing WAV durations via metadata.

        Supports both flat and nested 'waves' layouts.
        """
        ds_dir = root / name / split / 'waves'
        if not ds_dir.exists():
            logger.warning(f"Waves directory not found for {name}:{split} at {ds_dir}")
            return 0.0

        # Use torchaudio.info for fast duration without loading audio into memory
        try:
            import torchaudio  # type: ignore
            use_ta = True
        except Exception:
            use_ta = False
            logger.debug("torchaudio not available; will try soundfile/librosa for duration")

        total_seconds = 0.0
        count = 0
        for wav_path in ds_dir.rglob('*.wav'):
            try:
                duration_sec = None
                if use_ta:
                    try:
                        info = torchaudio.info(str(wav_path))
                        num_frames = getattr(info, 'num_frames', None)
                        sample_rate = getattr(info, 'sample_rate', None)
                        if num_frames is None or sample_rate in (None, 0):
                            # Fallback attrs for some versions
                            num_frames = getattr(info, 'num_frames', 0) or 0
                            sample_rate = getattr(info, 'sample_rate', 16000) or 16000
                        if float(sample_rate) > 0 and float(num_frames) >= 0:
                            duration_sec = float(num_frames) / float(sample_rate)
                    except Exception:
                        duration_sec = None

                if duration_sec is None:
                    # Fallback to soundfile
                    try:
                        import soundfile as sf  # type: ignore
                        sinfo = sf.info(str(wav_path))
                        if sinfo.frames > 0 and sinfo.samplerate > 0:
                            duration_sec = sinfo.frames / float(sinfo.samplerate)
                    except Exception:
                        duration_sec = None

                if duration_sec is None:
                    # Last resort: librosa (slower)
                    try:
                        import librosa  # type: ignore
                        duration_sec = float(librosa.get_duration(filename=str(wav_path)))
                    except Exception:
                        duration_sec = None

                if duration_sec is not None and duration_sec >= 0.0:
                    total_seconds += duration_sec
                    count += 1
            except Exception:
                # Skip unreadable files but continue
                continue

        hours = total_seconds / 3600.0
        if count == 0:
            logger.warning(f"No audio files counted for {name}:{split} at {ds_dir}")
        else:
            logger.debug(f"Estimated {hours:.2f}h from {count} files for {name}:{split}")
        return hours

    def _setup_lr_scheduler(self):
        """Setup learning rate scheduler based on configuration."""
        # Short-circuit if dynamic LR is disabled
        if not getattr(self, 'lr_dynamic_enabled', True):
            self.scheduler = None
            logger.info("Dynamic learning rate disabled - using constant LR")
            return

        scheduler_type = self.config.get('training.lr_scheduler.type', 'constant')

        if scheduler_type == 'constant':
            # No scheduler, constant learning rate
            self.scheduler = None
            return

        num_epochs = self.config.get('training.num_train_epochs')

        if scheduler_type == 'cosine':
            # Cosine annealing scheduler
            T_max = self.config.get('training.lr_scheduler.T_max', num_epochs)
            eta_min = self.config.get('training.lr_scheduler.eta_min', 5.0e-6)
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=T_max,
                eta_min=eta_min
            )
            logger.info(f"Using CosineAnnealingLR: T_max={T_max}, eta_min={eta_min}")

        elif scheduler_type == 'cosine_with_restarts':
            # Cosine annealing with warm restarts
            T_0 = self.config.get('training.lr_scheduler.T_max', num_epochs)
            T_mult = self.config.get('training.lr_scheduler.T_mult', 1)
            eta_min = self.config.get('training.lr_scheduler.eta_min', 5.0e-6)
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                self.optimizer,
                T_0=T_0,
                T_mult=T_mult,
                eta_min=eta_min
            )
            logger.info(f"Using CosineAnnealingWarmRestarts: T_0={T_0}, T_mult={T_mult}, eta_min={eta_min}")

        elif scheduler_type == 'reduce_on_plateau':
            # Reduce learning rate on plateau
            factor = self.config.get('training.lr_scheduler.factor', 0.5)
            patience = self.config.get('training.lr_scheduler.plateau_patience', 5)
            cooldown = self.config.get('training.lr_scheduler.cooldown', 2)
            min_lr = self.config.get('training.lr_scheduler.min_lr', 1.0e-6)
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='min',
                factor=factor,
                patience=patience,
                cooldown=cooldown,
                min_lr=min_lr
                # verbose=True
            )
            logger.info(f"Using ReduceLROnPlateau: factor={factor}, patience={patience}, min_lr={min_lr}")

        elif scheduler_type == 'linear':
            # Linear decay scheduler
            total_steps = self.config.get('training.max_steps', num_epochs * 1000)
            self.scheduler = torch.optim.lr_scheduler.LinearLR(
                self.optimizer,
                start_factor=1.0,
                end_factor=0.01,
                total_iters=total_steps
            )
            logger.info(f"Using LinearLR: total_steps={total_steps}")

        else:
            logger.warning(f"Unknown scheduler type: {scheduler_type}, using constant LR")
            self.scheduler = None

    def _apply_warmup(self):
        """Apply learning rate warmup if configured."""
        # Skip when dynamic LR is disabled
        if not getattr(self, 'lr_dynamic_enabled', True):
            return False
        if self.warmup_steps > 0 and self.global_step < self.warmup_steps:
            # Linear warmup: scale from 0 to initial_lr
            warmup_factor = self.global_step / self.warmup_steps
            current_lr = self.initial_lr * warmup_factor
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = current_lr
            return True
        return False

    def _step_scheduler(self, metric_value: Optional[float] = None):
        """Step the learning rate scheduler."""
        # Skip when dynamic LR is disabled
        if not getattr(self, 'lr_dynamic_enabled', True):
            return
        if self.scheduler is None:
            return
        # Skip scheduler step if still in warmup phase
        if self.warmup_steps > 0 and self.global_step < self.warmup_steps:
            return

        # For ReduceLROnPlateau, we need to pass the metric value
        if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            if metric_value is not None:
                self.scheduler.step(metric_value)
        else:
            self.scheduler.step()

    def _anchor_learning_rate(self, lr_at_best: float, metric_name: str = "wer"):
        """Freeze LR around the value that produced the best metric.

        Applies when training.lr_anchor.enabled is true. This disables further
        LR scheduling/warmup and sets the optimizer LR to lr_at_best * keep_factor
        to promote convergence near the best-observed coefficient.
        """
        # Respect config gate
        if not self.lr_anchor_cfg.get('enabled', False):
            return
        # Don't re-apply
        if self.lr_anchor_active:
            return
        # Avoid anchoring too early
        if (self.epoch + 1) < int(self.lr_anchor_cfg.get('min_epoch', 1)):
            return

        keep_factor = float(self.lr_anchor_cfg.get('keep_factor', 1.0))
        anchor_lr = max(0.0, lr_at_best * max(0.0, keep_factor))

        # Disable dynamic scheduling going forward and stop warmup
        self.lr_dynamic_enabled = False
        self.scheduler = None
        self.warmup_steps = 0

        # Apply anchored LR to all param groups
        for pg in self.optimizer.param_groups:
            pg['lr'] = anchor_lr

        self.best_metric_lr = lr_at_best
        self.lr_anchor_active = True
        logger.info(
            f"LR anchored to {anchor_lr:.2e} (best {metric_name} observed at {lr_at_best:.2e}); "
            f"dynamic LR and warmup disabled to converge around the anchor."
        )

    def _check_convergence(self, grad_norm: float) -> bool:
        """Check if model has converged based on gradient norm."""
        if not self.convergence_check_enabled:
            return False

        # Add current gradient norm to history
        self.grad_norm_history.append(grad_norm)

        # Keep only recent history
        window_size = self.config.get('training.convergence_detection.grad_norm_window', 10)
        if len(self.grad_norm_history) > window_size:
            self.grad_norm_history.pop(0)

        # Check convergence every N steps
        check_interval = self.config.get('training.convergence_detection.check_every_n_steps', 100)
        if self.global_step % check_interval != 0:
            return False

        # Compute average gradient norm over window
        if len(self.grad_norm_history) >= window_size:
            avg_grad_norm = sum(self.grad_norm_history) / len(self.grad_norm_history)
            min_grad_norm = self.config.get('training.convergence_detection.min_grad_norm', 1.0e-5)

            if avg_grad_norm < min_grad_norm:
                logger.info(f"Convergence detected: avg gradient norm ({avg_grad_norm:.2e}) < threshold ({min_grad_norm:.2e})")
                return True

        return False

    def _get_current_lr(self) -> float:
        """Get the current learning rate."""
        return self.optimizer.param_groups[0]['lr']

    def train(self,
              train_dataloader: DataLoader,
              eval_dataloader: Optional[DataLoader] = None,
              num_epochs: Optional[int] = None) -> Dict[str, Any]:
        """Train the model with PyTorch DataLoaders (LibriSpeech pattern).

        Args:
            train_dataloader: Training DataLoader
            eval_dataloader: Optional evaluation DataLoader
            num_epochs: Number of epochs to train (uses config default if None)

        Returns:
            Dictionary with training metrics
        """
        if num_epochs is None:
            num_epochs = self.config.get('training.num_train_epochs')

        # Use the provided DataLoaders directly (LibriSpeech pattern)
        train_loader = train_dataloader
        eval_loader = eval_dataloader
        
        logger.info(f"Starting training for {num_epochs} epochs")
        logger.info(f"Train batches per epoch: {len(train_loader)}")
        if eval_loader:
            logger.info(f"Eval batches: {len(eval_loader)}")
        
        # Training loop
        self.model.train()
        total_loss = 0

        # Get gradient accumulation steps
        gradient_accumulation_steps = self.config.get('training.gradient_accumulation_steps', 1)
        use_gradient_accumulation = gradient_accumulation_steps > 1
        
        if use_gradient_accumulation:
            logger.info(f"Using gradient accumulation with {gradient_accumulation_steps} steps")
        else:
            logger.info("Gradient accumulation disabled (steps=1) - optimized training loop")

        # Calculate starting epoch and total epochs for resumed training
        start_epoch = self.epoch
        end_epoch = start_epoch + num_epochs

        logger.info(f"Training from epoch {start_epoch} to {end_epoch} (total {num_epochs} epochs)")

        for epoch in range(start_epoch, end_epoch):
            epoch_loss = 0
            num_batches = 0
            eval_metrics = None

            progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{end_epoch}", leave=True)

            for batch_idx, batch in enumerate(progress_bar):
                # OPTIMIZATION: Async GPU transfer with non_blocking=True for overlap with CPU operations
                input_features = batch['input_features'].to(self.device, non_blocking=True)
                labels = self._prepare_labels(batch['labels'])

                # Forward pass (with optional AMP)
                # Use torch.amp.autocast when available (falls back to torch.cuda.amp)
                with _autocast_ctx(self.use_amp, torch.float16):
                    outputs = self.model.forward(
                        input_features=input_features,
                        labels=labels
                    )

                    loss = outputs.loss

                # Scale loss by accumulation steps only if using accumulation
                if use_gradient_accumulation:
                    loss = loss / gradient_accumulation_steps

                # Backward pass (with optional AMP)
                if self.use_amp:
                    self.scaler.scale(loss).backward()
                else:
                    loss.backward()

                # Update metrics (use unscaled loss for logging)
                actual_loss = loss.item() * gradient_accumulation_steps if use_gradient_accumulation else loss.item()
                epoch_loss += actual_loss
                total_loss += actual_loss
                num_batches += 1

                # Optimizer step - either every batch or every N batches
                should_step = (not use_gradient_accumulation) or ((batch_idx + 1) % gradient_accumulation_steps == 0)
                
                if should_step:
                    # Gradient clipping and norm tracking
                    if self.use_amp:
                        # Unscale before clipping
                        self.scaler.unscale_(self.optimizer)
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.get('training.max_grad_norm')
                    )

                    # Apply learning rate warmup if in warmup phase
                    self._apply_warmup()

                    if self.use_amp:
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                    else:
                        self.optimizer.step()
                    self.optimizer.zero_grad(set_to_none=True)  # OPTIMIZATION: set_to_none=True is faster
                    self.global_step += 1

                    # OPTIMIZATION: Only log metrics periodically to reduce overhead
                    if self.metrics_tracker and self.global_step % 10 == 0:
                        self.metrics_tracker.log_train_step(
                            step=self.global_step,
                            loss=actual_loss,
                            grad_norm=grad_norm.item()
                        )

                    # Check for convergence based on gradient norm (less frequently)
                    if self.convergence_check_enabled and self.global_step % 100 == 0:
                        if self._check_convergence(grad_norm.item()):
                            logger.info(f"Training stopped due to convergence at step {self.global_step}")
                            break

                    # Log learning rate periodically
                    if self.global_step % self.config.get('training.logging_steps', 100) == 0:
                        current_lr = self._get_current_lr()
                        logger.info(f"Step {self.global_step} - LR: {current_lr:.2e}, Grad Norm: {grad_norm.item():.4f}")
                
                # OPTIMIZATION: Update progress bar less frequently to reduce overhead
                if batch_idx % 5 == 0:
                    display_loss = loss.item() * gradient_accumulation_steps if use_gradient_accumulation else loss.item()
                    progress_bar.set_postfix({
                        'loss': f'{display_loss:.4f}',
                        'avg_loss': f'{epoch_loss/num_batches:.4f}'
                    })
                
                # Save checkpoint periodically (if enabled)
                save_steps = self.config.get('training.save_steps', 0)
                if save_steps > 0 and should_step and self.global_step % save_steps == 0:
                    self._save_checkpoint()

            # Handle remaining gradients at the end of epoch (only if using gradient accumulation)
            if use_gradient_accumulation and (num_batches % gradient_accumulation_steps != 0):
                # Gradient clipping and norm tracking
                if self.use_amp:
                    self.scaler.unscale_(self.optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.get('training.max_grad_norm')
                )

                # Apply warmup if needed
                self._apply_warmup()

                if self.use_amp:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()
                self.optimizer.zero_grad()
                self.global_step += 1

            # Evaluation
            eval_metric_value = None
            # Optionally run evaluation every N epochs to reduce overhead
            eval_every = max(1, int(self.config.get('training.eval_every_n_epochs', 1)))
            if eval_loader and ((epoch + 1) % eval_every == 0):
                eval_metrics = self._evaluate(eval_loader)
                eval_metric_value = eval_metrics.get('wer', eval_metrics.get('loss'))

                current_lr = self._get_current_lr()
                logger.info(f"Epoch {epoch+1} - WER: {eval_metrics['wer']:.4f}, CER: {eval_metrics['cer']:.4f}, LR: {current_lr:.2e}")

                # Save best model based on WER
                if eval_metrics['wer'] < self.best_wer:
                    self.best_wer = eval_metrics['wer']
                    # Track LR that achieved best WER
                    if self.lr_anchor_cfg.get('enabled', False):
                        self.best_metric_lr = current_lr
                    self._save_best_model()
                    # Optionally anchor LR around this best LR
                    if self.lr_anchor_cfg.get('enabled', False) and self.lr_anchor_cfg.get('freeze_after_best', True):
                        if not self.lr_anchor_active:
                            self._anchor_learning_rate(current_lr, metric_name="wer")

                # Track best CER separately
                if eval_metrics['cer'] < self.best_cer:
                    self.best_cer = eval_metrics['cer']

                # Early stopping check
                if self.early_stopping:
                    metric_value = eval_metrics[self.early_stopping.metric]
                    model_state = {
                        'model_state_dict': self.model.model.state_dict(),
                        'optimizer_state_dict': self.optimizer.state_dict(),
                        'global_step': self.global_step,
                        'epoch': self.epoch,
                        'best_wer': self.best_wer,
                        'best_cer': self.best_cer
                    }

                    if self.early_stopping.should_stop(metric_value, epoch + 1, model_state):
                        logger.info(f"Early stopping triggered at epoch {epoch+1}")
                        logger.info(f"Best {self.early_stopping.metric}: {self.early_stopping.best_score:.4f} at epoch {self.early_stopping.best_epoch}")

                        # Restore best model if enabled
                        if self.early_stopping.restore_best_weights:
                            best_state = self.early_stopping.get_best_model_state()
                            if best_state:
                                self.model.model.load_state_dict(best_state['model_state_dict'])
                                self.optimizer.load_state_dict(best_state['optimizer_state_dict'])
                                logger.info("Restored best model weights")

                        break

            # Log epoch metrics
            if self.metrics_tracker:
                current_lr = self._get_current_lr()
                self.metrics_tracker.log_epoch(
                    epoch=epoch + 1,
                    avg_train_loss=epoch_loss / num_batches,
                    eval_metrics=eval_metrics if eval_loader else None,
                    learning_rate=current_lr
                )
                # Persist metrics after each epoch so you can monitor progress mid-training
                try:
                    self.metrics_tracker.save_metrics()
                except Exception as e:
                    logger.warning(f"Failed to save intermediate metrics: {e}")

            # Step the learning rate scheduler (epoch-based schedulers)
            self._step_scheduler(eval_metric_value)

            logger.info(f"Epoch {epoch+1} completed - Average loss: {epoch_loss/num_batches:.4f}")
            self.epoch += 1
        
        # Final save
        self._save_final_model()

        # Save and visualize metrics
        if self.metrics_tracker:
            try:
                # Save metrics to JSON
                metrics_file = self.metrics_tracker.save_metrics()
                logger.info(f"Training metrics saved to {metrics_file}")

                # Generate visualizations
                if self.config.get('training.generate_plots', True):
                    logger.info("Generating training metrics visualizations...")
                    visualizer = MetricsVisualizer(
                        self.metrics_tracker.metrics,
                        self.metrics_tracker.best_metrics
                    )
                    plot_file = visualizer.plot_all_metrics(self.output_dir)
                    summary_file = visualizer.generate_summary_report(self.output_dir)
                    logger.info(f"✅ Visualizations saved to {self.output_dir}")
                    logger.info(f"   - Main plot: {plot_file.name}")
                    logger.info(f"   - Summary: {summary_file.name}")
            except Exception as e:
                logger.warning(f"Failed to generate visualizations: {e}")

        # Prepare training results
        results = {
            'total_loss': total_loss,
            'global_steps': self.global_step,
            'epochs': self.epoch,
            'best_wer': self.best_wer,
            'best_cer': self.best_cer
        }

        # Add early stopping information if used
        if self.early_stopping:
            results.update({
                'early_stopping_triggered': self.early_stopping.stopped_epoch > 0,
                'early_stopping_epoch': self.early_stopping.stopped_epoch,
                'early_stopping_patience': self.early_stopping.patience,
                'best_metric_score': self.early_stopping.best_score,
                'best_metric_epoch': self.early_stopping.best_epoch
            })

        return results

    def _prepare_labels(self, labels_list: List[List[int]]) -> torch.Tensor:
        """Prepare labels for training by padding to same length."""
        # Find max length
        max_length = max(len(labels) for labels in labels_list)
        
        # Ensure max_length doesn't exceed Whisper's max sequence length
        max_length = min(max_length, 448)  # Whisper's max token length
        
        # Use tokenizer's EOT token for padding (valid token that won't cause embedding errors)
        pad_token_id = self.model.tokenizer.eot
        
        # Pad labels
        padded_labels = []
        for labels in labels_list:
            # Truncate if too long
            if len(labels) > max_length:
                labels = labels[:max_length]
            
            # Pad with EOT token instead of -100 to avoid embedding lookup errors
            padded = labels + [pad_token_id] * (max_length - len(labels))
            padded_labels.append(padded)
        
        # Build CPU tensor, optionally pin, then move to device non-blocking
        t = torch.tensor(padded_labels, dtype=torch.long)
        if torch.cuda.is_available():
            t = t.pin_memory()
        return t.to(self.device, non_blocking=True)

    def _evaluate(self, eval_loader: DataLoader) -> Dict[str, float]:
        """Evaluate the model and compute WER with faster, low-overhead path."""
        self.model.eval()

        all_predictions: List[str] = []
        all_references: List[str] = []

        # Optional: compute eval loss (expensive). Default False for speed.
        compute_eval_loss = self.config.get('evaluation.compute_loss', False)
        total_loss = 0.0
        num_batches = 0

        # Optional: limit number of evaluation batches for speed
        max_eval_batches = int(self.config.get('evaluation.max_eval_batches', 0))

        # Load temperature fallback config from YAML (evaluation.temperature_fallback)
        temp_fallback_cfg = self.config.get('evaluation.temperature_fallback', {})
        if not isinstance(temp_fallback_cfg, dict):
            temp_fallback_cfg = {'enabled': bool(temp_fallback_cfg)}

        # Use inference_mode for extra speed vs no_grad
        with torch.inference_mode():
            for batch_idx, batch in enumerate(tqdm(eval_loader, desc="Evaluating", leave=False)):
                # Enforce max_eval_batches if configured
                if max_eval_batches > 0 and batch_idx >= max_eval_batches:
                    break

                # Async GPU transfer for inputs; labels prepared via helper
                input_features = batch['input_features'].to(self.device, non_blocking=True)
                labels = self._prepare_labels(batch['labels'])

                # Compute loss only if requested
                if compute_eval_loss:
                    with _autocast_ctx(self.use_amp, torch.float16):
                        outputs = self.model.forward(
                            input_features=input_features,
                            labels=labels
                        )
                        total_loss += float(outputs.loss.item())
                        num_batches += 1

                # Generate predictions (batched, returns CPU tensor)
                # Use native WhisperModel.generate with temperature fallback config
                max_len = int(self.config.get('evaluation.max_new_tokens', 300))
                num_beams = int(self.config.get('training.generation_num_beams', 1))
                generated_ids = self.model.generate(
                    input_features,
                    max_length=max_len,
                    num_beams=num_beams,
                    temperature_config=temp_fallback_cfg  # Pass temperature fallback config
                )

                # Move once to CPU list to avoid many small device syncs
                if isinstance(generated_ids, torch.Tensor):
                    gen_token_lists = generated_ids.cpu().tolist()
                else:
                    gen_token_lists = generated_ids  # assume list-of-lists

                # Debug: track generation lengths periodically
                try:
                    log_every = max(1, int(self.config.get('evaluation.length_log_every', 50)))
                except Exception:
                    log_every = 50
                if (batch_idx % log_every) == 0:
                    avg_len = sum(len(x) for x in gen_token_lists) / max(1, len(gen_token_lists))
                    logger.debug(f"Avg generated length: {avg_len:.1f} tokens")

                # Decode predictions and references with special-token stripping
                labels_cpu = labels.detach().cpu().tolist()
                pred_texts = strip_special_and_decode(self.model.tokenizer, gen_token_lists)
                ref_texts = strip_special_and_decode(self.model.tokenizer, labels_cpu)

                all_predictions.extend(pred_texts)
                all_references.extend(ref_texts)

        # Compute WER and CER with unified normalization
        normalizer = VietnameseTextNormalizer()
        refs_n = normalize_for_metrics(all_references, self.config, normalizer)
        preds_n = normalize_for_metrics(all_predictions, self.config, normalizer)
        wer, cer = compute_wer_cer(refs_n, preds_n)
        avg_loss = (total_loss / max(1, num_batches)) if compute_eval_loss else None

        self.model.train()

        result = {'wer': wer, 'cer': cer}
        if compute_eval_loss:
            result['eval_loss'] = avg_loss
        return result

    

    def _save_checkpoint(self):
        """Save training checkpoint with error handling."""
        checkpoint_dir = self.output_dir / f"checkpoint-{self.global_step}"
        
        try:
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            
            # Check available disk space before saving
            import shutil
            free_space = shutil.disk_usage(checkpoint_dir.parent).free
            logger.debug(f"Available disk space: {free_space / 1024**3:.2f} GB")
            
            if free_space < 2 * 1024**3:  # Less than 2GB free
                logger.warning(f"Low disk space ({free_space / 1024**3:.2f} GB), skipping checkpoint")
                return
            
            # Create checkpoint data
            checkpoint_data = {
                'model_state_dict': self.model.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'global_step': self.global_step,
                'epoch': self.epoch,
                'best_wer': self.best_wer,
                'best_cer': self.best_cer,
                # Persist LR anchoring state
                'lr_anchor_active': getattr(self, 'lr_anchor_active', False),
                'best_metric_lr': getattr(self, 'best_metric_lr', None),
                'lr_dynamic_enabled': getattr(self, 'lr_dynamic_enabled', True),
            }

            # Add scheduler state if scheduler exists
            if self.scheduler is not None:
                checkpoint_data['scheduler_state_dict'] = self.scheduler.state_dict()
                checkpoint_data['warmup_steps'] = self.warmup_steps
                checkpoint_data['grad_norm_history'] = self.grad_norm_history

            # Add early stopping state if enabled
            if self.early_stopping:
                checkpoint_data.update({
                    'early_stopping_best_score': self.early_stopping.best_score,
                    'early_stopping_wait_count': self.early_stopping.wait_count,
                    'early_stopping_best_epoch': self.early_stopping.best_epoch,
                    'early_stopping_best_model_state': self.early_stopping.best_model_state
                })
            
            # Save with temporary file to prevent corruption
            checkpoint_file = checkpoint_dir / "pytorch_model.pt"
            temp_file = checkpoint_dir / "pytorch_model.pt.tmp"
            
            # Save to temporary file first
            torch.save(checkpoint_data, temp_file)
            
            # Rename to final file (atomic operation)
            temp_file.rename(checkpoint_file)
            
            logger.info(f"Checkpoint saved at step {self.global_step}")

            # Prune old checkpoints if save_total_limit is set
            try:
                limit = int(self.config.get('training.save_total_limit', 0))
            except Exception:
                limit = 0
            if limit and limit > 0:
                self._prune_checkpoints(limit)
            
        except Exception as e:
            logger.error(f"Failed to save checkpoint at step {self.global_step}: {e}")
            # Clean up partial files
            for file in [checkpoint_dir / "pytorch_model.pt", checkpoint_dir / "pytorch_model.pt.tmp"]:
                if file.exists():
                    try:
                        file.unlink()
                    except:
                        pass
            # Continue training without checkpoint
            logger.warning("Continuing training without checkpoint...")

    def _prune_checkpoints(self, limit: int):
        """Delete older checkpoints to enforce a maximum number kept.

        Keeps the most recent `limit` checkpoint-* directories based on step number.
        """
        try:
            ckpt_parent = self.output_dir
            if not ckpt_parent.exists():
                return

            # Collect checkpoint-* directories with parsable step numbers
            ckpts = []
            for p in ckpt_parent.iterdir():
                if p.is_dir() and p.name.startswith('checkpoint-'):
                    try:
                        step_str = p.name.split('-', 1)[1]
                        step = int(step_str)
                        ckpts.append((step, p))
                    except Exception:
                        continue

            if len(ckpts) <= limit:
                return

            # Sort by step ascending (oldest first)
            ckpts.sort(key=lambda x: x[0])
            to_delete = ckpts[0: max(0, len(ckpts) - limit)]

            import shutil
            for step, path in to_delete:
                try:
                    shutil.rmtree(path)
                    logger.info(f"Pruned old checkpoint: {path.name}")
                except Exception as e:
                    logger.warning(f"Failed to prune checkpoint {path}: {e}")
        except Exception as e:
            logger.warning(f"Checkpoint pruning skipped due to error: {e}")
    
    def _save_best_model(self):
        """Save the best model."""
        best_dir = self.output_dir / "best_model"
        best_dir.mkdir(exist_ok=True)
        
        self.model.save_model(best_dir)
        logger.info(f"Best model saved (WER: {self.best_wer:.4f})")
    
    def _save_final_model(self):
        """Save the final model."""
        final_dir = self.output_dir / "final_model"
        final_dir.mkdir(exist_ok=True)
        
        self.model.save_model(final_dir)
        logger.info("Final model saved")

    def load_checkpoint(self, checkpoint_path: Path):
        """Load training checkpoint and restore all training state."""
        checkpoint_file = checkpoint_path / "pytorch_model.pt"

        if not checkpoint_file.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_file}")

        try:
            checkpoint = torch.load(checkpoint_file, map_location=self.device)

            # Load model state
            self.model.model.load_state_dict(checkpoint['model_state_dict'])

            # Load optimizer state
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

            # Restore training progress
            self.global_step = checkpoint['global_step']
            self.epoch = checkpoint['epoch']
            self.best_wer = checkpoint.get('best_wer', float('inf'))
            self.best_cer = checkpoint.get('best_cer', float('inf'))

            # Restore scheduler state if it exists
            if self.scheduler is not None and 'scheduler_state_dict' in checkpoint:
                self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
                logger.info("Learning rate scheduler state restored")

            # Restore gradient norm history if it exists
            if 'grad_norm_history' in checkpoint:
                self.grad_norm_history = checkpoint['grad_norm_history']

            # Restore early stopping state if it exists
            if self.early_stopping and 'early_stopping_best_score' in checkpoint:
                self.early_stopping.best_score = checkpoint['early_stopping_best_score']
                self.early_stopping.wait_count = checkpoint['early_stopping_wait_count']
                self.early_stopping.best_epoch = checkpoint['early_stopping_best_epoch']
                self.early_stopping.best_model_state = checkpoint.get('early_stopping_best_model_state')
                logger.info(f"Early stopping state restored - best score: {self.early_stopping.best_score:.4f}")

            # Restore LR anchor-related state
            self.lr_anchor_active = checkpoint.get('lr_anchor_active', getattr(self, 'lr_anchor_active', False))
            self.best_metric_lr = checkpoint.get('best_metric_lr', getattr(self, 'best_metric_lr', None))
            self.lr_dynamic_enabled = checkpoint.get('lr_dynamic_enabled', getattr(self, 'lr_dynamic_enabled', True))
            if self.lr_anchor_active:
                # Ensure scheduler/warmup are off if we resume anchored
                self.scheduler = None
                self.warmup_steps = 0

            current_lr = self._get_current_lr()
            logger.info(f"✅ Checkpoint loaded from step {self.global_step}, epoch {self.epoch}")
            logger.info(f"📊 Restored state - Best WER: {self.best_wer:.4f}, Best CER: {self.best_cer:.4f}, LR: {current_lr:.2e}")

        except Exception as e:
            logger.error(f"❌ Failed to load checkpoint: {e}")
            raise

    def load_best_model_for_continued_training(self, model_dir: Path):
        """Load best model weights for continued training (without training state).

        Use this when you want to continue training from the best model but start fresh
        with optimizer state and epoch counting. For full checkpoint resuming, use load_checkpoint().
        """
        best_model_dir = model_dir / "best_model"

        if not best_model_dir.exists():
            raise FileNotFoundError(f"Best model directory not found: {best_model_dir}")

        # Load model using WhisperModel's load method
        self.model.load_model(best_model_dir)

        # Reset training state for fresh start
        self.epoch = 0
        self.global_step = 0
        # Keep best scores to continue improving from the loaded model's performance
        logger.info(f"✅ Best model loaded from {best_model_dir}")
        logger.info("🔄 Training state reset for continued training")

    def evaluate(self, eval_dataloader: DataLoader) -> Dict[str, Any]:
        """Evaluate the model on test data (LibriSpeech pattern)."""
        return self._evaluate(eval_dataloader)


# Note: Class is now simply called WhisperTrainer (native implementation)