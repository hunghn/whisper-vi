"""Pure native OpenAI Whisper model for Vietnamese fine-tuning."""

import logging
import torch
import whisper
from pathlib import Path
from typing import Optional, Dict, Any

logger = logging.getLogger(__name__)


class WhisperModel:
    """Pure native OpenAI Whisper model wrapper."""

    def __init__(self, model_size: str = "base"):
        """Initialize with model size (tiny, base, small, medium, large)."""
        self.model_size = model_size
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")

        # Load the native whisper model
        logger.info(f"Loading native Whisper {model_size} model...")
        self.model = whisper.load_model(model_size, device=self.device)
        
        # Access the model's components directly
        self.encoder = self.model.encoder
        self.decoder = self.model.decoder
        self.tokenizer = whisper.tokenizer.get_tokenizer(
            multilingual=True,  # Multiple language support
            language="vi",      # Language selection: Vietnamese language code
            task="transcribe"   # Task specification
        )
        
        logger.info(f"✅ Native Whisper {model_size} model loaded on {self.device}")

    def transcribe(self, audio_path: str) -> str:
        """Transcribe audio using native OpenAI whisper."""
        result = self.model.transcribe(
            audio_path,
            language="vi",
            task="transcribe"
        )
        return result["text"].strip()

    def transcribe_from_features(self, input_features) -> str:
        """Transcribe from precomputed input features."""
        import numpy as np
        
        # Convert numpy array to tensor if needed
        if isinstance(input_features, np.ndarray):
            input_features = torch.tensor(input_features, dtype=torch.float32)
        
        # Ensure proper shape and device
        if len(input_features.shape) == 2:
            input_features = input_features.unsqueeze(0)  # Add batch dimension
        
        input_features = input_features.to(self.device)
        
        # Use Whisper's decode method directly
        options = whisper.DecodingOptions(
            language="vi",
            task="transcribe",
            without_timestamps=True
        )
        
        with torch.no_grad():
            result = whisper.decode(self.model, input_features, options)
            
            # Handle different result types from whisper.decode
            if hasattr(result, 'text'):
                return result.text.strip()
            elif isinstance(result, list) and len(result) > 0:
                if hasattr(result[0], 'text'):
                    return result[0].text.strip()
            
            # Fallback: use tokenizer to decode
            generated_tokens = self.generate(input_features, max_length=448)
            if len(generated_tokens) > 0:
                tokens = generated_tokens[0].cpu().numpy()
                # Remove special tokens for clean text
                clean_tokens = []
                for token in tokens:
                    if token not in [self.tokenizer.sot, self.tokenizer.eot, 
                                   self.tokenizer.language_token, self.tokenizer.transcribe,
                                   self.tokenizer.no_timestamps]:
                        clean_tokens.append(token)
                return self.tokenizer.decode(clean_tokens).strip()
            
            return ""

    # Classic Transformer Seq2Seq
    def forward(self, input_features: torch.Tensor, labels: Optional[torch.Tensor] = None):
        """Forward pass for training."""
        # Encoder-Decoder architecture
        # Encode audio features
        encoder_outputs = self.encoder(input_features)  # Transformer Encoder
        
        if labels is not None:
            # Training mode - compute loss
            # Shift labels for next-token prediction (classic seq2seq)
            decoder_input_ids = labels[:, :-1] # Input sequence
            decoder_target_ids = labels[:, 1:] # Target sequence (shifted)
            
            # Create loss mask to ignore padding tokens
            # Find original sequence lengths (before padding with EOT)
            eot_token_id = self.tokenizer.eot
            loss_mask = torch.ones_like(decoder_target_ids, dtype=torch.bool)
            
            # For each sequence, mask out padding after the first EOT token
            for batch_idx in range(decoder_target_ids.shape[0]):
                seq = decoder_target_ids[batch_idx]
                # Find the first occurrence of EOT (end of actual sequence)
                eot_positions = torch.where(seq == eot_token_id)[0]
                if len(eot_positions) > 0:
                    # Mask everything after the first EOT token
                    first_eot_pos = eot_positions[0].item()
                    loss_mask[batch_idx, first_eot_pos+1:] = False
            
            # Forward through decoder
            # Transformer Decoder
            decoder_outputs = self.decoder(decoder_input_ids, encoder_outputs)
            
            # Apply mask to targets (set masked positions to -100 for CrossEntropyLoss)
            masked_targets = decoder_target_ids.clone()
            masked_targets[~loss_mask] = -100
            
            # Compute loss
            loss_fct = torch.nn.CrossEntropyLoss(ignore_index=-100)
            loss = loss_fct(
                decoder_outputs.view(-1, decoder_outputs.size(-1)),
                masked_targets.reshape(-1)
            )
            
            return type('ModelOutput', (), {
                'loss': loss,
                'logits': decoder_outputs,
                'encoder_hidden_states': encoder_outputs
            })()
        else:
            # Inference mode
            return type('ModelOutput', (), {
                'encoder_hidden_states': encoder_outputs
            })()

    def _validate_decoding_result(self, result, tokens: list, 
                                  compression_threshold: float,
                                  logprob_threshold: float,
                                  min_tokens: int) -> bool:
        """Validate decoding result using Whisper paper heuristics (Section 2.3).
        
        Args:
            result: DecodingResult from whisper.decode()
            tokens: Generated token IDs
            compression_threshold: Maximum allowed compression ratio (paper uses 2.4)
            logprob_threshold: Minimum average log probability (paper uses -1.0)
            min_tokens: Minimum number of tokens required (excluding special tokens)
        
        Returns:
            True if result passes all validation criteria
        """
        # Count only content tokens (exclude special tokens)
        special_tokens = {
            self.tokenizer.sot,
            self.tokenizer.eot,
            self.tokenizer.sot_prev,
            self.tokenizer.sot_lm,
            self.tokenizer.no_speech,
            self.tokenizer.no_timestamps,
            self.tokenizer.timestamp_begin
        }
        
        # Add language token if it exists
        if hasattr(self.tokenizer, 'language_token'):
            special_tokens.add(self.tokenizer.language_token)
        
        # Add task tokens
        if hasattr(self.tokenizer, 'transcribe'):
            special_tokens.add(self.tokenizer.transcribe)
        if hasattr(self.tokenizer, 'translate'):
            special_tokens.add(self.tokenizer.translate)
        
        # Count content tokens only
        content_tokens = [t for t in tokens if t not in special_tokens]
        
        if len(content_tokens) < min_tokens:
            logger.debug(f"Validation failed: only {len(content_tokens)} content tokens (min: {min_tokens})")
            return False

        # If result doesn't have quality metrics, accept it
        # (older whisper versions may not have these attributes)
        if not hasattr(result, 'compression_ratio') or not hasattr(result, 'avg_logprob'):
            return True

        # Check compression ratio (detect repetition/gibberish)
        if result.compression_ratio > compression_threshold:
            logger.debug(f"Validation failed: compression_ratio {result.compression_ratio:.2f} > {compression_threshold}")
            return False

        # Check average log probability (detect low confidence)
        if result.avg_logprob < logprob_threshold:
            logger.debug(f"Validation failed: avg_logprob {result.avg_logprob:.2f} < {logprob_threshold}")
            return False

        return True

    def generate(self, input_features: torch.Tensor, max_length: int = 448,
                 num_beams: int = 1, temperature_config: Optional[Dict[str, Any]] = None, **kwargs) -> torch.Tensor:
        """Generate transcription tokens with optional temperature fallback.
        
        Args:
            input_features: Mel spectrogram features (B, n_mels, n_frames)
            max_length: Maximum sequence length
            num_beams: Beam search width (from config: training.generation_num_beams)
            temperature_config: Temperature fallback configuration dict with keys:
                - enabled: bool (default False)
                - temperatures: List[float] (default [0.0])
                - compression_ratio_threshold: float (default 2.4)
                - logprob_threshold: float (default -1.0)
                - min_tokens: int (default 3)
        
        Notes:
            Temperature fallback (Whisper paper Section 2.3): 
            When enabled, tries temperatures [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
            and stops at first valid output (compression ratio < 2.4, logprob > -1.0)
        """
        # Parse temperature fallback config
        temp_config = temperature_config or {}
        use_temp_fallback = temp_config.get('enabled', False)
        temperatures = temp_config.get('temperatures', [0.0])
        compression_threshold = temp_config.get('compression_ratio_threshold', 2.4)
        logprob_threshold = temp_config.get('logprob_threshold', -1.0)
        min_tokens = temp_config.get('min_tokens', 3)
        
        # Forward-compatibility: accept and ignore HF-style kwargs
        if 'max_new_tokens' in kwargs and kwargs['max_new_tokens'] is not None:
            try:
                max_length = int(kwargs['max_new_tokens'])
            except Exception:
                pass

        # Ensure 3D tensor (B, n_mels, n_frames)
        if input_features.dim() == 2:
            input_features = input_features.unsqueeze(0)

        # Ensure input features are on the same device as the model
        # and in float32 (whisper expects float mel spectrograms)
        if input_features.dtype != torch.float32:
            input_features = input_features.float()
        input_features = input_features.to(self.device)

        # OpenAI whisper.decode expects a single spectrogram of shape (80, n_frames)
        # We decode per-sample when batch_size > 1
        batch_size = input_features.shape[0]
        all_tokens: list[list[int]] = []

        for b in range(batch_size):
            mel = input_features[b]

            # Safety: ensure 2D shape (80, frames)
            if mel.dim() != 2:
                mel = mel.squeeze()
                if mel.dim() != 2:
                    logger.error(f"Unexpected mel shape for decode: {mel.shape}; returning empty tokens")
                    all_tokens.append([self.tokenizer.eot] * max_length)
                    continue

            best_tokens = []
            found_valid = False
            last_result = None
            last_tokens = []

            # Try each temperature until we get a valid result
            for temp in temperatures:
                try:
                    # Use beam search only at temperature 0.0 (greedy decoding)
                    # For temp > 0, use sampling instead of beam search
                    options = whisper.DecodingOptions(
                        language="vi",
                        task="transcribe",
                        beam_size=num_beams if (num_beams > 1 and temp == 0.0) else None,
                        temperature=temp,
                        without_timestamps=True,
                        fp16=torch.cuda.is_available()
                    )

                    result = whisper.decode(self.model, mel, options)

                    # Extract tokens from result
                    if hasattr(result, 'tokens') and result.tokens is not None:
                        tokens = list(result.tokens)
                    elif hasattr(result, 'text') and result.text:
                        tokens = self.tokenizer.encode(result.text)
                    else:
                        tokens = []

                    # Keep track of last attempt
                    last_result = result
                    last_tokens = tokens

                    # Validate result if temperature fallback is enabled
                    if use_temp_fallback:
                        is_valid = self._validate_decoding_result(
                            result, tokens, 
                            compression_threshold, 
                            logprob_threshold, 
                            min_tokens
                        )
                        
                        if is_valid:
                            best_tokens = tokens
                            found_valid = True
                            if temp > 0.0:  # Log only when fallback actually used
                                logger.debug(f"Batch {b}: Valid result at temperature {temp:.1f}")
                            break
                    else:
                        # Without fallback, use first result
                        best_tokens = tokens
                        found_valid = True
                        break

                except Exception as e:
                    logger.warning(f"Batch {b}, temp {temp:.1f}: decode failed - {e}")
                    continue

            # If no valid result found after all temperatures, use last attempt anyway
            if not found_valid:
                if last_tokens:
                    best_tokens = last_tokens
                    logger.debug(f"Batch {b}: Using last attempt despite validation failure "
                               f"(tokens: {len(last_tokens)}, "
                               f"compression: {getattr(last_result, 'compression_ratio', 'N/A')}, "
                               f"logprob: {getattr(last_result, 'avg_logprob', 'N/A')})")
                else:
                    logger.warning(f"Batch {b}: No valid result after temperature fallback")
                    best_tokens = []

            # Pad/truncate to fixed length for downstream code (trainer expects rectangular tensor)
            if len(best_tokens) > max_length:
                best_tokens = best_tokens[:max_length]
            else:
                best_tokens = best_tokens + [self.tokenizer.eot] * (max_length - len(best_tokens))

            all_tokens.append(best_tokens)

        return torch.tensor(all_tokens, dtype=torch.long)


    def get_model_size_info(self) -> Dict[str, Any]:
        """Get model information."""
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        param_size_mb = total_params * 4 / (1024 * 1024)

        return {
            'model_name': f"openai/whisper-{self.model_size}",
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'parameter_size_mb': param_size_mb,
            'device': str(self.device)
        }

    def prepare_for_training(self, freeze_encoder: bool = False):
        """Prepare model for training."""
        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False
            logger.info("Encoder weights frozen")

        for param in self.decoder.parameters():
            param.requires_grad = True
        logger.info("Model prepared for training")

    def save_model(self, save_directory: Path):
        """Save the native model with error handling."""
        try:
            save_directory.mkdir(parents=True, exist_ok=True)
            
            # Check available disk space
            import shutil
            free_space = shutil.disk_usage(save_directory).free
            logger.debug(f"Available disk space: {free_space / 1024**3:.2f} GB")
            
            if free_space < 1 * 1024**3:  # Less than 1GB free
                raise RuntimeError(f"Insufficient disk space ({free_space / 1024**3:.2f} GB)")
            
            # Create model data
            model_data = {
                'model_state_dict': self.model.state_dict(),
                'model_size': self.model_size,
                'dims': self.model.dims.__dict__
            }
            
            # Save with temporary file
            model_file = save_directory / "pytorch_model.bin"
            temp_file = save_directory / "pytorch_model.bin.tmp"
            
            # Save to temporary file first
            torch.save(model_data, temp_file)
            
            # Rename to final file (atomic operation)
            temp_file.rename(model_file)
            
            logger.info(f"✅ Native model saved to {save_directory}")
            
        except Exception as e:
            logger.error(f"Failed to save model to {save_directory}: {e}")
            # Clean up partial files
            for file in [save_directory / "pytorch_model.bin", save_directory / "pytorch_model.bin.tmp"]:
                if file.exists():
                    try:
                        file.unlink()
                    except:
                        pass
            raise

    def load_model(self, save_directory: Path):
        """Load a saved native model."""
        checkpoint_path = save_directory / "pytorch_model.bin"
        
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Model checkpoint not found: {checkpoint_path}")
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        logger.info(f"✅ Native model loaded from {save_directory}")

    # Backward compatibility alias and enhanced loader
    def load_weights(self,
                     path: Path,
                     strict: bool = False,
                     prefer_best_final: bool = True) -> "WhisperModel":
        """Load fine-tuned weights from a model directory or checkpoint.

        Supports the following path forms:
        1. Directory containing 'pytorch_model.bin' (produced by save_model)
           e.g. /.../best_model or /.../final_model
        2. Parent training run directory containing subdirs 'best_model/' or 'final_model/'
           e.g. /.../whisper_vietnamese_20251108_123456
        3. Checkpoint directory containing 'pytorch_model.pt' (trainer checkpoint with optimizer state)
           e.g. /.../checkpoint-500
        4. Direct path to a file ('pytorch_model.bin' or 'pytorch_model.pt')

        Args:
            path: Path pointing to a directory or file.
            strict: Whether to enforce strict state_dict loading. Default False to allow loading partial weights.
            prefer_best_final: When given a parent run dir, try 'best_model' then 'final_model'.

        Returns:
            self (for chaining)
        """
        path = Path(path)

        # If user passed a parent run directory, attempt to drill down
        if path.is_dir():
            # Direct model directory (contains pytorch_model.bin)
            direct_bin = path / "pytorch_model.bin"
            direct_pt = path / "pytorch_model.pt"

            # Case: parent run directory containing best_model/final_model
            if prefer_best_final and not direct_bin.exists() and not direct_pt.exists():
                candidates = [path / "best_model", path / "final_model"]
                for c in candidates:
                    if (c / "pytorch_model.bin").exists():
                        path = c / "pytorch_model.bin"
                        break
                    if (c / "pytorch_model.pt").exists():
                        path = c / "pytorch_model.pt"
                        break
                else:
                    # Fall back to any checkpoint-* directory with highest step
                    ckpts = []
                    for d in path.iterdir():
                        if d.is_dir() and d.name.startswith("checkpoint-"):
                            f = d / "pytorch_model.pt"
                            if f.exists():
                                try:
                                    step = int(d.name.split('-', 1)[1])
                                except Exception:
                                    step = -1
                                ckpts.append((step, f))
                    if ckpts:
                        ckpts.sort(key=lambda x: x[0], reverse=True)
                        path = ckpts[0][1]
                    else:
                        raise FileNotFoundError(
                            f"No model weights found under {path}. Expected best_model/, final_model/ or checkpoint-*/"
                        )
            else:
                # Directory directly containing file
                if direct_bin.exists():
                    path = direct_bin
                elif direct_pt.exists():
                    path = direct_pt
                else:
                    raise FileNotFoundError(f"No model file found in directory {path}")

        # At this point path should be a file
        if not path.is_file():
            raise FileNotFoundError(f"Weight file not found: {path}")

        # Determine file type
        is_checkpoint = path.name.endswith(".pt")
        logger.info(f"🔄 Loading weights from {'checkpoint' if is_checkpoint else 'model file'}: {path}")

        data = torch.load(path, map_location=self.device)
        state_dict = data.get('model_state_dict') if isinstance(data, dict) else None
        if state_dict is None:
            # Might be a raw state_dict saved directly
            if isinstance(data, dict):
                # Heuristic: if keys look like encoder.* / decoder.*
                probable_keys = [k for k in data.keys() if k.startswith('encoder.') or k.startswith('decoder.')]
                if probable_keys:
                    state_dict = data
        if state_dict is None:
            raise ValueError(f"Loaded file does not contain a model_state_dict: {path}")

        # Load state dict with error handling
        try:
            missing, unexpected = self.model.load_state_dict(state_dict, strict=strict)
            
            if missing:
                logger.warning(f"⚠️  Missing keys when loading weights ({len(missing)} keys):")
                for key in missing[:10]:  # Show first 10
                    logger.warning(f"  - {key}")
                if len(missing) > 10:
                    logger.warning(f"  ... and {len(missing) - 10} more")
                    
            if unexpected:
                logger.warning(f"⚠️  Unexpected keys in state_dict ({len(unexpected)} keys):")
                for key in unexpected[:10]:  # Show first 10
                    logger.warning(f"  - {key}")
                if len(unexpected) > 10:
                    logger.warning(f"  ... and {len(unexpected) - 10} more")
                    
        except RuntimeError as e:
            if strict:
                logger.error(f"❌ Failed to load weights with strict=True: {e}")
                logger.info("💡 Try setting strict=False in load_weights() or use --no-strict flag")
                raise
            else:
                raise

        logger.info("✅ Weights loaded successfully")
        return self

    def parameters(self):
        """Return model parameters for optimizer."""
        return self.model.parameters()

    def train(self):
        """Set model to training mode."""
        self.model.train()

    def eval(self):
        """Set model to evaluation mode."""
        self.model.eval()

    def to(self, device):
        """Move model to device."""
        self.model = self.model.to(device)
        self.device = device
        return self


def load_whisper_model(model_size: str = "base") -> WhisperModel:
    """Load a native Whisper model."""
    return WhisperModel(model_size)


def select_model_size_by_memory() -> str:
    """Select model size based on GPU memory."""
    if not torch.cuda.is_available():
        return "tiny"

    gpu_memory_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)

    if gpu_memory_gb >= 20:
        return "medium"
    elif gpu_memory_gb >= 12:
        return "small"
    elif gpu_memory_gb >= 8:
        return "base"
    else:
        return "tiny"