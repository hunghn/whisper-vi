"""Dataset creation and management for Vietnamese Whisper training."""

import logging
import random
from pathlib import Path
from typing import Dict, List, Any

import numpy as np
import torch
import torchaudio
import torchaudio.functional as AF
from torch.utils.data import DataLoader, ConcatDataset
import whisper
from .preprocessing import VietnameseTextNormalizer

try:
    from ..config.config_loader import ConfigLoader
    from .download import DataDownloader
except ImportError:
    # Fallback for when running scripts from root directory
    from config.config_loader import ConfigLoader
    from data.download import DataDownloader

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Note: Keep module logging at module default; adjust via config if needed.

# Module-level cached config loader for lightweight access inside collate
_CFG = None
def _get_cfg():
    global _CFG
    if _CFG is None:
        try:
            _CFG = ConfigLoader()
        except Exception:
            # Fallback for running from project root
            from config.config_loader import ConfigLoader as _CL
            _CFG = _CL()
    return _CFG


class SpecAugment:
    """SpecAugment implementation for Whisper log-mel spectrograms.

    Based on SpecAugment: A Simple Data Augmentation Method for ASR (Park et al., 2019)
    Adapted for Whisper's 80-channel log-mel spectrograms.
    """

    def __init__(self,
                 freq_mask_param: int = 30,
                 time_mask_param: int = 40,
                 num_freq_masks: int = 2,
                 num_time_masks: int = 2,
                 enabled: bool = True):
        """
        Args:
            freq_mask_param: Maximum frequency mask size (F parameter)
            time_mask_param: Maximum time mask size (T parameter)
            num_freq_masks: Number of frequency masks to apply (mF parameter)
            num_time_masks: Number of time masks to apply (mT parameter)
            enabled: Whether SpecAugment is enabled
        """
        self.freq_mask_param = freq_mask_param
        self.time_mask_param = time_mask_param
        self.num_freq_masks = num_freq_masks
        self.num_time_masks = num_time_masks
        self.enabled = enabled

        # Ensure parameters don't exceed Whisper's dimensions
        self.freq_mask_param = min(freq_mask_param, 80)  # Whisper has 80 mel bins
        self.time_mask_param = min(time_mask_param, 3000)  # Whisper has max 3000 time steps

    def __call__(self, mel_spectrogram: np.ndarray) -> np.ndarray:
        """Apply SpecAugment to a log-mel spectrogram.

        Args:
            mel_spectrogram: Input spectrogram of shape (80, time_steps)

        Returns:
            Augmented spectrogram of same shape
        """
        if not self.enabled:
            return mel_spectrogram

        # Convert to tensor for easier manipulation
        spec = torch.from_numpy(mel_spectrogram.copy())
        n_mels, n_frames = spec.shape

        # Apply frequency masking
        for _ in range(self.num_freq_masks):
            f = np.random.randint(0, min(self.freq_mask_param, n_mels))
            if f > 0:
                f0 = np.random.randint(0, n_mels - f)
                spec[f0:f0 + f, :] = 0

        # Apply time masking
        for _ in range(self.num_time_masks):
            t = np.random.randint(0, min(self.time_mask_param, n_frames))
            if t > 0:
                t0 = np.random.randint(0, n_frames - t)
                spec[:, t0:t0 + t] = 0

        return spec.numpy()

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> 'SpecAugment':
        """Create SpecAugment from configuration dictionary."""
        return cls(
            freq_mask_param=config.get('freq_mask_param', 30),
            time_mask_param=config.get('time_mask_param', 40),
            num_freq_masks=config.get('num_freq_masks', 2),
            num_time_masks=config.get('num_time_masks', 2),
            enabled=config.get('enabled', True)
        )


def apply_bpe_dropout(tokenizer, text: str, dropout_rate: float = 0.1) -> List[int]:
    """Apply BPE dropout for subword regularization.

    BPE dropout randomly drops some merge operations during encoding,
    leading to different subword segmentations for the same text.
    This improves model robustness and generalization.

    Args:
        tokenizer: Whisper tokenizer
        text: Input text to encode
        dropout_rate: Probability of dropping each merge operation (0.0-1.0)

    Returns:
        List of token IDs with BPE dropout applied
    """
    if dropout_rate <= 0.0:
        # No dropout, use standard encoding
        return tokenizer.encode(text)

    # For Whisper's tiktoken-based tokenizer, we simulate BPE dropout
    # by encoding the text multiple times with character-level perturbations
    # and selecting the result that introduces most variability

    # Method 1: Character-level augmentation (simple approach for tiktoken)
    # We can't directly access BPE merge operations in tiktoken, so we use
    # character-level dropout as an approximation
    if random.random() < dropout_rate:
        # Apply character-level dropout to simulate BPE variability
        chars = list(text)
        # Randomly drop some characters (very conservative rate)
        char_dropout_rate = min(dropout_rate * 0.1, 0.02)  # Much lower than BPE dropout
        filtered_chars = [c for c in chars if random.random() > char_dropout_rate]
        augmented_text = ''.join(filtered_chars)

        # If text becomes too short, fallback to original
        if len(augmented_text.strip()) < len(text.strip()) * 0.8:
            augmented_text = text

        return tokenizer.encode(augmented_text)
    else:
        return tokenizer.encode(text)


class VietnameseASR(torch.utils.data.Dataset):
    """
    Vietnamese ASR dataset wrapper following PyTorch/torchaudio patterns.
    Supports VIVOS, FOSD, and Common Voice datasets with automatic download.
    """

    SUPPORTED_DATASETS = ["vivos", "fosd", "vinai", "viet_bud500", "viet_vlsp", "vlsp_ademax"]
    SUPPORTED_SPLITS = ["train", "test"]

    def __init__(self, dataset="vivos", split="train", device=None, root="data", download=False):
        """Initialize Vietnamese ASR dataset.

        Args:
            dataset: Dataset name ("vivos", "fosd", "viet_bud500", "vinai", "viet_vlsp", "vlsp_ademax")
            split: Dataset split ("train" or "test")
            device: Device to load tensors to (auto-detected if None)
            root: Root directory where dataset is stored/downloaded
            download: If True, download dataset if not found
        """
        # Validate parameters
        if dataset.lower() not in self.SUPPORTED_DATASETS:
            raise ValueError(f"Invalid dataset '{dataset}'. Supported: {self.SUPPORTED_DATASETS}")

        if split not in self.SUPPORTED_SPLITS:
            raise ValueError(f"Invalid split '{split}'. Supported: {self.SUPPORTED_SPLITS}")

        self.dataset = dataset.lower()
        self.split = split
        self.device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.root = Path(root)
        self._download = download

        # Check if dataset exists, download if requested
        if not self._dataset_exists():
            if download:
                logger.info(f"Dataset {dataset} not found at {self.root}. Downloading...")
                self._download_dataset()
            else:
                raise RuntimeError(
                    f"Dataset {dataset} not found at {self.root}. "
                    f"Set download=True to download automatically."
                )
        else:
            logger.info(f"Dataset {dataset} found at {self.root / self.dataset}")

        # Load dataset metadata based on dataset type
        self._load_metadata()

    def __len__(self):
        return len(self._metadata)

    def __getitem__(self, item):
        """Get a sample from the dataset.

        Args:
            item: Sample index

        Returns:
            Tuple of (mel_spectrogram, text)
            - mel_spectrogram: torch.Tensor of shape (80, 3000)
            - text: str (Vietnamese transcript)
        """
        metadata = self._metadata[item]

        # Load audio file
        waveform, sample_rate = self._load_audio(metadata['audio_path'])

        # Ensure mono
        if waveform.dim() == 2 and waveform.size(0) > 1:
            # Average channels to mono
            waveform = waveform.mean(dim=0, keepdim=True)

        # Resample to 16kHz if needed
        target_sr = 16000
        if sample_rate != target_sr:
            try:
                waveform = AF.resample(waveform, sample_rate, target_sr)
                sample_rate = target_sr
            except Exception as e:
                # Fallback to librosa if torchaudio.functional fails for any reason
                try:
                    import librosa
                    y = waveform.squeeze(0).cpu().numpy()
                    y_rs = librosa.resample(y, orig_sr=sample_rate, target_sr=target_sr)
                    waveform = torch.from_numpy(y_rs).unsqueeze(0)
                    sample_rate = target_sr
                except Exception as e2:
                    raise RuntimeError(f"Failed to resample audio from {sample_rate}Hz to {target_sr}Hz: {e} / {e2}")

        # Final guard
        if sample_rate != target_sr:
            raise AssertionError(f"Expected 16kHz, got {sample_rate}Hz after resampling")

        # Convert to the format Whisper expects (flatten to 1D)
        audio = waveform.flatten()

        # Pad or trim to 30 seconds using Whisper
        audio = whisper.pad_or_trim(audio).to(self.device)

        # Generate mel spectrogram using Whisper
        mel = whisper.log_mel_spectrogram(audio)

        return (mel, metadata['transcript'])

    def get_metadata(self, index: int):
        """Get metadata for a sample without loading audio.

        Args:
            index: Sample index

        Returns:
            Dictionary with sample metadata
        """
        return self._metadata[index].copy()

    def _dataset_exists(self) -> bool:
        """Check if dataset exists in the root directory."""
        dataset_path = self.root / self.dataset
        return dataset_path.exists() and dataset_path.is_dir()

    def _download_dataset(self):
        """Download dataset if not already present using DataDownloader.
        
        This method creates a DataDownloader instance and delegates to the appropriate
        download method. All download logic is centralized in download.py for easier maintenance.
        """
        # Create minimal config for download
        config = ConfigLoader()
        config.config = {'data': {'raw_data_dir': str(self.root)}}

        # Create downloader instance
        downloader = DataDownloader(config)

        # Map dataset name to downloader method
        download_methods = {
            'vivos': downloader.download_vivos_dataset,
            'fosd': downloader.download_fosd_dataset,
            'vinai': downloader.download_vinai_dataset,
            'viet_bud500': downloader.download_viet_bud500_dataset,
            'viet_vlsp': downloader.download_viet_vlsp_dataset,
            'vlsp_ademax': downloader.download_vlsp_ademax_dataset,
        }

        if self.dataset not in download_methods:
            raise ValueError(f"Download not supported for dataset: {self.dataset}")

        # Execute download
        try:
            logger.info(f"Downloading {self.dataset} dataset to {self.root}")
            download_methods[self.dataset](force_download=False)
            logger.info(f"✅ {self.dataset} dataset downloaded successfully")
        except Exception as e:
            logger.error(f"Failed to download {self.dataset} dataset: {e}")
            raise

    def _load_metadata(self):
        """Load and parse Vietnamese ASR dataset metadata."""
        if self.dataset == "vivos":
            self._load_vivos_metadata()
        elif self.dataset == "fosd":
            self._load_fosd_metadata()
        elif self.dataset == "common_voice":
            self._load_common_voice_metadata()
        elif self.dataset == "vinai":
            self._load_vinai_metadata()
        elif self.dataset == "viet_bud500":
            self._load_viet_bud500_metadata()
        elif self.dataset == "viet_vlsp":
            self._load_viet_vlsp_metadata()
        elif self.dataset == "vlsp_ademax":
            self._load_vlsp_ademax_metadata()
        else:
            raise ValueError(f"Unsupported dataset: {self.dataset}")

        logger.info(f"Loaded {len(self._metadata)} samples for {self.dataset} {self.split} split")

    def _load_vivos_metadata(self):
        """Load VIVOS dataset metadata."""
        dataset_dir = self.root / 'vivos'
        split_dir = dataset_dir / self.split

        if not split_dir.exists():
            raise FileNotFoundError(
                f"VIVOS {self.split} split not found at {split_dir}. "
                f"Please download the dataset first."
            )

        # Load transcripts from prompts.txt
        prompts_file = split_dir / 'prompts.txt'
        if not prompts_file.exists():
            raise FileNotFoundError(f"Prompts file not found: {prompts_file}")

        transcripts = {}
        with open(prompts_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    # VIVOS format: file_id transcript_text
                    parts = line.split(' ', 1)
                    if len(parts) == 2:
                        file_id, text = parts
                        transcripts[file_id] = text

        # Find audio files in waves directory
        waves_dir = split_dir / 'waves'
        if not waves_dir.exists():
            raise FileNotFoundError(f"Waves directory not found: {waves_dir}")

        self._metadata = []

        # Process each speaker directory
        for speaker_dir in sorted(waves_dir.iterdir()):
            if not speaker_dir.is_dir():
                continue

            speaker_id = speaker_dir.name

            # Process audio files in speaker directory
            for audio_file in sorted(speaker_dir.glob('*.wav')):
                file_id = audio_file.stem

                # Check if we have transcript for this file
                if file_id not in transcripts:
                    logger.warning(f"No transcript found for {file_id}, skipping")
                    continue

                self._metadata.append({
                    'audio_path': audio_file,
                    'transcript': transcripts[file_id],
                    'speaker_id': speaker_id,
                    'file_id': file_id
                })

        if not self._metadata:
            raise ValueError(f"No valid samples found in {split_dir}")

    def _load_fosd_metadata(self):
        """Load FOSD dataset metadata (general VIVOS-like structure)."""
        dataset_dir = self.root / 'fosd'
        split_dir = dataset_dir / self.split

        if not split_dir.exists():
            raise FileNotFoundError(
                f"FOSD {self.split} split not found at {split_dir}. "
                f"Please download the dataset first."
            )

        # Load transcripts from prompts.txt
        prompts_file = split_dir / 'prompts.txt'
        if not prompts_file.exists():
            raise FileNotFoundError(f"Prompts file not found: {prompts_file}")

        transcripts = {}
        with open(prompts_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    # General format: file_id transcript_text
                    parts = line.split(' ', 1)
                    if len(parts) == 2:
                        file_id, text = parts
                        transcripts[file_id] = text

        # Find audio files in waves directory (flat, no speaker subdirs)
        waves_dir = split_dir / 'waves'
        if not waves_dir.exists():
            raise FileNotFoundError(f"Waves directory not found: {waves_dir}")

        self._metadata = []

        for audio_file in sorted(waves_dir.glob('*.wav')):
            file_id = audio_file.stem

            # Check if we have transcript for this file
            if file_id not in transcripts:
                logger.warning(f"No transcript found for {file_id}, skipping")
                continue

            # FOSD doesn't track speakers in normalized layout
            speaker_id = "fosd_speaker"

            self._metadata.append({
                'audio_path': audio_file,
                'transcript': transcripts[file_id],
                'speaker_id': speaker_id,
                'file_id': file_id
            })

        if not self._metadata:
            raise ValueError(f"No valid samples found in {split_dir}")

    def _load_common_voice_metadata(self):
        """Load Common Voice dataset metadata."""
        # TODO: Implement Common Voice dataset loading
        raise NotImplementedError("Common Voice dataset support not yet implemented")

    def _load_vinai_metadata(self):
        """Load VinAI VLSP 2020 dataset metadata."""
        dataset_dir = self.root / 'vinai'
        split_dir = dataset_dir / self.split

        if not split_dir.exists():
            raise FileNotFoundError(
                f"VinAI {self.split} split not found at {split_dir}. "
                f"Please download the dataset first."
            )

        # Load transcripts from prompts.txt
        prompts_file = split_dir / 'prompts.txt'
        if not prompts_file.exists():
            raise FileNotFoundError(f"Prompts file not found: {prompts_file}")

        transcripts = {}
        with open(prompts_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    # VinAI format: file_id transcript_text
                    parts = line.split(' ', 1)
                    if len(parts) == 2:
                        file_id, text = parts
                        transcripts[file_id] = text

        # Find audio files in waves directory
        waves_dir = split_dir / 'waves'
        if not waves_dir.exists():
            raise FileNotFoundError(f"Waves directory not found: {waves_dir}")

        self._metadata = []

        # Process audio files directly (no speaker subdirectories for VinAI)
        for audio_file in sorted(waves_dir.glob('*.wav')):
            file_id = audio_file.stem

            # Check if we have transcript for this file
            if file_id not in transcripts:
                logger.warning(f"No transcript found for {file_id}, skipping")
                continue

            # Extract speaker info from filename if available, otherwise use generic
            speaker_id = "vinai_speaker"  # VinAI doesn't have speaker info in the dataset

            self._metadata.append({
                'audio_path': audio_file,
                'transcript': transcripts[file_id],
                'speaker_id': speaker_id,
                'file_id': file_id
            })

        if not self._metadata:
            raise ValueError(f"No valid samples found in {split_dir}")

    def _load_viet_bud500_metadata(self):
        """Load viet_bud500 dataset metadata."""
        dataset_dir = self.root / 'viet_bud500'
        split_dir = dataset_dir / self.split

        if not split_dir.exists():
            raise FileNotFoundError(
                f"viet_bud500 {self.split} split not found at {split_dir}. "
                f"Please download the dataset first."
            )

        # Load transcripts from prompts.txt
        prompts_file = split_dir / 'prompts.txt'
        if not prompts_file.exists():
            raise FileNotFoundError(f"Prompts file not found: {prompts_file}")

        transcripts = {}
        with open(prompts_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    # Format: file_id transcript_text
                    parts = line.split(' ', 1)
                    if len(parts) == 2:
                        file_id, text = parts
                        transcripts[file_id] = text

        # Find audio files in waves directory
        waves_dir = split_dir / 'waves'
        if not waves_dir.exists():
            raise FileNotFoundError(f"Waves directory not found: {waves_dir}")

        self._metadata = []

        # Process audio files (flat structure, no speaker subdirectories)
        for audio_file in sorted(waves_dir.glob('*.wav')):
            file_id = audio_file.stem

            # Check if we have transcript for this file
            if file_id not in transcripts:
                logger.warning(f"No transcript found for {file_id}, skipping")
                continue

            # viet_bud500 doesn't have speaker information
            speaker_id = "viet_bud500_speaker"

            self._metadata.append({
                'audio_path': audio_file,
                'transcript': transcripts[file_id],
                'speaker_id': speaker_id,
                'file_id': file_id
            })

        if not self._metadata:
            raise ValueError(f"No valid samples found in {split_dir}")

    def _load_viet_vlsp_metadata(self):
        """Load viet_vlsp dataset metadata."""
        dataset_dir = self.root / 'viet_vlsp'
        split_dir = dataset_dir / self.split

        if not split_dir.exists():
            raise FileNotFoundError(
                f"viet_vlsp {self.split} split not found at {split_dir}. "
                f"Please download the dataset first."
            )

        # Load transcripts from prompts.txt
        prompts_file = split_dir / 'prompts.txt'
        if not prompts_file.exists():
            raise FileNotFoundError(f"Prompts file not found: {prompts_file}")

        transcripts = {}
        with open(prompts_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    # Format: file_id transcript_text
                    parts = line.split(' ', 1)
                    if len(parts) == 2:
                        file_id, text = parts
                        transcripts[file_id] = text

        # Find audio files in waves directory
        waves_dir = split_dir / 'waves'
        if not waves_dir.exists():
            raise FileNotFoundError(f"Waves directory not found: {waves_dir}")

        self._metadata = []

        # Process audio files (flat structure, no speaker subdirectories)
        for audio_file in sorted(waves_dir.glob('*.wav')):
            file_id = audio_file.stem

            # Check if we have transcript for this file
            if file_id not in transcripts:
                logger.warning(f"No transcript found for {file_id}, skipping")
                continue

            # viet_vlsp doesn't have speaker information
            speaker_id = "viet_vlsp_speaker"

            self._metadata.append({
                'audio_path': audio_file,
                'transcript': transcripts[file_id],
                'speaker_id': speaker_id,
                'file_id': file_id
            })

        if not self._metadata:
            raise ValueError(f"No valid samples found in {split_dir}")

    def _load_vlsp_ademax_metadata(self):
        """Load vlsp_ademax dataset metadata."""
        dataset_dir = self.root / 'vlsp_ademax'
        split_dir = dataset_dir / self.split

        if not split_dir.exists():
            raise FileNotFoundError(
                f"vlsp_ademax {self.split} split not found at {split_dir}. "
                f"Please download the dataset first."
            )

        # Load transcripts from prompts.txt
        prompts_file = split_dir / 'prompts.txt'
        if not prompts_file.exists():
            raise FileNotFoundError(f"Prompts file not found: {prompts_file}")

        transcripts = {}
        with open(prompts_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    # Format: file_id transcript_text
                    parts = line.split(' ', 1)
                    if len(parts) == 2:
                        file_id, text = parts
                        transcripts[file_id] = text

        # Find audio files in waves directory
        waves_dir = split_dir / 'waves'
        if not waves_dir.exists():
            raise FileNotFoundError(f"Waves directory not found: {waves_dir}")

        self._metadata = []

        # Process audio files (flat structure, no speaker subdirectories)
        for audio_file in sorted(waves_dir.glob('*.wav')):
            file_id = audio_file.stem

            # Check if we have transcript for this file
            if file_id not in transcripts:
                logger.warning(f"No transcript found for {file_id}, skipping")
                continue

            # vlsp_ademax doesn't have speaker information
            speaker_id = "vlsp_ademax_speaker"

            self._metadata.append({
                'audio_path': audio_file,
                'transcript': transcripts[file_id],
                'speaker_id': speaker_id,
                'file_id': file_id
            })

        if not self._metadata:
            raise ValueError(f"No valid samples found in {split_dir}")

    def _load_audio(self, audio_path: Path):
        """Load audio file using torchaudio.

        Args:
            audio_path: Path to audio file

        Returns:
            Tuple of (waveform, sample_rate)
        """
        try:
            import torchaudio
            waveform, sample_rate = torchaudio.load(audio_path)
            return waveform, sample_rate
        except ImportError:
            raise ImportError("torchaudio is required for audio loading")
        except Exception as e:
            raise RuntimeError(f"Failed to load audio from {audio_path}: {e}")


def create_whisper_collate_fn(split: str = 'train'):
    """Factory to create a collate_fn that applies normalization and augmentation
    conditioned on split and config flags.

    - Text normalization: controlled by data.normalize_text/lowercase/remove_punctuation
    - SpecAugment: applied only during training when data.specaugment.enabled
    - BPE Dropout: applied only during training when data.bpe_dropout.enabled
    """
    cfg = _get_cfg()
    normalizer = VietnameseTextNormalizer()

    # Cache tokenizer at factory scope
    global _VI_TOKENIZER
    try:
        _VI_TOKENIZER
    except NameError:
        _VI_TOKENIZER = whisper.tokenizer.get_tokenizer(True, language="vi", task="transcribe")
    tokenizer = _VI_TOKENIZER

    # Build optional SpecAugment from config
    sa_cfg = cfg.get('data.specaugment', {}) if hasattr(cfg, 'get') else {}
    use_specaug = bool(sa_cfg.get('enabled', False)) and (split == 'train')
    specaug = SpecAugment.from_config(sa_cfg) if use_specaug else None

    # BPE dropout config
    bpe_cfg = cfg.get('data.bpe_dropout', {}) if hasattr(cfg, 'get') else {}
    use_bpe_dropout = bool(bpe_cfg.get('enabled', False)) and (split == 'train')
    bpe_rate = float(bpe_cfg.get('rate', 0.0)) if use_bpe_dropout else 0.0

    # Text normalization flags
    norm_enabled = bool(cfg.get('data.normalize_text', False)) if hasattr(cfg, 'get') else False
    lowercase = bool(cfg.get('data.lowercase', False)) if hasattr(cfg, 'get') else False
    remove_punc = bool(cfg.get('data.remove_punctuation', False)) if hasattr(cfg, 'get') else False

    def _collate(batch) -> Dict[str, Any]:
        # Separate mel spectrograms and texts
        mels = [item[0] for item in batch]
        texts = [item[1] for item in batch]

        # Apply SpecAugment per-sample for training only
        if specaug is not None:
            aug_mels = []
            for m in mels:
                # m is torch.Tensor [80, 3000]
                try:
                    m_np = m.cpu().numpy()
                    m_aug = specaug(m_np)
                    aug_mels.append(torch.from_numpy(m_aug).type_as(m))
                except Exception:
                    # Fallback: use original mel on any failure
                    aug_mels.append(m)
            mels = aug_mels

        # Stack mels
        input_features = torch.stack(mels)

        # Normalize texts (configurable)
        if norm_enabled:
            proc_texts = [
                normalizer.normalize_text(t, remove_punctuation=remove_punc, lowercase=lowercase)
                for t in texts
            ]
        else:
            # Minimal normalization (whitespace only) for stability
            proc_texts = [normalizer.minimal_normalize(t) for t in texts]

        labels: List[List[int]] = []
        for text in proc_texts:
            # Build Whisper prefix tokens
            special_tokens = [
                tokenizer.sot,
                tokenizer.special_tokens["<|vi|>"],
                tokenizer.special_tokens["<|transcribe|>"],
                tokenizer.special_tokens["<|notimestamps|>"]
            ]

            # Tokenize text with optional BPE dropout
            if use_bpe_dropout and bpe_rate > 0.0:
                text_tokens = apply_bpe_dropout(tokenizer, text.strip(), dropout_rate=bpe_rate)
            else:
                text_tokens = tokenizer.encode(text.strip())

            label_tokens = special_tokens + text_tokens + [tokenizer.eot]
            labels.append(label_tokens)

        return {
            'input_features': input_features,
            'labels': labels,
            'texts': proc_texts
        }

    return _collate


# Backward-compatibility: expose previous name expected by imports
# Default to training-time collate (SpecAugment/BPE dropout will be active if enabled)
whisper_collate_fn = create_whisper_collate_fn(split='train')


def create_native_dataloader(dataset_or_dict,
                           split: str = 'train',
                           batch_size: int = 8,
                           shuffle: bool = True,
                           num_workers: int = 0,
                           root: str = 'data/raw',
                           **kwargs) -> DataLoader:
    """Create a PyTorch DataLoader using VietnameseASR dataset (LibriSpeech pattern).

    Supports both new usage (LibriSpeech pattern) and legacy usage (for trainer compatibility).

    Args:
        dataset_or_dict: Either:
            - String: dataset name ('vivos', 'fosd', 'viet_bud500') for new usage
            - Dict: legacy dataset_dict for trainer compatibility
        split: Which split to use ('train', 'test')
        batch_size: Batch size for training
        shuffle: Whether to shuffle data
        num_workers: Number of worker processes for data loading
        root: Root directory where dataset is stored (for new usage)
        **kwargs: Additional arguments (for compatibility)

    Returns:
        PyTorch DataLoader instance
    """
    # Support unified multi-dataset specifications:
    # - Comma or plus separated string: "vivos+fosd" or "vivos,vinai"
    # - List/tuple of dataset names: ["vivos", "fosd"]
    # - Special keyword 'all': include every supported dataset found under root

    supported = VietnameseASR.SUPPORTED_DATASETS

    def _normalize_spec(ds_spec):
        if isinstance(ds_spec, str):
            spec = ds_spec.strip()
            if spec.lower() == 'all':
                # Only include datasets that physically exist
                existing = []
                for d in supported:
                    d_path = Path(root) / d
                    if d_path.exists():
                        existing.append(d)
                if not existing:
                    raise RuntimeError(f"'all' specified but no supported datasets found under {root}")
                return existing
            # Split on + or ,
            parts = [p.strip() for p in spec.replace('+', ',').split(',') if p.strip()]
            return parts
        elif isinstance(ds_spec, (list, tuple)):
            return list(ds_spec)
        else:
            raise ValueError(f"Unsupported dataset specification type: {type(ds_spec)}")

    if isinstance(dataset_or_dict, dict):
        logger.warning("Legacy dataset_dict usage detected; defaulting to ['vivos']")
        dataset_names = ['vivos']
    else:
        dataset_names = _normalize_spec(dataset_or_dict)

    # Validate names
    invalid = [d for d in dataset_names if d not in supported]
    if invalid:
        raise ValueError(f"Invalid dataset names {invalid}. Supported: {supported}")

    # Build individual datasets
    datasets = []
    for name in dataset_names:
        try:
            ds = VietnameseASR(
                dataset=name,
                split=split,
                root=root,
                download=False
            )
            datasets.append(ds)
        except Exception as e:
            raise RuntimeError(f"Failed loading dataset '{name}': {e}")

    # Concatenate if multiple
    if len(datasets) == 1:
        dataset = datasets[0]
        logger.info(f"Using single dataset: {dataset_names[0]} ({len(dataset)} samples)")
    else:
        dataset = ConcatDataset(datasets)
        total = sum(len(d) for d in datasets)
        desc = ', '.join(f"{n}:{len(d)}" for n, d in zip(dataset_names, datasets))
        logger.info(f"Using UNION of datasets [{', '.join(dataset_names)}] => {total} samples ({desc})")

    # Auto-detect pin_memory if not specified
    pin_memory = torch.cuda.is_available()

    # Only use persistent workers if num_workers > 0
    persistent_workers = num_workers > 0

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=create_whisper_collate_fn(split=split),
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        drop_last=False
    )
