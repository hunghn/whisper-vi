"""Data downloading utilities for Vietnamese speech datasets."""

import os
import logging
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple
import kagglehub
import gdown
import wget
import re
import csv
import json

try:
    from ..config.config_loader import ConfigLoader
except ImportError:
    # Fallback for when running scripts from root directory
    from config.config_loader import ConfigLoader

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataDownloader:
    """Handle downloading of Vietnamese speech datasets."""

    def __init__(self, config: ConfigLoader):
        self.config = config
        # Ensure env section from config.yaml is applied (e.g., KAGGLE_*, CUDA_VISIBLE_DEVICES)
        try:
            # Populate os.environ from config.env if provided
            if hasattr(self.config, "setup_environment"):
                self.config.setup_environment()
        except Exception as e:
            logger.warning(f"Failed to apply environment from config: {e}")

        # Now setup Kaggle credentials from either env or config
        self.setup_kaggle_auth()
        
        # Setup HuggingFace authentication
        self.setup_huggingface_auth()

    def setup_kaggle_auth(self):
        """Setup Kaggle authentication from environment or config file."""
        kaggle_dir = Path.home() / ".kaggle"
        kaggle_file = kaggle_dir / "kaggle.json"

        if not kaggle_file.exists():
            # Prefer environment variables, otherwise fall back to config.env entries
            kaggle_username = os.getenv("KAGGLE_USERNAME") or self.config.get('env.kaggle_username')
            kaggle_key = os.getenv("KAGGLE_KEY") or self.config.get('env.kaggle_key')

            if kaggle_username and kaggle_key:
                kaggle_dir.mkdir(exist_ok=True)
                import json
                kaggle_config = {
                    "username": kaggle_username,
                    "key": kaggle_key
                }

                with open(kaggle_file, 'w') as f:
                    json.dump(kaggle_config, f)

                # Set proper permissions
                kaggle_file.chmod(0o600)
                # Ensure env vars are present for downstream tools
                os.environ.setdefault("KAGGLE_USERNAME", str(kaggle_username))
                os.environ.setdefault("KAGGLE_KEY", str(kaggle_key))
                logger.info(
                    "Kaggle credentials configured from environment variables")
            else:
                logger.warning(
                    "No Kaggle credentials found. Please set "
                    "KAGGLE_USERNAME and KAGGLE_KEY environment variables or "
                    "create ~/.kaggle/kaggle.json")

    def setup_huggingface_auth(self):
        """Setup HuggingFace authentication from environment or config file."""
        # Prefer environment variable, otherwise fall back to config.env entry
        hf_token = os.getenv("HUGGINGFACE_TOKEN") or \
                   os.getenv("HF_TOKEN") or \
                   self.config.get('env.huggingface_token')

        if hf_token:
            try:
                from huggingface_hub import login
                # Login to HuggingFace Hub
                login(token=hf_token, add_to_git_credential=False)
                # Also set environment variable for other HF libraries
                os.environ.setdefault("HUGGINGFACE_TOKEN", str(hf_token))
                os.environ.setdefault("HF_TOKEN", str(hf_token))
                logger.info("HuggingFace credentials configured successfully")
            except ImportError:
                logger.warning(
                    "huggingface_hub not installed. "
                    "Please install: pip install huggingface_hub"
                )
            except Exception as e:
                logger.warning(f"Failed to authenticate with HuggingFace: {e}")
        else:
            logger.info(
                "No HuggingFace token found. Public datasets will work, "
                "but private datasets may require authentication. "
                "Set HUGGINGFACE_TOKEN or HF_TOKEN environment variable or "
                "add huggingface_token to config.yaml env section."
            )

    def download_vivos_dataset(self, force_download: bool = False) -> Path:
        """Download VIVOS Vietnamese speech dataset from Hugging Face.

        Args:
            force_download: If True, re-download even if data exists

        Returns:
            Path to downloaded dataset directory
        """
        dataset_path = Path(self.config.get('data.raw_data_dir')) / "vivos"

        if dataset_path.exists() and not force_download:
            logger.info(f"VIVOS dataset already exists at {dataset_path}")
            return dataset_path

        logger.info(f"Downloading VIVOS dataset to {dataset_path}")

        try:
            # Use kaggle CLI command directly (works better than kagglehub)
            import subprocess

            # Create the directory if it doesn't exist
            dataset_path.parent.mkdir(parents=True, exist_ok=True)

            # Download using kaggle CLI
            cmd = [
                "kaggle", "datasets", "download",
                "-d", self.config.get('data.dataset_vivos_kaggle', 'kynthesis/vivos-vietnamese-speech-corpus-for-asr'),
                "-p", str(dataset_path.parent),
                "--unzip"
            ]

            logger.info(f"Running command: {' '.join(cmd)}")
            result = subprocess.run(
                cmd, capture_output=True, text=True, check=True)

            # The dataset might be extracted to a subdirectory, find the actual path
            extracted_dirs = list(dataset_path.parent.glob("*vivos*"))
            if extracted_dirs:
                actual_path = extracted_dirs[0]
                if actual_path != dataset_path and actual_path.is_dir():
                    if dataset_path.exists():
                        import shutil
                        shutil.rmtree(dataset_path)
                    actual_path.rename(dataset_path)

            logger.info(
                f"✅ VIVOS dataset downloaded successfully to {dataset_path}")
            return dataset_path

        except subprocess.CalledProcessError as e:
            logger.error(f"Kaggle CLI command failed: {e}")
            logger.error(f"stdout: {e.stdout}")
            logger.error(f"stderr: {e.stderr}")
            raise
        except Exception as e:
            logger.error(f"Failed to download VIVOS dataset: {e}")
            raise

    def download_fosd_dataset(self, force_download: bool = False) -> Path:
        """Download FPT Open Speech Dataset from Kaggle.

        Args:
            force_download: If True, re-download even if data exists

        Returns:
            Path to downloaded dataset directory
        """
        dataset_path = Path(self.config.get('data.raw_data_dir')) / "fosd"

        if dataset_path.exists() and not force_download:
            # If structure already normalized, ensure prompts are clean (no stray '|') and cleanup residual sources
            if (dataset_path / 'train').exists() and (dataset_path / 'test').exists():
                def prompts_need_fix(p: Path) -> bool:
                    try:
                        txt = p.read_text(encoding='utf-8')
                        return '|' in txt
                    except Exception:
                        return False

                train_prompts = dataset_path / 'train' / 'prompts.txt'
                test_prompts = dataset_path / 'test' / 'prompts.txt'
                needs_fix = any([
                    (dataset_path / 'mp3').exists(),
                    (dataset_path / 'transcriptAll.txt').exists(),
                    prompts_need_fix(train_prompts) if train_prompts.exists() else False,
                    prompts_need_fix(test_prompts) if test_prompts.exists() else False,
                ])
                if needs_fix:
                    logger.info(
                        f"FOSD dataset present but requires cleanup/repair. Re-normalizing in place at {dataset_path}")
                    self._normalize_to_general_format(dataset_path, dataset_prefix="fosd", cleanup_sources=True)
                else:
                    logger.info(f"FOSD dataset already exists at {dataset_path}")
                return dataset_path
            else:
                logger.info(
                    f"FOSD directory exists but not normalized. Attempting in-place relocation and normalization at {dataset_path}")
                # Try to relocate flat contents from raw root (e.g., mp3/, transcriptAll.txt)
                self._relocate_fosd_flat_content(dataset_path)
                # Normalize
                self._normalize_to_general_format(dataset_path, dataset_prefix="fosd", cleanup_sources=True)
                return dataset_path

        logger.info(f"Downloading FOSD dataset to {dataset_path}")

        try:
            # Use Kaggle CLI for consistency (same as VIVOS)
            import subprocess

            # Ensure parent directory exists
            dataset_path.parent.mkdir(parents=True, exist_ok=True)

            kaggle_handle = self.config.get(
                'data.dataset_fosd_kaggle',
                'thinh127/fpt-open-speech-dataset-fosd-vietnamese'
            )

            # Download and unzip directly into the raw data dir
            cmd = [
                "kaggle", "datasets", "download",
                "-d", kaggle_handle,
                "-p", str(dataset_path.parent),
                "--unzip"
            ]
            logger.info(f"Running command: {' '.join(cmd)}")
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)

            # Try to locate the extracted directory
            extracted_dirs = list(dataset_path.parent.glob("*fosd*")) + \
                              list(dataset_path.parent.glob("*FOSD*")) + \
                              list(dataset_path.parent.glob("*fpt*speech*dataset*"))

            actual_path = None
            for p in extracted_dirs:
                if p.is_dir():
                    actual_path = p
                    break

            if actual_path is None:
                # Fallback: if files extracted flat into raw/, create target dir and relocate known items
                dataset_path.mkdir(exist_ok=True)
                actual_path = dataset_path
                self._relocate_fosd_flat_content(dataset_path)

            if actual_path != dataset_path and actual_path.exists():
                if dataset_path.exists():
                    import shutil
                    shutil.rmtree(dataset_path)
                actual_path.rename(dataset_path)

            logger.info(f"✅ FOSD dataset downloaded successfully to {dataset_path}")

            # Normalize structure to a general prompts/waves format; use a general prefix for IDs
            self._normalize_to_general_format(dataset_path, dataset_prefix="fosd", cleanup_sources=True)
            return dataset_path

        except subprocess.CalledProcessError as e:
            logger.error(f"Kaggle CLI command failed: {e}")
            logger.error(f"stdout: {e.stdout}")
            logger.error(f"stderr: {e.stderr}")
            raise
        except Exception as e:
            logger.error(f"Failed to download FOSD dataset: {e}")
            raise

    def _relocate_fosd_flat_content(self, dataset_path: Path) -> None:
        """Relocate known FOSD items extracted at raw/ root into dataset_path.

        This addresses archives that unpack files like 'mp3/' and 'transcriptAll.txt'
        directly under the raw data directory instead of a single folder.
        """
        try:
            parent = dataset_path.parent
            import shutil

            # Move directories
            for dname in ["mp3", "wav"]:
                src_dir = parent / dname
                dst_dir = dataset_path / dname
                if src_dir.exists() and src_dir.is_dir():
                    logger.info(f"Relocating directory {src_dir} -> {dst_dir}")
                    if dst_dir.exists():
                        shutil.rmtree(dst_dir)
                    shutil.move(str(src_dir), str(dst_dir))

            # Move common transcript/metadata files
            file_names = [
                "transcriptAll.txt",
            ]
            for fname in file_names:
                src = parent / fname
                dst = dataset_path / fname
                if src.exists() and src.is_file():
                    logger.info(f"Relocating file {src} -> {dst}")
                    if dst.exists():
                        dst.unlink()
                    shutil.move(str(src), str(dst))
        except Exception as e:
            logger.warning(f"Relocation of flat FOSD contents failed: {e}")

    def _download_huggingface_streaming_dataset(
        self, 
        hf_dataset_name: str,
        local_dataset_name: str,
        dataset_path: Path,
        train_split: str = 'train',
        test_split: str = 'test',
        file_id_prefix: str = None,
        train_test_split_ratio: float = None
    ) -> tuple[list[str], list[str]]:
        """General method to download HuggingFace datasets using streaming mode.
        
        This method handles the common pattern of:
        1. Loading dataset from HuggingFace with streaming
        2. Processing audio samples and saving as WAV files
        3. Creating prompts.txt files with transcripts
        
        Args:
            hf_dataset_name: HuggingFace dataset identifier (e.g., "linhtran92/viet_bud500")
            local_dataset_name: Local name for the dataset (e.g., "viet_bud500")
            dataset_path: Path where dataset should be saved
            train_split: Name of train split in HuggingFace dataset
            test_split: Name of test split in HuggingFace dataset (None if needs manual split)
            file_id_prefix: Prefix for generated file IDs (defaults to local_dataset_name)
            train_test_split_ratio: If test_split is None, split ratio (e.g., 0.9 for 90% train)
            
        Returns:
            Tuple of (train_transcripts, test_transcripts) lists
        """
        from datasets import load_dataset
        import soundfile as sf
        import numpy as np
        
        if file_id_prefix is None:
            file_id_prefix = local_dataset_name.replace('_', '')
        
        # Create directory structure
        dataset_path.mkdir(parents=True, exist_ok=True)
        train_dir = dataset_path / 'train'
        test_dir = dataset_path / 'test'
        train_dir.mkdir(exist_ok=True)
        test_dir.mkdir(exist_ok=True)
        
        # Create waves subdirectories
        (train_dir / 'waves').mkdir(exist_ok=True)
        (test_dir / 'waves').mkdir(exist_ok=True)
        
        logger.info(f"Loading {local_dataset_name} dataset from HuggingFace: {hf_dataset_name} (streaming mode)")
        
        train_transcripts = []
        test_transcripts = []
        
        # Helper function to process a single sample
        def process_sample(sample, idx, split_name, target_dir, file_id_prefix_with_split):
            try:
                # Extract audio and transcript
                audio_data = sample.get('audio')
                # Try multiple possible column names for transcript
                transcript = (sample.get('transcription', '') or 
                            sample.get('sentence', '') or 
                            sample.get('text', '') or
                            sample.get('transcript', ''))
                
                if not audio_data or not transcript:
                    if idx < 5:
                        logger.warning(
                            f"Skipping {split_name} sample {idx}: missing audio or transcript. "
                            f"Available keys: {list(sample.keys())}"
                        )
                    return None
                
                # Get audio array and sampling rate
                audio_array = audio_data['array']
                sampling_rate = audio_data['sampling_rate']
                
                if audio_array is None or len(audio_array) == 0:
                    logger.warning(f"Skipping {split_name} sample {idx}: empty audio array")
                    return None
                
                # Create filename
                file_id = f"{file_id_prefix_with_split}_{idx:06d}"
                filename = f"{file_id}.wav"
                
                # Save audio file
                audio_path = target_dir / 'waves' / filename
                if not isinstance(audio_array, np.ndarray):
                    audio_array = np.array(audio_array)
                sf.write(str(audio_path), audio_array, sampling_rate)
                
                # Return transcript line
                return f"{file_id} {transcript.strip()}"
                
            except Exception as e:
                logger.warning(f"Error processing {split_name} sample {idx}: {e}")
                return None
        
        # Process train split
        logger.info(f"Processing {train_split} split...")
        try:
            train_stream = load_dataset(hf_dataset_name, split=train_split, streaming=True)
            
            for idx, sample in enumerate(train_stream):
                result = process_sample(
                    sample, idx, train_split, train_dir, 
                    f"{file_id_prefix}_{train_split}"
                )
                if result:
                    train_transcripts.append(result)
                
                if (idx + 1) % 500 == 0:
                    logger.info(f"Processed {idx + 1} {train_split} samples...")
            
            logger.info(f"✅ Completed processing {len(train_transcripts)} {train_split} samples")
        except Exception as e:
            logger.error(f"Error loading {train_split} split: {e}")
            raise
        
        # Process test split
        if test_split:
            logger.info(f"Processing {test_split} split...")
            try:
                test_stream = load_dataset(hf_dataset_name, split=test_split, streaming=True)
                
                for idx, sample in enumerate(test_stream):
                    result = process_sample(
                        sample, idx, test_split, test_dir,
                        f"{file_id_prefix}_{test_split}"
                    )
                    if result:
                        test_transcripts.append(result)
                    
                    if (idx + 1) % 500 == 0:
                        logger.info(f"Processed {idx + 1} {test_split} samples...")
                
                logger.info(f"✅ Completed processing {len(test_transcripts)} {test_split} samples")
            except Exception as e:
                logger.error(f"Error loading {test_split} split: {e}")
                raise
        elif train_test_split_ratio:
            # Manual split: move some train samples to test
            logger.info(f"Manually splitting dataset with ratio {train_test_split_ratio}")
            split_idx = int(len(train_transcripts) * train_test_split_ratio)
            test_transcripts = train_transcripts[split_idx:]
            train_transcripts = train_transcripts[:split_idx]
            
            # Move files from train to test
            for transcript_line in test_transcripts:
                file_id = transcript_line.split()[0]
                src_file = train_dir / 'waves' / f"{file_id}.wav"
                dst_file = test_dir / 'waves' / f"{file_id}.wav"
                if src_file.exists():
                    import shutil
                    shutil.move(str(src_file), str(dst_file))
            
            logger.info(f"✅ Split complete: {len(train_transcripts)} train, {len(test_transcripts)} test")
        
        return train_transcripts, test_transcripts

    def download_viet_bud500_dataset(self, force_download: bool = False) -> Path:
        """Download viet_bud500 dataset from HuggingFace and restructure to standard format.

        Args:
            force_download: If True, re-download even if data exists

        Returns:
            Path to downloaded dataset directory
        """
        dataset_path = Path(self.config.get('data.raw_data_dir')) / "viet_bud500"

        if dataset_path.exists() and not force_download:
            # Check if dataset has proper structure
            if (dataset_path / 'train').exists() and (dataset_path / 'test').exists():
                train_prompts = dataset_path / 'train' / 'prompts.txt'
                test_prompts = dataset_path / 'test' / 'prompts.txt'
                if train_prompts.exists() and test_prompts.exists():
                    logger.info(f"viet_bud500 dataset already exists at {dataset_path}")
                    return dataset_path

        logger.info(f"Downloading viet_bud500 dataset to {dataset_path}")

        try:
            # Use the general HuggingFace streaming download function
            train_transcripts, test_transcripts = self._download_huggingface_streaming_dataset(
                hf_dataset_name="linhtran92/viet_bud500",
                local_dataset_name="viet_bud500",
                dataset_path=dataset_path,
                train_split='train',
                test_split='test',
                file_id_prefix="vietbud500"
            )

            # Save transcript files
            train_dir = dataset_path / 'train'
            test_dir = dataset_path / 'test'
            
            if train_transcripts:
                with open(train_dir / 'prompts.txt', 'w', encoding='utf-8') as f:
                    f.write('\n'.join(train_transcripts))
            
            if test_transcripts:
                with open(test_dir / 'prompts.txt', 'w', encoding='utf-8') as f:
                    f.write('\n'.join(test_transcripts))

            logger.info(f"✅ viet_bud500 dataset downloaded successfully to {dataset_path}")
            logger.info(f"  Train samples: {len(train_transcripts)}")
            logger.info(f"  Test samples: {len(test_transcripts)}")
            return dataset_path

        except ImportError as e:
            logger.error(f"Failed to download viet_bud500 dataset. Missing dependencies: {e}")
            logger.error("Please install: pip install datasets soundfile huggingface_hub")
            raise RuntimeError(
                f"Failed to download viet_bud500 dataset. Missing dependencies: {e}. "
                f"Please install: pip install datasets soundfile huggingface_hub"
            )
        except Exception as e:
            logger.error(f"Failed to download viet_bud500 dataset: {e}")
            # Clean up partial download
            if dataset_path.exists():
                import shutil
                shutil.rmtree(dataset_path)
            raise

    def download_vinai_dataset(self, force_download: bool = False) -> Path:
        """Download VinAI VLSP 2020 dataset from HuggingFace.

        Args:
            force_download: If True, re-download even if data exists

        Returns:
            Path to downloaded dataset directory
        """
        dataset_path = Path(self.config.get('data.raw_data_dir')) / "vinai"

        if dataset_path.exists() and not force_download:
            # Check if dataset has proper structure
            if (dataset_path / 'train').exists() and (dataset_path / 'test').exists():
                logger.info(f"VinAI dataset already exists at {dataset_path}")
                return dataset_path

        logger.info(f"Downloading VinAI VLSP 2020 dataset to {dataset_path}")

        try:
            from datasets import load_dataset
            import librosa
            import soundfile as sf

            # Load dataset from HuggingFace
            logger.info("Loading dataset from HuggingFace: doof-ferb/vlsp2020_vinai_100h")
            dataset = load_dataset("doof-ferb/vlsp2020_vinai_100h", split="train")

            # Create directory structure
            dataset_path.mkdir(parents=True, exist_ok=True)
            train_dir = dataset_path / 'train'
            test_dir = dataset_path / 'test'
            train_dir.mkdir(exist_ok=True)
            test_dir.mkdir(exist_ok=True)

            # Create waves subdirectories
            (train_dir / 'waves').mkdir(exist_ok=True)
            (test_dir / 'waves').mkdir(exist_ok=True)

            # Split dataset (90% train, 10% test)
            total_samples = len(dataset)
            train_size = int(0.9 * total_samples)

            train_transcripts = []
            test_transcripts = []

            logger.info(f"Processing {total_samples} samples...")

            for idx, sample in enumerate(dataset):
                # Determine split
                is_train = idx < train_size
                target_dir = train_dir if is_train else test_dir
                transcript_list = train_transcripts if is_train else test_transcripts

                # Get audio data
                audio_data = sample['audio']
                audio_array = audio_data['array']
                sampling_rate = audio_data['sampling_rate']
                transcription = sample['transcription']

                # Create filename
                filename = f"vinai_{idx:06d}.wav"
                file_id = f"vinai_{idx:06d}"

                # Save audio file
                audio_path = target_dir / 'waves' / filename
                sf.write(str(audio_path), audio_array, sampling_rate)

                # Add to transcript list
                transcript_list.append(f"{file_id} {transcription}")

                if (idx + 1) % 1000 == 0:
                    logger.info(f"Processed {idx + 1}/{total_samples} samples")

            # Save transcript files
            with open(train_dir / 'prompts.txt', 'w', encoding='utf-8') as f:
                f.write('\n'.join(train_transcripts))

            with open(test_dir / 'prompts.txt', 'w', encoding='utf-8') as f:
                f.write('\n'.join(test_transcripts))

            logger.info(f"✅ VinAI dataset downloaded successfully to {dataset_path}")
            logger.info(f"  Train samples: {len(train_transcripts)}")
            logger.info(f"  Test samples: {len(test_transcripts)}")
            return dataset_path

        except ImportError as e:
            logger.error(f"Failed to download VinAI dataset. Missing dependencies: {e}")
            logger.error("Please install: pip install datasets librosa soundfile")
            raise RuntimeError(
                f"Failed to download VinAI dataset. Missing dependencies: {e}. "
                f"Please install: pip install datasets librosa soundfile"
            )
        except Exception as e:
            logger.error(f"Failed to download VinAI dataset: {e}")
            # Clean up partial download
            if dataset_path.exists():
                import shutil
                shutil.rmtree(dataset_path)
            raise

    def download_viet_vlsp_dataset(self, force_download: bool = False) -> Path:
        """Download viet_vlsp dataset from HuggingFace and restructure to standard format.

        Args:
            force_download: If True, re-download even if data exists

        Returns:
            Path to downloaded dataset directory
        """
        dataset_path = Path(self.config.get('data.raw_data_dir')) / "viet_vlsp"

        if dataset_path.exists() and not force_download:
            # Check if dataset has proper structure
            if (dataset_path / 'train').exists() and (dataset_path / 'test').exists():
                train_prompts = dataset_path / 'train' / 'prompts.txt'
                test_prompts = dataset_path / 'test' / 'prompts.txt'
                if train_prompts.exists() and test_prompts.exists():
                    logger.info(f"viet_vlsp dataset already exists at {dataset_path}")
                    return dataset_path

        logger.info(f"Downloading viet_vlsp dataset to {dataset_path}")

        try:
            # Use the general HuggingFace streaming download function
            # Note: This dataset has 'train' and 'validation' splits, not 'test'
            train_transcripts, test_transcripts = self._download_huggingface_streaming_dataset(
                hf_dataset_name="linhtran92/viet_vlsp",
                local_dataset_name="viet_vlsp",
                dataset_path=dataset_path,
                train_split='train',
                test_split='validation',  # Changed from 'test' to 'validation'
                file_id_prefix="vietvlsp"
            )

            # Save transcript files
            train_dir = dataset_path / 'train'
            test_dir = dataset_path / 'test'
            
            if train_transcripts:
                with open(train_dir / 'prompts.txt', 'w', encoding='utf-8') as f:
                    f.write('\n'.join(train_transcripts))
            
            if test_transcripts:
                with open(test_dir / 'prompts.txt', 'w', encoding='utf-8') as f:
                    f.write('\n'.join(test_transcripts))

            logger.info(f"✅ viet_vlsp dataset downloaded successfully to {dataset_path}")
            logger.info(f"  Train samples: {len(train_transcripts)}")
            logger.info(f"  Test samples: {len(test_transcripts)}")
            return dataset_path

        except ImportError as e:
            logger.error(f"Failed to download viet_vlsp dataset. Missing dependencies: {e}")
            logger.error("Please install: pip install datasets soundfile huggingface_hub")
            raise RuntimeError(
                f"Failed to download viet_vlsp dataset. Missing dependencies: {e}. "
                f"Please install: pip install datasets soundfile huggingface_hub"
            )
        except Exception as e:
            logger.error(f"Failed to download viet_vlsp dataset: {e}")
            # Clean up partial download
            if dataset_path.exists():
                import shutil
                shutil.rmtree(dataset_path)
            raise

    def download_vlsp_ademax_dataset(self, force_download: bool = False) -> Path:
        """Download VLSP dataset (ademax version) from HuggingFace.

        Args:
            force_download: If True, re-download even if data exists

        Returns:
            Path to downloaded dataset directory
        """
        dataset_path = Path(self.config.get('data.raw_data_dir')) / "vlsp_ademax"

        if dataset_path.exists() and not force_download:
            # Check if dataset has proper structure
            if (dataset_path / 'train').exists() and (dataset_path / 'test').exists():
                train_prompts = dataset_path / 'train' / 'prompts.txt'
                test_prompts = dataset_path / 'test' / 'prompts.txt'
                if train_prompts.exists() and test_prompts.exists():
                    logger.info(f"vlsp_ademax dataset already exists at {dataset_path}")
                    return dataset_path

        logger.info(f"Downloading vlsp_ademax dataset to {dataset_path}")

        try:
            # Use the general HuggingFace streaming download function
            # This dataset only has 'train' split, so we'll manually split it
            train_transcripts, test_transcripts = self._download_huggingface_streaming_dataset(
                hf_dataset_name="ademax/vlsp-vie-speech2text",
                local_dataset_name="vlsp_ademax",
                dataset_path=dataset_path,
                train_split='train',
                test_split=None,  # No native test split
                file_id_prefix="vlspademax",
                train_test_split_ratio=0.9  # 90% train, 10% test
            )

            # Save transcript files
            train_dir = dataset_path / 'train'
            test_dir = dataset_path / 'test'
            
            if train_transcripts:
                with open(train_dir / 'prompts.txt', 'w', encoding='utf-8') as f:
                    f.write('\n'.join(train_transcripts))
            
            if test_transcripts:
                with open(test_dir / 'prompts.txt', 'w', encoding='utf-8') as f:
                    f.write('\n'.join(test_transcripts))

            logger.info(f"✅ vlsp_ademax dataset downloaded successfully to {dataset_path}")
            logger.info(f"  Train samples: {len(train_transcripts)}")
            logger.info(f"  Test samples: {len(test_transcripts)}")
            return dataset_path

        except ImportError as e:
            logger.error(f"Failed to download vlsp_ademax dataset. Missing dependencies: {e}")
            logger.error("Please install: pip install datasets soundfile huggingface_hub")
            raise RuntimeError(
                f"Failed to download vlsp_ademax dataset. Missing dependencies: {e}. "
                f"Please install: pip install datasets soundfile huggingface_hub"
            )
        except Exception as e:
            logger.error(f"Failed to download vlsp_ademax dataset: {e}")
            # Clean up partial download
            if dataset_path.exists():
                import shutil
                shutil.rmtree(dataset_path)
            raise

    def _normalize_to_general_format(self, dataset_path: Path, dataset_prefix: str = "data",
                                     split_ratio: float = 0.9,
                                     cleanup_sources: bool = False) -> None:
        """Convert an arbitrary ASR dataset into a general prompts/waves structure (VIVOS-like).

        Target structure:
          dataset_path/
            train/
              waves/*.wav
              prompts.txt  # lines: "<file_id> <transcript>"
            test/
              waves/*.wav
              prompts.txt

        The method tries to detect metadata files and map audio files to
        transcripts. If explicit train/test metadata not found, it performs
        a deterministic 90/10 split by hashing file ids.

        Args:
            dataset_path: Root directory where dataset was extracted
            dataset_prefix: Prefix for generated file ids
            split_ratio: Proportion for train split when no explicit split
        """
        try:
            # If already normalized, skip
            train_dir = dataset_path / "train"
            test_dir = dataset_path / "test"
            if (train_dir / "prompts.txt").exists() and (test_dir / "prompts.txt").exists():
                logger.info("Dataset already in general prompts/waves format. Skipping normalization.")
                return

            # Collect audio files
            audio_exts = {".wav", ".flac", ".mp3", ".m4a"}
            audio_files: List[Path] = [
                p for p in dataset_path.rglob("*")
                if p.is_file() and p.suffix.lower() in audio_exts and "waves" not in p.parts
            ]

            if not audio_files:
                logger.warning("No audio files found during normalization; skipping structure conversion.")
                return

            # Build transcript mapping from common metadata files, including any extra fields
            id_to_text, id_to_split, id_to_extra = self._build_transcript_mapping(dataset_path)

            # Prepare target dirs
            (train_dir / "waves").mkdir(parents=True, exist_ok=True)
            (test_dir / "waves").mkdir(parents=True, exist_ok=True)

            train_prompts: List[str] = []
            test_prompts: List[str] = []
            extra_rows: List[str] = []  # file_id\torig_file\textra

            def choose_split(file_id: str) -> str:
                # Use provided split if available
                if file_id in id_to_split:
                    return id_to_split[file_id]
                # Deterministic hash-based split
                h = hash(file_id) % 1000
                return "train" if h < int(split_ratio * 1000) else "test"

            # Move/copy files into normalized structure
            import shutil
            for idx, audio_path in enumerate(sorted(audio_files)):
                base = audio_path.stem
                text = id_to_text.get(base)
                if not text:
                    # Try matching using filename without non-alnum
                    norm_base = re.sub(r"[^A-Za-z0-9_]", "", base)
                    text = id_to_text.get(norm_base)
                if not text:
                    # Skip audio without transcript mapping
                    continue

                split = choose_split(base)
                out_dir = train_dir if split == "train" else test_dir
                out_waves = out_dir / "waves"
                file_id = f"{dataset_prefix}_{idx:06d}"
                out_path = out_waves / f"{file_id}.wav"

                try:
                    # Convert to wav if needed
                    if audio_path.suffix.lower() != ".wav":
                        import soundfile as sf
                        import librosa
                        y, sr = librosa.load(str(audio_path), sr=None)
                        sf.write(str(out_path), y, sr)
                    else:
                        shutil.copy2(str(audio_path), str(out_path))
                except Exception as e:
                    logger.warning(f"Failed to process {audio_path}: {e}")
                    continue

                if split == "train":
                    train_prompts.append(f"{file_id} {text}")
                else:
                    test_prompts.append(f"{file_id} {text}")

                # Collect extra info if available
                extra = id_to_extra.get(base) or id_to_extra.get(norm_base if 'norm_base' in locals() else base)
                if extra:
                    extra_rows.append(f"{file_id}\t{audio_path.name}\t{extra}")

                if (idx + 1) % 1000 == 0:
                    logger.info(f"Normalized {idx + 1} files...")

            # Write prompts
            if train_prompts:
                (train_dir / "prompts.txt").write_text("\n".join(train_prompts), encoding="utf-8")
            if test_prompts:
                (test_dir / "prompts.txt").write_text("\n".join(test_prompts), encoding="utf-8")

            # Write extra metadata file at dataset root if we have extra info
            if extra_rows:
                (dataset_path / "transcript_extra.tsv").write_text("\n".join(extra_rows), encoding="utf-8")

            # Optional cleanup of source artifacts (e.g., FOSD mp3 folder and transcriptAll.txt)
            if cleanup_sources:
                try:
                    src_mp3 = dataset_path / "mp3"
                    if src_mp3.exists() and src_mp3.is_dir():
                        shutil.rmtree(src_mp3)
                        logger.info(f"🧹 Removed source directory: {src_mp3}")
                    src_txt = dataset_path / "transcriptAll.txt"
                    if src_txt.exists() and src_txt.is_file():
                        src_txt.unlink()
                        logger.info(f"🧹 Removed source file: {src_txt}")
                except Exception as ce:
                    logger.warning(f"Cleanup of source artifacts failed: {ce}")

            logger.info(
                f"✅ Normalization complete (general prompts/waves). Train: {len(train_prompts)} | Test: {len(test_prompts)}")

        except Exception as e:
            logger.warning(f"Normalization to general prompts/waves format failed: {e}")

    def _build_transcript_mapping(self, root: Path) -> Tuple[Dict[str, str], Dict[str, str], Dict[str, str]]:
        """Best-effort parsing of transcripts from common metadata files.

        Returns:
            (id_to_text, id_to_split, id_to_extra) where keys are basename without extension
        """
        id_to_text: Dict[str, str] = {}
        id_to_split: Dict[str, str] = {}
        id_to_extra: Dict[str, str] = {}

        meta_files = [
            *root.glob("**/*train*.csv"), *root.glob("**/*test*.csv"),
            *root.glob("**/*metadata*.csv"), *root.glob("**/*trans*.csv"), *root.glob("**/*text*.csv"),
            *root.glob("**/*train*.tsv"), *root.glob("**/*test*.tsv"),
            *root.glob("**/*metadata*.tsv"), *root.glob("**/*trans*.tsv"), *root.glob("**/*text*.tsv"),
            *root.glob("**/*train*.txt"), *root.glob("**/*test*.txt"),
            *root.glob("**/*metadata*.txt"), *root.glob("**/*trans*.txt"), *root.glob("**/*text*.txt"),
            *root.glob("**/*train*.json"), *root.glob("**/*test*.json"),
            *root.glob("**/*metadata*.json"), *root.glob("**/*trans*.json"), *root.glob("**/*text*.json"),
        ]

        def normalize_id(s: str) -> str:
            s = Path(s).stem
            return s

        def try_add(file_id: str, text: str, split_hint: Optional[str], extra: str = ""):
            if not file_id or not text:
                return
            fid = normalize_id(file_id)
            id_to_text.setdefault(fid, text.strip())
            if split_hint in {"train", "test"}:
                id_to_split.setdefault(fid, split_hint)
            if extra:
                id_to_extra.setdefault(fid, extra.strip())

        for mf in meta_files:
            split_hint = "train" if re.search(r"train", mf.name, re.I) else (
                "test" if re.search(r"test", mf.name, re.I) else None
            )
            try:
                if mf.suffix.lower() in {".csv", ".tsv", ".txt"}:
                    # Strict delimiter selection per file type. For .txt (e.g., FOSD transcriptAll.txt),
                    # ONLY split on '|' to avoid breaking on commas or periods inside the transcript.
                    if mf.suffix.lower() == ".csv":
                        delims = [","]
                    elif mf.suffix.lower() == ".tsv":
                        delims = ["\t"]
                    else:  # .txt
                        delims = ["|"]
                    with open(mf, "r", encoding="utf-8") as f:
                        header = f.readline().strip()
                        has_header = any(k in header.lower() for k in [
                            "path", "file", "wav", "audio", "text", "trans", "sentence"
                        ])
                    with open(mf, "r", encoding="utf-8") as f:
                        reader = None
                        for d in delims:
                            f.seek(0)
                            try:
                                reader = csv.DictReader(f, delimiter=d) if has_header else None
                                if reader is not None and reader.fieldnames:
                                    break
                            except Exception:
                                continue

                        if reader is not None and reader.fieldnames:
                            cols = [c.lower() for c in reader.fieldnames]
                            file_cols = [c for c in cols if c in ["path", "file", "filepath", "wav", "audio"]]
                            text_cols = [c for c in cols if c in ["text", "transcript", "sentence", "label", "trans"]]
                            for row in reader:
                                fval = None
                                for c in file_cols:
                                    fval = fval or row.get(c)
                                tval = None
                                for c in text_cols:
                                    tval = tval or row.get(c)
                                try_add(fval or "", tval or "", split_hint)
                        else:
                            # No header; treat as two-column lines
                            f.seek(0)
                            for line in f:
                                line = line.strip()
                                if not line:
                                    continue
                                for d in delims:
                                    parts = line.split(d)
                                    if len(parts) >= 2:
                                        if d == "|":
                                            # Special-case FOSD transcriptAll.txt:
                                            # file|text|timing...
                                            # If the text itself contains '|', capture everything between the first and last '|'
                                            if len(parts) >= 3:
                                                text = "|".join(parts[1:-1])
                                                extra = parts[-1]
                                            else:
                                                text = parts[1]
                                                extra = ""
                                            try_add(parts[0], text, split_hint, extra)
                                        else:
                                            try_add(parts[0], d.join(parts[1:]), split_hint)
                                        break
                elif mf.suffix.lower() == ".json":
                    with open(mf, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    recs = data.get("data") if isinstance(data, dict) else data
                    if isinstance(recs, list):
                        for obj in recs:
                            if not isinstance(obj, dict):
                                continue
                            fval = obj.get("path") or obj.get("file") or obj.get("audio") or obj.get("wav")
                            tval = obj.get("text") or obj.get("transcript") or obj.get("sentence") or obj.get("label")
                            try_add(fval or "", tval or "", split_hint)
            except Exception as e:
                logger.debug(f"Failed to parse metadata file {mf}: {e}")

        if not id_to_text:
            logger.warning("Could not find metadata mapping for transcripts; many files may be skipped.")

        return id_to_text, id_to_split, id_to_extra

    def download_custom_dataset(self, url: str, output_path: Path,
                                method: str = "auto") -> Path:
        """Download custom dataset from URL.

        Args:
            url: URL to download from
            output_path: Local path to save to
            method: Download method ('gdown', 'wget', or 'auto')

        Returns:
            Path to downloaded file/directory
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if method == "auto":
            if "drive.google.com" in url:
                method = "gdown"
            else:
                method = "wget"

        logger.info(f"Downloading from {url} using {method}")

        try:
            if method == "gdown":
                gdown.download(url, str(output_path), quiet=False)
            elif method == "wget":
                wget.download(url, str(output_path))
            else:
                raise ValueError(f"Unsupported download method: {method}")

            logger.info(f"✅ Custom dataset downloaded to {output_path}")
            return output_path

        except Exception as e:
            logger.error(f"Failed to download custom dataset: {e}")
            raise

    def verify_dataset_structure(self, dataset_path: Path,
                                 expected_structure: Dict[str, Any]) -> bool:
        """Verify that downloaded dataset has expected structure.

        Args:
            dataset_path: Path to dataset directory
            expected_structure: Dictionary describing expected structure

        Returns:
            True if structure matches, False otherwise
        """
        logger.info(f"Verifying dataset structure at {dataset_path}")

        try:
            for item, expected_type in expected_structure.items():
                item_path = dataset_path / item

                if not item_path.exists():
                    logger.error(f"Missing required item: {item}")
                    return False

                if expected_type == "dir" and not item_path.is_dir():
                    logger.error(f"Expected directory but found file: {item}")
                    return False

                if expected_type == "file" and not item_path.is_file():
                    logger.error(f"Expected file but found directory: {item}")
                    return False

            logger.info("✅ Dataset structure verification passed")
            return True

        except Exception as e:
            logger.error(f"Error verifying dataset structure: {e}")
            return False
