"""Data preprocessing utilities for Vietnamese speech data."""

import re
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import pandas as pd
import librosa
import soundfile as sf
import numpy as np
try:
    from ..config.config_loader import ConfigLoader
except ImportError:
    # Fallback for when running scripts from root directory
    from config.config_loader import ConfigLoader

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VietnameseTextNormalizer:
    """Vietnamese text normalization for speech recognition."""

    def __init__(self):
        # Common Vietnamese text normalization patterns
        self.patterns = {
            # Remove special characters but keep Vietnamese diacritics
            'special_chars': r'[^\w\s\u00C0-\u024F\u1E00-\u1EFF]',

            # Normalize whitespace
            'whitespace': r'\s+',

            # Number patterns (basic implementation)
            'numbers': {
                '0': 'không', '1': 'một', '2': 'hai', '3': 'ba', '4': 'bốn',
                '5': 'năm', '6': 'sáu', '7': 'bảy', '8': 'tám', '9': 'chín'
            }
        }

    def normalize_text(self, text: str,
                       remove_punctuation: bool = False,
                       lowercase: bool = True,
                       normalize_numbers: bool = False) -> str:
        """Normalize Vietnamese text for speech recognition.

        Args:
            text: Input text to normalize
            remove_punctuation: Whether to remove punctuation
            lowercase: Whether to convert to lowercase
            normalize_numbers: Whether to convert numbers to words

        Returns:
            Normalized text
        """
        if not text or not isinstance(text, str):
            return ""

        # Basic cleaning
        text = text.strip()

        # Remove or normalize punctuation
        if remove_punctuation:
            text = re.sub(self.patterns['special_chars'], ' ', text)

        # Normalize numbers to words (basic implementation)
        if normalize_numbers:
            for digit, word in self.patterns['numbers'].items():
                text = text.replace(digit, word)

        # Normalize whitespace
        text = re.sub(self.patterns['whitespace'], ' ', text)

        # Convert to lowercase
        if lowercase:
            text = text.lower()

        return text.strip()

    def minimal_normalize(self, text: str) -> str:
        """Minimal text normalization following Whisper paper approach.
        
        The paper states: "we train Whisper models to predict the raw text
        of transcripts without any significant standardization"
        
        Args:
            text: Input text to normalize
            
        Returns:
            Minimally normalized text
        """
        if not text or not isinstance(text, str):
            return ""
        
        # Only basic whitespace normalization
        text = text.strip()
        text = re.sub(self.patterns['whitespace'], ' ', text)
        
        return text.strip()

    def batch_normalize(self, texts: List[str], **kwargs) -> List[str]:
        """Normalize a batch of texts."""
        return [self.normalize_text(text, **kwargs) for text in texts]
