#!/usr/bin/env python3
"""Simplified configuration loader for single YAML approach."""

import yaml
import os
import torch
from pathlib import Path
from typing import Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


class ConfigLoader:
    """Load and validate configuration from a single YAML file."""

    def __init__(self, config_path: str = "configs/config.yaml"):
        """Initialize config loader with YAML file path."""
        self.config_path = Path(config_path)
        self.config = self._load_config()
        self._validate_config()
        self._resolve_auto_settings()

    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        if not self.config_path.exists():
            raise FileNotFoundError(
                f"Configuration file not found: {self.config_path}")

        with open(self.config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)

        logger.info(f"✅ Configuration loaded from {self.config_path}")
        return config

    def _validate_config(self):
        """Validate configuration structure and types."""
        # Required top-level sections
        required_sections = ['model', 'data', 'training', 'output']
        for section in required_sections:
            if section not in self.config:
                raise ValueError(
                    f"Missing required configuration section: {section}")

        # Validate training parameters
        training = self.config['training']
        assert isinstance(training['learning_rate'],
                          (int, float)), "learning_rate must be numeric"
        assert isinstance(
            training['per_device_train_batch_size'], int),\
            "batch_size must be integer"
        assert isinstance(training['num_train_epochs'],
                          int), "num_train_epochs must be integer"
        assert isinstance(training['max_steps'],
                          int), "max_steps must be integer"
        assert isinstance(training['warmup_steps'],
                          int), "warmup_steps must be integer"

        # Validate data parameters
        data = self.config['data']
        assert isinstance(data['target_sampling_rate'],
                          int), "target_sampling_rate must be integer"
        assert isinstance(data['max_audio_duration'],
                          (int, float)), "max_audio_duration must be numeric"
        assert isinstance(data['normalize_text'],
                          bool), "normalize_text must be boolean"

        # Validate model parameters
        model = self.config['model']
        if 'sizes' in model:
            for size_name, size_config in model['sizes'].items():
                assert isinstance(
                    size_config['learning_rate'], (int, float)), f"{size_name} learning_rate must be numeric"
                assert isinstance(
                    size_config['min_memory_gb'], int), f"{size_name} min_memory_gb must be integer"

        logger.info("✅ Configuration validation passed")

    def _resolve_auto_settings(self):
        """Resolve automatic settings like model selection."""
        # Auto-select model based on GPU memory if model.name is "auto"
        if self.config['model']['name'] == 'auto':
            selected_model = self._select_model_by_memory()
            self.config['model']['name'] = selected_model
            logger.info(f"🤖 Auto-selected model: {selected_model}")

        # Set learning rate based on selected model
        model_name = self.config['model']['name']
        if model_name in self.config['model']['sizes']:
            model_lr = self.config['model']['sizes'][model_name]['learning_rate']
            self.config['training']['learning_rate'] = model_lr
            logger.info(
                f"📊 Set learning rate to {model_lr} for {model_name} model")

    def _select_model_by_memory(self) -> str:
        """Select appropriate model size based on available GPU memory."""
        try:
            if torch.cuda.is_available():
                gpu_memory_gb = torch.cuda.get_device_properties(
                    0).total_memory / (1024**3)
                logger.info(f"🔍 Detected GPU memory: {gpu_memory_gb:.1f}GB")
            else:
                gpu_memory_gb = 0
                logger.info("🔍 No GPU detected, using smallest model")

            # Select model based on memory requirements
            model_sizes = self.config['model']['sizes']
            for model_name in ['large', 'medium', 'small', 'base', 'tiny']:
                if model_name in model_sizes:
                    min_memory = model_sizes[model_name]['min_memory_gb']
                    if gpu_memory_gb >= min_memory:
                        logger.info(
                            f"✅ Selected {model_name} model (requires {min_memory}GB, have {gpu_memory_gb:.1f}GB)")
                        return model_name

            # Fallback to tiny model
            logger.info("⚠️  Using tiny model as fallback")
            return 'tiny'

        except Exception as e:
            logger.warning(
                f"Error detecting GPU memory: {e}, using tiny model")
            return 'tiny'

    def get(self, key: str, default: Any = None) -> Any:
        """Get configuration value using dot notation (e.g., 'training.learning_rate')."""
        keys = key.split('.')
        value = self.config

        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default

    def set(self, key: str, value: Any) -> None:
        """Set configuration value using dot notation (e.g., 'training.learning_rate')."""
        keys = key.split('.')
        config_ref = self.config

        # Navigate to the parent of the target key
        for k in keys[:-1]:
            if k not in config_ref:
                config_ref[k] = {}
            config_ref = config_ref[k]
        
        # Set the final key
        config_ref[keys[-1]] = value

    def get_model_config(self, model_name: Optional[str] = None) -> Dict[str, Any]:
        """Get model-specific configuration."""
        if model_name is None:
            model_name = self.config['model']['name']

        if model_name in self.config['model']['sizes']:
            return self.config['model']['sizes'][model_name]
        else:
            # Try to find by model_name (e.g., "openai/whisper-tiny" -> "tiny")
            for size_name, size_config in self.config['model']['sizes'].items():
                if size_config['model_name'] == model_name or model_name.endswith(size_name):
                    return size_config

            # Fallback to tiny model
            return self.config['model']['sizes']['tiny']

    def get_model_name(self) -> str:
        """Get the actual model name for loading."""
        model_size = self.config['model']['name']
        if model_size in self.config['model']['sizes']:
            return self.config['model']['sizes'][model_size]['model_name']
        return model_size  # Return as-is if not found in sizes

    def setup_environment(self):
        """Setup environment variables from configuration."""
        env_config = self.config.get('env', {})
        for key, value in env_config.items():
            if value and key.upper() not in os.environ:
                os.environ[key.upper()] = str(value)
                logger.info(f"🌍 Set environment variable: {key.upper()}")

    def create_directories(self):
        """Create necessary directories from configuration."""
        # Data directories
        data_config = self.config['data']
        for dir_key in ['raw_data_dir', 'processed_data_dir', 'cache_dir']:
            if dir_key in data_config:
                Path(data_config[dir_key]).mkdir(parents=True, exist_ok=True)

        # Output directories
        output_config = self.config['output']
        for dir_key in ['models_dir', 'logs_dir', 'checkpoints_dir', 'results_dir']:
            if dir_key in output_config:
                Path(output_config[dir_key]).mkdir(parents=True, exist_ok=True)

        logger.info("📁 Created necessary directories")

    def __getitem__(self, key: str) -> Any:
        """Allow dictionary-style access."""
        return self.config[key]

    def __contains__(self, key: str) -> bool:
        """Check if key exists in configuration."""
        return key in self.config

    def to_dict(self) -> Dict[str, Any]:
        """Return configuration as dictionary."""
        return self.config.copy()


# Convenience function for backward compatibility
def load_config(config_path: str = "configs/config.yaml") -> ConfigLoader:
    """Load configuration from YAML file."""
    return ConfigLoader(config_path)
