"""Hardware detection and model selection utilities."""

import torch
import logging
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)


def get_gpu_memory_info() -> Dict[str, Any]:
    """Get detailed GPU memory information.
    
    Returns:
        Dictionary with GPU memory details
    """
    info = {
        'has_gpu': False,
        'total_memory_gb': 0.0,
        'available_memory_gb': 0.0,
        'gpu_name': None,
        'cuda_version': None
    }
    
    try:
        if torch.cuda.is_available():
            device = torch.cuda.current_device()
            properties = torch.cuda.get_device_properties(device)
            
            info.update({
                'has_gpu': True,
                'total_memory_gb': properties.total_memory / (1024**3),
                'gpu_name': properties.name,
                'cuda_version': torch.version.cuda,
                'device_count': torch.cuda.device_count()
            })
            
            # Get available memory (total - allocated)
            allocated_memory = torch.cuda.memory_allocated(device)
            info['available_memory_gb'] = (properties.total_memory - allocated_memory) / (1024**3)
            
            logger.info(f"🔍 GPU: {info['gpu_name']}")
            logger.info(f"🔍 Total Memory: {info['total_memory_gb']:.1f}GB")
            logger.info(f"🔍 Available Memory: {info['available_memory_gb']:.1f}GB")
        else:
            logger.info("🔍 No GPU detected, will use CPU")
            
    except Exception as e:
        logger.warning(f"Error detecting GPU: {e}")
        
    return info


def select_optimal_whisper_model(model_sizes_config: Dict[str, Dict]) -> str:
    """Select optimal Whisper model based on available hardware.
    
    Args:
        model_sizes_config: Dictionary with model size configurations from config
        
    Returns:
        Selected model name (tiny, base, small, medium, large)
    """
    gpu_info = get_gpu_memory_info()
    
    if not gpu_info['has_gpu']:
        logger.info("🤖 No GPU available, selecting tiny model for CPU")
        return 'tiny'
    
    available_memory = gpu_info['available_memory_gb']
    
    # Sort models by memory requirement (descending) to select largest possible
    model_priority = []
    for model_name, config in model_sizes_config.items():
        min_memory = config.get('min_memory_gb', 0)
        max_memory = config.get('max_memory_gb', float('inf'))
        model_priority.append((model_name, min_memory, max_memory))
    
    # Sort by minimum memory requirement (descending)
    model_priority.sort(key=lambda x: x[1], reverse=True)
    
    # Select the largest model that fits in available memory
    for model_name, min_memory, max_memory in model_priority:
        if available_memory >= min_memory:
            # Use a safety margin (80% of available memory)
            safety_margin = available_memory * 0.8
            if safety_margin >= min_memory:
                logger.info(f"🤖 Auto-selected {model_name} model")
                logger.info(f"   Requires: {min_memory}GB, Available: {available_memory:.1f}GB")
                logger.info(f"   Safety margin applied: {safety_margin:.1f}GB")
                return model_name
    
    # Fallback to tiny if nothing else fits
    logger.warning("⚠️  Available memory too low, falling back to tiny model")
    return 'tiny'


def get_recommended_batch_size(model_name: str, gpu_memory_gb: float) -> Dict[str, int]:
    """Get recommended batch sizes based on model and GPU memory.
    
    Args:
        model_name: Whisper model name
        gpu_memory_gb: Available GPU memory in GB
        
    Returns:
        Dictionary with recommended batch sizes
    """
    # Base recommendations per model and memory
    recommendations = {
        'tiny': {
            4: {'batch_size': 16, 'grad_accum': 4},
            8: {'batch_size': 32, 'grad_accum': 2},
            12: {'batch_size': 48, 'grad_accum': 1}
        },
        'base': {
            6: {'batch_size': 8, 'grad_accum': 8},
            10: {'batch_size': 16, 'grad_accum': 4},
            16: {'batch_size': 24, 'grad_accum': 2}
        },
        'small': {
            8: {'batch_size': 4, 'grad_accum': 16},
            12: {'batch_size': 8, 'grad_accum': 8},
            16: {'batch_size': 12, 'grad_accum': 4},
            24: {'batch_size': 16, 'grad_accum': 2}
        },
        'medium': {
            12: {'batch_size': 2, 'grad_accum': 32},
            16: {'batch_size': 4, 'grad_accum': 16},
            24: {'batch_size': 6, 'grad_accum': 8},
            32: {'batch_size': 8, 'grad_accum': 4}
        },
        'large': {
            20: {'batch_size': 1, 'grad_accum': 64},
            24: {'batch_size': 2, 'grad_accum': 32},
            32: {'batch_size': 3, 'grad_accum': 16},
            40: {'batch_size': 4, 'grad_accum': 8}
        }
    }
    
    if model_name not in recommendations:
        return {'batch_size': 4, 'grad_accum': 16}  # Safe default
    
    model_recs = recommendations[model_name]
    
    # Find the best match for available memory
    best_memory = 0
    best_config = {'batch_size': 1, 'grad_accum': 64}  # Ultra-safe default
    
    for memory_req, config in model_recs.items():
        if gpu_memory_gb >= memory_req and memory_req > best_memory:
            best_memory = memory_req
            best_config = config
    
    logger.info(f"🎯 Recommended for {model_name} with {gpu_memory_gb:.1f}GB:")
    logger.info(f"   Batch size: {best_config['batch_size']}")
    logger.info(f"   Gradient accumulation: {best_config['grad_accum']}")
    logger.info(f"   Effective batch size: {best_config['batch_size'] * best_config['grad_accum']}")
    
    return best_config
