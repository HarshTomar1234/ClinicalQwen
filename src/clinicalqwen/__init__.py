"""
ClinicalQwen - Fine-tuned Qwen for Medical Question Answering

A research project demonstrating QLoRA fine-tuning of Qwen 2.5 for medical Q&A.
"""

__version__ = "0.1.0"

from .training import (
    TrainingConfig,
    ClinicalQwenTrainer,
    SYSTEM_PROMPT,
)
from .evaluation import (
    MedicalBenchmark,
    calculate_perplexity,
    evaluate_response_quality,
)
from .data import (
    load_medical_dataset,
    format_to_chatml,
    format_inference_prompt,
)

__all__ = [
    "TrainingConfig",
    "ClinicalQwenTrainer",
    "SYSTEM_PROMPT",
    "MedicalBenchmark",
    "calculate_perplexity",
    "evaluate_response_quality",
    "load_medical_dataset",
    "format_to_chatml",
    "format_inference_prompt",
]
