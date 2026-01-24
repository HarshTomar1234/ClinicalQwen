"""
ClinicalQwen Training Configuration
"""

from dataclasses import dataclass, field
from typing import Optional, List


@dataclass
class ModelConfig:
    """Model configuration for ClinicalQwen."""
    
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"
    max_length: int = 512
    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True
    trust_remote_code: bool = True


@dataclass
class LoRAConfig:
    """LoRA adapter configuration."""
    
    r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    bias: str = "none"
    task_type: str = "CAUSAL_LM"
    target_modules: List[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ])


@dataclass
class TrainingConfig:
    """Training configuration for ClinicalQwen."""
    
    # Model settings
    model: ModelConfig = field(default_factory=ModelConfig)
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    
    # Training hyperparameters
    num_epochs: int = 1
    batch_size: int = 2
    gradient_accumulation_steps: int = 8
    learning_rate: float = 2e-4
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    lr_scheduler_type: str = "cosine"
    
    # Data settings
    max_samples: Optional[int] = 5000
    dataset_name: str = "lavita/medical-qa-datasets"
    dataset_subset: str = "all-processed"
    
    # Output settings
    output_dir: str = "./clinicalqwen-output"
    logging_steps: int = 10
    save_steps: int = 500
    save_total_limit: int = 2
    
    # Precision
    bf16: bool = True
    gradient_checkpointing: bool = True
    
    # Misc
    seed: int = 42
    dataloader_num_workers: int = 0
    report_to: str = "none"
    
    @property
    def effective_batch_size(self) -> int:
        """Calculate effective batch size."""
        return self.batch_size * self.gradient_accumulation_steps
    
    def to_dict(self) -> dict:
        """Convert config to dictionary."""
        return {
            "model_name": self.model.model_name,
            "max_length": self.model.max_length,
            "lora_r": self.lora.r,
            "lora_alpha": self.lora.lora_alpha,
            "num_epochs": self.num_epochs,
            "batch_size": self.batch_size,
            "gradient_accumulation": self.gradient_accumulation_steps,
            "learning_rate": self.learning_rate,
            "max_samples": self.max_samples,
            "output_dir": self.output_dir,
        }


# Default configuration
DEFAULT_CONFIG = TrainingConfig()

# System prompt for medical assistant
SYSTEM_PROMPT = """You are a knowledgeable medical assistant. Provide accurate, evidence-based medical information. Always recommend consulting a healthcare professional for personal medical advice."""
