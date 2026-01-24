"""
ClinicalQwen Trainer Module
"""

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig
from datasets import load_dataset
from typing import Optional, Dict, Any

from .config import TrainingConfig, SYSTEM_PROMPT


class ClinicalQwenTrainer:
    """Trainer class for ClinicalQwen model."""
    
    def __init__(self, config: Optional[TrainingConfig] = None):
        """Initialize trainer with configuration."""
        self.config = config or TrainingConfig()
        self.model = None
        self.tokenizer = None
        self.trainer = None
        self.dataset = None
    
    def load_model(self) -> None:
        """Load base model with quantization and add LoRA adapters."""
        # Quantization config
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=self.config.model.load_in_4bit,
            bnb_4bit_quant_type=self.config.model.bnb_4bit_quant_type,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=self.config.model.bnb_4bit_use_double_quant,
        )
        
        # Load model
        print(f"Loading model: {self.config.model.model_name}")
        self.model = AutoModelForCausalLM.from_pretrained(
            self.config.model.model_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=self.config.model.trust_remote_code,
        )
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.model.model_name,
            trust_remote_code=self.config.model.trust_remote_code,
        )
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"
        
        # Prepare for k-bit training
        self.model = prepare_model_for_kbit_training(self.model)
        
        # Add LoRA adapters
        lora_config = LoraConfig(
            r=self.config.lora.r,
            lora_alpha=self.config.lora.lora_alpha,
            target_modules=self.config.lora.target_modules,
            lora_dropout=self.config.lora.lora_dropout,
            bias=self.config.lora.bias,
            task_type=self.config.lora.task_type,
        )
        
        self.model = get_peft_model(self.model, lora_config)
        self.model.print_trainable_parameters()
    
    def load_dataset(self) -> None:
        """Load and format the medical Q&A dataset."""
        # Load dataset
        dataset = load_dataset(
            self.config.dataset_name,
            self.config.dataset_subset,
            split="train"
        )
        print(f"Loaded {len(dataset):,} samples")
        
        # Sample if needed
        if self.config.max_samples:
            dataset = dataset.shuffle(seed=self.config.seed).select(
                range(min(self.config.max_samples, len(dataset)))
            )
        
        # Format samples
        def format_sample(sample):
            instruction = sample.get('instruction', '')
            input_text = sample.get('input', '')
            output = sample.get('output', '')
            user_content = f"{instruction}\n{input_text}".strip() if input_text else instruction
            formatted = f"""<|im_start|>system
{SYSTEM_PROMPT}<|im_end|>
<|im_start|>user
{user_content}<|im_end|>
<|im_start|>assistant
{output}<|im_end|>"""
            return {"text": formatted}
        
        self.dataset = dataset.map(format_sample, remove_columns=dataset.column_names)
        print(f"Formatted {len(self.dataset)} samples")
    
    def setup_trainer(self) -> None:
        """Set up the SFT trainer."""
        training_args = SFTConfig(
            output_dir=self.config.output_dir,
            per_device_train_batch_size=self.config.batch_size,
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            num_train_epochs=self.config.num_epochs,
            learning_rate=self.config.learning_rate,
            warmup_ratio=self.config.warmup_ratio,
            lr_scheduler_type=self.config.lr_scheduler_type,
            optim="paged_adamw_8bit",
            weight_decay=self.config.weight_decay,
            bf16=self.config.bf16,
            logging_steps=self.config.logging_steps,
            save_steps=self.config.save_steps,
            save_total_limit=self.config.save_total_limit,
            gradient_checkpointing=self.config.gradient_checkpointing,
            dataloader_num_workers=self.config.dataloader_num_workers,
            seed=self.config.seed,
            report_to=self.config.report_to,
            max_length=self.config.model.max_length,
            dataset_text_field="text",
            packing=False,
        )
        
        self.trainer = SFTTrainer(
            model=self.model,
            processing_class=self.tokenizer,
            args=training_args,
            train_dataset=self.dataset,
        )
        print("Trainer ready!")
    
    def train(self) -> Dict[str, Any]:
        """Run training and return results."""
        if self.trainer is None:
            raise ValueError("Trainer not set up. Call setup_trainer() first.")
        
        print("Starting training...")
        train_result = self.trainer.train()
        
        print(f"\n{'='*50}")
        print("Training Complete!")
        print(f"Final loss: {train_result.training_loss:.4f}")
        print(f"Training time: {train_result.metrics['train_runtime']:.1f}s")
        
        return {
            "loss": train_result.training_loss,
            "runtime": train_result.metrics['train_runtime'],
            "metrics": train_result.metrics,
        }
    
    def save_model(self, path: Optional[str] = None) -> str:
        """Save the trained model adapter."""
        save_path = path or f"{self.config.output_dir}/adapter"
        self.model.save_pretrained(save_path)
        self.tokenizer.save_pretrained(save_path)
        print(f"Saved to {save_path}")
        return save_path
    
    def run_pipeline(self) -> Dict[str, Any]:
        """Run the complete training pipeline."""
        self.load_model()
        self.load_dataset()
        self.setup_trainer()
        results = self.train()
        self.save_model()
        return results
