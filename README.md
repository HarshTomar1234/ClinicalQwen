# ClinicalQwen

Fine-tuned Qwen 2.5 Language Model for Medical Question Answering

## Project Overview

ClinicalQwen is a research project focused on fine-tuning the Qwen 2.5 large language model for medical domain question answering. This project demonstrates practical application of:

- Parameter-Efficient Fine-Tuning (PEFT) using QLoRA
- Medical domain dataset preparation and formatting
- Ablation studies for hyperparameter optimization
- Model evaluation and deployment

## Technical Specifications

| Component | Details |
|-----------|---------|
| Base Model | Qwen/Qwen2.5-7B-Instruct |
| Fine-tuning Method | QLoRA (4-bit quantization with LoRA) |
| Dataset | lavita/medical-qa-datasets (239K samples) |
| Training Framework | Unsloth + TRL |
| Hardware | Kaggle T4 GPU (16GB VRAM) |

## Project Structure

```
clinicalqwen/
├── notebooks/                   # Training and evaluation notebooks
│   ├── 01_data_exploration.ipynb
│   ├── 02_training.ipynb            # Main training notebook (Kaggle)
│   └── 03_evaluation.ipynb
│
├── notes/                       # Learning documentation
│   ├── 01_transformer_fundamentals.md
│   ├── 02_attention_mechanism.md
│   ├── 03_lora_qlora.md
│   ├── 04_dataset_preparation.md
│   └── 05_training_dynamics.md
│
├── src/clinicalqwen/            # Source code
│   ├── data/                    # Data loading and preprocessing
│   ├── training/                # Training utilities
│   └── evaluation/              # Evaluation metrics
│
├── configs/                     # Training configurations
│   └── qwen7b_medical.yaml
│
├── results/                     # Training outputs
│   ├── metrics/                 # Loss curves, accuracy
│   └── plots/                   # Visualization
│
├── app/                         # Gradio demo application
│   └── demo.py
│
└── docs/                        # Additional documentation
    ├── architecture.md
    └── methodology.md
```

## Methodology

### 1. Dataset Preparation

The medical Q&A dataset contains instruction-response pairs from various medical sources including PubMed abstracts and clinical guidelines. Each sample is formatted using the ChatML template:

```
<|im_start|>system
You are a knowledgeable medical assistant...<|im_end|>
<|im_start|>user
{medical_question}<|im_end|>
<|im_start|>assistant
{medical_answer}<|im_end|>
```

### 2. Fine-tuning Approach

We use QLoRA (Quantized Low-Rank Adaptation) which:
- Loads base model in 4-bit precision (NF4 quantization)
- Adds trainable low-rank adapter layers
- Achieves full fine-tuning quality with ~1% trainable parameters

Key hyperparameters:
- LoRA Rank: 32
- LoRA Alpha: 64
- Learning Rate: 1e-4
- Batch Size: 16 (with gradient accumulation)
- Epochs: 2

### 3. Evaluation

Model performance is evaluated on:
- Perplexity on held-out medical questions
- Qualitative comparison with base model
- Response coherence and medical accuracy

## Results

Training metrics, loss curves, and ablation study results are documented in the `results/` directory and summarized in the learning notes.

## Usage

### Running Training (Kaggle)

1. Upload `notebooks/02_training.ipynb` to Kaggle
2. Enable GPU accelerator (T4)
3. Run all cells
4. Download trained adapter weights

### Local Inference

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# Load base model
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")

# Load fine-tuned adapter
model = PeftModel.from_pretrained(model, "path/to/adapter")

# Generate response
prompt = "What are the symptoms of diabetes?"
inputs = tokenizer(prompt, return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=256)
print(tokenizer.decode(outputs[0]))
```

## Learning Notes

Detailed technical notes documenting concepts learned during this project:

1. [Transformer Fundamentals](notes/01_transformer_fundamentals.md)
2. [Attention Mechanism Deep Dive](notes/02_attention_mechanism.md)
3. [LoRA and QLoRA Explained](notes/03_lora_qlora.md)
4. [Dataset Preparation for LLMs](notes/04_dataset_preparation.md)
5. [Training Dynamics and Optimization](notes/05_training_dynamics.md)

## Dependencies

- Python 3.10+
- PyTorch 2.0+
- Transformers
- PEFT
- Unsloth
- TRL
- bitsandbytes

## References

1. Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models" (2021)
2. Dettmers et al., "QLoRA: Efficient Finetuning of Quantized LLMs" (2023)
3. Qwen Team, "Qwen2.5 Technical Report" (2024)

## License

MIT License
