# ClinicalQwen

Fine-tuned Qwen 2.5 1.5B for Medical Question Answering using QLoRA (Quantized Low-Rank Adaptation).

## Overview

ClinicalQwen is a parameter-efficient fine-tuned language model specialized for medical question answering. This project demonstrates practical application of modern LLM fine-tuning techniques on medical domain data.

**Model on HuggingFace Hub**: [HarshTomar1234/ClinicalQwen-1.5B-Medical](https://huggingface.co/HarshTomar1234/ClinicalQwen-1.5B-Medical)

**Key Features:**
- QLoRA fine-tuning with 4-bit quantization
- Medical Q&A dataset training (5,000 samples)
- Comprehensive evaluation with BLEU, ROUGE, BERTScore, Perplexity
- Modular training, evaluation, and inference code
- Gradio demo application for interactive usage

## Training Results

| Metric | Value |
|--------|-------|
| Base Model | Qwen/Qwen2.5-1.5B-Instruct |
| Fine-tuning Method | QLoRA (4-bit NF4) |
| Final Loss | 1.8986 |
| Training Time | 2h 26m 29s |
| Total Steps | 313 |
| Trainable Parameters | 9.2M (0.59% of total) |
| Total Parameters | 1,552M |
| Dataset | lavita/medical-qa-datasets |
| Samples Used | 5,000 |
| Hardware | Google Colab T4 GPU (16GB) |

### Training Configuration

| Hyperparameter | Value |
|----------------|-------|
| LoRA Rank (r) | 8 |
| LoRA Alpha | 16 |
| Learning Rate | 2e-4 |
| Batch Size | 2 |
| Gradient Accumulation | 8 |
| Effective Batch Size | 16 |
| Epochs | 1 |
| Max Sequence Length | 512 |
| Optimizer | paged_adamw_8bit |
| Scheduler | Cosine |
| Warmup Ratio | 0.05 |

## Evaluation Results

The model was evaluated on 10 medical benchmark questions using multiple metrics:

| Metric | Score | Interpretation |
|--------|-------|----------------|
| BLEU | 0.0377 | Low (expected - model paraphrases rather than copying) |
| ROUGE-1 | 0.2161 | Moderate unigram overlap |
| ROUGE-2 | 0.0862 | Low bigram overlap |
| ROUGE-L | 0.1775 | Moderate content coverage |
| BERTScore F1 | 0.5739 | Moderate semantic similarity |
| Perplexity | 5.51 | Excellent fluency (lower is better) |
| Keyword Coverage | 72.0% | Good medical vocabulary usage |

### Metric Interpretation

- **BLEU/ROUGE scores are low** because the model generates detailed, paraphrased responses rather than copying reference text verbatim. This is expected behavior for generative models.
- **Perplexity of 5.51** indicates the model generates fluent, confident text.
- **72% keyword coverage** shows the model successfully uses relevant medical terminology.
- **BERTScore** measures semantic similarity; moderate scores indicate room for improvement with additional training epochs.

### Recommendations for Improvement

| Change | Expected Impact |
|--------|-----------------|
| Train for 2-3 epochs | BERTScore +0.10-0.15 |
| Increase samples to 10,000+ | Better generalization |
| Increase LoRA rank to 16 | More model capacity |

## Project Structure

```
clinicalqwen/
├── app/                              # Demo application
│   ├── demo.py                       # Gradio interface
│   └── requirements.txt              # App dependencies
│
├── notebooks/
│   ├── 01_data_exploration.ipynb     # Dataset analysis
│   ├── 02_training_colab.ipynb       # Training notebook (Colab)
│   ├── 03_evaluation_only.ipynb      # Evaluation-only notebook
│   └── clinicalqwen_colab.ipynb      # Complete training run (executed)
│
├── src/clinicalqwen/                 # Source code
│   ├── training/
│   │   ├── config.py                 # TrainingConfig, LoRAConfig
│   │   └── trainer.py                # ClinicalQwenTrainer class
│   ├── evaluation/
│   │   ├── metrics.py                # Perplexity, response quality
│   │   └── benchmark.py              # MedicalBenchmark (15 questions)
│   └── data/
│       ├── dataset.py                # Dataset loading utilities
│       └── formatting.py             # ChatML formatting
│
├── notes/                            # Learning documentation (local only, gitignored)
│   ├── 01_transformer_fundamentals.md
│   ├── 02_attention_mechanism.md
│   ├── 03_lora_qlora.md
│   ├── 04_dataset_preparation.md
│   ├── 05_evaluation_metrics.md
│   ├── 06_bleu_score.md
│   ├── 07_rouge_score.md
│   └── 08_bertscore_perplexity.md
│
├── results/
│   ├── metrics/                      # JSON metrics files
│   │   ├── training_metrics.json
│   │   └── evaluation_results.json
│   └── plots/                        # Visualizations
│       ├── training_visualization.png
│       └── response_wordcloud.png
│
├── configs/                          # YAML configurations
│   └── qwen7b_medical.yaml
│
└── LICENSE                           # Apache 2.0 License
```

## Installation

```bash
# Clone repository
git clone https://github.com/HarshTomar1234/clinicalqwen.git
cd clinicalqwen

# Install dependencies
pip install -e .

# Or install specific requirements
pip install transformers>=4.40.0 peft>=0.10.0 trl>=0.12.0 bitsandbytes datasets gradio
```

## Usage

### Gradio Demo Application

```bash
cd app
pip install -r requirements.txt
python demo.py
```

This launches an interactive web interface for medical Q&A.

### Python Training API

```python
from clinicalqwen import ClinicalQwenTrainer, TrainingConfig

# Configure training
config = TrainingConfig(
    max_samples=5000,
    num_epochs=1,
    learning_rate=2e-4,
)

# Run training pipeline
trainer = ClinicalQwenTrainer(config)
trainer.run_pipeline()
```

### Model Inference

```python
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
import torch

# Load quantized base model
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)

model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-1.5B-Instruct",
    quantization_config=bnb_config,
    device_map="auto",
)

# Load fine-tuned adapter from HuggingFace Hub
model = PeftModel.from_pretrained(model, "HarshTomar1234/ClinicalQwen-1.5B-Medical")
tokenizer = AutoTokenizer.from_pretrained("HarshTomar1234/ClinicalQwen-1.5B-Medical")

# Generate response
prompt = "<|im_start|>system\nYou are a medical assistant.<|im_end|>\n<|im_start|>user\nWhat are the symptoms of diabetes?<|im_end|>\n<|im_start|>assistant\n"
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=256)
print(tokenizer.decode(outputs[0]))
```

## Sample Outputs

**Question:** What are the symptoms of Type 2 diabetes?

**Response:**
> Type 2 diabetes is characterized by high blood sugar levels over time. Some common symptoms include:
> 1. Frequent urination (more than usual)
> 2. Increased thirst and hunger
> 3. Fatigue
> 4. Blurred vision
> 5. Slow healing of cuts and bruises
> 6. Numbness in hands and feet
> 
> If you have any of these symptoms, it is important to see a doctor as soon as possible.

**Question:** How much sleep does an adult need?

**Response:**
> Adults should get 7 to 9 hours of sleep per night, depending on age and individual needs.

## Dependencies

- Python 3.10+
- PyTorch 2.0+
- transformers >= 4.40.0
- peft >= 0.10.0
- trl >= 0.12.0
- bitsandbytes >= 0.42.0
- datasets
- gradio >= 4.0.0 (for demo)
- accelerate >= 0.27.0
- evaluate (for metrics)
- bert-score, rouge-score (for evaluation)

## Methodology

### Dataset Preparation

The medical Q&A dataset (lavita/medical-qa-datasets) contains instruction-response pairs from various medical sources. Each sample is formatted using the ChatML template:

```
<|im_start|>system
You are a knowledgeable medical assistant. Provide accurate, evidence-based medical information. Always recommend consulting a healthcare professional for personal medical advice.<|im_end|>
<|im_start|>user
{medical_question}<|im_end|>
<|im_start|>assistant
{medical_answer}<|im_end|>
```

### QLoRA Fine-tuning

QLoRA (Quantized Low-Rank Adaptation) enables efficient fine-tuning by:
1. Loading the base model in 4-bit precision (NF4 quantization)
2. Adding trainable low-rank adapter layers to attention modules
3. Achieving comparable quality to full fine-tuning with less than 1% trainable parameters

Target modules: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`

### Evaluation Metrics

| Metric | Description |
|--------|-------------|
| BLEU | N-gram precision (word sequence overlap) |
| ROUGE | Recall-oriented content coverage |
| BERTScore | Semantic similarity using BERT embeddings |
| Perplexity | Model confidence/fluency (lower = better) |
| Keyword Coverage | Domain-specific medical term presence |

## Disclaimer

This model is intended for educational and research purposes only. It should not be used as a substitute for professional medical advice, diagnosis, or treatment. Always consult a qualified healthcare provider for medical concerns.

## References

1. Hu, E. J., et al. (2021). LoRA: Low-Rank Adaptation of Large Language Models. arXiv:2106.09685
2. Dettmers, T., et al. (2023). QLoRA: Efficient Finetuning of Quantized LLMs. arXiv:2305.14314
3. Qwen Team. (2024). Qwen2.5 Technical Report. Alibaba Group.
4. Zhang, T., et al. (2020). BERTScore: Evaluating Text Generation with BERT. ICLR.

## License

This project is licensed under the Apache License 2.0. See [LICENSE](LICENSE) for details.
