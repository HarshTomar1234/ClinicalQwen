"""
ClinicalQwen - Medical Q&A Demo
A Gradio interface for the fine-tuned ClinicalQwen model.
"""

import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
import os

# Configuration
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_PATH = os.path.join(os.path.dirname(__file__), "..", "clinicalqwen-output", "adapter")

# System prompt
SYSTEM_PROMPT = """You are a knowledgeable medical assistant. Provide accurate, evidence-based medical information. Always recommend consulting a healthcare professional for personal medical advice."""

# Example questions
EXAMPLES = [
    "What are the symptoms of Type 2 diabetes?",
    "How do I know if I have high blood pressure?",
    "What causes migraine headaches?",
    "What are the early signs of a heart attack?",
    "How is asthma diagnosed and treated?",
    "What is the difference between a cold and the flu?",
    "What foods should I avoid with high cholesterol?",
    "What are the warning signs of a stroke?",
]

# Global model variables
model = None
tokenizer = None


def load_model():
    """Load the model and tokenizer."""
    global model, tokenizer
    
    if model is not None:
        return "Model already loaded!"
    
    print("Loading model...")
    
    # Check if adapter exists locally
    if os.path.exists(ADAPTER_PATH):
        # Load with adapter
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        
        base_model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )
        
        model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
        tokenizer = AutoTokenizer.from_pretrained(ADAPTER_PATH, trust_remote_code=True)
    else:
        # Load base model only (for demo without adapter)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
        )
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    
    tokenizer.pad_token = tokenizer.eos_token
    model.eval()
    
    return "✅ Model loaded successfully!"


def generate_response(question: str, max_tokens: int = 512, temperature: float = 0.7) -> str:
    """Generate a response to a medical question."""
    global model, tokenizer
    
    if model is None:
        return "⚠️ Please load the model first by clicking 'Load Model'."
    
    if not question.strip():
        return "⚠️ Please enter a question."
    
    # Format prompt using ChatML
    formatted = f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"
    
    inputs = tokenizer(formatted, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=temperature,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            top_p=0.9,
            repetition_penalty=1.1,
        )
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=False)
    response = response.split("<|im_start|>assistant")[-1].split("<|im_end|>")[0].strip()
    
    # Clean up any remaining special tokens
    response = response.replace("<|im_end|>", "").strip()
    
    return response


def create_demo():
    """Create the Gradio demo interface."""
    
    with gr.Blocks(
        title="ClinicalQwen - Medical Q&A",
        theme=gr.themes.Soft(primary_hue="blue"),
        css="""
        .gradio-container { max-width: 900px !important; }
        .disclaimer { background-color: #fff3cd; padding: 10px; border-radius: 5px; margin-bottom: 10px; }
        """
    ) as demo:
        
        gr.Markdown("""
        # 🏥 ClinicalQwen - Medical Q&A Assistant
        
        Fine-tuned Qwen 2.5 1.5B model for medical question answering.
        
        <div class="disclaimer">
        ⚠️ <b>Disclaimer:</b> This is a demonstration model for educational purposes only. 
        Always consult a qualified healthcare professional for medical advice.
        </div>
        """)
        
        with gr.Row():
            load_btn = gr.Button("🔄 Load Model", variant="primary")
            status = gr.Textbox(label="Status", value="Model not loaded", interactive=False)
        
        load_btn.click(fn=load_model, outputs=status)
        
        gr.Markdown("---")
        
        with gr.Row():
            with gr.Column(scale=2):
                question = gr.Textbox(
                    label="Your Medical Question",
                    placeholder="e.g., What are the symptoms of diabetes?",
                    lines=3,
                )
                
                with gr.Row():
                    max_tokens = gr.Slider(
                        minimum=64, maximum=1024, value=512, step=64,
                        label="Max Response Length"
                    )
                    temperature = gr.Slider(
                        minimum=0.1, maximum=1.0, value=0.7, step=0.1,
                        label="Temperature (Creativity)"
                    )
                
                submit_btn = gr.Button("🔍 Get Answer", variant="primary")
            
            with gr.Column(scale=3):
                response = gr.Textbox(
                    label="Medical Assistant Response",
                    lines=15,
                    interactive=False,
                )
        
        submit_btn.click(
            fn=generate_response,
            inputs=[question, max_tokens, temperature],
            outputs=response,
        )
        
        gr.Markdown("### 📋 Example Questions")
        gr.Examples(
            examples=[[q] for q in EXAMPLES],
            inputs=question,
        )
        
        gr.Markdown("""
        ---
        ### About This Model
        
        | Attribute | Value |
        |-----------|-------|
        | Base Model | Qwen/Qwen2.5-1.5B-Instruct |
        | Fine-tuning | QLoRA (4-bit) |
        | Dataset | Medical Q&A (5,000 samples) |
        | Training Loss | 1.8986 |
        
        **GitHub**: [ClinicalQwen Repository](https://github.com/HarshTomar1234/ClinicalQwen)
        """)
    
    return demo


if __name__ == "__main__":
    demo = create_demo()
    demo.launch(share=False)
