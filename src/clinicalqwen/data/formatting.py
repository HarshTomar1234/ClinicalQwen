"""
ClinicalQwen Data Formatting Utilities
"""

from typing import Dict, Any, Optional


# Default system prompt for medical assistant
SYSTEM_PROMPT = """You are a knowledgeable medical assistant. Provide accurate, evidence-based medical information. Always recommend consulting a healthcare professional for personal medical advice."""


def format_to_chatml(
    instruction: str,
    output: str,
    input_text: Optional[str] = None,
    system_prompt: Optional[str] = None,
) -> str:
    """
    Format a single sample to ChatML format.
    
    Args:
        instruction: The instruction/question
        output: The expected output/answer
        input_text: Optional additional input context
        system_prompt: Optional custom system prompt
        
    Returns:
        Formatted ChatML string
    """
    system = system_prompt or SYSTEM_PROMPT
    
    # Combine instruction and input
    if input_text and input_text.strip():
        user_content = f"{instruction}\n{input_text}".strip()
    else:
        user_content = instruction.strip()
    
    formatted = f"""<|im_start|>system
{system}<|im_end|>
<|im_start|>user
{user_content}<|im_end|>
<|im_start|>assistant
{output}<|im_end|>"""
    
    return formatted


def format_sample(sample: Dict[str, Any], system_prompt: Optional[str] = None) -> Dict[str, str]:
    """
    Format a dataset sample to ChatML format.
    
    Args:
        sample: Dictionary with 'instruction', 'input', 'output' keys
        system_prompt: Optional custom system prompt
        
    Returns:
        Dictionary with 'text' key containing formatted string
    """
    instruction = sample.get('instruction', '') or ''
    input_text = sample.get('input', '') or ''
    output = sample.get('output', '') or ''
    
    formatted = format_to_chatml(
        instruction=instruction,
        output=output,
        input_text=input_text,
        system_prompt=system_prompt,
    )
    
    return {"text": formatted}


def format_inference_prompt(
    question: str,
    system_prompt: Optional[str] = None,
) -> str:
    """
    Format a question for inference (without the assistant response).
    
    Args:
        question: The user's question
        system_prompt: Optional custom system prompt
        
    Returns:
        Formatted prompt ready for generation
    """
    system = system_prompt or SYSTEM_PROMPT
    
    formatted = f"""<|im_start|>system
{system}<|im_end|>
<|im_start|>user
{question}<|im_end|>
<|im_start|>assistant
"""
    
    return formatted


def extract_response(generated_text: str) -> str:
    """
    Extract the assistant response from generated text.
    
    Args:
        generated_text: Full generated text including prompt
        
    Returns:
        Just the assistant's response
    """
    # Split on assistant marker and get last part
    if "<|im_start|>assistant" in generated_text:
        response = generated_text.split("<|im_start|>assistant")[-1]
    else:
        response = generated_text
    
    # Remove end token
    if "<|im_end|>" in response:
        response = response.split("<|im_end|}")[0]
    
    return response.strip()
