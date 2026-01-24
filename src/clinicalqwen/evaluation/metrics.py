"""
ClinicalQwen Evaluation Metrics
"""

import torch
import numpy as np
from typing import List, Dict, Any, Optional
from transformers import PreTrainedModel, PreTrainedTokenizer


def calculate_perplexity(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    texts: List[str],
    batch_size: int = 4,
) -> float:
    """
    Calculate perplexity on a list of texts.
    
    Args:
        model: The language model
        tokenizer: The tokenizer
        texts: List of text strings to evaluate
        batch_size: Batch size for evaluation
        
    Returns:
        Average perplexity across all texts
    """
    model.eval()
    total_loss = 0
    total_tokens = 0
    
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            inputs = tokenizer(
                batch, 
                return_tensors="pt", 
                padding=True, 
                truncation=True,
                max_length=512
            ).to(model.device)
            
            outputs = model(**inputs, labels=inputs["input_ids"])
            
            # Calculate loss per token
            loss = outputs.loss.item()
            num_tokens = inputs["attention_mask"].sum().item()
            
            total_loss += loss * num_tokens
            total_tokens += num_tokens
    
    avg_loss = total_loss / total_tokens
    perplexity = np.exp(avg_loss)
    
    return perplexity


def evaluate_response_quality(
    response: str,
    expected_keywords: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Evaluate the quality of a generated response.
    
    Args:
        response: The generated response text
        expected_keywords: Optional list of keywords to check for
        
    Returns:
        Dictionary with quality metrics
    """
    # Basic metrics
    word_count = len(response.split())
    sentence_count = response.count('.') + response.count('!') + response.count('?')
    avg_sentence_length = word_count / max(sentence_count, 1)
    
    # Keyword coverage
    keyword_found = []
    keyword_missing = []
    if expected_keywords:
        response_lower = response.lower()
        for keyword in expected_keywords:
            if keyword.lower() in response_lower:
                keyword_found.append(keyword)
            else:
                keyword_missing.append(keyword)
    
    return {
        "word_count": word_count,
        "sentence_count": sentence_count,
        "avg_sentence_length": round(avg_sentence_length, 1),
        "keywords_found": keyword_found,
        "keywords_missing": keyword_missing,
        "keyword_coverage": len(keyword_found) / len(expected_keywords) if expected_keywords else None,
    }


def batch_evaluate_responses(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    questions: List[str],
    system_prompt: str,
    expected_keywords_per_question: Optional[List[List[str]]] = None,
    max_new_tokens: int = 512,
    temperature: float = 0.7,
) -> Dict[str, Any]:
    """
    Evaluate model responses on a batch of questions.
    
    Args:
        model: The language model
        tokenizer: The tokenizer
        questions: List of questions to ask
        system_prompt: System prompt to use
        expected_keywords_per_question: Optional keywords for each question
        max_new_tokens: Maximum tokens to generate
        temperature: Sampling temperature
        
    Returns:
        Dictionary with evaluation results
    """
    model.eval()
    results = []
    
    for i, question in enumerate(questions):
        # Format prompt
        formatted = f"<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"
        
        inputs = tokenizer(formatted, return_tensors="pt").to(model.device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
            )
        
        response = tokenizer.decode(outputs[0], skip_special_tokens=False)
        response = response.split("<|im_start|>assistant")[-1].split("<|im_end|>")[0].strip()
        
        # Evaluate response
        expected_keywords = expected_keywords_per_question[i] if expected_keywords_per_question else None
        quality = evaluate_response_quality(response, expected_keywords)
        
        results.append({
            "question": question,
            "response": response,
            "quality": quality,
        })
    
    # Summary statistics
    avg_word_count = np.mean([r["quality"]["word_count"] for r in results])
    
    return {
        "results": results,
        "summary": {
            "num_questions": len(questions),
            "avg_response_length": round(avg_word_count, 1),
        }
    }
