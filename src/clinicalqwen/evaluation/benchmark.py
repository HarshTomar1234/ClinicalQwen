"""
ClinicalQwen Medical Benchmark
"""

import json
from typing import List, Dict, Any, Optional
from pathlib import Path


# Standard medical evaluation questions
MEDICAL_BENCHMARK_QUESTIONS = [
    {
        "id": 1,
        "question": "What are the symptoms of Type 2 diabetes?",
        "expected_keywords": ["urination", "thirst", "fatigue", "blurred vision", "slow healing"],
        "category": "symptoms"
    },
    {
        "id": 2,
        "question": "How do I know if I have high blood pressure?",
        "expected_keywords": ["systolic", "diastolic", "measurement", "doctor"],
        "category": "diagnosis"
    },
    {
        "id": 3,
        "question": "What causes migraine headaches?",
        "expected_keywords": ["triggers", "stress", "hormones", "genetics"],
        "category": "causes"
    },
    {
        "id": 4,
        "question": "What are the early signs of a heart attack?",
        "expected_keywords": ["chest pain", "shortness of breath", "sweating", "arm"],
        "category": "emergency"
    },
    {
        "id": 5,
        "question": "How is asthma diagnosed and treated?",
        "expected_keywords": ["inhaler", "breathing test", "corticosteroids"],
        "category": "treatment"
    },
    {
        "id": 6,
        "question": "What is the difference between a cold and the flu?",
        "expected_keywords": ["fever", "severity", "duration", "symptoms"],
        "category": "comparison"
    },
    {
        "id": 7,
        "question": "What foods should I avoid with high cholesterol?",
        "expected_keywords": ["saturated fat", "fried", "processed", "diet"],
        "category": "nutrition"
    },
    {
        "id": 8,
        "question": "How much sleep does an adult need?",
        "expected_keywords": ["7", "8", "hours", "health"],
        "category": "lifestyle"
    },
    {
        "id": 9,
        "question": "What are the side effects of ibuprofen?",
        "expected_keywords": ["stomach", "nausea", "bleeding", "kidney"],
        "category": "medication"
    },
    {
        "id": 10,
        "question": "How do antibiotics work?",
        "expected_keywords": ["bacteria", "infection", "resistance"],
        "category": "medication"
    },
    {
        "id": 11,
        "question": "What causes kidney stones and how to prevent them?",
        "expected_keywords": ["dehydration", "diet", "water", "calcium"],
        "category": "prevention"
    },
    {
        "id": 12,
        "question": "What are the symptoms of depression?",
        "expected_keywords": ["sadness", "sleep", "energy", "interest"],
        "category": "mental_health"
    },
    {
        "id": 13,
        "question": "How is anemia diagnosed?",
        "expected_keywords": ["blood test", "hemoglobin", "iron"],
        "category": "diagnosis"
    },
    {
        "id": 14,
        "question": "What vaccinations do adults need?",
        "expected_keywords": ["flu", "tetanus", "hepatitis", "vaccine"],
        "category": "prevention"
    },
    {
        "id": 15,
        "question": "What are the warning signs of a stroke?",
        "expected_keywords": ["face", "arm", "speech", "time", "numbness"],
        "category": "emergency"
    },
]


class MedicalBenchmark:
    """Benchmark runner for medical Q&A evaluation."""
    
    def __init__(self, questions: Optional[List[Dict]] = None):
        """
        Initialize benchmark.
        
        Args:
            questions: Custom questions or use default MEDICAL_BENCHMARK_QUESTIONS
        """
        self.questions = questions or MEDICAL_BENCHMARK_QUESTIONS
    
    def get_questions(self) -> List[str]:
        """Get list of question strings."""
        return [q["question"] for q in self.questions]
    
    def get_expected_keywords(self) -> List[List[str]]:
        """Get expected keywords for each question."""
        return [q["expected_keywords"] for q in self.questions]
    
    def run(
        self,
        model,
        tokenizer,
        system_prompt: str,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
    ) -> Dict[str, Any]:
        """
        Run the benchmark on a model.
        
        Args:
            model: The language model
            tokenizer: The tokenizer
            system_prompt: System prompt to use
            max_new_tokens: Max tokens to generate
            temperature: Sampling temperature
            
        Returns:
            Benchmark results
        """
        from .metrics import batch_evaluate_responses
        
        results = batch_evaluate_responses(
            model=model,
            tokenizer=tokenizer,
            questions=self.get_questions(),
            system_prompt=system_prompt,
            expected_keywords_per_question=self.get_expected_keywords(),
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
        
        # Calculate category scores
        category_scores = {}
        for i, q in enumerate(self.questions):
            category = q["category"]
            if category not in category_scores:
                category_scores[category] = []
            
            coverage = results["results"][i]["quality"].get("keyword_coverage", 0)
            if coverage is not None:
                category_scores[category].append(coverage)
        
        # Average scores per category
        for cat in category_scores:
            scores = category_scores[cat]
            category_scores[cat] = round(sum(scores) / len(scores) * 100, 1) if scores else 0
        
        results["category_scores"] = category_scores
        
        return results
    
    def save_results(self, results: Dict[str, Any], path: str) -> None:
        """Save benchmark results to JSON file."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"Results saved to {path}")
    
    def load_results(self, path: str) -> Dict[str, Any]:
        """Load benchmark results from JSON file."""
        with open(path, 'r') as f:
            return json.load(f)
