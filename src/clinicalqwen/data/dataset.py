"""
ClinicalQwen Data Loading and Dataset Utilities
"""

from datasets import load_dataset, Dataset
from typing import Optional, Dict, Any, List


def load_medical_dataset(
    dataset_name: str = "lavita/medical-qa-datasets",
    subset: str = "all-processed",
    split: str = "train",
    max_samples: Optional[int] = None,
    seed: int = 42,
) -> Dataset:
    """
    Load medical Q&A dataset from HuggingFace.
    
    Args:
        dataset_name: HuggingFace dataset name
        subset: Dataset subset/config
        split: Dataset split (train/test/validation)
        max_samples: Maximum number of samples to load
        seed: Random seed for shuffling
        
    Returns:
        HuggingFace Dataset object
    """
    dataset = load_dataset(dataset_name, subset, split=split)
    print(f"Loaded {len(dataset):,} samples from {dataset_name}")
    
    if max_samples and max_samples < len(dataset):
        dataset = dataset.shuffle(seed=seed).select(range(max_samples))
        print(f"Sampled {len(dataset):,} samples")
    
    return dataset


def get_dataset_statistics(dataset: Dataset) -> Dict[str, Any]:
    """
    Calculate statistics for a medical Q&A dataset.
    
    Args:
        dataset: HuggingFace Dataset object
        
    Returns:
        Dictionary with dataset statistics
    """
    # Get text lengths
    instruction_lens = []
    input_lens = []
    output_lens = []
    
    for sample in dataset:
        instruction_lens.append(len(sample.get('instruction', '') or ''))
        input_lens.append(len(sample.get('input', '') or ''))
        output_lens.append(len(sample.get('output', '') or ''))
    
    import numpy as np
    
    return {
        "total_samples": len(dataset),
        "columns": dataset.column_names,
        "instruction_length": {
            "mean": round(np.mean(instruction_lens), 1),
            "median": round(np.median(instruction_lens), 1),
            "max": max(instruction_lens),
        },
        "input_length": {
            "mean": round(np.mean(input_lens), 1),
            "median": round(np.median(input_lens), 1),
            "max": max(input_lens),
        },
        "output_length": {
            "mean": round(np.mean(output_lens), 1),
            "median": round(np.median(output_lens), 1),
            "max": max(output_lens),
        },
    }


def split_dataset(
    dataset: Dataset,
    test_size: float = 0.1,
    seed: int = 42,
) -> Dict[str, Dataset]:
    """
    Split dataset into train and test sets.
    
    Args:
        dataset: HuggingFace Dataset object
        test_size: Fraction of data for test set
        seed: Random seed
        
    Returns:
        Dictionary with 'train' and 'test' datasets
    """
    split = dataset.train_test_split(test_size=test_size, seed=seed)
    return {
        "train": split["train"],
        "test": split["test"],
    }
