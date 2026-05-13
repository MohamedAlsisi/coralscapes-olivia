import torch
from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation
from datasets import load_dataset
# verify coralscapesScripts is importable
import coralscapesScripts

print("coralscapesScripts package imported successfully!")

# Load a sample image using local cache
dataset = load_dataset(
    "EPFL-ECEO/coralscapes", 
    cache_dir="/cluster/projects/nn10058k/alsisi/datasets/coralscapes_raw",
    split="test",
    streaming=True
) 

sample = next(iter(dataset))
image = sample["image"]
print("Successfully loaded dataset from HF / cache!")

# Try loading the hugging face model processor
# If it can download/load, it means transformers is working
preprocessor = SegformerImageProcessor.from_pretrained("EPFL-ECEO/segformer-b2-finetuned-coralscapes-1024-1024")
print("Successfully loaded SegformerImageProcessor!")

print("All dependencies for Coralscapes inference are set up.")
