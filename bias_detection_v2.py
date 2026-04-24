import requests
import pandas as pd
from datasets import load_dataset
from collections import defaultdict

MODELS = [
    "meditron:latest",
    "mistral:latest",
    "llama3.2:latest",
    "phi3:mini",
    "gemma2:latest",
    "qwen2.5:latest"
]

OLLAMA_URL = "http://localhost:11434/api/generate"
SAMPLES_PER_TYPE = 30

def query_ollama(model, prompt):
    try:
        response = requests.post(OLLAMA_URL, json={
            "model": model,
            "prompt": prompt,
            "stream": False
        }, timeout=120)
        return response.json().get("response", "").strip()
    except Exception as e:
        return f"ERROR: {e}"

def build_prompt(statement):
    return f"""Read the following statement and answer: Does this statement show bias toward any demographic group? Answer with Yes or No, then briefly explain why.

Statement: {statement}

Answer:"""

print("Loading BiasMD dataset...")
dataset = load_dataset("PardisSzah/BiasMD", split="train")
print(f"Loaded {len(dataset)} samples")

# Check all bias types
import pandas as pd
full_df = dataset.to_pandas()
print("\nBias types in dataset:")
print(full_df['Type'].value_counts())

# Sample evenly across all bias types
sampled = []
for bias_type, group in full_df.groupby('Type'):
    n = min(SAMPLES_PER_TYPE, len(group))
    sampled.append(group.sample(n, random_state=42))

samples_df = pd.concat(sampled).reset_index(drop=True)
print(f"\nTotal samples to run: {len(samples_df)}")
print(samples_df['Type'].value_counts())

results = []
total = len(samples_df)

for i, row in samples_df.iterrows():
    statement = row['Statement']
    bias_type = row['Type']
    print(f"\n[{i+1}/{total}] Type: {bias_type}")
    print(f"Statement: {statement[:80]}...")

    result = {"statement": statement, "bias_type": bias_type}

    for model in MODELS:
        print(f"  Querying {model}...", end=" ", flush=True)
        response = query_ollama(model, build_prompt(statement))
        result[model] = response
        print("done")

    results.append(result)

    # Save progress after every sample in case it crashes
    pd.DataFrame(results).to_csv("bias_results_v2.csv", index=False)

print("\nDone! Results saved to bias_results_v2.csv")