from datasets import load_dataset

try:
    print("Loading dataset kdave/Indian_Financial_News...")
    dataset = load_dataset("kdave/Indian_Financial_News", split="train[:100]")
    print("Success! Sample data:")
    print(dataset[0])
except Exception as e:
    print(f"Error loading dataset: {e}")
