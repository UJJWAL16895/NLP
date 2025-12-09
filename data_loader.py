import os
import pandas as pd
from datasets import load_dataset

def load_data():
    print("Loading dataset kdave/Indian_Financial_News...")
    dataset = load_dataset("kdave/Indian_Financial_News", split="train")
    df = pd.DataFrame(dataset)
    
    # Rename columns for consistency
    df = df.rename(columns={'Summary': 'text', 'Sentiment': 'original_sentiment'})
    
    # Filter for relevant content (MSME related keywords if possible, or just all)
    # For now, we keep all to ensure we have enough data, or maybe filter for 'MSME', 'SME', 'Small Business'
    # msme_keywords = ['msme', 'sme', 'small business', 'startup', 'micro', 'medium enterprise']
    # df['is_msme'] = df['text'].str.lower().apply(lambda x: any(k in x for k in msme_keywords))
    # df = df[df['is_msme']] # Optional: might reduce data too much
    
    # Create data directory
    os.makedirs('data', exist_ok=True)
    
    output_path = 'data/raw_data.csv'
    df.to_csv(output_path, index=False)
    print(f"Data saved to {output_path}")
    print(f"Total records: {len(df)}")
    return df

if __name__ == "__main__":
    load_data()
