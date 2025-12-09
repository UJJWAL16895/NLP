import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
from datasets import Dataset

def fine_tune_model():
    print("Loading data for fine-tuning...")
    # Load the raw English data + translated data if available
    # For better quality, we might stick to English or high-quality translations
    # Let's use the raw data (English) + translated data
    
    try:
        df_raw = pd.read_csv('data/raw_data.csv')
        df_trans = pd.read_csv('data/multilingual_data.csv')
        
        # Prepare training data
        # Raw data: 'Summary' -> text, 'Sentiment' -> label
        # Translated: 'translated_text' -> text, 'original_sentiment' -> label
        
        data = []
        
        # Process Raw Data
        for _, row in df_raw.iterrows():
            if pd.notna(row.get('text')) and pd.notna(row.get('original_sentiment')):
                data.append({'text': row['text'], 'label': row['original_sentiment']})
                
        # Process Translated Data
        for _, row in df_trans.iterrows():
            if pd.notna(row.get('translated_text')) and pd.notna(row.get('original_sentiment')):
                data.append({'text': row['translated_text'], 'label': row['original_sentiment']})
                
        df = pd.DataFrame(data)
        
        # Map labels to integers
        label_map = {'Negative': 0, 'Neutral': 1, 'Positive': 2}
        df['label'] = df['label'].map(label_map)
        df = df.dropna(subset=['label'])
        df['label'] = df['label'].astype(int)
        
        print(f"Total training samples: {len(df)}")
        
        # Split
        train_df, val_df = train_test_split(df, test_size=0.1, random_state=42)
        
        train_dataset = Dataset.from_pandas(train_df)
        val_dataset = Dataset.from_pandas(val_df)
        
        model_name = "google/muril-base-cased"
        print(f"Loading model: {model_name}...")
        
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=3)
        
        def tokenize_function(examples):
            return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=128)
            
        tokenized_train = train_dataset.map(tokenize_function, batched=True)
        tokenized_val = val_dataset.map(tokenize_function, batched=True)
        
        training_args = TrainingArguments(
            output_dir="./results",
            eval_strategy="epoch",
            learning_rate=2e-5,
            per_device_train_batch_size=8, # Low batch size for CPU/low-mem GPU
            per_device_eval_batch_size=8,
            num_train_epochs=1, # Just 1 epoch for demonstration
            weight_decay=0.01,
            save_total_limit=1,
            use_cpu=not torch.cuda.is_available()
        )
        
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=tokenized_train,
            eval_dataset=tokenized_val,
        )
        
        print("Starting training (this may take a while)...")
        trainer.train()
        
        print("Saving fine-tuned model...")
        model.save_pretrained("./fine_tuned_indicbert")
        tokenizer.save_pretrained("./fine_tuned_indicbert")
        print("Model saved to ./fine_tuned_indicbert")
        
    except Exception as e:
        print(f"Error during fine-tuning: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    fine_tune_model()
