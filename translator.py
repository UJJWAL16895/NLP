import pandas as pd
from deep_translator import GoogleTranslator
import time
from tqdm import tqdm

# Indian Scheduled Languages (approximate codes supported by Google Translate)
LANGUAGES = {
    'Assamese': 'as', 'Bengali': 'bn', 'Bodo': 'brx', 'Dogri': 'doi',
    'Gujarati': 'gu', 'Hindi': 'hi', 'Kannada': 'kn', 'Kashmiri': 'ks',
    'Konkani': 'gom', 'Maithili': 'mai', 'Malayalam': 'ml', 'Manipuri': 'mni-Mtei',
    'Marathi': 'mr', 'Nepali': 'ne', 'Odia': 'or', 'Punjabi': 'pa',
    'Sanskrit': 'sa', 'Santhali': 'sat', 'Sindhi': 'sd', 'Tamil': 'ta',
    'Telugu': 'te', 'Urdu': 'ur'
}

def translate_text(text, target_lang):
    try:
        # GoogleTranslator usually handles auto-detection of source
        return GoogleTranslator(source='auto', target=target_lang).translate(text)
    except Exception as e:
        return None

def generate_multilingual_data():
    print("Loading raw data...")
    df = pd.read_csv('data/raw_data.csv')
    
    # Take a small sample to avoid rate limits and long processing
    # We will generate 5 translated examples for EACH language
    sample_size_per_lang = 2
    source_texts = df['text'].dropna().head(sample_size_per_lang * len(LANGUAGES)).tolist()
    
    multilingual_data = []
    
    print(f"Generating multilingual dataset for {len(LANGUAGES)} languages...")
    
    text_idx = 0
    for lang_name, lang_code in tqdm(LANGUAGES.items()):
        # Select unique texts for each language to diversify
        current_texts = source_texts[text_idx : text_idx + sample_size_per_lang]
        text_idx += sample_size_per_lang
        
        for text in current_texts:
            translated = translate_text(text, lang_code)
            if translated:
                multilingual_data.append({
                    'original_text': text,
                    'translated_text': translated,
                    'language': lang_name,
                    'lang_code': lang_code
                })
            time.sleep(0.5) # Rate limit respect
            
    out_df = pd.DataFrame(multilingual_data)
    output_path = 'data/multilingual_data.csv'
    out_df.to_csv(output_path, index=False)
    print(f"Saved {len(out_df)} multilingual records to {output_path}")

if __name__ == "__main__":
    generate_multilingual_data()
