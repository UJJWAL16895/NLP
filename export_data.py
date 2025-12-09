import pandas as pd
import json
import numpy as np

class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NpEncoder, self).default(obj)

def export_data():
    try:
        df = pd.read_csv('data/sentiment_results.csv')
        
        # Calculate stats
        sentiment_counts = df['sentiment_label'].value_counts().to_dict()
        
        # Group by language and sentiment
        by_lang = df.groupby(['language', 'sentiment_label']).size().unstack(fill_value=0)
        lang_counts = by_lang.to_dict(orient='index')
        
        data = {
            'records': df.to_dict(orient='records'),
            'stats': {
                'total': len(df),
                'sentiment_counts': sentiment_counts,
                'by_language': lang_counts
            }
        }
        
        js_content = f"const SENTIMENT_DATA = {json.dumps(data, indent=2, cls=NpEncoder)};"
        
        with open('data/data.js', 'w', encoding='utf-8') as f:
            f.write(js_content)
            
        print("Data exported to data/data.js")
        
    except Exception as e:
        print(f"Error exporting data: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    export_data()
