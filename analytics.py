import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
import numpy as np
from datetime import datetime, timedelta
import random

class AnalyticsEngine:
    def __init__(self, data_path='data/sentiment_results.csv'):
        self.data_path = data_path
        self.df = self._load_data()

    def _load_data(self):
        try:
            df = pd.read_csv(self.data_path)
            # Simulate dates if missing (for trend analysis demo)
            if 'date' not in df.columns:
                # Assign random dates within last 30 days
                end_date = datetime.now()
                start_date = end_date - timedelta(days=30)
                dates = [start_date + timedelta(days=random.randint(0, 30)) for _ in range(len(df))]
                df['date'] = [d.strftime("%Y-%m-%d") for d in dates]
            return df
        except Exception as e:
            print(f"Error loading data for analytics: {e}")
            return pd.DataFrame()

    def get_sentiment_trends(self):
        if self.df.empty:
            return {}
        
        # Group by date and sentiment
        trend = self.df.groupby(['date', 'sentiment_label']).size().unstack(fill_value=0)
        trend = trend.sort_index()
        
        return {
            'dates': trend.index.tolist(),
            'positive': trend.get('Positive', pd.Series(0, index=trend.index)).tolist(),
            'neutral': trend.get('Neutral', pd.Series(0, index=trend.index)).tolist(),
            'negative': trend.get('Negative', pd.Series(0, index=trend.index)).tolist()
        }

    def get_top_keywords(self, top_n=10):
        if self.df.empty:
            return {}

        # Simple stop words list (can be expanded)
        stop_words = 'english'
        
        results = {}
        for sentiment in ['Positive', 'Negative']:
            subset = self.df[self.df['sentiment_label'] == sentiment]
            if subset.empty:
                results[sentiment] = []
                continue
                
            text = subset['translated_text'].fillna('').tolist()
            if not text:
                results[sentiment] = []
                continue

            try:
                vectorizer = CountVectorizer(stop_words=stop_words, max_features=top_n, ngram_range=(1, 2))
                X = vectorizer.fit_transform(text)
                counts = X.sum(axis=0).A1
                words = vectorizer.get_feature_names_out()
                
                # Zip and sort
                word_counts = list(zip(words, counts))
                word_counts.sort(key=lambda x: x[1], reverse=True)
                
                results[sentiment] = [{'word': w, 'count': int(c)} for w, c in word_counts]
            except ValueError:
                # Handle empty vocabulary error
                results[sentiment] = []
                
        return results

if __name__ == "__main__":
    engine = AnalyticsEngine()
    print("Trends:", engine.get_sentiment_trends().keys())
    print("Keywords:", engine.get_top_keywords())
