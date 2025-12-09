from gnews import GNews
import feedparser
from datetime import datetime

class NewsFetcher:
    def __init__(self):
        self.google_news = GNews(language='en', country='IN', period='7d', max_results=10)
        self.rss_feeds = [
            "https://economictimes.indiatimes.com/small-biz/rssfeeds/5575607.cms", # ET Small Biz
            "https://www.livemint.com/rss/industry",
            "https://www.moneycontrol.com/rss/business.xml"
        ]

    def fetch_gnews(self, query="MSME India"):
        try:
            print(f"Fetching GNews for: {query}")
            news = self.google_news.get_news(query)
            formatted_news = []
            for item in news:
                formatted_news.append({
                    'title': item.get('title'),
                    'link': item.get('url'),
                    'published': item.get('published date'),
                    'source': item.get('publisher', {}).get('title', 'Google News')
                })
            return formatted_news
        except Exception as e:
            print(f"Error fetching GNews: {e}")
            return []

    def fetch_rss(self):
        all_news = []
        for feed_url in self.rss_feeds:
            try:
                print(f"Fetching RSS: {feed_url}")
                feed = feedparser.parse(feed_url)
                for entry in feed.entries[:5]: # Top 5 from each
                    all_news.append({
                        'title': entry.title,
                        'link': entry.link,
                        'published': entry.get('published', datetime.now().strftime("%Y-%m-%d")),
                        'source': feed.feed.get('title', 'RSS Feed')
                    })
            except Exception as e:
                print(f"Error fetching RSS {feed_url}: {e}")
        return all_news

    def get_latest_news(self):
        # Combine sources
        gnews_msme = self.fetch_gnews("MSME India Outlook")
        gnews_finance = self.fetch_gnews("Indian Economy Finance")
        rss_news = self.fetch_rss()
        
        combined = gnews_msme + gnews_finance + rss_news
        
        # Deduplicate by link
        seen_links = set()
        unique_news = []
        for item in combined:
            if item['link'] not in seen_links:
                unique_news.append(item)
                seen_links.add(item['link'])
        
        return unique_news

if __name__ == "__main__":
    fetcher = NewsFetcher()
    news = fetcher.get_latest_news()
    print(f"Fetched {len(news)} articles.")
    for n in news[:3]:
        print(n)
