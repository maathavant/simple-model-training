import requests
from bs4 import BeautifulSoup
import json
import time
import re
from urllib.parse import urljoin, urlparse
from typing import List, Dict, Set
import os

class W3SchoolsJavaCrawler:
    def __init__(self, base_url: str = "https://www.w3schools.com/java/"):
        self.base_url = base_url
        self.visited_urls: Set[str] = set()
        self.java_content: List[Dict] = []
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36'
        })
        
    def get_java_tutorial_links(self) -> List[str]:
        """Get all Java tutorial page links from W3Schools."""
        try:
            response = self.session.get(self.base_url)
            response.raise_for_status()
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Find the navigation menu with Java topics
            links = []
            
            # Look for navigation links in the sidebar
            nav_elements = soup.find_all(['a'], href=re.compile(r'/java/'))
            
            for element in nav_elements:
                href = element.get('href')
                if href and '/java/' in href:
                    full_url = urljoin(self.base_url, href)
                    if full_url not in self.visited_urls:
                        links.append(full_url)
            
            # Also get links from the main content area
            content_links = soup.find_all('a', href=re.compile(r'java_'))
            for link in content_links:
                href = link.get('href')
                if href:
                    full_url = urljoin(self.base_url, href)
                    if full_url not in self.visited_urls:
                        links.append(full_url)
            
            return list(set(links))  # Remove duplicates
            
        except Exception as e:
            print(f"Error getting tutorial links: {e}")
            return []
    
    def extract_content_from_page(self, url: str) -> Dict:
        """Extract Java content from a specific W3Schools page."""
        try:
            response = self.session.get(url)
            response.raise_for_status()
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Extract title
            title_element = soup.find('h1') or soup.find('title')
            title = title_element.get_text().strip() if title_element else "Unknown Topic"
            
            # Clean up title
            title = re.sub(r'W3Schools\s*-?\s*', '', title, flags=re.IGNORECASE)
            title = re.sub(r'Java\s*', '', title, flags=re.IGNORECASE).strip()
            
            # Extract main content
            content_div = soup.find('div', {'id': 'main'}) or soup.find('div', class_='w3-main')
            if not content_div:
                content_div = soup.find('body')
            
            # Extract text content
            content_text = ""
            if content_div:
                # Remove script and style elements
                for script in content_div(["script", "style", "nav", "footer"]):
                    script.decompose()
                
                # Get text content
                content_text = content_div.get_text()
                
                # Clean up the text
                content_text = re.sub(r'\s+', ' ', content_text).strip()
                content_text = re.sub(r'Try it Yourself.*?»', '', content_text, flags=re.IGNORECASE)
                content_text = re.sub(r'❮\s*Previous\s*Next\s*❯', '', content_text)
            
            # Extract code examples
            code_examples = []
            code_blocks = soup.find_all(['pre', 'code'], class_=re.compile(r'(java|code)'))
            
            for code_block in code_blocks:
                code_text = code_block.get_text().strip()
                if code_text and len(code_text) > 10:  # Filter out very short code snippets
                    code_examples.append(code_text)
            
            # Extract keywords from URL and title
            keywords = self._extract_keywords(url, title, content_text)
            
            return {
                "url": url,
                "title": title,
                "topic": self._clean_topic_name(title),
                "content": content_text[:2000],  # Limit content length
                "keywords": keywords,
                "examples": code_examples[:3],  # Limit to 3 best examples
                "raw_content": content_text
            }
            
        except Exception as e:
            print(f"Error extracting content from {url}: {e}")
            return None
    
    def _extract_keywords(self, url: str, title: str, content: str) -> List[str]:
        """Extract relevant keywords from URL, title, and content."""
        keywords = []
        
        # Extract from URL
        url_parts = url.split('/')
        for part in url_parts:
            if 'java' in part.lower() and part != 'java':
                keywords.append(part.replace('java_', '').replace('.asp', '').replace('_', ' '))
        
        # Extract from title
        title_words = re.findall(r'\b\w+\b', title.lower())
        keywords.extend([word for word in title_words if len(word) > 3])
        
        # Extract important Java terms from content
        java_terms = [
            'class', 'interface', 'method', 'variable', 'array', 'string', 'loop',
            'condition', 'exception', 'inheritance', 'polymorphism', 'encapsulation',
            'abstract', 'static', 'final', 'public', 'private', 'protected',
            'package', 'import', 'extends', 'implements', 'override', 'super',
            'this', 'new', 'null', 'void', 'return', 'if', 'else', 'for',
            'while', 'switch', 'case', 'try', 'catch', 'throw', 'throws',
            'arraylist', 'hashmap', 'hashset', 'list', 'map', 'set'
        ]
        
        content_lower = content.lower()
        for term in java_terms:
            if term in content_lower:
                keywords.append(term)
        
        return list(set(keywords))  # Remove duplicates
    
    def _clean_topic_name(self, title: str) -> str:
        """Clean and normalize topic name."""
        # Remove common prefixes/suffixes
        topic = re.sub(r'(Java\s*)?Tutorial\s*', '', title, flags=re.IGNORECASE)
        topic = re.sub(r'\s*-\s*W3Schools', '', topic, flags=re.IGNORECASE)
        topic = topic.strip()
        
        # Convert to lowercase for consistency
        return topic.lower()
    
    def crawl_all_pages(self, max_pages: int = 50) -> List[Dict]:
        """Crawl all Java tutorial pages."""
        print("Starting W3Schools Java content crawling...")
        
        # Get all tutorial links
        tutorial_links = self.get_java_tutorial_links()
        print(f"Found {len(tutorial_links)} potential pages to crawl")
        
        # Limit the number of pages
        tutorial_links = tutorial_links[:max_pages]
        
        for i, url in enumerate(tutorial_links, 1):
            if url in self.visited_urls:
                continue
                
            print(f"Crawling page {i}/{len(tutorial_links)}: {url}")
            
            content = self.extract_content_from_page(url)
            if content and content['content']:
                self.java_content.append(content)
                print(f"  ✓ Extracted: {content['title']}")
            else:
                print(f"  ✗ No content extracted")
            
            self.visited_urls.add(url)
            
            # Be respectful to the server
            time.sleep(1)
        
        print(f"\nCrawling completed! Extracted content from {len(self.java_content)} pages")
        return self.java_content
    
    def save_crawled_data(self, filename: str = "w3schools_java_data.json"):
        """Save crawled data to JSON file."""
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(self.java_content, f, indent=2, ensure_ascii=False)
        print(f"Saved crawled data to {filename}")
    
    def get_formatted_knowledge_base(self) -> List[Dict]:
        """Convert crawled data to knowledge base format."""
        knowledge_base = []
        
        for item in self.java_content:
            if not item['content'] or len(item['content'].strip()) < 100:
                continue
            
            # Format code examples
            example_code = ""
            if item['examples']:
                # Use the longest/most comprehensive example
                example_code = max(item['examples'], key=len)
                # Clean up the example
                example_code = re.sub(r'Example\s*:?\s*', '', example_code, flags=re.IGNORECASE)
                example_code = example_code.strip()
            
            # Create knowledge base entry
            kb_entry = {
                "topic": item['topic'],
                "keywords": item['keywords'][:10],  # Limit keywords
                "content": item['content'][:1500],  # Limit content length
                "example": example_code[:1000] if example_code else "",  # Limit example length
                "source_url": item['url']
            }
            
            knowledge_base.append(kb_entry)
        
        return knowledge_base

def main():
    """Main function to run the crawler."""
    crawler = W3SchoolsJavaCrawler()
    
    # Crawl the content
    crawled_data = crawler.crawl_all_pages(max_pages=30)  # Limit to 30 pages for now
    
    # Save raw data
    crawler.save_crawled_data()
    
    # Get formatted knowledge base
    knowledge_base = crawler.get_formatted_knowledge_base()
    
    # Save formatted knowledge base
    with open("w3schools_knowledge_base.json", 'w', encoding='utf-8') as f:
        json.dump(knowledge_base, f, indent=2, ensure_ascii=False)
    
    print(f"\nProcessed {len(knowledge_base)} knowledge base entries")
    print("Files created:")
    print("- w3schools_java_data.json (raw crawled data)")
    print("- w3schools_knowledge_base.json (formatted for model)")
    
    # Show sample entries
    print("\nSample knowledge base entries:")
    for i, entry in enumerate(knowledge_base[:3], 1):
        print(f"\n{i}. Topic: {entry['topic']}")
        print(f"   Keywords: {', '.join(entry['keywords'][:5])}")
        print(f"   Content preview: {entry['content'][:100]}...")
        if entry['example']:
            print(f"   Example preview: {entry['example'][:100]}...")

if __name__ == "__main__":
    main()
