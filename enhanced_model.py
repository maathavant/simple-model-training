import json
import os
from typing import List, Dict
from java_query_model import JavaQueryModel
import pickle

class EnhancedJavaQueryModel(JavaQueryModel):
    def __init__(self, use_w3schools_data=True):
        """Initialize enhanced model with W3Schools data."""
        self.use_w3schools_data = use_w3schools_data
        super().__init__()
    
    def _load_java_knowledge_base(self) -> List[Dict]:
        """Load enhanced knowledge base with W3Schools data."""
        # Start with original knowledge base
        original_kb = super()._load_java_knowledge_base()
        
        if not self.use_w3schools_data:
            return original_kb
        
        # Load W3Schools data if available
        w3schools_file = "w3schools_knowledge_base.json"
        if os.path.exists(w3schools_file):
            try:
                with open(w3schools_file, 'r', encoding='utf-8') as f:
                    w3schools_data = json.load(f)
                
                print(f"Loaded {len(w3schools_data)} entries from W3Schools data")
                
                # Merge with original knowledge base
                enhanced_kb = original_kb.copy()
                
                for item in w3schools_data:
                    # Skip items with insufficient content
                    if not item.get('content') or len(item['content'].strip()) < 50:
                        continue
                    
                    # Convert W3Schools format to internal format
                    enhanced_entry = {
                        "topic": item['topic'] or "unknown topic",
                        "keywords": item.get('keywords', [])[:8],  # Limit keywords
                        "content": self._clean_content(item['content']),
                        "example": self._clean_example(item.get('example', '')),
                        "source": "w3schools",
                        "source_url": item.get('source_url', '')
                    }
                    
                    enhanced_kb.append(enhanced_entry)
                
                print(f"Enhanced knowledge base now contains {len(enhanced_kb)} entries")
                return enhanced_kb
                
            except Exception as e:
                print(f"Error loading W3Schools data: {e}")
                return original_kb
        else:
            print("W3Schools data file not found, using original knowledge base")
            return original_kb
    
    def _clean_content(self, content: str) -> str:
        """Clean and normalize content text."""
        import re
        
        # Remove extra whitespace
        content = re.sub(r'\s+', ' ', content).strip()
        
        # Remove navigation elements
        content = re.sub(r'❮\s*Previous\s*Next\s*❯', '', content)
        content = re.sub(r'Try it Yourself.*?»', '', content, flags=re.IGNORECASE)
        
        # Remove repeated tutorial mentions
        content = re.sub(r'Java Tutorial\s*', '', content, flags=re.IGNORECASE)
        
        # Limit length
        if len(content) > 1500:
            content = content[:1500] + "..."
        
        return content
    
    def _clean_example(self, example: str) -> str:
        """Clean and format code examples."""
        if not example:
            return ""
        
        import re
        
        # Remove extra whitespace but preserve code formatting
        lines = example.split('\n')
        cleaned_lines = []
        
        for line in lines:
            # Skip empty lines at the beginning
            if not cleaned_lines and not line.strip():
                continue
            cleaned_lines.append(line.rstrip())
        
        # Remove trailing empty lines
        while cleaned_lines and not cleaned_lines[-1].strip():
            cleaned_lines.pop()
        
        example = '\n'.join(cleaned_lines)
        
        # Limit length
        if len(example) > 1000:
            example = example[:1000] + "\n// ... (example truncated)"
        
        return example
    
    def _initialize_embeddings(self):
        """Initialize embeddings with enhanced knowledge base."""
        embeddings_file = "enhanced_java_embeddings.pkl"
        
        if os.path.exists(embeddings_file) and not self._should_regenerate_embeddings():
            try:
                with open(embeddings_file, 'rb') as f:
                    self.query_embeddings = pickle.load(f)
                print("Loaded existing enhanced embeddings")
                return
            except Exception as e:
                print(f"Error loading embeddings: {e}")
        
        print("Generating new embeddings for enhanced knowledge base...")
        
        # Create embeddings for all knowledge base entries
        all_text = []
        for item in self.java_knowledge_base:
            # Combine topic, keywords, and content for better matching
            keywords_text = ' '.join(item.get('keywords', []))
            text = f"{item['topic']} {keywords_text} {item['content']}"
            all_text.append(text)
        
        print(f"Creating embeddings for {len(all_text)} entries...")
        self.query_embeddings = self.model.encode(all_text)
        
        # Save embeddings for future use
        with open(embeddings_file, 'wb') as f:
            pickle.dump(self.query_embeddings, f)
        
        print("Enhanced embeddings created and saved")
    
    def _should_regenerate_embeddings(self) -> bool:
        """Check if embeddings should be regenerated."""
        embeddings_file = "enhanced_java_embeddings.pkl"
        w3schools_file = "w3schools_knowledge_base.json"
        
        if not os.path.exists(embeddings_file):
            return True
        
        if not os.path.exists(w3schools_file):
            return False
        
        # Check if W3Schools data is newer than embeddings
        embeddings_time = os.path.getmtime(embeddings_file)
        w3schools_time = os.path.getmtime(w3schools_file)
        
        return w3schools_time > embeddings_time
    
    def get_model_stats(self) -> Dict:
        """Get statistics about the enhanced model."""
        stats = {
            "total_entries": len(self.java_knowledge_base),
            "w3schools_entries": len([item for item in self.java_knowledge_base 
                                    if item.get('source') == 'w3schools']),
            "original_entries": len([item for item in self.java_knowledge_base 
                                   if item.get('source') != 'w3schools']),
            "topics_covered": len(set(item['topic'] for item in self.java_knowledge_base)),
            "has_embeddings": self.query_embeddings is not None
        }
        return stats
    
    def generate_response(self, query: str) -> str:
        """Generate enhanced response with source attribution."""
        matches = self.find_best_match(query)
        
        if not matches:
            return self._generate_fallback_response(query)
        
        # Use the best match
        best_match, confidence = matches[0]
        query_type = self.classify_query_type(query)
        
        # Extract action from query for howto responses
        action = ""
        if query_type == "howto":
            query_lower = query.lower()
            if "how to" in query_lower:
                action = query_lower.split("how to")[-1].strip()
            elif "how do" in query_lower:
                action = query_lower.split("how do")[-1].strip()
            else:
                action = best_match['topic']
        
        # Select appropriate template
        template = self.response_templates.get(query_type, self.response_templates['default'])
        
        # Format response
        response = template.format(
            topic=best_match['topic'],
            content=best_match['content'],
            example=best_match['example'],
            action=action
        )
        
        # Add source attribution for W3Schools content
        if best_match.get('source') == 'w3schools':
            response += f"\n\n*Source: W3Schools Java Tutorial*"
        
        # Add confidence and related topics information
        if len(matches) > 1:
            if confidence < 0.8:
                related_topics = [match[0]['topic'] for match in matches[1:3]]
                response += f"\n\nRelated topics: {', '.join(related_topics)}"
            
            # Show confidence for debugging (optional)
            response += f"\n\n*Confidence: {confidence:.2f}*"
        
        return response

def train_model_with_w3schools():
    """Train the model with W3Schools data."""
    print("🚀 Training Enhanced Java Query Model with W3Schools Data")
    print("=" * 60)
    
    # Check if W3Schools data exists
    if not os.path.exists("w3schools_knowledge_base.json"):
        print("❌ W3Schools data not found!")
        print("Please run the crawler first: python w3schools_crawler.py")
        return None
    
    # Initialize enhanced model
    print("📚 Loading enhanced model with W3Schools data...")
    model = EnhancedJavaQueryModel(use_w3schools_data=True)
    
    # Show model statistics
    stats = model.get_model_stats()
    print(f"\n📊 Model Statistics:")
    print(f"   Total entries: {stats['total_entries']}")
    print(f"   W3Schools entries: {stats['w3schools_entries']}")
    print(f"   Original entries: {stats['original_entries']}")
    print(f"   Topics covered: {stats['topics_covered']}")
    print(f"   Embeddings ready: {stats['has_embeddings']}")
    
    # Test the enhanced model
    print(f"\n🧪 Testing Enhanced Model:")
    print("-" * 30)
    
    test_queries = [
        "How do I create a HashMap in Java?",
        "What is inheritance in Java?",
        "How to use lambda expressions?",
        "What is type casting?",
        "How to handle exceptions in Java?",
        "What are constructors in Java?",
        "How to use do while loop?",
        "What is an interface in Java?"
    ]
    
    for i, query in enumerate(test_queries[:4], 1):
        print(f"\nQuery {i}: {query}")
        print("-" * 40)
        response = model.generate_response(query)
        # Show first 200 characters of response
        preview = response[:200] + "..." if len(response) > 200 else response
        print(preview)
    
    print(f"\n✅ Enhanced model training completed!")
    print("The model now has access to comprehensive W3Schools Java content.")
    
    return model

def main():
    """Main function to train and test the enhanced model."""
    # Train the model
    model = train_model_with_w3schools()
    
    if model:
        print(f"\n🎮 Interactive Testing Mode")
        print("Ask questions about Java (or 'quit' to exit):")
        
        while True:
            query = input("\nYour question: ").strip()
            
            if query.lower() in ['quit', 'exit', 'q']:
                break
            
            if not query:
                continue
            
            print(f"\nResponse:")
            print("-" * 20)
            response = model.generate_response(query)
            print(response)

if __name__ == "__main__":
    main()
