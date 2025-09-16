import re
import json
import numpy as np
from typing import List, Dict, Tuple
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import pickle
import os

class JavaQueryModel:
    def __init__(self):
        """Initialize the Java query understanding model."""
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.java_knowledge_base = self._load_java_knowledge_base()
        self.query_embeddings = None
        self.response_templates = self._load_response_templates()
        self._initialize_embeddings()
        
        # Download required NLTK data
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt')
        
        try:
            nltk.data.find('corpora/stopwords')
        except LookupError:
            nltk.download('stopwords')
        
        self.stop_words = set(stopwords.words('english'))
    
    def _load_java_knowledge_base(self) -> List[Dict]:
        """Load the Java knowledge base with common topics and information."""
        # Try to load enhanced knowledge base if available
        w3schools_file = "w3schools_knowledge_base.json"
        if os.path.exists(w3schools_file):
            try:
                with open(w3schools_file, 'r', encoding='utf-8') as f:
                    w3schools_data = json.load(f)
                
                # Merge W3Schools data with original knowledge base
                enhanced_kb = self._get_original_knowledge_base()
                
                for item in w3schools_data:
                    if not item.get('content') or len(item['content'].strip()) < 50:
                        continue
                    
                    enhanced_entry = {
                        "topic": item['topic'] or "unknown topic",
                        "keywords": item.get('keywords', [])[:8],
                        "content": self._clean_w3schools_content(item['content']),
                        "example": self._clean_w3schools_example(item.get('example', '')),
                        "source": "w3schools"
                    }
                    enhanced_kb.append(enhanced_entry)
                
                print(f"Loaded enhanced knowledge base with {len(enhanced_kb)} entries ({len(w3schools_data)} from W3Schools)")
                return enhanced_kb
                
            except Exception as e:
                print(f"Error loading W3Schools data, using original knowledge base: {e}")
        
        return self._get_original_knowledge_base()
    
    def _get_original_knowledge_base(self) -> List[Dict]:
        """Get the original hardcoded knowledge base."""
        return [
            {
                "topic": "class creation",
                "keywords": ["class", "create class", "define class", "new class"],
                "content": "To create a class in Java, use the 'class' keyword followed by the class name. Classes should follow PascalCase naming convention.",
                "example": "public class MyClass {\n    // class body\n    private int value;\n    \n    public MyClass(int value) {\n        this.value = value;\n    }\n    \n    public int getValue() {\n        return value;\n    }\n}"
            },
            {
                "topic": "inheritance",
                "keywords": ["inheritance", "extends", "super", "parent class", "child class"],
                "content": "Inheritance in Java allows a class to inherit properties and methods from another class using the 'extends' keyword. Use 'super' to call parent class methods.",
                "example": "public class Animal {\n    protected String name;\n    \n    public void makeSound() {\n        System.out.println(\"Animal makes a sound\");\n    }\n}\n\npublic class Dog extends Animal {\n    public Dog(String name) {\n        this.name = name;\n    }\n    \n    @Override\n    public void makeSound() {\n        System.out.println(\"Dog barks\");\n    }\n}"
            },
            {
                "topic": "exception handling",
                "keywords": ["exception", "try catch", "throw", "finally", "error handling"],
                "content": "Java exception handling uses try-catch-finally blocks. Use 'throw' to throw exceptions and 'throws' in method signatures.",
                "example": "try {\n    int result = 10 / 0;\n} catch (ArithmeticException e) {\n    System.out.println(\"Division by zero: \" + e.getMessage());\n} finally {\n    System.out.println(\"This always executes\");\n}"
            },
            {
                "topic": "collections",
                "keywords": ["arraylist", "hashmap", "list", "map", "set", "collections"],
                "content": "Java Collections Framework provides data structures like ArrayList, HashMap, HashSet, etc. These are generic and type-safe.",
                "example": "// ArrayList\nList<String> list = new ArrayList<>();\nlist.add(\"Hello\");\n\n// HashMap\nMap<String, Integer> map = new HashMap<>();\nmap.put(\"key\", 42);\n\n// HashSet\nSet<String> set = new HashSet<>();\nset.add(\"unique\");"
            },
            {
                "topic": "multithreading",
                "keywords": ["thread", "multithreading", "synchronized", "concurrent", "parallel"],
                "content": "Java supports multithreading through Thread class, Runnable interface, and ExecutorService. Use 'synchronized' for thread safety.",
                "example": "// Using Runnable\nRunnable task = () -> {\n    System.out.println(\"Running in thread: \" + Thread.currentThread().getName());\n};\n\nThread thread = new Thread(task);\nthread.start();\n\n// Using ExecutorService\nExecutorService executor = Executors.newFixedThreadPool(2);\nexecutor.submit(task);\nexecutor.shutdown();"
            },
            {
                "topic": "spring framework",
                "keywords": ["spring", "spring boot", "dependency injection", "bean", "annotation"],
                "content": "Spring is a popular Java framework for building enterprise applications. Spring Boot simplifies Spring development with auto-configuration.",
                "example": "@RestController\npublic class HelloController {\n    \n    @Autowired\n    private MyService myService;\n    \n    @GetMapping(\"/hello\")\n    public String hello() {\n        return myService.getMessage();\n    }\n}\n\n@Service\npublic class MyService {\n    public String getMessage() {\n        return \"Hello from Spring!\";\n    }\n}"
            },
            {
                "topic": "design patterns",
                "keywords": ["singleton", "factory", "observer", "design pattern", "pattern"],
                "content": "Design patterns are reusable solutions to common programming problems. Common patterns in Java include Singleton, Factory, Observer, and Strategy.",
                "example": "// Singleton Pattern\npublic class Singleton {\n    private static Singleton instance;\n    \n    private Singleton() {}\n    \n    public static synchronized Singleton getInstance() {\n        if (instance == null) {\n            instance = new Singleton();\n        }\n        return instance;\n    }\n}"
            },
            {
                "topic": "lambda expressions",
                "keywords": ["lambda", "functional interface", "stream", "filter", "map"],
                "content": "Lambda expressions (Java 8+) provide a concise way to write anonymous functions. Often used with streams for functional programming.",
                "example": "// Lambda with streams\nList<String> names = Arrays.asList(\"Alice\", \"Bob\", \"Charlie\");\n\nList<String> filtered = names.stream()\n    .filter(name -> name.startsWith(\"A\"))\n    .map(String::toUpperCase)\n    .collect(Collectors.toList());\n\n// Lambda with functional interface\nRunnable task = () -> System.out.println(\"Hello Lambda!\");"
            },
            {
                "topic": "generics",
                "keywords": ["generics", "type parameter", "wildcard", "bounded", "generic class"],
                "content": "Generics provide type safety and eliminate the need for casting. Use angle brackets to specify type parameters.",
                "example": "// Generic class\npublic class Box<T> {\n    private T content;\n    \n    public void set(T content) {\n        this.content = content;\n    }\n    \n    public T get() {\n        return content;\n    }\n}\n\n// Usage\nBox<String> stringBox = new Box<>();\nstringBox.set(\"Hello\");\nString value = stringBox.get();"
            },
            {
                "topic": "interfaces",
                "keywords": ["interface", "implements", "default method", "functional interface"],
                "content": "Interfaces define contracts that classes must implement. Java 8+ supports default and static methods in interfaces.",
                "example": "public interface Drawable {\n    void draw(); // abstract method\n    \n    default void print() {\n        System.out.println(\"Printing...\");\n    }\n    \n    static void info() {\n        System.out.println(\"Drawable interface\");\n    }\n}\n\npublic class Circle implements Drawable {\n    @Override\n    public void draw() {\n        System.out.println(\"Drawing a circle\");\n    }\n}"
            }
        ]
    
    def _clean_w3schools_content(self, content: str) -> str:
        """Clean W3Schools content for better integration."""
        import re
        content = re.sub(r'\s+', ' ', content).strip()
        content = re.sub(r'❮\s*Previous\s*Next\s*❯', '', content)
        content = re.sub(r'Try it Yourself.*?»', '', content, flags=re.IGNORECASE)
        if len(content) > 1500:
            content = content[:1500] + "..."
        return content
    
    def _clean_w3schools_example(self, example: str) -> str:
        """Clean W3Schools code examples."""
        if not example:
            return ""
        lines = [line.rstrip() for line in example.split('\n') if line.strip()]
        example = '\n'.join(lines)
        if len(example) > 1000:
            example = example[:1000] + "\n// ... (truncated)"
        return example
    
    def _load_response_templates(self) -> Dict:
        """Load response templates for different query types."""
        return {
            "definition": "Here's what {topic} means in Java:\n\n{content}\n\nExample:\n```java\n{example}\n```",
            "howto": "To {action} in Java:\n\n{content}\n\nHere's an example:\n```java\n{example}\n```",
            "explanation": "{content}\n\nExample implementation:\n```java\n{example}\n```",
            "default": "{content}\n\nExample:\n```java\n{example}\n```"
        }
    
    def _initialize_embeddings(self):
        """Initialize embeddings for the knowledge base."""
        embeddings_file = "java_embeddings.pkl"
        
        if os.path.exists(embeddings_file):
            with open(embeddings_file, 'rb') as f:
                self.query_embeddings = pickle.load(f)
        else:
            # Create embeddings for all knowledge base entries
            all_text = []
            for item in self.java_knowledge_base:
                # Combine topic, keywords, and content for better matching
                text = f"{item['topic']} {' '.join(item['keywords'])} {item['content']}"
                all_text.append(text)
            
            self.query_embeddings = self.model.encode(all_text)
            
            # Save embeddings for future use
            with open(embeddings_file, 'wb') as f:
                pickle.dump(self.query_embeddings, f)
    
    def preprocess_query(self, query: str) -> str:
        """Preprocess the input query."""
        # Convert to lowercase
        query = query.lower()
        
        # Remove special characters except spaces
        query = re.sub(r'[^\w\s]', ' ', query)
        
        # Tokenize and remove stopwords
        tokens = word_tokenize(query)
        tokens = [word for word in tokens if word not in self.stop_words and len(word) > 2]
        
        return ' '.join(tokens)
    
    def classify_query_type(self, query: str) -> str:
        """Classify the type of query to select appropriate response template."""
        query_lower = query.lower()
        
        if any(word in query_lower for word in ['what is', 'define', 'definition', 'meaning']):
            return "definition"
        elif any(word in query_lower for word in ['how to', 'how do', 'how can', 'create', 'make']):
            return "howto"
        elif any(word in query_lower for word in ['explain', 'why', 'difference', 'compare']):
            return "explanation"
        else:
            return "default"
    
    def find_best_match(self, query: str, top_k: int = 3) -> List[Tuple[Dict, float]]:
        """Find the best matching knowledge base entries for the query."""
        processed_query = self.preprocess_query(query)
        query_embedding = self.model.encode([processed_query])
        
        # Calculate cosine similarity
        similarities = cosine_similarity(query_embedding, self.query_embeddings)[0]
        
        # Get top-k matches
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        matches = []
        for idx in top_indices:
            if similarities[idx] > 0.3:  # Threshold for relevance
                matches.append((self.java_knowledge_base[idx], similarities[idx]))
        
        return matches
    
    def generate_response(self, query: str) -> str:
        """Generate a response for the given query."""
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
        
        # Add confidence information if multiple good matches
        if len(matches) > 1 and confidence < 0.8:
            related_topics = [match[0]['topic'] for match in matches[1:]]
            response += f"\n\nRelated topics you might be interested in: {', '.join(related_topics)}"
        
        return response
    
    def _generate_fallback_response(self, query: str) -> str:
        """Generate a fallback response when no good match is found."""
        return f"""I couldn't find a specific answer for your query: "{query}"

However, I can help you with various Java topics including:
- Class creation and object-oriented programming
- Inheritance and polymorphism
- Exception handling
- Collections (ArrayList, HashMap, etc.)
- Multithreading and concurrency
- Spring Framework
- Design patterns
- Lambda expressions and streams
- Generics and interfaces

Please try rephrasing your question or ask about any of these topics!"""
    
    def train_on_feedback(self, query: str, feedback: str):
        """Simple feedback mechanism to improve responses (placeholder for future enhancement)."""
        # This could be extended to fine-tune the model based on user feedback
        feedback_data = {
            "query": query,
            "feedback": feedback,
            "timestamp": np.datetime64('now')
        }
        
        # Save feedback for future model improvements
        feedback_file = "feedback.json"
        if os.path.exists(feedback_file):
            with open(feedback_file, 'r') as f:
                feedbacks = json.load(f)
        else:
            feedbacks = []
        
        feedbacks.append(feedback_data)
        
        with open(feedback_file, 'w') as f:
            json.dump(feedbacks, f, indent=2, default=str)

def main():
    """Main function for command-line interface."""
    print("Java Query Understanding Model")
    print("=" * 40)
    print("Ask me anything about Java programming!")
    print("Type 'quit' to exit.\n")
    
    model = JavaQueryModel()
    
    while True:
        query = input("Your question: ").strip()
        
        if query.lower() in ['quit', 'exit', 'q']:
            print("Goodbye!")
            break
        
        if not query:
            continue
        
        print("\nResponse:")
        print("-" * 20)
        response = model.generate_response(query)
        print(response)
        print("\n" + "=" * 40 + "\n")

if __name__ == "__main__":
    main()
