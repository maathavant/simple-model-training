#!/usr/bin/env python3
"""
Example usage of the Java Query Understanding Model
"""

# Example queries and expected responses
EXAMPLE_QUERIES = [
    "How do I create a class in Java?",
    "What is inheritance in Java?", 
    "How to handle exceptions?",
    "Explain HashMap in Java collections",
    "What are lambda expressions?",
    "How do I use Spring Boot?",
    "What is the Singleton design pattern?",
    "How to create a thread in Java?",
    "What is the difference between List and Set?",
    "How to use generics in Java?"
]

def demo_command_line():
    """Demonstrate command line usage."""
    print("=" * 60)
    print("🎯 Java Query Understanding Model - Demo")
    print("=" * 60)
    
    try:
        from java_query_model import JavaQueryModel
        model = JavaQueryModel()
        
        print("Model loaded successfully! 🎉\n")
        
        for i, query in enumerate(EXAMPLE_QUERIES[:5], 1):
            print(f"Example {i}: {query}")
            print("-" * 50)
            
            response = model.generate_response(query)
            # Show first 300 characters of response
            preview = response[:300] + "..." if len(response) > 300 else response
            print(preview)
            print("\n" + "=" * 60 + "\n")
            
            # Wait for user input to continue
            input("Press Enter to continue...")
        
        print("🎉 Demo completed!")
        
    except ImportError as e:
        print(f"❌ Could not import model: {e}")
        print("Please run: python setup.py")
    except Exception as e:
        print(f"❌ Error: {e}")

def demo_api_usage():
    """Demonstrate API usage."""
    print("\n🌐 API Usage Example:")
    print("-" * 30)
    
    api_example = '''
# Start the API server
python app.py

# Then use curl or any HTTP client:
curl -X POST http://localhost:5000/query \\
  -H "Content-Type: application/json" \\
  -d '{"query": "How do I create a HashMap in Java?"}'

# Or visit the web interface at:
# http://localhost:5000
'''
    print(api_example)

def demo_programmatic_usage():
    """Demonstrate programmatic usage."""
    print("\n💻 Programmatic Usage Example:")
    print("-" * 35)
    
    code_example = '''
from java_query_model import JavaQueryModel

# Initialize the model
model = JavaQueryModel()

# Ask a question
response = model.generate_response("How do I create a class in Java?")
print(response)

# Classify query type
query_type = model.classify_query_type("What is inheritance?")
print(f"Query type: {query_type}")

# Find similar topics
matches = model.find_best_match("exception handling")
for match, confidence in matches:
    print(f"Topic: {match['topic']}, Confidence: {confidence:.2f}")
'''
    print(code_example)

if __name__ == "__main__":
    print("🚀 Welcome to the Java Query Understanding Model!")
    print("\nThis model can help you with:")
    print("• Java syntax and fundamentals")
    print("• Object-oriented programming concepts")
    print("• Collections and data structures")
    print("• Exception handling")
    print("• Multithreading")
    print("• Spring Framework")
    print("• Design patterns")
    print("• Lambda expressions and more!")
    
    choice = input("\nChoose demo type:\n1. Interactive demo\n2. API usage info\n3. Code examples\nEnter choice (1-3): ")
    
    if choice == "1":
        demo_command_line()
    elif choice == "2":
        demo_api_usage()
    elif choice == "3":
        demo_programmatic_usage()
    else:
        print("Running interactive demo...")
        demo_command_line()
