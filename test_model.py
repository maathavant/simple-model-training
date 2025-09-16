#!/usr/bin/env python3
"""
Test script for the Java Query Understanding Model
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from java_query_model import JavaQueryModel
    print("✅ Successfully imported JavaQueryModel")
except ImportError as e:
    print(f"❌ Failed to import JavaQueryModel: {e}")
    print("Please install required dependencies: pip install -r requirements.txt")
    sys.exit(1)

def test_basic_functionality():
    """Test basic functionality of the model."""
    print("\n🧪 Testing Java Query Model...")
    
    try:
        # Initialize the model
        print("Initializing model...")
        model = JavaQueryModel()
        print("✅ Model initialized successfully")
        
        # Test queries
        test_queries = [
            "How do I create a class in Java?",
            "What is inheritance?",
            "How to handle exceptions?",
            "Explain HashMap in Java",
            "What are lambda expressions?",
            "How to use Spring Boot?",
            "What is a design pattern?",
            "How do I create a thread?",
            "What is the difference between interface and abstract class?",
            "Invalid query with random words xyz abc"
        ]
        
        print(f"\n🎯 Testing {len(test_queries)} queries...\n")
        
        for i, query in enumerate(test_queries, 1):
            print(f"Query {i}: {query}")
            print("-" * 50)
            
            try:
                response = model.generate_response(query)
                print(f"Response: {response[:200]}{'...' if len(response) > 200 else ''}")
                print("✅ Query processed successfully\n")
            except Exception as e:
                print(f"❌ Error processing query: {e}\n")
        
        print("🎉 All tests completed!")
        
    except Exception as e:
        print(f"❌ Error during testing: {e}")
        return False
    
    return True

def test_query_preprocessing():
    """Test query preprocessing functionality."""
    print("\n🔧 Testing query preprocessing...")
    
    model = JavaQueryModel()
    
    test_cases = [
        "How do I create a CLASS in Java?",
        "what is inheritance???",
        "Exception handling in java!!!",
        "   extra   spaces   everywhere   "
    ]
    
    for query in test_cases:
        processed = model.preprocess_query(query)
        print(f"Original: '{query}' → Processed: '{processed}'")
    
    print("✅ Query preprocessing test completed\n")

def test_query_classification():
    """Test query classification functionality."""
    print("\n📂 Testing query classification...")
    
    model = JavaQueryModel()
    
    test_cases = [
        ("What is inheritance in Java?", "definition"),
        ("How do I create a class?", "howto"),
        ("Explain the difference between ArrayList and LinkedList", "explanation"),
        ("Java collections framework", "default")
    ]
    
    for query, expected in test_cases:
        result = model.classify_query_type(query)
        status = "✅" if result == expected else "❌"
        print(f"{status} '{query}' → {result} (expected: {expected})")
    
    print("✅ Query classification test completed\n")

def interactive_test():
    """Interactive testing mode."""
    print("\n🎮 Interactive Testing Mode")
    print("Type your Java questions (or 'quit' to exit):")
    
    model = JavaQueryModel()
    
    while True:
        query = input("\nYour question: ").strip()
        
        if query.lower() in ['quit', 'exit', 'q']:
            break
        
        if not query:
            continue
        
        try:
            response = model.generate_response(query)
            print(f"\nResponse:\n{response}")
        except Exception as e:
            print(f"Error: {e}")

def main():
    """Main test function."""
    print("=" * 60)
    print("🚀 Java Query Understanding Model - Test Suite")
    print("=" * 60)
    
    # Run tests
    if not test_basic_functionality():
        print("❌ Basic functionality test failed")
        return
    
    test_query_preprocessing()
    test_query_classification()
    
    # Ask for interactive testing
    response = input("Would you like to run interactive testing? (y/n): ").strip().lower()
    if response in ['y', 'yes']:
        interactive_test()
    
    print("\n🎉 Test suite completed!")

if __name__ == "__main__":
    main()
