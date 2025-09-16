# Java Query Understanding Model

A machine learning model that understands and responds to queries about the Java programming language.

## Features

- Natural language understanding for Java-related queries
- Comprehensive Java knowledge base
- Semantic similarity matching
- REST API for query processing
- Support for various Java topics:
  - Syntax and fundamentals
  - Object-oriented programming
  - Collections and data structures
  - Exception handling
  - Multithreading
  - Java frameworks (Spring, Hibernate, etc.)
  - Best practices and design patterns

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Download NLTK data:
```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
```

3. Run the application:
```bash
python app.py
```

## Usage

### Command Line Interface
```bash
python java_query_model.py
```

### REST API
```bash
curl -X POST http://localhost:5000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "How do I create a HashMap in Java?"}'
```

## Example Queries

- "How do I create a class in Java?"
- "What is inheritance in Java?"
- "How to handle exceptions in Java?"
- "Explain Java collections framework"
- "What are design patterns in Java?"
- "How to use Spring Boot?"

## Model Architecture

The system uses:
- Sentence transformers for semantic understanding
- Cosine similarity for query matching
- Rule-based classification for query types
- Template-based response generation
