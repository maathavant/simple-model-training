from flask import Flask, request, jsonify, render_template_string
from java_query_model import JavaQueryModel
import os
import json
from datetime import datetime

app = Flask(__name__)
model = JavaQueryModel()

# HTML template for the web interface
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Java Query Model</title>
    <style>
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            max-width: 800px;
            margin: 0 auto;
            padding: 20px;
            background-color: #f5f5f5;
        }
        .container {
            background-color: white;
            border-radius: 10px;
            padding: 30px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }
        h1 {
            color: #333;
            text-align: center;
            margin-bottom: 30px;
        }
        .query-form {
            margin-bottom: 30px;
        }
        textarea {
            width: 100%;
            min-height: 80px;
            padding: 15px;
            border: 2px solid #ddd;
            border-radius: 5px;
            font-size: 16px;
            font-family: inherit;
            resize: vertical;
        }
        textarea:focus {
            outline: none;
            border-color: #007bff;
        }
        button {
            background-color: #007bff;
            color: white;
            padding: 12px 30px;
            border: none;
            border-radius: 5px;
            font-size: 16px;
            cursor: pointer;
            margin-top: 10px;
        }
        button:hover {
            background-color: #0056b3;
        }
        .response {
            background-color: #f8f9fa;
            border-left: 4px solid #007bff;
            padding: 20px;
            margin-top: 20px;
            border-radius: 5px;
            white-space: pre-wrap;
            font-family: 'Courier New', monospace;
        }
        .examples {
            margin-top: 30px;
            padding: 20px;
            background-color: #e9ecef;
            border-radius: 5px;
        }
        .examples h3 {
            margin-top: 0;
            color: #495057;
        }
        .example-query {
            background-color: white;
            padding: 10px;
            margin: 5px 0;
            border-radius: 3px;
            cursor: pointer;
            border: 1px solid #ddd;
        }
        .example-query:hover {
            background-color: #f0f0f0;
        }
        .loading {
            display: none;
            text-align: center;
            margin: 20px 0;
            color: #666;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🎯 Java Query Understanding Model</h1>
        
        <div class="query-form">
            <textarea id="queryText" placeholder="Ask me anything about Java programming...
Examples:
- How do I create a HashMap in Java?
- What is inheritance in Java?
- Explain exception handling
- How to use Spring Boot?"></textarea>
            <br>
            <button onclick="submitQuery()">Ask Question</button>
        </div>
        
        <div class="loading" id="loading">
            Processing your query...
        </div>
        
        <div id="response" class="response" style="display: none;"></div>
        
        <div class="examples">
            <h3>💡 Example Questions</h3>
            <div class="example-query" onclick="setQuery('How do I create a class in Java?')">
                How do I create a class in Java?
            </div>
            <div class="example-query" onclick="setQuery('What is the difference between ArrayList and LinkedList?')">
                What is the difference between ArrayList and LinkedList?
            </div>
            <div class="example-query" onclick="setQuery('How to handle exceptions in Java?')">
                How to handle exceptions in Java?
            </div>
            <div class="example-query" onclick="setQuery('Explain inheritance in Java with example')">
                Explain inheritance in Java with example
            </div>
            <div class="example-query" onclick="setQuery('How to use lambda expressions in Java?')">
                How to use lambda expressions in Java?
            </div>
            <div class="example-query" onclick="setQuery('What are design patterns in Java?')">
                What are design patterns in Java?
            </div>
        </div>
    </div>

    <script>
        function setQuery(query) {
            document.getElementById('queryText').value = query;
        }
        
        async function submitQuery() {
            const query = document.getElementById('queryText').value.trim();
            if (!query) {
                alert('Please enter a question');
                return;
            }
            
            document.getElementById('loading').style.display = 'block';
            document.getElementById('response').style.display = 'none';
            
            try {
                const response = await fetch('/query', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                    },
                    body: JSON.stringify({query: query})
                });
                
                const data = await response.json();
                
                document.getElementById('loading').style.display = 'none';
                document.getElementById('response').style.display = 'block';
                document.getElementById('response').textContent = data.response;
                
            } catch (error) {
                document.getElementById('loading').style.display = 'none';
                document.getElementById('response').style.display = 'block';
                document.getElementById('response').textContent = 'Error: ' + error.message;
            }
        }
        
        // Allow Enter key to submit (with Shift+Enter for new line)
        document.getElementById('queryText').addEventListener('keydown', function(e) {
            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                submitQuery();
            }
        });
    </script>
</body>
</html>
"""

@app.route('/')
def index():
    """Serve the web interface."""
    return render_template_string(HTML_TEMPLATE)

@app.route('/query', methods=['POST'])
def handle_query():
    """Handle query requests."""
    try:
        data = request.get_json()
        
        if not data or 'query' not in data:
            return jsonify({'error': 'Missing query parameter'}), 400
        
        query = data['query'].strip()
        if not query:
            return jsonify({'error': 'Empty query'}), 400
        
        # Generate response using the model
        response = model.generate_response(query)
        
        # Log the query and response
        log_query(query, response)
        
        return jsonify({
            'query': query,
            'response': response,
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/feedback', methods=['POST'])
def handle_feedback():
    """Handle feedback on responses."""
    try:
        data = request.get_json()
        
        if not data or 'query' not in data or 'feedback' not in data:
            return jsonify({'error': 'Missing query or feedback parameter'}), 400
        
        query = data['query']
        feedback = data['feedback']
        
        # Train the model with feedback
        model.train_on_feedback(query, feedback)
        
        return jsonify({'message': 'Feedback received successfully'})
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'timestamp': datetime.now().isoformat()
    })

@app.route('/api/info', methods=['GET'])
def api_info():
    """Get API information."""
    return jsonify({
        'name': 'Java Query Understanding Model',
        'version': '1.0.0',
        'description': 'A model that understands and responds to Java programming queries',
        'endpoints': {
            '/': 'Web interface',
            '/query': 'POST - Submit a query',
            '/feedback': 'POST - Submit feedback',
            '/health': 'GET - Health check',
            '/api/info': 'GET - API information'
        },
        'supported_topics': [
            'Class creation and OOP',
            'Inheritance and Polymorphism',
            'Exception handling',
            'Collections (ArrayList, HashMap, etc.)',
            'Multithreading',
            'Spring Framework',
            'Design patterns',
            'Lambda expressions',
            'Generics and Interfaces'
        ]
    })

def log_query(query: str, response: str):
    """Log queries and responses for analysis."""
    log_entry = {
        'timestamp': datetime.now().isoformat(),
        'query': query,
        'response_length': len(response),
        'query_length': len(query)
    }
    
    log_file = 'query_log.json'
    if os.path.exists(log_file):
        with open(log_file, 'r') as f:
            logs = json.load(f)
    else:
        logs = []
    
    logs.append(log_entry)
    
    # Keep only last 1000 entries
    if len(logs) > 1000:
        logs = logs[-1000:]
    
    with open(log_file, 'w') as f:
        json.dump(logs, f, indent=2)

if __name__ == '__main__':
    print("Starting Java Query Understanding Model API...")
    print("Web interface will be available at: http://localhost:5000")
    print("API endpoint: http://localhost:5000/query")
    
    # Ensure the model is properly initialized
    try:
        test_response = model.generate_response("test")
        print("Model initialization successful!")
    except Exception as e:
        print(f"Model initialization failed: {e}")
        print("Please install required dependencies: pip install -r requirements.txt")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
