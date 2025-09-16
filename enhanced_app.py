from flask import Flask, request, jsonify, render_template_string
from enhanced_model import EnhancedJavaQueryModel
import os
import json
from datetime import datetime

app = Flask(__name__)

# Initialize the enhanced model
print("Initializing Enhanced Java Query Model...")
model = EnhancedJavaQueryModel(use_w3schools_data=True)
model_stats = model.get_model_stats()

# Enhanced HTML template
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Enhanced Java Query Model - W3Schools Powered</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }
        
        .container {
            max-width: 1000px;
            margin: 0 auto;
            background: white;
            border-radius: 15px;
            padding: 30px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
        }
        
        .header {
            text-align: center;
            margin-bottom: 30px;
            padding: 20px;
            background: linear-gradient(135deg, #4CAF50, #2196F3);
            border-radius: 10px;
            color: white;
        }
        
        .header h1 {
            font-size: 2.5em;
            margin-bottom: 10px;
        }
        
        .header .subtitle {
            font-size: 1.2em;
            opacity: 0.9;
        }
        
        .stats-bar {
            display: flex;
            justify-content: space-around;
            background: #f8f9fa;
            padding: 15px;
            border-radius: 10px;
            margin-bottom: 30px;
            flex-wrap: wrap;
        }
        
        .stat-item {
            text-align: center;
            padding: 10px;
        }
        
        .stat-number {
            font-size: 2em;
            font-weight: bold;
            color: #2196F3;
        }
        
        .stat-label {
            font-size: 0.9em;
            color: #666;
            margin-top: 5px;
        }
        
        .query-section {
            margin-bottom: 30px;
        }
        
        .query-form {
            display: flex;
            gap: 15px;
            margin-bottom: 20px;
        }
        
        textarea {
            flex: 1;
            min-height: 100px;
            padding: 15px;
            border: 2px solid #ddd;
            border-radius: 8px;
            font-size: 16px;
            font-family: inherit;
            resize: vertical;
            transition: border-color 0.3s;
        }
        
        textarea:focus {
            outline: none;
            border-color: #2196F3;
        }
        
        .button-group {
            display: flex;
            flex-direction: column;
            gap: 10px;
        }
        
        button {
            background: linear-gradient(135deg, #4CAF50, #45a049);
            color: white;
            padding: 15px 25px;
            border: none;
            border-radius: 8px;
            font-size: 16px;
            cursor: pointer;
            transition: transform 0.2s;
            white-space: nowrap;
        }
        
        button:hover {
            transform: translateY(-2px);
        }
        
        .clear-btn {
            background: linear-gradient(135deg, #ff6b6b, #ff5252);
        }
        
        .response {
            background: #f8f9fa;
            border-left: 4px solid #2196F3;
            padding: 20px;
            margin-top: 20px;
            border-radius: 8px;
            white-space: pre-wrap;
            font-family: 'Courier New', monospace;
            line-height: 1.6;
        }
        
        .loading {
            display: none;
            text-align: center;
            margin: 20px 0;
            color: #666;
        }
        
        .loading::after {
            content: '';
            display: inline-block;
            width: 20px;
            height: 20px;
            border: 3px solid #f3f3f3;
            border-top: 3px solid #2196F3;
            border-radius: 50%;
            animation: spin 1s linear infinite;
            margin-left: 10px;
        }
        
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
        
        .examples {
            margin-top: 30px;
            padding: 20px;
            background: #e8f5e8;
            border-radius: 10px;
        }
        
        .examples h3 {
            margin-bottom: 15px;
            color: #2e7d32;
            text-align: center;
        }
        
        .example-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
            gap: 15px;
        }
        
        .example-query {
            background: white;
            padding: 15px;
            border-radius: 8px;
            cursor: pointer;
            border: 2px solid transparent;
            transition: all 0.3s;
        }
        
        .example-query:hover {
            border-color: #4CAF50;
            transform: translateY(-2px);
        }
        
        .powered-by {
            text-align: center;
            margin-top: 30px;
            padding: 15px;
            background: #fff3cd;
            border-radius: 8px;
            color: #856404;
            font-weight: bold;
        }
        
        .source-tag {
            display: inline-block;
            background: #28a745;
            color: white;
            padding: 4px 8px;
            border-radius: 4px;
            font-size: 0.8em;
            margin-left: 10px;
        }
        
        @media (max-width: 768px) {
            .container {
                padding: 20px;
            }
            
            .query-form {
                flex-direction: column;
            }
            
            .stats-bar {
                flex-direction: column;
                gap: 10px;
            }
            
            .example-grid {
                grid-template-columns: 1fr;
            }
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🚀 Enhanced Java Query Model</h1>
            <div class="subtitle">Powered by W3Schools Java Tutorial Content</div>
        </div>
        
        <div class="stats-bar">
            <div class="stat-item">
                <div class="stat-number">{{ stats.total_entries }}</div>
                <div class="stat-label">Total Knowledge Entries</div>
            </div>
            <div class="stat-item">
                <div class="stat-number">{{ stats.w3schools_entries }}</div>
                <div class="stat-label">W3Schools Topics</div>
            </div>
            <div class="stat-item">
                <div class="stat-number">{{ stats.topics_covered }}</div>
                <div class="stat-label">Java Topics Covered</div>
            </div>
            <div class="stat-item">
                <div class="stat-number">{{ stats.original_entries }}</div>
                <div class="stat-label">Expert-Crafted Entries</div>
            </div>
        </div>
        
        <div class="query-section">
            <div class="query-form">
                <textarea id="queryText" placeholder="Ask me anything about Java programming...

Enhanced capabilities include:
• Core Java syntax and fundamentals
• Object-oriented programming concepts
• Collections and data structures
• Exception handling and debugging
• Multithreading and concurrency
• Lambda expressions and streams
• Design patterns and best practices
• Real-world coding examples

Try asking: 'How do I use HashMap in Java?' or 'What is inheritance?'"></textarea>
                <div class="button-group">
                    <button onclick="submitQuery()">Ask Question</button>
                    <button onclick="clearQuery()" class="clear-btn">Clear</button>
                </div>
            </div>
        </div>
        
        <div class="loading" id="loading">
            Processing your query with enhanced AI model...
        </div>
        
        <div id="response" class="response" style="display: none;"></div>
        
        <div class="examples">
            <h3>💡 Enhanced Example Questions</h3>
            <div class="example-grid">
                <div class="example-query" onclick="setQuery('How do I create a HashMap in Java?')">
                    🗂️ How do I create a HashMap in Java?
                    <span class="source-tag">W3Schools</span>
                </div>
                <div class="example-query" onclick="setQuery('What is inheritance in Java with example?')">
                    🧬 What is inheritance in Java with example?
                </div>
                <div class="example-query" onclick="setQuery('How to use lambda expressions in Java?')">
                    λ How to use lambda expressions in Java?
                    <span class="source-tag">W3Schools</span>
                </div>
                <div class="example-query" onclick="setQuery('What is type casting in Java?')">
                    🔄 What is type casting in Java?
                    <span class="source-tag">W3Schools</span>
                </div>
                <div class="example-query" onclick="setQuery('How to handle exceptions in Java?')">
                    ⚠️ How to handle exceptions in Java?
                </div>
                <div class="example-query" onclick="setQuery('What are constructors in Java?')">
                    🏗️ What are constructors in Java?
                    <span class="source-tag">W3Schools</span>
                </div>
                <div class="example-query" onclick="setQuery('How to use do-while loop in Java?')">
                    🔄 How to use do-while loop in Java?
                    <span class="source-tag">W3Schools</span>
                </div>
                <div class="example-query" onclick="setQuery('Explain interface vs abstract class in Java')">
                    🎭 Explain interface vs abstract class in Java
                </div>
            </div>
        </div>
        
        <div class="powered-by">
            🌟 Enhanced with {{ stats.w3schools_entries }} topics from W3Schools Java Tutorial
            <br>
            📚 Combined with expert-crafted explanations for comprehensive Java learning
        </div>
    </div>

    <script>
        function setQuery(query) {
            document.getElementById('queryText').value = query;
        }
        
        function clearQuery() {
            document.getElementById('queryText').value = '';
            document.getElementById('response').style.display = 'none';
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
                
                // Scroll to response
                document.getElementById('response').scrollIntoView({ 
                    behavior: 'smooth', 
                    block: 'start' 
                });
                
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
        
        // Auto-focus on text area
        document.getElementById('queryText').focus();
    </script>
</body>
</html>
"""

@app.route('/')
def index():
    """Serve the enhanced web interface."""
    return render_template_string(HTML_TEMPLATE, stats=model_stats)

@app.route('/query', methods=['POST'])
def handle_query():
    """Handle query requests with enhanced model."""
    try:
        data = request.get_json()
        
        if not data or 'query' not in data:
            return jsonify({'error': 'Missing query parameter'}), 400
        
        query = data['query'].strip()
        if not query:
            return jsonify({'error': 'Empty query'}), 400
        
        # Generate response using the enhanced model
        response = model.generate_response(query)
        
        # Log the query and response
        log_query(query, response)
        
        return jsonify({
            'query': query,
            'response': response,
            'timestamp': datetime.now().isoformat(),
            'model_stats': model_stats
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/stats', methods=['GET'])
def get_stats():
    """Get enhanced model statistics."""
    return jsonify({
        'model_stats': model_stats,
        'capabilities': [
            'W3Schools Java tutorial content',
            'Expert-crafted explanations',
            'Comprehensive code examples',
            'Advanced topic coverage',
            'Real-world use cases'
        ],
        'topics_covered': [
            'Basic syntax and fundamentals',
            'Object-oriented programming',
            'Collections and data structures',
            'Exception handling',
            'Lambda expressions and streams',
            'Type casting and conversions',
            'Loops and control structures',
            'Interfaces and abstract classes',
            'Constructors and methods',
            'HashMap and other collections'
        ]
    })

@app.route('/health', methods=['GET'])
def health_check():
    """Enhanced health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'model_type': 'Enhanced Java Query Model',
        'w3schools_integration': True,
        'model_stats': model_stats,
        'timestamp': datetime.now().isoformat()
    })

def log_query(query: str, response: str):
    """Log queries with enhanced information."""
    log_entry = {
        'timestamp': datetime.now().isoformat(),
        'query': query,
        'response_length': len(response),
        'query_length': len(query),
        'model_type': 'enhanced',
        'w3schools_powered': True
    }
    
    log_file = 'enhanced_query_log.json'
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
    print("\n" + "="*60)
    print("🚀 Enhanced Java Query Understanding Model API")
    print("="*60)
    print(f"📊 Model Statistics:")
    print(f"   Total entries: {model_stats['total_entries']}")
    print(f"   W3Schools entries: {model_stats['w3schools_entries']}")
    print(f"   Original entries: {model_stats['original_entries']}")
    print(f"   Topics covered: {model_stats['topics_covered']}")
    print("\n🌐 Web interface: http://localhost:5001")
    print("📡 API endpoint: http://localhost:5001/query")
    print("📈 Statistics: http://localhost:5001/stats")
    print("="*60)
    
    app.run(debug=True, host='0.0.0.0', port=5001)
