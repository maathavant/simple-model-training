#!/usr/bin/env python3
"""
Setup script for Java Query Understanding Model
"""

import subprocess
import sys
import os
import nltk

def install_requirements():
    """Install Python requirements."""
    print("📦 Installing Python requirements...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ Requirements installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install requirements: {e}")
        return False

def download_nltk_data():
    """Download required NLTK data."""
    print("📚 Downloading NLTK data...")
    try:
        nltk.download('punkt', quiet=True)
        nltk.download('stopwords', quiet=True)
        print("✅ NLTK data downloaded successfully")
        return True
    except Exception as e:
        print(f"❌ Failed to download NLTK data: {e}")
        return False

def test_imports():
    """Test if all required imports work."""
    print("🧪 Testing imports...")
    
    required_modules = [
        'numpy',
        'sentence_transformers',
        'sklearn',
        'nltk',
        'flask',
        'pandas'
    ]
    
    failed_imports = []
    
    for module in required_modules:
        try:
            __import__(module)
            print(f"  ✅ {module}")
        except ImportError:
            print(f"  ❌ {module}")
            failed_imports.append(module)
    
    if failed_imports:
        print(f"\n❌ Failed to import: {', '.join(failed_imports)}")
        return False
    else:
        print("✅ All imports successful")
        return True

def initialize_model():
    """Initialize the model and create embeddings."""
    print("🤖 Initializing Java Query Model...")
    try:
        from java_query_model import JavaQueryModel
        model = JavaQueryModel()
        
        # Test with a simple query
        test_response = model.generate_response("What is a class in Java?")
        print("✅ Model initialized and tested successfully")
        print(f"Test response length: {len(test_response)} characters")
        return True
    except Exception as e:
        print(f"❌ Failed to initialize model: {e}")
        return False

def create_start_script():
    """Create a convenient start script."""
    start_script_content = '''#!/bin/bash
# Start script for Java Query Understanding Model

echo "🚀 Starting Java Query Understanding Model..."

# Check if virtual environment exists
if [ -d "venv" ]; then
    echo "📂 Activating virtual environment..."
    source venv/bin/activate
fi

# Start the Flask application
echo "🌐 Starting web server..."
python app.py
'''
    
    with open('start.sh', 'w') as f:
        f.write(start_script_content)
    
    # Make executable
    os.chmod('start.sh', 0o755)
    print("✅ Created start.sh script")

def main():
    """Main setup function."""
    print("=" * 60)
    print("🛠️  Java Query Understanding Model - Setup")
    print("=" * 60)
    
    print(f"Python version: {sys.version}")
    print(f"Current directory: {os.getcwd()}")
    print()
    
    # Step 1: Install requirements
    if not install_requirements():
        print("❌ Setup failed at requirements installation")
        return
    
    # Step 2: Download NLTK data
    if not download_nltk_data():
        print("❌ Setup failed at NLTK data download")
        return
    
    # Step 3: Test imports
    if not test_imports():
        print("❌ Setup failed at import testing")
        print("Try running: pip install -r requirements.txt")
        return
    
    # Step 4: Initialize model
    if not initialize_model():
        print("❌ Setup failed at model initialization")
        return
    
    # Step 5: Create start script
    create_start_script()
    
    print("\n" + "=" * 60)
    print("🎉 Setup completed successfully!")
    print("=" * 60)
    print()
    print("To use the model:")
    print("1. Command line interface: python java_query_model.py")
    print("2. Web interface: python app.py (then visit http://localhost:5000)")
    print("3. Test the model: python test_model.py")
    print("4. Quick start: ./start.sh")
    print()
    print("Example queries:")
    print("- How do I create a class in Java?")
    print("- What is inheritance?")
    print("- How to handle exceptions in Java?")
    print("- Explain lambda expressions")

if __name__ == "__main__":
    main()
