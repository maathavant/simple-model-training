# Java Query Understanding Model Configuration

# Model Settings
MODEL_NAME = 'all-MiniLM-L6-v2'  # Sentence transformer model
SIMILARITY_THRESHOLD = 0.3       # Minimum similarity for relevant matches
TOP_K_MATCHES = 3               # Number of top matches to consider

# API Settings
API_HOST = '0.0.0.0'
API_PORT = 5000
DEBUG_MODE = True

# File Paths
EMBEDDINGS_FILE = 'java_embeddings.pkl'
FEEDBACK_FILE = 'feedback.json'
QUERY_LOG_FILE = 'query_log.json'

# Response Settings
MAX_RESPONSE_LENGTH = 2000
INCLUDE_EXAMPLES = True
INCLUDE_RELATED_TOPICS = True

# Supported Java Topics
JAVA_TOPICS = [
    'class creation',
    'inheritance', 
    'exception handling',
    'collections',
    'multithreading',
    'spring framework',
    'design patterns',
    'lambda expressions',
    'generics',
    'interfaces'
]

# Query Classification Keywords
CLASSIFICATION_KEYWORDS = {
    'definition': ['what is', 'define', 'definition', 'meaning'],
    'howto': ['how to', 'how do', 'how can', 'create', 'make'],
    'explanation': ['explain', 'why', 'difference', 'compare'],
    'example': ['example', 'show me', 'demonstrate']
}
