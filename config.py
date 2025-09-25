"""
Configuration settings for CaseSync application
"""

import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class Config:
    """Base configuration class"""
    
    # Flask settings
    SECRET_KEY = os.environ.get('FLASK_SECRET_KEY') or 'your-secret-key-change-this'
    DEBUG = os.environ.get('DEBUG', 'False').lower() == 'true'
    
    # API Keys
    OPENAI_API_KEY = os.environ.get('OPENAI_API_KEY')
    GOOGLE_API_KEY = os.environ.get('GOOGLE_API_KEY')
    # Add API validation
    if not OPENAI_API_KEY:
        print("Warning: OPENAI_API_KEY not found in environment variables")
    if not GOOGLE_API_KEY:
        print("Warning: GOOGLE_API_KEY not found in environment variables")
    
    # AI Model Settings
    GPT_MODEL = 'gpt-4o'
    GEMINI_MODEL = 'gemini-1.5-flash'
    MAX_TOKENS = 2000
    TEMPERATURE = 0.3
    
    # Application settings
    MAX_QUERY_LENGTH = 2000
    MIN_QUERY_LENGTH = 10
    RESULTS_PER_PAGE = 10
    
    # Security settings
    SESSION_COOKIE_SECURE = True
    SESSION_COOKIE_HTTPONLY = True
    PERMANENT_SESSION_LIFETIME = 3600  # 1 hour
    
    # Logging
    LOG_LEVEL = os.environ.get('LOG_LEVEL', 'INFO')
    LOG_FILE = 'logs/casesync.log'
    
    # Rate limiting
    API_RATE_LIMIT = 60  # requests per minute
    
    # Legal domains and jurisdictions
    SUPPORTED_JURISDICTIONS = [
        'uk', 'us', 'eu', 'canada', 'australia', 'international'
    ]
    
    CASE_TYPES = [
        'general',
        'criminal',
        'civil',
        'commercial',
        'family',
        'employment',
        'property',
        'tort',
        'contract',
        'constitutional',
        'administrative',
        'intellectual_property'
    ]
    
    # Legal prompts and templates
    SYSTEM_PROMPTS = {
        'legal_analysis': """You are an expert legal research assistant. Analyze the legal query and provide:
1. Key legal issues identified
2. Relevant legal principles
3. Potential precedents (if any)
4. Recommended course of action
5. Important considerations or risks

Format your response clearly with numbered sections. Be precise and professional.""",
        
        'case_matching': """Find cases similar to the described scenario. Consider:
1. Legal issues involved
2. Jurisdiction
3. Case outcomes
4. Precedential value

Provide case names, brief summaries, and relevance scores.""",
        
        'advice_generation': """Based on the legal analysis, provide practical advice for solicitors:
1. Immediate actions to consider
2. Potential legal strategies
3. Risks and mitigation
4. Further research needed

Keep advice practical and actionable."""
    }
    
    # Error messages
    ERROR_MESSAGES = {
        'api_error': 'Unable to connect to AI services. Please try again later.',
        'invalid_query': 'Please enter a valid legal query between 10-2000 characters.',
        'rate_limit': 'Too many requests. Please wait before trying again.',
        'server_error': 'An internal error occurred. Please contact support if this persists.'
    }

class DevelopmentConfig(Config):
    """Development configuration"""
    DEBUG = True
    LOG_LEVEL = 'DEBUG'

class ProductionConfig(Config):
    """Production configuration"""
    DEBUG = False
    LOG_LEVEL = 'WARNING'
    SESSION_COOKIE_SECURE = True

class TestingConfig(Config):
    """Testing configuration"""
    TESTING = True
    DEBUG = True
    # Use mock APIs for testing
    USE_MOCK_AI = True

# Configuration mapping
config = {
    'development': DevelopmentConfig,
    'production': ProductionConfig,
    'testing': TestingConfig,
    'default': DevelopmentConfig
}