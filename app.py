#!/usr/bin/env python3
"""
CaseSync - AI-Driven Legal Research Web Application
Main Flask Application File
"""

from flask import Flask, render_template, request, jsonify, session, flash, redirect, url_for
import os
import logging
from datetime import datetime
import traceback

# Import custom services
from services.ai_service import AIService
from services.summarization_service import SummarizationService
from services.case_matcher import CaseMatcher
from utils.validators import InputValidator
from utils.logger import setup_logger
from config import Config

# Initialize Flask app
app = Flask(__name__)
app.config.from_object(Config)

# Setup logging
logger = setup_logger()

# Initialize services
ai_service = AIService()
summarization_service = SummarizationService()
case_matcher = CaseMatcher()
validator = InputValidator()

@app.route('/')
def index():
    """Home page with legal query form"""
    return render_template('index.html')

@app.route('/search', methods=['POST'])
def search():
    """Process legal query and return results"""
    try:
        # Get form data with detailed logging
        legal_query = request.form.get('legal_query', '').strip()
        case_type = request.form.get('case_type', 'general')
        jurisdiction = request.form.get('jurisdiction', 'uk')
        
        # Detailed debugging
        logger.info(f"=== FORM SUBMISSION DEBUG ===")
        logger.info(f"Raw form data: {dict(request.form)}")
        logger.info(f"Legal query raw: '{request.form.get('legal_query', 'NOT_FOUND')}'")
        logger.info(f"Legal query stripped: '{legal_query}'")
        logger.info(f"Query length: {len(legal_query)}")
        logger.info(f"Case type: {case_type}")
        logger.info(f"Jurisdiction: {jurisdiction}")
        logger.info(f"Request method: {request.method}")
        logger.info(f"Request content type: {request.content_type}")
        
        # Basic validation (don't use validator.validate_query for now)
        if not legal_query:
            logger.warning("VALIDATION FAILED: Empty query")
            flash('Please enter a legal query', 'error')
            return redirect(url_for('index'))
        
        if len(legal_query) < 10:
            logger.warning(f"VALIDATION FAILED: Query too short ({len(legal_query)} chars)")
            flash('Please enter at least 10 characters for your legal query', 'error')
            return redirect(url_for('index'))
            
        if len(legal_query) > 2000:
            logger.warning(f"VALIDATION FAILED: Query too long ({len(legal_query)} chars)")
            flash('Query is too long. Please keep it under 2000 characters', 'error')
            return redirect(url_for('index'))
        
        # Skip the validator for now to test
        logger.info("VALIDATION PASSED: Basic checks OK")
        
        # Store query in session
        session['last_query'] = {
            'query': legal_query,
            'case_type': case_type,
            'jurisdiction': jurisdiction,
            'timestamp': datetime.now().isoformat()
        }
        logger.info("Query stored in session")
        
        # Process with AI services
        logger.info("Starting AI processing...")
        results = process_legal_query(legal_query, case_type, jurisdiction)
        logger.info("AI processing completed")
        
        # Check results
        if not results:
            logger.error("PROCESSING FAILED: No results returned")
            flash('Unable to process your query. Please try again.', 'error')
            return redirect(url_for('index'))
        
        if 'ai_analysis' not in results:
            logger.error("PROCESSING FAILED: No ai_analysis in results")
            logger.error(f"Results keys: {list(results.keys()) if results else 'None'}")
            flash('Analysis incomplete. Please try again.', 'error')
            return redirect(url_for('index'))
        
        logger.info("SUCCESS: Rendering results page")
        return render_template('results.html', 
                             query=legal_query,
                             results=results,
                             case_type=case_type,
                             jurisdiction=jurisdiction)
                             
    except Exception as e:
        logger.error(f"CRITICAL ERROR in search route: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        flash('An error occurred while processing your query. Please try again.', 'error')
        return redirect(url_for('index'))
    

@app.route('/test')
def test_services():
    """Test route to check if services are working"""
    try:
        # Test AI service
        ai_health = ai_service.check_health()
        
        # Test a simple query
        test_query = "What is negligence in tort law?"
        ai_response = ai_service.get_legal_analysis(test_query, "tort", "uk")
        
        return jsonify({
            'ai_health': ai_health,
            'ai_response_keys': list(ai_response.keys()) if ai_response else None,
            'models_used': ai_response.get('models_used', []) if ai_response else [],
            'status': 'Services working'
        })
    except Exception as e:
        return jsonify({
            'error': str(e),
            'traceback': traceback.format_exc()
        })

def process_legal_query(query, case_type, jurisdiction):
    """
    Process legal query through AI services and return structured results
    """
    try:
        logger.info("Step 1: Getting AI responses...")
        # Step 1: Get responses from AI models
        ai_responses = ai_service.get_legal_analysis(query, case_type, jurisdiction)
        logger.info(f"AI responses received: {list(ai_responses.keys())}")
        
        logger.info("Step 2: Finding similar cases...")
        # Step 2: Find similar cases
        similar_cases = case_matcher.find_similar_cases(query, case_type)
        logger.info(f"Found {len(similar_cases)} similar cases")
        
        logger.info("Step 3: Generating summary...")
        # Step 3: Generate summary and advice
        summary = summarization_service.generate_summary(ai_responses, similar_cases)
        logger.info("Summary generated")
        
        logger.info("Step 4: Generating advice...")
        advice = summarization_service.generate_legal_advice(query, ai_responses)
        logger.info("Advice generated")
        
        logger.info("Step 5: Extracting keywords...")
        # Extract keywords from the query itself, not just AI response
        combined_text = f"{query} {' '.join(ai_responses.get('combined_analysis', {}).get('considerations', []))}"
        keywords = summarization_service.extract_keywords(combined_text)
        logger.info(f"Extracted {len(keywords)} keywords")
        
        # Step 6: Structure results
        results = {
            'ai_analysis': ai_responses,
            'similar_cases': similar_cases,
            'summary': summary,
            'advice': advice,
            'keywords': keywords,
            'confidence_score': calculate_confidence_score(ai_responses),
            'processing_time': ai_responses.get('processing_time', 'N/A')
        }
        
        logger.info("Results structured successfully")
        return results
        
    except Exception as e:
        logger.error(f"Error in process_legal_query: {str(e)}")
        logger.error(traceback.format_exc())
        # Return a fallback result instead of raising
        return {
            'ai_analysis': {'combined_analysis': {'considerations': [f"Error: {str(e)}"]}},
            'similar_cases': [],
            'summary': {'executive_summary': 'Analysis failed. Please try again.', 'key_points': [], 'confidence_level': 'low'},
            'advice': {'immediate_actions': ['Contact technical support'], 'next_steps': ['Try again later']},
            'keywords': [],
            'confidence_score': 0,
            'processing_time': 'Failed'
        }

def calculate_confidence_score(ai_responses):
    """Calculate confidence score based on AI responses"""
    try:
        # Check if we have valid responses
        if not ai_responses or 'combined_analysis' not in ai_responses:
            return 50.0
            
        overall_confidence = ai_responses.get('overall_confidence', 0.7)
        consistency = ai_responses.get('model_consistency', 0.8)
        
        # Ensure we have valid numbers
        if overall_confidence is None:
            overall_confidence = 0.7
        if consistency is None:
            consistency = 0.8
            
        return round((overall_confidence + consistency) / 2 * 100, 1)
    except Exception as e:
        logger.error(f"Error calculating confidence score: {str(e)}")
        return 75.0  # Default confidence
    

@app.route('/debug/<path:query>')
def debug_query(query):
    """Debug a specific query"""
    try:
        results = process_legal_query(query, "general", "uk")
        return jsonify({
            'success': True,
            'results_keys': list(results.keys()),
            'ai_analysis_keys': list(results['ai_analysis'].keys()),
            'summary_keys': list(results['summary'].keys()) if results['summary'] else None,
            'similar_cases_count': len(results['similar_cases']),
            'confidence_score': results['confidence_score']
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e),
            'traceback': traceback.format_exc()
        })

@app.route('/api/query', methods=['POST'])
def api_query():
    """API endpoint for programmatic access"""
    try:
        data = request.get_json()
        
        if not data or 'query' not in data:
            return jsonify({'error': 'Query is required'}), 400
        
        legal_query = data['query']
        case_type = data.get('case_type', 'general')
        jurisdiction = data.get('jurisdiction', 'uk')
        
        if not validator.validate_query(legal_query):
            return jsonify({'error': 'Invalid query format'}), 400
        
        results = process_legal_query(legal_query, case_type, jurisdiction)
        
        return jsonify({
            'status': 'success',
            'results': results,
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        logger.error(f"API query error: {str(e)}")
        return jsonify({'error': 'Internal server error'}), 500

@app.route('/history')
def history():
    """Show query history"""
    last_query = session.get('last_query')
    return render_template('history.html', last_query=last_query)

@app.route('/about')
def about():
    """About page"""
    return render_template('about.html')

@app.route('/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'services': {
            'ai_service': ai_service.check_health(),
            'summarization': True,
            'case_matcher': True
        }
    })

@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors"""
    return render_template('error.html', 
                         error="Page not found", 
                         error_code=404), 404

@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors"""
    logger.error(f"Internal server error: {str(error)}")
    return render_template('error.html', 
                         error="Internal server error", 
                         error_code=500), 500

@app.context_processor
def utility_processor():
    """Make utility functions available in templates"""
    return dict(
        current_year=datetime.now().year,
        app_version="1.0.0"
    )

if __name__ == '__main__':
    # Download required NLTK data
    try:
        import nltk
        nltk.download('punkt_tab', quiet=True)  # Changed from 'punkt'
        nltk.download('stopwords', quiet=True)
        nltk.download('vader_lexicon', quiet=True)
        nltk.download('wordnet', quiet=True)
        nltk.download('averaged_perceptron_tagger', quiet=True)
        nltk.download('maxent_ne_chunker', quiet=True)
        nltk.download('words', quiet=True)
    except Exception as e:
        logger.warning(f"Could not download NLTK data: {e}")
    
    # Run the application
    port = int(os.environ.get('PORT', 5000))
    debug = os.environ.get('FLASK_ENV') == 'development'
    
    app.run(host='0.0.0.0', port=port, debug=debug)