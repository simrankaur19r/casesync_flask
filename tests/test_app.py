"""
Unit tests for Flask application (app.py)
"""

import unittest
from unittest.mock import Mock, patch, MagicMock
import json
import sys
import os
import tempfile
import shutil

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app
from config import Config


class TestFlaskApp(unittest.TestCase):
    """Test cases for Flask application"""
    
    def setUp(self):
        """Set up test fixtures"""
        # Create test app
        app.app.config['TESTING'] = True
        app.app.config['SECRET_KEY'] = 'test_secret_key'
        app.app.config['WTF_CSRF_ENABLED'] = False
        
        self.app = app.app.test_client()
        self.app_context = app.app.app_context()
        self.app_context.push()
        
        # Mock services to avoid external API calls
        self.mock_ai_service = Mock()
        self.mock_summarization_service = Mock()
        self.mock_case_matcher = Mock()
        self.mock_validator = Mock()
        
        # Replace services with mocks
        app.ai_service = self.mock_ai_service
        app.summarization_service = self.mock_summarization_service
        app.case_matcher = self.mock_case_matcher
        app.validator = self.mock_validator
    
    def tearDown(self):
        """Clean up after tests"""
        self.app_context.pop()
    
    def test_index_route(self):
        """Test home page route"""
        response = self.app.get('/')
        
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'CaseSync', response.data)
        self.assertIn(b'Legal Research', response.data)
    
    def test_search_route_get(self):
        """Test search route with GET request (should redirect)"""
        response = self.app.get('/search')
        
        self.assertEqual(response.status_code, 405)  # Method not allowed
    
    def test_search_route_post_valid(self):
        """Test search route with valid POST data"""
        # Mock validator to return True
        self.mock_validator.validate_query.return_value = True
        
        # Mock process_legal_query function
        mock_results = {
            'ai_analysis': {'combined_analysis': {'legal_issues': ['Test issue']}},
            'similar_cases': [],
            'summary': {'executive_summary': 'Test summary', 'key_points': []},
            'advice': {'immediate_actions': []},
            'keywords': [],
            'confidence_score': 85.0,
            'processing_time': '2.5s'
        }
        
        with patch('app.process_legal_query', return_value=mock_results):
            response = self.app.post('/search', data={
                'legal_query': 'Test legal query about contracts',
                'case_type': 'contract',
                'jurisdiction': 'uk'
            })
        
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'Analysis Results', response.data)
    
    def test_search_route_post_invalid_query(self):
        """Test search route with invalid query"""
        # Mock validator to return False
        self.mock_validator.validate_query.return_value = False
        
        response = self.app.post('/search', data={
            'legal_query': 'Short',  # Too short
            'case_type': 'general',
            'jurisdiction': 'uk'
        })
        
        # Should redirect back to index with error message
        self.assertEqual(response.status_code, 302)
    
    def test_search_route_post_empty_query(self):
        """Test search route with empty query"""
        self.mock_validator.validate_query.return_value = False
        
        response = self.app.post('/search', data={
            'legal_query': '',
            'case_type': 'general',
            'jurisdiction': 'uk'
        })
        
        self.assertEqual(response.status_code, 302)
    
    def test_search_route_post_exception(self):
        """Test search route with exception in processing"""
        self.mock_validator.validate_query.return_value = True
        
        with patch('app.process_legal_query', side_effect=Exception("Test error")):
            response = self.app.post('/search', data={
                'legal_query': 'Valid legal query for testing',
                'case_type': 'general', 
                'jurisdiction': 'uk'
            })
        
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'error', response.data)
    
    def test_api_query_route_valid(self):
        """Test API query route with valid JSON"""
        self.mock_validator.validate_query.return_value = True
        
        mock_results = {
            'ai_analysis': {'combined_analysis': {'legal_issues': ['API test issue']}},
            'similar_cases': [],
            'summary': {'executive_summary': 'API test summary'},
            'advice': {},
            'keywords': [],
            'confidence_score': 80.0
        }
        
        with patch('app.process_legal_query', return_value=mock_results):
            response = self.app.post('/api/query',
                                   data=json.dumps({
                                       'query': 'API test legal query',
                                       'case_type': 'contract',
                                       'jurisdiction': 'uk'
                                   }),
                                   content_type='application/json')
        
        self.assertEqual(response.status_code, 200)
        
        response_data = json.loads(response.data)
        self.assertEqual(response_data['status'], 'success')
        self.assertIn('results', response_data)
        self.assertIn('timestamp', response_data)
    
    def test_api_query_route_no_json(self):
        """Test API query route without JSON data"""
        response = self.app.post('/api/query')
        
        self.assertEqual(response.status_code, 400)
        
        response_data = json.loads(response.data)
        self.assertIn('error', response_data)
    
    def test_api_query_route_missing_query(self):
        """Test API query route with missing query field"""
        response = self.app.post('/api/query',
                               data=json.dumps({
                                   'case_type': 'general'
                               }),
                               content_type='application/json')
        
        self.assertEqual(response.status_code, 400)
        
        response_data = json.loads(response.data)
        self.assertIn('Query is required', response_data['error'])
    
    def test_api_query_route_invalid_query(self):
        """Test API query route with invalid query"""
        self.mock_validator.validate_query.return_value = False
        
        response = self.app.post('/api/query',
                               data=json.dumps({
                                   'query': 'x'  # Too short
                               }),
                               content_type='application/json')
        
        self.assertEqual(response.status_code, 400)
        
        response_data = json.loads(response.data)
        self.assertIn('Invalid query format', response_data['error'])
    
    def test_api_query_route_exception(self):
        """Test API query route with processing exception"""
        self.mock_validator.validate_query.return_value = True
        
        with patch('app.process_legal_query', side_effect=Exception("API test error")):
            response = self.app.post('/api/query',
                                   data=json.dumps({
                                       'query': 'Valid query that will cause error'
                                   }),
                                   content_type='application/json')
        
        self.assertEqual(response.status_code, 500)
        
        response_data = json.loads(response.data)
        self.assertIn('error', response_data)
    
    def test_history_route(self):
        """Test history route"""
        with self.app.session_transaction() as sess:
            sess['last_query'] = {
                'query': 'Test query',
                'case_type': 'general',
                'timestamp': '2023-01-01T00:00:00'
            }
        
        response = self.app.get('/history')
        
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'Test query', response.data)
    
    def test_history_route_no_history(self):
        """Test history route with no query history"""
        response = self.app.get('/history')
        
        self.assertEqual(response.status_code, 200)
        # Should still render the page
    
    def test_about_route(self):
        """Test about page route"""
        response = self.app.get('/about')
        
        self.assertEqual(response.status_code, 200)
        # Should render about page
    
    def test_health_check_route(self):
        """Test health check endpoint"""
        self.mock_ai_service.check_health.return_value = True
        
        response = self.app.get('/health')
        
        self.assertEqual(response.status_code, 200)
        
        response_data = json.loads(response.data)
        self.assertEqual(response_data['status'], 'healthy')
        self.assertIn('timestamp', response_data)
        self.assertIn('services', response_data)
        self.assertTrue(response_data['services']['ai_service'])
    
    def test_health_check_route_unhealthy(self):
        """Test health check with unhealthy service"""
        self.mock_ai_service.check_health.return_value = False
        
        response = self.app.get('/health')
        
        self.assertEqual(response.status_code, 200)
        
        response_data = json.loads(response.data)
        self.assertEqual(response_data['status'], 'healthy')
        self.assertFalse(response_data['services']['ai_service'])
    
    def test_404_error_handler(self):
        """Test 404 error handling"""
        response = self.app.get('/nonexistent-page')
        
        self.assertEqual(response.status_code, 404)
        self.assertIn(b'Page not found', response.data)
    
    def test_context_processor(self):
        """Test utility context processor"""
        with app.app.test_request_context():
            result = app.utility_processor()
            
            self.assertIn('current_year', result)
            self.assertIn('app_version', result)
            self.assertIsInstance(result['current_year'], int)


class TestProcessLegalQuery(unittest.TestCase):
    """Test cases for process_legal_query function"""
    
    def setUp(self):
        """Set up test fixtures"""
        # Mock all services
        self.mock_ai_service = Mock()
        self.mock_summarization_service = Mock()
        self.mock_case_matcher = Mock()
        
        app.ai_service = self.mock_ai_service
        app.summarization_service = self.mock_summarization_service
        app.case_matcher = self.mock_case_matcher
    
    def test_process_legal_query_success(self):
        """Test successful legal query processing"""
        # Mock AI service response
        mock_ai_response = {
            'combined_analysis': {
                'legal_issues': ['Contract breach'],
                'recommendations': ['Seek counsel']
            },
            'processing_time': '2.5s'
        }
        self.mock_ai_service.get_legal_analysis.return_value = mock_ai_response
        
        # Mock similar cases
        mock_cases = [
            {'id': '1', 'name': 'Test Case 1', 'relevance_score': 85.0}
        ]
        self.mock_case_matcher.find_similar_cases.return_value = mock_cases
        
        # Mock summary
        mock_summary = {
            'executive_summary': 'Test executive summary',
            'key_points': ['Point 1', 'Point 2']
        }
        self.mock_summarization_service.generate_summary.return_value = mock_summary
        
        # Mock advice
        mock_advice = {
            'immediate_actions': ['Action 1'],
            'legal_strategies': ['Strategy 1']
        }
        self.mock_summarization_service.generate_legal_advice.return_value = mock_advice
        
        # Mock keywords
        mock_keywords = [
            {'word': 'contract', 'frequency': 5, 'importance': 0.8}
        ]
        self.mock_summarization_service.extract_keywords.return_value = mock_keywords
        
        # Execute function
        query = "Test contract dispute"
        case_type = "contract"
        jurisdiction = "uk"
        
        result = app.process_legal_query(query, case_type, jurisdiction)
        
        # Verify structure
        self.assertIn('ai_analysis', result)
        self.assertIn('similar_cases', result)
        self.assertIn('summary', result)
        self.assertIn('advice', result)
        self.assertIn('keywords', result)
        self.assertIn('confidence_score', result)
        self.assertIn('processing_time', result)
        
        # Verify service calls
        self.mock_ai_service.get_legal_analysis.assert_called_once_with(
            query, case_type, jurisdiction
        )
        self.mock_case_matcher.find_similar_cases.assert_called_once_with(
            query, case_type
        )
        self.mock_summarization_service.generate_summary.assert_called_once()
        self.mock_summarization_service.generate_legal_advice.assert_called_once()
        self.mock_summarization_service.extract_keywords.assert_called_once()
    
    def test_process_legal_query_ai_service_failure(self):
        """Test query processing when AI service fails"""
        # Mock AI service to raise exception
        self.mock_ai_service.get_legal_analysis.side_effect = Exception("AI service error")
        
        query = "Test query"
        case_type = "general"
        jurisdiction = "uk"
        
        with self.assertRaises(Exception):
            app.process_legal_query(query, case_type, jurisdiction)
    
    def test_calculate_confidence_score(self):
        """Test confidence score calculation"""
        # Test with both confidence values
        ai_responses = {
            'gpt4_confidence': 0.8,
            'model_consistency': 0.9
        }
        
        confidence = app.calculate_confidence_score(ai_responses)
        
        expected = round((0.8 + 0.9) / 2 * 100, 1)
        self.assertEqual(confidence, expected)
    
    def test_calculate_confidence_score_missing_data(self):
        """Test confidence calculation with missing data"""
        ai_responses = {}
        
        confidence = app.calculate_confidence_score(ai_responses)
        
        self.assertEqual(confidence, 75.0)  # Default confidence
    
    def test_calculate_confidence_score_partial_data(self):
        """Test confidence calculation with partial data"""
        ai_responses = {
            'gpt4_confidence': 0.7
            # Missing model_consistency
        }
        
        confidence = app.calculate_confidence_score(ai_responses)
        
        expected = round((0.7 + 0.8) / 2 * 100, 1)  # 0.8 is default consistency
        self.assertEqual(confidence, expected)


class TestAppConfiguration(unittest.TestCase):
    """Test application configuration and setup"""
    
    def test_app_config_loading(self):
        """Test that app loads configuration correctly"""
        self.assertIsInstance(app.app.config, dict)
        self.assertIn('SECRET_KEY', app.app.config)
    
    def test_services_initialization(self):
        """Test that services are initialized"""
        # Check that services exist (even if mocked in other tests)
        self.assertIsNotNone(app.ai_service)
        self.assertIsNotNone(app.summarization_service)
        self.assertIsNotNone(app.case_matcher)
        self.assertIsNotNone(app.validator)
    
    def test_logger_setup(self):
        """Test that logger is set up"""
        self.assertIsNotNone(app.logger)


class TestAppIntegration(unittest.TestCase):
    """Integration tests for the Flask application"""
    
    def setUp(self):
        """Set up for integration tests"""
        app.app.config['TESTING'] = True
        self.app = app.app.test_client()
    
    def test_full_workflow_mock(self):
        """Test complete workflow with mocked services"""
        # Mock all services
        with patch('app.ai_service') as mock_ai:
            with patch('app.summarization_service') as mock_summarization:
                with patch('app.case_matcher') as mock_cases:
                    with patch('app.validator') as mock_validator:
                        
                        # Configure mocks
                        mock_validator.validate_query.return_value = True
                        mock_ai.get_legal_analysis.return_value = {
                            'combined_analysis': {'legal_issues': ['Test']},
                            'processing_time': '1.0s'
                        }
                        mock_cases.find_similar_cases.return_value = []
                        mock_summarization.generate_summary.return_value = {
                            'executive_summary': 'Test summary',
                            'key_points': []
                        }
                        mock_summarization.generate_legal_advice.return_value = {
                            'immediate_actions': []
                        }
                        mock_summarization.extract_keywords.return_value = []
                        
                        # Make request
                        response = self.app.post('/search', data={
                            'legal_query': 'Test legal query about employment',
                            'case_type': 'employment',
                            'jurisdiction': 'uk'
                        })
                        
                        # Verify response
                        self.assertEqual(response.status_code, 200)
                        self.assertIn(b'Analysis Results', response.data)
    
    def test_session_handling(self):
        """Test session handling in search"""
        with patch('app.process_legal_query') as mock_process:
            with patch('app.validator.validate_query', return_value=True):
                mock_process.return_value = {
                    'ai_analysis': {},
                    'similar_cases': [],
                    'summary': {},
                    'advice': {},
                    'keywords': [],
                    'confidence_score': 75.0,
                    'processing_time': '1.0s'
                }
                
                # Make request
                response = self.app.post('/search', data={
                    'legal_query': 'Test query for session',
                    'case_type': 'general',
                    'jurisdiction': 'uk'
                })
                
                # Verify session was set
                with self.app.session_transaction() as sess:
                    self.assertIn('last_query', sess)
                    self.assertEqual(sess['last_query']['query'], 'Test query for session')
                    self.assertEqual(sess['last_query']['case_type'], 'general')
                    self.assertEqual(sess['last_query']['jurisdiction'], 'uk')


class TestErrorHandling(unittest.TestCase):
    """Test error handling scenarios"""
    
    def setUp(self):
        """Set up test client"""
        app.app.config['TESTING'] = True
        self.app = app.app.test_client()
    
    def test_500_error_handling(self):
        """Test 500 error handler"""
        # This is harder to test directly, so we test the handler function exists
        error_handlers = app.app.error_handler_spec.get(None, {}).get(500, [])
        self.assertTrue(len(error_handlers) > 0)
    
    def test_method_not_allowed(self):
        """Test method not allowed error"""
        response = self.app.get('/search')  # GET not allowed
        
        self.assertEqual(response.status_code, 405)
    
    def test_invalid_json_api(self):
        """Test API with invalid JSON"""
        response = self.app.post('/api/query',
                               data='invalid json',
                               content_type='application/json')
        
        self.assertEqual(response.status_code, 400)


if __name__ == '__main__':
    # Configure test suite with proper test discovery
    unittest.main(verbosity=2)