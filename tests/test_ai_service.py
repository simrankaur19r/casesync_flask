"""
Unit tests for AI Service module
"""

import unittest
from unittest.mock import Mock, patch, MagicMock
import json
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from services.ai_service import AIService
from config import Config


class TestAIService(unittest.TestCase):
    """Test cases for AIService class"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.config = Config()
        
        # Mock API keys to avoid actual API calls during tests
        with patch.dict(os.environ, {'OPENAI_API_KEY': 'test_key', 'GOOGLE_API_KEY': 'test_key'}):
            self.ai_service = AIService()
    
    def tearDown(self):
        """Clean up after tests"""
        pass
    
    @patch('services.ai_service.openai')
    def test_initialization_with_api_keys(self, mock_openai):
        """Test AIService initialization with API keys"""
        with patch.dict(os.environ, {'OPENAI_API_KEY': 'test_key', 'GOOGLE_API_KEY': 'test_key'}):
            service = AIService()
            
            self.assertIsNotNone(service.config)
            self.assertTrue(hasattr(service, 'openai_client'))
    
    def test_initialization_without_api_keys(self):
        """Test AIService initialization without API keys"""
        with patch.dict(os.environ, {}, clear=True):
            service = AIService()
            
            self.assertIsNone(service.openai_client)
    
    def test_create_legal_prompt(self):
        """Test legal prompt creation"""
        query = "Test legal query about contract breach"
        case_type = "contract"
        jurisdiction = "uk"
        
        prompt = self.ai_service._create_legal_prompt(query, case_type, jurisdiction)
        
        self.assertIn(query, prompt)
        self.assertIn(case_type.title(), prompt)
        self.assertIn(jurisdiction.upper(), prompt)
        self.assertIn("legal analysis", prompt.lower())
    
    @patch('services.ai_service.openai.chat.completions.create')
    def test_get_gpt_analysis_success(self, mock_create):
        """Test successful GPT analysis"""
        # Mock OpenAI response
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = "Legal analysis response"
        mock_response.usage.total_tokens = 150
        mock_create.return_value = mock_response
        
        # Set up mock client
        self.ai_service.openai_client = Mock()
        self.ai_service.openai_client.chat.completions.create = mock_create
        
        prompt = "Test legal prompt"
        result = self.ai_service._get_gpt_analysis(prompt)
        
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["model"], "GPT-4o")
        self.assertIn("analysis", result)
        self.assertEqual(result["tokens_used"], 150)
    
    def test_get_gpt_analysis_no_client(self):
        """Test GPT analysis with no client initialized"""
        self.ai_service.openai_client = None
        
        result = self.ai_service._get_gpt_analysis("test prompt")
        
        self.assertEqual(result["status"], "error")
        self.assertIn("error", result)
    
    @patch('services.ai_service.openai.chat.completions.create')
    def test_get_gpt_analysis_api_error(self, mock_create):
        """Test GPT analysis with API error"""
        mock_create.side_effect = Exception("API Error")
        
        # Set up mock client
        self.ai_service.openai_client = Mock()
        self.ai_service.openai_client.chat.completions.create = mock_create
        
        result = self.ai_service._get_gpt_analysis("test prompt")
        
        self.assertEqual(result["status"], "error")
        self.assertIn("API Error", result["error"])
    
    @patch('services.ai_service.genai.GenerativeModel')
    def test_get_gemini_analysis_success(self, mock_model_class):
        """Test successful Gemini analysis"""
        # Mock Gemini response
        mock_response = Mock()
        mock_response.text = "Gemini legal analysis response"
        
        mock_model = Mock()
        mock_model.generate_content.return_value = mock_response
        mock_model_class.return_value = mock_model
        
        self.ai_service.gemini_model = mock_model
        
        result = self.ai_service._get_gemini_analysis("test prompt")
        
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["model"], "Gemini-Pro")
        self.assertIn("analysis", result)
    
    def test_get_gemini_analysis_no_client(self):
        """Test Gemini analysis with no client initialized"""
        self.ai_service.gemini_model = None
        
        result = self.ai_service._get_gemini_analysis("test prompt")
        
        self.assertEqual(result["status"], "error")
        self.assertIn("error", result)
    
    def test_parse_legal_analysis(self):
        """Test parsing of legal analysis text"""
        analysis_text = """
        Legal Issues:
        1. Breach of contract
        2. Negligence claim
        
        Legal Principles:
        - Duty of care
        - Standard of proof
        
        Recommendations:
        • Seek legal counsel
        • Document evidence
        
        Considerations:
        - Time limitations
        - Jurisdiction issues
        """
        
        result = self.ai_service._parse_legal_analysis(analysis_text)
        
        self.assertIn("legal_issues", result)
        self.assertIn("legal_principles", result)
        self.assertIn("recommendations", result)
        self.assertIn("considerations", result)
        
        self.assertTrue(len(result["legal_issues"]) > 0)
        self.assertTrue(len(result["legal_principles"]) > 0)
    
    def test_parse_legal_analysis_unstructured(self):
        """Test parsing of unstructured legal analysis"""
        unstructured_text = "This is a general legal response without clear structure."
        
        result = self.ai_service._parse_legal_analysis(unstructured_text)
        
        self.assertIn("considerations", result)
        self.assertEqual(result["considerations"], [unstructured_text])
    
    def test_calculate_gpt_confidence(self):
        """Test GPT confidence calculation"""
        # Mock response with usage data
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = "A" * 1000  # Long response
        mock_response.usage.total_tokens = 800
        
        confidence = self.ai_service._calculate_gpt_confidence(mock_response)
        
        self.assertIsInstance(confidence, float)
        self.assertGreaterEqual(confidence, 0.0)
        self.assertLessEqual(confidence, 1.0)
    
    def test_calculate_consistency(self):
        """Test model consistency calculation"""
        model_results = {
            "gpt4": {
                "status": "success",
                "raw_response": "Response of moderate length"
            },
            "gemini": {
                "status": "success", 
                "raw_response": "Another response of similar length"
            }
        }
        
        consistency = self.ai_service._calculate_consistency(model_results)
        
        self.assertIsInstance(consistency, float)
        self.assertGreaterEqual(consistency, 0.0)
        self.assertLessEqual(consistency, 1.0)
    
    def test_calculate_consistency_single_model(self):
        """Test consistency calculation with single model"""
        model_results = {
            "gpt4": {
                "status": "success",
                "raw_response": "Single model response"
            }
        }
        
        consistency = self.ai_service._calculate_consistency(model_results)
        
        self.assertEqual(consistency, 1.0)  # Single model = perfect consistency
    
    def test_combine_analyses(self):
        """Test combining analyses from multiple models"""
        gpt_result = {
            "status": "success",
            "analysis": {
                "legal_issues": ["Issue 1", "Issue 2"],
                "recommendations": ["Rec 1"]
            },
            "confidence": 0.8,
            "raw_response": "GPT response"
        }
        
        gemini_result = {
            "status": "success",
            "analysis": {
                "legal_issues": ["Issue 2", "Issue 3"],
                "recommendations": ["Rec 2"]
            },
            "raw_response": "Gemini response"
        }
        
        combined = self.ai_service._combine_analyses(gpt_result, gemini_result, 2.5)
        
        self.assertEqual(combined["processing_time"], "2.5s")
        self.assertIn("GPT-4o", combined["models_used"])
        self.assertIn("Gemini-Pro", combined["models_used"])
        self.assertIn("gpt4", combined["model_results"])
        self.assertIn("gemini", combined["model_results"])
        
        # Check combined analysis contains items from both models
        combined_issues = combined["combined_analysis"]["legal_issues"]
        self.assertIn("Issue 1", combined_issues)
        self.assertIn("Issue 2", combined_issues)
        self.assertIn("Issue 3", combined_issues)
    
    @patch('services.ai_service.openai.chat.completions.create')
    def test_get_legal_analysis_integration(self, mock_create):
        """Test full legal analysis integration"""
        # Mock successful OpenAI response
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = """
        Legal Issues:
        1. Contract breach
        Legal Principles:
        - Offer and acceptance
        Recommendations:
        - Review contract terms
        """
        mock_response.usage.total_tokens = 200
        mock_create.return_value = mock_response
        
        # Set up mock client
        self.ai_service.openai_client = Mock()
        self.ai_service.openai_client.chat.completions.create = mock_create
        
        # Disable Gemini for this test
        self.ai_service.gemini_model = None
        
        query = "Contract dispute about late delivery"
        case_type = "contract"
        jurisdiction = "uk"
        
        result = self.ai_service.get_legal_analysis(query, case_type, jurisdiction)
        
        self.assertIn("processing_time", result)
        self.assertIn("models_used", result)
        self.assertIn("combined_analysis", result)
        self.assertTrue(len(result["models_used"]) > 0)
    
    def test_get_fallback_response(self):
        """Test fallback response generation"""
        query = "Test query"
        error = "Test error"
        
        fallback = self.ai_service._get_fallback_response(query, error)
        
        self.assertIn("processing_time", fallback)
        self.assertEqual(fallback["processing_time"], "N/A")
        self.assertIn("error", fallback)
        self.assertEqual(fallback["error"], error)
        self.assertIn("combined_analysis", fallback)
        self.assertIn("Analysis temporarily unavailable", 
                      fallback["combined_analysis"]["legal_issues"])
    
    @patch('services.ai_service.openai.chat.completions.create')
    def test_check_health_success(self, mock_create):
        """Test health check with working API"""
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = "Test"
        mock_create.return_value = mock_response
        
        # Set up mock client
        self.ai_service.openai_client = Mock()
        self.ai_service.openai_client.chat.completions.create = mock_create
        
        health = self.ai_service.check_health()
        
        self.assertTrue(health)
    
    def test_check_health_no_client(self):
        """Test health check with no client"""
        self.ai_service.openai_client = None
        
        health = self.ai_service.check_health()
        
        self.assertFalse(health)
    
    @patch('services.ai_service.openai.chat.completions.create')
    def test_check_health_api_error(self, mock_create):
        """Test health check with API error"""
        mock_create.side_effect = Exception("API Error")
        
        # Set up mock client
        self.ai_service.openai_client = Mock()
        self.ai_service.openai_client.chat.completions.create = mock_create
        
        health = self.ai_service.check_health()
        
        self.assertFalse(health)


class TestAIServiceEdgeCases(unittest.TestCase):
    """Test edge cases and error conditions"""
    
    def setUp(self):
        """Set up test fixtures"""
        with patch.dict(os.environ, {'OPENAI_API_KEY': 'test_key'}):
            self.ai_service = AIService()
    
    def test_empty_query_handling(self):
        """Test handling of empty queries"""
        result = self.ai_service._create_legal_prompt("", "general", "uk")
        
        self.assertIn("general", result.lower())
        self.assertIn("uk", result.upper())
    
    def test_special_characters_in_query(self):
        """Test handling of special characters in query"""
        query = "Contract with £1,000 & special characters @#$%"
        case_type = "contract"
        jurisdiction = "uk"
        
        prompt = self.ai_service._create_legal_prompt(query, case_type, jurisdiction)
        
        self.assertIn("£1,000", prompt)
        self.assertIn("&", prompt)
    
    def test_very_long_query(self):
        """Test handling of very long queries"""
        long_query = "A" * 5000  # Very long query
        case_type = "general"
        jurisdiction = "uk"
        
        prompt = self.ai_service._create_legal_prompt(long_query, case_type, jurisdiction)
        
        self.assertIn(long_query, prompt)
        self.assertIsInstance(prompt, str)
    
    def test_parse_analysis_with_empty_sections(self):
        """Test parsing analysis with empty sections"""
        analysis_text = """
        Legal Issues:
        
        Legal Principles:
        
        Recommendations:
        - Only one recommendation
        """
        
        result = self.ai_service._parse_legal_analysis(analysis_text)
        
        self.assertIsInstance(result, dict)
        self.assertEqual(len(result["recommendations"]), 1)
    
    def test_parse_analysis_with_malformed_structure(self):
        """Test parsing with malformed structure"""
        malformed_text = """
        Legal Issues
        No colon here
        1. Item without proper header
        Random text
        """
        
        result = self.ai_service._parse_legal_analysis(malformed_text)
        
        self.assertIn("considerations", result)
        self.assertIsInstance(result, dict)


class TestAIServiceConfiguration(unittest.TestCase):
    """Test configuration and setup scenarios"""
    
    def test_config_loading(self):
        """Test configuration loading"""
        with patch.dict(os.environ, {'OPENAI_API_KEY': 'test_key'}):
            service = AIService()
            
            self.assertIsNotNone(service.config)
            self.assertEqual(service.config.GPT_MODEL, 'gpt-4o')
            self.assertEqual(service.config.TEMPERATURE, 0.3)
    
    def test_different_model_configurations(self):
        """Test with different model configurations"""
        # Test with custom config
        with patch('services.ai_service.Config') as mock_config_class:
            mock_config = Mock()
            mock_config.OPENAI_API_KEY = 'test_key'
            mock_config.GOOGLE_API_KEY = None
            mock_config.GPT_MODEL = 'gpt-3.5-turbo'
            mock_config.TEMPERATURE = 0.5
            mock_config.MAX_TOKENS = 1000
            mock_config_class.return_value = mock_config
            
            service = AIService()
            
            self.assertEqual(service.config.GPT_MODEL, 'gpt-3.5-turbo')
            self.assertEqual(service.config.TEMPERATURE, 0.5)


if __name__ == '__main__':
    # Run tests with verbose output
    unittest.main(verbosity=2)