"""
Unit tests for Summarization Service module
"""

import unittest
from unittest.mock import Mock, patch, MagicMock
import sys
import os
import tempfile
import shutil

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from services.summarization_service import SummarizationService


class TestSummarizationService(unittest.TestCase):
    """Test cases for SummarizationService class"""
    
    def setUp(self):
        """Set up test fixtures"""
        # Create temporary directory for NLTK data if needed
        self.temp_dir = tempfile.mkdtemp()
        
        # Mock NLTK initialization to avoid downloading
        with patch('services.summarization_service.nltk.download'):
            with patch('services.summarization_service.nltk.data.find'):
                self.service = SummarizationService()
    
    def tearDown(self):
        """Clean up after tests"""
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_initialization(self):
        """Test service initialization"""
        self.assertIsInstance(self.service.stop_words, set)
        self.assertIsInstance(self.service.legal_stop_words, set)
        self.assertIsInstance(self.service.legal_keywords, set)
        self.assertIsNotNone(self.service.lemmatizer)
    
    def test_extract_text_from_responses(self):
        """Test text extraction from AI responses"""
        ai_responses = {
            'combined_analysis': {
                'legal_issues': ['Issue 1', 'Issue 2'],
                'recommendations': ['Rec 1', 'Rec 2'],
                'single_item': 'Single string value'
            },
            'model_results': {
                'gpt4': {
                    'raw_response': 'GPT raw response text'
                },
                'gemini': {
                    'raw_response': 'Gemini raw response text'
                }
            }
        }
        
        extracted_text = self.service._extract_text_from_responses(ai_responses)
        
        self.assertIn('Issue 1', extracted_text)
        self.assertIn('Issue 2', extracted_text)
        self.assertIn('Rec 1', extracted_text)
        self.assertIn('Single string value', extracted_text)
        self.assertIn('GPT raw response text', extracted_text)
        self.assertIn('Gemini raw response text', extracted_text)
    
    def test_extract_text_from_empty_responses(self):
        """Test text extraction from empty responses"""
        empty_responses = {}
        
        extracted_text = self.service._extract_text_from_responses(empty_responses)
        
        self.assertEqual(extracted_text, '')
    
    @patch('services.summarization_service.sent_tokenize')
    def test_extract_key_points(self, mock_sent_tokenize):
        """Test key points extraction"""
        mock_sent_tokenize.return_value = [
            'This is the first important sentence.',
            'This is another key legal principle.',
            'A third sentence about contracts.',
            'Fourth sentence with negligence.',
            'Fifth sentence about damages.',
            'Sixth less important sentence.'
        ]
        
        text = "Sample legal text with multiple sentences."
        
        with patch.object(self.service, '_calculate_sentence_scores', 
                         return_value=[0.9, 0.8, 0.7, 0.6, 0.5, 0.4]):
            key_points = self.service._extract_key_points(text, max_points=3)
        
        self.assertEqual(len(key_points), 3)
        self.assertIsInstance(key_points, list)
        for point in key_points:
            self.assertIsInstance(point, str)
    
    @patch('services.summarization_service.sent_tokenize')
    def test_extract_key_points_few_sentences(self, mock_sent_tokenize):
        """Test key points extraction with fewer sentences than requested"""
        mock_sent_tokenize.return_value = [
            'Only two sentences here.',
            'This is the second one.'
        ]
        
        text = "Short text."
        key_points = self.service._extract_key_points(text, max_points=5)
        
        self.assertEqual(len(key_points), 2)
    
    def test_generate_executive_summary(self):
        """Test executive summary generation"""
        ai_responses = {
            'models_used': ['GPT-4o', 'Gemini-Pro'],
            'overall_confidence': 0.85,
            'combined_analysis': {
                'legal_issues': ['Issue 1', 'Issue 2', 'Issue 3']
            }
        }
        
        similar_cases = [{'id': '1'}, {'id': '2'}]
        
        summary = self.service._generate_executive_summary(ai_responses, similar_cases)
        
        self.assertIn('GPT-4o', summary)
        self.assertIn('Gemini-Pro', summary)
        self.assertIn('85%', summary)
        self.assertIn('2 potentially relevant cases', summary)
        self.assertIn('3 key legal issues', summary)
    
    def test_generate_executive_summary_minimal_data(self):
        """Test executive summary with minimal data"""
        ai_responses = {}
        similar_cases = []
        
        summary = self.service._generate_executive_summary(ai_responses, similar_cases)
        
        self.assertIn('Legal analysis completed', summary)
        self.assertIsInstance(summary, str)
    
    def test_extract_keywords_basic(self):
        """Test basic keyword extraction"""
        text = """
        This is a legal contract about negligence and liability.
        The contract includes damages and breach of duty.
        Negligence is a key legal principle in tort law.
        """
        
        with patch('services.summarization_service.word_tokenize') as mock_tokenize:
            mock_tokenize.return_value = [
                'legal', 'contract', 'negligence', 'liability', 
                'contract', 'damages', 'breach', 'duty',
                'negligence', 'legal', 'principle', 'tort'
            ]
            
            keywords = self.service.extract_keywords(text, max_keywords=5)
        
        self.assertIsInstance(keywords, list)
        self.assertTrue(len(keywords) <= 5)
        
        if keywords:
            self.assertIn('word', keywords[0])
            self.assertIn('frequency', keywords[0])
            self.assertIn('importance', keywords[0])
    
    def test_extract_keywords_empty_text(self):
        """Test keyword extraction with empty text"""
        keywords = self.service.extract_keywords("", max_keywords=10)
        
        self.assertEqual(keywords, [])
    
    def test_calculate_word_importance(self):
        """Test word importance calculation"""
        word = "negligence"  # Legal keyword
        frequency = 3
        all_words = ['the', 'contract', 'negligence', 'breach', 'duty'] * 10
        
        importance = self.service._calculate_word_importance(word, frequency, all_words)
        
        self.assertIsInstance(importance, float)
        self.assertGreaterEqual(importance, 0.0)
    
    def test_calculate_word_importance_legal_term(self):
        """Test importance calculation for legal terms gets boost"""
        legal_word = "negligence"
        regular_word = "example"
        frequency = 2
        all_words = ['word'] * 10
        
        legal_importance = self.service._calculate_word_importance(legal_word, frequency, all_words)
        regular_importance = self.service._calculate_word_importance(regular_word, frequency, all_words)
        
        self.assertGreater(legal_importance, regular_importance)
    
    def test_identify_topics(self):
        """Test topic identification"""
        text = """
        This case involves breach of contract and negligence.
        The court found liability for damages.
        Legal procedure requires proper filing.
        """
        
        # Mock keyword extraction
        mock_keywords = [
            {'word': 'breach', 'importance': 0.8},
            {'word': 'contract', 'importance': 0.7},
            {'word': 'negligence', 'importance': 0.9},
            {'word': 'liability', 'importance': 0.6},
            {'word': 'damages', 'importance': 0.5},
            {'word': 'court', 'importance': 0.4},
            {'word': 'procedure', 'importance': 0.3}
        ]
        
        with patch.object(self.service, 'extract_keywords', return_value=mock_keywords):
            topics = self.service._identify_topics(text)
        
        self.assertIsInstance(topics, list)
        self.assertTrue(len(topics) <= 3)
        
        if topics:
            topic = topics[0]
            self.assertIn('name', topic)
            self.assertIn('keywords', topic)
            self.assertIn('importance', topic)
    
    def test_generate_summary(self):
        """Test complete summary generation"""
        ai_responses = {
            'models_used': ['GPT-4o'],
            'overall_confidence': 0.8,
            'combined_analysis': {
                'legal_issues': ['Contract breach', 'Negligence claim'],
                'recommendations': ['Seek legal counsel', 'Document evidence']
            },
            'model_results': {
                'gpt4': {
                    'raw_response': 'This is a comprehensive legal analysis of the contract dispute.'
                }
            }
        }
        
        similar_cases = [{'id': '1', 'name': 'Case 1'}]
        
        with patch.object(self.service, '_extract_key_points', return_value=['Key point 1', 'Key point 2']):
            with patch.object(self.service, '_extract_important_sentences', return_value=['Important sentence']):
                with patch.object(self.service, '_identify_topics', return_value=[{'name': 'Topic 1'}]):
                    summary = self.service.generate_summary(ai_responses, similar_cases)
        
        self.assertIn('executive_summary', summary)
        self.assertIn('key_points', summary)
        self.assertIn('important_sentences', summary)
        self.assertIn('topics', summary)
        self.assertIn('similar_cases_count', summary)
        self.assertIn('confidence_level', summary)
        
        self.assertEqual(summary['similar_cases_count'], 1)
    
    def test_generate_summary_error_handling(self):
        """Test summary generation with error"""
        ai_responses = {}
        similar_cases = []
        
        # Force an error in text extraction
        with patch.object(self.service, '_extract_text_from_responses', side_effect=Exception("Test error")):
            summary = self.service.generate_summary(ai_responses, similar_cases)
        
        # Should return fallback summary
        self.assertIn('executive_summary', summary)
        self.assertIn('Analysis completed', summary['executive_summary'])
    
    def test_generate_legal_advice(self):
        """Test legal advice generation"""
        query = "Contract dispute with supplier"
        ai_responses = {
            'combined_analysis': {
                'recommendations': [
                    'Immediately review contract terms',
                    'Document all communications',
                    'Consider negotiation strategy',
                    'Seek legal counsel urgently'
                ],
                'considerations': [
                    'High risk of significant damages',
                    'Time limitations may apply',
                    'Low risk of criminal liability'
                ],
                'legal_issues': ['contract breach', 'evidence collection']
            }
        }
        
        advice = self.service.generate_legal_advice(query, ai_responses)
        
        self.assertIn('immediate_actions', advice)
        self.assertIn('legal_strategies', advice)
        self.assertIn('risk_assessment', advice)
        self.assertIn('next_steps', advice)
        self.assertIn('disclaimer', advice)
        
        # Check that immediate actions are identified
        immediate_actions = advice['immediate_actions']
        self.assertTrue(any('immediately' in action.lower() or 'urgent' in action.lower() 
                           for action in immediate_actions))
    
    def test_extract_immediate_actions(self):
        """Test extraction of immediate actions"""
        recommendations = [
            'Review contract terms carefully',
            'Immediately contact legal counsel',
            'Document all evidence urgently',
            'Consider long-term strategy',
            'File urgent application'
        ]
        
        immediate_actions = self.service._extract_immediate_actions(recommendations)
        
        self.assertGreater(len(immediate_actions), 0)
        # Should contain urgent/immediate items
        urgent_found = any('immediately' in action.lower() or 'urgent' in action.lower() 
                          for action in immediate_actions)
        self.assertTrue(urgent_found)
    
    def test_extract_legal_strategies(self):
        """Test extraction of legal strategies"""
        recommendations = [
            'Immediately file papers',
            'Consider negotiation approach',
            'Strategy for settlement',
            'Document evidence',
            'Argue based on precedent'
        ]
        
        strategies = self.service._extract_legal_strategies(recommendations)
        
        strategy_found = any('strategy' in rec.lower() or 'negotiate' in rec.lower() or 'argue' in rec.lower()
                            for rec in strategies)
        if strategies:  # Only assert if strategies were found
            self.assertTrue(strategy_found)
    
    def test_assess_risks(self):
        """Test risk assessment"""
        considerations = [
            'This presents a high risk of significant damages',
            'There is minimal risk of criminal liability',
            'Serious consequences may follow',
            'Minor procedural issue',
            'Critical timing considerations'
        ]
        
        risks = self.service._assess_risks(considerations)
        
        self.assertIsInstance(risks, list)
        self.assertGreater(len(risks), 0)
        
        # Check risk levels are assigned
        risk_levels = [risk['level'] for risk in risks]
        self.assertTrue(any(level in ['High', 'Medium', 'Low'] for level in risk_levels))
        
        # Check that high-risk keywords trigger High risk level
        high_risk_items = [risk for risk in risks if 'high risk' in risk['description'].lower()]
        if high_risk_items:
            self.assertEqual(high_risk_items[0]['level'], 'High')
    
    def test_generate_next_steps(self):
        """Test next steps generation"""
        query = "Contract dispute with evidence issues"
        combined_analysis = {
            'legal_issues': ['contract breach', 'evidence collection problems']
        }
        
        next_steps = self.service._generate_next_steps(query, combined_analysis)
        
        self.assertIsInstance(next_steps, list)
        self.assertGreater(len(next_steps), 3)  # Should have at least basic steps
        
        # Should include contract-specific step
        contract_step_found = any('contract' in step.lower() for step in next_steps)
        self.assertTrue(contract_step_found)
        
        # Should include evidence step
        evidence_step_found = any('evidence' in step.lower() for step in next_steps)
        self.assertTrue(evidence_step_found)
    
    def test_calculate_summary_confidence(self):
        """Test summary confidence calculation"""
        # High confidence
        high_conf_responses = {'overall_confidence': 0.9}
        confidence = self.service._calculate_summary_confidence(high_conf_responses)
        self.assertEqual(confidence, "High")
        
        # Medium confidence
        medium_conf_responses = {'overall_confidence': 0.7}
        confidence = self.service._calculate_summary_confidence(medium_conf_responses)
        self.assertEqual(confidence, "Medium")
        
        # Low confidence
        low_conf_responses = {'overall_confidence': 0.4}
        confidence = self.service._calculate_summary_confidence(low_conf_responses)
        self.assertEqual(confidence, "Low")
        
        # Default confidence
        no_conf_responses = {}
        confidence = self.service._calculate_summary_confidence(no_conf_responses)
        self.assertEqual(confidence, "Medium")
    
    def test_clean_text(self):
        """Test text cleaning functionality"""
        dirty_text = "  This   has    extra    spaces  \n\n  and  newlines  "
        
        clean = self.service._clean_text(dirty_text)
        
        self.assertNotIn('  ', clean)  # No double spaces
        self.assertEqual(clean, clean.strip())  # No leading/trailing whitespace
    
    def test_get_legal_disclaimer(self):
        """Test legal disclaimer text"""
        disclaimer = self.service._get_legal_disclaimer()
        
        self.assertIn('AI', disclaimer)
        self.assertIn('legal advice', disclaimer)
        self.assertIn('qualified legal professional', disclaimer)
        self.assertIsInstance(disclaimer, str)
        self.assertGreater(len(disclaimer), 50)  # Substantial disclaimer
    
    def test_fallback_methods(self):
        """Test fallback methods for error conditions"""
        ai_responses = {'models_used': ['GPT-4o']}
        similar_cases = [{'id': '1'}]
        
        # Test fallback summary
        fallback_summary = self.service._get_fallback_summary(ai_responses, similar_cases)
        
        self.assertIn('executive_summary', fallback_summary)
        self.assertIn('key_points', fallback_summary)
        self.assertEqual(fallback_summary['similar_cases_count'], 1)
        
        # Test fallback advice
        fallback_advice = self.service._get_fallback_advice()
        
        self.assertIn('immediate_actions', fallback_advice)
        self.assertIn('legal_strategies', fallback_advice)
        self.assertIn('risk_assessment', fallback_advice)
        self.assertIn('next_steps', fallback_advice)
        self.assertIn('disclaimer', fallback_advice)


class TestSummarizationServiceEdgeCases(unittest.TestCase):
    """Test edge cases and error conditions for SummarizationService"""
    
    def setUp(self):
        """Set up test fixtures"""
        with patch('services.summarization_service.nltk.download'):
            with patch('services.summarization_service.nltk.data.find'):
                self.service = SummarizationService()
    
    def test_empty_input_handling(self):
        """Test handling of empty inputs"""
        # Empty AI responses
        empty_responses = {}
        empty_cases = []
        
        summary = self.service.generate_summary(empty_responses, empty_cases)
        
        self.assertIsInstance(summary, dict)
        self.assertIn('executive_summary', summary)
    
    def test_malformed_ai_responses(self):
        """Test handling of malformed AI responses"""
        malformed_responses = {
            'combined_analysis': None,  # None instead of dict
            'model_results': 'not a dict',  # String instead of dict
            'models_used': None
        }
        
        # Should not crash
        extracted_text = self.service._extract_text_from_responses(malformed_responses)
        self.assertIsInstance(extracted_text, str)
    
    def test_very_short_text_processing(self):
        """Test processing of very short texts"""
        short_text = "Law."
        
        keywords = self.service.extract_keywords(short_text)
        self.assertIsInstance(keywords, list)
        
        with patch('services.summarization_service.sent_tokenize', return_value=['Law.']):
            key_points = self.service._extract_key_points(short_text)
            self.assertIsInstance(key_points, list)
    
    def test_text_with_special_characters(self):
        """Test text processing with special characters"""
        special_text = """
        Contract § 123.45 states that parties must pay £1,000.
        Case [2023] EWHC 123 (QB) discusses this issue.
        See also Article 6 of the European Convention.
        """
        
        keywords = self.service.extract_keywords(special_text)
        self.assertIsInstance(keywords, list)
        
        with patch('services.summarization_service.sent_tokenize', return_value=special_text.split('.')):
            key_points = self.service._extract_key_points(special_text)
            self.assertIsInstance(key_points, list)
    
    def test_calculate_sentence_scores_error_handling(self):
        """Test sentence scoring with error conditions"""
        # Empty sentences
        empty_result = self.service._calculate_sentence_scores([])
        self.assertEqual(empty_result, [])
        
        # Single sentence
        single_result = self.service._calculate_sentence_scores(['Single sentence.'])
        self.assertEqual(len(single_result), 1)
        self.assertIsInstance(single_result[0], float)
    
    def test_extract_keywords_with_no_valid_words(self):
        """Test keyword extraction with text containing no valid words"""
        no_words_text = "!@# $%^ &*( )_+ {} |:"
        
        keywords = self.service.extract_keywords(no_words_text)
        self.assertEqual(keywords, [])
    
    def test_unicode_text_handling(self):
        """Test handling of unicode text"""
        unicode_text = "Contract with café and naïve parties. The résumé shows données."
        
        keywords = self.service.extract_keywords(unicode_text)
        self.assertIsInstance(keywords, list)
    
    def test_very_long_text_processing(self):
        """Test processing of very long texts"""
        long_text = "This is a legal sentence about contracts. " * 1000
        
        # Should handle without crashing
        keywords = self.service.extract_keywords(long_text, max_keywords=10)
        self.assertIsInstance(keywords, list)
        self.assertLessEqual(len(keywords), 10)


if __name__ == '__main__':
    # Configure test suite
    unittest.main(verbosity=2)