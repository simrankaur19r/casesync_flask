"""
Unit tests for Text Processor module
"""

import unittest
from unittest.mock import Mock, patch, MagicMock
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.text_processor import TextProcessor


class TestTextProcessor(unittest.TestCase):
    """Test cases for TextProcessor class"""
    
    def setUp(self):
        """Set up test fixtures"""
        # Mock NLTK initialization to avoid downloading
        with patch('utils.text_processor.nltk.download'):
            with patch('utils.text_processor.nltk.data.find'):
                self.processor = TextProcessor()
    
    def test_initialization(self):
        """Test processor initialization"""
        self.assertIsNotNone(self.processor.stop_words)
        self.assertIsNotNone(self.processor.lemmatizer)
        self.assertIsNotNone(self.processor.stemmer)
        self.assertIsInstance(self.processor.legal_stop_words, set)
        self.assertIsInstance(self.processor.legal_keywords, set)
    
    def test_clean_text_basic(self):
        """Test basic text cleaning"""
        dirty_text = "  This   has    extra    spaces  \n\n  and  newlines  "
        
        cleaned = self.processor.clean_text(dirty_text)
        
        # Should normalize whitespace
        self.assertNotIn('  ', cleaned)  # No double spaces
        self.assertEqual(cleaned, cleaned.strip())  # No leading/trailing whitespace
    
    def test_clean_text_with_legal_formatting(self):
        """Test text cleaning preserving legal formatting"""
        legal_text = "See case [2023] EWHC 123 (QB) and section 45 of the Act."
        
        cleaned = self.processor.clean_text(legal_text, preserve_legal_formatting=True)
        
        # Should preserve legal citations
        self.assertIn('[2023] EWHC 123 (QB)', cleaned)
        self.assertIn('section 45', cleaned)
    
    def test_clean_text_without_legal_formatting(self):
        """Test text cleaning without preserving legal formatting"""
        legal_text = "See case [2023] EWHC 123 (QB) with special characters @#$%"
        
        cleaned = self.processor.clean_text(legal_text, preserve_legal_formatting=False)
        
        # Should still be readable but may remove special characters
        self.assertIsInstance(cleaned, str)
        self.assertGreater(len(cleaned), 0)
    
    def test_clean_text_unicode(self):
        """Test cleaning unicode text"""
        unicode_text = "Contract with café and naïve parties"
        
        cleaned = self.processor.clean_text(unicode_text)
        
        self.assertIsInstance(cleaned, str)
        self.assertIn('cafe', cleaned.lower())  # Should handle unicode normalization
    
    def test_clean_text_empty(self):
        """Test cleaning empty text"""
        cleaned = self.processor.clean_text("")
        self.assertEqual(cleaned, "")
        
        cleaned_none = self.processor.clean_text(None)
        self.assertEqual(cleaned_none, "")
    
    def test_fix_ocr_errors(self):
        """Test OCR error correction"""
        ocr_text = "The rn was a legal finn that dealt with the coun case."
        
        fixed = self.processor._fix_ocr_errors(ocr_text)
        
        # Should fix common OCR errors
        self.assertIn('firm', fixed)  # 'finn' -> 'firm'
        self.assertIn('court', fixed)  # 'coun' -> 'court'
    
    def test_preserve_legal_citations(self):
        """Test legal citation preservation"""
        citation_text = "[2023] EWHC 123 (QB) and section 45"
        
        preserved = self.processor._preserve_legal_citations(citation_text)
        
        # Should add spaces around brackets
        self.assertIn(' [2023] EWHC 123 (QB) ', preserved)
    
    @patch('utils.text_processor.sent_tokenize')
    def test_extract_sentences(self, mock_sent_tokenize):
        """Test sentence extraction"""
        mock_sent_tokenize.return_value = [
            'This is a first sentence.',
            'This is a second sentence.',
            'Short.',  # Should be filtered out
            'This is a longer sentence that should be included.',
        ]
        
        text = "Sample text with multiple sentences."
        sentences = self.processor.extract_sentences(text, min_length=10)
        
        # Should filter out short sentences
        self.assertEqual(len(sentences), 3)
        self.assertNotIn('Short.', sentences)
    
    def test_extract_sentences_empty(self):
        """Test sentence extraction with empty text"""
        sentences = self.processor.extract_sentences("")
        self.assertEqual(sentences, [])
    
    @patch('utils.text_processor.word_tokenize')
    def test_extract_keywords_basic(self, mock_tokenize):
        """Test basic keyword extraction"""
        mock_tokenize.return_value = [
            'contract', 'breach', 'negligence', 'damages', 'liability',
            'contract', 'negligence', 'legal', 'case', 'court'
        ]
        
        text = "Sample legal text about contract breach and negligence."
        
        with patch.object(self.processor, '_extract_legal_phrases', return_value=[]):
            keywords = self.processor.extract_keywords(text, max_keywords=5)
        
        self.assertIsInstance(keywords, list)
        self.assertTrue(len(keywords) <= 5)
        
        if keywords:
            # Check structure
            keyword = keywords[0]
            self.assertIn('keyword', keyword)
            self.assertIn('type', keyword)
            self.assertIn('frequency', keyword)
            self.assertIn('score', keyword)
            self.assertIn('relevance', keyword)
    
    def test_extract_keywords_with_phrases(self):
        """Test keyword extraction including phrases"""
        text = "The duty of care was breached causing negligent acts."
        
        with patch.object(self.processor, '_extract_single_words', return_value=[]):
            with patch.object(self.processor, '_extract_legal_phrases', return_value=[
                {'keyword': 'duty of care', 'type': 'phrase', 'score': 2.0}
            ]):
                keywords = self.processor.extract_keywords(text, include_phrases=True)
        
        if keywords:
            phrase_found = any(kw['type'] == 'phrase' for kw in keywords)
            self.assertTrue(phrase_found)
    
    def test_extract_keywords_empty(self):
        """Test keyword extraction with empty text"""
        keywords = self.processor.extract_keywords("")
        self.assertEqual(keywords, [])
    
    def test_calculate_legal_relevance(self):
        """Test legal relevance calculation"""
        # Legal term should have high relevance
        legal_relevance = self.processor._calculate_legal_relevance("negligence")
        
        # Regular word should have lower relevance
        regular_relevance = self.processor._calculate_legal_relevance("example")
        
        self.assertGreater(legal_relevance, regular_relevance)
        self.assertLessEqual(legal_relevance, 1.0)
        self.assertGreaterEqual(legal_relevance, 0.0)
    
    def test_extract_citations(self):
        """Test legal citation extraction"""
        text_with_citations = """
        See the case Smith v Jones [2023] EWHC 123 (QB).
        Also refer to the Human Rights Act 1998.
        Case C-123/45 discusses EU law.
        """
        
        citations = self.processor.extract_citations(text_with_citations)
        
        self.assertIsInstance(citations, list)
        
        if citations:
            citation = citations[0]
            self.assertIn('type', citation)
            self.assertIn('full_text', citation)
            self.assertIn('start', citation)
            self.assertIn('end', citation)
    
    def test_extract_citations_empty(self):
        """Test citation extraction with no citations"""
        text_no_citations = "This text has no legal citations."
        
        citations = self.processor.extract_citations(text_no_citations)
        
        self.assertEqual(citations, [])
    
    @patch('utils.text_processor.word_tokenize')
    @patch('utils.text_processor.pos_tag')
    @patch('utils.text_processor.ne_chunk')
    def test_extract_named_entities(self, mock_ne_chunk, mock_pos_tag, mock_tokenize):
        """Test named entity extraction"""
        mock_tokenize.return_value = ['John', 'Smith', 'vs', 'ABC', 'Corp']
        mock_pos_tag.return_value = [
            ('John', 'NNP'), ('Smith', 'NNP'), ('vs', 'IN'), 
            ('ABC', 'NNP'), ('Corp', 'NNP')
        ]
        
        # Mock tree structure
        mock_tree = Mock()
        mock_tree.__iter__ = Mock(return_value=iter([
            Mock(label=Mock(return_value='PERSON'), leaves=Mock(return_value=[('John', 'NNP'), ('Smith', 'NNP')])),
            ('vs', 'IN'),
            Mock(label=Mock(return_value='ORGANIZATION'), leaves=Mock(return_value=[('ABC', 'NNP'), ('Corp', 'NNP')]))
        ]))
        mock_ne_chunk.return_value = mock_tree
        
        text = "John Smith vs ABC Corp in court."
        
        with patch.object(self.processor, '_extract_courts', return_value=['Supreme Court']):
            with patch.object(self.processor, '_extract_case_names', return_value=['Smith v ABC']):
                entities = self.processor.extract_named_entities(text)
        
        self.assertIsInstance(entities, dict)
        self.assertIn('PERSON', entities)
        self.assertIn('ORGANIZATION', entities)
        self.assertIn('COURT', entities)
        self.assertIn('CASE_NAME', entities)
    
    def test_extract_courts(self):
        """Test court name extraction"""
        text = "The Supreme Court and High Court heard the case."
        
        courts = self.processor._extract_courts(text)
        
        self.assertIsInstance(courts, list)
        if courts:
            self.assertTrue(any('Court' in court for court in courts))
    
    def test_extract_case_names(self):
        """Test case name extraction"""
        text = "In Smith v Jones and Brown vs Wilson cases..."
        
        case_names = self.processor._extract_case_names(text)
        
        self.assertIsInstance(case_names, list)
        if case_names:
            self.assertTrue(any(' v ' in case for case in case_names))
    
    def test_segment_document(self):
        """Test document segmentation"""
        document_text = """
        INTRODUCTION
        This is the introduction section.
        
        BACKGROUND
        This is the background information.
        
        CONCLUSION
        This is the conclusion.
        """
        
        with patch.object(self.processor, '_identify_section_header', side_effect=[
            'introduction', None, None, 'background', None, None, 'conclusion', None
        ]):
            sections = self.processor.segment_document(document_text)
        
        self.assertIsInstance(sections, dict)
        if 'introduction' in sections:
            self.assertIn('introduction', sections['introduction'].lower())
    
    def test_identify_section_header(self):
        """Test section header identification"""
        # Test uppercase header
        header1 = self.processor._identify_section_header("INTRODUCTION")
        self.assertEqual(header1, 'introduction')
        
        # Test header with colon
        header2 = self.processor._identify_section_header("Background:")
        self.assertEqual(header2, 'background')
        
        # Test numbered section
        header3 = self.processor._identify_section_header("1. Legal Issues")
        self.assertEqual(header3, 'numbered_section')
        
        # Test non-header
        non_header = self.processor._identify_section_header("This is a regular sentence.")
        self.assertIsNone(non_header)
    
    @patch('utils.text_processor.word_tokenize')
    def test_calculate_readability(self, mock_tokenize):
        """Test readability calculation"""
        mock_tokenize.return_value = ['This', 'is', 'a', 'test', 'sentence', 'with', 'various', 'words']
        
        text = "This is a test sentence with various words."
        
        with patch.object(self.processor, 'extract_sentences', return_value=[text]):
            readability = self.processor.calculate_readability(text)
        
        self.assertIsInstance(readability, dict)
        expected_keys = [
            'flesch_reading_ease', 'average_sentence_length', 'average_word_length',
            'legal_complexity', 'total_sentences', 'total_words', 'readability_level'
        ]
        
        for key in expected_keys:
            self.assertIn(key, readability)
    
    def test_calculate_readability_empty(self):
        """Test readability calculation with empty text"""
        readability = self.processor.calculate_readability("")
        self.assertEqual(readability, {})
    
    def test_calculate_legal_complexity(self):
        """Test legal complexity calculation"""
        # Text with legal terms
        legal_text = "The contract breach caused negligence and liability issues."
        complexity = self.processor._calculate_legal_complexity(legal_text)
        
        self.assertIsInstance(complexity, float)
        self.assertGreaterEqual(complexity, 0.0)
        self.assertLessEqual(complexity, 100.0)
    
    def test_get_readability_level(self):
        """Test readability level classification"""
        # Test different Flesch scores
        self.assertEqual(self.processor._get_readability_level(95), "Very Easy")
        self.assertEqual(self.processor._get_readability_level(85), "Easy")
        self.assertEqual(self.processor._get_readability_level(75), "Fairly Easy")
        self.assertEqual(self.processor._get_readability_level(65), "Standard")
        self.assertEqual(self.processor._get_readability_level(55), "Fairly Difficult")
        self.assertEqual(self.processor._get_readability_level(35), "Difficult")
        self.assertEqual(self.processor._get_readability_level(25), "Very Difficult")
    
    @patch('utils.text_processor.sent_tokenize')
    def test_summarize_text_frequency(self, mock_sent_tokenize):
        """Test text summarization using frequency method"""
        mock_sentences = [
            "This is the first important sentence about contracts.",
            "This is the second sentence about negligence.",
            "This is the third sentence about liability.",
            "This is a less important sentence.",
            "This is another important sentence about contracts."
        ]
        mock_sent_tokenize.return_value = mock_sentences
        
        text = "Sample legal text for summarization."
        
        with patch('utils.text_processor.word_tokenize') as mock_tokenize:
            mock_tokenize.return_value = ['contract', 'negligence', 'liability', 'sentence']
            
            summary = self.processor.summarize_text(text, max_sentences=2, method='frequency')
        
        self.assertIsInstance(summary, str)
        self.assertGreater(len(summary), 0)
    
    def test_summarize_text_short(self):
        """Test summarization of short text"""
        short_text = "This is a short text."
        
        with patch.object(self.processor, 'extract_sentences', return_value=[short_text]):
            summary = self.processor.summarize_text(short_text, max_sentences=3)
        
        self.assertEqual(summary, short_text)
    
    def test_detect_language(self):
        """Test language detection"""
        english_text = "This is a legal contract in the English language."
        detection = self.processor.detect_language(english_text)
        
        self.assertIn('language', detection)
        self.assertIn('confidence', detection)
        self.assertIsInstance(detection['confidence'], float)
    
    def test_detect_language_empty(self):
        """Test language detection with empty text"""
        detection = self.processor.detect_language("")
        
        self.assertEqual(detection['language'], 'unknown')
        self.assertEqual(detection['confidence'], 0.0)
    
    @patch('utils.text_processor.word_tokenize')
    def test_get_text_statistics(self, mock_tokenize):
        """Test text statistics calculation"""
        mock_tokenize.return_value = ['This', 'is', 'a', 'test', 'sentence']
        
        text = "This is a test sentence.\nThis is another sentence."
        
        with patch.object(self.processor, 'extract_sentences', return_value=['Sentence 1.', 'Sentence 2.']):
            stats = self.processor.get_text_statistics(text)
        
        expected_keys = [
            'characters', 'characters_no_spaces', 'words', 'sentences', 
            'paragraphs', 'unique_words', 'average_word_length',
            'average_sentence_length', 'lexical_diversity', 'reading_time_minutes'
        ]
        
        for key in expected_keys:
            self.assertIn(key, stats)
            self.assertIsInstance(stats[key], (int, float))
    
    def test_get_text_statistics_empty(self):
        """Test statistics with empty text"""
        stats = self.processor.get_text_statistics("")
        self.assertEqual(stats, {})


class TestTextProcessorEdgeCases(unittest.TestCase):
    """Test edge cases and error conditions"""
    
    def setUp(self):
        """Set up test fixtures"""
        with patch('utils.text_processor.nltk.download'):
            with patch('utils.text_processor.nltk.data.find'):
                self.processor = TextProcessor()
    
    def test_malformed_unicode(self):
        """Test handling of malformed unicode"""
        # Text with null bytes and control characters
        malformed_text = "Contract\x00with\x01special\x02characters"
        
        cleaned = self.processor.clean_text(malformed_text)
        
        # Should handle without crashing
        self.assertIsInstance(cleaned, str)
        self.assertNotIn('\x00', cleaned)
    
    def test_very_long_text(self):
        """Test processing of very long text"""
        long_text = "This is a legal sentence. " * 10000
        
        # Should handle without memory issues
        with patch.object(self.processor, 'extract_sentences', return_value=['Sentence.'] * 100):
            readability = self.processor.calculate_readability(long_text)
            self.assertIsInstance(readability, dict)
    
    def test_text_with_only_punctuation(self):
        """Test text containing only punctuation"""
        punct_text = "!@#$%^&*()_+-=[]{}|;':\",./<>?"
        
        keywords = self.processor.extract_keywords(punct_text)
        self.assertEqual(keywords, [])
    
    def test_mixed_language_text(self):
        """Test text with mixed languages"""
        mixed_text = "Contract français with English words and Español términos."
        
        # Should handle gracefully
        keywords = self.processor.extract_keywords(mixed_text)
        self.assertIsInstance(keywords, list)
    
    def test_error_in_citation_extraction(self):
        """Test citation extraction with regex errors"""
        problematic_text = "Text with problematic regex chars: [unclosed bracket"
        
        # Should handle regex errors gracefully
        citations = self.processor.extract_citations(problematic_text)
        self.assertIsInstance(citations, list)


if __name__ == '__main__':
    unittest.main(verbosity=2)