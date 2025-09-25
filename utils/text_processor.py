"""
Text Processing Utilities for CaseSync Legal Research Application
"""

import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize, RegexpTokenizer
from nltk.stem import WordNetLemmatizer, PorterStemmer
from nltk.chunk import ne_chunk
from nltk.tag import pos_tag
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from collections import Counter, defaultdict
import logging
from typing import Dict, List, Tuple, Set, Optional
import numpy as np
from datetime import datetime
import unicodedata

logger = logging.getLogger(__name__)

class TextProcessor:
    """Comprehensive text processing utilities for legal documents"""
    
    def __init__(self):
        self._initialize_nltk()
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()
        self.stemmer = PorterStemmer()
        
        # Legal-specific configurations
        self.legal_stop_words = {
            'legal', 'law', 'case', 'court', 'judge', 'lawyer', 'attorney', 
            'solicitor', 'barrister', 'counsel', 'client', 'party', 'parties',
            'matter', 'issue', 'question', 'section', 'clause', 'paragraph'
        }
        
        self.legal_entities = {
            'courts': ['supreme court', 'high court', 'crown court', 'county court', 
                      'magistrates court', 'employment tribunal', 'family court'],
            'legal_roles': ['judge', 'justice', 'solicitor', 'barrister', 'qc', 'kc',
                           'plaintiff', 'defendant', 'claimant', 'respondent'],
            'legal_terms': ['negligence', 'breach', 'contract', 'tort', 'liability',
                           'damages', 'injunction', 'statute', 'regulation', 'precedent']
        }
        
        # Citation patterns
        self.citation_patterns = {
            'uk_cases': r'\[(\d{4})\]\s+([A-Z]{2,})\s+(\d+)',
            'uk_statutes': r'([A-Za-z\s]+Act)\s+(\d{4})',
            'eu_cases': r'Case\s+([C-T]-\d+/\d+)',
            'echr': r'(\d+/\d+)\s+ECHR',
            'us_cases': r'(\d+)\s+U\.S\.\s+(\d+)',
        }
        
        # Legal document sections
        self.document_sections = [
            'introduction', 'background', 'facts', 'issues', 'analysis',
            'conclusion', 'recommendations', 'precedents', 'authorities',
            'summary', 'findings', 'decision', 'judgment', 'order'
        ]
    
    # Replace the _initialize_nltk method:
    def _initialize_nltk(self):
        """Initialize required NLTK data"""
        try:
            nltk.data.find('tokenizers/punkt_tab')  # Changed from 'punkt'
            nltk.data.find('corpora/stopwords')
            nltk.data.find('corpora/wordnet')
            nltk.data.find('taggers/averaged_perceptron_tagger')
            nltk.data.find('chunkers/maxent_ne_chunker')
            nltk.data.find('corpora/words')
        except LookupError:
            logger.info("Downloading required NLTK data...")
            nltk.download('punkt_tab', quiet=True)  # Changed from 'punkt'
            nltk.download('stopwords', quiet=True)
            nltk.download('wordnet', quiet=True)
            nltk.download('averaged_perceptron_tagger', quiet=True)
            nltk.download('maxent_ne_chunker', quiet=True)
            nltk.download('words', quiet=True)
    
    def clean_text(self, text: str, preserve_legal_formatting: bool = True) -> str:
        """
        Clean and normalize text while preserving legal document structure
        
        Args:
            text (str): Raw text to clean
            preserve_legal_formatting (bool): Whether to preserve legal citations and formatting
            
        Returns:
            str: Cleaned text
        """
        if not text:
            return ""
        
        try:
            # Normalize unicode characters
            text = unicodedata.normalize('NFKD', text)
            
            # Remove or replace problematic characters
            text = text.replace('\x00', '')  # Remove null bytes
            text = re.sub(r'[\x01-\x08\x0b\x0c\x0e-\x1f\x7f-\x84\x86-\x9f]', ' ', text)
            
            if preserve_legal_formatting:
                # Preserve legal citations and references
                text = self._preserve_legal_citations(text)
            
            # Fix common OCR errors in legal documents
            text = self._fix_ocr_errors(text)
            
            # Normalize whitespace
            text = re.sub(r'\s+', ' ', text)
            text = re.sub(r'\n\s*\n', '\n\n', text)  # Preserve paragraph breaks
            
            # Remove extra punctuation but preserve legal formatting
            if not preserve_legal_formatting:
                text = re.sub(r'[^\w\s\.\,\;\:\!\?\-\(\)\[\]\'\"]+', ' ', text)
            
            return text.strip()
            
        except Exception as e:
            logger.error(f"Error cleaning text: {str(e)}")
            return text.strip() if text else ""
    
    def _preserve_legal_citations(self, text: str) -> str:
        """Preserve legal citation formatting"""
        # Add spaces around brackets to preserve citations
        text = re.sub(r'(\[)([^\]]+)(\])', r' \1\2\3 ', text)
        
        # Preserve section symbols and legal references
        text = re.sub(r'(§|s\.|section)\s*(\d+)', r'\1 \2', text, flags=re.IGNORECASE)
        
        return text
    
    def _fix_ocr_errors(self, text: str) -> str:
        """Fix common OCR errors in legal documents"""
        ocr_fixes = {
            r'\bl\b': 'I',  # lowercase l to uppercase I
            r'\bO\b': '0',  # uppercase O to zero in numbers context
            r'rn': 'm',     # common OCR error
            r'vv': 'w',     # common OCR error
            r'\bfinn\b': 'firm',  # legal context
            r'\bcoun\b': 'court', # legal context
        }
        
        for pattern, replacement in ocr_fixes.items():
            text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
        
        return text
    
    def extract_sentences(self, text: str, min_length: int = 10) -> List[str]:
        """
        Extract sentences from text with legal document considerations
        
        Args:
            text (str): Text to process
            min_length (int): Minimum sentence length
            
        Returns:
            List[str]: List of sentences
        """
        try:
            if not text:
                return []
            
            # Clean text first
            clean_text = self.clean_text(text)
            
            # Use NLTK sentence tokenizer
            sentences = sent_tokenize(clean_text)
            
            # Filter sentences by length and content
            filtered_sentences = []
            for sentence in sentences:
                sentence = sentence.strip()
                
                # Skip very short sentences
                if len(sentence) < min_length:
                    continue
                
                # Skip sentences that are mostly numbers or special characters
                if len(re.sub(r'[^\w\s]', '', sentence)) < min_length // 2:
                    continue
                
                filtered_sentences.append(sentence)
            
            return filtered_sentences
            
        except Exception as e:
            logger.error(f"Error extracting sentences: {str(e)}")
            return []
    
    def extract_keywords(self, text: str, max_keywords: int = 20, 
                        include_phrases: bool = True) -> List[Dict]:
        """
        Extract important keywords and phrases from legal text
        
        Args:
            text (str): Text to analyze
            max_keywords (int): Maximum number of keywords to return
            include_phrases (bool): Whether to include multi-word phrases
            
        Returns:
            List[Dict]: List of keyword dictionaries with scores
        """
        try:
            if not text:
                return []
            
            # Clean and tokenize text
            clean_text = self.clean_text(text, preserve_legal_formatting=True)
            
            # Extract single words
            single_words = self._extract_single_words(clean_text)
            
            # Extract phrases if requested
            phrases = []
            if include_phrases:
                phrases = self._extract_legal_phrases(clean_text)
            
            # Combine and score keywords
            all_keywords = single_words + phrases
            
            # Sort by score and return top keywords
            all_keywords.sort(key=lambda x: x['score'], reverse=True)
            
            return all_keywords[:max_keywords]
            
        except Exception as e:
            logger.error(f"Error extracting keywords: {str(e)}")
            return []
    
    def _extract_single_words(self, text: str) -> List[Dict]:
        """Extract and score single words"""
        # Tokenize and filter words
        words = word_tokenize(text.lower())
        filtered_words = []
        
        for word in words:
            # Skip stop words, short words, and non-alphabetic words
            if (word not in self.stop_words and 
                word not in self.legal_stop_words and
                len(word) > 3 and 
                word.isalpha()):
                
                # Lemmatize word
                lemmatized = self.lemmatizer.lemmatize(word)
                filtered_words.append(lemmatized)
        
        # Count word frequencies
        word_freq = Counter(filtered_words)
        
        # Score words based on frequency and legal relevance
        scored_words = []
        for word, freq in word_freq.items():
            score = freq
            
            # Boost legal terms
            if word in self.legal_entities['legal_terms']:
                score *= 2.0
            
            # Boost words that appear in legal roles
            if word in self.legal_entities['legal_roles']:
                score *= 1.5
            
            scored_words.append({
                'keyword': word,
                'type': 'word',
                'frequency': freq,
                'score': score,
                'relevance': self._calculate_legal_relevance(word)
            })
        
        return scored_words
    
    def _extract_legal_phrases(self, text: str) -> List[Dict]:
        """Extract legal phrases and multi-word terms"""
        phrases = []
        
        # Use n-gram approach for phrase extraction
        for n in [2, 3, 4]:  # bigrams, trigrams, 4-grams
            ngrams = self._extract_ngrams(text, n)
            for phrase, freq in ngrams.most_common(20):
                if self._is_legal_phrase(phrase):
                    score = freq * n  # Longer phrases get higher scores
                    
                    phrases.append({
                        'keyword': phrase,
                        'type': 'phrase',
                        'frequency': freq,
                        'score': score,
                        'relevance': self._calculate_legal_relevance(phrase)
                    })
        
        return phrases
    
    def _extract_ngrams(self, text: str, n: int) -> Counter:
        """Extract n-grams from text"""
        words = word_tokenize(text.lower())
        ngrams = []
        
        for i in range(len(words) - n + 1):
            ngram = ' '.join(words[i:i+n])
            
            # Skip n-grams with stop words or short words
            if not any(word in self.stop_words or len(word) < 3 for word in words[i:i+n]):
                ngrams.append(ngram)
        
        return Counter(ngrams)
    
    def _is_legal_phrase(self, phrase: str) -> bool:
        """Check if phrase is likely to be legally relevant"""
        legal_indicators = [
            'breach of', 'duty of care', 'standard of care', 'reasonable person',
            'prima facie', 'burden of proof', 'balance of probabilities',
            'legal precedent', 'statutory interpretation', 'common law',
            'case law', 'legal principle', 'court held', 'judge found'
        ]
        
        phrase_lower = phrase.lower()
        return any(indicator in phrase_lower for indicator in legal_indicators)
    
    def _calculate_legal_relevance(self, term: str) -> float:
        """Calculate legal relevance score for a term"""
        relevance = 0.5  # Base relevance
        
        term_lower = term.lower()
        
        # Check against legal term categories
        for category, terms in self.legal_entities.items():
            if any(legal_term in term_lower for legal_term in terms):
                relevance += 0.3
        
        # Check for legal phrase patterns
        legal_patterns = [
            r'duty.*care', r'breach.*contract', r'negligent.*act',
            r'statutory.*provision', r'common.*law', r'case.*law'
        ]
        
        for pattern in legal_patterns:
            if re.search(pattern, term_lower):
                relevance += 0.2
                break
        
        return min(relevance, 1.0)
    
    def extract_citations(self, text: str) -> List[Dict]:
        """
        Extract legal citations from text
        
        Args:
            text (str): Text to search for citations
            
        Returns:
            List[Dict]: List of found citations with metadata
        """
        citations = []
        
        try:
            for citation_type, pattern in self.citation_patterns.items():
                matches = re.finditer(pattern, text, re.IGNORECASE)
                
                for match in matches:
                    citation = {
                        'type': citation_type,
                        'full_text': match.group(0),
                        'groups': match.groups(),
                        'start': match.start(),
                        'end': match.end()
                    }
                    
                    # Add specific parsing based on citation type
                    if citation_type == 'uk_cases':
                        citation['year'] = match.group(1)
                        citation['court'] = match.group(2)
                        citation['number'] = match.group(3)
                    
                    citations.append(citation)
            
            return citations
            
        except Exception as e:
            logger.error(f"Error extracting citations: {str(e)}")
            return []
    
    def extract_named_entities(self, text: str) -> Dict[str, List[str]]:
        """
        Extract named entities with focus on legal entities
        
        Args:
            text (str): Text to analyze
            
        Returns:
            Dict[str, List[str]]: Dictionary of entity types and entities
        """
        try:
            # Tokenize and tag
            tokens = word_tokenize(text)
            pos_tags = pos_tag(tokens)
            
            # Extract named entities
            tree = ne_chunk(pos_tags)
            
            entities = {
                'PERSON': [],
                'ORGANIZATION': [],
                'GPE': [],  # Geopolitical entities
                'LEGAL_ENTITY': [],
                'COURT': [],
                'CASE_NAME': []
            }
            
            # Process the tree
            current_entity = []
            current_label = None
            
            for node in tree:
                if hasattr(node, 'label'):
                    if current_entity and current_label:
                        entity_text = ' '.join(current_entity)
                        entities[current_label].append(entity_text)
                    
                    current_label = node.label()
                    current_entity = [leaf[0] for leaf in node.leaves()]
                else:
                    if current_entity and current_label:
                        entity_text = ' '.join(current_entity)
                        entities[current_label].append(entity_text)
                        current_entity = []
                        current_label = None
            
            # Add final entity if exists
            if current_entity and current_label:
                entity_text = ' '.join(current_entity)
                entities[current_label].append(entity_text)
            
            # Extract legal-specific entities
            entities['COURT'].extend(self._extract_courts(text))
            entities['CASE_NAME'].extend(self._extract_case_names(text))
            
            # Remove duplicates
            for entity_type in entities:
                entities[entity_type] = list(set(entities[entity_type]))
            
            return entities
            
        except Exception as e:
            logger.error(f"Error extracting named entities: {str(e)}")
            return {}
    
    def _extract_courts(self, text: str) -> List[str]:
        """Extract court names from text"""
        courts = []
        
        court_patterns = [
            r'(\w+\s+(?:Supreme|High|Crown|County|Magistrates?)\s+Court)',
            r'(Court\s+of\s+\w+)',
            r'(\w+\s+Tribunal)',
        ]
        
        for pattern in court_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                courts.append(match.group(1))
        
        return courts
    
    def _extract_case_names(self, text: str) -> List[str]:
        """Extract case names using common patterns"""
        case_names = []
        
        # Pattern for "X v Y" or "X vs Y"
        case_pattern = r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\s+(?:v\.?|vs\.?)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)'
        
        matches = re.finditer(case_pattern, text)
        for match in matches:
            case_name = f"{match.group(1)} v {match.group(2)}"
            case_names.append(case_name)
        
        return case_names
    
    def segment_document(self, text: str) -> Dict[str, str]:
        """
        Segment legal document into logical sections
        
        Args:
            text (str): Document text
            
        Returns:
            Dict[str, str]: Dictionary with section names and content
        """
        try:
            sections = {}
            current_section = 'content'
            current_content = []
            
            lines = text.split('\n')
            
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                
                # Check if line is a section header
                section_name = self._identify_section_header(line)
                if section_name:
                    # Save previous section
                    if current_content:
                        sections[current_section] = '\n'.join(current_content)
                    
                    # Start new section
                    current_section = section_name
                    current_content = []
                else:
                    current_content.append(line)
            
            # Save final section
            if current_content:
                sections[current_section] = '\n'.join(current_content)
            
            return sections
            
        except Exception as e:
            logger.error(f"Error segmenting document: {str(e)}")
            return {'content': text}
    
    def _identify_section_header(self, line: str) -> Optional[str]:
        """Identify if a line is a section header"""
        line_lower = line.lower().strip()
        
        # Check against known section headers
        for section in self.document_sections:
            if section in line_lower:
                # Additional checks to confirm it's a header
                if (line.isupper() or 
                    line.endswith(':') or 
                    len(line.split()) <= 3):
                    return section
        
        # Check for numbered sections
        if re.match(r'^\d+\.?\s+[A-Z]', line):
            return 'numbered_section'
        
        return None
    
    def calculate_readability(self, text: str) -> Dict[str, float]:
        """
        Calculate readability metrics for legal text
        
        Args:
            text (str): Text to analyze
            
        Returns:
            Dict[str, float]: Readability metrics
        """
        try:
            if not text:
                return {}
            
            sentences = self.extract_sentences(text)
            words = word_tokenize(text.lower())
            
            if not sentences or not words:
                return {}
            
            # Basic metrics
            num_sentences = len(sentences)
            num_words = len(words)
            num_chars = sum(len(word) for word in words)
            
            # Calculate averages
            avg_sentence_length = num_words / num_sentences if num_sentences > 0 else 0
            avg_word_length = num_chars / num_words if num_words > 0 else 0
            
            # Flesch Reading Ease (adapted for legal text)
            flesch_score = 206.835 - (1.015 * avg_sentence_length) - (84.6 * avg_word_length)
            
            # Legal complexity score (custom metric)
            legal_complexity = self._calculate_legal_complexity(text)
            
            return {
                'flesch_reading_ease': max(0, min(100, flesch_score)),
                'average_sentence_length': avg_sentence_length,
                'average_word_length': avg_word_length,
                'legal_complexity': legal_complexity,
                'total_sentences': num_sentences,
                'total_words': num_words,
                'readability_level': self._get_readability_level(flesch_score)
            }
            
        except Exception as e:
            logger.error(f"Error calculating readability: {str(e)}")
            return {}
    
    def _calculate_legal_complexity(self, text: str) -> float:
        """Calculate legal complexity based on legal terminology density"""
        words = word_tokenize(text.lower())
        total_words = len(words)
        
        if total_words == 0:
            return 0.0
        
        legal_word_count = 0
        for word in words:
            # Check against legal terminology
            for category, terms in self.legal_entities.items():
                if any(term in word for term in terms):
                    legal_word_count += 1
                    break
        
        # Calculate complexity as percentage of legal terms
        complexity = (legal_word_count / total_words) * 100
        return min(complexity, 100.0)
    
    def _get_readability_level(self, flesch_score: float) -> str:
        """Convert Flesch score to readability level"""
        if flesch_score >= 90:
            return "Very Easy"
        elif flesch_score >= 80:
            return "Easy"
        elif flesch_score >= 70:
            return "Fairly Easy"
        elif flesch_score >= 60:
            return "Standard"
        elif flesch_score >= 50:
            return "Fairly Difficult"
        elif flesch_score >= 30:
            return "Difficult"
        else:
            return "Very Difficult"
    
    def summarize_text(self, text: str, max_sentences: int = 3, 
                      method: str = 'frequency') -> str:
        """
        Generate extractive summary of text
        
        Args:
            text (str): Text to summarize
            max_sentences (int): Maximum sentences in summary
            method (str): Summarization method ('frequency' or 'tfidf')
            
        Returns:
            str: Generated summary
        """
        try:
            sentences = self.extract_sentences(text)
            
            if len(sentences) <= max_sentences:
                return ' '.join(sentences)
            
            if method == 'frequency':
                return self._frequency_based_summary(sentences, max_sentences)
            elif method == 'tfidf':
                return self._tfidf_based_summary(sentences, max_sentences)
            else:
                return self._frequency_based_summary(sentences, max_sentences)
                
        except Exception as e:
            logger.error(f"Error summarizing text: {str(e)}")
            return text[:500] + "..." if len(text) > 500 else text
    
    def _frequency_based_summary(self, sentences: List[str], max_sentences: int) -> str:
        """Generate summary based on word frequency"""
        # Calculate word frequencies
        all_words = []
        for sentence in sentences:
            words = word_tokenize(sentence.lower())
            all_words.extend([word for word in words if word.isalpha() and word not in self.stop_words])
        
        word_freq = Counter(all_words)
        
        # Score sentences
        sentence_scores = []
        for i, sentence in enumerate(sentences):
            words = word_tokenize(sentence.lower())
            score = sum(word_freq[word] for word in words if word in word_freq)
            sentence_scores.append((score, i, sentence))
        
        # Get top sentences
        sentence_scores.sort(reverse=True)
        top_sentences = sentence_scores[:max_sentences]
        
        # Sort by original order
        top_sentences.sort(key=lambda x: x[1])
        
        return ' '.join([sentence for _, _, sentence in top_sentences])
    
    def _tfidf_based_summary(self, sentences: List[str], max_sentences: int) -> str:
        """Generate summary based on TF-IDF scores"""
        if len(sentences) < 2:
            return ' '.join(sentences)
        
        # Calculate TF-IDF
        vectorizer = TfidfVectorizer(stop_words='english', max_features=100)
        tfidf_matrix = vectorizer.fit_transform(sentences)
        
        # Calculate sentence scores
        scores = np.array(tfidf_matrix.sum(axis=1)).flatten()
        
        # Get top sentences
        top_indices = scores.argsort()[-max_sentences:][::-1]
        top_indices.sort()  # Maintain original order
        
        return ' '.join([sentences[i] for i in top_indices])
    
    def detect_language(self, text: str) -> Dict[str, any]:
        """
        Detect text language (basic implementation)
        
        Args:
            text (str): Text to analyze
            
        Returns:
            Dict[str, any]: Language detection results
        """
        try:
            # Basic language detection based on common words
            english_indicators = ['the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of']
            
            words = word_tokenize(text.lower())
            total_words = len(words)
            
            if total_words == 0:
                return {'language': 'unknown', 'confidence': 0.0}
            
            english_word_count = sum(1 for word in words if word in english_indicators)
            confidence = english_word_count / total_words
            
            if confidence > 0.1:
                return {'language': 'english', 'confidence': confidence}
            else:
                return {'language': 'unknown', 'confidence': 0.0}
                
        except Exception as e:
            logger.error(f"Error detecting language: {str(e)}")
            return {'language': 'unknown', 'confidence': 0.0}
    
    def get_text_statistics(self, text: str) -> Dict[str, any]:
        """
        Get comprehensive text statistics
        
        Args:
            text (str): Text to analyze
            
        Returns:
            Dict[str, any]: Text statistics
        """
        try:
            if not text:
                return {}
            
            # Basic counts
            characters = len(text)
            characters_no_spaces = len(text.replace(' ', ''))
            words = word_tokenize(text)
            sentences = self.extract_sentences(text)
            paragraphs = len([p for p in text.split('\n\n') if p.strip()])
            
            # Unique words
            unique_words = len(set(word.lower() for word in words if word.isalpha()))
            
            # Average lengths
            avg_word_length = np.mean([len(word) for word in words if word.isalpha()]) if words else 0
            avg_sentence_length = len(words) / len(sentences) if sentences else 0
            
            # Lexical diversity (Type-Token Ratio)
            ttr = unique_words / len(words) if words else 0
            
            return {
                'characters': characters,
                'characters_no_spaces': characters_no_spaces,
                'words': len(words),
                'sentences': len(sentences),
                'paragraphs': paragraphs,
                'unique_words': unique_words,
                'average_word_length': round(avg_word_length, 2),
                'average_sentence_length': round(avg_sentence_length, 2),
                'lexical_diversity': round(ttr, 3),
                'reading_time_minutes': round(len(words) / 200, 1),  # Assuming 200 WPM
            }
            
        except Exception as e:
            logger.error(f"Error calculating text statistics: {str(e)}")
            return {}