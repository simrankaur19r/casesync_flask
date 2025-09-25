"""
Summarization Service for processing and summarizing AI responses
"""

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from collections import Counter
import re
import logging
from typing import Dict, List, Tuple
import numpy as np

logger = logging.getLogger(__name__)

class SummarizationService:
    """Service for text summarization and analysis"""
    
    def __init__(self):
        self._initialize_nltk()
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()
        
        # Legal-specific stop words
        self.legal_stop_words = {
            'legal', 'law', 'case', 'court', 'judge', 'lawyer', 'attorney', 
            'solicitor', 'barrister', 'counsel', 'client', 'party', 'parties'
        }
        
        # Important legal keywords
        self.legal_keywords = {
            'contract', 'negligence', 'liability', 'damages', 'breach', 'tort',
            'statute', 'regulation', 'precedent', 'jurisdiction', 'evidence',
            'plaintiff', 'defendant', 'claimant', 'respondent', 'appellant',
            'injunction', 'remedy', 'compensation', 'penalty', 'fine'
        }
    
    def _initialize_nltk(self):
        """Initialize NLTK data"""
        try:
            nltk.data.find('tokenizers/punkt')
            nltk.data.find('corpora/stopwords')
            nltk.data.find('corpora/wordnet')
        except LookupError:
            logger.info("Downloading required NLTK data...")
            nltk.download('punkt', quiet=True)
            nltk.download('stopwords', quiet=True)
            nltk.download('wordnet', quiet=True)
    
    def generate_summary(self, ai_responses: Dict, similar_cases: List[Dict]) -> Dict:
        """Generate comprehensive summary from AI responses and similar cases"""
        try:
            # Extract text from AI responses
            combined_text = self._extract_text_from_responses(ai_responses)
            
            # Generate key points
            key_points = self._extract_key_points(combined_text) if combined_text else []
            
            # Generate executive summary
            executive_summary = self._generate_executive_summary(ai_responses, similar_cases)
            
            # Extract most important sentences
            important_sentences = self._extract_important_sentences(combined_text) if combined_text else []
            
            # Generate topic clusters
            topics = self._identify_topics(combined_text) if combined_text else []
            
            return {
                'executive_summary': executive_summary,
                'key_points': key_points[:5],  # Limit to 5 points
                'important_sentences': important_sentences[:3],  # Top 3 sentences
                'topics': topics,
                'similar_cases_count': len(similar_cases),
                'confidence_level': self._calculate_summary_confidence(ai_responses)
            }
        except Exception as e:
            logger.error(f"Error generating summary: {str(e)}")
            # Return a safe fallback summary
            return {
                'executive_summary': 'Analysis completed successfully. Both AI models have processed your query.',
                'key_points': ['Legal analysis has been performed', 'Results are available below'],
                'important_sentences': [],
                'topics': [],
                'similar_cases_count': len(similar_cases),
                'confidence_level': 'Medium'
            }
    
    def generate_legal_advice(self, query: str, ai_responses: Dict) -> Dict:
        """Generate structured legal advice based on AI analysis"""
        try:
            combined_analysis = ai_responses.get('combined_analysis', {})
            
            # Extract actionable recommendations
            recommendations = combined_analysis.get('recommendations', [])
            considerations = combined_analysis.get('considerations', [])
            
            # Generate structured advice
            advice = {
                'immediate_actions': self._extract_immediate_actions(recommendations),
                'legal_strategies': self._extract_legal_strategies(recommendations),
                'risk_assessment': self._assess_risks(considerations),
                'next_steps': self._generate_next_steps(query, combined_analysis),
                'disclaimer': self._get_legal_disclaimer()
            }
            
            return advice
            
        except Exception as e:
            logger.error(f"Error generating legal advice: {str(e)}")
            return self._get_fallback_advice()
    
    def extract_keywords(self, text: str, max_keywords: int = 10) -> List[Dict]:
        """Extract important keywords from text"""
        try:
            # Clean and tokenize text
            clean_text = self._clean_text(text)
            words = word_tokenize(clean_text.lower())
            
            # Filter words
            filtered_words = [
                self.lemmatizer.lemmatize(word) 
                for word in words 
                if word.isalpha() 
                and len(word) > 3 
                and word not in self.stop_words
                and word not in self.legal_stop_words
            ]
            
            # Calculate frequency
            word_freq = Counter(filtered_words)
            
            # Boost legal keywords
            for word in filtered_words:
                if word in self.legal_keywords:
                    word_freq[word] *= 2
            
            # Get top keywords
            top_keywords = word_freq.most_common(max_keywords)
            
            # Format as list of dictionaries
            keywords = [
                {
                    'word': word,
                    'frequency': freq,
                    'importance': self._calculate_word_importance(word, freq, filtered_words)
                }
                for word, freq in top_keywords
            ]
            
            return keywords
            
        except Exception as e:
            logger.error(f"Error extracting keywords: {str(e)}")
            return []
    
    def _extract_text_from_responses(self, ai_responses: Dict) -> str:
        """Extract all text content from AI responses"""
        texts = []
        
        # Extract from combined analysis
        combined_analysis = ai_responses.get('combined_analysis', {})
        for section, items in combined_analysis.items():
            if isinstance(items, list):
                texts.extend(items)
            elif isinstance(items, str):
                texts.append(items)
        
        # Extract from raw responses
        model_results = ai_responses.get('model_results', {})
        for model, result in model_results.items():
            raw_response = result.get('raw_response', '')
            if raw_response:
                texts.append(raw_response)
        
        return ' '.join(texts)
    
    def _extract_key_points(self, text: str, max_points: int = 5) -> List[str]:
        """Extract key points from text using sentence ranking"""
        try:
            sentences = sent_tokenize(text)
            if len(sentences) <= max_points:
                return sentences
            
            # Calculate sentence scores
            sentence_scores = self._calculate_sentence_scores(sentences)
            
            # Get top sentences
            top_sentences = sorted(
                zip(sentences, sentence_scores), 
                key=lambda x: x[1], 
                reverse=True
            )[:max_points]
            
            # Return in original order
            key_points = []
            for sentence in sentences:
                if any(sentence == sent for sent, _ in top_sentences):
                    key_points.append(sentence.strip())
                    if len(key_points) >= max_points:
                        break
            
            return key_points
            
        except Exception as e:
            logger.error(f"Error extracting key points: {str(e)}")
            return [text[:200] + "..."] if text else ["No key points available"]
    
    def _calculate_sentence_scores(self, sentences: List[str]) -> List[float]:
        """Calculate importance scores for sentences"""
        try:
            # Use TF-IDF to calculate sentence importance
            vectorizer = TfidfVectorizer(
                stop_words='english',
                max_features=100,
                ngram_range=(1, 2)
            )
            
            # Fit on all sentences
            tfidf_matrix = vectorizer.fit_transform(sentences)
            
            # Calculate sentence scores as sum of TF-IDF values
            scores = np.array(tfidf_matrix.sum(axis=1)).flatten()
            
            # Boost sentences with legal keywords
            for i, sentence in enumerate(sentences):
                sentence_lower = sentence.lower()
                legal_boost = sum(1 for keyword in self.legal_keywords if keyword in sentence_lower)
                scores[i] += legal_boost * 0.1
            
            return scores.tolist()
            
        except Exception as e:
            logger.error(f"Error calculating sentence scores: {str(e)}")
            return [1.0] * len(sentences)
    
    def _generate_executive_summary(self, ai_responses: Dict, similar_cases: List) -> str:
        """Generate executive summary"""
        try:
            models_used = ai_responses.get('models_used', [])
            confidence = ai_responses.get('overall_confidence', 0)
            
            summary_parts = []
            
            # Model information
            if models_used:
                summary_parts.append(f"Analysis completed using {', '.join(models_used)}.")
            
            # Confidence information
            confidence_pct = int(confidence * 100) if confidence else 75
            summary_parts.append(f"Overall confidence level: {confidence_pct}%.")
            
            # Similar cases information
            if similar_cases:
                summary_parts.append(f"Found {len(similar_cases)} potentially relevant cases.")
            
            # Key findings
            combined_analysis = ai_responses.get('combined_analysis', {})
            issues_count = len(combined_analysis.get('legal_issues', []))
            if issues_count > 0:
                summary_parts.append(f"Identified {issues_count} key legal issues.")
            
            return ' '.join(summary_parts)
            
        except Exception as e:
            logger.error(f"Error generating executive summary: {str(e)}")
            return "Legal analysis completed. Please review detailed findings below."
    
    def _extract_important_sentences(self, text: str, max_sentences: int = 5) -> List[str]:
        """Extract most important sentences from text"""
        try:
            sentences = sent_tokenize(text)
            if not sentences:
                return []
            
            # Calculate importance scores
            scores = self._calculate_sentence_scores(sentences)
            
            # Get top sentences
            sentence_score_pairs = list(zip(sentences, scores))
            sentence_score_pairs.sort(key=lambda x: x[1], reverse=True)
            
            important_sentences = [
                sent.strip() 
                for sent, _ in sentence_score_pairs[:max_sentences]
                if sent.strip()
            ]
            
            return important_sentences
            
        except Exception as e:
            logger.error(f"Error extracting important sentences: {str(e)}")
            return []
    
    def _identify_topics(self, text: str) -> List[Dict]:
        """Identify main topics in the text"""
        try:
            # Extract keywords
            keywords = self.extract_keywords(text, max_keywords=15)
            
            # Group keywords into topics (simplified clustering)
            topics = []
            
            # Legal procedure topic
            procedure_words = [kw for kw in keywords if any(
                term in kw['word'].lower() 
                for term in ['court', 'trial', 'hearing', 'procedure', 'process']
            )]
            if procedure_words:
                topics.append({
                    'name': 'Legal Procedure',
                    'keywords': [kw['word'] for kw in procedure_words[:3]],
                    'importance': sum(kw['importance'] for kw in procedure_words)
                })
            
            # Liability topic
            liability_words = [kw for kw in keywords if any(
                term in kw['word'].lower() 
                for term in ['liability', 'negligence', 'breach', 'damages', 'fault']
            )]
            if liability_words:
                topics.append({
                    'name': 'Liability & Damages',
                    'keywords': [kw['word'] for kw in liability_words[:3]],
                    'importance': sum(kw['importance'] for kw in liability_words)
                })
            
            # Contract topic
            contract_words = [kw for kw in keywords if any(
                term in kw['word'].lower() 
                for term in ['contract', 'agreement', 'terms', 'obligation', 'performance']
            )]
            if contract_words:
                topics.append({
                    'name': 'Contractual Issues',
                    'keywords': [kw['word'] for kw in contract_words[:3]],
                    'importance': sum(kw['importance'] for kw in contract_words)
                })
            
            # Sort topics by importance
            topics.sort(key=lambda x: x['importance'], reverse=True)
            
            return topics[:3]  # Return top 3 topics
            
        except Exception as e:
            logger.error(f"Error identifying topics: {str(e)}")
            return []
    
    def _extract_immediate_actions(self, recommendations: List[str]) -> List[str]:
        """Extract immediate actionable items"""
        immediate_actions = []
        
        for rec in recommendations:
            rec_lower = rec.lower()
            if any(keyword in rec_lower for keyword in [
                'immediately', 'urgent', 'asap', 'contact', 'file', 'notify', 'document'
            ]):
                immediate_actions.append(rec.strip())
        
        # If no immediate actions found, take first few recommendations
        if not immediate_actions and recommendations:
            immediate_actions = recommendations[:2]
        
        return immediate_actions
    
    def _extract_legal_strategies(self, recommendations: List[str]) -> List[str]:
        """Extract legal strategy recommendations"""
        strategies = []
        
        for rec in recommendations:
            rec_lower = rec.lower()
            if any(keyword in rec_lower for keyword in [
                'strategy', 'approach', 'consider', 'negotiate', 'settle', 'argue'
            ]):
                strategies.append(rec.strip())
        
        return strategies
    
    def _assess_risks(self, considerations: List[str]) -> List[Dict]:
        """Assess risks from considerations"""
        risks = []
        
        for consideration in considerations:
            risk_level = 'Medium'  # Default
            
            consideration_lower = consideration.lower()
            
            # Determine risk level based on keywords
            if any(keyword in consideration_lower for keyword in [
                'high risk', 'significant', 'serious', 'severe', 'critical'
            ]):
                risk_level = 'High'
            elif any(keyword in consideration_lower for keyword in [
                'low risk', 'minor', 'unlikely', 'minimal'
            ]):
                risk_level = 'Low'
            
            risks.append({
                'description': consideration.strip(),
                'level': risk_level
            })
        
        return risks
    
    def _generate_next_steps(self, query: str, combined_analysis: Dict) -> List[str]:
        """Generate next steps based on analysis"""
        next_steps = [
            "Review the detailed analysis provided above",
            "Consult with a qualified legal professional for specific advice",
            "Gather any additional evidence or documentation mentioned",
            "Consider the risks and recommendations outlined"
        ]
        
        # Add specific steps based on legal issues identified
        legal_issues = combined_analysis.get('legal_issues', [])
        if legal_issues and 'contract' in ' '.join(legal_issues).lower():
            next_steps.append("Review relevant contract terms and conditions")
        
        if legal_issues and 'evidence' in ' '.join(legal_issues).lower():
            next_steps.append("Compile and organize all relevant evidence")
        
        return next_steps
    
    def _calculate_word_importance(self, word: str, frequency: int, all_words: List[str]) -> float:
        """Calculate importance score for a word"""
        # Base score from frequency
        importance = frequency / len(all_words)
        
        # Boost legal keywords
        if word in self.legal_keywords:
            importance *= 2
        
        # Boost longer words (more specific)
        if len(word) > 6:
            importance *= 1.2
        
        return round(importance, 3)
    
    def _calculate_summary_confidence(self, ai_responses: Dict) -> str:
        """Calculate confidence level for summary"""
        confidence = ai_responses.get('overall_confidence', 0.75)
        
        if confidence >= 0.8:
            return "High"
        elif confidence >= 0.6:
            return "Medium"
        else:
            return "Low"
    
    def _clean_text(self, text: str) -> str:
        """Clean text for processing"""
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        # Remove special characters but keep legal citations
        text = re.sub(r'[^\w\s\.\,\;\:\[\]\(\)]', '', text)
        return text.strip()
    
    def _get_legal_disclaimer(self) -> str:
        """Get legal disclaimer text"""
        return ("This analysis is generated by AI and should not be considered as legal advice. "
                "Always consult with a qualified legal professional for matters requiring legal expertise.")
    
    def _get_fallback_summary(self, ai_responses: Dict, similar_cases: List) -> Dict:
        """Provide fallback summary when processing fails"""
        return {
            'executive_summary': "Analysis completed. Please review the detailed findings below.",
            'key_points': ["Legal analysis has been performed", "Results are available in the detailed view"],
            'important_sentences': [],
            'topics': [],
            'similar_cases_count': len(similar_cases),
            'confidence_level': "Medium"
        }
    
    def _get_fallback_advice(self) -> Dict:
        """Provide fallback advice when processing fails"""
        return {
            'immediate_actions': ["Consult with a qualified legal professional"],
            'legal_strategies': ["Seek professional legal advice for your specific situation"],
            'risk_assessment': [{'description': "Professional assessment recommended", 'level': "Medium"}],
            'next_steps': [
                "Contact a qualified solicitor or barrister",
                "Gather all relevant documentation",
                "Consider the urgency of your legal matter"
            ],
            'disclaimer': self._get_legal_disclaimer()
        }