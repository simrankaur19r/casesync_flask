"""
AI Service for integrating with OpenAI GPT-4o and Google Gemini APIs
"""

import openai
import google.generativeai as genai
import time
import logging
from typing import Dict, List, Optional
import json
import traceback
from config import Config

logger = logging.getLogger(__name__)

class AIService:
    """Service for AI model integration"""
    
    def __init__(self):
        self.config = Config()
        self._initialize_clients()
        
    def _initialize_clients(self):
        """Initialize API clients"""
        try:
            # Initialize OpenAI client
            if self.config.OPENAI_API_KEY:
                openai.api_key = self.config.OPENAI_API_KEY
                self.openai_client = openai
            else:
                logger.error("OpenAI API key not found")
                self.openai_client = None
                
            # Initialize Gemini client
            if self.config.GOOGLE_API_KEY:
                genai.configure(api_key=self.config.GOOGLE_API_KEY)
                self.gemini_model = genai.GenerativeModel(self.config.GEMINI_MODEL)
            else:
                logger.warning("Google API key not found - Gemini features disabled")
                self.gemini_model = None
                
        except Exception as e:
            logger.error(f"Error initializing AI clients: {str(e)}")
            
    def get_legal_analysis(self, query: str, case_type: str, jurisdiction: str) -> Dict:
        """
        Get comprehensive legal analysis from AI models
        """
        start_time = time.time()
        
        try:
            # Prepare context-aware prompt
            legal_prompt = self._create_legal_prompt(query, case_type, jurisdiction)
            
            # Get analysis from GPT-4o
            gpt_analysis = self._get_gpt_analysis(legal_prompt)
            
            # Get analysis from Gemini (if available)
            gemini_analysis = self._get_gemini_analysis(legal_prompt) if self.gemini_model else None
            
            # Calculate processing time
            processing_time = round(time.time() - start_time, 2)
            
            # Combine and structure results
            results = self._combine_analyses(gpt_analysis, gemini_analysis, processing_time)
            
            return results
            
        except Exception as e:
            logger.error(f"Error in get_legal_analysis: {str(e)}\n{traceback.format_exc()}")
            return self._get_fallback_response(query, str(e))
    
    def _create_legal_prompt(self, query: str, case_type: str, jurisdiction: str) -> str:
        """Create context-aware legal prompt"""
        
        system_prompt = self.config.SYSTEM_PROMPTS['legal_analysis']
        
        context_prompt = f"""
{system_prompt}

QUERY CONTEXT:
- Case Type: {case_type.title()}
- Jurisdiction: {jurisdiction.upper()}
- Legal Query: {query}

Please provide a comprehensive legal analysis considering the specific case type and jurisdiction.
"""
        
        return context_prompt
    
    def _get_gpt_analysis(self, prompt: str) -> Dict:
        """Get analysis from GPT-4o"""
        try:
            if not self.openai_client:
                return {"error": "OpenAI client not initialized"}
            
            response = self.openai_client.chat.completions.create(
                model=self.config.GPT_MODEL,
                messages=[
                    {"role": "system", "content": "You are an expert legal research assistant."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=self.config.MAX_TOKENS,
                temperature=self.config.TEMPERATURE,
                top_p=0.9,
                frequency_penalty=0.1,
                presence_penalty=0.1
            )
            
            analysis_text = response.choices[0].message.content.strip()
            
            # Parse structured response
            structured_analysis = self._parse_legal_analysis(analysis_text)
            
            return {
                "model": "GPT-4o",
                "analysis": structured_analysis,
                "raw_response": analysis_text,
                "tokens_used": response.usage.total_tokens,
                "confidence": self._calculate_gpt_confidence(response),
                "status": "success"
            }
            
        except Exception as e:
            logger.error(f"GPT-4o API error: {str(e)}")
            return {
                "model": "GPT-4o",
                "error": str(e),
                "status": "error"
            }
    
    def _get_gemini_analysis(self, prompt: str) -> Dict:
        """Get analysis from Gemini"""
        try:
            if not self.gemini_model:
                return {"error": "Gemini client not initialized"}
            
            response = self.gemini_model.generate_content(
                prompt,
                generation_config=genai.types.GenerationConfig(
                    temperature=self.config.TEMPERATURE,
                    max_output_tokens=self.config.MAX_TOKENS,
                    top_p=0.9,
                    top_k=40
                )
            )
            
            if response.text:
                analysis_text = response.text.strip()
                structured_analysis = self._parse_legal_analysis(analysis_text)
                
                return {
                    "model": "Gemini-Pro",
                    "analysis": structured_analysis,
                    "raw_response": analysis_text,
                    "confidence": 0.8,  # Default confidence for Gemini
                    "status": "success"
                }
            else:
                return {
                    "model": "Gemini-Pro",
                    "error": "No response generated",
                    "status": "error"
                }
                
        except Exception as e:
            logger.error(f"Gemini API error: {str(e)}")
            return {
                "model": "Gemini-Pro",
                "error": str(e),
                "status": "error"
            }
    
    def _parse_legal_analysis(self, text: str) -> Dict:
        """Parse AI response into structured legal analysis"""
        try:
            # Initialize structure
            analysis = {
                "legal_issues": [],
                "legal_principles": [],
                "precedents": [],
                "recommendations": [],
                "considerations": []
            }
            
            # Split text into sections
            lines = text.split('\n')
            current_section = None
            
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                    
                # Identify sections
                line_lower = line.lower()
                if 'legal issue' in line_lower or 'key issue' in line_lower:
                    current_section = 'legal_issues'
                elif 'legal principle' in line_lower or 'principle' in line_lower:
                    current_section = 'legal_principles'
                elif 'precedent' in line_lower or 'case' in line_lower:
                    current_section = 'precedents'
                elif 'recommendation' in line_lower or 'action' in line_lower:
                    current_section = 'recommendations'
                elif 'consideration' in line_lower or 'risk' in line_lower:
                    current_section = 'considerations'
                elif line.startswith(('1.', '2.', '3.', '4.', '5.', '-', '•')):
                    # Extract numbered or bulleted items
                    item = line.lstrip('0123456789.- •').strip()
                    if current_section and item:
                        analysis[current_section].append(item)
                        
            # If no structure found, put everything in considerations
            if not any(analysis.values()):
                analysis['considerations'] = [text]
                
            return analysis
            
        except Exception as e:
            logger.error(f"Error parsing legal analysis: {str(e)}")
            return {"considerations": [text]}
    
    def _calculate_gpt_confidence(self, response) -> float:
        """Calculate confidence score for GPT response"""
        try:
            # Base confidence
            confidence = 0.7
            
            # Adjust based on response length (longer = more confident)
            text_length = len(response.choices[0].message.content)
            if text_length > 1000:
                confidence += 0.1
            elif text_length < 200:
                confidence -= 0.1
                
            # Adjust based on tokens used vs requested
            if hasattr(response, 'usage'):
                token_ratio = response.usage.total_tokens / self.config.MAX_TOKENS
                if token_ratio > 0.8:
                    confidence += 0.1
                    
            return min(max(confidence, 0.0), 1.0)
            
        except:
            return 0.7
    
    def _combine_analyses(self, gpt_result: Dict, gemini_result: Dict, processing_time: float) -> Dict:
        """Combine analyses from multiple AI models"""
        
        combined = {
            "processing_time": f"{processing_time}s",
            "models_used": [],
            "combined_analysis": {
                "legal_issues": [],
                "legal_principles": [],
                "precedents": [],
                "recommendations": [],
                "considerations": []
            },
            "model_results": {},
            "overall_confidence": 0.0,
            "model_consistency": 0.0
        }
        
        # Process GPT results
        if gpt_result.get("status") == "success":
            combined["models_used"].append("GPT-4o")
            combined["model_results"]["gpt4"] = gpt_result
            combined["gpt4_confidence"] = gpt_result.get("confidence", 0.7)
            
            # Add GPT analysis to combined
            gpt_analysis = gpt_result.get("analysis", {})
            for key in combined["combined_analysis"]:
                combined["combined_analysis"][key].extend(gpt_analysis.get(key, []))
        
        # Process Gemini results (if available)
        if gemini_result and gemini_result.get("status") == "success":
            combined["models_used"].append("Gemini-Pro")
            combined["model_results"]["gemini"] = gemini_result
            
            # Add Gemini analysis to combined (avoiding duplicates)
            gemini_analysis = gemini_result.get("analysis", {})
            for key in combined["combined_analysis"]:
                for item in gemini_analysis.get(key, []):
                    if item not in combined["combined_analysis"][key]:
                        combined["combined_analysis"][key].append(item)
        
        # Calculate overall confidence and consistency
        confidences = []
        if "gpt4" in combined["model_results"]:
            confidences.append(combined["model_results"]["gpt4"].get("confidence", 0.7))
        if "gemini" in combined["model_results"]:
            confidences.append(combined["model_results"]["gemini"].get("confidence", 0.8))
            
        if confidences:
            combined["overall_confidence"] = sum(confidences) / len(confidences)
            combined["model_consistency"] = self._calculate_consistency(combined["model_results"])
        
        return combined
    
    def _calculate_consistency(self, model_results: Dict) -> float:
        """Calculate consistency between model responses"""
        try:
            if len(model_results) < 2:
                return 1.0
                
            # Simple consistency check based on response lengths
            lengths = []
            for model, result in model_results.items():
                if result.get("status") == "success":
                    text = result.get("raw_response", "")
                    lengths.append(len(text))
            
            if len(lengths) < 2:
                return 0.8
                
            # Calculate coefficient of variation
            mean_length = sum(lengths) / len(lengths)
            variance = sum((l - mean_length) ** 2 for l in lengths) / len(lengths)
            
            if mean_length == 0:
                return 0.5
                
            cv = (variance ** 0.5) / mean_length
            consistency = max(0.0, 1.0 - cv)
            
            return min(consistency, 1.0)
            
        except:
            return 0.8
    
    def _get_fallback_response(self, query: str, error: str) -> Dict:
        """Provide fallback response when AI services fail"""
        return {
            "processing_time": "N/A",
            "models_used": [],
            "combined_analysis": {
                "legal_issues": ["Analysis temporarily unavailable"],
                "legal_principles": ["Please consult with a qualified legal professional"],
                "precedents": [],
                "recommendations": ["Seek professional legal advice for this matter"],
                "considerations": [f"Service error: {error}"]
            },
            "model_results": {},
            "overall_confidence": 0.0,
            "model_consistency": 0.0,
            "status": "error",
            "error": error
        }
    
    def check_health(self) -> bool:
        """Check if AI services are available"""
        try:
            if self.openai_client:
                # Simple test to verify API key works
                test_response = self.openai_client.chat.completions.create(
                    model=self.config.GPT_MODEL,
                    messages=[{"role": "user", "content": "Test"}],
                    max_tokens=10
                )
                return True
            return False
        except:
            return False