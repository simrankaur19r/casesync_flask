"""
Input validation utilities for CaseSync application
"""

import re
import logging
from typing import Dict, List, Optional
from config import Config

logger = logging.getLogger(__name__)

class InputValidator:
    """Validator for user inputs and legal queries"""
    
    def __init__(self):
        self.config = Config()
        self.min_query_length = self.config.MIN_QUERY_LENGTH
        self.max_query_length = self.config.MAX_QUERY_LENGTH
        
        # Potentially harmful patterns to detect
        self.harmful_patterns = [
            r'<script\b[^<]*(?:(?!<\/script>)<[^<]*)*<\/script>',  # Script tags
            r'javascript:',  # JavaScript URLs
            r'on\w+\s*=',  # Event handlers
            r'eval\s*\(',  # Eval functions
            r'exec\s*\(',  # Exec functions
        ]
        
        # Legal-specific validation patterns
        self.legal_indicators = [
            'contract', 'agreement', 'liability', 'negligence', 'breach', 'damages',
            'tort', 'criminal', 'civil', 'court', 'judge', 'lawyer', 'solicitor',
            'legal', 'law', 'statute', 'regulation', 'precedent', 'case', 'claim'
        ]
    
    def validate_query(self, query: str) -> bool:
        """
        Validate legal query input
        
        Args:
            query (str): The legal query to validate
            
        Returns:
            bool: True if query is valid, False otherwise
        """
        try:
            if not query or not isinstance(query, str):
                logger.warning("Query is None or not a string")
                return False
            
            # Check length constraints
            query = query.strip()
            if len(query) < self.min_query_length:
                logger.warning(f"Query too short: {len(query)} characters")
                return False
            
            if len(query) > self.max_query_length:
                logger.warning(f"Query too long: {len(query)} characters")
                return False
            
            # Check for potentially harmful content (but be less strict)
            if self._contains_harmful_content(query):
                logger.warning("Query contains potentially harmful content")
                return False
            
            # Remove the legal-related check as it's too restrictive
            # Legal queries can be about many topics
            logger.info("Query validation passed")
            return True
            
        except Exception as e:
            logger.error(f"Error validating query: {str(e)}")
            return False
    
    def validate_case_type(self, case_type: str) -> bool:
        """Validate case type selection"""
        if not case_type or not isinstance(case_type, str):
            return False
        
        valid_case_types = self.config.CASE_TYPES
        return case_type.lower() in [ct.lower() for ct in valid_case_types]
    
    def validate_jurisdiction(self, jurisdiction: str) -> bool:
        """Validate jurisdiction selection"""
        if not jurisdiction or not isinstance(jurisdiction, str):
            return False
        
        valid_jurisdictions = self.config.SUPPORTED_JURISDICTIONS
        return jurisdiction.lower() in [j.lower() for j in valid_jurisdictions]
    
    def sanitize_input(self, input_text: str) -> str:
        """
        Sanitize user input by removing potentially harmful content
        
        Args:
            input_text (str): Raw input text
            
        Returns:
            str: Sanitized input text
        """
        try:
            if not input_text:
                return ""
            
            # Remove HTML tags
            sanitized = re.sub(r'<[^>]+>', '', input_text)
            
            # Remove potentially harmful patterns
            for pattern in self.harmful_patterns:
                sanitized = re.sub(pattern, '', sanitized, flags=re.IGNORECASE)
            
            # Clean up extra whitespace
            sanitized = re.sub(r'\s+', ' ', sanitized).strip()
            
            # Limit length
            if len(sanitized) > self.max_query_length:
                sanitized = sanitized[:self.max_query_length] + "..."
            
            return sanitized
            
        except Exception as e:
            logger.error(f"Error sanitizing input: {str(e)}")
            return ""
    
    def validate_api_input(self, data: Dict) -> Dict:
        """
        Validate API request data
        
        Args:
            data (Dict): Request data dictionary
            
        Returns:
            Dict: Validation result with success status and errors
        """
        validation_result = {
            "valid": True,
            "errors": [],
            "warnings": []
        }
        
        try:
            # Check required fields
            if "query" not in data:
                validation_result["errors"].append("Missing required field: query")
                validation_result["valid"] = False
                return validation_result
            
            # Validate query
            if not self.validate_query(data["query"]):
                validation_result["errors"].append("Invalid query format or content")
                validation_result["valid"] = False
            
            # Validate optional fields
            if "case_type" in data and not self.validate_case_type(data["case_type"]):
                validation_result["warnings"].append("Invalid case_type, using default")
                data["case_type"] = "general"
            
            if "jurisdiction" in data and not self.validate_jurisdiction(data["jurisdiction"]):
                validation_result["warnings"].append("Invalid jurisdiction, using default")
                data["jurisdiction"] = "uk"
            
            # Check for additional unexpected fields
            expected_fields = {"query", "case_type", "jurisdiction"}
            unexpected_fields = set(data.keys()) - expected_fields
            if unexpected_fields:
                validation_result["warnings"].append(
                    f"Unexpected fields ignored: {', '.join(unexpected_fields)}"
                )
            
            return validation_result
            
        except Exception as e:
            logger.error(f"Error validating API input: {str(e)}")
            validation_result["valid"] = False
            validation_result["errors"].append("Internal validation error")
            return validation_result
    
    def _contains_harmful_content(self, text: str) -> bool:
        """Check if text contains potentially harmful patterns"""
        try:
            text_lower = text.lower()
            
            # Check against harmful patterns
            for pattern in self.harmful_patterns:
                if re.search(pattern, text, re.IGNORECASE):
                    return True
            
            # Check for SQL injection patterns
            sql_patterns = [
                r'union\s+select', r'drop\s+table', r'delete\s+from',
                r'insert\s+into', r'update\s+set', r'alter\s+table'
            ]
            
            for pattern in sql_patterns:
                if re.search(pattern, text_lower):
                    return True
            
            # Check for excessive special characters (possible attack)
            special_char_ratio = len(re.findall(r'[^\w\s]', text)) / len(text) if text else 0
            if special_char_ratio > 0.3:
                return True
            
            return False
            
        except Exception as e:
            logger.error(f"Error checking harmful content: {str(e)}")
            return True  # Err on the side of caution
    
    def _appears_legal_related(self, text: str) -> bool:
        """Check if text appears to be legal-related"""
        try:
            text_lower = text.lower()
            
            # Count legal indicators
            legal_indicator_count = sum(
                1 for indicator in self.legal_indicators 
                if indicator in text_lower
            )
            
            # If text is short, be more lenient
            if len(text.split()) < 10:
                return legal_indicator_count >= 1
            
            # For longer text, require more indicators
            return legal_indicator_count >= 2
            
        except Exception as e:
            logger.error(f"Error checking legal relevance: {str(e)}")
            return True  # Default to accepting the query
    
    def validate_file_upload(self, file_data: bytes, filename: str) -> Dict:
        """
        Validate uploaded file data
        
        Args:
            file_data (bytes): File content
            filename (str): Original filename
            
        Returns:
            Dict: Validation result
        """
        validation_result = {
            "valid": True,
            "errors": [],
            "warnings": [],
            "file_info": {}
        }
        
        try:
            # Check file size (max 10MB for legal documents)
            max_size = 10 * 1024 * 1024  # 10MB
            if len(file_data) > max_size:
                validation_result["errors"].append(f"File too large: {len(file_data)} bytes")
                validation_result["valid"] = False
                return validation_result
            
            # Check filename
            if not filename or len(filename) > 255:
                validation_result["errors"].append("Invalid filename")
                validation_result["valid"] = False
                return validation_result
            
            # Check file extension
            allowed_extensions = {'.txt', '.pdf', '.doc', '.docx', '.rtf'}
            file_extension = '.' + filename.split('.')[-1].lower() if '.' in filename else ''
            
            if file_extension not in allowed_extensions:
                validation_result["errors"].append(
                    f"Unsupported file type: {file_extension}"
                )
                validation_result["valid"] = False
                return validation_result
            
            # Basic content validation
            validation_result["file_info"] = {
                "size": len(file_data),
                "extension": file_extension,
                "filename": filename
            }
            
            # Check for executable content in filename
            dangerous_extensions = {'.exe', '.bat', '.cmd', '.com', '.scr', '.js', '.vbs'}
            if file_extension in dangerous_extensions:
                validation_result["errors"].append("Potentially dangerous file type")
                validation_result["valid"] = False
            
            return validation_result
            
        except Exception as e:
            logger.error(f"Error validating file upload: {str(e)}")
            validation_result["valid"] = False
            validation_result["errors"].append("File validation error")
            return validation_result
    
    def get_validation_summary(self) -> Dict:
        """Get summary of validation rules and limits"""
        return {
            "query_limits": {
                "min_length": self.min_query_length,
                "max_length": self.max_query_length
            },
            "supported_case_types": self.config.CASE_TYPES,
            "supported_jurisdictions": self.config.SUPPORTED_JURISDICTIONS,
            "file_upload": {
                "max_size_mb": 10,
                "allowed_extensions": ['.txt', '.pdf', '.doc', '.docx', '.rtf']
            },
            "security_features": [
                "XSS prevention",
                "SQL injection detection", 
                "Harmful content filtering",
                "File type validation"
            ]
        }