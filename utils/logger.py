"""
Logging configuration for CaseSync application
"""

import logging
import logging.handlers
import os
from datetime import datetime
from config import Config

def setup_logger(name: str = 'casesync') -> logging.Logger:
    """
    Set up and configure logger for the application
    
    Args:
        name (str): Logger name
        
    Returns:
        logging.Logger: Configured logger instance
    """
    config = Config()
    
    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, config.LOG_LEVEL))
    
    # Prevent duplicate handlers
    if logger.handlers:
        return logger
    
    # Create formatters
    detailed_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s'
    )
    
    simple_formatter = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s'
    )
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(simple_formatter)
    logger.addHandler(console_handler)
    
    # File handler (if log directory exists or can be created)
    try:
        log_dir = os.path.dirname(config.LOG_FILE)
        if log_dir and not os.path.exists(log_dir):
            os.makedirs(log_dir, exist_ok=True)
        
        file_handler = logging.handlers.RotatingFileHandler(
            config.LOG_FILE,
            maxBytes=10*1024*1024,  # 10MB
            backupCount=5
        )
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(detailed_formatter)
        logger.addHandler(file_handler)
        
    except (OSError, PermissionError) as e:
        logger.warning(f"Could not set up file logging: {e}")
    
    # Error handler for critical errors
    if config.LOG_LEVEL == 'DEBUG':
        error_handler = logging.StreamHandler()
        error_handler.setLevel(logging.ERROR)
        error_handler.setFormatter(detailed_formatter)
        logger.addHandler(error_handler)
    
    return logger

class LoggerMixin:
    """Mixin class to add logging capability to other classes"""
    
    @property
    def logger(self):
        """Get logger instance for the class"""
        if not hasattr(self, '_logger'):
            self._logger = logging.getLogger(f'casesync.{self.__class__.__name__}')
        return self._logger

def log_api_call(func):
    """Decorator to log API calls"""
    def wrapper(*args, **kwargs):
        logger = logging.getLogger('casesync.api')
        
        # Log the API call
        logger.info(f"API call: {func.__name__}")
        
        start_time = datetime.now()
        try:
            result = func(*args, **kwargs)
            end_time = datetime.now()
            duration = (end_time - start_time).total_seconds()
            
            logger.info(f"API call {func.__name__} completed in {duration:.2f}s")
            return result
            
        except Exception as e:
            end_time = datetime.now()
            duration = (end_time - start_time).total_seconds()
            
            logger.error(f"API call {func.__name__} failed after {duration:.2f}s: {str(e)}")
            raise
    
    return wrapper

def log_user_action(action: str, user_id: str = None, details: dict = None):
    """Log user actions for audit trail"""
    logger = logging.getLogger('casesync.audit')
    
    log_entry = {
        'timestamp': datetime.now().isoformat(),
        'action': action,
        'user_id': user_id or 'anonymous',
        'details': details or {}
    }
    
    logger.info(f"User action: {log_entry}")

def log_security_event(event_type: str, details: dict = None, severity: str = 'INFO'):
    """Log security-related events"""
    logger = logging.getLogger('casesync.security')
    
    log_entry = {
        'timestamp': datetime.now().isoformat(),
        'event_type': event_type,
        'severity': severity,
        'details': details or {}
    }
    
    log_level = getattr(logging, severity.upper(), logging.INFO)
    logger.log(log_level, f"Security event: {log_entry}")

# Configure root logger
setup_logger()