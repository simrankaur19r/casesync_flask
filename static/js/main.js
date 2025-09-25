/**
 * CaseSync - Main JavaScript File
 * Provides client-side functionality for the legal research application
 */
'use strict';

// Global CaseSync object to avoid namespace pollution
const CaseSync = {
    // Configuration
    config: {
        maxQueryLength: 2000,
        minQueryLength: 10,
        debounceDelay: 300
    },
    
    // State management
    state: {
        currentQuery: '',
        isProcessing: false,
        queryHistory: []
    },
    
    // Initialize the application
    init: function() {
        this.bindEvents();
        this.loadQueryHistory();
        this.initializeTooltips();
        console.log('CaseSync initialized successfully');
    },
    
    // Bind all event listeners
    bindEvents: function() {
        // Query form events - CRITICAL: DO NOT PREVENT DEFAULT
        const queryForm = document.getElementById('queryForm');
        if (queryForm) {
            queryForm.addEventListener('submit', this.handleFormSubmit.bind(this));
            queryForm.addEventListener('reset', this.handleFormReset.bind(this));
        }
        
        // Query textarea events
        const queryTextarea = document.getElementById('legal_query');
        if (queryTextarea) {
            queryTextarea.addEventListener('input', this.debounce(this.handleQueryInput.bind(this), this.config.debounceDelay));
            queryTextarea.addEventListener('paste', this.handleQueryPaste.bind(this));
        }
        
        // Case type and jurisdiction change events
        const caseTypeSelect = document.getElementById('case_type');
        const jurisdictionSelect = document.getElementById('jurisdiction');
        
        if (caseTypeSelect) {
            caseTypeSelect.addEventListener('change', this.handleCaseTypeChange.bind(this));
        }
        
        if (jurisdictionSelect) {
            jurisdictionSelect.addEventListener('change', this.handleJurisdictionChange.bind(this));
        }
        
        // Sample query buttons
        document.querySelectorAll('.sample-query-btn').forEach(btn => {
            btn.addEventListener('click', this.handleSampleQueryClick.bind(this));
        });
        
        // Global error handling
        window.addEventListener('error', this.handleGlobalError.bind(this));
        
        // Page visibility change
        document.addEventListener('visibilitychange', this.handleVisibilityChange.bind(this));
    },
    
    // Handle form submission - FIXED: Allow normal submission
    handleFormSubmit: function(e) {
        console.log('CaseSync form submit handler called');
        
        const formData = new FormData(e.target);
        const query = formData.get('legal_query')?.trim() || '';
        
        console.log('Form data check:', {
            query: query,
            length: query.length,
            caseType: formData.get('case_type'),
            jurisdiction: formData.get('jurisdiction')
        });
        
        // Only prevent submission if validation fails
        if (!query || query.length < this.config.minQueryLength) {
            console.log('Validation failed, preventing submission');
            e.preventDefault();
            this.showNotification('Please enter at least 10 characters for your legal query', 'error');
            return false;
        }
        
        if (query.length > this.config.maxQueryLength) {
            console.log('Query too long, preventing submission');
            e.preventDefault();
            this.showNotification('Query is too long. Please keep it under 2000 characters', 'error');
            return false;
        }
        
        // Validation passed - allow form to submit normally
        console.log('Validation passed, allowing form submission');
        this.setProcessingState(true);
        this.addToHistory({
            query: query,
            caseType: formData.get('case_type'),
            jurisdiction: formData.get('jurisdiction'),
            timestamp: new Date().toISOString()
        });
        
        // DO NOT call preventDefault() - let form submit naturally
        return true;
    },
    
    // Handle form reset
    handleFormReset: function(e) {
        this.state.isProcessing = false;
        setTimeout(() => {
            this.updateCharacterCount(0);
            document.getElementById('legal_query')?.focus();
        }, 50);
    },
    
    // Handle query input with debouncing
    handleQueryInput: function(e) {
        const query = e.target.value;
        const length = query.length;
        
        this.updateCharacterCount(length);
        this.validateQueryLength(length);
        this.state.currentQuery = query;
        this.saveDraft(query);
        this.updateValidationFeedback(query);
    },
    
    // Handle query paste events
    handleQueryPaste: function(e) {
        setTimeout(() => {
            const textarea = e.target;
            if (textarea.value.length > this.config.maxQueryLength) {
                textarea.value = textarea.value.substring(0, this.config.maxQueryLength);
                this.showNotification('Query truncated to maximum length', 'warning');
            }
            this.handleQueryInput(e);
        }, 10);
    },
    
    // Handle case type selection change
    handleCaseTypeChange: function(e) {
        const caseType = e.target.value;
        this.updateQueryPlaceholder(caseType);
    },
    
    // Handle jurisdiction selection change
    handleJurisdictionChange: function(e) {
        const jurisdiction = e.target.value;
        console.log('Jurisdiction changed to:', jurisdiction);
    },
    
    // Handle sample query button clicks
    handleSampleQueryClick: function(e) {
        e.preventDefault();
        
        const button = e.target.closest('button');
        if (!button) return;
        
        const card = button.closest('.card-body');
        const queryText = card.querySelector('.card-text').textContent.trim();
        const cleanQuery = queryText.replace(/"/g, '').trim();
        
        const textarea = document.getElementById('legal_query');
        if (textarea) {
            textarea.value = cleanQuery;
            textarea.dispatchEvent(new Event('input', { bubbles: true }));
            
            // Smooth scroll to form
            document.getElementById('queryForm')?.scrollIntoView({ 
                behavior: 'smooth', 
                block: 'start' 
            });
            
            // Visual feedback
            this.showButtonSuccess(button);
            
            // Focus textarea
            setTimeout(() => textarea.focus(), 500);
        }
    },
    
    // Update character count display
    updateCharacterCount: function(count) {
        const countElement = document.getElementById('charCount');
        if (countElement) {
            countElement.textContent = count;
            countElement.className = this.getCountColorClass(count);
        }
    },
    
    // Get appropriate CSS class for character count
    getCountColorClass: function(count) {
        if (count < this.config.minQueryLength) {
            return 'text-danger fw-bold';
        } else if (count > this.config.maxQueryLength * 0.9) {
            return 'text-warning fw-bold';
        } else {
            return 'text-success';
        }
    },
    
    // Validate query length in real-time
    validateQueryLength: function(length) {
        const textarea = document.getElementById('legal_query');
        const submitBtn = document.getElementById('analyzeBtn');
        
        if (!textarea) return;
        
        // Remove existing validation classes
        textarea.classList.remove('is-valid', 'is-invalid');
        
        if (length >= this.config.minQueryLength && length <= this.config.maxQueryLength) {
            textarea.classList.add('is-valid');
            if (submitBtn) submitBtn.disabled = this.state.isProcessing;
        } else if (length > 0) {
            textarea.classList.add('is-invalid');
            if (submitBtn) submitBtn.disabled = true;
        } else {
            if (submitBtn) submitBtn.disabled = true;
        }
    },
    
    // Set processing state
    setProcessingState: function(processing) {
        console.log('Setting processing state:', processing);
        this.state.isProcessing = processing;
        
        const submitBtn = document.getElementById('analyzeBtn');
        const btnText = submitBtn?.querySelector('.btn-text');
        const spinner = submitBtn?.querySelector('.spinner-border');
        
        if (processing) {
            if (submitBtn) {
                submitBtn.disabled = true;
                if (btnText) btnText.textContent = 'Analyzing...';
                if (spinner) spinner.classList.remove('d-none');
            }
        } else {
            if (submitBtn) {
                submitBtn.disabled = false;
                if (btnText) btnText.textContent = 'Analyze Legal Query';
                if (spinner) spinner.classList.add('d-none');
            }
        }
    },
    
    // Update query placeholder based on case type
    updateQueryPlaceholder: function(caseType) {
        const textarea = document.getElementById('legal_query');
        if (!textarea) return;
        
        const placeholders = {
            'criminal': 'Example: A defendant was charged with theft but claims they had permission to take the item. What defenses might be available?',
            'civil': 'Example: A contract dispute where one party claims the other breached the agreement. What remedies are available?',
            'employment': 'Example: An employee was dismissed without proper notice. Could this constitute unfair dismissal?',
            'contract': 'Example: A software company failed to deliver on time. What breach of contract remedies are available?',
            'general': 'Example: A solicitor disclosed confidential client information to a third party without consent. What legal principles apply?'
        };
        
        textarea.placeholder = placeholders[caseType] || placeholders['general'];
    },
    
    // Show button success animation
    showButtonSuccess: function(button) {
        const originalHTML = button.innerHTML;
        const originalClass = button.className;
        
        button.innerHTML = '<i class="fas fa-check me-1"></i>Added to Query';
        button.className = button.className.replace(/btn-outline-\w+/, 'btn-success');
        
        setTimeout(() => {
            button.innerHTML = originalHTML;
            button.className = originalClass;
        }, 2000);
    },
    
    // Show notification
    showNotification: function(message, type = 'info') {
        const notification = document.createElement('div');
        notification.className = `alert alert-${type === 'error' ? 'danger' : type} alert-dismissible fade show position-fixed`;
        notification.style.cssText = 'top: 20px; right: 20px; z-index: 10000; min-width: 300px;';
        
        const icon = type === 'error' ? 'exclamation-triangle' : 
                    type === 'success' ? 'check-circle' : 
                    type === 'warning' ? 'exclamation-triangle' : 'info-circle';
        
        notification.innerHTML = `
            <i class="fas fa-${icon} me-2"></i>
            ${message}
            <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
        `;
        
        document.body.appendChild(notification);
        
        setTimeout(() => {
            if (notification.parentNode) {
                notification.classList.remove('show');
                setTimeout(() => notification.remove(), 150);
            }
        }, 5000);
    },
    
    // Save query draft to localStorage
    saveDraft: function(query) {
        try {
            const draft = {
                query: query,
                timestamp: new Date().toISOString(),
                caseType: document.getElementById('case_type')?.value,
                jurisdiction: document.getElementById('jurisdiction')?.value
            };
            localStorage.setItem('casesync_draft', JSON.stringify(draft));
        } catch (e) {
            console.warn('Could not save draft:', e);
        }
    },
    
    // Add query to history
    addToHistory: function(queryData) {
        try {
            let history = JSON.parse(localStorage.getItem('casesync_history') || '[]');
            history.unshift(queryData);
            history = history.slice(0, 10);
            localStorage.setItem('casesync_history', JSON.stringify(history));
            this.state.queryHistory = history;
            console.log('Saved to history:', queryData.query.substring(0, 50));
        } catch (e) {
            console.warn('Could not save to history:', e);
        }
    },
    
    // Load query history
    loadQueryHistory: function() {
        try {
            const history = JSON.parse(localStorage.getItem('casesync_history') || '[]');
            this.state.queryHistory = history;
        } catch (e) {
            console.warn('Could not load query history:', e);
        }
    },
    
    // Update validation feedback
    updateValidationFeedback: function(query) {
        const feedbackElement = document.getElementById('query-feedback');
        if (!feedbackElement) return;
        
        const length = query.length;
        let feedback = '';
        let feedbackClass = '';
        
        if (length === 0) {
            feedback = 'Enter your legal query above';
            feedbackClass = 'text-muted';
        } else if (length < this.config.minQueryLength) {
            feedback = `Need ${this.config.minQueryLength - length} more characters`;
            feedbackClass = 'text-danger';
        } else if (length > this.config.maxQueryLength) {
            feedback = `${length - this.config.maxQueryLength} characters over limit`;
            feedbackClass = 'text-danger';
        } else {
            feedback = 'Query looks good!';
            feedbackClass = 'text-success';
        }
        
        feedbackElement.textContent = feedback;
        feedbackElement.className = `small mt-1 ${feedbackClass}`;
    },
    
    // Initialize tooltips
    initializeTooltips: function() {
        if (typeof bootstrap !== 'undefined' && bootstrap.Tooltip) {
            const tooltipTriggerList = [].slice.call(document.querySelectorAll('[data-bs-toggle="tooltip"]'));
            tooltipTriggerList.map(function (tooltipTriggerEl) {
                return new bootstrap.Tooltip(tooltipTriggerEl);
            });
        }
    },
    
    // Handle global errors
    handleGlobalError: function(event) {
        console.error('Global error:', event.error);
        
        if (event.filename && event.filename.includes('.js')) {
            return;
        }
        
        this.showNotification('An unexpected error occurred. Please try again.', 'error');
        
        if (this.state.isProcessing) {
            this.setProcessingState(false);
        }
    },
    
    // Handle page visibility changes
    handleVisibilityChange: function() {
        if (!document.hidden && this.state.isProcessing) {
            // Reset processing state if we come back to the page and it's stuck
            setTimeout(() => {
                if (this.state.isProcessing) {
                    console.log('Resetting stuck processing state');
                    this.setProcessingState(false);
                }
            }, 1000);
        }
    },
    
    // Debounce utility function
    debounce: function(func, wait) {
        let timeout;
        return function executedFunction(...args) {
            const later = () => {
                clearTimeout(timeout);
                func.apply(this, args);
            };
            clearTimeout(timeout);
            timeout = setTimeout(later, wait);
        };
    }
};

// Initialize when DOM is loaded
document.addEventListener('DOMContentLoaded', function() {
    console.log('Main.js: DOM loaded, initializing CaseSync');
    CaseSync.init();
    
    // Handle browser navigation
    window.addEventListener('pageshow', function(event) {
        console.log('Page show event');
        CaseSync.state.isProcessing = false;
        CaseSync.setProcessingState(false);
    });
});

// Export for potential module use
if (typeof module !== 'undefined' && module.exports) {
    module.exports = CaseSync;
}