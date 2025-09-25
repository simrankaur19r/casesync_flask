"""
Case Matcher Service for finding similar legal cases and precedents
"""

import json
import logging
from typing import Dict, List, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import re

logger = logging.getLogger(__name__)

class CaseMatcher:
    """Service for matching similar legal cases"""
    
    def __init__(self):
        self.case_database = self._initialize_case_database()
        self.vectorizer = TfidfVectorizer(
            max_features=1000,
            stop_words='english',
            ngram_range=(1, 3),
            min_df=1,
            max_df=0.8
        )
        self._prepare_case_vectors()
    
    def _initialize_case_database(self) -> List[Dict]:
        """Initialize a sample legal case database"""
        # In a real application, this would connect to a legal database
        # For demonstration, we'll use synthetic cases
        return [
            {
                "id": "001",
                "name": "Smith v. Jones Construction Ltd",
                "year": 2023,
                "jurisdiction": "UK",
                "case_type": "negligence",
                "summary": "Construction company liability for workplace injury due to inadequate safety measures. Court found duty of care breached.",
                "key_facts": "Employee injured by falling scaffolding, inadequate safety training, no hard hats provided",
                "legal_principles": ["duty of care", "negligence", "employer liability", "workplace safety"],
                "outcome": "Claimant successful, £45,000 damages awarded",
                "precedent_value": "High",
                "citation": "[2023] EWHC 1234 (QB)"
            },
            {
                "id": "002", 
                "name": "Brown v. Riverside Hospital Trust",
                "year": 2022,
                "jurisdiction": "UK",
                "case_type": "medical_negligence",
                "summary": "Medical negligence case involving misdiagnosis leading to delayed treatment and patient harm.",
                "key_facts": "Patient presented with chest pain, doctor failed to order ECG, heart attack occurred 2 days later",
                "legal_principles": ["medical negligence", "standard of care", "causation", "bolam test"],
                "outcome": "Claimant successful, £125,000 damages plus costs",
                "precedent_value": "High",
                "citation": "[2022] EWHC 5678 (QB)"
            },
            {
                "id": "003",
                "name": "Wilson & Co v. Tech Solutions Ltd",
                "year": 2023,
                "jurisdiction": "UK", 
                "case_type": "contract",
                "summary": "Breach of software development contract, late delivery, and failure to meet specifications.",
                "key_facts": "Software delivered 6 months late, missing key features, client unable to launch product as planned",
                "legal_principles": ["breach of contract", "liquidated damages", "mitigation of loss", "fundamental breach"],
                "outcome": "Claimant awarded damages for delay and additional costs",
                "precedent_value": "Medium",
                "citation": "[2023] EWHC 2345 (TCC)"
            },
            {
                "id": "004",
                "name": "Green v. Motor Insurance Direct",
                "year": 2022,
                "jurisdiction": "UK",
                "case_type": "insurance",
                "summary": "Insurance company refusal to pay claim following road traffic accident, dispute over policy coverage.",
                "key_facts": "Driver crashed while using phone, insurer claimed material non-disclosure, policy void argued",
                "legal_principles": ["insurance law", "material non-disclosure", "utmost good faith", "policy interpretation"],
                "outcome": "Mixed result, partial recovery for claimant",
                "precedent_value": "Medium",
                "citation": "[2022] EWCA Civ 789"
            },
            {
                "id": "005",
                "name": "DataCorp Ltd v. Former Employee",
                "year": 2023,
                "jurisdiction": "UK",
                "case_type": "employment",
                "summary": "Breach of confidentiality and restraint of trade by former senior employee joining competitor.",
                "key_facts": "Senior manager left to join competitor, took client list, breached 12-month non-compete clause",
                "legal_principles": ["confidentiality", "restraint of trade", "breach of fiduciary duty", "injunctive relief"],
                "outcome": "Injunction granted, damages awarded for breach",
                "precedent_value": "High", 
                "citation": "[2023] EWHC 3456 (Ch)"
            },
            {
                "id": "006",
                "name": "Homeowner v. Building Contractors Ltd",
                "year": 2022,
                "jurisdiction": "UK",
                "case_type": "property",
                "summary": "Defective building work causing structural damage to residential property, warranty claims.",
                "key_facts": "New extension caused subsidence to existing structure, poor foundations, building regulations not followed",
                "legal_principles": ["defective work", "building standards", "structural warranty", "betterment"],
                "outcome": "Contractor liable for repair costs and consequential losses",
                "precedent_value": "Medium",
                "citation": "[2022] EWHC 4567 (TCC)"
            },
            {
                "id": "007",
                "name": "Retailer Ltd v. Supplier Corp",
                "year": 2023,
                "jurisdiction": "UK",
                "case_type": "commercial",
                "summary": "Supply chain dispute over delayed delivery of goods during COVID-19 pandemic, force majeure claimed.",
                "key_facts": "International supplier delayed shipment citing pandemic restrictions, buyer suffered lost sales",
                "legal_principles": ["force majeure", "frustration of contract", "commercial impossibility", "pandemic impact"],
                "outcome": "Force majeure clause successful, limited damages awarded",
                "precedent_value": "High",
                "citation": "[2023] EWHC 5678 (Comm)"
            },
            {
                "id": "008",
                "name": "Johnson v. Social Media Platform Inc",
                "year": 2023,
                "jurisdiction": "UK",
                "case_type": "defamation",
                "summary": "Defamation claim over false statements published on social media platform, platform liability.",
                "key_facts": "False accusations of criminal behavior posted online, platform refused to remove content promptly",
                "legal_principles": ["online defamation", "platform liability", "publication", "serious harm test"],
                "outcome": "Claimant successful against original poster, platform not liable",
                "precedent_value": "Medium",
                "citation": "[2023] EWHC 6789 (QB)"
            }
        ]
    
    def _prepare_case_vectors(self):
        """Prepare TF-IDF vectors for all cases in database"""
        try:
            case_texts = []
            for case in self.case_database:
                # Combine relevant text fields for similarity matching
                text = f"{case['summary']} {case['key_facts']} {' '.join(case['legal_principles'])}"
                case_texts.append(text)
            
            if case_texts:
                self.case_vectors = self.vectorizer.fit_transform(case_texts)
            else:
                self.case_vectors = None
                
        except Exception as e:
            logger.error(f"Error preparing case vectors: {str(e)}")
            self.case_vectors = None
    
    def find_similar_cases(self, query: str, case_type: str = None, max_results: int = 5) -> List[Dict]:
        """
        Find cases similar to the given query
        """
        try:
            if not self.case_vectors is not None:
                logger.warning("Case vectors not initialized, returning empty results")
                return []
            
            # Filter cases by type if specified
            filtered_cases = self.case_database
            if case_type and case_type != 'general':
                filtered_cases = [
                    case for case in self.case_database 
                    if case['case_type'].lower() == case_type.lower()
                ]
            
            if not filtered_cases:
                return []
            
            # Vectorize the query
            query_vector = self.vectorizer.transform([query])
            
            # Calculate similarities
            similarities = cosine_similarity(query_vector, self.case_vectors).flatten()
            
            # Get indices of filtered cases in original database
            filtered_indices = [
                self.case_database.index(case) for case in filtered_cases
                if case in self.case_database
            ]
            
            # Filter similarities to match filtered cases
            filtered_similarities = [similarities[i] for i in filtered_indices]
            
            # Combine cases with similarity scores
            case_similarities = list(zip(filtered_cases, filtered_similarities))
            
            # Sort by similarity score
            case_similarities.sort(key=lambda x: x[1], reverse=True)
            
            # Format results
            similar_cases = []
            for case, similarity in case_similarities[:max_results]:
                if similarity > 0.1:  # Minimum similarity threshold
                    similar_case = self._format_case_result(case, similarity)
                    similar_cases.append(similar_case)
            
            return similar_cases
            
        except Exception as e:
            logger.error(f"Error finding similar cases: {str(e)}")
            return self._get_fallback_cases(case_type)
    
    def _format_case_result(self, case: Dict, similarity: float) -> Dict:
        """Format case result with relevance information"""
        return {
            "id": case["id"],
            "name": case["name"],
            "year": case["year"],
            "jurisdiction": case["jurisdiction"],
            "case_type": case["case_type"],
            "summary": case["summary"],
            "key_facts": case["key_facts"],
            "legal_principles": case["legal_principles"],
            "outcome": case["outcome"],
            "citation": case["citation"],
            "precedent_value": case["precedent_value"],
            "relevance_score": round(similarity * 100, 1),
            "relevance_level": self._get_relevance_level(similarity)
        }
    
    def _get_relevance_level(self, similarity: float) -> str:
        """Determine relevance level based on similarity score"""
        if similarity >= 0.7:
            return "Very High"
        elif similarity >= 0.5:
            return "High"  
        elif similarity >= 0.3:
            return "Medium"
        elif similarity >= 0.1:
            return "Low"
        else:
            return "Very Low"
    
    def get_case_by_id(self, case_id: str) -> Dict:
        """Retrieve specific case by ID"""
        for case in self.case_database:
            if case["id"] == case_id:
                return case
        return None
    
    def get_cases_by_type(self, case_type: str) -> List[Dict]:
        """Get all cases of a specific type"""
        return [
            case for case in self.case_database 
            if case["case_type"].lower() == case_type.lower()
        ]
    
    def get_cases_by_jurisdiction(self, jurisdiction: str) -> List[Dict]:
        """Get all cases from a specific jurisdiction"""
        return [
            case for case in self.case_database
            if case["jurisdiction"].lower() == jurisdiction.lower()
        ]
    
    def search_cases_by_keywords(self, keywords: List[str]) -> List[Dict]:
        """Search cases by specific legal keywords"""
        matching_cases = []
        keywords_lower = [kw.lower() for kw in keywords]
        
        for case in self.case_database:
            # Check if any keyword appears in case legal principles or summary
            case_text = f"{case['summary']} {' '.join(case['legal_principles'])}".lower()
            
            if any(keyword in case_text for keyword in keywords_lower):
                matching_cases.append(case)
        
        return matching_cases
    
    def get_recent_cases(self, years_back: int = 5) -> List[Dict]:
        """Get cases from recent years"""
        current_year = 2023  # Update this as needed
        cutoff_year = current_year - years_back
        
        return [
            case for case in self.case_database
            if case["year"] >= cutoff_year
        ]
    
    def get_high_precedent_cases(self) -> List[Dict]:
        """Get cases with high precedent value"""
        return [
            case for case in self.case_database
            if case["precedent_value"].lower() == "high"
        ]
    
    def analyze_case_trends(self, case_type: str = None) -> Dict:
        """Analyze trends in the case database"""
        cases_to_analyze = self.case_database
        if case_type:
            cases_to_analyze = self.get_cases_by_type(case_type)
        
        if not cases_to_analyze:
            return {"error": "No cases found for analysis"}
        
        # Year distribution
        years = [case["year"] for case in cases_to_analyze]
        year_counts = {}
        for year in years:
            year_counts[year] = year_counts.get(year, 0) + 1
        
        # Case type distribution  
        case_types = [case["case_type"] for case in cases_to_analyze]
        type_counts = {}
        for ct in case_types:
            type_counts[ct] = type_counts.get(ct, 0) + 1
        
        # Jurisdiction distribution
        jurisdictions = [case["jurisdiction"] for case in cases_to_analyze]
        jurisdiction_counts = {}
        for j in jurisdictions:
            jurisdiction_counts[j] = jurisdiction_counts.get(j, 0) + 1
        
        # Precedent value distribution
        precedent_values = [case["precedent_value"] for case in cases_to_analyze]
        precedent_counts = {}
        for pv in precedent_values:
            precedent_counts[pv] = precedent_counts.get(pv, 0) + 1
        
        return {
            "total_cases": len(cases_to_analyze),
            "year_distribution": year_counts,
            "case_type_distribution": type_counts,
            "jurisdiction_distribution": jurisdiction_counts,
            "precedent_value_distribution": precedent_counts,
            "most_common_type": max(type_counts, key=type_counts.get) if type_counts else None,
            "most_common_year": max(year_counts, key=year_counts.get) if year_counts else None
        }
    
    def _get_fallback_cases(self, case_type: str = None) -> List[Dict]:
        """Provide fallback cases when similarity search fails"""
        try:
            # Return recent cases of the specified type, or general recent cases
            if case_type and case_type != 'general':
                fallback_cases = self.get_cases_by_type(case_type)[:3]
            else:
                fallback_cases = self.get_recent_cases(2)[:3]
            
            # Format as similar cases with default relevance
            formatted_cases = []
            for case in fallback_cases:
                formatted_case = self._format_case_result(case, 0.5)  # Default similarity
                formatted_case["relevance_level"] = "Medium"
                formatted_case["note"] = "Suggested based on case type and recency"
                formatted_cases.append(formatted_case)
            
            return formatted_cases
            
        except Exception as e:
            logger.error(f"Error getting fallback cases: {str(e)}")
            return []
    
    def validate_case_data(self) -> Dict:
        """Validate the integrity of case database"""
        validation_results = {
            "total_cases": len(self.case_database),
            "valid_cases": 0,
            "errors": [],
            "warnings": []
        }
        
        required_fields = ["id", "name", "year", "jurisdiction", "case_type", "summary"]
        
        for i, case in enumerate(self.case_database):
            case_errors = []
            
            # Check required fields
            for field in required_fields:
                if field not in case or not case[field]:
                    case_errors.append(f"Missing or empty field: {field}")
            
            # Validate year
            if "year" in case:
                try:
                    year = int(case["year"])
                    if year < 1900 or year > 2030:
                        case_errors.append(f"Invalid year: {year}")
                except (ValueError, TypeError):
                    case_errors.append("Year is not a valid integer")
            
            # Validate case type
            valid_case_types = [
                "negligence", "contract", "tort", "criminal", "family", 
                "employment", "property", "commercial", "defamation",
                "insurance", "medical_negligence"
            ]
            if case.get("case_type") and case["case_type"] not in valid_case_types:
                validation_results["warnings"].append(
                    f"Case {case.get('id', i)}: Unusual case type '{case['case_type']}'"
                )
            
            if case_errors:
                validation_results["errors"].append({
                    "case_id": case.get("id", f"case_{i}"),
                    "errors": case_errors
                })
            else:
                validation_results["valid_cases"] += 1
        
        validation_results["success_rate"] = (
            validation_results["valid_cases"] / validation_results["total_cases"] * 100
            if validation_results["total_cases"] > 0 else 0
        )
        
        return validation_results
    
    def export_cases_to_json(self, filename: str = None) -> str:
        """Export case database to JSON format"""
        try:
            if not filename:
                filename = f"case_database_export_{int(time.time())}.json"
            
            export_data = {
                "export_date": time.strftime("%Y-%m-%d %H:%M:%S"),
                "total_cases": len(self.case_database),
                "cases": self.case_database
            }
            
            json_data = json.dumps(export_data, indent=2, ensure_ascii=False)
            
            # In a real application, you would save to file
            # with open(filename, 'w', encoding='utf-8') as f:
            #     f.write(json_data)
            
            return json_data
            
        except Exception as e:
            logger.error(f"Error exporting cases: {str(e)}")
            return None
    
    def import_cases_from_json(self, json_data: str) -> Dict:
        """Import cases from JSON data"""
        try:
            data = json.loads(json_data)
            
            if "cases" not in data:
                return {"success": False, "error": "Invalid JSON format - missing 'cases' field"}
            
            imported_cases = data["cases"]
            
            # Validate imported cases
            validation_results = []
            valid_cases = []
            
            for case in imported_cases:
                if self._validate_single_case(case):
                    valid_cases.append(case)
                    validation_results.append({"id": case.get("id"), "status": "valid"})
                else:
                    validation_results.append({"id": case.get("id", "unknown"), "status": "invalid"})
            
            # Add valid cases to database (avoiding duplicates)
            existing_ids = {case["id"] for case in self.case_database}
            new_cases = [case for case in valid_cases if case["id"] not in existing_ids]
            
            self.case_database.extend(new_cases)
            
            # Re-prepare vectors with new cases
            self._prepare_case_vectors()
            
            return {
                "success": True,
                "total_imported": len(imported_cases),
                "valid_cases": len(valid_cases),
                "new_cases_added": len(new_cases),
                "validation_results": validation_results
            }
            
        except json.JSONDecodeError as e:
            return {"success": False, "error": f"Invalid JSON format: {str(e)}"}
        except Exception as e:
            logger.error(f"Error importing cases: {str(e)}")
            return {"success": False, "error": f"Import failed: {str(e)}"}
    
    def _validate_single_case(self, case: Dict) -> bool:
        """Validate a single case dictionary"""
        required_fields = ["id", "name", "year", "jurisdiction", "case_type", "summary"]
        
        for field in required_fields:
            if field not in case or not case[field]:
                return False
        
        # Additional validation
        try:
            year = int(case["year"])
            if year < 1900 or year > 2030:
                return False
        except (ValueError, TypeError):
            return False
        
        return True
    
    def get_database_stats(self) -> Dict:
        """Get comprehensive statistics about the case database"""
        if not self.case_database:
            return {"error": "No cases in database"}
        
        stats = {
            "total_cases": len(self.case_database),
            "date_range": {
                "earliest": min(case["year"] for case in self.case_database),
                "latest": max(case["year"] for case in self.case_database)
            },
            "jurisdictions": list(set(case["jurisdiction"] for case in self.case_database)),
            "case_types": list(set(case["case_type"] for case in self.case_database)),
            "precedent_distribution": {},
            "average_summary_length": 0
        }
        
        # Calculate precedent distribution
        precedent_values = [case.get("precedent_value", "Unknown") for case in self.case_database]
        for pv in set(precedent_values):
            stats["precedent_distribution"][pv] = precedent_values.count(pv)
        
        # Calculate average summary length
        summary_lengths = [len(case.get("summary", "")) for case in self.case_database]
        stats["average_summary_length"] = sum(summary_lengths) / len(summary_lengths) if summary_lengths else 0
        
        return stats