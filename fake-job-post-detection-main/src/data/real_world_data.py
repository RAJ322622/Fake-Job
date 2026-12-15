#!/usr/bin/env python3
"""
Real-world data collection and testing for Fake Job Post Detection System.
Collects job postings from various sources for testing and validation.
"""

import requests
import pandas as pd
import json
import time
import logging
from pathlib import Path
from typing import List, Dict, Any
from bs4 import BeautifulSoup
import re

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RealWorldDataCollector:
    """Collect real-world job postings for testing."""
    
    def __init__(self):
        """Initialize the data collector."""
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
    
    def collect_from_linkedin_sample(self) -> List[Dict[str, Any]]:
        """Collect sample job postings (simulated LinkedIn-style data)."""
        real_jobs = [
            {
                'title': 'Senior Software Engineer',
                'company': 'Google',
                'location': 'Mountain View, CA',
                'description': 'We are seeking a Senior Software Engineer to join our Search Infrastructure team. You will be responsible for designing and implementing large-scale distributed systems that power Google Search. Requirements: 5+ years of software development experience, proficiency in Python/Java/C++, experience with distributed systems and cloud platforms, strong problem-solving and communication skills. Benefits: Competitive salary, comprehensive health coverage, 401k matching, flexible work arrangements, professional development opportunities.',
                'requirements': '5+ years of software development experience, proficiency in Python/Java/C++, experience with distributed systems',
                'benefits': 'Competitive salary, comprehensive health coverage, 401k matching, flexible work arrangements',
                'employment_type': 'Full-time',
                'required_experience': 'Senior level',
                'required_education': 'Bachelor',
                'industry': 'Technology',
                'function': 'Engineering'
            },
            {
                'title': 'Data Scientist',
                'company': 'Microsoft',
                'location': 'Seattle, WA',
                'description': 'Join our Data Science team to work on cutting-edge machine learning projects. You will develop predictive models, analyze large datasets, and collaborate with product teams to drive business decisions. Requirements: Master\'s degree in Statistics, Computer Science, or related field, 3+ years of experience in data science, proficiency in Python/R, experience with SQL and big data technologies. Benefits: Competitive compensation, health insurance, stock options, flexible work schedule.',
                'requirements': 'Master\'s degree in Statistics, Computer Science, or related field, 3+ years of experience in data science',
                'benefits': 'Competitive compensation, health insurance, stock options, flexible work schedule',
                'employment_type': 'Full-time',
                'required_experience': 'Mid level',
                'required_education': 'Master',
                'industry': 'Technology',
                'function': 'Data Science'
            },
            {
                'title': 'Marketing Manager',
                'company': 'Apple',
                'location': 'Cupertino, CA',
                'description': 'We are looking for a Marketing Manager to lead our digital marketing campaigns and brand initiatives. You will develop marketing strategies, manage campaigns across multiple channels, and analyze performance metrics. Requirements: Bachelor\'s degree in Marketing or related field, 4+ years of marketing experience, experience with digital marketing tools and analytics platforms, strong creative and analytical skills. Benefits: Competitive salary, health benefits, employee discount, professional development.',
                'requirements': 'Bachelor\'s degree in Marketing or related field, 4+ years of marketing experience',
                'benefits': 'Competitive salary, health benefits, employee discount, professional development',
                'employment_type': 'Full-time',
                'required_experience': 'Mid level',
                'required_education': 'Bachelor',
                'industry': 'Technology',
                'function': 'Marketing'
            }
        ]
        
        fake_jobs = [
            {
                'title': 'URGENT: Work from Home - Earn $5000/week!',
                'company': 'Global Opportunities Inc',
                'location': 'Remote',
                'description': 'URGENT: Work from Home - Earn $5000/week! No experience needed! Join thousands of people making money online. This is a LIMITED TIME OFFER! Apply now and start earning immediately. No skills required, just need a computer and internet. Make unlimited money with our proven system! Don\'t miss this opportunity to change your life!',
                'requirements': 'No experience needed! Just need a computer and internet connection.',
                'benefits': 'Earn unlimited money! No limits on your income potential.',
                'employment_type': 'Part-time',
                'required_experience': 'No experience',
                'required_education': 'High School',
                'industry': 'Online',
                'function': 'Sales'
            },
            {
                'title': 'EARN MONEY FAST - No Experience Required',
                'company': 'Quick Cash Solutions',
                'location': 'Work from Home',
                'description': 'EARN MONEY FAST! No experience needed. Work from home and make $3000-$8000/month. Join thousands of people who are already earning big money with our proven system. Start earning immediately! No education required. Perfect for stay-at-home parents, students, or anyone looking for extra income. Apply now before this opportunity is gone!',
                'requirements': 'No experience needed! Just need a computer and internet connection.',
                'benefits': 'Earn unlimited money! Work when you want, earn as much as you want.',
                'employment_type': 'Part-time',
                'required_experience': 'No experience',
                'required_education': 'High School',
                'industry': 'Online',
                'function': 'Sales'
            },
            {
                'title': 'IMMEDIATE HIRE - Data Entry Clerk',
                'company': 'Fast Track Employment',
                'location': 'Remote',
                'description': 'IMMEDIATE HIRE! Data Entry Clerk needed. Work from home, flexible hours, earn $25-$35 per hour. No experience required, training provided. Start earning money today! Perfect for beginners. Apply now and get hired immediately. Limited positions available!',
                'requirements': 'No experience required, training provided.',
                'benefits': 'Work from home, flexible hours, earn $25-$35 per hour.',
                'employment_type': 'Part-time',
                'required_experience': 'No experience',
                'required_education': 'High School',
                'industry': 'Administrative',
                'function': 'Administration'
            }
        ]
        
        # Add metadata
        for job in real_jobs:
            job['fraudulent'] = 0
            job['telecommuting'] = 0
            job['has_company_logo'] = 1
            job['has_questions'] = 0
            job['department'] = 'Engineering' if 'Engineer' in job['title'] else 'Marketing' if 'Marketing' in job['title'] else 'Data Science'
            job['salary_range'] = '$100k-$200k' if 'Senior' in job['title'] else '$80k-$150k'
            job['company_profile'] = f"Leading {job['industry']} company {job['company']}"
        
        for job in fake_jobs:
            job['fraudulent'] = 1
            job['telecommuting'] = 1
            job['has_company_logo'] = 0
            job['has_questions'] = 1
            job['department'] = 'Sales' if 'EARN' in job['title'] else 'Administration'
            job['salary_range'] = '$3000-$8000/month' if 'EARN' in job['title'] else '$25-$35/hour'
            job['company_profile'] = f"Fast-growing {job['industry']} company {job['company']}"
        
        return real_jobs + fake_jobs
    
    def collect_from_api(self, api_key: str = None) -> List[Dict[str, Any]]:
        """Collect job postings from job APIs (requires API keys)."""
        # This would integrate with real job APIs like:
        # - LinkedIn API
        # - Indeed API
        # - Glassdoor API
        # - ZipRecruiter API
        
        logger.info("API collection not implemented yet. Use sample data instead.")
        return self.collect_from_linkedin_sample()
    
    def collect_from_web_scraping(self, urls: List[str]) -> List[Dict[str, Any]]:
        """Collect job postings by web scraping (be careful with terms of service)."""
        # This would scrape job postings from websites
        # Note: Always check robots.txt and terms of service
        
        logger.info("Web scraping not implemented yet. Use sample data instead.")
        return self.collect_from_linkedin_sample()
    
    def save_real_world_data(self, data: List[Dict[str, Any]], filename: str = "real_world_jobs.json"):
        """Save collected real-world data."""
        output_path = Path("data/real_world") / filename
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2)
        
        logger.info(f"Real-world data saved to {output_path}")
        return output_path
    
    def load_real_world_data(self, filename: str = "real_world_jobs.json") -> List[Dict[str, Any]]:
        """Load real-world data from file."""
        file_path = Path("data/real_world") / filename
        
        if not file_path.exists():
            logger.warning(f"Real-world data file not found: {file_path}")
            return self.collect_from_linkedin_sample()
        
        with open(file_path, 'r') as f:
            data = json.load(f)
        
        logger.info(f"Loaded {len(data)} real-world job postings")
        return data

def test_real_world_predictions():
    """Test the system with real-world job postings."""
    import sys
    sys.path.append('src')
    from models.predict import JobPostPredictor
    
    # Initialize predictor
    predictor = JobPostPredictor()
    predictor.load_all_models()
    
    # Collect real-world data
    collector = RealWorldDataCollector()
    real_world_jobs = collector.collect_from_linkedin_sample()
    
    print("\n" + "="*80)
    print("REAL-WORLD JOB POSTING PREDICTIONS")
    print("="*80)
    
    results = []
    
    for i, job in enumerate(real_world_jobs, 1):
        print(f"\n{i}. {job['title']} at {job['company']}")
        print(f"   Location: {job['location']}")
        print(f"   Description: {job['description'][:100]}...")
        
        # Make prediction
        try:
            result = predictor.ensemble_predict(job)
            prediction = "FAKE" if result['is_fake'] else "REAL"
            confidence = result['confidence']
            
            print(f"   Prediction: {prediction}")
            print(f"   Confidence: {confidence:.2%}")
            
            # Check if prediction matches expected
            expected = "FAKE" if job['fraudulent'] == 1 else "REAL"
            correct = prediction == expected
            status = "✅ CORRECT" if correct else "❌ WRONG"
            print(f"   Expected: {expected} - {status}")
            
            results.append({
                'job_id': i,
                'title': job['title'],
                'company': job['company'],
                'expected': expected,
                'predicted': prediction,
                'confidence': confidence,
                'correct': correct
            })
            
        except Exception as e:
            print(f"   Error: {e}")
            results.append({
                'job_id': i,
                'title': job['title'],
                'company': job['company'],
                'expected': "FAKE" if job['fraudulent'] == 1 else "REAL",
                'predicted': "ERROR",
                'confidence': 0,
                'correct': False
            })
    
    # Summary
    print("\n" + "="*80)
    print("PREDICTION SUMMARY")
    print("="*80)
    
    total = len(results)
    correct = sum(1 for r in results if r['correct'])
    accuracy = correct / total if total > 0 else 0
    
    print(f"Total Jobs Tested: {total}")
    print(f"Correct Predictions: {correct}")
    print(f"Accuracy: {accuracy:.2%}")
    
    # Breakdown by type
    real_jobs = [r for r in results if r['expected'] == 'REAL']
    fake_jobs = [r for r in results if r['expected'] == 'FAKE']
    
    if real_jobs:
        real_accuracy = sum(1 for r in real_jobs if r['correct']) / len(real_jobs)
        print(f"Real Jobs Accuracy: {real_accuracy:.2%}")
    
    if fake_jobs:
        fake_accuracy = sum(1 for r in fake_jobs if r['correct']) / len(fake_jobs)
        print(f"Fake Jobs Accuracy: {fake_accuracy:.2%}")
    
    return results

def main():
    """Main function to run real-world data testing."""
    print("Real-World Job Posting Detection Test")
    print("="*50)
    
    # Test with real-world data
    results = test_real_world_predictions()
    
    # Save results
    output_path = Path("results/real_world_test_results.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to {output_path}")

if __name__ == "__main__":
    main()
