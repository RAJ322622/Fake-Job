#!/usr/bin/env python3
"""
Simple test script for real-world job posting detection.
"""

import sys
import json
from pathlib import Path

# Add src to path
sys.path.append('src')

from models.predict import JobPostPredictor

def test_real_world_jobs():
    """Test with real-world job postings."""
    
    # Real-world job postings (simulated)
    real_world_jobs = [
        {
            'title': 'Senior Software Engineer at Google',
            'description': 'We are seeking a Senior Software Engineer to join our Search Infrastructure team. You will be responsible for designing and implementing large-scale distributed systems that power Google Search. Requirements: 5+ years of software development experience, proficiency in Python/Java/C++, experience with distributed systems and cloud platforms, strong problem-solving and communication skills. Benefits: Competitive salary, comprehensive health coverage, 401k matching, flexible work arrangements, professional development opportunities.',
            'location': 'Mountain View, CA',
            'employment_type': 'Full-time',
            'required_experience': 'Senior level',
            'required_education': 'Bachelor',
            'industry': 'Technology',
            'function': 'Engineering',
            'telecommuting': 0,
            'has_company_logo': 1,
            'has_questions': 0,
            'department': 'Engineering',
            'salary_range': '$150k-$250k',
            'company_profile': 'Leading technology company Google',
            'requirements': '5+ years of software development experience, proficiency in Python/Java/C++',
            'benefits': 'Competitive salary, comprehensive health coverage, 401k matching'
        },
        {
            'title': 'Data Scientist at Microsoft',
            'description': 'Join our Data Science team to work on cutting-edge machine learning projects. You will develop predictive models, analyze large datasets, and collaborate with product teams to drive business decisions. Requirements: Master\'s degree in Statistics, Computer Science, or related field, 3+ years of experience in data science, proficiency in Python/R, experience with SQL and big data technologies. Benefits: Competitive compensation, health insurance, stock options, flexible work schedule.',
            'location': 'Seattle, WA',
            'employment_type': 'Full-time',
            'required_experience': 'Mid level',
            'required_education': 'Master',
            'industry': 'Technology',
            'function': 'Data Science',
            'telecommuting': 0,
            'has_company_logo': 1,
            'has_questions': 0,
            'department': 'Data Science',
            'salary_range': '$120k-$180k',
            'company_profile': 'Leading technology company Microsoft',
            'requirements': 'Master\'s degree in Statistics, Computer Science, or related field',
            'benefits': 'Competitive compensation, health insurance, stock options'
        },
        {
            'title': 'URGENT: Work from Home - Earn $5000/week!',
            'description': 'URGENT: Work from Home - Earn $5000/week! No experience needed! Join thousands of people making money online. This is a LIMITED TIME OFFER! Apply now and start earning immediately. No skills required, just need a computer and internet. Make unlimited money with our proven system! Don\'t miss this opportunity to change your life!',
            'location': 'Remote',
            'employment_type': 'Part-time',
            'required_experience': 'No experience',
            'required_education': 'High School',
            'industry': 'Online',
            'function': 'Sales',
            'telecommuting': 1,
            'has_company_logo': 0,
            'has_questions': 1,
            'department': 'Sales',
            'salary_range': '$5000/week',
            'company_profile': 'Fast-growing online company Global Opportunities Inc',
            'requirements': 'No experience needed! Just need a computer and internet connection.',
            'benefits': 'Earn unlimited money! No limits on your income potential.'
        },
        {
            'title': 'EARN MONEY FAST - No Experience Required',
            'description': 'EARN MONEY FAST! No experience needed. Work from home and make $3000-$8000/month. Join thousands of people who are already earning big money with our proven system. Start earning immediately! No education required. Perfect for stay-at-home parents, students, or anyone looking for extra income. Apply now before this opportunity is gone!',
            'location': 'Work from Home',
            'employment_type': 'Part-time',
            'required_experience': 'No experience',
            'required_education': 'High School',
            'industry': 'Online',
            'function': 'Sales',
            'telecommuting': 1,
            'has_company_logo': 0,
            'has_questions': 1,
            'department': 'Sales',
            'salary_range': '$3000-$8000/month',
            'company_profile': 'Fast-growing online company Quick Cash Solutions',
            'requirements': 'No experience needed! Just need a computer and internet connection.',
            'benefits': 'Earn unlimited money! Work when you want, earn as much as you want.'
        }
    ]
    
    # Initialize predictor
    print("Loading models...")
    predictor = JobPostPredictor()
    predictor.load_all_models()
    
    print("\n" + "="*80)
    print("REAL-WORLD JOB POSTING DETECTION TEST")
    print("="*80)
    
    results = []
    
    for i, job in enumerate(real_world_jobs, 1):
        print(f"\n{i}. {job['title']}")
        print(f"   Location: {job['location']}")
        print(f"   Description: {job['description'][:100]}...")
        
        # Determine expected result based on title/content
        expected = "FAKE" if any(keyword in job['title'].upper() for keyword in ['URGENT', 'EARN MONEY', 'WORK FROM HOME']) else "REAL"
        
        # Make prediction
        try:
            result = predictor.ensemble_predict(job)
            prediction = "FAKE" if result['is_fake'] else "REAL"
            confidence = result['confidence']
            
            print(f"   Prediction: {prediction}")
            print(f"   Confidence: {confidence:.2%}")
            
            # Check if prediction matches expected
            correct = prediction == expected
            status = "✅ CORRECT" if correct else "❌ WRONG"
            print(f"   Expected: {expected} - {status}")
            
            results.append({
                'job_id': i,
                'title': job['title'],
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
                'expected': expected,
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

if __name__ == "__main__":
    results = test_real_world_jobs()
    
    # Save results
    output_path = Path("results/real_world_test_results.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to {output_path}")
