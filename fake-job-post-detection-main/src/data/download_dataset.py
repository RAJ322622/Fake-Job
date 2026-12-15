#!/usr/bin/env python3
"""
Dataset download and preparation script for Fake Job Post Detection System.
Downloads the Kaggle Fake Job Postings dataset and creates a sample dataset for development.
"""

import os
import pandas as pd
import numpy as np
import requests
import zipfile
from pathlib import Path
import logging
from typing import Optional, Tuple, Dict, Any
import yaml

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DatasetDownloader:
    """Handles downloading and preparing the fake job postings dataset."""
    
    def __init__(self, config_path: str = "config.yaml"):
        """Initialize the dataset downloader with configuration."""
        self.config = self._load_config(config_path)
        self.data_dir = Path("data")
        self.raw_dir = self.data_dir / "raw"
        self.processed_dir = self.data_dir / "processed"
        
        # Create directories if they don't exist
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
    
    def _load_config(self, config_path: str) -> dict:
        """Load configuration from YAML file."""
        try:
            with open(config_path, 'r') as file:
                return yaml.safe_load(file)
        except FileNotFoundError:
            logger.warning(f"Config file {config_path} not found. Using default configuration.")
            return {}
    
    def create_sample_dataset(self) -> pd.DataFrame:
        """
        Create a sample dataset for development and testing.
        This simulates the structure of the real Kaggle dataset.
        """
        logger.info("Creating sample dataset...")
        
        # Sample job titles
        real_job_titles = [
            "Software Engineer", "Data Scientist", "Product Manager", "UX Designer",
            "DevOps Engineer", "Frontend Developer", "Backend Developer", "QA Engineer",
            "Machine Learning Engineer", "Data Analyst", "Business Analyst", "Project Manager"
        ]
        
        fake_job_titles = [
            "Work from Home - Earn $5000/month", "Easy Money - No Experience Needed",
            "Get Rich Quick - Join Our Team", "Make Money Online - Part Time",
            "Earn $1000/day - Work from Home", "Quick Cash - No Skills Required"
        ]
        
        # Sample company profiles
        real_companies = [
            "Google", "Microsoft", "Amazon", "Apple", "Meta", "Netflix",
            "Twitter", "LinkedIn", "Salesforce", "Adobe", "Oracle", "IBM"
        ]
        
        fake_companies = [
            "Global Opportunities Inc", "Quick Cash Solutions", "Easy Money Corp",
            "Work From Home Pro", "Online Income Group", "Fast Cash Network"
        ]
        
        # Sample locations
        locations = [
            "New York, NY", "San Francisco, CA", "Seattle, WA", "Austin, TX",
            "Boston, MA", "Chicago, IL", "Los Angeles, CA", "Denver, CO"
        ]
        
        # Generate real job postings
        real_jobs = []
        for i in range(1500):
            job = {
                'job_id': f"real_{i}",
                'title': np.random.choice(real_job_titles),
                'location': np.random.choice(locations),
                'department': np.random.choice(['Engineering', 'Data Science', 'Product', 'Design']),
                'salary_range': np.random.choice(['$80k-$120k', '$100k-$150k', '$120k-$180k', '$150k-$200k']),
                'company_profile': f"Leading technology company {np.random.choice(real_companies)}",
                'description': self._generate_real_description(),
                'requirements': self._generate_real_requirements(),
                'benefits': self._generate_real_benefits(),
                'telecommuting': np.random.choice([0, 1], p=[0.7, 0.3]),
                'has_company_logo': np.random.choice([0, 1], p=[0.2, 0.8]),
                'has_questions': np.random.choice([0, 1], p=[0.6, 0.4]),
                'employment_type': np.random.choice(['Full-time', 'Contract', 'Part-time']),
                'required_experience': np.random.choice(['Entry level', 'Mid level', 'Senior level']),
                'required_education': np.random.choice(['Bachelor', 'Master', 'PhD']),
                'industry': np.random.choice(['Technology', 'Finance', 'Healthcare', 'Retail']),
                'function': np.random.choice(['Engineering', 'Data Science', 'Product', 'Design']),
                'fraudulent': 0
            }
            real_jobs.append(job)
        
        # Generate fake job postings
        fake_jobs = []
        for i in range(300):
            job = {
                'job_id': f"fake_{i}",
                'title': np.random.choice(fake_job_titles),
                'location': np.random.choice(locations),
                'department': np.random.choice(['Sales', 'Marketing', 'Customer Service']),
                'salary_range': np.random.choice(['$5000-$10000/month', '$2000-$5000/week', '$1000-$3000/day']),
                'company_profile': f"Fast-growing company {np.random.choice(fake_companies)}",
                'description': self._generate_fake_description(),
                'requirements': self._generate_fake_requirements(),
                'benefits': self._generate_fake_benefits(),
                'telecommuting': np.random.choice([0, 1], p=[0.1, 0.9]),
                'has_company_logo': np.random.choice([0, 1], p=[0.8, 0.2]),
                'has_questions': np.random.choice([0, 1], p=[0.9, 0.1]),
                'employment_type': np.random.choice(['Part-time', 'Contract', 'Freelance']),
                'required_experience': np.random.choice(['No experience', 'Entry level']),
                'required_education': np.random.choice(['High School', 'Some College']),
                'industry': np.random.choice(['Sales', 'Marketing', 'Customer Service']),
                'function': np.random.choice(['Sales', 'Marketing', 'Customer Service']),
                'fraudulent': 1
            }
            fake_jobs.append(job)
        
        # Combine and shuffle
        all_jobs = real_jobs + fake_jobs
        df = pd.DataFrame(all_jobs)
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)
        
        logger.info(f"Created sample dataset with {len(df)} job postings ({df['fraudulent'].sum()} fake)")
        return df
    
    def _generate_real_description(self) -> str:
        """Generate realistic job descriptions."""
        descriptions = [
            "We are looking for a talented software engineer to join our growing team. You will be responsible for developing high-quality software solutions, collaborating with cross-functional teams, and contributing to the overall success of our products.",
            "Join our dynamic team as a data scientist where you'll work on cutting-edge machine learning projects. You'll analyze large datasets, build predictive models, and help drive data-driven decisions across the organization.",
            "We're seeking a product manager to lead the development of innovative products. You'll work closely with engineering, design, and business teams to define product strategy and deliver exceptional user experiences.",
            "As a UX designer, you'll create intuitive and engaging user interfaces. You'll conduct user research, create wireframes and prototypes, and collaborate with developers to bring designs to life."
        ]
        return np.random.choice(descriptions)
    
    def _generate_fake_description(self) -> str:
        """Generate fake job descriptions with suspicious patterns."""
        descriptions = [
            "EARN MONEY FAST! No experience needed. Work from home and make $5000/month. Join thousands of people who are already earning big money with our proven system.",
            "QUICK CASH OPPORTUNITY! Make money online with our simple program. No skills required, just follow our easy steps and start earning immediately.",
            "GET RICH QUICK! Join our team and start earning $1000/day. No experience necessary, we provide all training. Work from anywhere in the world.",
            "EASY MONEY! Earn $2000-$5000 per week working from home. No selling, no cold calling, just follow our proven system and start earning today."
        ]
        return np.random.choice(descriptions)
    
    def _generate_real_requirements(self) -> str:
        """Generate realistic job requirements."""
        requirements = [
            "Bachelor's degree in Computer Science or related field. 3+ years of software development experience. Proficiency in Python, Java, or JavaScript. Experience with cloud platforms (AWS, Azure, GCP) preferred.",
            "Master's degree in Statistics, Mathematics, or related field. 2+ years of experience in data science or machine learning. Proficiency in Python, R, SQL. Experience with deep learning frameworks preferred.",
            "Bachelor's degree in Business, Engineering, or related field. 3+ years of product management experience. Strong analytical and communication skills. Experience with agile methodologies preferred.",
            "Bachelor's degree in Design, HCI, or related field. 2+ years of UX design experience. Proficiency in Figma, Sketch, or Adobe Creative Suite. Strong portfolio required."
        ]
        return np.random.choice(requirements)
    
    def _generate_fake_requirements(self) -> str:
        """Generate fake job requirements."""
        requirements = [
            "No experience needed! Just need a computer and internet connection. No education required. Start earning immediately.",
            "No skills required! Anyone can do this job. Just need basic computer skills and willingness to learn. No background check needed.",
            "No experience or education required! Perfect for beginners. Just need motivation and desire to earn money. No interview required.",
            "No qualifications needed! Open to everyone. Just need a computer and internet. No previous work experience required."
        ]
        return np.random.choice(requirements)
    
    def _generate_real_benefits(self) -> str:
        """Generate realistic job benefits."""
        benefits = [
            "Competitive salary, health insurance, 401k matching, flexible work hours, remote work options, professional development budget, unlimited PTO.",
            "Comprehensive benefits package including health, dental, and vision insurance. 401k with company match, flexible PTO, remote work options, and professional development opportunities.",
            "Excellent benefits including health insurance, 401k plan, flexible work arrangements, professional development, and a collaborative work environment.",
            "Great benefits package with health insurance, retirement plan, flexible hours, remote work options, and opportunities for career growth."
        ]
        return np.random.choice(benefits)
    
    def _generate_fake_benefits(self) -> str:
        """Generate fake job benefits."""
        benefits = [
            "Earn unlimited money! No limits on your income potential. Work when you want, earn as much as you want.",
            "Make money fast! No waiting for paychecks. Get paid immediately for your work. Unlimited earning potential.",
            "Quick cash rewards! Earn money instantly. No waiting periods, get paid as you work. Unlimited income opportunity.",
            "Fast money benefits! Earn immediately, no delays. Work from anywhere, earn unlimited amounts. Quick cash payments."
        ]
        return np.random.choice(benefits)
    
    def download_kaggle_dataset(self) -> Optional[pd.DataFrame]:
        """
        Download the real Kaggle dataset.
        Note: This requires Kaggle API credentials.
        """
        try:
            logger.info("Attempting to download Kaggle dataset...")
            # This would require Kaggle API setup
            # For now, we'll use the sample dataset
            logger.warning("Kaggle API not configured. Using sample dataset instead.")
            return None
        except Exception as e:
            logger.error(f"Failed to download Kaggle dataset: {e}")
            return None
    
    def save_dataset(self, df: pd.DataFrame, filename: str = "fake_job_postings.csv") -> None:
        """Save the dataset to CSV file."""
        filepath = self.raw_dir / filename
        df.to_csv(filepath, index=False)
        logger.info(f"Dataset saved to {filepath}")
    
    def prepare_dataset(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Prepare the dataset by splitting into train, validation, and test sets.
        """
        # Load or create dataset
        dataset_path = self.raw_dir / "fake_job_postings.csv"
        
        if dataset_path.exists():
            logger.info("Loading existing dataset...")
            df = pd.read_csv(dataset_path)
        else:
            logger.info("Creating new sample dataset...")
            df = self.create_sample_dataset()
            self.save_dataset(df)
        
        # Split the dataset
        from sklearn.model_selection import train_test_split
        
        # First split: train+val vs test
        train_val_df, test_df = train_test_split(
            df, test_size=0.2, random_state=42, stratify=df['fraudulent']
        )
        
        # Second split: train vs val
        train_df, val_df = train_test_split(
            train_val_df, test_size=0.2, random_state=42, stratify=train_val_df['fraudulent']
        )
        
        # Save splits
        train_df.to_csv(self.data_dir / "train" / "train.csv", index=False)
        val_df.to_csv(self.data_dir / "validation" / "validation.csv", index=False)
        test_df.to_csv(self.data_dir / "test" / "test.csv", index=False)
        
        logger.info(f"Dataset split complete:")
        logger.info(f"  Train: {len(train_df)} samples ({train_df['fraudulent'].sum()} fake)")
        logger.info(f"  Validation: {len(val_df)} samples ({val_df['fraudulent'].sum()} fake)")
        logger.info(f"  Test: {len(test_df)} samples ({test_df['fraudulent'].sum()} fake)")
        
        return train_df, val_df, test_df

def main():
    """Main function to download and prepare the dataset."""
    downloader = DatasetDownloader()
    
    try:
        # Prepare the dataset
        train_df, val_df, test_df = downloader.prepare_dataset()
        
        logger.info("Dataset preparation completed successfully!")
        logger.info("Files saved in data/ directory")
        
    except Exception as e:
        logger.error(f"Error preparing dataset: {e}")
        raise

if __name__ == "__main__":
    main() 