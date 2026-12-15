#!/usr/bin/env python3
"""
Live data collection system for Fake Job Post Detection.
Collects real job postings from various sources for continuous model improvement.
"""

import requests
import pandas as pd
import json
import time
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime, timedelta
import asyncio
# import aiohttp  # Optional for async HTTP requests
from bs4 import BeautifulSoup
import re
from dataclasses import dataclass
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)

@dataclass
class JobPosting:
    """Data class for job posting information."""
    title: str
    company: str
    location: str
    description: str
    requirements: str = ""
    benefits: str = ""
    employment_type: str = "Full-time"
    required_experience: str = "Not specified"
    required_education: str = "Not specified"
    industry: str = "Not specified"
    function: str = "Not specified"
    salary_range: str = "Not specified"
    company_profile: str = ""
    telecommuting: int = 0
    has_company_logo: int = 0
    has_questions: int = 0
    department: str = "Not specified"
    source: str = "unknown"
    url: str = ""
    posted_date: str = ""
    fraudulent: Optional[int] = None  # None for unknown, 0 for real, 1 for fake

class DataSource(ABC):
    """Abstract base class for data sources."""
    
    @abstractmethod
    async def collect_jobs(self, limit: int = 100) -> List[JobPosting]:
        """Collect job postings from this source."""
        pass
    
    @abstractmethod
    def get_source_name(self) -> str:
        """Get the name of this data source."""
        pass

class LinkedInCollector(DataSource):
    """Collect job postings from LinkedIn (simulated)."""
    
    def __init__(self, api_key: str = None):
        self.api_key = api_key
        self.base_url = "https://api.linkedin.com/v2"
        self.session = requests.Session()
        if api_key:
            self.session.headers.update({'Authorization': f'Bearer {api_key}'})
    
    def get_source_name(self) -> str:
        return "LinkedIn"
    
    async def collect_jobs(self, limit: int = 100) -> List[JobPosting]:
        """Collect job postings from LinkedIn."""
        # This is a simulation since we don't have real API access
        # In production, you would use the LinkedIn API
        
        logger.info(f"Collecting {limit} jobs from LinkedIn...")
        
        # Simulate API delay
        await asyncio.sleep(1)
        
        # Generate sample job postings
        jobs = []
        companies = ["Google", "Microsoft", "Apple", "Amazon", "Meta", "Netflix", "Tesla"]
        titles = ["Software Engineer", "Data Scientist", "Product Manager", "UX Designer", "DevOps Engineer"]
        locations = ["San Francisco, CA", "Seattle, WA", "New York, NY", "Austin, TX", "Boston, MA"]
        
        for i in range(min(limit, 50)):  # Limit to 50 for simulation
            job = JobPosting(
                title=f"{titles[i % len(titles)]}",
                company=companies[i % len(companies)],
                location=locations[i % len(locations)],
                description=f"We are looking for a {titles[i % len(titles)]} to join our team. "
                           f"This is a great opportunity to work on cutting-edge technology.",
                requirements="Bachelor's degree in Computer Science or related field. "
                           "3+ years of experience in software development.",
                benefits="Competitive salary, health insurance, 401k matching, flexible work arrangements.",
                employment_type="Full-time",
                required_experience="Mid level",
                required_education="Bachelor",
                industry="Technology",
                function="Engineering",
                source="LinkedIn",
                url=f"https://linkedin.com/jobs/view/{i}",
                posted_date=datetime.now().strftime("%Y-%m-%d"),
                fraudulent=0  # Assume real for LinkedIn
            )
            jobs.append(job)
        
        logger.info(f"Collected {len(jobs)} jobs from LinkedIn")
        return jobs

class IndeedCollector(DataSource):
    """Collect job postings from Indeed (simulated)."""
    
    def __init__(self):
        self.base_url = "https://api.indeed.com"
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
    
    def get_source_name(self) -> str:
        return "Indeed"
    
    async def collect_jobs(self, limit: int = 100) -> List[JobPosting]:
        """Collect job postings from Indeed."""
        logger.info(f"Collecting {limit} jobs from Indeed...")
        
        # Simulate API delay
        await asyncio.sleep(1)
        
        # Generate sample job postings (mix of real and potentially fake)
        jobs = []
        real_companies = ["IBM", "Oracle", "Salesforce", "Adobe", "Intel"]
        suspicious_companies = ["Quick Cash Solutions", "Global Opportunities Inc", "Fast Track Employment"]
        
        for i in range(min(limit, 50)):
            is_suspicious = i % 10 == 0  # 10% suspicious jobs
            
            if is_suspicious:
                job = JobPosting(
                    title="URGENT: Work from Home - Earn $5000/week!",
                    company=suspicious_companies[i % len(suspicious_companies)],
                    location="Remote",
                    description="URGENT: Work from Home - Earn $5000/week! No experience needed! "
                               "Join thousands of people making money online. LIMITED TIME OFFER!",
                    requirements="No experience needed! Just need a computer and internet connection.",
                    benefits="Earn unlimited money! No limits on your income potential.",
                    employment_type="Part-time",
                    required_experience="No experience",
                    required_education="High School",
                    industry="Online",
                    function="Sales",
                    source="Indeed",
                    url=f"https://indeed.com/viewjob?jk={i}",
                    posted_date=datetime.now().strftime("%Y-%m-%d"),
                    fraudulent=1  # Mark as suspicious
                )
            else:
                job = JobPosting(
                    title=f"Senior {['Software Engineer', 'Data Scientist', 'Product Manager'][i % 3]}",
                    company=real_companies[i % len(real_companies)],
                    location="San Francisco, CA",
                    description=f"We are seeking a Senior {['Software Engineer', 'Data Scientist', 'Product Manager'][i % 3]} "
                               f"to join our team. You will work on exciting projects and collaborate with talented engineers.",
                    requirements="5+ years of experience in software development. "
                               "Strong problem-solving skills and communication abilities.",
                    benefits="Competitive salary, comprehensive benefits, professional development opportunities.",
                    employment_type="Full-time",
                    required_experience="Senior level",
                    required_education="Bachelor",
                    industry="Technology",
                    function="Engineering",
                    source="Indeed",
                    url=f"https://indeed.com/viewjob?jk={i}",
                    posted_date=datetime.now().strftime("%Y-%m-%d"),
                    fraudulent=0  # Assume real
                )
            
            jobs.append(job)
        
        logger.info(f"Collected {len(jobs)} jobs from Indeed")
        return jobs

class WebScraperCollector(DataSource):
    """Collect job postings by web scraping (be careful with terms of service)."""
    
    def __init__(self, urls: List[str]):
        self.urls = urls
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
    
    def get_source_name(self) -> str:
        return "WebScraper"
    
    async def collect_jobs(self, limit: int = 100) -> List[JobPosting]:
        """Collect job postings by web scraping."""
        logger.info(f"Collecting {limit} jobs by web scraping...")
        
        jobs = []
        
        for url in self.urls[:min(len(self.urls), limit // 10)]:
            try:
                # Simulate web scraping
                await asyncio.sleep(0.5)  # Be respectful with delays
                
                # This is a simulation - in production you would actually scrape the URL
                job = JobPosting(
                    title="Web Scraped Job",
                    company="Unknown Company",
                    location="Remote",
                    description="This job was collected by web scraping. "
                               "Please verify the authenticity of this posting.",
                    source="WebScraper",
                    url=url,
                    posted_date=datetime.now().strftime("%Y-%m-%d"),
                    fraudulent=None  # Unknown
                )
                jobs.append(job)
                
            except Exception as e:
                logger.warning(f"Failed to scrape {url}: {e}")
        
        logger.info(f"Collected {len(jobs)} jobs by web scraping")
        return jobs

class LiveDataCollector:
    """Main class for collecting live job posting data."""
    
    def __init__(self, config_path: str = "config.yaml"):
        """Initialize the live data collector."""
        self.config_path = config_path
        self.sources: List[DataSource] = []
        self.collected_data: List[JobPosting] = []
        self.last_collection = None
        
        # Initialize data sources
        self._init_sources()
    
    def _init_sources(self):
        """Initialize data sources based on configuration."""
        # Add LinkedIn collector (simulated)
        self.sources.append(LinkedInCollector())
        
        # Add Indeed collector (simulated)
        self.sources.append(IndeedCollector())
        
        # Add web scraper for specific URLs
        urls = [
            "https://example.com/jobs/1",
            "https://example.com/jobs/2",
            "https://example.com/jobs/3"
        ]
        self.sources.append(WebScraperCollector(urls))
        
        logger.info(f"Initialized {len(self.sources)} data sources")
    
    async def collect_all_sources(self, limit_per_source: int = 50) -> List[JobPosting]:
        """Collect job postings from all sources concurrently."""
        logger.info("Starting collection from all sources...")
        
        tasks = []
        for source in self.sources:
            task = asyncio.create_task(source.collect_jobs(limit_per_source))
            tasks.append(task)
        
        # Wait for all tasks to complete
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        all_jobs = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                logger.error(f"Error collecting from {self.sources[i].get_source_name()}: {result}")
            else:
                all_jobs.extend(result)
                logger.info(f"Collected {len(result)} jobs from {self.sources[i].get_source_name()}")
        
        self.collected_data.extend(all_jobs)
        self.last_collection = datetime.now()
        
        logger.info(f"Total jobs collected: {len(all_jobs)}")
        return all_jobs
    
    def save_collected_data(self, filename: str = None) -> Path:
        """Save collected data to file."""
        if not filename:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"live_jobs_{timestamp}.json"
        
        output_path = Path("data/live") / filename
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Convert to dictionary format
        jobs_data = []
        for job in self.collected_data:
            job_dict = {
                'title': job.title,
                'company': job.company,
                'location': job.location,
                'description': job.description,
                'requirements': job.requirements,
                'benefits': job.benefits,
                'employment_type': job.employment_type,
                'required_experience': job.required_experience,
                'required_education': job.required_education,
                'industry': job.industry,
                'function': job.function,
                'salary_range': job.salary_range,
                'company_profile': job.company_profile,
                'telecommuting': job.telecommuting,
                'has_company_logo': job.has_company_logo,
                'has_questions': job.has_questions,
                'department': job.department,
                'source': job.source,
                'url': job.url,
                'posted_date': job.posted_date,
                'fraudulent': job.fraudulent
            }
            jobs_data.append(job_dict)
        
        with open(output_path, 'w') as f:
            json.dump(jobs_data, f, indent=2)
        
        logger.info(f"Saved {len(jobs_data)} jobs to {output_path}")
        return output_path
    
    def load_collected_data(self, filename: str) -> List[JobPosting]:
        """Load collected data from file."""
        file_path = Path("data/live") / filename
        
        if not file_path.exists():
            logger.warning(f"File not found: {file_path}")
            return []
        
        with open(file_path, 'r') as f:
            jobs_data = json.load(f)
        
        jobs = []
        for job_dict in jobs_data:
            job = JobPosting(
                title=job_dict['title'],
                company=job_dict['company'],
                location=job_dict['location'],
                description=job_dict['description'],
                requirements=job_dict.get('requirements', ''),
                benefits=job_dict.get('benefits', ''),
                employment_type=job_dict.get('employment_type', 'Full-time'),
                required_experience=job_dict.get('required_experience', 'Not specified'),
                required_education=job_dict.get('required_education', 'Not specified'),
                industry=job_dict.get('industry', 'Not specified'),
                function=job_dict.get('function', 'Not specified'),
                salary_range=job_dict.get('salary_range', 'Not specified'),
                company_profile=job_dict.get('company_profile', ''),
                telecommuting=job_dict.get('telecommuting', 0),
                has_company_logo=job_dict.get('has_company_logo', 0),
                has_questions=job_dict.get('has_questions', 0),
                department=job_dict.get('department', 'Not specified'),
                source=job_dict.get('source', 'unknown'),
                url=job_dict.get('url', ''),
                posted_date=job_dict.get('posted_date', ''),
                fraudulent=job_dict.get('fraudulent')
            )
            jobs.append(job)
        
        logger.info(f"Loaded {len(jobs)} jobs from {file_path}")
        return jobs
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get statistics about collected data."""
        if not self.collected_data:
            return {'total_jobs': 0, 'sources': {}, 'fraudulent_ratio': 0}
        
        stats = {
            'total_jobs': len(self.collected_data),
            'sources': {},
            'fraudulent_ratio': 0,
            'last_collection': self.last_collection.isoformat() if self.last_collection else None
        }
        
        # Source statistics
        for job in self.collected_data:
            source = job.source
            if source not in stats['sources']:
                stats['sources'][source] = {'count': 0, 'fraudulent': 0}
            stats['sources'][source]['count'] += 1
            if job.fraudulent == 1:
                stats['sources'][source]['fraudulent'] += 1
        
        # Overall fraudulent ratio
        fraudulent_count = sum(1 for job in self.collected_data if job.fraudulent == 1)
        stats['fraudulent_ratio'] = fraudulent_count / len(self.collected_data)
        
        return stats
    
    def filter_jobs(self, criteria: Dict[str, Any]) -> List[JobPosting]:
        """Filter jobs based on criteria."""
        filtered_jobs = self.collected_data
        
        if 'source' in criteria:
            filtered_jobs = [job for job in filtered_jobs if job.source == criteria['source']]
        
        if 'fraudulent' in criteria:
            filtered_jobs = [job for job in filtered_jobs if job.fraudulent == criteria['fraudulent']]
        
        if 'location' in criteria:
            filtered_jobs = [job for job in filtered_jobs if criteria['location'].lower() in job.location.lower()]
        
        if 'company' in criteria:
            filtered_jobs = [job for job in filtered_jobs if criteria['company'].lower() in job.company.lower()]
        
        return filtered_jobs

async def main():
    """Test the live data collector."""
    collector = LiveDataCollector()
    
    # Collect data from all sources
    jobs = await collector.collect_all_sources(limit_per_source=20)
    
    # Save collected data
    output_path = collector.save_collected_data()
    
    # Get statistics
    stats = collector.get_statistics()
    print("Collection Statistics:")
    print(json.dumps(stats, indent=2))
    
    # Filter jobs
    real_jobs = collector.filter_jobs({'fraudulent': 0})
    fake_jobs = collector.filter_jobs({'fraudulent': 1})
    
    print(f"\nReal jobs: {len(real_jobs)}")
    print(f"Fake jobs: {len(fake_jobs)}")
    
    # Show sample jobs
    print("\nSample Real Job:")
    if real_jobs:
        job = real_jobs[0]
        print(f"Title: {job.title}")
        print(f"Company: {job.company}")
        print(f"Source: {job.source}")
    
    print("\nSample Fake Job:")
    if fake_jobs:
        job = fake_jobs[0]
        print(f"Title: {job.title}")
        print(f"Company: {job.company}")
        print(f"Source: {job.source}")

if __name__ == "__main__":
    asyncio.run(main())
