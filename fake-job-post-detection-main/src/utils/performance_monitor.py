#!/usr/bin/env python3
"""
Performance monitoring system for Fake Job Post Detection.
Tracks model performance, predictions, and provides analytics.
"""

import json
import sqlite3
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Any, Optional
import logging
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict

logger = logging.getLogger(__name__)

class PerformanceMonitor:
    """Monitor and track model performance over time."""
    
    def __init__(self, db_path: str = "data/performance.db"):
        """Initialize the performance monitor."""
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_database()
    
    def init_database(self):
        """Initialize the SQLite database."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Create predictions table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                model_type TEXT NOT NULL,
                job_title TEXT,
                company TEXT,
                prediction INTEGER NOT NULL,
                confidence REAL NOT NULL,
                is_fake BOOLEAN NOT NULL,
                user_feedback INTEGER,
                processing_time REAL,
                features_used TEXT
            )
        ''')
        
        # Create model_performance table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS model_performance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                model_type TEXT NOT NULL,
                accuracy REAL,
                precision REAL,
                recall REAL,
                f1_score REAL,
                roc_auc REAL,
                num_samples INTEGER
            )
        ''')
        
        # Create user_feedback table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS user_feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                prediction_id INTEGER,
                user_rating INTEGER,
                user_comment TEXT,
                FOREIGN KEY (prediction_id) REFERENCES predictions (id)
            )
        ''')
        
        conn.commit()
        conn.close()
        logger.info(f"Performance database initialized at {self.db_path}")
    
    def log_prediction(self, model_type: str, job_data: Dict[str, Any], 
                      prediction: int, confidence: float, processing_time: float = None):
        """Log a prediction for monitoring."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO predictions 
            (model_type, job_title, company, prediction, confidence, is_fake, processing_time, features_used)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            model_type,
            job_data.get('title', ''),
            job_data.get('company', ''),
            prediction,
            confidence,
            bool(prediction),
            processing_time,
            json.dumps(list(job_data.keys()))
        ))
        
        conn.commit()
        conn.close()
        logger.debug(f"Logged prediction: {model_type} -> {prediction} (confidence: {confidence:.3f})")
    
    def log_model_performance(self, model_type: str, metrics: Dict[str, float], num_samples: int):
        """Log model performance metrics."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO model_performance 
            (model_type, accuracy, precision, recall, f1_score, roc_auc, num_samples)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (
            model_type,
            metrics.get('accuracy', 0.0),
            metrics.get('precision', 0.0),
            metrics.get('recall', 0.0),
            metrics.get('f1_score', 0.0),
            metrics.get('roc_auc', 0.0),
            num_samples
        ))
        
        conn.commit()
        conn.close()
        logger.info(f"Logged performance for {model_type}: accuracy={metrics.get('accuracy', 0.0):.3f}")
    
    def log_user_feedback(self, prediction_id: int, rating: int, comment: str = ""):
        """Log user feedback on predictions."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO user_feedback (prediction_id, user_rating, user_comment)
            VALUES (?, ?, ?)
        ''', (prediction_id, rating, comment))
        
        conn.commit()
        conn.close()
        logger.info(f"Logged user feedback: prediction_id={prediction_id}, rating={rating}")
    
    def get_prediction_stats(self, days: int = 30) -> Dict[str, Any]:
        """Get prediction statistics for the last N days."""
        conn = sqlite3.connect(self.db_path)
        
        # Get predictions from last N days
        cutoff_date = datetime.now() - timedelta(days=days)
        
        query = '''
            SELECT 
                model_type,
                COUNT(*) as total_predictions,
                AVG(confidence) as avg_confidence,
                SUM(CASE WHEN prediction = 1 THEN 1 ELSE 0 END) as fake_predictions,
                SUM(CASE WHEN prediction = 0 THEN 1 ELSE 0 END) as real_predictions,
                AVG(processing_time) as avg_processing_time
            FROM predictions 
            WHERE timestamp >= ?
            GROUP BY model_type
        '''
        
        df = pd.read_sql_query(query, conn, params=(cutoff_date,))
        conn.close()
        
        stats = {
            'total_predictions': df['total_predictions'].sum(),
            'models': df.to_dict('records'),
            'fake_ratio': df['fake_predictions'].sum() / df['total_predictions'].sum() if df['total_predictions'].sum() > 0 else 0,
            'avg_confidence': df['avg_confidence'].mean(),
            'avg_processing_time': df['avg_processing_time'].mean()
        }
        
        return stats
    
    def get_model_performance_trends(self, days: int = 30) -> Dict[str, Any]:
        """Get model performance trends over time."""
        conn = sqlite3.connect(self.db_path)
        
        cutoff_date = datetime.now() - timedelta(days=days)
        
        query = '''
            SELECT 
                model_type,
                timestamp,
                accuracy,
                precision,
                recall,
                f1_score,
                roc_auc,
                num_samples
            FROM model_performance 
            WHERE timestamp >= ?
            ORDER BY timestamp
        '''
        
        df = pd.read_sql_query(query, conn, params=(cutoff_date,))
        conn.close()
        
        if df.empty:
            return {'trends': [], 'models': []}
        
        # Calculate trends
        trends = {}
        for model_type in df['model_type'].unique():
            model_data = df[df['model_type'] == model_type]
            if len(model_data) > 1:
                trends[model_type] = {
                    'accuracy_trend': np.polyfit(range(len(model_data)), model_data['accuracy'], 1)[0],
                    'latest_accuracy': model_data['accuracy'].iloc[-1],
                    'best_accuracy': model_data['accuracy'].max(),
                    'num_evaluations': len(model_data)
                }
        
        return {
            'trends': trends,
            'models': df.to_dict('records')
        }
    
    def get_user_feedback_analysis(self, days: int = 30) -> Dict[str, Any]:
        """Analyze user feedback on predictions."""
        conn = sqlite3.connect(self.db_path)
        
        cutoff_date = datetime.now() - timedelta(days=days)
        
        query = '''
            SELECT 
                p.model_type,
                p.prediction,
                p.confidence,
                uf.user_rating,
                uf.user_comment
            FROM predictions p
            JOIN user_feedback uf ON p.id = uf.prediction_id
            WHERE p.timestamp >= ?
        '''
        
        df = pd.read_sql_query(query, conn, params=(cutoff_date,))
        conn.close()
        
        if df.empty:
            return {'feedback_count': 0, 'avg_rating': 0, 'accuracy_discrepancies': []}
        
        analysis = {
            'feedback_count': len(df),
            'avg_rating': df['user_rating'].mean(),
            'rating_distribution': df['user_rating'].value_counts().to_dict(),
            'model_feedback': df.groupby('model_type')['user_rating'].agg(['count', 'mean']).to_dict('index'),
            'accuracy_discrepancies': []
        }
        
        # Find cases where user disagreed with model
        for _, row in df.iterrows():
            if row['user_rating'] <= 2 and row['confidence'] > 0.8:  # High confidence but low user rating
                analysis['accuracy_discrepancies'].append({
                    'model_type': row['model_type'],
                    'prediction': row['prediction'],
                    'confidence': row['confidence'],
                    'user_rating': row['user_rating'],
                    'comment': row['user_comment']
                })
        
        return analysis
    
    def generate_performance_report(self, days: int = 30) -> Dict[str, Any]:
        """Generate a comprehensive performance report."""
        prediction_stats = self.get_prediction_stats(days)
        performance_trends = self.get_model_performance_trends(days)
        feedback_analysis = self.get_user_feedback_analysis(days)
        
        report = {
            'report_date': datetime.now().isoformat(),
            'period_days': days,
            'prediction_stats': prediction_stats,
            'performance_trends': performance_trends,
            'feedback_analysis': feedback_analysis,
            'summary': {
                'total_predictions': prediction_stats['total_predictions'],
                'fake_detection_rate': prediction_stats['fake_ratio'],
                'avg_confidence': prediction_stats['avg_confidence'],
                'user_satisfaction': feedback_analysis['avg_rating'],
                'system_health': self._calculate_system_health(prediction_stats, performance_trends, feedback_analysis)
            }
        }
        
        return report
    
    def _calculate_system_health(self, prediction_stats: Dict, performance_trends: Dict, feedback_analysis: Dict) -> str:
        """Calculate overall system health score."""
        health_score = 0
        
        # Prediction volume (0-25 points)
        if prediction_stats['total_predictions'] > 100:
            health_score += 25
        elif prediction_stats['total_predictions'] > 50:
            health_score += 15
        elif prediction_stats['total_predictions'] > 10:
            health_score += 10
        
        # Confidence levels (0-25 points)
        if prediction_stats['avg_confidence'] > 0.8:
            health_score += 25
        elif prediction_stats['avg_confidence'] > 0.6:
            health_score += 15
        elif prediction_stats['avg_confidence'] > 0.4:
            health_score += 10
        
        # User satisfaction (0-25 points)
        if feedback_analysis['avg_rating'] > 4:
            health_score += 25
        elif feedback_analysis['avg_rating'] > 3:
            health_score += 15
        elif feedback_analysis['avg_rating'] > 2:
            health_score += 10
        
        # Performance trends (0-25 points)
        if isinstance(performance_trends['trends'], dict):
            positive_trends = sum(1 for trend in performance_trends['trends'].values() 
                                if trend['accuracy_trend'] > 0)
            if positive_trends > 0:
                health_score += 25
            elif positive_trends == 0:
                health_score += 10
        else:
            health_score += 10  # Default score if no trends data
        
        # Determine health status
        if health_score >= 80:
            return "EXCELLENT"
        elif health_score >= 60:
            return "GOOD"
        elif health_score >= 40:
            return "FAIR"
        else:
            return "NEEDS_ATTENTION"
    
    def create_performance_visualizations(self, days: int = 30, save_path: str = "results/performance_plots"):
        """Create performance visualization plots."""
        save_path = Path(save_path)
        save_path.mkdir(parents=True, exist_ok=True)
        
        conn = sqlite3.connect(self.db_path)
        
        # 1. Prediction volume over time
        query = '''
            SELECT DATE(timestamp) as date, COUNT(*) as predictions
            FROM predictions 
            WHERE timestamp >= date('now', '-{} days')
            GROUP BY DATE(timestamp)
            ORDER BY date
        '''.format(days)
        
        df_predictions = pd.read_sql_query(query, conn)
        
        plt.figure(figsize=(12, 8))
        
        # Subplot 1: Prediction volume
        plt.subplot(2, 2, 1)
        plt.plot(df_predictions['date'], df_predictions['predictions'], marker='o')
        plt.title('Daily Prediction Volume')
        plt.xlabel('Date')
        plt.ylabel('Number of Predictions')
        plt.xticks(rotation=45)
        
        # Subplot 2: Model performance over time
        query = '''
            SELECT model_type, timestamp, accuracy
            FROM model_performance 
            WHERE timestamp >= date('now', '-{} days')
            ORDER BY timestamp
        '''.format(days)
        
        df_performance = pd.read_sql_query(query, conn)
        
        plt.subplot(2, 2, 2)
        for model_type in df_performance['model_type'].unique():
            model_data = df_performance[df_performance['model_type'] == model_type]
            plt.plot(model_data['timestamp'], model_data['accuracy'], marker='o', label=model_type)
        plt.title('Model Accuracy Over Time')
        plt.xlabel('Date')
        plt.ylabel('Accuracy')
        plt.legend()
        plt.xticks(rotation=45)
        
        # Subplot 3: Confidence distribution
        query = '''
            SELECT confidence, prediction
            FROM predictions 
            WHERE timestamp >= date('now', '-{} days')
        '''.format(days)
        
        df_confidence = pd.read_sql_query(query, conn)
        
        plt.subplot(2, 2, 3)
        plt.hist(df_confidence[df_confidence['prediction'] == 0]['confidence'], 
                alpha=0.7, label='Real', bins=20)
        plt.hist(df_confidence[df_confidence['prediction'] == 1]['confidence'], 
                alpha=0.7, label='Fake', bins=20)
        plt.title('Confidence Distribution by Prediction')
        plt.xlabel('Confidence')
        plt.ylabel('Frequency')
        plt.legend()
        
        # Subplot 4: User feedback distribution
        query = '''
            SELECT uf.user_rating, COUNT(*) as count
            FROM user_feedback uf
            JOIN predictions p ON uf.prediction_id = p.id
            WHERE p.timestamp >= date('now', '-{} days')
            GROUP BY uf.user_rating
        '''.format(days)
        
        df_feedback = pd.read_sql_query(query, conn)
        
        plt.subplot(2, 2, 4)
        if not df_feedback.empty:
            plt.bar(df_feedback['user_rating'], df_feedback['count'])
            plt.title('User Feedback Distribution')
            plt.xlabel('Rating')
            plt.ylabel('Count')
        
        conn.close()
        
        plt.tight_layout()
        plt.savefig(save_path / 'performance_overview.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Performance visualizations saved to {save_path}")
    
    def export_data(self, format: str = 'json', output_path: str = "results/performance_data"):
        """Export performance data for external analysis."""
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)
        
        conn = sqlite3.connect(self.db_path)
        
        # Export predictions
        predictions_df = pd.read_sql_query("SELECT * FROM predictions", conn)
        performance_df = pd.read_sql_query("SELECT * FROM model_performance", conn)
        feedback_df = pd.read_sql_query("SELECT * FROM user_feedback", conn)
        
        conn.close()
        
        if format == 'json':
            predictions_df.to_json(output_path / 'predictions.json', orient='records', indent=2)
            performance_df.to_json(output_path / 'model_performance.json', orient='records', indent=2)
            feedback_df.to_json(output_path / 'user_feedback.json', orient='records', indent=2)
        elif format == 'csv':
            predictions_df.to_csv(output_path / 'predictions.csv', index=False)
            performance_df.to_csv(output_path / 'model_performance.csv', index=False)
            feedback_df.to_csv(output_path / 'user_feedback.csv', index=False)
        
        logger.info(f"Performance data exported to {output_path} in {format} format")

def main():
    """Test the performance monitor."""
    monitor = PerformanceMonitor()
    
    # Generate a sample report
    report = monitor.generate_performance_report(days=30)
    print("Performance Report:")
    print(json.dumps(report, indent=2))
    
    # Create visualizations
    monitor.create_performance_visualizations(days=30)
    
    # Export data
    monitor.export_data(format='json')

if __name__ == "__main__":
    main()
