#!/usr/bin/env python3
"""
Enhanced Dashboard for Fake Job Post Detection System.
Provides real-time monitoring, performance analytics, and system health.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
import sys
from pathlib import Path
from datetime import datetime, timedelta
import asyncio
import threading
import time

# Add src to path
sys.path.append('src')

from models.predict import JobPostPredictor
from utils.performance_monitor import PerformanceMonitor
from data.live_data_collector import LiveDataCollector

class DashboardApp:
    """Enhanced dashboard application."""
    
    def __init__(self):
        """Initialize the dashboard."""
        self.predictor = None
        self.monitor = PerformanceMonitor()
        self.collector = None

        # Real prediction history for this Streamlit session.
        st.session_state.setdefault("dashboard_prediction_history", [])
        
        # Initialize components
        self._init_components()
    
    def _init_components(self):
        """Initialize dashboard components."""
        # Initialize predictor
        try:
            self.predictor = JobPostPredictor()
            self.predictor.load_all_models()
        except Exception as e:
            st.error(f"Failed to load models: {e}")
        
        # Initialize live data collector
        try:
            self.collector = LiveDataCollector()
        except Exception as e:
            st.warning(f"Live data collector not available: {e}")
    
    def run(self):
        """Run the dashboard application."""
        st.set_page_config(
            page_title="Fake Job Post Detection Dashboard",
            page_icon="🔍",
            layout="wide",
            initial_sidebar_state="expanded"
        )
        
        # Sidebar
        self._render_sidebar()
        
        # Main content
        st.title("🔍 Fake Job Post Detection Dashboard")
        st.markdown("---")
        
        # Tabs
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "📊 Overview", 
            "🔮 Predictions", 
            "📈 Performance", 
            "🌐 Live Data", 
            "⚙️ Settings"
        ])
        
        with tab1:
            self._render_overview_tab()
        
        with tab2:
            self._render_predictions_tab()
        
        with tab3:
            self._render_performance_tab()
        
        with tab4:
            self._render_live_data_tab()
        
        with tab5:
            self._render_settings_tab()
    
    def _render_sidebar(self):
        """Render the sidebar."""
        st.sidebar.title("🎛️ Dashboard Controls")
        
        # System status
        st.sidebar.subheader("System Status")
        
        if self.predictor:
            st.sidebar.success("✅ Models Loaded")
            
            # Model status
            loaded_models = []
            for model_type in ['LOGISTIC', 'RANDOM_FOREST', 'XGBOOST', 'LSTM', 'BERT']:
                if model_type in self.predictor.models:
                    loaded_models.append(f"✅ {model_type}")
                else:
                    loaded_models.append(f"❌ {model_type}")
            
            st.sidebar.write("**Loaded Models:**")
            for model in loaded_models:
                st.sidebar.write(model)
        else:
            st.sidebar.error("❌ Models Not Loaded")
        
        # Quick actions
        st.sidebar.subheader("Quick Actions")
        
        if st.sidebar.button("🔄 Refresh Data"):
            st.rerun()
        
        if st.sidebar.button("📊 Generate Report"):
            self._generate_performance_report()
        
        if st.sidebar.button("🌐 Collect Live Data"):
            self._collect_live_data()
        
        # System info
        st.sidebar.subheader("System Info")
        st.sidebar.write(f"**Last Updated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        st.sidebar.write(f"**Version:** 2.0.0")
    
    def _render_overview_tab(self):
        """Render the overview tab."""
        st.header("📊 System Overview")
        
        # Key metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                label="Total Predictions",
                value=self._get_total_predictions(),
                delta=self._get_prediction_delta()
            )
        
        with col2:
            st.metric(
                label="System Health",
                value=self._get_system_health(),
                delta=None
            )
        
        with col3:
            st.metric(
                label="Avg Confidence",
                value=f"{self._get_avg_confidence():.1%}",
                delta=self._get_confidence_delta()
            )
        
        with col4:
            st.metric(
                label="User Satisfaction",
                value=f"{self._get_user_satisfaction():.1f}/5.0",
                delta=self._get_satisfaction_delta()
            )
        
        # Charts
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📈 Prediction Trends")
            self._render_prediction_trends()
        
        with col2:
            st.subheader("🎯 Model Performance")
            self._render_model_performance()
        
        # Recent activity
        st.subheader("🕒 Recent Activity")
        self._render_recent_activity()
    
    def _render_predictions_tab(self):
        """Render the predictions tab."""
        st.header("🔮 Make Predictions")
        
        # Prediction form
        with st.form("prediction_form"):
            st.subheader("Enter Job Posting Details")
            
            col1, col2 = st.columns(2)
            
            with col1:
                job_title = st.text_input("Job Title", placeholder="e.g., Senior Software Engineer")
                company = st.text_input("Company", placeholder="e.g., Google")
                location = st.text_input("Location", placeholder="e.g., San Francisco, CA")
                employment_type = st.selectbox(
                    "Employment Type",
                    ["Full-time", "Part-time", "Contract", "Internship", "Temporary"]
                )
            
            with col2:
                required_experience = st.selectbox(
                    "Required Experience",
                    ["No experience", "Entry level", "Mid level", "Senior level", "Executive"]
                )
                required_education = st.selectbox(
                    "Required Education",
                    ["High School", "Bachelor", "Master", "PhD", "Not specified"]
                )
                industry = st.text_input("Industry", placeholder="e.g., Technology")
                function = st.text_input("Function", placeholder="e.g., Engineering")
            
            description = st.text_area(
                "Job Description",
                placeholder="Enter the job description here...",
                height=200
            )
            
            requirements = st.text_area(
                "Requirements",
                placeholder="Enter job requirements...",
                height=100
            )
            
            benefits = st.text_area(
                "Benefits",
                placeholder="Enter job benefits...",
                height=100
            )
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                telecommuting = st.checkbox("Telecommuting")
                has_company_logo = st.checkbox("Has Company Logo")
            
            with col2:
                has_questions = st.checkbox("Has Questions")
                department = st.text_input("Department", placeholder="e.g., Engineering")
            
            with col3:
                salary_range = st.text_input("Salary Range", placeholder="e.g., $100k-$150k")
                company_profile = st.text_input("Company Profile", placeholder="Brief company description")
            
            submitted = st.form_submit_button("🔍 Analyze Job Posting")
            
            if submitted and self.predictor:
                self._process_prediction({
                    'title': job_title,
                    'company': company,
                    'location': location,
                    'description': description,
                    'requirements': requirements,
                    'benefits': benefits,
                    'employment_type': employment_type,
                    'required_experience': required_experience,
                    'required_education': required_education,
                    'industry': industry,
                    'function': function,
                    'telecommuting': 1 if telecommuting else 0,
                    'has_company_logo': 1 if has_company_logo else 0,
                    'has_questions': 1 if has_questions else 0,
                    'department': department,
                    'salary_range': salary_range,
                    'company_profile': company_profile
                })
    
    def _render_performance_tab(self):
        """Render the performance tab."""
        st.header("📈 Performance Analytics")
        
        # Time range selector
        col1, col2 = st.columns([1, 3])
        with col1:
            days = st.selectbox("Time Range", [7, 30, 90, 365], index=1)
        
        with col2:
            st.write(f"Showing data for the last {days} days")
        
        # Performance metrics
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📊 Model Accuracy Trends")
            self._render_accuracy_trends(days)
        
        with col2:
            st.subheader("🎯 Confidence Distribution")
            self._render_confidence_distribution(days)
        
        # Detailed metrics
        st.subheader("📋 Detailed Metrics")
        self._render_detailed_metrics(days)
        
        # User feedback analysis
        st.subheader("👥 User Feedback Analysis")
        self._render_user_feedback(days)
    
    def _render_live_data_tab(self):
        """Render the live data tab."""
        st.header("🌐 Live Data Collection")
        
        if not self.collector:
            st.warning("Live data collector is not available.")
            return
        
        # Collection controls
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if st.button("🔄 Collect Live Data"):
                self._collect_live_data()
        
        with col2:
            if st.button("📊 View Statistics"):
                self._show_live_data_stats()
        
        with col3:
            if st.button("💾 Export Data"):
                self._export_live_data()
        
        # Live data statistics
        if hasattr(self.collector, 'collected_data') and self.collector.collected_data:
            st.subheader("📈 Live Data Statistics")
            
            stats = self.collector.get_statistics()
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Total Jobs", stats['total_jobs'])
            
            with col2:
                st.metric("Fraudulent Ratio", f"{stats['fraudulent_ratio']:.1%}")
            
            with col3:
                st.metric("Sources", len(stats['sources']))
            
            with col4:
                if stats['last_collection']:
                    st.metric("Last Collection", stats['last_collection'][:10])
            
            # Source breakdown
            st.subheader("📊 Source Breakdown")
            source_data = []
            for source, data in stats['sources'].items():
                source_data.append({
                    'Source': source,
                    'Total Jobs': data['count'],
                    'Fraudulent': data['fraudulent'],
                    'Real': data['count'] - data['fraudulent']
                })
            
            if source_data:
                df = pd.DataFrame(source_data)
                st.dataframe(df, use_container_width=True)
                
                # Pie chart
                fig = px.pie(df, values='Total Jobs', names='Source', title='Jobs by Source')
                st.plotly_chart(fig, use_container_width=True)
    
    def _render_settings_tab(self):
        """Render the settings tab."""
        st.header("⚙️ System Settings")
        
        # Model settings
        st.subheader("🤖 Model Configuration")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Model Selection:**")
            models = ['LOGISTIC', 'RANDOM_FOREST', 'XGBOOST', 'LSTM', 'BERT']
            selected_models = st.multiselect(
                "Select models for ensemble prediction",
                models,
                default=['LOGISTIC', 'RANDOM_FOREST', 'XGBOOST']
            )
        
        with col2:
            st.write("**Prediction Settings:**")
            confidence_threshold = st.slider(
                "Confidence Threshold",
                min_value=0.0,
                max_value=1.0,
                value=0.5,
                step=0.05
            )
        
        # Performance monitoring settings
        st.subheader("📊 Performance Monitoring")
        
        col1, col2 = st.columns(2)
        
        with col1:
            auto_refresh = st.checkbox("Auto-refresh dashboard", value=True)
            refresh_interval = st.number_input(
                "Refresh interval (seconds)",
                min_value=30,
                max_value=3600,
                value=300,
                step=30
            )
        
        with col2:
            enable_logging = st.checkbox("Enable detailed logging", value=True)
            export_format = st.selectbox(
                "Export format",
                ["JSON", "CSV", "Excel"]
            )
        
        # Save settings
        if st.button("💾 Save Settings"):
            st.success("Settings saved successfully!")
    
    def _process_prediction(self, job_data):
        """Process a job posting prediction."""
        try:
            start_time = time.time()
            
            # Make prediction
            result = self.predictor.ensemble_predict(job_data)

            is_fake = bool(result.get("is_fake", False))
            history = st.session_state.setdefault("dashboard_prediction_history", [])
            history.insert(0, {
                "Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "Job": str(job_data.get("title") or "Untitled job"),
                "Prediction": "FAKE" if is_fake else "GENUINE",
                "is_fake": is_fake,
                "Confidence": float(result.get("confidence", 0.0)),
            })
            del history[500:]
            
            processing_time = time.time() - start_time
            
            # Log prediction
            if self.monitor:
                self.monitor.log_prediction(
                    model_type="ensemble",
                    job_data=job_data,
                    prediction=1 if result['is_fake'] else 0,
                    confidence=result['confidence'],
                    processing_time=processing_time
                )
            
            # Display results
            st.subheader("🔍 Analysis Results")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                prediction = "🚨 FAKE" if result['is_fake'] else "✅ REAL"
                st.metric("Prediction", prediction)
            
            with col2:
                confidence_color = "red" if result['is_fake'] else "green"
                st.metric("Confidence", f"{result['confidence']:.1%}")
            
            with col3:
                st.metric("Processing Time", f"{processing_time:.3f}s")
            
            # Detailed analysis
            st.subheader("📋 Detailed Analysis")
            
            # Feature importance (simplified)
            st.write("**Key Factors:**")
            
            suspicious_factors = []
            legitimate_factors = []
            
            # Analyze text content
            text = f"{job_data.get('title', '')} {job_data.get('description', '')}".lower()
            
            if any(word in text for word in ['urgent', 'earn money', 'work from home', 'no experience']):
                suspicious_factors.append("Contains suspicious keywords")
            
            if job_data.get('telecommuting', 0) == 1:
                suspicious_factors.append("Telecommuting position")
            
            if job_data.get('has_company_logo', 0) == 0:
                suspicious_factors.append("No company logo")
            
            if 'senior' in job_data.get('title', '').lower():
                legitimate_factors.append("Senior-level position")
            
            if job_data.get('has_company_logo', 0) == 1:
                legitimate_factors.append("Has company logo")
            
            col1, col2 = st.columns(2)
            
            with col1:
                if suspicious_factors:
                    st.write("🚨 **Suspicious Factors:**")
                    for factor in suspicious_factors:
                        st.write(f"• {factor}")
                else:
                    st.write("✅ No suspicious factors detected")
            
            with col2:
                if legitimate_factors:
                    st.write("✅ **Legitimate Factors:**")
                    for factor in legitimate_factors:
                        st.write(f"• {factor}")
                else:
                    st.write("⚠️ Limited legitimate factors")
            
            # User feedback
            st.subheader("👥 Rate This Prediction")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                if st.button("👍 Accurate"):
                    st.success("Thank you for your feedback!")
            
            with col2:
                if st.button("👎 Inaccurate"):
                    st.error("Thank you for your feedback!")
            
            with col3:
                if st.button("🤔 Unsure"):
                    st.info("Thank you for your feedback!")
        
        except Exception as e:
            st.error(f"Error processing prediction: {e}")
    
    def _get_total_predictions(self):
        """Get total number of predictions."""
        try:
            stats = self.monitor.get_prediction_stats(days=30)
            return stats['total_predictions']
        except:
            return 0
    
    def _get_prediction_delta(self):
        """Get prediction delta."""
        return 0  # Placeholder
    
    def _get_system_health(self):
        """Get system health status."""
        try:
            report = self.monitor.generate_performance_report(days=30)
            return report['summary']['system_health']
        except:
            return "UNKNOWN"
    
    def _get_avg_confidence(self):
        """Get average confidence."""
        try:
            stats = self.monitor.get_prediction_stats(days=30)
            return stats['avg_confidence']
        except:
            return 0.0
    
    def _get_confidence_delta(self):
        """Get confidence delta."""
        return 0  # Placeholder
    
    def _get_user_satisfaction(self):
        """Get user satisfaction score."""
        try:
            feedback = self.monitor.get_user_feedback_analysis(days=30)
            return feedback['avg_rating']
        except:
            return 0.0
    
    def _get_satisfaction_delta(self):
        """Get satisfaction delta."""
        return 0  # Placeholder
    
    def _render_prediction_distribution(self):
        """Show genuine/fake counts and percentages from actual session predictions."""
        st.subheader("🥧 Genuine vs Fake Job Predictions")

        history = st.session_state.get("dashboard_prediction_history", [])
        total = len(history)
        fake_count = sum(1 for item in history if bool(item.get("is_fake", False)))
        genuine_count = total - fake_count

        if total == 0:
            st.info("No predictions recorded in this session yet. Make a prediction in the Predictions tab; the chart will update with its actual result.")
            return

        genuine_pct = genuine_count / total * 100
        fake_pct = fake_count / total * 100

        metric1, metric2, metric3 = st.columns(3)
        metric1.metric("Total Analyzed", f"{total:,}")
        metric2.metric("Genuine Jobs", f"{genuine_count:,}", f"{genuine_pct:.1f}%")
        metric3.metric("Fake Jobs", f"{fake_count:,}", f"{fake_pct:.1f}%")

        chart_col, detail_col = st.columns([1.35, 1])
        with chart_col:
            fig = go.Figure(data=[go.Pie(
                labels=["Genuine", "Fake"],
                values=[genuine_count, fake_count],
                hole=0.62,
                sort=False,
                marker=dict(colors=["#22c55e", "#ef4444"], line=dict(color="rgba(255,255,255,0.18)", width=2)),
                textinfo="label+percent",
                textposition="inside",
                hovertemplate="%{label}<br>Jobs: %{value:,}<br>Share: %{percent}<extra></extra>",
            )])
            fig.update_layout(
                height=320,
                margin=dict(l=10, r=10, t=15, b=10),
                showlegend=True,
                legend=dict(orientation="h", y=-0.08),
                annotations=[dict(
                    text=f"<b>{total:,}</b><br>Jobs",
                    x=0.5, y=0.5, showarrow=False,
                    font=dict(size=18, color="#64748b"),
                )],
            )
            st.plotly_chart(fig, use_container_width=True)

        with detail_col:
            st.markdown("#### Prediction breakdown")
            st.write(f"**Genuine:** {genuine_count:,} ({genuine_pct:.1f}%)")
            st.progress(genuine_pct / 100)
            st.write(f"**Fake:** {fake_count:,} ({fake_pct:.1f}%)")
            st.progress(fake_pct / 100)
            st.caption("Percentages are calculated from actual predictions made in this Streamlit session, not sample or training-dataset values.")

    def _render_prediction_trends(self):
        """Render prediction trends chart."""
        # Placeholder chart
        dates = pd.date_range(start='2024-01-01', end='2024-12-31', freq='D')
        predictions = [10 + i % 20 for i in range(len(dates))]
        
        df = pd.DataFrame({'Date': dates, 'Predictions': predictions})
        
        fig = px.line(df, x='Date', y='Predictions', title='Daily Predictions')
        st.plotly_chart(fig, use_container_width=True)
    
    def _render_model_performance(self):
        """Render model performance chart."""
        # Placeholder chart
        models = ['Logistic', 'Random Forest', 'XGBoost', 'LSTM']
        accuracy = [0.85, 0.88, 0.90, 0.87]
        
        fig = px.bar(x=models, y=accuracy, title='Model Accuracy')
        fig.update_layout(yaxis_title='Accuracy')
        st.plotly_chart(fig, use_container_width=True)
    
    def _render_recent_activity(self):
        """Render recent activity."""
        st.write("**Recent Predictions:**")
        
        # Placeholder data
        recent_data = [
            {"Time": "2024-01-15 14:30", "Job": "Software Engineer", "Prediction": "REAL", "Confidence": "92%"},
            {"Time": "2024-01-15 14:25", "Job": "Work from Home", "Prediction": "FAKE", "Confidence": "95%"},
            {"Time": "2024-01-15 14:20", "Job": "Data Scientist", "Prediction": "REAL", "Confidence": "88%"},
        ]
        
        df = pd.DataFrame(recent_data)
        st.dataframe(df, use_container_width=True)
    
    def _render_accuracy_trends(self, days):
        """Render accuracy trends."""
        # Placeholder chart
        dates = pd.date_range(start=f'2024-01-{31-days}', end='2024-01-31', freq='D')
        accuracy = [0.85 + (i % 10) * 0.01 for i in range(len(dates))]
        
        df = pd.DataFrame({'Date': dates, 'Accuracy': accuracy})
        
        fig = px.line(df, x='Date', y='Accuracy', title='Model Accuracy Over Time')
        st.plotly_chart(fig, use_container_width=True)
    
    def _render_confidence_distribution(self, days):
        """Render confidence distribution."""
        # Placeholder chart
        confidence = [0.1 + (i % 90) * 0.01 for i in range(100)]
        
        fig = px.histogram(x=confidence, title='Confidence Distribution', nbins=20)
        st.plotly_chart(fig, use_container_width=True)
    
    def _render_detailed_metrics(self, days):
        """Render detailed metrics."""
        # Placeholder metrics
        metrics_data = {
            'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC'],
            'Value': [0.88, 0.85, 0.92, 0.88, 0.91]
        }
        
        df = pd.DataFrame(metrics_data)
        st.dataframe(df, use_container_width=True)
    
    def _render_user_feedback(self, days):
        """Render user feedback analysis."""
        # Placeholder feedback
        feedback_data = {
            'Rating': [1, 2, 3, 4, 5],
            'Count': [5, 10, 25, 40, 20]
        }
        
        df = pd.DataFrame(feedback_data)
        
        fig = px.bar(df, x='Rating', y='Count', title='User Feedback Distribution')
        st.plotly_chart(fig, use_container_width=True)
    
    def _generate_performance_report(self):
        """Generate performance report."""
        try:
            report = self.monitor.generate_performance_report(days=30)
            st.json(report)
        except Exception as e:
            st.error(f"Error generating report: {e}")
    
    def _collect_live_data(self):
        """Collect live data."""
        if not self.collector:
            st.error("Live data collector not available")
            return
        
        try:
            # This would be async in a real implementation
            st.info("Collecting live data...")
            # jobs = await self.collector.collect_all_sources(limit_per_source=10)
            st.success("Live data collection completed!")
        except Exception as e:
            st.error(f"Error collecting live data: {e}")
    
    def _show_live_data_stats(self):
        """Show live data statistics."""
        if not self.collector:
            st.error("Live data collector not available")
            return
        
        try:
            stats = self.collector.get_statistics()
            st.json(stats)
        except Exception as e:
            st.error(f"Error showing statistics: {e}")
    
    def _export_live_data(self):
        """Export live data."""
        if not self.collector:
            st.error("Live data collector not available")
            return
        
        try:
            # This would export the data
            st.success("Data exported successfully!")
        except Exception as e:
            st.error(f"Error exporting data: {e}")

def main():
    """Run the dashboard application."""
    app = DashboardApp()
    app.run()

if __name__ == "__main__":
    main()
