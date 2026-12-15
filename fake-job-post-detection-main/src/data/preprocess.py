#!/usr/bin/env python3
"""
Data preprocessing module for Fake Job Post Detection System.
Handles text cleaning, feature engineering, and data preparation for ML models.
"""

import pandas as pd
import numpy as np
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import pickle
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import yaml
import warnings
warnings.filterwarnings('ignore')

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class _PreprocessorUnpickler(pickle.Unpickler):
    """Load preprocessors saved when this file was executed as __main__."""

    def find_class(self, module, name):
        if module == "__main__" and name in {"TextPreprocessor", "FeatureEngineer"}:
            return globals()[name]
        return super().find_class(module, name)

class TextPreprocessor:
    """Handles text preprocessing for job postings."""
    
    def __init__(self, config_path: str = "config.yaml"):
        """Initialize the text preprocessor."""
        self.config = self._load_config(config_path)
        self.stemmer = PorterStemmer()
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        
        # Add custom stop words for job postings
        self.custom_stop_words = {
            'job', 'position', 'role', 'opportunity', 'company', 'team',
            'work', 'experience', 'skills', 'requirements', 'responsibilities',
            'benefits', 'salary', 'compensation', 'apply', 'application'
        }
        self.stop_words.update(self.custom_stop_words)
    
    def _load_config(self, config_path: str) -> dict:
        """Load configuration from YAML file."""
        try:
            with open(config_path, 'r') as file:
                return yaml.safe_load(file)
        except FileNotFoundError:
            logger.warning(f"Config file {config_path} not found. Using default configuration.")
            return {}
    
    def clean_text(self, text: str) -> str:
        """
        Clean and preprocess text data.
        
        Args:
            text: Input text string
            
        Returns:
            Cleaned text string
        """
        if pd.isna(text) or text == '':
            return ''
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove HTML tags
        text = re.sub(r'<[^>]+>', '', text)
        
        # Remove URLs
        text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove phone numbers
        text = re.sub(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', '', text)
        
        # Remove special characters but keep apostrophes
        text = re.sub(r'[^a-zA-Z\s\']', ' ', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def remove_stopwords(self, text: str) -> str:
        """Remove stop words from text."""
        words = text.split()
        filtered_words = [word for word in words if word.lower() not in self.stop_words]
        return ' '.join(filtered_words)
    
    def stem_text(self, text: str) -> str:
        """Apply stemming to text."""
        words = text.split()
        stemmed_words = [self.stemmer.stem(word) for word in words]
        return ' '.join(stemmed_words)
    
    def lemmatize_text(self, text: str) -> str:
        """Apply lemmatization to text."""
        words = text.split()
        lemmatized_words = [self.lemmatizer.lemmatize(word) for word in words]
        return ' '.join(lemmatized_words)
    
    def preprocess_text(self, text: str, remove_stopwords: bool = True, 
                       use_stemming: bool = False, use_lemmatization: bool = False) -> str:
        """
        Complete text preprocessing pipeline.
        
        Args:
            text: Input text
            remove_stopwords: Whether to remove stop words
            use_stemming: Whether to apply stemming
            use_lemmatization: Whether to apply lemmatization
            
        Returns:
            Preprocessed text
        """
        # Clean text
        text = self.clean_text(text)
        
        # Remove stop words if requested
        if remove_stopwords:
            text = self.remove_stopwords(text)
        
        # Apply stemming or lemmatization
        if use_stemming:
            text = self.stem_text(text)
        elif use_lemmatization:
            text = self.lemmatize_text(text)
        
        return text

class FeatureEngineer:
    """Handles feature engineering for job postings."""
    
    def __init__(self, config_path: str = "config.yaml"):
        """Initialize the feature engineer."""
        self.config = self._load_config(config_path)
        self.text_preprocessor = TextPreprocessor(config_path)
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self._tfidf_vectorizer = None
        
    def _load_config(self, config_path: str) -> dict:
        """Load configuration from YAML file."""
        try:
            with open(config_path, 'r') as file:
                return yaml.safe_load(file)
        except FileNotFoundError:
            logger.warning(f"Config file {config_path} not found. Using default configuration.")
            return {}
    
    def extract_text_statistics(self, text: str) -> Dict[str, float]:
        """
        Extract statistical features from text.
        
        Args:
            text: Input text
            
        Returns:
            Dictionary of statistical features
        """
        if pd.isna(text) or text == '':
            return {
                'text_length': 0,
                'word_count': 0,
                'avg_word_length': 0,
                'sentence_count': 0,
                'exclamation_count': 0,
                'question_count': 0,
                'uppercase_ratio': 0,
                'digit_ratio': 0,
                'special_char_ratio': 0
            }
        
        # Basic text statistics
        text_length = len(text)
        words = text.split()
        word_count = len(words)
        avg_word_length = np.mean([len(word) for word in words]) if words else 0
        
        # Sentence count (simple heuristic)
        sentence_count = len(re.split(r'[.!?]+', text))
        
        # Punctuation counts
        exclamation_count = text.count('!')
        question_count = text.count('?')
        
        # Character ratios
        uppercase_count = sum(1 for c in text if c.isupper())
        digit_count = sum(1 for c in text if c.isdigit())
        special_char_count = sum(1 for c in text if c in string.punctuation)
        
        uppercase_ratio = uppercase_count / text_length if text_length > 0 else 0
        digit_ratio = digit_count / text_length if text_length > 0 else 0
        special_char_ratio = special_char_count / text_length if text_length > 0 else 0
        
        return {
            'text_length': text_length,
            'word_count': word_count,
            'avg_word_length': avg_word_length,
            'sentence_count': sentence_count,
            'exclamation_count': exclamation_count,
            'question_count': question_count,
            'uppercase_ratio': uppercase_ratio,
            'digit_ratio': digit_ratio,
            'special_char_ratio': special_char_ratio
        }
    
    def extract_suspicious_patterns(self, text: str) -> Dict[str, int]:
        """
        Extract features related to suspicious patterns in job postings.
        
        Args:
            text: Input text
            
        Returns:
            Dictionary of suspicious pattern features
        """
        if pd.isna(text) or text == '':
            return {
                'money_mentions': 0,
                'urgent_words': 0,
                'easy_words': 0,
                'quick_words': 0,
                'unlimited_words': 0,
                'immediate_words': 0,
                'no_experience': 0,
                'work_from_home': 0,
                'get_rich': 0,
                'earn_money': 0
            }
        
        text_lower = text.lower()
        
        # Money-related patterns
        money_patterns = [
            r'\$\d+', r'\d+\s*k', r'\d+\s*per\s*(day|week|month)',
            r'earn\s*\$\d+', r'make\s*\$\d+', r'\$\d+\s*-\s*\$\d+'
        ]
        money_mentions = sum(len(re.findall(pattern, text_lower)) for pattern in money_patterns)
        
        # Suspicious words
        urgent_words = len(re.findall(r'\b(urgent|immediate|asap|quickly|fast)\b', text_lower))
        easy_words = len(re.findall(r'\b(easy|simple|basic|no\s+skills?|no\s+experience)\b', text_lower))
        quick_words = len(re.findall(r'\b(quick|fast|instant|immediate)\b', text_lower))
        unlimited_words = len(re.findall(r'\b(unlimited|unlimited\s+potential|no\s+limits?)\b', text_lower))
        immediate_words = len(re.findall(r'\b(immediate|instant|right\s+away|now)\b', text_lower))
        
        # Specific suspicious phrases
        no_experience = len(re.findall(r'\b(no\s+experience|no\s+skills?|no\s+qualifications?)\b', text_lower))
        work_from_home = len(re.findall(r'\b(work\s+from\s+home|remote\s+work|home\s+based)\b', text_lower))
        get_rich = len(re.findall(r'\b(get\s+rich|make\s+money|earn\s+money|quick\s+cash)\b', text_lower))
        earn_money = len(re.findall(r'\b(earn|make|get)\s+(money|cash|income)\b', text_lower))
        
        return {
            'money_mentions': money_mentions,
            'urgent_words': urgent_words,
            'easy_words': easy_words,
            'quick_words': quick_words,
            'unlimited_words': unlimited_words,
            'immediate_words': immediate_words,
            'no_experience': no_experience,
            'work_from_home': work_from_home,
            'get_rich': get_rich,
            'earn_money': earn_money
        }
    
    def encode_categorical_features(
        self,
        df: pd.DataFrame,
        categorical_columns: List[str],
        fit_encoders: bool = False
    ) -> pd.DataFrame:
        """Encode categories using mappings fitted on training data only.

        Unseen validation/test categories are mapped to the reserved
        ``__UNKNOWN__`` class; encoders are never refitted on those datasets.
        """
        df_encoded = df.copy()
        unknown_label = "__UNKNOWN__"

        for col in categorical_columns:
            if col not in df_encoded.columns:
                continue

            values = df_encoded[col].fillna("Unknown").astype(str)

            if fit_encoders:
                encoder = LabelEncoder()
                encoder.fit(list(values.unique()) + [unknown_label])
                self.label_encoders[col] = encoder
            elif col not in self.label_encoders:
                raise ValueError(
                    f"Encoder for '{col}' is missing. Fit encoders on training data first."
                )

            encoder = self.label_encoders[col]
            known_values = set(encoder.classes_)
            values = values.where(values.isin(known_values), unknown_label)
            df_encoded[col] = encoder.transform(values)

        return df_encoded
    
    def create_combined_text(self, df: pd.DataFrame) -> pd.Series:
        """
        Create combined text from multiple text columns.
        
        Args:
            df: Input dataframe
            
        Returns:
            Series of combined text
        """
        text_columns = ['title', 'company_profile', 'description', 'requirements', 'benefits']
        df = df.copy()
        for column in text_columns:
            if column not in df.columns:
                df[column] = ''
        combined_text = df[text_columns].fillna('').astype(str).agg(' '.join, axis=1)
        return combined_text
    
    def engineer_features(self, df: pd.DataFrame, fit_encoders: bool = False) -> pd.DataFrame:
        """
        Perform complete feature engineering on the dataset.
        
        Args:
            df: Input dataframe
            
        Returns:
            Dataframe with engineered features
        """
        logger.info("Starting feature engineering...")
        
        df_engineered = df.copy()
        
        # Create combined text
        combined_text = self.create_combined_text(df_engineered)
        df_engineered['combined_text'] = combined_text
        
        # Preprocess text
        df_engineered['processed_text'] = combined_text.apply(
            lambda x: self.text_preprocessor.preprocess_text(
                x, 
                remove_stopwords=self.config.get('data', {}).get('remove_stopwords', True),
                use_stemming=self.config.get('data', {}).get('use_stemming', True),
                use_lemmatization=self.config.get('data', {}).get('use_lemmatization', False)
            )
        )
        
        # Extract text statistics
        text_stats = df_engineered['combined_text'].apply(self.extract_text_statistics)
        text_stats_df = pd.DataFrame(text_stats.tolist())
        
        # Extract suspicious patterns
        suspicious_patterns = df_engineered['combined_text'].apply(self.extract_suspicious_patterns)
        suspicious_patterns_df = pd.DataFrame(suspicious_patterns.tolist())
        
        # Combine all features
        feature_dfs = [df_engineered, text_stats_df, suspicious_patterns_df]
        df_engineered = pd.concat(feature_dfs, axis=1)
        
        # Encode categorical features
        categorical_columns = [
            'department', 'employment_type', 'required_experience', 
            'required_education', 'industry', 'function'
        ]
        df_engineered = self.encode_categorical_features(
            df_engineered, categorical_columns, fit_encoders=fit_encoders
        )
        
        logger.info(f"Feature engineering complete. Final shape: {df_engineered.shape}")
        return df_engineered
    
    def save_preprocessors(self, save_path: str = "models/preprocessors.pkl"):
        """Save preprocessors for later use."""
        preprocessors = {
            'label_encoders': self.label_encoders,
            'scaler': self.scaler,
            'text_preprocessor': self.text_preprocessor
        }
        
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, 'wb') as f:
            pickle.dump(preprocessors, f)
        
        logger.info(f"Preprocessors saved to {save_path}")
    
    def load_preprocessors(self, preprocessors_path: str = "models/preprocessors.pkl"):
        """Load preprocessors from disk."""
        if not Path(preprocessors_path).exists():
            raise FileNotFoundError(f"Preprocessors file not found: {preprocessors_path}")
        
        with open(preprocessors_path, 'rb') as f:
            # Backward compatibility with artifacts saved when this file ran as __main__.
            preprocessors = _PreprocessorUnpickler(f).load()
        
        self.label_encoders = preprocessors.get('label_encoders', {})
        self.scaler = preprocessors.get('scaler', None)
        self.text_preprocessor = preprocessors.get('text_preprocessor', None)
        
        logger.info(f"Preprocessors loaded from {preprocessors_path}")
    
    def prepare_features_for_prediction(self, df_engineered: pd.DataFrame) -> np.ndarray:
        """Build the same scaled feature matrix used during model training.

        ``df_engineered`` must contain the raw job-posting columns. Feature
        engineering, fitted category encoders and the fitted TF-IDF vectorizer
        are reused; no fitting occurs during prediction.
        """
        if self.text_preprocessor is None:
            raise ValueError("Text preprocessor not loaded. Load preprocessors first.")

        required_artifacts = ["models/tfidf_vectorizer.pkl"]
        for artifact in required_artifacts:
            if not Path(artifact).exists():
                raise FileNotFoundError(f"Required artifact not found: {artifact}")

        # Loading this 10k-feature vectorizer from disk on every prediction is
        # unnecessary. Keep it in memory for the lifetime of this predictor.
        if self._tfidf_vectorizer is None:
            with open("models/tfidf_vectorizer.pkl", "rb") as f:
                self._tfidf_vectorizer = pickle.load(f)
        vectorizer = self._tfidf_vectorizer

        raw = df_engineered.copy()
        if "fraudulent" in raw.columns:
            raw = raw.drop(columns=["fraudulent"])

        # Defensively normalize the vectorizer input. Missing CSV cells can
        # otherwise leak through feature engineering as numpy.nan and cause
        # sklearn's TfidfVectorizer to reject the document.
        text_columns = ["title", "company_profile", "description", "requirements", "benefits"]
        normalized_columns = {str(column).strip().lower(): column for column in raw.columns}
        for canonical in text_columns:
            source_column = normalized_columns.get(canonical)
            if source_column is None:
                raw[canonical] = ""
            elif source_column != canonical:
                raw[canonical] = raw[source_column]
            raw[canonical] = raw[canonical].where(raw[canonical].notna(), "").astype(str)
            raw[canonical] = raw[canonical].replace({"nan": "", "None": "", "NaT": ""})

        engineered = self.engineer_features(raw, fit_encoders=False)
        engineered["processed_text"] = (
            engineered["processed_text"].fillna("").astype(str)
            .replace({"nan": "", "None": "NaT"})
        )
        tfidf = vectorizer.transform(engineered["processed_text"].tolist())
        tfidf_df = pd.DataFrame(
            tfidf.toarray(),
            columns=[f"tfidf_{i}" for i in range(tfidf.shape[1])]
        )

        numerical_columns = [
            "telecommuting", "has_company_logo", "has_questions", "text_length",
            "word_count", "avg_word_length", "sentence_count", "exclamation_count",
            "question_count", "uppercase_ratio", "digit_ratio", "special_char_ratio",
            "money_mentions", "urgent_words", "easy_words", "quick_words",
            "unlimited_words", "immediate_words", "no_experience", "work_from_home",
            "get_rich", "earn_money"
        ]
        categorical_columns = [
            "department", "employment_type", "required_experience",
            "required_education", "industry", "function"
        ]
        feature_columns = numerical_columns + categorical_columns
        for col in feature_columns:
            if col not in engineered.columns:
                engineered[col] = 0

        numeric_frame = engineered[feature_columns].copy()
        for col in feature_columns:
            numeric_frame[col] = pd.to_numeric(numeric_frame[col], errors="coerce").fillna(0)

        final_df = pd.concat(
            [numeric_frame.reset_index(drop=True), tfidf_df.reset_index(drop=True)], axis=1
        )
        if self.scaler is None:
            raise ValueError("Scaler not loaded. Load preprocessors first.")
        scaled_values = self.scaler.transform(final_df)
        return pd.DataFrame(scaled_values, columns=final_df.columns, index=final_df.index)

class DataPreprocessor:
    """Main data preprocessing class that orchestrates the entire preprocessing pipeline."""
    
    def __init__(self, config_path: str = "config.yaml"):
        """Initialize the data preprocessor."""
        self.config = self._load_config(config_path)
        self.feature_engineer = FeatureEngineer(config_path)
        self.tfidf_vectorizer = None
        
    def _load_config(self, config_path: str) -> dict:
        """Load configuration from YAML file."""
        try:
            with open(config_path, 'r') as file:
                return yaml.safe_load(file)
        except FileNotFoundError:
            logger.warning(f"Config file {config_path} not found. Using default configuration.")
            return {}
    
    def load_data(self, data_path: str) -> pd.DataFrame:
        """Load data from CSV file."""
        logger.info(f"Loading data from {data_path}")
        df = pd.read_csv(data_path)
        logger.info(f"Loaded {len(df)} samples")
        return df
    
    def prepare_data(self, df: pd.DataFrame, is_training: bool = True) -> Tuple[pd.DataFrame, Optional[pd.Series]]:
        """
        Prepare data for training or inference.
        
        Args:
            df: Input dataframe
            is_training: Whether this is for training (affects TF-IDF fitting)
            
        Returns:
            Tuple of (features_df, target_series)
        """
        logger.info("Starting data preparation...")
        
        # Separate target if it exists
        target = None
        if 'fraudulent' in df.columns:
            target = df['fraudulent']
            df = df.drop('fraudulent', axis=1)
        
        # Engineer features
        df_engineered = self.feature_engineer.engineer_features(
            df, fit_encoders=is_training
        )
        
        # Create TF-IDF features
        if is_training:
            self.tfidf_vectorizer = TfidfVectorizer(
                max_features=self.config.get('features', {}).get('max_features', 10000),
                ngram_range=(1, 2),
                min_df=2,
                max_df=0.95
            )
            tfidf_features = self.tfidf_vectorizer.fit_transform(df_engineered['processed_text'])
        else:
            if self.tfidf_vectorizer is None:
                raise ValueError("TF-IDF vectorizer not fitted. Load preprocessors first.")
            tfidf_features = self.tfidf_vectorizer.transform(df_engineered['processed_text'])
        
        # Convert TF-IDF to dataframe
        tfidf_df = pd.DataFrame(
            tfidf_features.toarray(),
            columns=[f'tfidf_{i}' for i in range(tfidf_features.shape[1])]
        )
        
        # Select numerical features for final dataset
        numerical_columns = [
            'telecommuting', 'has_company_logo', 'has_questions',
            'text_length', 'word_count', 'avg_word_length', 'sentence_count',
            'exclamation_count', 'question_count', 'uppercase_ratio',
            'digit_ratio', 'special_char_ratio', 'money_mentions',
            'urgent_words', 'easy_words', 'quick_words', 'unlimited_words',
            'immediate_words', 'no_experience', 'work_from_home', 'get_rich', 'earn_money'
        ]
        
        # Add encoded categorical features
        categorical_columns = [
            'department', 'employment_type', 'required_experience',
            'required_education', 'industry', 'function'
        ]
        
        # Keep a stable feature order for training, validation, testing and inference.
        feature_columns = numerical_columns + categorical_columns
        for col in feature_columns:
            if col not in df_engineered.columns:
                df_engineered[col] = 0 if col in numerical_columns else 0

        numeric_frame = df_engineered[feature_columns].copy()
        for col in feature_columns:
            numeric_frame[col] = pd.to_numeric(numeric_frame[col], errors="coerce").fillna(0)

        final_df = pd.concat(
            [numeric_frame.reset_index(drop=True), tfidf_df.reset_index(drop=True)],
            axis=1
        )

        # Fit only on training data, then apply the same scaler to validation/test.
        if is_training:
            scaled_values = self.feature_engineer.scaler.fit_transform(final_df)
        else:
            if self.feature_engineer.scaler is None:
                raise ValueError("Scaler not loaded/fitted. Process training data first.")
            scaled_values = self.feature_engineer.scaler.transform(final_df)

        final_df = pd.DataFrame(scaled_values, columns=final_df.columns)

        logger.info(f"Data preparation complete. Final shape: {final_df.shape}")
        return final_df, target
    
    def save_preprocessed_data(self, df: pd.DataFrame, target: pd.Series, 
                             save_path: str, is_training: bool = True):
        """Save preprocessed data and preprocessors."""
        # Ensure the destination directory exists before writing.
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)

        # Save preprocessed data
        if target is not None:
            df_with_target = df.copy()
            df_with_target['fraudulent'] = target
            df_with_target.to_csv(save_path, index=False)
        else:
            df.to_csv(save_path, index=False)
        
        # Save preprocessors if training
        if is_training:
            self.feature_engineer.save_preprocessors()
            
            # Save TF-IDF vectorizer
            tfidf_path = "models/tfidf_vectorizer.pkl"
            Path(tfidf_path).parent.mkdir(parents=True, exist_ok=True)
            with open(tfidf_path, 'wb') as f:
                pickle.dump(self.tfidf_vectorizer, f)
            
            logger.info("Preprocessors saved")
        
        logger.info(f"Preprocessed data saved to {save_path}")
    
    def load_preprocessors(self, preprocessors_path: str = "models/preprocessors.pkl"):
        """Load saved preprocessors."""
        if not Path(preprocessors_path).exists():
            raise FileNotFoundError(f"Preprocessors file not found: {preprocessors_path}")
        
        # Load feature engineer preprocessors
        self.feature_engineer.load_preprocessors(preprocessors_path)
        
        # Load TF-IDF vectorizer
        tfidf_path = "models/tfidf_vectorizer.pkl"
        if Path(tfidf_path).exists():
            with open(tfidf_path, 'rb') as f:
                self.tfidf_vectorizer = pickle.load(f)
            logger.info("TF-IDF vectorizer loaded successfully")
        else:
            logger.warning("TF-IDF vectorizer file not found")

def main():
    """Main function to run data preprocessing."""
    preprocessor = DataPreprocessor()
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    Path("models").mkdir(parents=True, exist_ok=True)
    
    # Process training data
    logger.info("Processing training data...")
    train_df = preprocessor.load_data("data/train/train.csv")
    train_features, train_target = preprocessor.prepare_data(train_df, is_training=True)
    preprocessor.save_preprocessed_data(
        train_features, train_target, 
        "data/processed/train_processed.csv", is_training=True
    )
    
    # Reload the exact training-fitted artifacts before validation/test processing.
    preprocessor.load_preprocessors()

    # Process validation data
    logger.info("Processing validation data...")
    val_df = preprocessor.load_data("data/validation/validation.csv")
    val_features, val_target = preprocessor.prepare_data(val_df, is_training=False)
    preprocessor.save_preprocessed_data(
        val_features, val_target, 
        "data/processed/validation_processed.csv", is_training=False
    )
    
    # Process test data
    logger.info("Processing test data...")
    test_df = preprocessor.load_data("data/test/test.csv")
    test_features, test_target = preprocessor.prepare_data(test_df, is_training=False)
    preprocessor.save_preprocessed_data(
        test_features, test_target, 
        "data/processed/test_processed.csv", is_training=False
    )
    
    logger.info("Data preprocessing completed successfully!")

if __name__ == "__main__":
    main() 