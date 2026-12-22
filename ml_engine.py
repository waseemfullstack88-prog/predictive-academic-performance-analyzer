"""
Machine Learning Engine for Predictive Academic Performance Analyzer
Uses a single Linear Regression model for academic performance prediction.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, Optional, List
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# The single algorithm used throughout the application.
MODEL_NAME = 'Linear Regression'


class MLPredictionEngine:
    """
    Machine Learning Prediction Engine for academic performance.
    Trains and predicts using a single Linear Regression model.
    """
    
    # Raw columns expected in an imported CSV file.
    BASE_FEATURE_COLUMNS = [
        'current_cgpa', 'previous_gpa', 'attendance', 'assignment_score',
        'quiz_score', 'midterm_marks', 'final_marks', 'study_hours_week',
        'backlog_subjects', 'workload_level'
    ]

    # Extra model inputs created during feature engineering.
    ENGINEERED_FEATURE_COLUMNS = [
        'assessment_average', 'cgpa_gap', 'attendance_study_index',
        'exam_average', 'coursework_average', 'risk_pressure'
    ]

    FEATURE_COLUMNS = BASE_FEATURE_COLUMNS + ENGINEERED_FEATURE_COLUMNS

    COLUMN_ALIASES = {
        'current cgpa': 'current_cgpa',
        'cgpa': 'current_cgpa',
        'previous gpa': 'previous_gpa',
        'prev_gpa': 'previous_gpa',
        'attendance percentage': 'attendance',
        'attendance_percent': 'attendance',
        'assignment': 'assignment_score',
        'assignment marks': 'assignment_score',
        'assignment score': 'assignment_score',
        'quiz': 'quiz_score',
        'quiz marks': 'quiz_score',
        'quiz score': 'quiz_score',
        'midterm': 'midterm_marks',
        'midterm score': 'midterm_marks',
        'midterm marks': 'midterm_marks',
        'final': 'final_marks',
        'final score': 'final_marks',
        'final marks': 'final_marks',
        'study hours': 'study_hours_week',
        'study_hours': 'study_hours_week',
        'study hours week': 'study_hours_week',
        'backlogs': 'backlog_subjects',
        'backlog subjects': 'backlog_subjects',
        'workload': 'workload_level',
        'workload level': 'workload_level',
        'target gpa': 'target_gpa',
        'final gpa': 'target_gpa',
        'next_gpa': 'target_gpa',
        'predicted_gpa': 'target_gpa',
    }
    
    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.best_model_name = None
        self.best_metrics = None
        self.is_trained = False
        self.feature_fill_values = {}
        self.training_summary = {}
        self.training_csv_path = None

    def save_trained_model(self, filepath: str, csv_path: Optional[str] = None) -> None:
        """Save trained models and preprocessing state to disk."""
        if not self.is_trained:
            raise RuntimeError("No trained model is available to save")

        payload = {
            'models': self.models,
            'scalers': self.scalers,
            'best_model_name': self.best_model_name,
            'best_metrics': self.best_metrics,
            'feature_fill_values': self.feature_fill_values,
            'training_summary': self.training_summary,
            'training_csv_path': csv_path or self.training_csv_path,
            'feature_columns': self.FEATURE_COLUMNS,
            'base_feature_columns': self.BASE_FEATURE_COLUMNS,
        }
        joblib.dump(payload, filepath)

    def load_trained_model(self, filepath: str) -> Dict[str, Any]:
        """Load trained models and preprocessing state from disk."""
        payload = joblib.load(filepath)
        self.models = payload.get('models', {})
        self.scalers = payload.get('scalers', {})
        self.best_model_name = payload.get('best_model_name')
        self.best_metrics = payload.get('best_metrics')
        self.feature_fill_values = payload.get('feature_fill_values', {})
        self.training_summary = payload.get('training_summary', {})
        self.training_csv_path = payload.get('training_csv_path')
        self.is_trained = bool(self.models and self.best_model_name and self.best_metrics)

        if not self.is_trained:
            raise RuntimeError("Saved model file is incomplete or invalid")

        return {
            'best_model': self.best_model_name,
            'best_metrics': self.best_metrics,
            'training_summary': self.training_summary,
            'csv_path': self.training_csv_path,
        }

    def load_csv_training_data(self, filepath: str) -> pd.DataFrame:
        """Load a CSV file for model training."""
        return pd.read_csv(filepath)

    def normalize_column_names(self, df: pd.DataFrame) -> pd.DataFrame:
        """Normalize CSV column names so common human-friendly names work."""
        normalized = {}
        for column in df.columns:
            clean_name = str(column).strip().lower().replace('-', ' ').replace('/', ' ')
            clean_name = '_'.join(clean_name.split())
            alias_key = clean_name.replace('_', ' ')
            normalized[column] = self.COLUMN_ALIASES.get(alias_key, clean_name)
        return df.rename(columns=normalized)

    def clean_training_data(self, df: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        """
        Data cleaning: normalize columns, coerce numeric values, remove duplicates,
        clip impossible values, and fill missing feature values.
        """
        df = self.normalize_column_names(df.copy())
        df = df.loc[:, ~df.columns.duplicated()]

        required = self.BASE_FEATURE_COLUMNS + ['target_gpa']
        missing_required = [col for col in required if col not in df.columns]
        if missing_required:
            raise ValueError(
                "CSV is missing required columns: " + ", ".join(missing_required)
            )

        for col in required:
            df[col] = pd.to_numeric(df[col], errors='coerce')

        before_rows = len(df)
        df = df.dropna(subset=['target_gpa'])
        df = df.drop_duplicates()

        ranges = {
            'current_cgpa': (0.0, 4.0),
            'previous_gpa': (0.0, 4.0),
            'attendance': (0.0, 100.0),
            'assignment_score': (0.0, 100.0),
            'quiz_score': (0.0, 100.0),
            'midterm_marks': (0.0, 100.0),
            'final_marks': (0.0, 100.0),
            'study_hours_week': (0.0, 80.0),
            'backlog_subjects': (0.0, 10.0),
            'workload_level': (1.0, 10.0),
            'target_gpa': (0.0, 4.0),
        }

        for col, (lower, upper) in ranges.items():
            df[col] = df[col].clip(lower, upper)

        if fit:
            self.feature_fill_values = {
                col: float(df[col].median()) if not df[col].dropna().empty else 0.0
                for col in self.BASE_FEATURE_COLUMNS
            }

        for col in self.BASE_FEATURE_COLUMNS:
            fill_value = self.feature_fill_values.get(col, 0.0)
            df[col] = df[col].fillna(fill_value)

        df['backlog_subjects'] = df['backlog_subjects'].round().astype(int)
        df['workload_level'] = df['workload_level'].round().astype(int)

        if df.empty:
            raise ValueError("CSV has no usable rows after data cleaning.")

        if fit:
            self.training_summary = {
                'rows_loaded': before_rows,
                'rows_after_cleaning': len(df),
                'duplicates_or_invalid_rows_removed': before_rows - len(df),
            }

        return df

    def transform_and_engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Data transformation and feature engineering for both training and prediction.
        """
        df = df.copy()
        assessments = ['assignment_score', 'quiz_score', 'midterm_marks', 'final_marks']

        df['assessment_average'] = df[assessments].mean(axis=1)
        df['exam_average'] = df[['midterm_marks', 'final_marks']].mean(axis=1)
        df['coursework_average'] = df[['assignment_score', 'quiz_score']].mean(axis=1)
        df['cgpa_gap'] = df['current_cgpa'] - df['previous_gpa']
        df['attendance_study_index'] = (df['attendance'] / 100.0) * df['study_hours_week']
        df['risk_pressure'] = (
            (df['backlog_subjects'] * 0.6)
            + (df['workload_level'] / 10.0)
            + ((100.0 - df['attendance']) / 100.0)
        )

        for col in self.FEATURE_COLUMNS:
            df[col] = pd.to_numeric(df[col], errors='coerce').replace([np.inf, -np.inf], np.nan)
            df[col] = df[col].fillna(0.0)

        return df

    def clean_transform_engineer_data(self, df: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        """Run data cleaning, transformation, and feature engineering."""
        cleaned = self.clean_training_data(df, fit=fit)
        return self.transform_and_engineer_features(cleaned)
        
    def prepare_data(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare features and target from dataframe."""
        df = self.transform_and_engineer_features(df)
        
        X = df[self.FEATURE_COLUMNS].values
        y = df['target_gpa'].values if 'target_gpa' in df.columns else None
        
        return X, y
    
    def train_models(self, training_data: pd.DataFrame) -> Dict[str, Any]:
        """
        Train the Linear Regression model and compute its evaluation metrics.

        Args:
            training_data: DataFrame with features and target_gpa column

        Returns:
            Dictionary with model metrics and info
        """
        training_data = self.clean_transform_engineer_data(training_data, fit=True)
        X, y = self.prepare_data(training_data)

        if y is None:
            raise ValueError("Training data must contain 'target_gpa' column")

        if len(training_data) < 20:
            raise ValueError("Training CSV must contain at least 20 usable records")

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        self.scalers['default'] = scaler

        # Train the single Linear Regression model
        model = LinearRegression()
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)

        # Calculate metrics
        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        mae = float(mean_absolute_error(y_test, y_pred))
        r2 = float(r2_score(y_test, y_pred))

        self.best_model_name = MODEL_NAME
        self.best_metrics = {'rmse': rmse, 'mae': mae, 'r2_score': r2}

        results = {MODEL_NAME: {'rmse': rmse, 'mae': mae, 'r2_score': r2, 'model': model}}

        # Store trained model
        self.models = {MODEL_NAME: model}
        self.is_trained = True
        self.training_summary = {
            **self.training_summary,
            'training_rows': len(training_data),
            'train_rows': len(X_train),
            'test_rows': len(X_test),
            'features_used': self.FEATURE_COLUMNS,
        }

        return {
            'all_results': results,
            'best_model': self.best_model_name,
            'best_metrics': self.best_metrics,
            'training_summary': self.training_summary
        }
    
    def predict(self, student_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Make prediction for a single student.
        
        Args:
            student_data: Dictionary with student features
            
        Returns:
            Prediction results with metrics and probabilities
        """
        if not self.is_trained:
            raise RuntimeError("Models must be trained before prediction")
        
        # Prepare input features with the same transformation used for training.
        input_df = pd.DataFrame([{col: student_data.get(col, 0.0) for col in self.BASE_FEATURE_COLUMNS}])
        input_df = self.transform_and_engineer_features(input_df)
        features = input_df[self.FEATURE_COLUMNS].values
        
        # Predict with the Linear Regression model (features are scaled).
        model = self.models.get(self.best_model_name) or next(iter(self.models.values()))
        features_scaled = self.scalers['default'].transform(features)
        best_prediction = float(model.predict(features_scaled)[0])
        predictions = {self.best_model_name: round(best_prediction, 2)}

        # Clip to valid GPA range (0-4.0)
        best_prediction = float(np.clip(best_prediction, 0.0, 4.0))
        
        # Calculate probabilities based on prediction and current performance
        current_cgpa = student_data.get('current_cgpa', 0)
        attendance = student_data.get('attendance', 0)
        backlog = student_data.get('backlog_subjects', 0)
        study_hours = student_data.get('study_hours_week', 0)
        
        # Improvement probability
        if best_prediction > current_cgpa:
            improvement_prob = min(100, (best_prediction - current_cgpa) * 50 + 30)
        else:
            improvement_prob = max(0, 20 - (current_cgpa - best_prediction) * 30)
        
        # Decline probability
        if best_prediction < current_cgpa:
            decline_prob = min(100, (current_cgpa - best_prediction) * 50 + 20)
        else:
            decline_prob = max(0, 10 - (best_prediction - current_cgpa) * 20)
        
        # Failure probability (GPA < 2.0)
        if best_prediction < 2.0:
            failure_prob = min(100, (2.0 - best_prediction) * 50 + 20)
        elif attendance < 60:
            failure_prob = min(100, 70 + (60 - attendance))
        elif backlog >= 2:
            failure_prob = min(100, 60 + backlog * 10)
        elif study_hours < 10:
            failure_prob = min(100, 40)
        else:
            failure_prob = max(0, (2.0 - best_prediction) * 30)
        
        return {
            'predicted_gpa': round(best_prediction, 2),
            'improvement_probability': round(improvement_prob, 1),
            'decline_probability': round(decline_prob, 1),
            'failure_probability': round(failure_prob, 1),
            'model_used': self.best_model_name,
            'all_model_predictions': {k: round(v, 2) for k, v in predictions.items()},
            'metrics': self.best_metrics
        }
    
    def batch_predict(self, students_data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Make predictions for multiple students."""
        return [self.predict(data) for data in students_data]


class RiskAssessmentModule:
    """
    Risk Assessment Module for classifying students into risk categories.
    """
    
    RISK_LEVELS = {
        'Low Risk': {'min_gpa': 3.5, 'color': 'green'},
        'Medium Risk': {'min_gpa': 2.5, 'color': 'orange'},
        'High Risk': {'min_gpa': 0.0, 'color': 'red'},
        'Critical Risk': {'special_condition': 'failure_probability', 'color': 'darkred'}
    }
    
    @staticmethod
    def assess_risk(predicted_gpa: float, failure_probability: float) -> str:
        """
        Assess risk level based on predicted GPA and failure probability.
        
        Args:
            predicted_gpa: Predicted GPA value
            failure_probability: Probability of failure (0-100)
            
        Returns:
            Risk level string
        """
        if failure_probability > 70:
            return 'Critical Risk'
        elif predicted_gpa >= 3.5:
            return 'Low Risk'
        elif predicted_gpa >= 2.5:
            return 'Medium Risk'
        else:
            return 'High Risk'
    
    @staticmethod
    def get_risk_color(risk_level: str) -> str:
        """Get color code for risk level."""
        colors = {
            'Low Risk': '#28a745',
            'Medium Risk': '#ffc107',
            'High Risk': '#dc3545',
            'Critical Risk': '#721c24'
        }
        return colors.get(risk_level, '#6c757d')


class RecommendationEngine:
    """
    Recommendation Engine for generating personalized academic advice.
    """
    
    @staticmethod
    def generate_recommendations(student_data: Dict[str, Any], 
                                  prediction_result: Dict[str, Any]) -> List[str]:
        """
        Generate personalized recommendations based on student data and prediction.
        
        Args:
            student_data: Dictionary with student features
            prediction_result: Dictionary with prediction results
            
        Returns:
            List of recommendation strings
        """
        recommendations = []
        
        predicted_gpa = prediction_result.get('predicted_gpa', 0)
        failure_prob = prediction_result.get('failure_probability', 0)
        decline_prob = prediction_result.get('decline_probability', 0)
        
        attendance = student_data.get('attendance', 0)
        study_hours = student_data.get('study_hours_week', 0)
        backlog = student_data.get('backlog_subjects', 0)
        workload = student_data.get('workload_level', 5)
        current_cgpa = student_data.get('current_cgpa', 0)
        
        # Attendance-based recommendations
        if attendance < 60:
            recommendations.append("URGENT: Attendance improvement required. Current attendance is below 60% which significantly impacts academic performance.")
        elif attendance < 75:
            recommendations.append("Improve attendance. Aim for at least 85% attendance to maximize learning outcomes.")
        
        # Study hours recommendations
        if study_hours < 10:
            recommendations.append("Increase study hours. Consider dedicating at least 15-20 hours per week for academic improvement.")
        elif predicted_gpa < current_cgpa and study_hours < 20:
            recommendations.append(f"Your predicted GPA is declining. Consider increasing study time by {int((current_cgpa - predicted_gpa) * 20)}%.")
        
        # Backlog recommendations
        if backlog >= 2:
            recommendations.append(f"Priority: Clear {backlog} backlog subjects immediately. Backlogs significantly impact CGPA progression.")
        elif backlog == 1:
            recommendations.append("Clear your backlog subject to prevent it from affecting future semester performance.")
        
        # Workload recommendations
        if workload >= 8:
            recommendations.append("Consider reducing extracurricular workload to focus more on academics.")
        
        # Performance-based recommendations
        if failure_prob > 70:
            recommendations.append("CRITICAL: High failure probability detected. Immediate intervention required. Meet with academic advisor urgently.")
        elif failure_prob > 50:
            recommendations.append("High failure risk. Focus on weak subjects and seek additional academic support.")
        
        if decline_prob > 50:
            recommendations.append("Performance decline predicted. Review study strategies and seek help from professors or tutors.")
        
        if predicted_gpa >= 3.5:
            recommendations.append("Excellent performance trajectory! Maintain current study habits to achieve top honors.")
        elif predicted_gpa >= 3.0:
            recommendations.append("Good progress. Focus on improving weak subjects to reach distinction level.")
        
        # Assignment and quiz recommendations
        assignment = student_data.get('assignment_score', 0)
        quiz = student_data.get('quiz_score', 0)
        
        if assignment < 60:
            recommendations.append("Improve assignment scores. Submit all assignments on time and focus on quality.")
        if quiz < 60:
            recommendations.append("Quiz performance needs improvement. Regular revision and practice tests recommended.")
        
        return recommendations if recommendations else ["Maintain current academic habits. Regular review recommended for sustained performance."]
