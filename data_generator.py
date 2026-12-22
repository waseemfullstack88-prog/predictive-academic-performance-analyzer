"""
Sample Training Data Generator for Predictive Academic Performance Analyzer
Generates synthetic academic data for model training.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple


def generate_training_data(n_samples: int = 1000, random_state: int = 42) -> pd.DataFrame:
    """
    Generate synthetic training data for academic performance prediction.
    
    The data simulates realistic relationships between academic indicators
    and final GPA outcomes.
    
    Args:
        n_samples: Number of samples to generate
        random_state: Random seed for reproducibility
        
    Returns:
        DataFrame with features and target_gpa column
    """
    np.random.seed(random_state)
    
    data = {
        'current_cgpa': [],
        'previous_gpa': [],
        'attendance': [],
        'assignment_score': [],
        'quiz_score': [],
        'midterm_marks': [],
        'final_marks': [],
        'study_hours_week': [],
        'backlog_subjects': [],
        'workload_level': []
    }
    
    target_gpas = []
    
    for _ in range(n_samples):
        # Generate base academic profile
        current_cgpa = np.random.uniform(1.5, 4.0)
        previous_gpa = np.clip(current_cgpa + np.random.normal(0, 0.3), 0, 4.0)
        
        # Attendance (correlated with performance)
        attendance = np.clip(
            50 + (current_cgpa * 15) + np.random.normal(0, 10),
            30, 100
        )
        
        # Assignment and quiz scores (correlated with CGPA)
        assignment_score = np.clip(
            (current_cgpa * 20) + np.random.normal(70, 15),
            0, 100
        )
        quiz_score = np.clip(
            (current_cgpa * 18) + np.random.normal(65, 18),
            0, 100
        )
        
        # Midterm and final marks
        midterm_marks = np.clip(
            (current_cgpa * 22) + np.random.normal(60, 12),
            0, 100
        )
        final_marks = np.clip(
            (current_cgpa * 23) + np.random.normal(55, 15),
            0, 100
        )
        
        # Study hours (higher CGPA students tend to study more)
        study_hours_week = np.clip(
            5 + (current_cgpa * 8) + np.random.normal(0, 5),
            0, 60
        )
        
        # Backlog subjects (inversely correlated with CGPA)
        backlog_prob = max(0, (3.0 - current_cgpa) / 3.0)
        if backlog_prob > 0.1:
            # Normalized probabilities: 70% no backlog, 20% 1 subject, 7% 2 subjects, 3% 3 subjects
            weights = [0.7, 0.2, 0.07, 0.03]
            # Adjust weights based on backlog probability - higher prob means more weight on having backlogs
            adjusted_weights = [
                weights[0] * (1 - backlog_prob),
                weights[1] + backlog_prob * 0.3,
                weights[2] + backlog_prob * 0.2,
                weights[3] + backlog_prob * 0.1
            ]
            # Normalize to sum to 1
            total = sum(adjusted_weights)
            normalized_weights = [w / total for w in adjusted_weights]
            backlog_subjects = np.random.choice([0, 1, 2, 3], p=normalized_weights)
        else:
            backlog_subjects = 0
        
        # Workload level (1-10, extracurricular activities)
        workload_level = np.random.randint(1, 11)
        
        # Calculate target GPA based on all factors
        # Base from current CGPA
        base_gpa = current_cgpa
        
        # Adjustments based on various factors
        attendance_boost = (attendance - 75) / 100 * 0.3
        study_boost = (study_hours_week - 15) / 40 * 0.2
        assignment_boost = (assignment_score - 70) / 100 * 0.15
        quiz_boost = (quiz_score - 65) / 100 * 0.1
        midterm_boost = (midterm_marks - 60) / 100 * 0.15
        final_boost = (final_marks - 55) / 100 * 0.2
        backlog_penalty = backlog_subjects * -0.15
        workload_penalty = (workload_level - 5) / 10 * 0.1 if workload_level > 7 else 0
        
        # Calculate final GPA
        target_gpa = np.clip(
            base_gpa + attendance_boost + study_boost + assignment_boost + 
            quiz_boost + midterm_boost + final_boost + backlog_penalty - workload_penalty + 
            np.random.normal(0, 0.15),
            0, 4.0
        )
        
        # Append to data
        data['current_cgpa'].append(round(current_cgpa, 2))
        data['previous_gpa'].append(round(previous_gpa, 2))
        data['attendance'].append(round(attendance, 1))
        data['assignment_score'].append(round(assignment_score, 1))
        data['quiz_score'].append(round(quiz_score, 1))
        data['midterm_marks'].append(round(midterm_marks, 1))
        data['final_marks'].append(round(final_marks, 1))
        data['study_hours_week'].append(round(study_hours_week, 1))
        data['backlog_subjects'].append(backlog_subjects)
        data['workload_level'].append(workload_level)
        
        target_gpas.append(round(target_gpa, 2))
    
    df = pd.DataFrame(data)
    df['target_gpa'] = target_gpas
    
    return df


def generate_grade_distribution(subjects: int = 5) -> List[str]:
    """Generate sample grades for a student."""
    grades = ['A+', 'A', 'B+', 'B', 'C', 'D', 'F']
    weights = [0.15, 0.20, 0.20, 0.20, 0.15, 0.07, 0.03]
    return np.random.choice(grades, size=subjects, p=weights).tolist()


def save_sample_data(filepath: str = "training_data.csv", n_samples: int = 1000) -> str:
    """Generate and save sample training data."""
    df = generate_training_data(n_samples)
    df.to_csv(filepath, index=False)
    return filepath


def get_sample_student_profiles() -> List[Dict]:
    """Get sample student profiles for testing."""
    return [
        {
            'name': 'High Achiever',
            'current_cgpa': 3.8,
            'previous_gpa': 3.7,
            'attendance': 92,
            'assignment_score': 88,
            'quiz_score': 85,
            'midterm_marks': 87,
            'final_marks': 89,
            'study_hours_week': 35,
            'backlog_subjects': 0,
            'workload_level': 4,
            'grades': ['A+', 'A', 'A', 'A+', 'A']
        },
        {
            'name': 'Average Student',
            'current_cgpa': 3.0,
            'previous_gpa': 2.9,
            'attendance': 78,
            'assignment_score': 72,
            'quiz_score': 68,
            'midterm_marks': 70,
            'final_marks': 72,
            'study_hours_week': 18,
            'backlog_subjects': 0,
            'workload_level': 6,
            'grades': ['B', 'B+', 'B', 'C', 'B']
        },
        {
            'name': 'At Risk Student',
            'current_cgpa': 2.1,
            'previous_gpa': 2.3,
            'attendance': 55,
            'assignment_score': 55,
            'quiz_score': 50,
            'midterm_marks': 52,
            'final_marks': 48,
            'study_hours_week': 8,
            'backlog_subjects': 2,
            'workload_level': 8,
            'grades': ['C', 'D', 'C', 'F', 'D']
        },
        {
            'name': 'Improving Student',
            'current_cgpa': 2.8,
            'previous_gpa': 2.2,
            'attendance': 85,
            'assignment_score': 75,
            'quiz_score': 70,
            'midterm_marks': 78,
            'final_marks': 82,
            'study_hours_week': 28,
            'backlog_subjects': 1,
            'workload_level': 5,
            'grades': ['B', 'B+', 'C', 'B', 'B']
        }
    ]


if __name__ == "__main__":
    # Generate sample data
    df = generate_training_data(1000)
    df.to_csv("training_data.csv", index=False)
    print(f"Generated {len(df)} samples")
    print(f"\nGPA Statistics:")
    print(df['target_gpa'].describe())
    print(f"\nSample data saved to training_data.csv")
