"""
Generate a 1,000,000-record CSV dataset for the Academic Performance Analyzer.

The output is clean, model-ready, and uses the exact columns required by the app:
current_cgpa, previous_gpa, attendance, assignment_score, quiz_score,
midterm_marks, final_marks, study_hours_week, backlog_subjects,
workload_level, target_gpa.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def generate_perfect_academic_dataset(
    records: int = 1_000_000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Generate a clean, realistic academic dataset with no missing values."""
    rng = np.random.default_rng(random_state)

    ability = rng.beta(4.2, 2.4, records)
    effort = rng.beta(3.0, 2.2, records)
    pressure = rng.beta(2.0, 5.0, records)

    current_cgpa = np.clip(1.0 + ability * 3.0 + rng.normal(0, 0.18, records), 0, 4)
    previous_gpa = np.clip(current_cgpa + rng.normal(0, 0.22, records), 0, 4)

    attendance = np.clip(45 + ability * 30 + effort * 25 - pressure * 12 + rng.normal(0, 4.5, records), 0, 100)
    study_hours_week = np.clip(4 + effort * 38 + ability * 8 - pressure * 7 + rng.normal(0, 3.2, records), 0, 80)

    assignment_score = np.clip(35 + ability * 38 + effort * 25 - pressure * 8 + rng.normal(0, 4.0, records), 0, 100)
    quiz_score = np.clip(30 + ability * 40 + effort * 22 - pressure * 9 + rng.normal(0, 5.0, records), 0, 100)
    midterm_marks = np.clip(28 + ability * 43 + effort * 20 - pressure * 11 + rng.normal(0, 5.5, records), 0, 100)
    final_marks = np.clip(30 + ability * 45 + effort * 22 - pressure * 10 + rng.normal(0, 5.2, records), 0, 100)

    backlog_lambda = np.clip((3.1 - current_cgpa) * 0.75 + pressure * 1.2, 0, 4.5)
    backlog_subjects = np.clip(rng.poisson(backlog_lambda), 0, 10)
    workload_level = np.clip(np.rint(1 + pressure * 7 + rng.normal(0, 1.0, records)), 1, 10).astype(int)

    assessment_average = (assignment_score + quiz_score + midterm_marks + final_marks) / 4
    target_gpa = np.clip(
        current_cgpa * 0.42
        + previous_gpa * 0.16
        + (assessment_average / 100) * 1.15
        + (attendance / 100) * 0.33
        + np.minimum(study_hours_week, 45) / 45 * 0.28
        - backlog_subjects * 0.13
        - np.maximum(workload_level - 7, 0) * 0.045
        + rng.normal(0, 0.035, records),
        0,
        4,
    )

    return pd.DataFrame({
        'current_cgpa': np.round(current_cgpa, 2),
        'previous_gpa': np.round(previous_gpa, 2),
        'attendance': np.round(attendance, 1),
        'assignment_score': np.round(assignment_score, 1),
        'quiz_score': np.round(quiz_score, 1),
        'midterm_marks': np.round(midterm_marks, 1),
        'final_marks': np.round(final_marks, 1),
        'study_hours_week': np.round(study_hours_week, 1),
        'backlog_subjects': backlog_subjects.astype(int),
        'workload_level': workload_level,
        'target_gpa': np.round(target_gpa, 2),
    })


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a model-ready academic training CSV.")
    parser.add_argument(
        "--output",
        default="perfect_academic_dataset_1m.csv",
        help="CSV output path.",
    )
    parser.add_argument(
        "--records",
        type=int,
        default=1_000_000,
        help="Number of records to generate.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible data.",
    )
    args = parser.parse_args()

    output_path = Path(args.output)
    df = generate_perfect_academic_dataset(args.records, args.seed)
    df.to_csv(output_path, index=False)

    print(f"Generated {len(df):,} records")
    print(f"Saved CSV: {output_path.resolve()}")
    print("Columns:", ", ".join(df.columns))
    print("Target GPA summary:")
    print(df['target_gpa'].describe().to_string())


if __name__ == "__main__":
    main()
