"""
Database module for Predictive Academic Performance Analyzer
Handles SQLite database operations for students, academic records, and predictions.
"""

import sqlite3
import json
from datetime import datetime
from typing import Optional, List, Dict, Any


class DatabaseManager:
    """Manages SQLite database operations."""
    
    def __init__(self, db_path: str = "academic_predictor.db"):
        self.db_path = db_path
        self.init_database()
    
    def get_connection(self) -> sqlite3.Connection:
        """Get database connection with row factory."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn
    
    def init_database(self) -> None:
        """Initialize database tables."""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        # Students table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS students (
                student_id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                semester INTEGER NOT NULL,
                department TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        # Academic records table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS academic_records (
                record_id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER,
                current_cgpa REAL,
                previous_gpa REAL,
                attendance REAL,
                assignment_score REAL,
                quiz_score REAL,
                midterm_marks REAL,
                final_marks REAL,
                study_hours_week REAL,
                backlog_subjects INTEGER,
                workload_level INTEGER,
                grades TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (student_id) REFERENCES students(student_id)
            )
        """)
        
        # Predictions table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER,
                predicted_gpa REAL,
                predicted_cgpa REAL,
                improvement_probability REAL,
                decline_probability REAL,
                failure_probability REAL,
                risk_level TEXT,
                model_used TEXT,
                rmse REAL,
                mae REAL,
                r2_score REAL,
                recommendations TEXT,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (student_id) REFERENCES students(student_id)
            )
        """)
        cursor.execute("PRAGMA table_info(predictions)")
        prediction_columns = {row[1] for row in cursor.fetchall()}
        if "predicted_cgpa" not in prediction_columns:
            cursor.execute("ALTER TABLE predictions ADD COLUMN predicted_cgpa REAL")
        
        conn.commit()
        conn.close()
    
    def add_student(self, name: str, semester: int, department: str) -> int:
        """Add a new student and return student_id."""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute("""
            INSERT INTO students (name, semester, department)
            VALUES (?, ?, ?)
        """, (name, semester, department))
        
        student_id = cursor.lastrowid
        conn.commit()
        conn.close()
        
        return student_id
    
    def add_academic_record(self, student_id: int, data: Dict[str, Any]) -> int:
        """Add academic record for a student."""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute("""
            INSERT INTO academic_records (
                student_id, current_cgpa, previous_gpa, attendance,
                assignment_score, quiz_score, midterm_marks, final_marks,
                study_hours_week, backlog_subjects, workload_level, grades
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            student_id,
            data.get('current_cgpa'),
            data.get('previous_gpa'),
            data.get('attendance'),
            data.get('assignment_score'),
            data.get('quiz_score'),
            data.get('midterm_marks'),
            data.get('final_marks'),
            data.get('study_hours_week'),
            data.get('backlog_subjects'),
            data.get('workload_level'),
            json.dumps(data.get('grades', []))
        ))
        
        record_id = cursor.lastrowid
        conn.commit()
        conn.close()
        
        return record_id
    
    def add_prediction(self, student_id: int, prediction_data: Dict[str, Any]) -> int:
        """Add prediction record."""
        conn = self.get_connection()
        cursor = conn.cursor()
        metrics = prediction_data.get('metrics', {})
        
        cursor.execute("""
            INSERT INTO predictions (
                student_id, predicted_gpa, predicted_cgpa, improvement_probability,
                decline_probability, failure_probability, risk_level,
                model_used, rmse, mae, r2_score, recommendations
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            student_id,
            prediction_data.get('predicted_gpa'),
            prediction_data.get('predicted_cgpa'),
            prediction_data.get('improvement_probability'),
            prediction_data.get('decline_probability'),
            prediction_data.get('failure_probability'),
            prediction_data.get('risk_level'),
            prediction_data.get('model_used'),
            prediction_data.get('rmse', metrics.get('rmse')),
            prediction_data.get('mae', metrics.get('mae')),
            prediction_data.get('r2_score', metrics.get('r2_score')),
            json.dumps(prediction_data.get('recommendations', []))
        ))
        
        prediction_id = cursor.lastrowid
        conn.commit()
        conn.close()
        
        return prediction_id
    
    def get_student_history(self, student_id: int) -> List[Dict[str, Any]]:
        """Get all predictions for a student."""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT * FROM predictions
            WHERE student_id = ?
            ORDER BY timestamp DESC
        """, (student_id,))
        
        rows = cursor.fetchall()
        conn.close()
        
        return [dict(row) for row in rows]
    
    def get_all_predictions(self) -> List[Dict[str, Any]]:
        """Get all predictions with student info."""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT p.*, s.name, s.semester, s.department
            FROM predictions p
            JOIN students s ON p.student_id = s.student_id
            ORDER BY p.timestamp DESC
        """)
        
        rows = cursor.fetchall()
        conn.close()
        
        return [dict(row) for row in rows]
    
    def get_student_academic_records(self, student_id: int) -> List[Dict[str, Any]]:
        """Get all academic records for a student."""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT * FROM academic_records
            WHERE student_id = ?
            ORDER BY created_at DESC
        """, (student_id,))
        
        rows = cursor.fetchall()
        conn.close()
        
        records = []
        for row in rows:
            record = dict(row)
            if record.get('grades'):
                record['grades'] = json.loads(record['grades'])
            records.append(record)
        
        return records
    
    def delete_prediction(self, prediction_id: int) -> bool:
        """Delete a prediction record."""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute("DELETE FROM predictions WHERE prediction_id = ?", (prediction_id,))
        
        conn.commit()
        affected = cursor.rowcount
        conn.close()
        
        return affected > 0
    
    def clear_all_predictions(self) -> int:
        """Delete every prediction record and reset the ID counter back to 1.

        Returns the number of rows removed.
        """
        conn = self.get_connection()
        cursor = conn.cursor()

        cursor.execute("DELETE FROM predictions")
        affected = cursor.rowcount
        # Also clear the related records and reset all AUTOINCREMENT counters so
        # new predictions start again from ID 1.
        cursor.execute("DELETE FROM academic_records")
        cursor.execute("DELETE FROM students")
        try:
            cursor.execute(
                "DELETE FROM sqlite_sequence WHERE name IN ('predictions', 'academic_records', 'students')"
            )
        except sqlite3.OperationalError:
            # sqlite_sequence only exists once an AUTOINCREMENT table has had inserts.
            pass

        conn.commit()
        conn.close()

        return affected

    def export_predictions_to_csv(self, filepath: str) -> bool:
        """Export all predictions to CSV file."""
        import csv
        
        predictions = self.get_all_predictions()
        if not predictions:
            return False
        
        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=predictions[0].keys())
            writer.writeheader()
            writer.writerows(predictions)
        
        return True
    
    def get_student_by_id(self, student_id: int) -> Optional[Dict[str, Any]]:
        """Get student by ID."""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute("SELECT * FROM students WHERE student_id = ?", (student_id,))
        row = cursor.fetchone()
        conn.close()
        
        return dict(row) if row else None
    
    def get_all_students(self) -> List[Dict[str, Any]]:
        """Get all students."""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute("SELECT * FROM students ORDER BY created_at DESC")
        rows = cursor.fetchall()
        conn.close()
        
        return [dict(row) for row in rows]
