# Predictive Academic Performance Analyzer

A machine learning-based academic assistance system designed to predict student academic performance, identify risk levels, and provide actionable recommendations.

## Features

### Core Features
- **GPA Prediction**: Predict expected GPA using a Linear Regression model
- **Risk Assessment**: Classify students into risk categories (Low, Medium, High, Critical)
- **Performance Analysis**: Track academic trends and performance metrics
- **Personalized Recommendations**: Get actionable advice based on risk level
- **Light / Dark Mode**: Instant theme toggle (sidebar button or Ctrl+D)
- **Responsive UI**: All tabs adapt to small and large window sizes
- **CSV-Based Training**: Attach a real CSV dataset at startup and train models from that file

### Additional Features
- **Visualization Dashboard**: Interactive charts for GPA trends, risk analysis, and performance metrics
- **Prediction History**: Store and view past predictions with timestamps
- **Sample Data Loading**: Load pre-configured student profiles for testing
- **Export Functionality**: Export predictions to CSV format

## System Requirements

- Python 3.8 or higher
- 4GB RAM minimum (8GB recommended)
- 500MB free disk space

## Installation

### Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 2: Generate a Training CSV (Optional)

If you need a clean 1,000,000-record dataset, run:

```bash
python generate_million_record_dataset.py
```

This creates `perfect_academic_dataset_1m.csv`.

### Step 3: Run the Application

```bash
python main.py
```

When the application starts, it loads the saved trained model if one exists and
shows the current training scores/stats. You can skip and use the saved model,
retrain from the current CSV, or select a new CSV. If no saved model exists,
select a CSV training file. The app will clean, transform, engineer features,
split the data, train the Linear Regression model, and save that trained model
for the next launch.

## Usage Guide

### Making a Prediction

1. Open the application
2. Use the saved trained model, retrain, or attach a CSV training file when prompted
3. Navigate to the "Prediction" tab
4. Enter student information:
   - Student Name
   - Semester (1-12)
   - Department
5. Enter academic data:
   - Choose whether prediction uses current semester data or previous completed semester data
   - Current CGPA (0-4.0)
   - Previous GPA (0-4.0)
   - Attendance percentage (0-100%)
   - Assignment, Quiz, Midterm, Final scores (0-100), only if available
   - Study hours per week
   - Backlog subjects count
   - Workload level (1-10)
6. Click "Predict Performance"
7. View results and recommendations

If a current-semester score is not available yet, leave its "Known" checkbox unchecked.
The app will estimate that score from CGPA, previous GPA, and attendance so students do
not need to guess marks they have not received.

### Training CSV Schema

The selected CSV must include these columns:

| Column | Range |
|--------|-------|
| current_cgpa | 0.0 - 4.0 |
| previous_gpa | 0.0 - 4.0 |
| attendance | 0 - 100 |
| assignment_score | 0 - 100 |
| quiz_score | 0 - 100 |
| midterm_marks | 0 - 100 |
| final_marks | 0 - 100 |
| study_hours_week | 0 - 80 |
| backlog_subjects | 0 - 10 |
| workload_level | 1 - 10 |
| target_gpa | 0.0 - 4.0 |

The training pipeline applies:

- Data Cleaning: column normalization, numeric conversion, duplicate removal, missing value handling, range clipping, and invalid target removal
- Data Transformation: normalized numeric model inputs and consistent train/predict preprocessing
- Data Splitting: 80% training and 20% testing
- Feature Engineering: assessment average, exam average, coursework average, CGPA gap, attendance-study index, and academic risk pressure

### Viewing Dashboard

After making a prediction:
1. Switch to the "Dashboard" tab
2. View performance comparison charts
3. Analyze risk probabilities
4. See attendance vs performance correlation

### Managing History

1. Switch to the "History" tab
2. View all past predictions
3. Export to CSV if needed
4. Delete outdated predictions

## Risk Level Classifications

| Score Range | Risk Level | Color |
|-------------|------------|-------|
| GPA > 3.5 | Low Risk | Green |
| GPA 2.5-3.5 | Medium Risk | Orange |
| GPA < 2.5 | High Risk | Red |
| Failure probability > 70% | Critical Risk | Dark Red |

## Machine Learning Models & Viva Preparation Guide

> **Note:** The application now uses a **single Linear Regression model** for all
> predictions (see Section 1 below). Sections 2 and 3 (Random Forest and XGBoost)
> are retained for background/theory only — they are no longer part of the
> training or prediction pipeline.

The model is trained on an 80% split of the data and evaluated on the remaining
20% test split using $R^2$, RMSE, and MAE.

---

### 1. Linear Regression (Baseline Model)
* **Overview**: A foundational parametric statistical method that models the relationship between dependent target variable ($Y$: predicted GPA) and one or more independent feature variables ($X$: study hours, attendance, etc.) by fitting a linear equation.
* **Equation**: 
  $$Y = \beta_0 + \beta_1 X_1 + \beta_2 X_2 + \dots + \beta_n X_n + \epsilon$$
  Where $\beta_0$ is the intercept, $\beta_i$ are the learned feature coefficients, and $\epsilon$ is the error term.
* **Features & Characteristics**:
  * **Parametric**: Assumes a predefined functional form (linear).
  * **Feature Scaling**: Requires standard normalization (done using `StandardScaler` in `ml_engine.py`) because features with large scales would disproportionately dominate coefficients.
  * **No Hyperparameters**: Solved directly using Ordinary Least Squares (OLS) to minimize the sum of squared residuals.
* **Why Used**: Provides a baseline for performance and is highly interpretable (e.g., a positive coefficient for `study_hours` directly indicates that increasing study hours increases predicted GPA).

---

### 2. Random Forest Regressor (Bagging Ensemble)
* **Overview**: An ensemble learning method that builds a "forest" of multiple Decision Trees during training. It uses **Bootstrap Aggregating (Bagging)** and random feature selection to train trees in parallel and averages their predictions to reduce variance.
* **How it works**:
  1. **Bootstrapping**: Generates random subsets of the training dataset with replacement.
  2. **Random Subspaces**: At each split in a decision tree, only a random subset of features is considered.
  3. **Aggregation**: The final GPA prediction is the average of predictions across all $N$ decision trees.
* **Hyperparameters in the Project**:
  * `n_estimators=100`: The number of decision trees to build.
  * `max_depth=10`: Limits tree growth to prevent overfitting.
  * `random_state=42`: Ensures reproducible splits.
  * `n_jobs=-1`: Enables parallel processing using all available CPU cores.
* **Why Used**: Handles non-linear relationships, multi-collinearity, and is robust against overfitting compared to single decision trees.

---

### 3. XGBoost Regressor (Extreme Gradient Boosting)
* **Overview**: An optimized, high-performance implementation of Gradient Boosted Decision Trees (GBDT). Unlike Bagging (Random Forest), Boosting builds trees **sequentially**. Each new tree is trained to predict the residual errors (gradients) of the combined previous trees.
* **Mathematical Optimization**:
  It minimizes a regularized objective function:
  $$\mathcal{L}(\phi) = \sum_{i} l(\hat{y}_i, y_i) + \sum_{k} \Omega(f_k)$$
  Where $l$ is the loss function (MSE) and $\Omega(f_k)$ is the regularization term penalizing tree complexity (prevents overfitting).
* **Hyperparameters in the Project**:
  * `n_estimators=100`: Number of boosting iterations (sequential trees).
  * `max_depth=6`: Maximum depth of a tree (typically kept low in boosting to use weak learners).
  * `learning_rate=0.1` (shrinkage): Scales the contribution of each new tree to prevent overshooting.
* **Why Used**: Consistently delivers state-of-the-art accuracy, handles missing data implicitly, and utilizes L1/L2 regularization to control model variance.

---

## Evaluation Metrics (Viva Focus)

The system compares the models using three primary evaluation metrics:

1. **Mean Absolute Error (MAE)**:
   * **Formula**: $\frac{1}{n} \sum |y_i - \hat{y}_i|$
   * **Explanation**: The average absolute difference between the actual and predicted GPA. It is highly interpretable as it represents the error directly in the units of GPA.
2. **Root Mean Squared Error (RMSE)**:
   * **Formula**: $\sqrt{\frac{1}{n} \sum (y_i - \hat{y}_i)^2}$
   * **Explanation**: Measures the square root of average squared differences. Because errors are squared before averaging, RMSE penalizes larger errors/outliers more severely than MAE.
3. **Coefficient of Determination ($R^2$ Score)**:
   * **Formula**: $1 - \frac{SS_{res}}{SS_{tot}}$
   * **Explanation**: Represents the proportion of variance in the target variable (GPA) that is predictable from the independent variables. An $R^2$ of 0.85 means 85% of the variance in student GPA is explained by our model's features.

---

## Expected FYP Viva Questions & Answers

### Q1: Why did you use three different machine learning models instead of just one?
* **Answer**: We used different models to leverage the **No Free Lunch Theorem** in machine learning—no single algorithm works best for every problem. 
  * *Linear Regression* serves as a highly interpretable baseline.
  * *Random Forest* captures non-linear feature interactions without needing feature scaling.
  * *XGBoost* optimizes performance through gradient boosting and regularization. 
  Our pipeline dynamically trains all three and auto-selects the best one (using $R^2$ score) for the specific dataset uploaded.

### Q2: What is Feature Engineering, and what engineered features did you create?
* **Answer**: Feature Engineering is the process of creating new model inputs from raw data to help algorithms learn patterns more effectively. In `ml_engine.py`, we created:
  * `assessment_average`: Average of assignments, quizzes, midterms, and finals.
  * `cgpa_gap`: Difference between current CGPA and previous GPA (captures academic trajectory).
  * `attendance_study_index`: Attendance % multiplied by study hours (combines physical presence and self-study efforts).
  * `risk_pressure`: A calculated index combining backlog count, workload, and absenteeism to represent academic stress.

### Q3: What is the difference between Bagging (Random Forest) and Boosting (XGBoost)?
* **Answer**: 
  * **Bagging** trains multiple independent estimators (Decision Trees) in parallel. The final prediction is a simple average. It focuses on reducing **variance** (preventing overfitting).
  * **Boosting** trains estimators sequentially. Each tree learns from the errors (residuals) of its predecessor. It focuses on reducing **bias** and **variance** simultaneously, but is more prone to overfitting if not tuned properly.

### Q4: Why did you scale the features, and did you scale them for all models?
* **Answer**: Feature scaling is crucial for distance-based and gradient-descent algorithms. We used `StandardScaler` (which scales data to have mean 0 and variance 1). 
  * We scaled features **only for Linear Regression** because different feature ranges (e.g., attendance 0-100 vs. CGPA 0-4.0) distort coefficient weights.
  * We did **not** scale features for Random Forest and XGBoost because tree-based models make binary splits based on threshold values and are completely scale-invariant.

### Q5: What is overfitting, and how does your code address it?
* **Answer**: Overfitting occurs when a model learns noise and details from the training data so well that it fails to generalize to unseen test data. We addressed this by:
  * Using a **train-test split (80-20%)** to validate model performance on unseen data.
  * Setting a maximum depth limit on tree models (`max_depth=10` for Random Forest, `max_depth=6` for XGBoost) to prevent trees from growing infinitely complex.
  * Utilizing XGBoost's built-in L1/L2 regularization.

### Q6: How does the system handle missing student marks during real-time prediction?
* **Answer**: If a student does not have current semester assessment marks (e.g. final exam marks are not out yet), the application utilizes an estimation pipeline. It computes the missing values based on the student's historical academic status (CGPA, previous GPA, and attendance) using fallback heuristics, ensuring the ML models still receive a complete feature vector to generate a realistic prediction.

## File Structure

```
Predictive Academic Performance Analyzer/
├── main.py                 # Main application entry point
├── database.py             # SQLite database operations
├── ml_engine.py            # Machine learning models and prediction
├── visualization.py         # Charts and graphs
├── data_generator.py      # Sample training data generator
├── requirements.txt        # Python dependencies
├── README.md              # This file
└── academic_predictor.db  # SQLite database (created on first run)
```

## Database Schema

### Students Table
- student_id (Primary Key)
- name
- semester
- department
- created_at

### Academic Records Table
- record_id (Primary Key)
- student_id (Foreign Key)
- current_cgpa
- previous_gpa
- attendance
- assignment_score
- quiz_score
- midterm_marks
- final_marks
- study_hours_week
- backlog_subjects
- workload_level
- grades, including prediction context and any estimated missing scores
- created_at

### Predictions Table
- prediction_id (Primary Key)
- student_id (Foreign Key)
- predicted_gpa
- improvement_probability
- decline_probability
- failure_probability
- risk_level
- model_used
- rmse, mae, r2_score
- recommendations
- timestamp

## Technology Stack

| Component | Technology |
|-----------|------------|
| Language | Python 3.x |
| GUI | PyQt6 (light / dark themes) |
| Database | SQLite |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn (Linear Regression) |
| Visualization | Matplotlib, Seaborn |

## Validation Rules

- CGPA: 0.0 - 4.0
- Attendance: 0% - 100%
- Assignment/Quiz/Midterm/Final: 0 - 100 when marked as known
- Study Hours: >= 0
- Backlog Subjects: 0 - 10
- Workload Level: 1 - 10

## Performance Metrics

- Prediction response time: < 3 seconds
- Model accuracy target: > 80%
- GUI load time: < 2 seconds


## License

This project is released for academic and educational use.

## Contact

For questions or support, please open an issue in this repository.
