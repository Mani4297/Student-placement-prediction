# Student Placement Prediction

A machine learning web app that predicts whether a student is likely to be placed, based on academic and skill details.

**Live Demo:** https://student-placement-prediction-5u8oxjkx6sasj4ywesfjvb.streamlit.app/

> Note: This is a learning project. The model is trained on a small sample dataset (10 records), so predictions are for demonstration only and should not be used for real decisions. The live app may take a minute to wake up if it has been idle.

## Features
- Enter student details and get a Placed / Not Placed prediction
- Shows the placement probability (%) for the entered details
- Predict for a single student or for many students from a CSV file

## Input Features
| Feature | Description |
|---|---|
| 10th | 10th percentage |
| 12th | 12th percentage |
| CGPA | Current CGPA (0-10) |
| Internship | 1 = Yes, 0 = No |
| Communication | Communication skills (1-10) |
| Technical | Technical skills (1-10) |

## Tech Stack
- Python
- Pandas, NumPy
- Scikit-learn (Logistic Regression)
- Streamlit (web interface and deployment on Streamlit Community Cloud)

## Project Structure
| File | Purpose |
|---|---|
| `app.py` | Streamlit web app |
| `model.py` | Trains the Logistic Regression model and saves it as `model.pkl` |
| `model.pkl` | Saved trained model |
| `placement_data.csv` | Sample training dataset |
| `predict_student.py` | Predicts for one student |
| `predict_multiple.py` | Predicts for many students from `new_students.csv` |
| `new_students.csv` | Sample input for batch prediction |
| `requirements.txt` | Python dependencies |

## How to Run Locally
1. Clone the repository
