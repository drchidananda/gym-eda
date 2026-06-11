# 🏋️ Gym Members Exercise Tracking — EDA Project

An end-to-end **Exploratory Data Analysis (EDA)** of gym member exercise habits using Python.  
Built with `pandas`, `matplotlib`, and `seaborn`.

---

## 📊 What This Project Covers

| Step | Analysis |
|------|----------|
| 1 | Load Dataset |
| 2 | Data Cleaning (null handling, type fixes) |
| 3 | Dataset Summary & Descriptive Statistics |
| 4 | Missing Value Visualization |
| 5 | Workout Type Distribution |
| 6 | Gender Distribution |
| 7 | Calories Burned Distribution |
| 8 | Session Duration vs Calories (Scatter) |
| 9 | Average Calories by Workout Type |
| 10 | BMI Distribution by Gender (Box Plot) |
| 11 | Experience Level Distribution |
| 12 | Workout Frequency vs Fat Percentage |
| 13 | Feature Correlation Heatmap |
| 14 | Water Intake by Workout Type (Violin) |
| 15 | Pivot Heatmap: Workout Type × Experience Level |

---

## 🔑 Key Findings

- **Strength** is the most popular workout type (464 members), followed closely by Cardio, Yoga, and HIIT
- **Gender split** is nearly equal — 50.4% Female, 49.6% Male
- Members burn an average of **~1,034 calories** per session (range: ~350–1,800)
- **Yoga** has the highest avg calorie burn (1,066 kcal); **HIIT** the lowest (1,005 kcal)
- **BMI distribution** is similar across genders (median ~18–19)
- **Intermediate** members form the largest group (718), followed by Beginners (666) and Advanced (359)
- Higher workout frequency shows a **slight negative trend** in fat percentage
- Feature correlations are generally **low**, suggesting diverse member profiles

---

## 🚀 How to Run

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/gym-eda.git
cd gym-eda

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the analysis
python gym_analysis.py
```

All charts will be saved to a `gym_analysis_output/` folder automatically.

---

## 📁 Project Structure

```
gym-eda/
├── gym_analysis.py                                   # Main analysis script
├── gym_members_exercise_tracking_synthetic_data.csv  # Dataset
├── requirements.txt                                  # Python dependencies
├── README.md                                         # This file
├── outputs/                                          # Pre-generated charts
│   ├── step4_null_values.png
│   ├── step5_workout_type_distribution.png
│   └── ... (12 charts total)
└── report/
    └── Gym_Members_Exercise_Tracking_Report.docx     # Full written report
```

---

## 🛠️ Tech Stack

- **Python 3.8+**
- `pandas` — data manipulation
- `numpy` — numerical operations
- `matplotlib` — plotting
- `seaborn` — statistical visualizations

---

## 📄 Dataset

Synthetic dataset simulating gym member exercise tracking records with 15 features including Age, Gender, Workout Type, Calories Burned, BMI, Fat Percentage, Water Intake, and more.

---

## 👤 Author

> Made with ❤️ and a lot of reps 💪
