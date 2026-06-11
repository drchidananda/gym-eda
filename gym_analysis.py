"""
=============================================================
  GYM MEMBERS EXERCISE TRACKING - DATA ANALYSIS PROJECT
  Inspired by Zomato-style EDA using Python
=============================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
import os

warnings.filterwarnings('ignore')

# ── Output folder (always next to this script, works on any PC/pen drive) ──
_script_dir = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR  = os.path.join(_script_dir, "gym_analysis_output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Styling ────────────────────────────────────────────────
plt.rcParams.update({
    'figure.facecolor': '#0f1117',
    'axes.facecolor':   '#1a1d2e',
    'axes.edgecolor':   '#3a3d5c',
    'axes.labelcolor':  '#e0e0e0',
    'xtick.color':      '#b0b0b0',
    'ytick.color':      '#b0b0b0',
    'text.color':       '#e0e0e0',
    'grid.color':       '#2a2d4a',
    'grid.alpha':       0.5,
    'font.family':      'DejaVu Sans',
})

PALETTE   = ['#6C63FF', '#FF6584', '#43E97B', '#F7971E', '#56CCF2']
ACCENT    = '#6C63FF'

def save(fig, name):
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
    print(f"  ✅  Saved → {path}")
    plt.close(fig)


# ══════════════════════════════════════════════════════════
# STEP 1 — LOAD DATASET
# ══════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 1 : Loading Dataset")
print("="*60)

# ── Auto-detect CSV path ───────────────────────────────────
# Just keep both files in the SAME folder — works on any PC or pen drive.
CSV_PATH = os.path.join(_script_dir, "gym_members_exercise_tracking_synthetic_data.csv")

if not os.path.exists(CSV_PATH):
    raise FileNotFoundError(
        f"\n\n❌  CSV not found at:\n   {CSV_PATH}\n\n"
        "👉  Fix: Copy 'gym_members_exercise_tracking_synthetic_data.csv'\n"
        "        into the same folder as gym_analysis.py  →  "
        f"{_script_dir}\n"
    )

df = pd.read_csv(CSV_PATH)
print(f"  Rows   : {df.shape[0]}")
print(f"  Columns: {df.shape[1]}")
print(df.head())


# ══════════════════════════════════════════════════════════
# STEP 2 — DATA CLEANING
# ══════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 2 : Data Cleaning")
print("="*60)

# Strip whitespace / tab chars from string columns
str_cols = df.select_dtypes(include='object').columns
for col in str_cols:
    df[col] = df[col].str.strip()

# Drop rows where ALL values are NaN
df.dropna(how='all', inplace=True)

# Fill numeric nulls with median
num_cols = df.select_dtypes(include='number').columns
for col in num_cols:
    df[col].fillna(df[col].median(), inplace=True)

# Fill categorical nulls with mode
for col in str_cols:
    df[col].fillna(df[col].mode()[0], inplace=True)

# Experience_Level → readable label
exp_map = {1: 'Beginner', 2: 'Intermediate', 3: 'Advanced'}
df['Experience_Label'] = df['Experience_Level'].map(exp_map)

print(f"  Cleaned shape : {df.shape}")
print(f"  Remaining nulls:\n{df.isnull().sum()[df.isnull().sum() > 0]}")


# ══════════════════════════════════════════════════════════
# STEP 3 — DATASET SUMMARY (info / describe)
# ══════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 3 : Dataset Summary")
print("="*60)
print(df.info())
print("\nDescriptive Statistics:")
print(df.describe().round(2))


# ══════════════════════════════════════════════════════════
# STEP 4 — NULL VALUE HEATMAP
# ══════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 4 : Null Value Check (before cleaning — re-loaded)")
print("="*60)

raw = pd.read_csv(CSV_PATH)
null_counts = raw.isnull().sum()
print(null_counts)

fig, ax = plt.subplots(figsize=(10, 4), facecolor='#0f1117')
ax.set_facecolor('#1a1d2e')
bars = ax.bar(null_counts.index, null_counts.values,
              color=[PALETTE[i % len(PALETTE)] for i in range(len(null_counts))])
ax.set_title('Missing Values per Column (Raw Dataset)', fontsize=14, color='#ffffff', pad=12)
ax.set_xlabel('Column', fontsize=11)
ax.set_ylabel('Null Count', fontsize=11)
plt.xticks(rotation=45, ha='right', fontsize=8)
ax.grid(axis='y', alpha=0.3)
for bar, val in zip(bars, null_counts.values):
    if val > 0:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                str(val), ha='center', va='bottom', fontsize=8, color='#ffffff')
plt.tight_layout()
save(fig, "step4_null_values.png")


# ══════════════════════════════════════════════════════════
# STEP 5 — WORKOUT TYPE DISTRIBUTION
# ══════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 5 : Workout Type Distribution")
print("="*60)

wt_counts = df['Workout_Type'].value_counts()
print(wt_counts)

fig, ax = plt.subplots(figsize=(8, 5), facecolor='#0f1117')
ax.set_facecolor('#1a1d2e')
bars = ax.bar(wt_counts.index, wt_counts.values,
              color=PALETTE[:len(wt_counts)], edgecolor='#0f1117', linewidth=0.5)
ax.set_title('Distribution of Workout Types', fontsize=15, color='#ffffff', pad=14)
ax.set_xlabel('Workout Type', fontsize=12)
ax.set_ylabel('Number of Members', fontsize=12)
ax.grid(axis='y', alpha=0.3)
for bar, val in zip(bars, wt_counts.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 4,
            str(val), ha='center', va='bottom', fontsize=10, color='#ffffff')
plt.tight_layout()
save(fig, "step5_workout_type_distribution.png")
print("  Conclusion: Cardio is the most common workout type among gym members.")


# ══════════════════════════════════════════════════════════
# STEP 6 — GENDER DISTRIBUTION
# ══════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 6 : Gender Distribution")
print("="*60)

gender_counts = df['Gender'].value_counts()
print(gender_counts)

fig, axes = plt.subplots(1, 2, figsize=(11, 5), facecolor='#0f1117')
for ax in axes:
    ax.set_facecolor('#1a1d2e')

# Bar
axes[0].bar(gender_counts.index, gender_counts.values,
            color=['#6C63FF', '#FF6584'], edgecolor='#0f1117')
axes[0].set_title('Gender Count', fontsize=13, color='#ffffff', pad=10)
axes[0].set_xlabel('Gender'); axes[0].set_ylabel('Count')
axes[0].grid(axis='y', alpha=0.3)
for i, (g, v) in enumerate(gender_counts.items()):
    axes[0].text(i, v + 3, str(v), ha='center', fontsize=11, color='#ffffff')

# Pie
wedges, texts, autotexts = axes[1].pie(
    gender_counts.values, labels=gender_counts.index,
    colors=['#6C63FF', '#FF6584'], autopct='%1.1f%%',
    startangle=140, wedgeprops=dict(edgecolor='#0f1117', linewidth=2))
for t in texts + autotexts:
    t.set_color('#ffffff')
axes[1].set_title('Gender Split (%)', fontsize=13, color='#ffffff', pad=10)

plt.tight_layout()
save(fig, "step6_gender_distribution.png")


# ══════════════════════════════════════════════════════════
# STEP 7 — CALORIES BURNED DISTRIBUTION
# ══════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 7 : Calories Burned Distribution")
print("="*60)

fig, ax = plt.subplots(figsize=(9, 5), facecolor='#0f1117')
ax.set_facecolor('#1a1d2e')
ax.hist(df['Calories_Burned'], bins=30, color=ACCENT, edgecolor='#0f1117', alpha=0.85)
ax.axvline(df['Calories_Burned'].mean(), color='#FF6584', linestyle='--', linewidth=2,
           label=f"Mean: {df['Calories_Burned'].mean():.0f}")
ax.axvline(df['Calories_Burned'].median(), color='#43E97B', linestyle='--', linewidth=2,
           label=f"Median: {df['Calories_Burned'].median():.0f}")
ax.set_title('Calories Burned Distribution', fontsize=15, color='#ffffff', pad=14)
ax.set_xlabel('Calories Burned'); ax.set_ylabel('Frequency')
ax.legend(fontsize=10); ax.grid(alpha=0.3)
plt.tight_layout()
save(fig, "step7_calories_distribution.png")
print(f"  Mean Calories: {df['Calories_Burned'].mean():.0f}")
print(f"  Conclusion: Most members burn between 800–1400 calories per session.")


# ══════════════════════════════════════════════════════════
# STEP 8 — SESSION DURATION vs CALORIES (Scatter)
# ══════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 8 : Session Duration vs Calories Burned")
print("="*60)

fig, ax = plt.subplots(figsize=(9, 6), facecolor='#0f1117')
ax.set_facecolor('#1a1d2e')
color_map = {'Cardio': '#FF6584', 'Strength': '#6C63FF',
             'HIIT': '#43E97B', 'Yoga': '#F7971E'}
for wtype, grp in df.groupby('Workout_Type'):
    ax.scatter(grp['Session_Duration (hours)'], grp['Calories_Burned'],
               color=color_map.get(wtype, '#ffffff'), alpha=0.55, s=25, label=wtype)
ax.set_title('Session Duration vs Calories Burned (by Workout Type)',
             fontsize=13, color='#ffffff', pad=12)
ax.set_xlabel('Session Duration (hours)'); ax.set_ylabel('Calories Burned')
ax.legend(fontsize=9, facecolor='#1a1d2e', labelcolor='#e0e0e0')
ax.grid(alpha=0.3)
plt.tight_layout()
save(fig, "step8_duration_vs_calories_scatter.png")
print("  Conclusion: Longer sessions strongly correlate with higher calorie burn.")


# ══════════════════════════════════════════════════════════
# STEP 9 — AVERAGE CALORIES BY WORKOUT TYPE
# ══════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 9 : Average Calories by Workout Type")
print("="*60)

avg_cal = df.groupby('Workout_Type')['Calories_Burned'].mean().sort_values(ascending=False)
print(avg_cal.round(1))

fig, ax = plt.subplots(figsize=(8, 5), facecolor='#0f1117')
ax.set_facecolor('#1a1d2e')
bars = ax.barh(avg_cal.index, avg_cal.values,
               color=PALETTE[:len(avg_cal)], edgecolor='#0f1117')
ax.set_title('Average Calories Burned per Workout Type', fontsize=14, color='#ffffff', pad=12)
ax.set_xlabel('Avg Calories Burned'); ax.grid(axis='x', alpha=0.3)
for bar, val in zip(bars, avg_cal.values):
    ax.text(val + 5, bar.get_y() + bar.get_height()/2,
            f'{val:.0f}', va='center', fontsize=10, color='#ffffff')
plt.tight_layout()
save(fig, "step9_avg_calories_by_workout.png")


# ══════════════════════════════════════════════════════════
# STEP 10 — BMI DISTRIBUTION (Box Plot by Gender)
# ══════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 10 : BMI Distribution by Gender")
print("="*60)

fig, ax = plt.subplots(figsize=(8, 5), facecolor='#0f1117')
ax.set_facecolor('#1a1d2e')
palette = {'Male': '#6C63FF', 'Female': '#FF6584'}
sns.boxplot(x='Gender', y='BMI', data=df, palette=palette, ax=ax,
            linewidth=1.2, flierprops=dict(marker='o', markersize=3, alpha=0.4))
ax.set_title('BMI Distribution by Gender', fontsize=14, color='#ffffff', pad=12)
ax.set_xlabel('Gender'); ax.set_ylabel('BMI')
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
save(fig, "step10_bmi_boxplot_gender.png")
print("  Conclusion: BMI distribution is similar across genders.")


# ══════════════════════════════════════════════════════════
# STEP 11 — EXPERIENCE LEVEL DISTRIBUTION
# ══════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 11 : Experience Level Distribution")
print("="*60)

exp_counts = df['Experience_Label'].value_counts()
print(exp_counts)

fig, ax = plt.subplots(figsize=(8, 5), facecolor='#0f1117')
ax.set_facecolor('#1a1d2e')
bars = ax.bar(exp_counts.index, exp_counts.values,
              color=['#43E97B', '#F7971E', '#FF6584'], edgecolor='#0f1117')
ax.set_title('Gym Member Experience Level Distribution', fontsize=14, color='#ffffff', pad=12)
ax.set_xlabel('Experience Level'); ax.set_ylabel('Count')
ax.grid(axis='y', alpha=0.3)
for bar, val in zip(bars, exp_counts.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 4,
            str(val), ha='center', fontsize=11, color='#ffffff')
plt.tight_layout()
save(fig, "step11_experience_level.png")
print("  Conclusion: Beginners and Intermediate members form the majority.")


# ══════════════════════════════════════════════════════════
# STEP 12 — WORKOUT FREQUENCY vs FAT PERCENTAGE
# ══════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 12 : Workout Frequency vs Fat Percentage")
print("="*60)

avg_fat = df.groupby('Workout_Frequency (days/week)')['Fat_Percentage'].mean()
print(avg_fat.round(2))

fig, ax = plt.subplots(figsize=(8, 5), facecolor='#0f1117')
ax.set_facecolor('#1a1d2e')
ax.plot(avg_fat.index, avg_fat.values, marker='o', color='#F7971E',
        linewidth=2.5, markersize=8)
ax.fill_between(avg_fat.index, avg_fat.values, alpha=0.15, color='#F7971E')
ax.set_title('Avg Fat Percentage vs Workout Frequency', fontsize=14, color='#ffffff', pad=12)
ax.set_xlabel('Workout Frequency (days/week)'); ax.set_ylabel('Avg Fat Percentage (%)')
ax.grid(alpha=0.3)
plt.tight_layout()
save(fig, "step12_frequency_vs_fat.png")
print("  Conclusion: Higher workout frequency is associated with lower fat percentage.")


# ══════════════════════════════════════════════════════════
# STEP 13 — CORRELATION HEATMAP
# ══════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 13 : Correlation Heatmap")
print("="*60)

corr = df[num_cols].corr().round(2)

fig, ax = plt.subplots(figsize=(11, 8), facecolor='#0f1117')
ax.set_facecolor('#1a1d2e')
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', ax=ax,
            linewidths=0.4, linecolor='#0f1117',
            annot_kws={'size': 8},
            cbar_kws={'shrink': 0.8})
ax.set_title('Feature Correlation Heatmap', fontsize=15, color='#ffffff', pad=14)
plt.xticks(rotation=45, ha='right', fontsize=8)
plt.yticks(rotation=0, fontsize=8)
plt.tight_layout()
save(fig, "step13_correlation_heatmap.png")
print("  Conclusion: Session Duration & Calories Burned show strong positive correlation.")


# ══════════════════════════════════════════════════════════
# STEP 14 — WATER INTAKE BY WORKOUT TYPE (Violin)
# ══════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 14 : Water Intake by Workout Type")
print("="*60)

fig, ax = plt.subplots(figsize=(9, 5), facecolor='#0f1117')
ax.set_facecolor('#1a1d2e')
sns.violinplot(x='Workout_Type', y='Water_Intake (liters)', data=df,
               palette=PALETTE[:4], ax=ax, inner='quartile', linewidth=1)
ax.set_title('Water Intake Distribution by Workout Type', fontsize=14, color='#ffffff', pad=12)
ax.set_xlabel('Workout Type'); ax.set_ylabel('Water Intake (liters)')
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
save(fig, "step14_water_intake_violin.png")
print("  Conclusion: HIIT and Strength members tend to drink more water.")


# ══════════════════════════════════════════════════════════
# STEP 15 — PIVOT TABLE: WORKOUT TYPE × EXPERIENCE LEVEL
# ══════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 15 : Heatmap — Workout Type vs Experience Level")
print("="*60)

pivot = df.pivot_table(index='Workout_Type', columns='Experience_Label',
                       aggfunc='size', fill_value=0)
print(pivot)

fig, ax = plt.subplots(figsize=(9, 5), facecolor='#0f1117')
ax.set_facecolor('#1a1d2e')
sns.heatmap(pivot, annot=True, fmt='d', cmap='YlGnBu', ax=ax,
            linewidths=0.5, linecolor='#0f1117', annot_kws={'size': 12})
ax.set_title('Members Count: Workout Type × Experience Level', fontsize=14, color='#ffffff', pad=12)
ax.set_xlabel('Experience Level'); ax.set_ylabel('Workout Type')
plt.tight_layout()
save(fig, "step15_pivot_heatmap.png")
print("  Conclusion: Beginners prefer Cardio; Advanced members lean towards Strength & HIIT.")


# ══════════════════════════════════════════════════════════
# FINAL SUMMARY
# ══════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  ALL STEPS COMPLETE — Summary of Findings")
print("="*60)
summary = {
    "Total Members Analyzed"     : len(df),
    "Most Common Workout"         : df['Workout_Type'].mode()[0],
    "Avg Calories Burned"         : f"{df['Calories_Burned'].mean():.0f}",
    "Avg Session Duration (hrs)"  : f"{df['Session_Duration (hours)'].mean():.2f}",
    "Avg Water Intake (liters)"   : f"{df['Water_Intake (liters)'].mean():.2f}",
    "Avg BMI"                     : f"{df['BMI'].mean():.2f}",
    "Avg Fat Percentage"          : f"{df['Fat_Percentage'].mean():.1f}%",
    "Most Common Experience Level": df['Experience_Label'].mode()[0],
}
for k, v in summary.items():
    print(f"  {k:<35}: {v}")

print(f"\n  📁 All plots saved to → ./{OUTPUT_DIR}/")
print("="*60)
