import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ----------------------------------------------------
# Step 1: Load the Dataset
# ----------------------------------------------------
print("=" * 60)
print("  STEP 1: LOADING DATASET")
print("=" * 60)

# Read the heart.csv dataset
try:
    df = pd.read_csv('heart.csv')
    print("Successfully loaded 'heart.csv'.")
except FileNotFoundError:
    print("Error: 'heart.csv' not found. Please run generate_dataset.py first.")
    exit(1)

# Print the first 5 rows
print("\nFirst 5 rows of the dataset:")
print(df.head())
print("-" * 60)

# ----------------------------------------------------
# Step 2: Understand the Data
# ----------------------------------------------------
print("\n" + "=" * 60)
print("  STEP 2: UNDERSTANDING THE DATA")
print("=" * 60)

# Print number of rows and columns
print(f"Number of rows: {df.shape[0]}")
print(f"Number of columns: {df.shape[1]}")

# Print column names
print("\nColumn Names:")
print(list(df.columns))

# Print missing values
print("\nMissing values in each column:")
missing_vals = df.isnull().sum()
print(missing_vals)

print("\nDataset Info Summary:")
df.info()

print("\n--- Initial Insights ---")
print("Target column: 'target' (1 = Heart Disease, 0 = No Heart Disease)")
print("Input columns: " + ", ".join([col for col in df.columns if col != 'target']))
print("-" * 60)

# ----------------------------------------------------
# Step 3: Draw Graphs 📊
# ----------------------------------------------------
print("\n" + "=" * 60)
print("  STEP 3: DRAWING GRAPHS")
print("=" * 60)

# Set global plotting style for premium aesthetics
plt.rcParams['figure.facecolor'] = '#f8f9fa'
plt.rcParams['axes.facecolor'] = '#ffffff'
plt.rcParams['axes.edgecolor'] = '#e9ecef'
plt.rcParams['grid.color'] = '#f1f3f5'
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 10

# Helper function to style chart axes
def style_axes(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=14, pad=15, fontweight='bold', color='#212529')
    ax.set_xlabel(xlabel, fontsize=11, labelpad=10, color='#495057')
    ax.set_ylabel(ylabel, fontsize=11, labelpad=10, color='#495057')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#dee2e6')
    ax.spines['bottom'].set_color('#dee2e6')
    ax.grid(True, linestyle='--', alpha=0.5)

# Graph 1: Age distribution (Histogram)
# Since we have simulated missing values in age, we drop NaNs for plotting
age_data = df['age'].dropna()

fig, ax = plt.subplots(figsize=(8, 5))
counts, bins, patches = ax.hist(age_data, bins=15, color='#4dabf7', edgecolor='#339af0', alpha=0.85, rwidth=0.9)
# Add a color gradient to columns for visualization appeal
for patch, count in zip(patches, counts):
    # Normalize count for alpha
    alpha = 0.5 + 0.5 * (count / max(counts))
    patch.set_alpha(alpha)

style_axes(ax, "Patient Age Distribution", "Age (years)", "Frequency")
plt.tight_layout()
plt.savefig('age_distribution.png', dpi=150, facecolor=fig.get_facecolor())
plt.close()
print("Saved: age_distribution.png")

# Graph 2: Cholesterol distribution (Boxplot with strip plot overlay)
chol_data = df['chol'].dropna()

fig, ax = plt.subplots(figsize=(8, 5))
# Custom boxplot styling
box = ax.boxplot(chol_data, vert=False, patch_artist=True, 
                 boxprops=dict(facecolor='#e8f7f5', color='#0ca678', linewidth=1.5),
                 whiskerprops=dict(color='#0ca678', linewidth=1.5),
                 capprops=dict(color='#0ca678', linewidth=1.5),
                 medianprops=dict(color='#099268', linewidth=2.0),
                 flierprops=dict(marker='o', markerfacecolor='#e64980', markersize=6, linestyle='none'))

# Overlay scatter of points (jittered) for premium interactive-like feel
y_jitter = np.random.normal(1, 0.04, size=len(chol_data))
ax.scatter(chol_data, y_jitter, color='#0ca678', alpha=0.3, s=15, label='Patient Samples')

style_axes(ax, "Serum Cholesterol Levels", "Cholesterol (mg/dl)", "")
ax.set_yticks([]) # Hide Y-axis ticks for horizontal boxplot
plt.legend(loc='upper right', framealpha=0.8)
plt.tight_layout()
plt.savefig('cholesterol_distribution.png', dpi=150, facecolor=fig.get_facecolor())
plt.close()
print("Saved: cholesterol_distribution.png")

# Graph 3: Heart disease count (Bar Chart)
disease_counts = df['target'].value_counts()

fig, ax = plt.subplots(figsize=(6, 5))
bars = ax.bar(['No Disease (0)', 'Heart Disease (1)'], disease_counts.values, 
              color=['#adb5bd', '#ff6b6b'], width=0.6, edgecolor=['#868e96', '#fa5252'], linewidth=1.2)

# Add values above bars
for bar in bars:
    height = bar.get_height()
    ax.annotate(f'{height}',
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),  # 3 points vertical offset
                textcoords="offset points",
                ha='center', va='bottom', fontsize=10, fontweight='bold', color='#495057')

style_axes(ax, "Heart Disease Diagnosis Counts", "Status", "Number of Patients")
ax.grid(True, axis='y', linestyle='--', alpha=0.5)
ax.grid(False, axis='x')
plt.tight_layout()
plt.savefig('heart_disease_count.png', dpi=150, facecolor=fig.get_facecolor())
plt.close()
print("Saved: heart_disease_count.png")

print("\nAll 3 graphs have been generated and saved successfully!")
print("=" * 60)
