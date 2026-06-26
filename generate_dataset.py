import pandas as pd
import numpy as np

# Set random seed for reproducibility
np.random.seed(42)

n_samples = 303

# Generate synthetic features
age = np.random.normal(loc=54.4, scale=9.0, size=n_samples).astype(int)
# Clip age between 29 and 80
age = np.clip(age, 29, 80)

sex = np.random.choice([0, 1], size=n_samples, p=[0.32, 0.68]) # 0=female, 1=male

# Chest pain type (0, 1, 2, 3)
cp = np.random.choice([0, 1, 2, 3], size=n_samples, p=[0.47, 0.16, 0.29, 0.08])

# Resting blood pressure (mm Hg)
trestbps = np.random.normal(loc=131.6, scale=17.5, size=n_samples).astype(int)
trestbps = np.clip(trestbps, 94, 200)

# Serum cholesterol (mg/dl)
chol = np.random.normal(loc=246.0, scale=51.0, size=n_samples).astype(int)
chol = np.clip(chol, 126, 564)

# Fasting blood sugar > 120 mg/dl (1 = true; 0 = false)
fbs = np.random.choice([0, 1], size=n_samples, p=[0.85, 0.15])

# Resting electrocardiographic results (0, 1, 2)
restecg = np.random.choice([0, 1, 2], size=n_samples, p=[0.49, 0.49, 0.02])

# Max heart rate achieved
thalach = (200 - 0.7 * age + np.random.normal(loc=0, scale=15, size=n_samples)).astype(int)
thalach = np.clip(thalach, 71, 202)

# Exercise induced angina (1 = yes; 0 = no)
exang = np.random.choice([0, 1], size=n_samples, p=[0.67, 0.33])

# ST depression induced by exercise relative to rest
oldpeak = np.abs(np.random.normal(loc=1.0, scale=1.1, size=n_samples))
oldpeak = np.round(np.clip(oldpeak, 0.0, 6.2), 1)

# Slope of peak exercise ST segment (0, 1, 2)
slope = np.random.choice([0, 1, 2], size=n_samples, p=[0.07, 0.46, 0.47])

# Number of major vessels (0-3) colored by flourosopy
ca = np.random.choice([0, 1, 2, 3, 4], size=n_samples, p=[0.58, 0.21, 0.13, 0.06, 0.02])

# Thal (1 = normal; 2 = fixed defect; 3 = reversible defect; 0 = unknown)
thal = np.random.choice([0, 1, 2, 3], size=n_samples, p=[0.01, 0.06, 0.54, 0.39])

# Define target (heart disease probability dependent on cp, thalach, oldpeak, ca, sex)
z = -2.0 + 0.8 * cp - 0.015 * (thalach - 150) + 0.6 * oldpeak + 0.8 * ca - 0.5 * sex + 0.02 * (age - 50)
prob = 1 / (1 + np.exp(-z))
target = (np.random.random(n_samples) < prob).astype(int)

# Create DataFrame
df = pd.DataFrame({
    'age': age,
    'sex': sex,
    'cp': cp,
    'trestbps': trestbps,
    'chol': chol,
    'fbs': fbs,
    'restecg': restecg,
    'thalach': thalach,
    'exang': exang,
    'oldpeak': oldpeak,
    'slope': slope,
    'ca': ca,
    'thal': thal,
    'target': target
})

# Let's introduce a few random missing values (e.g. 2 in age, 3 in chol) to verify checking missing values
df.loc[np.random.choice(n_samples, 2, replace=False), 'age'] = np.nan
df.loc[np.random.choice(n_samples, 3, replace=False), 'chol'] = np.nan

# Save to CSV
df.to_csv('heart.csv', index=False)
print("Successfully generated synthetic dataset: heart.csv")
