import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
# --- 1. Synthetic Data Generation ---
np.random.seed(42)  # for reproducibility
n_samples = 500
data = {
    'Age': np.random.randint(18, 80, n_samples),
    'Income': np.random.randint(20000, 150000, n_samples),
    'TravelTime': np.random.randint(5, 120, n_samples),  # Travel time in minutes
    'MissedAppointments': np.random.randint(0, 5, n_samples), # Number of missed appointments in the past year
    'NoShow': np.random.choice([0, 1], size=n_samples, p=[0.8, 0.2]) # 0: Showed up, 1: No-show
}
df = pd.DataFrame(data)
# --- 2. Data Cleaning and Feature Engineering ---
# No significant cleaning needed for synthetic data, but this section is crucial for real-world data.
# Example: Handling missing values, outlier detection, etc.
# --- 3. Exploratory Data Analysis (EDA) ---
plt.figure(figsize=(10, 6))
sns.countplot(x='NoShow', data=df)
plt.title('No-Show Distribution')
plt.xlabel('No-Show (0: Showed up, 1: No-show)')
plt.ylabel('Count')
plt.savefig('no_show_distribution.png')
print("Plot saved to no_show_distribution.png")
plt.figure(figsize=(10, 6))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title('Correlation Matrix')
plt.savefig('correlation_matrix.png')
print("Plot saved to correlation_matrix.png")
# --- 4. Predictive Modeling ---
X = df[['Age', 'Income', 'TravelTime', 'MissedAppointments']]
y = df['NoShow']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LogisticRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy:.2f}")
print(classification_report(y_test, y_pred))
# --- 5. Model Evaluation and Refinement (Further steps would be needed in a real-world scenario)---
# This section would typically involve more sophisticated model evaluation metrics, hyperparameter tuning, 
# and potentially exploring other machine learning algorithms.