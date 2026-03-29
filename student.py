import pandas as pd
from sklearn.linear_model import LinearRegression

# Load dataset
df = pd.read_csv("student-performance-prediction/student_data.csv")

# Features & target
X = df[['Hours', 'Attendance', 'Previous']]
y = df['Final']

# Train model
model = LinearRegression()
model.fit(X, y)

# Prediction
prediction = model.predict([[5, 80, 70]])

print("Predicted Final Score:", prediction)

# Show importance (coefficients)
print("Impact of each feature:", model.coef_)