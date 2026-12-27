import pandas as pd
import matplotlib.pyplot as plt

# Load battery dataset
data = pd.read_csv("battery_history.csv")

# Display first five rows
print(data.head())

# Display dataset information
print(data.info())

# Display statistical summary
print(data.describe())

# Check missing values
print(data.isnull().sum())

# Plot battery-related data
numeric_data = data.select_dtypes(include="number")

if not numeric_data.empty:
    numeric_data.plot(figsize=(10, 5))
    plt.title("Battery Data Analysis")
    plt.xlabel("Record")
    plt.ylabel("Value")
    plt.tight_layout()
    plt.show()