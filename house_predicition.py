import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Load dataset
df = pd.read_csv("house_data.csv")

print("Dataset:")
print(df)

# Features and target
X = df[["Rooms", "Size"]]
y = df["Price"]

# Train model
model = LinearRegression()
model.fit(X, y)

# Prediction
rooms = int(input("Enter number of rooms: "))
size = int(input("Enter size in square feet: "))

predicted_price = model.predict([[rooms, size]])

print("\nPredicted House Price:", predicted_price[0])

# Scatter plot
plt.scatter(df["Size"], df["Price"])
plt.xlabel("Size (sq ft)")
plt.ylabel("Price")
plt.title("House Price vs Size")
plt.show()