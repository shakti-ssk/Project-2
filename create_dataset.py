import pandas as pd
import random

genders = ["Male", "Female"]
data = []

for i in range(1, 201):
    data.append([
        i,
        random.choice(genders),
        random.randint(18, 70),
        random.randint(15, 140),
        random.randint(1, 100)
    ])

df = pd.DataFrame(data, columns=[
    "CustomerID",
    "Gender",
    "Age",
    "Annual Income (k$)",
    "Spending Score (1-100)"
])

df.to_csv("Mall_Customers.csv", index=False)

print("Mall_Customers.csv created successfully!")
