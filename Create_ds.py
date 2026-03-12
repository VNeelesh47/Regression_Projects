import numpy as np 
import pandas as pd 
np.random.seed(42) 
n_samples = 10000 
# Generate correlated features 
area = np.random.normal(2000, 500, n_samples) 
bedrooms = np.random.poisson(3, n_samples) + 1 
bathrooms = bedrooms * 0.8 + np.random.normal(0, 0.5, n_samples) 
age = np.random.exponential(15, n_samples) 
distance_city = np.random.gamma(2, 3, n_samples) 
crime_rate = np.random.exponential(5, n_samples) 
school_rating = np.random.beta(2, 1, n_samples) * 9 + 1 
garage = np.random.binomial(3, 0.6, n_samples) 
basement = area * 0.3 + np.random.normal(0, 200, n_samples) 
# Complex price relationship with non-linearities 
price = (150 * area +  
         10000 * bedrooms +  
         8000 * bathrooms -  
         300 * age -  
         2000 * distance_city -  
         1000 * crime_rate +  
         5000 * school_rating +  
         3000 * garage +  
         50 * basement + 
         0.01 * area**2 -  # Non-linear term 
         100 * age * distance_city +  # Interaction 
         np.random.normal(0, 20000, n_samples))  # Noise 

df = pd.DataFrame({
    'area': area,
    'bedrooms': bedrooms,
    'bathrooms': bathrooms,
    'age': age,
    'distance_city': distance_city,
    'crime_rate': crime_rate,
    'school_rating': school_rating,
    'garage': garage,
    'basement': basement,
    'price': price
})

for col in df.columns:
    df.loc[df.sample(frac=0.05, random_state=42).index, col] = np.nan

outlier_index = df.sample(frac=0.02, random_state=42).index
df.loc[outlier_index, "price"] *= 3

df.to_csv("Dataset.csv", index=False)