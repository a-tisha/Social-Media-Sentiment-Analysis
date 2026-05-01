import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import joblib
import os

os.makedirs('models', exist_ok=True)

# 1. Load Data
df = pd.read_csv('data/social_media_data.csv')

# 2. NLP Preprocessing: TF-IDF Vectorization
# Removes common words (stop_words) and extracts meaningful features
vectorizer = TfidfVectorizer(stop_words='english', max_features=1000)
X_vec = vectorizer.fit_transform(df['text'])
y = df['sentiment']

# 3. Training: Logistic Regression
model = LogisticRegression()
model.fit(X_vec, y)

# 4. Save Assets
joblib.dump(model, 'models/sentiment_model.pkl')
joblib.dump(vectorizer, 'models/vectorizer.pkl')
print("💾 Model and Vectorizer saved successfully.")