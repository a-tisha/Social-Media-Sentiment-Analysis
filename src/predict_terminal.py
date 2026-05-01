import joblib

# Load trained assets
model = joblib.load('models/sentiment_model.pkl')
vectorizer = joblib.load('models/vectorizer.pkl')

print("--- 🧠 Social Media Sentiment Engine ---")
print("Type 'exit' to quit.")

while True:
    user_text = input("\nEnter comment to analyze: ")
    if user_text.lower() == 'exit':
        break
    
    # Process and Predict
    vec = vectorizer.transform([user_text])
    prediction = model.predict(vec)[0]
    
    # Output result with "visual" cues
    emoji = "😊" if prediction == 'positive' else "😡" if prediction == 'negative' else "😐"
    print(f"Analysis: {prediction.upper()} {emoji}")