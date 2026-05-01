import pandas as pd
import os

os.makedirs('data', exist_ok=True)

data = {
    'text': [
        "Netflix's new season is absolutely incredible!", 
        "The delivery from Zomato was 2 hours late. Terrible service.",
        "Just okay experience at the bank today, nothing special.", 
        "I love the new UI update on Swiggy! So smooth.",
        "My account was debited twice. This is a nightmare.", 
        "The movie was a bit boring, but the acting was fine.",
        "Amazon's customer support resolved my issue in 5 minutes. Amazing!", 
        "The food was cold and tasteless. Never ordering again.",
        "Standard political debate. Nothing new to see here.", 
        "Wow, the new AI features in this app are mind-blowing!"
    ],
    'sentiment': ['positive', 'negative', 'neutral', 'positive', 'negative', 'neutral', 'positive', 'negative', 'neutral', 'positive']
}

df_base = pd.DataFrame(data)
df = pd.concat([df_base] * 50, ignore_index=True)
df.to_csv('data/social_media_data.csv', index=False)
print(f"✅ Created: data/social_media_data.csv ({len(df)} rows)")