import pandas as pd
import re
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. Load the dataset
# The file has been updated to sentiment.csv
df = pd.read_csv('sentiment.csv')

# 2. Data Preprocessing
def clean_tweet(text):
    # Remove twitter handles (@user)
    text = re.sub(r'@[\w]*', '', text)
    # Remove special characters and numbers, keeping hashtags
    text = re.sub(r'[^a-zA-Z#]', ' ', text)
    # Remove short words (less than 3 characters) and lowercase
    text = ' '.join([w for w in text.split() if len(w) > 2])
    return text.lower().strip()

df['clean_tweet'] = df['tweet'].apply(clean_tweet)

# 3. Quick Exploratory Analysis (Visualization)
plt.figure(figsize=(6, 4))
sns.countplot(x='label', data=df)
plt.title('Distribution of Sentiment Labels')
plt.savefig('sentiment_distribution.png')
# Note: 0 = Positive/Neutral, 1 = Racist/Sexist

# 4. Feature Extraction (TF-IDF Vectorization)
tfidf_vec = TfidfVectorizer(max_features=1000, stop_words='english')
X = tfidf_vec.fit_transform(df['clean_tweet'])
y = df['label']

# 5. Split Data (80% Train, 20% Test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 6. Build and Train Model
# Using class_weight='balanced' helps the model catch the rare '1' labels better
model = LogisticRegression(class_weight='balanced')
model.fit(X_train, y_train)

# 7. Evaluate Performance
predictions = model.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, predictions):.2%}")
print("\nClassification Report:\n", classification_report(y_test, predictions))

# 8. Test with New Sentences
samples = ["I love spending time with family! #blessed", "this is a very hateful and mean post"]
sample_vec = tfidf_vec.transform(samples)
sample_preds = model.predict(sample_vec)

for tweet, pred in zip(samples, sample_preds):
    result = "Toxic/Negative" if pred == 1 else "Positive/Neutral"
    print(f"Tweet: {tweet} -> Prediction: {result}")