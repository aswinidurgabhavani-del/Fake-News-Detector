from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

news = [
    "Government launches new education policy",
    "Scientists discover water on mars",
    "Aliens landed in my backyard yesterday",
    "Magic pill makes people invisible"
]

labels = ["REAL", "REAL", "FAKE", "FAKE"]

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(news)

model = MultinomialNB()
model.fit(X, labels)

user_news = input("Enter news headline: ")

prediction = model.predict(
    vectorizer.transform([user_news])
)

print("Prediction:", prediction[0])