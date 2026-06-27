import pandas as pd
from flask import Flask, render_template, request
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

app = Flask(__name__)

data = pd.read_csv('dataset.csv')

data['label'] = data['label'].map({
    'phishing': 1,
    'safe': 0
})

X = data['email']
y = data['label']

vectorizer = TfidfVectorizer(stop_words='english')
X = vectorizer.fit_transform(X)

model = MultinomialNB()
model.fit(X, y)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    email = request.form['email']

    email_vector = vectorizer.transform([email])

    prediction = model.predict(email_vector)

    if prediction[0] == 1:
        result = "Phishing Email"
    else:
        result = "Safe Email"

    return render_template('index.html', prediction=result)

if __name__ == '__main__':
    app.run(debug=True)