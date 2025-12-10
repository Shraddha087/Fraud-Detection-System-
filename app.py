from flask import Flask, render_template, request
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__)
model = pickle.load(open("model.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    amount = float(request.form["amount"])
    old_balance = float(request.form["oldbalance"])
    new_balance = float(request.form["newbalance"])

    data = np.array([[amount, old_balance, new_balance]])
    prediction = model.predict(data)[0]

    result = "🚨 FRAUD TRANSACTION" if prediction == 1 else "✅ LEGIT TRANSACTION"

    return render_template("index.html", prediction=result)

if __name__ == "__main__":
    app.run(debug=True)
