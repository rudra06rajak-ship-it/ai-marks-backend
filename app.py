from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
import os

app = Flask(__name__)
CORS(app)

# Training data
X = np.array([1, 2, 3, 4, 5, 6, 7, 8]).reshape(-1, 1)
y = np.array([30, 40, 52, 63, 72, 80, 87, 92])

# Train model
poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(X)

model = LinearRegression()
model.fit(X_poly, y)

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    hours = float(data['hours'])

    prediction = model.predict(poly.transform([[hours]]))[0]
    prediction = max(0, min(100, prediction))

    if hours < 3:
        confidence = "Low"
        explanation = "Very little study time. Understanding may be weak."
    elif 3 <= hours < 6:
        confidence = "Medium"
        explanation = "You studied moderately. Understanding is improving."
    elif 6 <= hours <= 9:
        confidence = "High"
        explanation = "You studied well. This is the ideal study range."
    else:
        confidence = "Medium"
        explanation = "Too much studying may cause tiredness and reduce focus."

    return jsonify({
        "marks": round(prediction),
        "confidence": confidence,
        "explanation": explanation
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
