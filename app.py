# app.py
from flask import Flask, request, jsonify, render_template
import pickle
import numpy as np
import os

# Load pipeline and model
with open('Dragon_pipeline.pkl', 'rb') as f:
    my_pipeline = pickle.load(f)

with open('Dragon_model.pkl', 'rb') as f:
    model = pickle.load(f)

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Extract 14 feature values from form
    int_features = [float(x) for x in request.form.values()]
    final_features = np.array([int_features])

    # Transform using pipeline, then predict
    transformed = my_pipeline.transform(final_features)
    prediction = model.predict(transformed)

    output = round(prediction[0], 2)

    return render_template('index.html', 
                           prediction_text='Estimated House Price (MEDV): ${}'.format(output))

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)