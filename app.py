from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load("model/parkinson_model.pkl")
scaler = joblib.load("model/scaler.pkl")


@app.route("/")
def home():
    return render_template("index.html", show_result=False)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        features = [
            float(request.form["Average_Voice_Frequency"]),
            float(request.form["Highest_Voice_Frequency"]),
            float(request.form["Lowest_Voice_Frequency"]),
            float(request.form["Voice_Frequency_Variation"]),
            float(request.form["Noise_Harmonics_Ratio"]),
            float(request.form["Spread_1"]),
            float(request.form["Spread_2"]),
            float(request.form["Absolute_Jitter"]),
            float(request.form["APQ5"]),
            float(request.form["Pitch_Period_Entropy"])
        ]

        features = np.array(features).reshape(1, -1)

        features = scaler.transform(features)

        prediction = model.predict(features)[0]

        if prediction == 1:
           prediction_text = "Parkinson's Disease Detected"
        else:
            prediction_text = "Healthy"

        return render_template( "index.html", prediction=prediction_text, show_result=True)

    except Exception as e:
        return f"Error: {e}"


if __name__ == "__main__":
    app.run(host='0.0.0.0',port=5000)