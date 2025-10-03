from flask import Flask, request, render_template
import pickle
import numpy as np

# Load the trained model
model_path = "DecisionTreeModel.pkl"
with open(model_path, "rb") as file:
    model = pickle.load(file)

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html", prediction_text=None)

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get values from form (as float)
        wind_speed = float(request.form.get("windSpeed", 0))
        wind_dir = float(request.form.get("windDir", 0))
        pressure = float(request.form.get("pressure", 0))
        temperature = float(request.form.get("temperature", 0))

        # Arrange features in the same order as model training
        features = np.array([[wind_speed, wind_dir, pressure, temperature]])

        # Predict
        prediction = model.predict(features)
        output = round(float(prediction[0]), 2)

        return render_template(
            "index.html",
            prediction_text=f"Predicted Power Output: {output} kW"
        )

    except Exception as e:
        return render_template(
            "index.html",
            prediction_text=f"Error: {str(e)}"
        )

if __name__ == "__main__":
    app.run(debug=True)
