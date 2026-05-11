# importing required libraries

from flask import Flask, request, render_template
import numpy as np
import warnings
import pickle

from feature import FeatureExtraction

warnings.filterwarnings('ignore')

# Load trained model
file = open("new_model.pkl", "rb")
gbc = pickle.load(file)
file.close()

app = Flask(__name__)


@app.route("/", methods=["GET", "POST"])
def index():

    if request.method == "POST":

        # Get URL from form
        url = request.form["url"]

        # Extract URL features
        obj = FeatureExtraction(url)

        x = np.array(obj.getFeaturesList()).reshape(1, 30)

        # Predict
        y_pred = gbc.predict(x)[0]

        # Probability scores
        y_pro_phishing = gbc.predict_proba(x)[0, 0]
        y_pro_non_phishing = gbc.predict_proba(x)[0, 1]

        # Scores
        safe_score = round(y_pro_non_phishing * 100, 2)
        phishing_score = round(y_pro_phishing * 100, 2)

        # Result text
        if y_pred == 1:
            result = "SAFE WEBSITE"
            color = "green"
        else:
            result = "PHISHING / SUSPICIOUS WEBSITE"
            color = "red"

        # Google Shopping comparison link
        compare_link = f"https://flash.co/{url}"

        return render_template(
            "index.html",
            url=url,
            xx=safe_score,
            result=result,
            color=color,
            compare_link=compare_link,
            phishing_score=phishing_score
        )

    return render_template(
        "index.html",
        xx=-1
    )


if __name__ == "__main__":
    app.run(debug=True)