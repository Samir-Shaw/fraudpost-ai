from flask import Flask, render_template, request
from src.pipeline.predict_pipeline import PredictPipeline

app = Flask(__name__)
pipeline = PredictPipeline()


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    probability = None

    if request.method == "POST":
        title = request.form.get("title", "")
        company_profile = request.form.get("company_profile", "")
        description = request.form.get("description", "")
        requirements = request.form.get("requirements", "")
        benefits = request.form.get("benefits", "")

        telecommuting = 1 if request.form.get("telecommuting") else 0
        has_company_logo = 1 if request.form.get("has_company_logo") else 0
        has_questions = 1 if request.form.get("has_questions") else 0

        prediction, probability = pipeline.predict(
            title=title,
            company_profile=company_profile,
            description=description,
            requirements=requirements,
            benefits=benefits,
            telecommuting=telecommuting,
            has_company_logo=has_company_logo,
            has_questions=has_questions,
        )

    return render_template(
        "index.html",
        prediction=prediction,
        probability=probability,
    )


if __name__ == "__main__":
    app.run(debug=True)