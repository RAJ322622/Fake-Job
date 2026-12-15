# Fake Job Detection — UI and Theme

The Streamlit application has been updated to follow the supplied dark navy / purple reference design.

## Run on Windows

Open Anaconda Prompt or Command Prompt, change to this project folder (the folder containing `requirements.txt`), then run:

```bat
python -m pip install -r requirements.txt
python -m streamlit run web_app/app.py
```

Open the local URL printed by Streamlit (normally `http://localhost:8501`).

## Included UI

- Login and Sign Up screen based on the supplied reference image.
- Project title shown as **Fake Job Detection**.
- Google sign-up option is not included.
- Dark navy background, purple gradients, rounded form panel, feature list and AI job-check illustration.
- Dashboard with session-based prediction metrics, recent predictions, job-status chart and quick actions.
- Sidebar navigation for Dashboard, Check Job (Prediction), My Predictions, Analytics, Model Information, Dataset, Training, Batch Analysis and Settings.
- Existing prediction, training, evaluation, batch analysis, dataset information and history methods are retained.

## Existing model integration

The prediction loader in `src/models/predict.py` attempts to load these model artifacts by default:

- LSTM
- BERT
- Logistic Regression
- Random Forest
- XGBoost

The training implementation also supports SVM, but it is not part of the default model-loading list. Model selection in the sidebar is based on models that successfully load.

**Important:** This uploaded ZIP contains the model source code but does not include a `models/` directory with trained model artifacts. The UI preserves the existing model-loading and prediction integration; to run real predictions, place your trained model files in the expected `models/` directory (for example, `models/lstm_model.pkl`, `models/bert_model.pkl`, `models/logistic_model.pkl`, `models/random_forest_model.pkl`, and `models/xgboost_model.pkl`) or train them using the existing training workflow.

## Authentication note

Login/Signup is a demo flow using Streamlit session state. New accounts exist only in the current session and passwords are not stored securely or permanently. Connect a proper authentication backend before public deployment.
