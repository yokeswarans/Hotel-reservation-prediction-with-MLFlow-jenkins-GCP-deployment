<div align="center">

# 🏨 Hotel Reservation Cancellation Prediction

**An end-to-end MLOps project that predicts whether a hotel guest will cancel their booking —
from raw data in the cloud to a live web app, fully automated with CI/CD.**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LightGBM](https://img.shields.io/badge/Model-LightGBM-02569B)](https://lightgbm.readthedocs.io/)
[![MLflow](https://img.shields.io/badge/Tracking-MLflow-0194E2?logo=mlflow&logoColor=white)](https://mlflow.org/)
[![Flask](https://img.shields.io/badge/App-Flask-000000?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![Docker](https://img.shields.io/badge/Container-Docker-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)
[![Jenkins](https://img.shields.io/badge/CI%2FCD-Jenkins-D24939?logo=jenkins&logoColor=white)](https://www.jenkins.io/)
[![Google Cloud](https://img.shields.io/badge/Deployed%20on-Cloud%20Run-4285F4?logo=googlecloud&logoColor=white)](https://cloud.google.com/run)

### 🔗 [**Try the live app →**](https://ml-project-ywnlzudsyq-uc.a.run.app)

<img src="docs/images/app-screenshot.png" alt="Screenshot of the Hotel Reservation Prediction web app showing a 'Likely to cancel' result" width="900">

</div>

---

## 📖 Table of contents

- [What is this project?](#-what-is-this-project)
- [How it works](#-how-it-works)
- [Tech stack](#-tech-stack)
- [The machine learning pipeline](#-the-machine-learning-pipeline)
- [Model performance](#-model-performance)
- [What the model looks at](#-what-the-model-looks-at)
- [Project structure](#-project-structure)
- [Run it on your computer](#-run-it-on-your-computer)
- [Run it with Docker](#-run-it-with-docker)
- [CI/CD with Jenkins](#-cicd-with-jenkins)
- [Deployment on Google Cloud Run](#-deployment-on-google-cloud-run)
- [Configuration](#-configuration)
- [Troubleshooting](#-troubleshooting)
- [Author](#-author)

---

## 💡 What is this project?

Hotels lose a lot of money when guests cancel at the last minute — the room often stays empty.
If a hotel knew **in advance** which bookings are likely to be cancelled, it could act early:
send a reminder, ask for a deposit, or safely overbook.

This project builds exactly that:

| | |
|---|---|
| 🎯 **The question** | *"Will this guest cancel their reservation?"* |
| 🧠 **The answer** | A machine learning model (LightGBM) trained on **36,275 real hotel bookings** says **"Likely to cancel"** or **"Likely to stay"**. |
| 🖥️ **How you use it** | A simple web page: type in the booking details, press one button, get the prediction instantly. |
| ⚙️ **What makes it MLOps** | Every step — getting the data, training, packaging, and deploying — is automated. Push code to GitHub, and Jenkins rebuilds and redeploys the app on Google Cloud by itself. |

> **New to machine learning?** Think of the model as a very experienced hotel manager who has
> looked at tens of thousands of past bookings and learned the patterns of guests who cancel
> (for example: booked many months ahead, no special requests, booked online). It then
> applies those patterns to a new booking.

---

## 🔄 How it works

```mermaid
flowchart LR
    A[(Google Cloud<br/>Storage bucket)] -->|download CSV| B[Data ingestion<br/>80/20 train-test split]
    B --> C[Preprocessing<br/>encode · fix skew · SMOTE<br/>top-10 features]
    C --> D[Model training<br/>LightGBM + tuning]
    D -->|metrics, params, model| E[(MLflow)]
    D --> F[lgbm_model.pkl]
    F --> G[Flask web app]

    subgraph CICD [Automated by Jenkins on every build]
        H[GitHub repo] --> I[Docker build<br/>trains the model]
        I --> J[Push image to<br/>Artifact Registry]
        J --> K[Deploy to<br/>Cloud Run]
    end

    K --> L((🌍 Live app))
```

**In plain words:**

1. **Get the data** — the raw booking data lives in a Google Cloud Storage bucket. The pipeline downloads it and splits it into a training set (80%) and a test set (20%).
2. **Clean the data** — text columns are turned into numbers, very skewed numbers are smoothed out, the classes are balanced, and only the 10 most useful columns are kept.
3. **Train the model** — a LightGBM classifier is trained and its settings are tuned automatically.
4. **Track the experiment** — every run's settings, scores and model file are recorded in MLflow, so you can compare runs later.
5. **Serve the model** — a Flask web app loads the trained model and shows predictions in the browser.
6. **Automate everything** — Jenkins pulls the code from GitHub, builds a Docker image (which trains the model inside it), pushes the image to Google Cloud, and deploys it to Cloud Run.

---

## 🧰 Tech stack

| Area | Tools |
|---|---|
| **Language** | Python 3.11+ |
| **Data & ML** | pandas, NumPy, scikit-learn, imbalanced-learn (SMOTE), LightGBM, SciPy |
| **Experiment tracking** | MLflow |
| **Web app** | Flask, HTML, CSS |
| **Cloud** | Google Cloud Storage (data), Artifact Registry (images), Cloud Run (hosting) |
| **Containers** | Docker (with BuildKit secrets) |
| **CI/CD** | Jenkins (running in Docker) |
| **Config** | YAML |

---

## 🧪 The machine learning pipeline

The whole pipeline runs with one command: `python pipeline/training_pipeline.py`.
It is made of three steps, each in its own file under [`src/`](src):

### 1. Data ingestion — [`src/data_ingestion.py`](src/data_ingestion.py)
- Downloads `Hotel_Reservations.csv` from the Google Cloud Storage bucket set in [`config/config.yaml`](config/config.yaml).
- Saves it as `artifacts/raw/raw.csv`.
- Splits it into `train.csv` (80%) and `test.csv` (20%).

### 2. Data preprocessing — [`src/data_preprocessing.py`](src/data_preprocessing.py)
| Step | What it does | Why |
|---|---|---|
| Drop columns | Removes `Booking_ID` and the index column, and drops duplicate rows | IDs carry no useful pattern |
| Label encoding | Turns text categories (e.g. `Online`, `Corporate`) into numbers | Models only understand numbers |
| Skewness handling | Applies `log1p` to numeric columns with skewness above **5** | Very lopsided values confuse the model |
| SMOTE balancing | Creates synthetic examples of the smaller class | Without it, the model would favour "not cancelled", which is far more common |
| Feature selection | A Random Forest ranks all columns and the **top 10** are kept | Simpler model, faster predictions, less noise |

Results are saved to `artifacts/processed/`.

### 3. Model training — [`src/model_training.py`](src/model_training.py)
- Trains a **LightGBM** classifier.
- Tunes its hyperparameters with **RandomizedSearchCV** (search space in [`config/model_params.py`](config/model_params.py)).
- Evaluates it on the test set (accuracy, precision, recall, F1).
- Saves the model to `artifacts/models/lgbm_model.pkl`.
- Logs the datasets, parameters, metrics and model to **MLflow**.

To browse your experiments, run this from the project root and open <http://127.0.0.1:5000>:

```bash
mlflow ui
```

---

## 📊 Model performance

Results on the held-out test set from one training run:

| Metric | Score | What it means |
|---|---|---|
| **Accuracy** | **87.9%** | Out of 100 bookings, about 88 are predicted correctly |
| **Precision** | 86.3% | When the model says "will stay", it is right 86% of the time |
| **Recall** | 90.1% | Of all guests who really stayed, the model finds 90% |
| **F1 score** | 88.2% | A balance of precision and recall |

> Scores change slightly between runs because the hyperparameter search is random.
> The search is kept small (`n_iter=2`, `cv=2`) so the pipeline runs fast inside CI/CD;
> raise these values in [`config/model_params.py`](config/model_params.py) for a better model.

---

## 🔍 What the model looks at

These are the 10 booking details the model uses — and the 10 fields on the web page:

| Field | Meaning | Example |
|---|---|---|
| `lead_time` | Days between the booking date and the arrival date | `45` |
| `no_of_special_requests` | Number of special requests (high floor, extra bed…) | `1` |
| `avg_price_per_room` | Average price per night | `99.50` |
| `arrival_month` | Month of arrival (1–12) | `8` (August) |
| `arrival_date` | Day of the month of arrival (1–31) | `15` |
| `market_segment_type` | Where the booking came from | `Online`, `Corporate`, `Offline`, `Aviation`, `Complimentary` |
| `no_of_week_nights` | Nights from Sunday to Thursday | `2` |
| `no_of_weekend_nights` | Friday and Saturday nights | `1` |
| `type_of_meal_plan` | Meal plan chosen | `Meal Plan 1`, `Meal Plan 2`, `Meal Plan 3`, `Not Selected` |
| `room_type_reserved` | Room category | `Room Type 1` … `Room Type 7` |

### 🧾 Try it yourself

| Scenario | Inputs | Prediction |
|---|---|---|
| 🔴 Risky booking | Lead time **300**, price **120**, special requests **0**, **Online**, August 15, 3 weeknights, 2 weekend nights, Room Type 1, Meal Plan 1 | **Likely to cancel** |
| 🟢 Safe booking | Same as above, but lead time **2**, special requests **3**, **Corporate** | **Likely to stay** |

**Patterns the model has learned:** bookings made far in advance, with no special requests,
made online and at a higher price are more likely to be cancelled.

---

## 🗂️ Project structure

```
Hotel-reservation-prediction-with-MLFlow-jenkins-GCP-deployment/
│
├── application.py            # Flask web app (serves the prediction page on port 8080)
├── pipeline/
│   └── training_pipeline.py  # Runs ingestion → preprocessing → training in one go
│
├── src/                      # The core ML code
│   ├── data_ingestion.py     # Download data from GCS and split train/test
│   ├── data_preprocessing.py # Clean, encode, balance and select features
│   ├── model_training.py     # Train, tune, evaluate, save and log to MLflow
│   ├── logger.py             # Writes daily log files to logs/
│   └── custom_exception.py   # Errors that include the file name and line number
│
├── config/
│   ├── config.yaml           # Bucket name, split ratio, column lists, settings
│   ├── paths_config.py       # Where every file is read from / written to
│   └── model_params.py       # LightGBM search space and tuning settings
│
├── utils/
│   └── common_functions.py   # Helpers: read YAML, load CSV
│
├── template/index.html       # Web page
├── static/style.css          # Web page styling
│
├── artifacts/                # Created by the pipeline
│   ├── raw/                  # raw.csv, train.csv, test.csv
│   ├── processed/            # processed_train.csv, processed_test.csv
│   └── models/               # lgbm_model.pkl
│
├── notebook/notebook.ipynb   # Exploratory data analysis
│
├── dockerfile                # Builds the app image (trains the model during the build)
├── .dockerignore             # Keeps venv, logs and keys out of the image
├── Jenkinsfile               # CI/CD pipeline definition
├── custom_jenkins/dockerfile # Jenkins image with Docker installed
│
├── requirements.txt          # Python dependencies
└── setup.py                  # Makes the project installable (pip install -e .)
```

---

## 🚀 Run it on your computer

### Prerequisites
- **Python 3.11+**
- **Git**
- A **Google Cloud** account with a service-account key (JSON) that can read your storage bucket — only needed to download fresh data

### 1. Clone the repository
```bash
git clone https://github.com/yokeswarans/Hotel-reservation-prediction-with-MLFlow-jenkins-GCP-deployment.git
cd Hotel-reservation-prediction-with-MLFlow-jenkins-GCP-deployment
```

### 2. Create and activate a virtual environment
```bash
python -m venv venv
```

| Your terminal | Activate command |
|---|---|
| Windows PowerShell | `.\venv\Scripts\Activate.ps1` |
| Windows Command Prompt | `venv\Scripts\activate.bat` |
| macOS / Linux / Git Bash | `source venv/bin/activate` (Git Bash: `source venv/Scripts/activate`) |

You will see `(venv)` at the start of your prompt when it is active.

### 3. Install the project
```bash
pip install -e .
```

### 4. Point to your Google Cloud key
| Your terminal | Command |
|---|---|
| Windows PowerShell | `$env:GOOGLE_APPLICATION_CREDENTIALS="C:\path\to\your-key.json"` |
| Windows Command Prompt | `set GOOGLE_APPLICATION_CREDENTIALS=C:\path\to\your-key.json` |
| macOS / Linux | `export GOOGLE_APPLICATION_CREDENTIALS="/path/to/your-key.json"` |

> 🔒 Never put your key file inside the project folder or commit it to Git.

### 5. Train the model
```bash
python pipeline/training_pipeline.py
```

### 6. Start the web app
```bash
python application.py
```

Open **<http://127.0.0.1:8080>** in your browser. 🎉

---

## 🐳 Run it with Docker

The Docker image trains the model while it is being built, so the finished image is ready to serve predictions.
The Google Cloud key is passed as a **build secret**: it is available only during training and is **never stored in the image**.

```bash
# Build (replace the path with your own key file)
docker build --secret id=gcp_key,src=/path/to/your-key.json -t hotel-reservation-app .

# Run
docker run -p 8080:8080 hotel-reservation-app
```

Then open **<http://127.0.0.1:8080>**.

---

## 🔁 CI/CD with Jenkins

Every time the Jenkins pipeline runs, it does four things automatically:

| # | Stage | What happens |
|---|---|---|
| 1 | **Clone GitHub repo** | Pulls the latest code from the `main` branch |
| 2 | **Set up virtual environment** | Creates a venv and installs the project |
| 3 | **Build & push Docker image** | Builds the image (training the model inside it) and pushes it to Google Artifact Registry as `gcr.io/<project>/ml-project:latest` |
| 4 | **Deploy to Cloud Run** | Enables the Cloud Run API if needed and deploys the new image |

### Set up Jenkins (one time)

**1. Build and start the custom Jenkins image** — it includes the Docker CLI so Jenkins can build images:
```bash
cd custom_jenkins
docker build -t jenkins-dind .
docker run -d --name jenkins-dind --privileged \
  -p 8080:8080 -p 50000:50000 \
  -v //var/run/docker.sock:/var/run/docker.sock \
  -v jenkins_home:/var/jenkins_home \
  jenkins-dind
```
> On Windows Command Prompt, put the whole `docker run` command on one line.
> Port 8080 is also used by the Flask app — stop the app before starting Jenkins, or change one of the ports.

**2. Unlock Jenkins** — get the first-time password and open <http://localhost:8080>:
```bash
docker logs jenkins-dind
```

**3. Install Python and the Google Cloud CLI inside the Jenkins container:**
```bash
docker exec -u root -it jenkins-dind bash

# Python (for the virtual-environment stage)
apt-get update && apt-get install -y python3 python3-pip python3-venv
ln -sf /usr/bin/python3 /usr/bin/python

# Google Cloud CLI
curl -fsSL https://packages.cloud.google.com/apt/doc/apt-key.gpg -o /usr/share/keyrings/cloud.google.asc
echo "deb [signed-by=/usr/share/keyrings/cloud.google.asc] https://packages.cloud.google.com/apt cloud-sdk main" > /etc/apt/sources.list.d/google-cloud-sdk.list
apt-get update && apt-get install -y google-cloud-cli
gcloud --version
exit
```
```bash
docker restart jenkins-dind
```

**4. Add two credentials** in **Manage Jenkins → Credentials** (the IDs must match exactly):

| ID | Type | Value |
|---|---|---|
| `github-token` | Username with password | Your GitHub username + a personal access token |
| `gcp_key` | Secret file | Your Google Cloud service-account JSON key |

**5. Create a Pipeline job** pointing to this repository (Pipeline script from SCM → Git → branch `main`) and click **Build Now**.

---

## ☁️ Deployment on Google Cloud Run

The last Jenkins stage deploys the image with:

```bash
gcloud run deploy ml-project \
    --image=gcr.io/<project>/ml-project:latest \
    --platform=managed \
    --region=us-central1 \
    --allow-unauthenticated
```

- The app address is printed at the end of the Jenkins log as **Service URL**, and is also shown in the Google Cloud Console under **Cloud Run → ml-project**.
- Pushed images can be found under **Artifact Registry → gcr.io → ml-project**.
- `--allow-unauthenticated` makes the app public so anyone with the link can use it.

**The service account used by Jenkins needs permission to:** push to Artifact Registry, deploy to Cloud Run, and read the storage bucket.

---

## ⚙️ Configuration

You can change how the project behaves without touching the code:

| File | What you can change |
|---|---|
| [`config/config.yaml`](config/config.yaml) | GCS bucket name, file name, train/test ratio, categorical & numerical columns, skewness threshold, number of features to keep |
| [`config/model_params.py`](config/model_params.py) | LightGBM search ranges (`n_estimators`, `max_depth`, `learning_rate`, `num_leaves`, `boosting_type`) and tuning settings (`n_iter`, `cv`, `scoring`) |
| [`config/paths_config.py`](config/paths_config.py) | Where raw data, processed data and the model are saved |
| [`Jenkinsfile`](Jenkinsfile) | GCP project ID, image name, Cloud Run region |

---

## 🛠️ Troubleshooting

<details>
<summary><b>The web page shows "Internal Server Error" / <code>TemplateNotFound: index.html</code></b></summary>

Flask looks for a folder named `templates` by default, but this project uses `template`.
`application.py` must create the app with `Flask(__name__, template_folder="template")`.
</details>

<details>
<summary><b><code>ModuleNotFoundError: No module named 'imblearn'</code></b></summary>

Install the dependencies again with `pip install -e .`. The package is called `imbalanced-learn`, but it is imported as `imblearn`.
</details>

<details>
<summary><b><code>FileNotFoundError</code> when reading a CSV in the notebook</b></summary>

The notebook runs from the `notebook/` folder, so paths must go one level up:
`pd.read_csv(r"..\artifacts\raw\train.csv")`.
</details>

<details>
<summary><b><code>mlflow ui</code> shows no runs</b></summary>

Start `mlflow ui` from the **project root** (the folder containing `mlflow.db` and `mlruns/`), then open **Experiments → Default**.
</details>

<details>
<summary><b><code>DefaultCredentialsError: Your default credentials were not found</code></b></summary>

Set `GOOGLE_APPLICATION_CREDENTIALS` to the full path of your key file (see step 4 of [Run it on your computer](#-run-it-on-your-computer)).
In PowerShell use `$env:GOOGLE_APPLICATION_CREDENTIALS="..."` — `set` does not work there.
</details>

<details>
<summary><b>Docker says <code>500 Internal Server Error ... dockerDesktopLinuxEngine</code></b></summary>

The Docker Desktop engine is stuck. Quit Docker Desktop from the system tray (closing the window is not enough), run `wsl --shutdown`, then start Docker Desktop again and wait for "Engine running".
</details>

<details>
<summary><b>Building the Jenkins image fails with <code>Unable to locate package software-properties-common</code></b></summary>

The `jenkins/jenkins:lts` image is now based on Debian 13 (trixie), which removed `software-properties-common` and `apt-key`.
The [`custom_jenkins/dockerfile`](custom_jenkins/dockerfile) in this repo already uses the new keyring method.
</details>

<details>
<summary><b>Installing the Google Cloud CLI fails with <code>Missing key ... is not signed</code></b></summary>

Use the keyring commands from [Set up Jenkins](#set-up-jenkins-one-time), and install `google-cloud-cli` — the old package name `google-cloud-sdk` no longer exists.
</details>

<details>
<summary><b>Jenkins: <code>Could not find credentials entry with ID 'gcp_key'</code></b></summary>

The credential ID in Jenkins must match the Jenkinsfile exactly: `gcp_key` (underscore, not hyphen).
</details>

---

## 👤 Author

**Yokeswaran** — [@yokeswarans](https://github.com/yokeswarans)

If you found this project useful, consider giving it a ⭐ on GitHub!
