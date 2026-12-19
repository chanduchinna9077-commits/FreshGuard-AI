# FreshGuard AI

### ML-Powered Food Freshness Prediction & Inventory Risk Intelligence

<p align="center">
  An end-to-end machine learning platform for predicting the remaining shelf life of perishable food, classifying spoilage risk, identifying unusual storage conditions, and supporting informed inventory prioritisation.
</p>

---

## 1. Problem Statement

Perishable food products such as fruits and vegetables are highly sensitive to storage duration and environmental conditions. Their freshness can deteriorate when temperature and humidity conditions are unsuitable, even when their printed expiry dates have not yet been reached.

Food distributors, retailers and inventory operators often rely on traditional inventory systems that primarily track product quantities and expiry dates. These systems do not necessarily account for how storage conditions influence the remaining usable shelf life of individual products.

This creates several challenges:

- **Uncertain remaining shelf life:** An expiry date alone does not provide an estimate based on recorded storage conditions.
- **Limited spoilage-risk visibility:** Inventory operators may not have a systematic way to classify products according to predicted spoilage risk.
- **Unnoticed environmental irregularities:** Unusual temperature or humidity measurements may indicate storage conditions that deserve investigation.
- **Inefficient inventory prioritisation:** Without freshness-related insights, deciding which products should receive attention first can be difficult.
- **Limited decision support:** Traditional inventory records do not necessarily connect product measurements, prediction results and subsequent inventory review.

These challenges can contribute to avoidable food waste, operational inefficiencies and financial losses.

## 2. Our Solution — FreshGuard AI

FreshGuard AI is an end-to-end machine learning platform designed to transform recorded product and storage measurements into freshness estimates, spoilage-risk classifications and environmental anomaly insights.

Instead of relying exclusively on expiry dates, the platform processes product characteristics and recorded storage conditions through trained machine learning models.

The system provides five core capabilities:

1. **Remaining shelf-life prediction:** Estimates how many days of shelf life may remain for a product.
2. **Spoilage-risk classification:** Classifies products into Low, Medium and High spoilage-risk categories.
3. **Environmental anomaly detection:** Identifies unusual environmental conditions from submitted product measurements.
4. **Prediction visibility:** Presents prediction outputs through dashboards and persistent prediction history.
5. **Inventory decision support:** Organises inventory information and provides a human-review workflow for inventory prioritisation and anomaly investigation.

The objective is not to replace food-safety inspections or human judgement. It is to provide additional data-driven information that supports more informed operational decisions.

## 3. What We Have Built

FreshGuard AI is implemented as a multi-component machine learning application, covering the data preparation process, model development, API integration, application interface, persistence, monitoring and containerisation.

### 3.1 Machine Learning Pipeline

The machine learning pipeline includes:

- Synthetic dataset generation for perishable food storage scenarios.
- Data exploration and preprocessing.
- Feature engineering.
- Separate preparation of regression, classification and anomaly-detection datasets.
- Training and evaluation of multiple candidate models.
- Model selection and artifact persistence.
- Model and preprocessing resource management.

The generated dataset contains 10,000 records across five product categories:

- Apple
- Banana
- Tomato
- Spinach
- Strawberry

The dataset includes product information, shelf-life information and storage-environment measurements.

### 3.2 Remaining Shelf-Life Prediction

The regression component estimates the remaining shelf life of a product in days.

It processes engineered product and storage-condition features and produces a numerical prediction.

The model development process evaluates multiple regression algorithms, including:

- Linear Regression
- Random Forest Regressor
- Gradient Boosting Regressor

The selected regression model is the Random Forest model based on the evaluation performed on the synthetic test dataset.

### 3.3 Spoilage-Risk Classification

The classification component assigns a spoilage-risk category to a product.

The available output categories are:

- Low
- Medium
- High

Candidate algorithms evaluated include:

- Logistic Regression
- Random Forest Classifier
- Gradient Boosting Classifier

This output provides a simplified risk category that can be reviewed alongside the predicted remaining shelf life.

### 3.4 Environmental Anomaly Detection

The anomaly-detection component identifies unusual environmental patterns in submitted product measurements.

The project evaluates conditions represented by the synthetic dataset, including:

- Temperature spikes.
- Prolonged temperature excursions.
- Humidity excursions.
- Cold-chain interruptions.
- Combined environmental anomalies.

The selected anomaly model produces an anomaly prediction and associated model probability.

An anomaly prediction is an indication for further investigation, not an automatic confirmation of unsafe food or a guaranteed measure of severity.

### 3.5 Feature Engineering

Feature engineering transforms the original product and storage measurements into model-ready features.

Examples include:

- Optimal temperature and humidity references.
- Temperature deviation.
- Temperature range.
- Temperature variability.
- Humidity deviation.
- Total transportation duration.
- Storage-condition score.
- Temperature excursion indicators.
- Environmental variability indicators.

The engineered feature set is used consistently by the preprocessing and prediction pipeline.

Target-derived features are excluded from model inputs where necessary to prevent target leakage.

## 4. End-to-End System Architecture

FreshGuard AI follows a layered architecture in which the frontend, backend API, machine learning components and persistence layer have separate responsibilities.

### 4.1 Architecture Diagram

```mermaid
flowchart TD
    A["User"] --> B["Next.js Frontend"]
    B --> C["Application Server / API Proxy"]
    C --> D["FastAPI Backend"]

    D --> E["Input Validation"]
    E --> F["Feature Engineering"]
    F --> G["Preprocessing Pipelines"]

    G --> H["Shelf-Life Regression Model"]
    G --> I["Spoilage-Risk Classification Model"]
    G --> J["Environmental Anomaly Model"]

    H --> K["Prediction Results"]
    I --> K
    J --> K

    K --> L["Prediction Response"]
    K --> M["SQLite Persistence"]

    M --> N["Prediction History"]
    M --> O["Inventory Management"]
    M --> P["Anomaly Review State"]

    N --> B
    O --> B
    P --> B

    D --> Q["Health and Readiness Monitoring"]
```

### 4.2 Architecture Components

| Component | Responsibility |
|---|---|
| Frontend | Collects user input and displays prediction, inventory and monitoring information. |
| Application server | Handles frontend-to-backend communication and keeps API credentials server-side. |
| FastAPI backend | Exposes prediction, batch, history, inventory and monitoring endpoints. |
| Input validation | Checks submitted values and validates the prediction request. |
| Feature engineering | Transforms raw measurements into the required model features. |
| Preprocessing pipelines | Applies the fitted transformations used during model development. |
| Regression model | Estimates remaining shelf life. |
| Classification model | Predicts spoilage-risk categories. |
| Anomaly model | Identifies unusual environmental conditions. |
| SQLite database | Persists prediction history, inventory records and review information. |
| Monitoring endpoints | Expose API health, readiness and operational metrics. |
| Docker | Packages and runs the backend in a containerised environment. |

## 5. How the System Works

The application follows an end-to-end prediction workflow.

### Step 1 — User Input

The user enters product information and recorded storage measurements through the Prediction Workspace.

Inputs include product type, initial shelf life, storage duration, temperature measurements, humidity measurements and relevant excursion information.

### Step 2 — Request Validation

The frontend submits the request to the backend through the application API layer.

The FastAPI service validates the incoming request and checks that the required input fields are available and valid.

### Step 3 — Feature Engineering

The validated raw measurements are transformed into the engineered features required by the machine learning pipeline.

The feature-building process ensures that inference uses the expected model input structure.

### Step 4 — Preprocessing

The fitted preprocessing pipeline applies the transformations required by the selected models.

### Step 5 — Model Inference

The processed input is passed to the corresponding machine learning components:

- Regression estimates remaining shelf life.
- Classification predicts spoilage risk.
- Anomaly detection identifies unusual environmental conditions.

### Step 6 — Prediction Response

The backend combines the model outputs into a structured response and returns the prediction results to the frontend.

### Step 7 — Persistence and Review

Successful single predictions are saved to the persistent history database.

Available inventory and anomaly-review workflows use persisted records and their associated review information.

Users can subsequently inspect predictions, search records and manage relevant review states.

### Step 8 — Analytics and Monitoring

The frontend presents the latest prediction information through the Analytics Overview and provides dedicated pages for prediction history, inventory management, anomaly monitoring and system health.

## 6. Application Features

### 6.1 Analytics Overview

Provides a centralised view of the latest successful prediction run.

The dashboard includes:

- Records analysed.
- Average remaining shelf life.
- High spoilage-risk information.
- Environmental anomaly information.
- Spoilage-risk distribution.
- Shelf-life comparison by product.
- Anomaly-monitoring information.
- Inventory-priority information.

Analytics are based on available prediction results rather than fabricated operational records.

### 6.2 Prediction Workspace

Supports individual product freshness predictions.

Users can:

- Select a product type.
- Enter initial shelf life.
- Provide storage duration.
- Enter temperature measurements and excursion information.
- Enter humidity measurements.
- Submit the recorded measurements for prediction.
- Review the resulting shelf-life estimate, risk classification and anomaly output.

### 6.3 Batch Predictions

Supports CSV-based prediction workflows for multiple product records.

Capabilities include:

- Downloadable CSV template.
- CSV file upload.
- Input validation.
- Row-level validation and issue review.
- Batch prediction for valid records.
- Prediction-result export.

The batch workflow supports CSV files up to 2 MB and a maximum of 1,000 rows.

Batch predictions are processed in memory and are not automatically treated as persistent individual prediction-history records.

### 6.4 Prediction History

Provides access to successfully saved prediction records.

Users can:

- Review single and batch prediction records where available.
- Filter by product.
- Filter by spoilage-risk category.
- Filter by prediction type.
- Search saved records.
- Filter using date ranges.
- Review historical prediction information.

History is stored in the backend SQLite database.

### 6.5 Inventory Management

Provides database-backed inventory record management.

Capabilities include:

- Inventory record creation.
- Inventory search by batch ID, supplier or location.
- Product filtering.
- Status filtering.
- Inventory record management.
- Status transitions.
- Linked prediction information where available.
- Audit-history support.

Inventory recommendations are intended for human review. The application does not automatically make food-disposal decisions.

### 6.6 Anomaly Monitoring

Provides visibility into anomaly predictions and their human investigation workflow.

The page includes:

- Recorded anomaly detections.
- Average model probability.
- Highest recorded probability.
- New detections awaiting review.
- Detection timeline.
- Search and filtering.
- Human investigation queue.

The review workflow supports the following statuses:

| Status | Meaning |
|---|---|
| New | Detection awaiting investigation. |
| Investigating | Detection currently under review. |
| Confirmed | The reviewer has confirmed the recorded issue. |
| False Positive | The reviewer has classified the detection as a false positive. |
| Resolved | The investigation has been marked as resolved. |

Model predictions and human investigation decisions are maintained as separate concepts.

### 6.7 System Health

Provides visibility into backend availability and prediction-resource readiness.

The existing health interface includes:

- API health status.
- Environment information.
- Configured anomaly threshold.
- Regression model availability.
- Classification model availability.
- Anomaly model availability.
- Preprocessing pipeline readiness.

The backend also provides health, liveness, readiness and metrics endpoints.

## 7. Technology Stack

### Machine Learning and Data Processing

| Technology | Purpose |
|---|---|
| Python | Core programming language for data processing, modelling and backend development. |
| NumPy | Numerical operations. |
| Pandas | Dataset processing and analysis. |
| Scikit-learn | Model training, preprocessing and evaluation. |
| Joblib | Model and preprocessing artifact persistence. |

### Backend

| Technology | Purpose |
|---|---|
| FastAPI | REST API and model-inference service. |
| Uvicorn | ASGI application server. |
| SQLite | Persistent prediction, inventory and review data storage. |
| Python validation components | Input validation and request handling. |

### Frontend

| Technology | Purpose |
|---|---|
| Next.js | Frontend application framework. |
| React | User-interface components. |
| TypeScript | Typed application development. |
| Tailwind CSS | Styling and responsive interface implementation. |

### Infrastructure and Engineering

| Technology | Purpose |
|---|---|
| Docker | Backend containerisation. |
| Docker Compose | Local multi-service runtime configuration. |
| Git | Version control. |
| GitHub | Source-code repository and collaboration. |
| GitHub Actions | CI/CD automation implementation. |
| Automated testing tools | Backend and frontend quality validation. |

## 8. Model Evaluation

The models were evaluated using a held-out test split from the generated synthetic dataset.

The dataset was split into:

- Training records: 8,000.
- Testing records: 2,000.

### 8.1 Regression Evaluation

The selected Random Forest regression model achieved the following results on the synthetic test dataset:

| Metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | 0.1687 days |
| Root Mean Squared Error (RMSE) | 0.3888 days |
| R² Score | 0.9958 |

### 8.2 Classification Evaluation

The classification experiments evaluated Logistic Regression, Random Forest and Gradient Boosting models.

The Gradient Boosting model achieved an accuracy of 0.9565 on the synthetic test dataset.

### 8.3 Anomaly Detection Evaluation

The anomaly-detection experiments evaluated tree-based anomaly classification approaches.

The selected Extra Trees model achieved strong evaluation results on the synthetic dataset.

These metrics reflect the generated dataset and its underlying patterns. They must not be interpreted as independently validated real-world food-spoilage detection or food-safety performance.

## 9. Data Management and Persistence

FreshGuard AI uses SQLite for backend persistence.

The database supports:

- Prediction history.
- Inventory records.
- Inventory status information.
- Audit-history information.
- Anomaly investigation and review state.

Database schema migrations support the evolution of the persistence layer.

Docker Compose uses a named volume for backend database storage so that persistent data can survive container restarts.

The batch prediction workflow is processed in memory, while the persistent history and inventory workflows use the backend database.

## 10. API and Backend Capabilities

The FastAPI backend provides application and operational endpoints.

The implemented endpoint groups include:

| Endpoint | Purpose |
|---|---|
| `/` | Root application information. |
| `/health` | Health information. |
| `/health/live` | Liveness check. |
| `/health/ready` | Readiness check. |
| `/metrics` | Application metrics. |
| `/predict` | Individual product prediction. |
| `/predict/batch` | Batch prediction. |

Additional backend route groups support prediction history, inventory operations and anomaly-monitoring workflows.

API access is protected through server-side credential handling, request validation and configured rate limiting.

## 11. Security and Reliability

The backend implementation includes several application and runtime safeguards:

- API-key authentication.
- Server-side API credential handling.
- Request validation.
- Structured error responses.
- Request identifiers.
- Configurable rate limiting.
- Structured application logging.
- Health and readiness checks.
- Model-resource availability checks.
- Persistent SQLite storage.
- Container execution with a non-root user.
- Restricted container capabilities.
- Read-only container root filesystem.
- No-new-privileges runtime configuration.

These measures are intended to improve application reliability and reduce unnecessary exposure of backend resources.

## 12. Testing and Validation

The project includes automated backend and frontend tests.

The recorded test results include:

| Test area | Result |
|---|---:|
| Backend automated test suite | 95 passed |
| Frontend automated test suite | 68 passed |

Additional validation covered database migrations, persistence, model-artifact integrity, API behaviour and frontend build checks.

The results represent the completed test runs and are not a claim of independent security certification or production-scale load testing.

## 13. Deployment and Execution

FreshGuard AI includes a Docker-based backend runtime configuration.

The backend can be run locally using Docker Compose, while the frontend can be started using the Next.js development environment.

The project has not been publicly deployed to a cloud hosting environment.

### Backend — Local Docker Runtime

```bash
docker compose up -d --build
```

Check running containers:

```bash
docker compose ps
```

View backend logs:

```bash
docker compose logs -f api
```

### Frontend — Local Development

From the frontend directory:

```bash
npm install
npm run dev
```

The frontend development server is available at:

```text
http://localhost:3000
```

The backend host port and API credentials must be configured according to the project's local environment configuration. Do not commit secret API keys to the repository.

## 14. Project Status

FreshGuard AI has progressed through its main machine-learning, backend and application implementation phases.

| Area | Status |
|---|---|
| Synthetic dataset generation | Completed |
| Feature engineering | Completed |
| Data preprocessing | Completed |
| Model training and evaluation | Completed |
| Model-service integration | Completed |
| Model and data version management | Completed |
| Observability implementation | Completed |
| Docker backend implementation | Completed |
| CI/CD automation | In implementation |
| Public cloud deployment | Not performed |

The project focuses on an end-to-end local application and its machine-learning workflow. Public cloud deployment is not part of the current implementation.

## 15. Future Scope

Potential future improvements include:

- Validation using real-world food storage datasets.
- Evaluation across additional product categories.
- Integration with authorised real-time sensor sources.
- More extensive model monitoring and drift evaluation.
- Improved prediction explainability.
- Expanded inventory analytics.
- Further CI/CD automation.
- Controlled deployment to a suitable production environment.

These are potential extensions and should not be interpreted as currently implemented features.

## 16. Limitations and Disclaimer

FreshGuard AI is an experimental machine-learning decision-support project.

- Models were developed and evaluated using synthetic data.
- Predicted shelf life is an estimate, not a guaranteed expiry date.
- Spoilage-risk classifications are model predictions.
- Anomaly probabilities are model outputs and are not guaranteed severity measurements.
- Predictions are not food-safety certification.
- The application does not replace validated food-safety inspections, laboratory testing or professional judgement.
- Inventory recommendations require human review.
- The application does not automatically dispose of food products.
- Real-world performance must be established through suitable independent validation before operational food-safety use.

## 17. Repository

**GitHub:** [FreshGuard AI Repository](https://github.com/chanduchinna9077-commits/FreshGuard-AI)

---

## Conclusion

FreshGuard AI demonstrates how machine learning, backend engineering, data persistence and application development can be combined to address challenges in perishable-food inventory management.

By connecting remaining shelf-life estimation, spoilage-risk classification, environmental anomaly detection, prediction history and inventory review workflows, the platform provides a structured foundation for data-driven freshness intelligence.

**FreshGuard AI — Turning food storage measurements into freshness intelligence.**
