# Laptop Price Prediction - MLOps Pipeline

This project demonstrates a complete MLOps pipeline for laptop price prediction using MLflow, FastAPI, and CI/CD. It covers the full machine learning lifecycle from data processing to model deployment.

## 🏗️ Architecture

```
mlops_version/
├── data/                    # Data storage
├── models/                  # Trained model artifacts
├── mlruns/                  # MLflow experiment tracking
├── validation_reports/      # Model validation reports
├── validation_plots/        # Validation visualizations
├── tests/                   # Unit tests
├── .github/workflows/       # CI/CD pipeline
├── config.py               # Configuration settings
├── data_processing.py      # Data processing pipeline
├── model_training.py       # Model training with MLflow
├── model_validation.py     # Model validation and evaluation
├── fastapi_app.py          # FastAPI web service
├── train_pipeline.py       # Complete training pipeline
└── requirements.txt        # Dependencies
```

## 🚀 Features

### Step 2: Model Development
- **Data Processing**: Automated data cleaning and feature engineering
- **Model Training**: Multiple ML algorithms with hyperparameter tuning
- **Experiment Tracking**: MLflow integration for logging experiments
- **Data Validation**: Pandera schema validation

### Step 3: Validation
- **Model Evaluation**: Comprehensive metrics (R2, RMSE, MAE, MAPE)
- **Cross-Validation**: K-fold cross-validation
- **Validation Reports**: Automated report generation
- **Visualization**: Prediction vs actual plots

### Step 4: Packaging
- **Model Artifacts**: Serialized models and preprocessors
- **MLflow Registry**: Model versioning and metadata
- **Artifact Storage**: Organized model storage

### Step 5: Deployment
- **FastAPI Service**: RESTful API for predictions
- **Docker Support**: Containerized deployment
- **Health Checks**: API monitoring endpoints
- **Batch Processing**: Multiple prediction support

## 🛠️ Installation

1. **Clone the repository**
```bash
git clone <repository-url>
cd laptop_price/mlops_version
```

2. **Create virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Set up data**
```bash
# Copy data from parent directory or download from source
cp ../data/laptop_data_combined.csv data/
```

## 🏃‍♂️ Quick Start

### 1. Run Complete Training Pipeline
```bash
python train_pipeline.py
```

This will:
- Process and validate the data
- Train multiple ML models
- Perform hyperparameter tuning
- Validate model performance
- Save model artifacts
- Log everything to MLflow

### 2. Start the API Service
```bash
python fastapi_app.py
```

The API will be available at `http://localhost:8000`

### 3. Test the API
```bash
# Health check
curl http://localhost:8000/health

# Get model info
curl http://localhost:8000/model_info

# Make a prediction
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "Company": "Apple",
    "TypeName": "Ultrabook",
    "Inches": 13.3,
    "Ram": 8,
    "OpSys": "Mac",
    "Weight": 1.37,
    "Touchscreen": 0,
    "Ips": 1,
    "ppi": 226.0,
    "cpu_Brand": "Intel Core i5",
    "HDD": 0,
    "SSD": 128,
    "Gpu_Brand": "Intel"
  }'
```

## 📊 MLflow Integration

### View Experiments
```bash
# Start MLflow UI
mlflow ui

# Open browser to http://localhost:5000
```

### Key Features
- **Experiment Tracking**: All training runs logged
- **Model Registry**: Versioned model storage
- **Artifact Storage**: Model files and reports
- **Metrics Logging**: Training and validation metrics
- **Parameter Tracking**: Hyperparameters and configuration

## 🧪 Testing

### Run Tests
```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=. --cov-report=html

# Run specific test file
pytest tests/test_data_processing.py
```

### Test Coverage
- Data processing pipeline
- Model training functionality
- API endpoints
- Data validation

## 🔄 CI/CD Pipeline

The project includes a GitHub Actions workflow (`.github/workflows/ci_cd.yml`) that:

1. **Testing**: Runs unit tests, linting, and type checking
2. **Training**: Trains models on main branch pushes
3. **Validation**: Validates model performance
4. **Packaging**: Creates model artifacts
5. **Deployment**: Deploys to staging and production

### Workflow Triggers
- Push to `main` branch
- Pull requests to `main` branch
- Manual workflow dispatch

## 📈 Model Performance

The pipeline trains and evaluates multiple models:

- **Linear Regression**: Baseline model
- **Random Forest**: Ensemble method
- **Gradient Boosting**: Sequential learning
- **XGBoost**: Optimized gradient boosting
- **SVR**: Support Vector Regression
- **K-Nearest Neighbors**: Instance-based learning

### Expected Performance
- **R2 Score**: 0.85+ (85%+ accuracy)
- **RMSE**: < 0.3 (log scale)
- **MAPE**: < 25% (mean absolute percentage error)

## 🔧 Configuration

Edit `config.py` to customize:

- Data paths
- Model parameters
- API settings
- MLflow configuration

## 📝 API Documentation

Once the API is running, visit:
- **Swagger UI**: `http://localhost:8000/docs`
- **ReDoc**: `http://localhost:8000/redoc`

### API Endpoints

- `GET /` - API information
- `GET /health` - Health check
- `GET /model_info` - Model information
- `POST /predict` - Single prediction
- `POST /batch_predict` - Batch predictions

## 🚀 Deployment

### Docker Deployment
```bash
# Build image
docker build -t laptop-price-api .

# Run container
docker run -p 8000:8000 laptop-price-api
```

### Production Considerations
- Use environment variables for configuration
- Implement proper logging and monitoring
- Set up load balancing for high availability
- Configure auto-scaling based on demand
- Implement model monitoring and drift detection

## 🔍 Monitoring and Observability

- **MLflow**: Experiment tracking and model registry
- **FastAPI**: Built-in API documentation and health checks
- **Logging**: Structured logging throughout the pipeline
- **Metrics**: Performance metrics and validation reports

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Run the test suite
6. Submit a pull request

## 📄 License

This project is licensed under the MIT License.

## 🎯 Interview Positioning

This MLOps pipeline demonstrates:

- **Model Development**: Complete ML workflow with proper data handling
- **Validation**: Comprehensive model evaluation and testing
- **Packaging**: Proper model serialization and artifact management
- **Deployment**: Production-ready API service
- **CI/CD**: Automated testing, training, and deployment pipeline

The same structure can be extended to cloud platforms such as:
- **Azure ML**: For model training and deployment
- **Google Cloud AI Platform**: For MLOps orchestration
- **AWS SageMaker**: For end-to-end ML pipeline
- **Kubernetes**: For container orchestration and scaling
