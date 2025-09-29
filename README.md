# 🚀 Laptop Price Prediction - MLOps Pipeline

A comprehensive **Machine Learning Operations (MLOps)** project that demonstrates end-to-end model development, validation, packaging, and deployment for laptop price prediction. This project showcases modern MLOps practices including containerization, API development, experiment tracking, and cloud deployment readiness.

## 📊 Dataset

The project uses the **Laptop Price Prediction** dataset from Kaggle:
- **Source**: [https://www.kaggle.com/datasets/arnabchaki/laptop-price-prediction](https://www.kaggle.com/datasets/arnabchaki/laptop-price-prediction)
- **Features**: 13 laptop specifications including brand, RAM, storage, display, etc.
- **Target**: Price prediction in USD
- **Size**: ~1,300 laptop records

## 🏗️ Project Structure

```
laptop_price/
├── 📁 mlops_version/                 # MLOps pipeline
│   ├── 📁 data/                      # Source data files
│   │   └── laptop_data_combined.csv  # Combined dataset
│   ├── 📁 models/                    # Trained models (.joblib)
│   ├── 📁 tests/                     # Unit tests
│   ├── 📁 mlruns/                    # MLflow experiments
│   ├── config.py                     # Configuration settings
│   ├── data_processing.py            # Data preprocessing pipeline
│   ├── model_training.py             # Model training with MLflow
│   ├── model_validation.py           # Model evaluation
│   ├── fastapi_app.py                # REST API service
│   ├── train_pipeline.py             # End-to-end training pipeline
│   ├── test_api.py                   # API testing script
│   ├── Dockerfile                    # Container configuration
│   ├── docker-compose.yml            # Multi-service orchestration
│   └── requirements.txt              # Python dependencies
├── 📁 test_scripts/                  # Quick testing & learning
│   ├── laptop_price_prediction.py    # Complete ML pipeline
│   ├── inference.py                  # Model inference interface
│   ├── model.pkl                     # Trained model (generated)
│   ├── ct.pkl                        # Preprocessor (generated)
│   ├── df.pkl                        # Processed data (generated)
│   └── data_splits.pkl               # Data splits (generated)
├── requirements.txt                  # Root dependencies
└── README.md                         # This file
```

## 🎯 MLOps Features

### **1. Model Development**
- **Data Preprocessing**: Automated cleaning and feature engineering
- **Feature Engineering**: PPI calculation, memory type indicators, brand categorization
- **Multiple Algorithms**: Linear Regression, Random Forest, XGBoost, SVM, Gradient Boosting
- **Hyperparameter Tuning**: Automated optimization using RandomizedSearchCV

### **2. Model Validation**
- **Cross-validation**: 5-fold cross-validation for robust evaluation
- **Performance Metrics**: R² Score, RMSE, MAE
- **Data Splitting**: 60/20/20 train/validation/test split
- **Validation Reports**: Comprehensive performance analysis

### **3. Model Packaging**
- **MLflow Integration**: Experiment tracking and model registry
- **Model Versioning**: Automatic versioning of trained models
- **Artifact Storage**: Model artifacts, metrics, and parameters
- **Reproducibility**: Complete experiment tracking

### **4. Model Deployment**
- **FastAPI Service**: RESTful API for real-time predictions
- **Docker Containerization**: Production-ready containers
- **Health Monitoring**: Built-in health checks and monitoring
- **Batch Processing**: Support for single and batch predictions

## 🐳 Docker & Containerization

### **Docker Services**
- **FastAPI API**: Containerized prediction service (Port 8000)
- **MLflow UI**: Experiment tracking interface (Port 5000)
- **Volume Mounting**: Persistent data and model storage
- **Health Checks**: Automatic service monitoring

### **Quick Start with Docker**
```bash
# Clone the repository
git clone <repository-url>
cd laptop_price

# Start all services
cd mlops_version
docker-compose up --build

# Access services
# API: http://localhost:8000
# MLflow UI: http://localhost:5000
```

## 🚀 FastAPI REST API

### **Endpoints**
- `GET /` - API information
- `GET /health` - Health check
- `GET /model_info` - Model details
- `POST /predict` - Single prediction
- `POST /batch_predict` - Batch predictions

### **API Usage**
```bash
# Test the API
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
    "ppi": 226.98,
    "cpu_Brand": "Intel",
    "HDD": 0,
    "SSD": 128,
    "Gpu_Brand": "Intel"
  }'
```

### **Interactive API Documentation**
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

## 📈 Model Performance

### **Best Model: XGBoost Regressor**
- **R² Score**: 0.89
- **RMSE**: 0.22
- **Response Time**: ~2 seconds per prediction
- **Confidence**: High for realistic price ranges

### **Feature Importance**
1. **RAM** - Most important factor
2. **SSD Storage** - Significant impact on price
3. **Company Brand** - Brand premium effect
4. **Display Features** - Touchscreen, IPS, PPI
5. **CPU Brand** - Performance tier indicator

## 🚀 Quick Start

### **Option 1: MLOps Pipeline (Full Production)**
```bash
# Clone and setup
git clone <repository-url>
cd laptop_price
python -m venv .venv
.venv\Scripts\activate  # Windows
pip install -r mlops_version\requirements.txt

# Run MLOps pipeline
cd mlops_version
python train_pipeline.py
python fastapi_app.py

# Access API: http://localhost:8000
```

### **Option 2: Test Scripts (Quick Testing & Learning)**
```bash
# Clone and setup
git clone <repository-url>
cd laptop_price/test_scripts

# Run training (generates model files)
python laptop_price_prediction.py

# Test inference (uses generated models)
python inference.py
```

**Perfect for:**
- 🎓 **Learning** the ML pipeline step-by-step
- 🧪 **Quick testing** without MLOps complexity
- 🔍 **Understanding** data processing and model training
- 📊 **Exploring** the dataset and features

## 🛠️ Installation & Setup

### **Prerequisites**
- Python 3.9+
- Docker & Docker Compose
- Git

### **Local Development**

#### **Option 1: MLOps Pipeline (Recommended)**
```bash
# 1. Clone repository
git clone <repository-url>
cd laptop_price

# 2. Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# or
.venv\Scripts\activate     # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run MLOps training pipeline
cd mlops_version
python train_pipeline.py

# 5. Start API service
python fastapi_app.py
```

#### **Option 2: Test Scripts (Standalone)**
```bash
# 1. Navigate to test scripts
cd test_scripts

# 2. Run training script
python laptop_price_prediction.py

# 3. Test inference
python inference.py
```

### **Docker Deployment**
```bash
# Build and run with Docker Compose
cd mlops_version
docker-compose up --build

# Run individual containers
docker build -t laptop-price-api .
docker run -p 8000:8000 laptop-price-api
```

## 🧪 Testing

### **API Testing**
```bash
# Run comprehensive API tests
cd mlops_version
python test_api.py
```

### **Unit Tests**
```bash
# Run unit tests
cd mlops_version
python -m pytest tests/
```

### **Test Scripts Verification**
```bash
# Test the reorganized structure
cd test_scripts
python -c "
from laptop_price_prediction import LaptopPricePredictor
from inference import LaptopPriceInference
print('✅ All imports working correctly!')
"
```

## ☁️ Cloud Deployment

### **Azure Deployment Ready**
This project is designed for easy deployment on Azure platforms:

#### **Azure Container Instances (ACI)**
```bash
# Deploy to Azure Container Instances
az container create \
  --resource-group myResourceGroup \
  --name laptop-price-api \
  --image <your-registry>/laptop-price-api:latest \
  --ports 8000 \
  --environment-variables MLFLOW_TRACKING_URI=sqlite:///mlflow.db
```

#### **Azure Kubernetes Service (AKS)**
```yaml
# kubernetes-deployment.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: laptop-price-api
spec:
  replicas: 3
  selector:
    matchLabels:
      app: laptop-price-api
  template:
    metadata:
      labels:
        app: laptop-price-api
    spec:
      containers:
      - name: api
        image: <your-registry>/laptop-price-api:latest
        ports:
        - containerPort: 8000
        env:
        - name: MLFLOW_TRACKING_URI
          value: "sqlite:///mlflow.db"
```

#### **Azure DevOps CI/CD Pipeline**
```yaml
# azure-pipelines.yml
trigger:
- main

pool:
  vmImage: 'ubuntu-latest'

stages:
- stage: Build
  jobs:
  - job: BuildAndTest
    steps:
    - task: Docker@2
      inputs:
        command: 'build'
        dockerfile: 'mlops_version/Dockerfile'
        tags: '$(Build.BuildId)'
    
    - task: Docker@2
      inputs:
        command: 'push'
        tags: '$(Build.BuildId)'

- stage: Deploy
  jobs:
  - deployment: DeployToAzure
    environment: 'production'
    strategy:
      runOnce:
        deploy:
          steps:
          - task: AzureContainerInstances@0
            inputs:
              azureSubscription: '$(azureServiceConnection)'
              resourceGroupName: '$(resourceGroupName)'
              location: '$(location)'
              imageName: '$(Build.BuildId)'
```

### **GitHub Actions CI/CD**
```yaml
# .github/workflows/deploy.yml
name: Deploy to Azure
on:
  push:
    branches: [main]

jobs:
  deploy:
    runs-on: ubuntu-latest
    steps:
    - uses: actions/checkout@v2
    
    - name: Build Docker image
      run: docker build -t laptop-price-api ./mlops_version
    
    - name: Deploy to Azure
      uses: azure/container-instances-deploy@v1
      with:
        resource-group: ${{ secrets.AZURE_RG }}
        dns-name-label: laptop-price-api
        image: laptop-price-api:latest
        name: laptop-price-api
        ports: 8000
```

## 📋 Requirements

### **Python Dependencies**
All dependencies are specified in `requirements.txt`:
- **Core ML**: scikit-learn, xgboost, pandas, numpy
- **API**: fastapi, uvicorn, pydantic
- **MLOps**: mlflow, docker
- **Testing**: pytest, requests
- **Visualization**: matplotlib, seaborn

### **System Requirements**
- **Python**: 3.9+
- **Memory**: 4GB+ RAM
- **Storage**: 2GB+ free space
- **Docker**: 20.10+ (for containerization)

## 🔧 Configuration

### **Environment Variables**
```bash
# MLflow Configuration
MLFLOW_TRACKING_URI=sqlite:///mlflow.db
MLFLOW_DEFAULT_ARTIFACT_ROOT=./mlruns

# API Configuration
PYTHONPATH=/app
```

### **Model Configuration**
- **Target Variable**: Log-transformed price
- **Feature Scaling**: StandardScaler
- **Categorical Encoding**: OrdinalEncoder
- **Validation Split**: 60/20/20

## 📊 Data Features

| Feature | Type | Description |
|---------|------|-------------|
| Company | Categorical | Laptop manufacturer |
| TypeName | Categorical | Laptop type (Ultrabook, Gaming, etc.) |
| Inches | Numerical | Screen size in inches |
| Ram | Numerical | RAM in GB |
| OpSys | Categorical | Operating System |
| Weight | Numerical | Weight in kg |
| Touchscreen | Binary | Touchscreen capability (0/1) |
| Ips | Binary | IPS display (0/1) |
| ppi | Numerical | Pixels per inch |
| cpu_Brand | Categorical | CPU brand and type |
| HDD | Numerical | HDD storage in GB |
| SSD | Numerical | SSD storage in GB |
| Gpu_Brand | Categorical | Graphics card brand |

## 📁 Data Organization

### **Clean Repository Structure**
The project follows a clean data organization pattern:

- **`mlops_version/data/`**: Single source of truth for raw data
- **`test_scripts/`**: Contains all generated model files (`.pkl`) and test scripts
- **No Data Duplication**: Data is stored once and referenced by all components

### **File Locations**
- **Source Data**: `mlops_version/data/laptop_data_combined.csv`
- **Generated Models**: `test_scripts/*.pkl` (model.pkl, ct.pkl, df.pkl, data_splits.pkl)
- **MLflow Models**: `mlops_version/models/*.joblib` (production models)
- **Test Scripts**: `test_scripts/laptop_price_prediction.py`, `test_scripts/inference.py`

## 🧪 Test Scripts Folder

### **What's in `test_scripts/`?**
The `test_scripts/` folder contains everything needed for **quick testing and learning**:

#### **📄 Scripts:**
- **`laptop_price_prediction.py`** - Complete ML pipeline (training, validation, saving)
- **`inference.py`** - Clean inference interface for predictions

#### **📦 Generated Files (after running training):**
- **`model.pkl`** - Trained model (XGBoost with hyperparameter tuning)
- **`ct.pkl`** - Column transformer (preprocessing pipeline)
- **`df.pkl`** - Processed dataset (for reference)
- **`data_splits.pkl`** - Train/validation/test splits

### **🎯 When to Use Test Scripts:**
- **First-time users** - Learn the ML pipeline step-by-step
- **Quick experiments** - Test without MLOps complexity
- **Educational purposes** - Understand data processing and model training
- **Rapid prototyping** - Fast iteration and testing
- **Before MLOps** - Validate your approach before full pipeline

### **🚀 Test Scripts Workflow:**
```bash
# 1. Navigate to test scripts
cd test_scripts

# 2. Run complete training pipeline
python laptop_price_prediction.py
# This will:
#   - Load data from ../mlops_version/data/
#   - Clean and preprocess data
#   - Train multiple models
#   - Perform hyperparameter tuning
#   - Save models as .pkl files
#   - Generate validation reports

# 3. Test inference
python inference.py
# This will:
#   - Load the trained models
#   - Make sample predictions
#   - Show model performance metrics
```

### **📊 What You'll See:**
- **Data Analysis**: EDA plots and statistics
- **Model Comparison**: Performance of different algorithms
- **Hyperparameter Tuning**: Optimized model parameters
- **Validation Results**: R² score, RMSE, feature importance
- **Sample Predictions**: Real laptop price predictions

## 🎯 Use Cases

- **E-commerce**: Price estimation for online laptop sales
- **Market Research**: Understanding laptop pricing factors
- **Retail**: Inventory pricing and valuation
- **Consumer**: Price comparison and budget planning
- **Education**: MLOps learning and demonstration

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **Dataset**: [Kaggle Laptop Price Prediction](https://www.kaggle.com/datasets/arnabchaki/laptop-price-prediction)
- **MLOps Tools**: MLflow, FastAPI, Docker
- **Cloud Platforms**: Azure, AWS, GCP ready

---

**🚀 Ready for production deployment with modern MLOps practices!**

