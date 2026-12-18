# Machine Learning

A hands-on collection of Jupyter notebooks covering the core **supervised** and **unsupervised** machine learning algorithms, implemented with Python and scikit-learn. Each notebook walks through loading data, preprocessing, training a model, and evaluating the results, so the repository doubles as a practical study guide and a reference for applying each algorithm.

## Contents

### Supervised Learning

| Algorithm | Notebook | Task | Dataset |
|---|---|---|---|
| Linear Regression | [`Linear Regression.ipynb`](Supervised%20Machine%20Learning/Linear%20Regression/Linear%20Regression.ipynb) | Regression | Medical insurance costs |
| Lasso, Ridge & ElasticNet | [`Lasso Regression.ipynb`](Supervised%20Machine%20Learning/Lasso%20Regression/Lasso%20Regression.ipynb) | Regularized regression with cross-validation | Medical insurance costs |
| Logistic Regression | [`Logistic Regression.ipynb`](Supervised%20Machine%20Learning/Logisitc%20Regression/Logistic%20Regression.ipynb) | Binary classification | Heart disease |
| Naive Bayes | [`Naive Bayes.ipynb`](Supervised%20Machine%20Learning/Naive%20Bayes/Naive%20Bayes.ipynb) | Classification (GaussianNB) | Heart disease |
| K-Nearest Neighbors | [`KNN.ipynb`](Supervised%20Machine%20Learning/KNN/KNN.ipynb) | Classification with pipelines and GridSearchCV | Heart disease |
| Model comparison (KNN, Naive Bayes, Logistic Regression) | [`Assignment3.ipynb`](Supervised%20Machine%20Learning/KNN/Assignment%203/Assignment3.ipynb) | Multi-class classification | Iris |
| Decision Tree Classifier | [`Decision Tree Classifier.ipynb`](Supervised%20Machine%20Learning/Decision%20Tree/Decision%20Tree%20Classifier.ipynb) | Classification with pre-pruning, post-pruning and both combined | Titanic |
| Decision Tree Regressor | [`Decision Tree Regression.ipynb`](Supervised%20Machine%20Learning/Decision%20Tree/Decision%20Tree%20Regression.ipynb) | Regression and tree visualization | Diabetes (scikit-learn) |
| Support Vector Machine | [`SVM Classification.ipynb`](Supervised%20Machine%20Learning/SVM/SVM%20Classification.ipynb) | Classification (SVC) | Iris |
| Support Vector Regression | [`SVM Regression.ipynb`](Supervised%20Machine%20Learning/SVM/SVM%20Regression.ipynb) | Regression (SVR, LinearSVR) with GridSearchCV tuning | Diabetes (scikit-learn) |
| Bagging & Random Forest | [`Random Forest.ipynb`](Supervised%20Machine%20Learning/Random%20Forest/Random%20Forest.ipynb) | Classification | Titanic |
| AdaBoost | [`AD_Boosting.ipynb`](Supervised%20Machine%20Learning/Ada%20Boosting/AD_Boosting.ipynb) | Classification | Synthetic (`make_classification`) |
| Gradient Boosting | [`GB_Regression_&_Classification.ipynb`](Supervised%20Machine%20Learning/Gradient%20Boosting/GB_Regression_%26_Classification.ipynb) | Regression and classification | Synthetic |
| XGBoost | [`XG_Boosting.ipynb`](Supervised%20Machine%20Learning/XG%20Boosting/XG_Boosting.ipynb) | Classification | Synthetic |
| Voting Ensemble | [`Voting.ipynb`](Supervised%20Machine%20Learning/Voting/Voting.ipynb) | Voting classifier and regressor | Synthetic |
| Stacking Ensemble | [`Stacking.ipynb`](Supervised%20Machine%20Learning/Stacking/Stacking.ipynb) | Stacking classifier and regressor | Synthetic |

### Unsupervised Learning

| Algorithm | Notebook | Task | Dataset |
|---|---|---|---|
| K-Means | [`k-means.ipynb`](Unsupervised%20Machine%20Learning/K-Means%20Clustering/k-means.ipynb) | Clustering, choosing K with the Elbow method and Silhouette score | Synthetic (`make_blobs`) |
| K-Means (practice task) | [`Practice_Task_Iris_Dataset.ipynb`](Unsupervised%20Machine%20Learning/K-Means%20Clustering/Practice_Task_Iris_Dataset.ipynb) | Clustering with PCA visualization | Iris |
| Hierarchical Clustering | [`hierarchical_clustering.ipynb`](Unsupervised%20Machine%20Learning/Hierarchical%20Clustering/hierarchical_clustering.ipynb) | Agglomerative clustering and dendrograms | Iris |
| DBSCAN | [`DBSCAN_.ipynb`](Unsupervised%20Machine%20Learning/DBSCAN%20Clustering/DBSCAN_.ipynb) | Density-based clustering on non-linear data, compared with K-Means | Moons, Iris |
| PCA | [`PCA.ipynb`](Unsupervised%20Machine%20Learning/PCA/PCA.ipynb) | Dimensionality reduction | Iris |

#### Anomaly Detection

| Algorithm | Notebook | Dataset |
|---|---|---|
| DBSCAN | [`dbscan.ipynb`](Unsupervised%20Machine%20Learning/Anomaly%20Detection/DBSCAN/dbscan.ipynb) | Synthetic (`make_moons`) |
| Isolation Forest | [`isolation_forest.ipynb`](Unsupervised%20Machine%20Learning/Anomaly%20Detection/Isolation%20Forest/isolation_forest.ipynb) | Thyroid |
| Local Outlier Factor | [`LOF.ipynb`](Unsupervised%20Machine%20Learning/Anomaly%20Detection/LOF/LOF.ipynb) | Thyroid (compared with Isolation Forest) |

## Repository Structure

```
Machine Learning/
├── Supervised Machine Learning/
│   ├── Ada Boosting/
│   ├── Decision Tree/
│   ├── Gradient Boosting/
│   ├── KNN/
│   │   └── Assignment 3/
│   ├── Lasso Regression/
│   ├── Linear Regression/
│   ├── Logisitc Regression/
│   ├── Naive Bayes/
│   ├── Random Forest/
│   ├── Stacking/
│   ├── SVM/
│   ├── Voting/
│   └── XG Boosting/
└── Unsupervised Machine Learning/
    ├── Anomaly Detection/
    │   ├── DBSCAN/
    │   ├── Isolation Forest/
    │   └── LOF/
    ├── DBSCAN Clustering/
    ├── Hierarchical Clustering/
    ├── K-Means Clustering/
    └── PCA/
```

## Datasets

The CSV files each notebook needs are stored next to it, so notebooks run without changing paths.

- **`insurance.csv`**: medical insurance charges (Linear and Lasso Regression)
- **`HousePricePrediction.csv`**: house price data (Linear Regression folder)
- **`heart.csv`**: heart disease records (Logistic Regression, Naive Bayes, KNN)
- **`Iris.csv`**: Iris flower measurements (KNN Assignment 3)
- **`thyroid_dataset.csv`**: thyroid records for anomaly detection (Isolation Forest, LOF)

Other notebooks use datasets that ship with scikit-learn (Iris, Diabetes), seaborn (Titanic), or synthetic data generated with `make_classification`, `make_regression`, `make_blobs` and `make_moons`.

## Key Concepts Covered

- Train/test splitting and model evaluation (accuracy, precision, recall, F1, R², MSE, confusion matrix, classification report)
- Feature scaling with `StandardScaler` and why it matters for distance-based models and clustering
- Handling missing values (`SimpleImputer`) and encoding categories (`LabelEncoder`)
- Regularization (L1, L2, ElasticNet) with cross-validation
- Hyperparameter tuning with `GridSearchCV` and scikit-learn `Pipeline`
- Tree pruning (pre-pruning and cost-complexity post-pruning)
- Ensemble methods: bagging, boosting, voting and stacking
- Choosing the number of clusters (Elbow method with `kneed`, Silhouette score)
- Dimensionality reduction and visualization with PCA
- Outlier and anomaly detection

## Getting Started

### Prerequisites

- Python 3.8 or newer
- Jupyter Notebook or JupyterLab

### Installation

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
pip install numpy pandas matplotlib seaborn scikit-learn scipy xgboost kneed jupyter
```

### Run the notebooks

```bash
jupyter notebook
```

Then open any notebook from the folder of the algorithm you want to explore and run the cells from top to bottom.

## Tech Stack

Python · NumPy · Pandas · Matplotlib · Seaborn · scikit-learn · SciPy · XGBoost · kneed · Jupyter

## Contributing

Suggestions and improvements are welcome. Feel free to open an issue or submit a pull request.

## License

This project is open source and available for learning purposes. Add a `LICENSE` file (for example MIT) to make the terms explicit.
