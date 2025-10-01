# House Price Prediction with MLflow Integration

## 🎯 Problem Statement and Project Goal

This project addresses the classic machine learning problem of predicting house prices using the California Housing dataset. The primary goal is not just to build an accurate regression model, but to demonstrate a robust, end-to-end machine learning workflow using **MLflow**. The focus is on experiment tracking, systematic hyperparameter tuning, and model management to ensure reproducibility and streamline the path to production.

This project serves as a practical demonstration of my skills in implementing MLOps principles for managing the entire lifecycle of a machine learning model.

-----

## 💡 Solution Approach

To solve this problem, I implemented a structured workflow that combines machine learning modeling with rigorous experiment tracking:

1.  **Data Loading & Preparation**: The California Housing dataset was loaded directly from `scikit-learn`. The data was then prepared by separating features (X) and the target variable (Y, Price) and splitting them into training and testing sets.
2.  **Model Selection**: A `RandomForestRegressor` was chosen as the base model due to its robustness and effectiveness for tabular regression tasks.
3.  **Hyperparameter Tuning**: To find the optimal model configuration, I implemented a comprehensive search using `GridSearchCV`. The grid included various values for `n_estimators`, `max_depth`, `min_samples_split`, and `min_samples_leaf`.
4.  **Experiment Tracking with MLflow**: The entire training and evaluation process was wrapped within an MLflow run. For each experiment, I logged:
      * The **best hyperparameters** identified by `GridSearchCV`.
      * The final performance metric (**Mean Squared Error**) on the test set.
      * The trained model itself, including its **signature** and an **input example**, which are crucial for validation and deployment.
5.  **Model Registration**: The best-performing model from the experiment was automatically registered in the MLflow Model Registry under the name `best Randomforest model`, demonstrating versioning and proper model management.

-----

## 🛠️ Technologies & Libraries

  * **Language**: Python
  * **Core Libraries**: Scikit-learn, Pandas
  * **MLOps & Experiment Tracking**: MLflow

-----

## 📊 Dataset Description

The project utilizes the **California Housing dataset**, sourced from the 1990 U.S. census.

  * **Instances**: 20,640 block groups
  * **Features**: 8 numerical features, including median income (`MedInc`), house age (`HouseAge`), and average number of rooms (`AveRooms`).
  * **Target**: The median house value (`Price`) for each block group, expressed in hundreds of thousands of dollars ($100,000).
  * **Missing Values**: None.

-----

## 🚀 Installation & Execution Guide

To replicate this project, please follow these steps:

1.  **Clone the repository:**
    ```bash
    git clone <your-repository-url>
    cd <repository-folder>
    ```
2.  **Install the required dependencies:**
    ```bash
    pip install -r requirements.txt
    or
    pip install pandas scikit-learn mlflow
    ```
3.  **Start the MLflow Tracking Server:** Open a terminal and run the following command. This will launch the MLflow UI, which you can access at `http://127.0.0.1:5000`.
    ```bash
    mlflow ui
    ```
4.  **Run the Jupyter Notebook:** Execute the cells in the `house_price_predict.ipynb` notebook. The script will automatically connect to the MLflow server, run the experiment, and log the results.

-----

## 📈 Key Results / Performance

The hyperparameter tuning process yielded the following optimal configuration and performance:

  * **Best Hyperparameters**:
      * `max_depth`: `None`
      * `min_samples_leaf`: `2`
      * `min_samples_split`: `2`
      * `n_estimators`: `200`
  * **Performance**:
      * **Mean Squared Error (MSE)**: **0.2698**

The run, including all parameters, metrics, and the model artifact, can be viewed in the MLflow UI under the experiment name `capable-boar-682`.

-----

## 🖥️ Sample Output

The following is a sample output from the final execution cell, showing the results of the training run:

```
Fitting 3 folds for each of 24 candidates, totalling 72 fits
2025/10/01 16:35:44 WARNING mlflow.utils.environment: Encountered an unexpected error while inferring pip requirements...
Registered model 'best Randomforest model' already exists. Creating a new version of this model...
2025/10/01 16:35:47 INFO mlflow.store.model_registry.abstract_store: Waiting up to 300 seconds for model version to finish creation. Model name: best Randomforest model, version 2
Created version '2' of model 'best Randomforest model'.
2025/10/01 16:35:55 INFO mlflow.tracking._tracking_service.client: 🏃 View run capable-boar-682 at: http://127.0.0.1:5000/#/experiments/0/runs/b734f952917245a4836776f75494c803.
2025/10/01 16:35:55 INFO mlflow.tracking._tracking_service.client: 🧪 View experiment at: http://127.0.0.1:5000/#/experiments/0.
best hyperparameters {'max_depth': None, 'min_samples_leaf': 2, 'min_samples_split': 2, 'n_estimators': 200}
best MSE 0.269822436529795
```

-----

## 🧠 Additional Learnings / Reflections

This project was a valuable exercise in applying MLOps principles to a standard machine learning problem. While achieving a low MSE was a goal, my primary focus was on demonstrating a process that is **reproducible, versioned, and ready for further development**.

  * **Power of Experiment Tracking**: Using MLflow to log every hyperparameter and metric makes it incredibly easy to compare runs and understand what changes lead to better performance.
  * **Model Registry Best Practices**: By logging the model with a clear signature and registering it, I've created a versioned artifact that is much safer and easier to deploy, as it enforces a schema on input data.
  * **Intentional Learning**: Some models or approaches in my portfolio are intentionally included to demonstrate my understanding of a technique or library, rather than to achieve state-of-the-art results. This project showcases my foundational skills in building a complete and trackable ML workflow from scratch.

-----

## 🙏 Acknowledgments

This project was developed as a learning exercise. The core concepts and MLOps workflow demonstrated here were heavily inspired by the excellent educational content provided by **Krish Naik** and **KRISHAI Technologies** on Udemy. Their clear instruction was instrumental in building the foundational skills for this project.

-----

## 👤 Author

  * **Mehran Asgari**
  * **Email:** [imehranasgari@gmail.com](mailto:imehranasgari@gmail.com)
  * **GitHub:** [https://github.com/imehranasgari](https://github.com/imehranasgari)

-----

## 📄 License

This project is licensed under the Apache 2.0 License.

-----

> 💡 *Some interactive outputs (e.g., plots, widgets) may not display correctly on GitHub. If so, please view this notebook via [nbviewer.org](https://nbviewer.org) for full rendering.*