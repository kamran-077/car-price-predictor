🚗 Car Price Predictor

A Streamlit web app that predicts used-car prices with machine learning. Upload a car dataset (CSV), and the app cleans the data, trains three regression models, picks the best one, and lets you estimate the price of any car from its details.

🎯 Problem Statement

Used-car prices vary a lot with brand, body type, engine, age and mileage. This project builds a model that estimates a fair price from those features, so a buyer or seller has a data-backed starting point.

✨ Features
📁 CSV upload from the sidebar, with a check for the required columns
🧹 Automatic data cleaning (missing values, invalid prices, engine sizes and years)
🤖 Trains 3 models (Linear, Ridge, Lasso Regression) and auto-selects the best by R²
🔮 Price prediction from dropdowns and sliders
📊 Model performance tab with an R² / MAE / RMSE table and comparison chart
📋 Dataset information panel with row count, average price and a data preview
📊 Dataset

File: 1_04__Real-life_example.csv, 4,345 rows × 9 columns (used-car listings).

Column	Description
Brand	BMW, Mercedes-Benz, Audi, Toyota, Renault, Volkswagen, Mitsubishi
Price	Selling price (target)
Body	sedan, van, crossover, vagon, hatch, other
Mileage	Distance driven (thousand km)
EngineV	Engine volume (litres)
Engine Type	Petrol, Diesel, Gas, Other
Registration	yes / no
Year	Year of manufacture (1969–2016)
Model	Car model (not used for training)

Missing values in the raw file: 172 in Price and 150 in EngineV.

🧹 Data Cleaning
Step	Rule
Convert to numeric	Mileage, EngineV, Year, Price (invalid values become NaN)
Drop missing values	Any row missing a required column is removed
Valid price	Price > 0
Valid engine size	0 < EngineV <= 10
Valid year	1950 <= Year <= 2030
Categoricals	Converted to string labels

After cleaning, about 4,005 rows remain for training and testing.

🧠 Machine Learning Approach
Features: Brand, Body, Engine Type, Registration (categorical) and Mileage, EngineV, Year (numerical)
Target: log(Price). Car prices are heavily right-skewed, so the log transform stabilises the model. Predictions are converted back with exp().
Split: 80% train / 20% test (random_state=42)
Preprocessing (scikit-learn ColumnTransformer):
OneHotEncoder for categorical columns
StandardScaler for numerical columns
Models: wrapped in a scikit-learn Pipeline
Linear Regression
Ridge Regression (alpha=1.0)
Lasso Regression (alpha=0.001)
Model selection: the model with the highest R² on the test set is used for predictions
📈 Results

Metrics are on the log-price scale (test set, 20% hold-out):

Model	R²	MAE	RMSE
Linear Regression	0.8711	0.2363	0.3377
Ridge Regression	0.8711	0.2363	0.3376
Lasso Regression	0.8713	0.2361	0.3375

All three models perform almost identically (R² ≈ 0.87), which suggests the features are mostly linear in log-price. Lasso scores marginally highest, so the app selects it.

🛠️ Tech Stack
Tool	Purpose
Python	Core language
Pandas, NumPy	Data handling and cleaning
Scikit-learn	Preprocessing, models, evaluation
Streamlit	Web app UI
📁 Repository Structure
├── app.py                          # Streamlit application
├── 1_04__Real-life_example.csv     # Dataset
├── requirements.txt                # Dependencies
└── README.md
🚀 How to Run Locally
Clone the repository
bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>
Install dependencies
bash
pip install -r requirements.txt
Run the app
bash
streamlit run app.py
Use it
Upload 1_04__Real-life_example.csv from the sidebar
Wait for the models to train
Open the Predict Price tab, choose the car details and click Predict Car Price

requirements.txt:

streamlit
pandas
numpy
scikit-learn
⚠️ Limitations
The model is trained only on the uploaded dataset, so predictions are estimates, not market quotes.
It covers only 7 brands and years up to 2016, so it is not suitable for newer cars.
The Model column (e.g. "E-Class") is not used, though it likely carries useful pricing information.
Only linear models are used. Tree-based models such as Random Forest or XGBoost may capture non-linear effects better.
🔮 Future Improvements
Add the car Model as a feature
Try Random Forest / Gradient Boosting and compare with the linear models
Use cross-validation and hyperparameter tuning
Handle outliers in Price and Mileage more carefully
Save the trained model so it does not retrain on every upload
Deploy on Streamlit Community Cloud
👨‍💻 Author

Made by <Kamran Shahid> GitHub: @<your-username>

⭐ If you found this project useful, give it a star!
