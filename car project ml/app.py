import io
import numpy as np
import pandas as pd
import streamlit as st

# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Car Price Predictor",
    page_icon="🚗",
    layout="wide"
)

# ============================================================
# IMPORT SCIKIT-LEARN
# ============================================================

try:
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import LinearRegression, Ridge, Lasso
    from sklearn.metrics import (
        mean_absolute_error,
        mean_squared_error,
        r2_score
    )
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

except ModuleNotFoundError:
    st.error("❌ scikit-learn is not installed.")

    st.code(
        "py -m pip install scikit-learn pandas numpy streamlit",
        language="bash"
    )

    st.stop()


# ============================================================
# CSS
# ============================================================

st.markdown(
    """
    <style>

    .main-title {
        font-size: 42px;
        font-weight: 700;
        color: #ffffff;
    }

    .subtitle {
        font-size: 18px;
        color: #cbd5e1;
    }

    .price-box {
        background: linear-gradient(
            135deg,
            #ff7a18,
            #e85d04
        );
        padding: 30px;
        border-radius: 18px;
        text-align: center;
        color: white;
    }

    .price {
        font-size: 42px;
        font-weight: bold;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# HEADER
# ============================================================

st.markdown(
    """
    <div style="
        background: linear-gradient(135deg,#172554,#0f172a);
        padding:35px;
        border-radius:20px;
        margin-bottom:25px;
    ">
        <div class="main-title">🚗 Car Price Predictor</div>

        <div class="subtitle">
            Predict used-car prices using Machine Learning
        </div>
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header("📁 Dataset")

    uploaded_file = st.file_uploader(
        "Upload your CSV file",
        type=["csv"]
    )

    st.info(
        """
        CSV file mein ye columns hone chahiye:

        - Brand
        - Body
        - Engine Type
        - Registration
        - Mileage
        - EngineV
        - Year
        - Price
        """
    )


# ============================================================
# NO FILE
# ============================================================

if uploaded_file is None:

    st.warning(
        "⚠️ Please upload your car dataset CSV from the sidebar."
    )

    st.markdown(
        """
        ### How to use

        1. Sidebar mein **Upload your CSV file** par click karein.
        2. Apni car dataset CSV select karein.
        3. App automatically data clean karega.
        4. Machine Learning models train honge.
        5. Uske baad aap car price predict kar sakte hain.
        """
    )

    st.stop()


# ============================================================
# READ CSV
# ============================================================

try:

    df = pd.read_csv(
        io.BytesIO(uploaded_file.getvalue())
    )

except Exception as e:

    st.error(
        f"❌ CSV read nahi ho paayi: {e}"
    )

    st.stop()


# ============================================================
# CLEAN COLUMN NAMES
# ============================================================

df.columns = (
    df.columns
    .astype(str)
    .str.strip()
)


# ============================================================
# REQUIRED COLUMNS
# ============================================================

required_columns = [
    "Brand",
    "Body",
    "Engine Type",
    "Registration",
    "Mileage",
    "EngineV",
    "Year",
    "Price"
]


missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]


if missing_columns:

    st.error(
        "❌ CSV mein required columns missing hain:"
    )

    for column in missing_columns:
        st.write(f"- {column}")

    st.write("### Aapke CSV ke columns:")

    st.write(
        list(df.columns)
    )

    st.stop()


# ============================================================
# DATA CLEANING
# ============================================================

data = df[required_columns].copy()


# ------------------------------------------------------------
# Numeric columns
# ------------------------------------------------------------

numeric_columns = [
    "Mileage",
    "EngineV",
    "Year",
    "Price"
]


for column in numeric_columns:

    data[column] = pd.to_numeric(
        data[column],
        errors="coerce"
    )


# ------------------------------------------------------------
# Categorical columns
# ------------------------------------------------------------

categorical_columns = [
    "Brand",
    "Body",
    "Engine Type",
    "Registration"
]


for column in categorical_columns:

    data[column] = (
        data[column]
        .astype("string")
        .str.strip()
        .replace("", pd.NA)
    )


# ------------------------------------------------------------
# Fill categorical missing values
# ------------------------------------------------------------

for column in categorical_columns:

    data[column] = data[column].fillna(
        "Unknown"
    )


# ============================================================
# REMOVE INVALID ROWS
# ============================================================

data = data.dropna(
    subset=[
        "Mileage",
        "EngineV",
        "Year",
        "Price"
    ]
).copy()


# ------------------------------------------------------------
# Valid price
# ------------------------------------------------------------

data = data[
    data["Price"] > 0
].copy()


# ------------------------------------------------------------
# Valid mileage
# ------------------------------------------------------------

data = data[
    data["Mileage"] >= 0
].copy()


# ------------------------------------------------------------
# Valid engine size
# ------------------------------------------------------------

data = data[
    (data["EngineV"] > 0)
    &
    (data["EngineV"] <= 10)
].copy()


# ------------------------------------------------------------
# Valid year
# ------------------------------------------------------------

data = data[
    (data["Year"] >= 1950)
    &
    (data["Year"] <= 2030)
].copy()


# ============================================================
# CHECK DATA
# ============================================================

if len(data) < 20:

    st.error(
        "❌ Dataset mein training ke liye bahut kam valid rows hain."
    )

    st.write(
        f"Valid rows available: {len(data)}"
    )

    st.stop()


# ============================================================
# DATA INFORMATION
# ============================================================

with st.expander("📊 Dataset Information"):

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric(
            "Total Rows",
            f"{len(data):,}"
        )

    with c2:
        st.metric(
            "Total Columns",
            len(data.columns)
        )

    with c3:
        st.metric(
            "Average Price",
            f"${data['Price'].mean():,.0f}"
        )

    st.dataframe(
        data.head(10),
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# FEATURES
# ============================================================

feature_columns = [
    "Brand",
    "Body",
    "Engine Type",
    "Registration",
    "Mileage",
    "EngineV",
    "Year"
]


X = data[
    feature_columns
].copy()


# ============================================================
# TARGET
# ============================================================

# We train using log(price) because car prices can have
# a highly skewed distribution.

y = np.log1p(
    data["Price"]
)


# ============================================================
# TRAIN TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


# ============================================================
# PREPROCESSING
# ============================================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            ),
            categorical_columns
        ),

        (
            "numerical",
            StandardScaler(),
            [
                "Mileage",
                "EngineV",
                "Year"
            ]
        )
    ]
)


# ============================================================
# MODELS
# ============================================================

models = {

    "Linear Regression":
        LinearRegression(),

    "Ridge Regression":
        Ridge(
            alpha=1.0
        ),

    "Lasso Regression":
        Lasso(
            alpha=0.001,
            max_iter=50000
        )
}


# ============================================================
# TRAIN MODELS
# ============================================================

results = {}
trained_models = {}


with st.spinner(
    "🤖 Training machine learning models..."
):

    for model_name, model in models.items():

        pipeline = Pipeline(
            steps=[
                (
                    "preprocessor",
                    preprocessor
                ),
                (
                    "model",
                    model
                )
            ]
        )

        # Train
        pipeline.fit(
            X_train,
            y_train
        )

        # Predict log price
        predictions_log = pipeline.predict(
            X_test
        )

        # Convert predictions back to original price
        predictions_price = np.expm1(
            predictions_log
        )

        # Actual prices
        actual_price = np.expm1(
            y_test
        )

        # Prevent tiny numerical negative values
        predictions_price = np.maximum(
            predictions_price,
            0
        )

        # ----------------------------------------------------
        # Metrics on ORIGINAL price scale
        # ----------------------------------------------------

        r2 = r2_score(
            actual_price,
            predictions_price
        )

        mae = mean_absolute_error(
            actual_price,
            predictions_price
        )

        rmse = np.sqrt(
            mean_squared_error(
                actual_price,
                predictions_price
            )
        )

        results[model_name] = {
            "R²": r2,
            "MAE": mae,
            "RMSE": rmse
        }

        trained_models[
            model_name
        ] = pipeline


# ============================================================
# SELECT MODEL
# ============================================================

# This selects the model with the highest R² on the
# held-out test set.

best_model_name = max(
    results,
    key=lambda name: results[name]["R²"]
)


best_model = trained_models[
    best_model_name
]


best_r2 = results[
    best_model_name
]["R²"]


# ============================================================
# SUCCESS MESSAGE
# ============================================================

st.success(
    f"✅ Models successfully trained! "
    f"Selected model: {best_model_name}"
)


# ============================================================
# TABS
# ============================================================

tab1, tab2, tab3 = st.tabs(
    [
        "🔮 Predict Price",
        "📊 Model Performance",
        "ℹ️ About"
    ]
)


# ============================================================
# TAB 1 - PREDICTION
# ============================================================

with tab1:

    st.header(
        "🚘 Enter Car Details"
    )

    left, right = st.columns(2)


    # ========================================================
    # LEFT COLUMN
    # ========================================================

    with left:

        brand_options = sorted(
            data["Brand"]
            .unique()
            .tolist()
        )

        body_options = sorted(
            data["Body"]
            .unique()
            .tolist()
        )

        engine_options = sorted(
            data["Engine Type"]
            .unique()
            .tolist()
        )

        registration_options = sorted(
            data["Registration"]
            .unique()
            .tolist()
        )


        brand = st.selectbox(
            "Brand",
            brand_options
        )


        body = st.selectbox(
            "Body Type",
            body_options
        )


        engine_type = st.selectbox(
            "Engine Type",
            engine_options
        )


        registration = st.selectbox(
            "Registration",
            registration_options
        )


    # ========================================================
    # RIGHT COLUMN
    # ========================================================

    with right:

        # ----------------------------------------------------
        # YEAR
        # ----------------------------------------------------

        year_min = int(
            data["Year"].min()
        )

        year_max = int(
            data["Year"].max()
        )

        year_default = int(
            round(data["Year"].median())
        )

        year_default = max(
            year_min,
            min(year_default, year_max)
        )


        if year_min == year_max:

            year = year_min

            st.number_input(
                "Year",
                min_value=year_min,
                max_value=year_max,
                value=year_min,
                disabled=True
            )

        else:

            year = st.slider(
                "Year",
                min_value=year_min,
                max_value=year_max,
                value=year_default
            )


        # ----------------------------------------------------
        # MILEAGE
        # ----------------------------------------------------

        mileage_min = int(
            np.floor(
                data["Mileage"].min()
            )
        )

        mileage_max = int(
            np.ceil(
                data["Mileage"].max()
            )
        )

        mileage_default = int(
            round(data["Mileage"].median())
        )

        mileage_default = max(
            mileage_min,
            min(mileage_default, mileage_max)
        )


        if mileage_min == mileage_max:

            mileage = mileage_min

            st.number_input(
                "Mileage (thousand km)",
                min_value=mileage_min,
                max_value=mileage_max,
                value=mileage_min,
                disabled=True
            )

        else:

            mileage = st.slider(
                "Mileage (thousand km)",
                min_value=mileage_min,
                max_value=mileage_max,
                value=mileage_default
            )


        # ----------------------------------------------------
        # ENGINE VOLUME
        # ----------------------------------------------------

        engine_min = float(
            data["EngineV"].min()
        )

        engine_max = float(
            data["EngineV"].max()
        )

        engine_default = float(
            data["EngineV"].median()
        )

        engine_default = max(
            engine_min,
            min(engine_default, engine_max)
        )


        if engine_min == engine_max:

            engine_v = engine_min

            st.number_input(
                "Engine Volume (L)",
                min_value=engine_min,
                max_value=engine_max,
                value=engine_min,
                disabled=True
            )

        else:

            engine_v = st.slider(
                "Engine Volume (L)",
                min_value=engine_min,
                max_value=engine_max,
                value=engine_default,
                step=0.1
            )


    # ========================================================
    # PREDICT BUTTON
    # ========================================================

    st.divider()

    predict_button = st.button(
        "🔮 Predict Car Price",
        type="primary",
        use_container_width=True
    )


    # ========================================================
    # PREDICTION
    # ========================================================

    if predict_button:

        input_data = pd.DataFrame(
            {
                "Brand": [brand],
                "Body": [body],
                "Engine Type": [engine_type],
                "Registration": [registration],
                "Mileage": [mileage],
                "EngineV": [engine_v],
                "Year": [year]
            }
        )


        try:

            # Predict log1p(price)
            predicted_log_price = (
                best_model.predict(
                    input_data
                )[0]
            )


            # Convert back to original price
            predicted_price = float(
                np.expm1(
                    predicted_log_price
                )
            )


            predicted_price = max(
                0,
                predicted_price
            )


            # ------------------------------------------------
            # PRICE BOX
            # ------------------------------------------------

            st.markdown(
                f"""
                <div class="price-box">

                    <div style="font-size:18px;">
                        ESTIMATED CAR PRICE
                    </div>

                    <div class="price">
                        ${predicted_price:,.0f}
                    </div>

                    <div>
                        Model: {best_model_name}
                    </div>

                </div>
                """,
                unsafe_allow_html=True
            )


            st.write("")


            col1, col2, col3 = st.columns(3)


            with col1:

                st.metric(
                    "Predicted Price",
                    f"${predicted_price:,.0f}"
                )


            with col2:

                st.metric(
                    "Model R²",
                    f"{best_r2:.3f}"
                )


            with col3:

                st.metric(
                    "Engine",
                    f"{engine_v:.1f} L"
                )


        except Exception as e:

            st.error(
                f"❌ Prediction failed: {e}"
            )


# ============================================================
# TAB 2 - MODEL PERFORMANCE
# ============================================================

with tab2:

    st.header(
        "📊 Model Performance"
    )


    performance_data = []


    for model_name, values in results.items():

        performance_data.append(
            {
                "Model": model_name,
                "R²": values["R²"],
                "MAE": values["MAE"],
                "RMSE": values["RMSE"]
            }
        )


    performance_df = pd.DataFrame(
        performance_data
    )


    # --------------------------------------------------------
    # PERFORMANCE TABLE
    # --------------------------------------------------------

    st.dataframe(
        performance_df.style.format(
            {
                "R²": "{:.4f}",
                "MAE": "${:,.2f}",
                "RMSE": "${:,.2f}"
            }
        ),
        use_container_width=True,
        hide_index=True
    )


    # --------------------------------------------------------
    # R2 CHART
    # --------------------------------------------------------

    st.subheader(
        "R² Comparison"
    )


    chart_data = performance_df[
        ["Model", "R²"]
    ].set_index(
        "Model"
    )


    st.bar_chart(
        chart_data
    )


    # --------------------------------------------------------
    # MODEL INFORMATION
    # --------------------------------------------------------

    st.info(
        f"""
        **Selected model:** {best_model_name}

        R²: {best_r2:.4f}

        MAE: ${results[best_model_name]["MAE"]:,.2f}

        RMSE: ${results[best_model_name]["RMSE"]:,.2f}
        """
    )


    st.caption(
        "Metrics are calculated on the held-out test set "
        "after converting predictions back to the original price scale."
    )


# ============================================================
# TAB 3 - ABOUT
# ============================================================

with tab3:

    st.header(
        "ℹ️ About the Project"
    )


    st.markdown(
        """
        ### 🚗 Car Price Prediction

        This application predicts used-car prices using
        Machine Learning.

        ### Models Used

        - Linear Regression
        - Ridge Regression
        - Lasso Regression

        ### Input Features

        - Brand
        - Body
        - Engine Type
        - Registration
        - Mileage
        - Engine Volume
        - Year

        ### Target

        **Car Price**

        The model trains using:

        `log1p(Price)`

        This helps handle the large variation and skewness
        that can occur in car prices.

        The prediction is converted back to the original
        price scale using:

        `expm1(prediction)`

        ### Important

        The prediction is an estimate based on the uploaded
        dataset. Actual market prices can vary depending on
        condition, location, demand, service history,
        accidents, ownership history, and other factors.
        """
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "🚗 Car Price Predictor | "
    "Machine Learning with Scikit-learn"
)
