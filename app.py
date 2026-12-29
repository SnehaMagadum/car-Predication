
import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score


# --------------------------------
# 1. Page configuration
# --------------------------------

st.set_page_config(
    page_title="Car Price Prediction",
    page_icon="🚗",
    layout="wide"
)

st.title("🚗 Car Price Prediction System")
st.write("Predict car prices using Machine Learning.")


# --------------------------------
# 2. Load and clean dataset
# --------------------------------

@st.cache_resource
def train_model():

    df = pd.read_csv("car_price_prediction.csv")

    # Remove ID column
    df = df.drop(columns=["ID"], errors="ignore")

    # Replace '-' with missing values
    df = df.replace("-", np.nan)

    # Clean Levy
    df["Levy"] = pd.to_numeric(
        df["Levy"], errors="coerce"
    )

    # Clean Mileage
    df["Mileage"] = pd.to_numeric(
        df["Mileage"].astype(str)
        .str.replace(",", "", regex=False)
        .str.extract(r"(\d+\.?\d*)")[0],
        errors="coerce"
    )

    # Clean Engine Volume
    df["Engine volume"] = pd.to_numeric(
        df["Engine volume"].astype(str)
        .str.extract(r"(\d+\.?\d*)")[0],
        errors="coerce"
    )

    # Convert target into numeric
    df["Price"] = pd.to_numeric(
        df["Price"], errors="coerce"
    )

    # Remove rows without a valid target
    df = df.dropna(subset=["Price"])
    df = df[df["Price"] > 0]

    # Remove duplicates
    df = df.drop_duplicates()

    # Separate features and target
    X = df.drop("Price", axis=1)
    y = df["Price"]

    # Identify numeric and categorical columns
    numeric_features = X.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    # Numeric preprocessing
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ])

    # Categorical preprocessing
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    # Combine preprocessing
    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ])

    # Create ML pipeline
    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(
            n_estimators=60,
            max_depth=20,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        ))
    ])

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42
    )

    # Train model
    model.fit(X_train, y_train)

    # Predictions for evaluation
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    return (
        model, df, X, y_test, y_pred,
        mae, r2, numeric_features, categorical_features
    )


# --------------------------------
# 3. Train model
# --------------------------------

try:
    (
        model, df, X, y_test, y_pred,
        mae, r2, numeric_features, categorical_features
    ) = train_model()

except Exception as e:
    st.error(f"Error loading dataset or training model: {e}")
    st.stop()


st.success("Machine Learning Model Trained Successfully!")


# --------------------------------
# 4. Sidebar
# --------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Page",
    ["Home", "Dataset", "Model Performance", "Predict Car Price"]
)


# --------------------------------
# 5. Home Page
# --------------------------------

if page == "Home":

    st.subheader("Welcome to Car Price Prediction")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Records", f"{len(df):,}")
    col2.metric("Total Features", len(X.columns))
    col3.metric("Target", "Price")

    st.write("### About this project")

    st.write(
        """
        This project uses Machine Learning to predict
        the selling price of a car.

        **Algorithm:** Random Forest Regression

        **Input:** Car details such as manufacturer, model,
        production year, mileage and engine volume.

        **Output:** Predicted car price.
        """
    )


# --------------------------------
# 6. Dataset Page
# --------------------------------

elif page == "Dataset":

    st.subheader("Dataset Overview")

    st.write("First 10 rows of dataset")

    st.dataframe(df.head(10), use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        st.write("Dataset Shape")
        st.write(df.shape)

    with col2:
        st.write("Missing Values")
        st.write(df.isnull().sum())

    st.write("### Price Distribution")

    st.bar_chart(df["Price"].value_counts().head(20))


# --------------------------------
# 7. Model Performance
# --------------------------------

elif page == "Model Performance":

    st.subheader("Model Evaluation")

    col1, col2 = st.columns(2)

    col1.metric("Mean Absolute Error", f"{mae:,.2f}")
    col2.metric("R2 Score", f"{r2:.4f}")

    st.write("### Actual vs Predicted Prices")

    chart_data = pd.DataFrame({
        "Actual Price": np.asarray(y_test),
        "Predicted Price": y_pred
    })

    st.dataframe(chart_data.head(20), use_container_width=True)

    st.scatter_chart(
        chart_data,
        x="Actual Price",
        y="Predicted Price"
    )


# --------------------------------
# 8. Prediction Page
# --------------------------------

elif page == "Predict Car Price":

    st.subheader("Enter Car Details")

    with st.form("car_prediction_form"):

        input_data = {}

        col1, col2 = st.columns(2)

        # Numeric inputs
        with col1:

            st.write("### Numerical Features")

            for feature in numeric_features:

                median_value = X[feature].median()

                if pd.isna(median_value):
                    median_value = 0

                input_data[feature] = st.number_input(
                    feature,
                    value=float(median_value),
                    step=1.0,
                    format="%.2f"
                )

        # Categorical inputs
        with col2:

            st.write("### Categorical Features")

            for feature in categorical_features:

                options = sorted(
                    X[feature].dropna().astype(str).unique().tolist()
                )

                if len(options) > 0:

                    input_data[feature] = st.selectbox(
                        feature,
                        options
                    )

                else:
                    input_data[feature] = "Unknown"

        submit = st.form_submit_button(
            "Predict Car Price",
            use_container_width=True
        )

    if submit:

        new_car = pd.DataFrame(
            [input_data],
            columns=X.columns
        )

        prediction = model.predict(new_car)[0]

        st.success("Prediction Completed!")

        st.metric(
            "Predicted Car Price",
            f"{prediction:,.2f}"
        )


# --------------------------------
# 9. Footer
# --------------------------------

st.divider()

st.caption("Car Price Prediction | Machine Learning Project")
