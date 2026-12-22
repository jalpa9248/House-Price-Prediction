"""Historical Taiwan house-price regression demonstration."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA = Path(__file__).resolve().with_name("dataset.csv")
FEATURES = ["age_years", "mrt_distance_m", "stores"]
TARGET = "price_per_ping_10k_twd"

def train(path=DATA):
    df = pd.read_csv(path)
    if not set(FEATURES + [TARGET]).issubset(df.columns) or df[FEATURES + [TARGET]].isna().any().any():
        raise ValueError("Dataset is missing required numeric data")
    values = df[FEATURES + [TARGET]].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite data")
    x_train, x_test, y_train, y_test = train_test_split(df[FEATURES], df[TARGET], test_size=.2, random_state=42)
    model = LinearRegression().fit(x_train, y_train)
    preds = model.predict(x_test)
    metrics = (mean_absolute_error(y_test, preds), np.sqrt(mean_squared_error(y_test, preds)), r2_score(y_test, preds))
    return df, model, metrics, pd.DataFrame({"Actual": y_test, "Predicted": preds}), len(x_train)

def estimate(model, age, distance, stores):
    return float(model.predict(pd.DataFrame([[age, distance, stores]], columns=FEATURES))[0])

def check():
    df, model, metrics, results, n_train = train()
    assert len(df) == 414 and len(results) == 83 and n_train == 331
    assert TARGET not in model.feature_names_in_ and np.isfinite(metrics).all()
    prediction = estimate(model, 10, 500, 5)
    assert np.isfinite(prediction)
    print(f"PASS | Records: {len(df)} | Training: {n_train} | Test: {len(results)}")
    print(f"MAE={metrics[0]:.3f} | RMSE={metrics[1]:.3f} | R2={metrics[2]:.3f}")
    print(f"Example estimate: {prediction:.2f} x NT$10,000/ping")

def main():
    import streamlit as st
    import plotly.express as px
    st.set_page_config(page_title="House Price Prediction", layout="wide")
    st.title("House Price Prediction")
    st.caption("Historical real estate valuation | New Taipei City, Taiwan")
    @st.cache_data
    def cached_data(mtime):
        return train()
    try:
        df, model, metrics, results, n_train = cached_data(DATA.stat().st_mtime_ns)
    except (OSError, ValueError) as exc:
        st.error(f"Dataset unavailable: {exc}. Run prepare_dataset.py first.")
        st.stop()
    estimator, evaluation, about = st.tabs(["Price estimator", "Model evaluation", "Dataset & methodology"])
    with estimator:
        a,b = st.columns([1,1], gap="large")
        with a:
            st.subheader("Property details")
            with st.form("property_form"):
                age = st.slider("House age (years)", 0.0, float(np.ceil(df.age_years.max())), 10.0, 0.5)
                distance = st.slider("Distance to nearest MRT (metres)", 0, int(np.ceil(df.mrt_distance_m.max())), 500, 10)
                stores = st.slider("Nearby convenience stores", 0, int(df.stores.max()), 5)
                clicked = st.form_submit_button("Estimate price per unit area", type="primary")
            if clicked:
                st.session_state["house_result"] = (estimate(model, age, distance, stores), age, distance, stores)
        with b:
            st.subheader("Estimated valuation")
            if "house_result" in st.session_state:
                price, a1, d1, s1 = st.session_state["house_result"]
                if price < 0:
                    st.warning("Model returned a negative extrapolation; no meaningful price estimate.")
                else:
                    st.metric("Price per ping (NT$)", f"{price * 10000:,.0f}")
                    st.metric("Price per ping (NT$10,000 units)", f"{price:.2f}")
                st.caption(f"Inputs: {a1:g} years old · {d1:g} m from MRT · {s1} stores")
            else:
                st.info("Enter property details and estimate the price.")
            st.write("One ping is approximately 3.3 square metres. The model predicts a unit-area price, not a whole property's price.")
            st.warning("Historical educational demonstration only. Not a current market valuation or buying recommendation.")
    with evaluation:
        st.subheader("Hold-out model results")
        cols=st.columns(4)
        for c,label,value in zip(cols,["MAE","RMSE","R²","Test samples"],[f"{metrics[0]:.3f}",f"{metrics[1]:.3f}",f"{metrics[2]:.3f}",len(results)]):
            c.metric(label,value)
        st.caption(f"Training: {n_train} records | Test: {len(results)} records | Errors in NT$10,000 per ping")
        a,b=st.columns(2)
        with a:
            chart=px.scatter(results,x="Actual",y="Predicted",title="Actual versus predicted")
            lo=min(results.min()); hi=max(results.max())
            chart.add_shape(type="line", x0=lo,y0=lo,x1=hi,y1=hi,line=dict(dash="dash",color="#888"))
            st.plotly_chart(chart,use_container_width=True)
        with b:
            st.plotly_chart(px.scatter(df,x="mrt_distance_m",y=TARGET,color="age_years",title="Distance and unit-area price"),use_container_width=True)
    with about:
        st.subheader("Dataset and methodology")
        c1,c2,c3=st.columns(3)
        c1.metric("Properties",len(df)); c2.metric("Features",len(FEATURES)); c3.metric("Missing values",int(df.isna().sum().sum()))
        st.dataframe(df.head(15),use_container_width=True,hide_index=True)
        st.write("A linear regression model uses property age, transit distance and convenience-store count. It is trained on 80% of the dataset and evaluated on 20% (random seed 42). Historical transaction dates and location coordinates are intentionally excluded for a simple interface.")
        st.markdown("**Source:** Yeh, I. (2018). Real Estate Valuation [Dataset]. [UCI Machine Learning Repository](https://doi.org/10.24432/C5J30W). CC BY 4.0. Four selected columns retained and renamed.")
        st.write("Results from this historical district may not generalize to current prices or other locations.")

if __name__ == "__main__":
    check() if "--check" in sys.argv else main()
