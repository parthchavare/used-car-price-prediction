import streamlit as st

from logic import (
    build_input_frame,
    get_filtered_df,
    int_number_input,
    float_number_input,
    load_data,
    load_pipeline,
    num_bounds,
    predict_price,
    unique_sorted,
)


st.set_page_config(
    page_title="Used Car Price Prediction",
    page_icon="🚗",
    layout="centered",
)

st.title("🚗 Used Car Price Prediction")
st.caption("Driven by Data. Powered by AI.")


try:
    df = load_data()
    pipeline = load_pipeline()
except Exception as e:
    st.error(f"Error loading files: {e}")
    st.stop()

st.subheader("Enter car details")

brand = st.selectbox(
    "Brand",
    options=unique_sorted(df["brand"]),
)

brand_df = df[df["brand"].astype(str) == str(brand)].copy()

model_name = st.selectbox(
    "Model",
    options=unique_sorted(brand_df["model"]),
)

model_df = get_filtered_df(df, brand, model_name)

seller_options = unique_sorted(model_df["seller_type"]) if "seller_type" in model_df.columns else []
fuel_options = unique_sorted(model_df["fuel_type"]) if "fuel_type" in model_df.columns else []
transmission_options = unique_sorted(model_df["transmission_type"]) if "transmission_type" in model_df.columns else []

age_min, age_default, age_max = num_bounds(model_df["vehicle_age"])
km_min, km_default, km_max = num_bounds(model_df["km_driven"])
mileage_min, mileage_default, mileage_max = num_bounds(model_df["mileage"])
engine_min, engine_default, engine_max = num_bounds(model_df["engine"])
power_min, power_default, power_max = num_bounds(model_df["max_power"])
seats_min, seats_default, seats_max = num_bounds(model_df["seats"])

age_min = max(0.0, age_min)
km_min = max(0.0, km_min)
mileage_min = max(0.0, mileage_min)
engine_min = max(0.0, engine_min)
power_min = max(0.0, power_min)
seats_min = max(2.0, seats_min)

col1, col2 = st.columns(2)
with col1:
    min_i, default_i, max_i = int_number_input(
        "Vehicle Age (years)",
        age_min,
        age_default,
        age_max,
        step=1,
    )
    vehicle_age = st.number_input(
        "Vehicle Age (years)",
        min_value=min_i,
        max_value=max_i,
        value=default_i,
        step=1,
    )

    min_i, default_i, max_i = int_number_input(
        "KM Driven",
        km_min,
        km_default,
        km_max,
        step=1000,
    )
    km_driven = st.number_input(
        "KM Driven",
        min_value=min_i,
        max_value=max_i,
        value=default_i,
        step=1000,
    )

    min_i, default_i, max_i = int_number_input(
        "Seats",
        seats_min,
        seats_default,
        seats_max,
        step=1,
    )
    seats = st.number_input(
        "Seats",
        min_value=min_i,
        max_value=max_i,
        value=default_i,
        step=1,
    )

with col2:
    min_f, default_f, max_f = float_number_input(
        "Mileage",
        mileage_min,
        mileage_default,
        mileage_max,
        step=0.1,
    )
    mileage = st.number_input(
        "Mileage",
        min_value=min_f,
        max_value=max_f,
        value=default_f,
        step=0.1,
    )

    min_f, default_f, max_f = float_number_input(
        "Engine (CC)",
        engine_min,
        engine_default,
        engine_max,
        step=1.0,
    )
    engine = st.number_input(
        "Engine (CC)",
        min_value=min_f,
        max_value=max_f,
        value=default_f,
        step=1.0,
    )

    min_f, default_f, max_f = float_number_input(
        "Max Power (bhp)",
        power_min,
        power_default,
        power_max,
        step=0.1,
    )
    max_power = st.number_input(
        "Max Power (bhp)",
        min_value=min_f,
        max_value=max_f,
        value=default_f,
        step=0.1,
    )

seller_type = st.selectbox(
    "Seller Type",
    options=seller_options if seller_options else unique_sorted(df["seller_type"]),
)

fuel_type = st.selectbox(
    "Fuel Type",
    options=fuel_options if fuel_options else unique_sorted(df["fuel_type"]),
)

transmission_type = st.selectbox(
    "Transmission Type",
    options=transmission_options if transmission_options else unique_sorted(df["transmission_type"]),
)


if st.button("Predict Price"):
    input_df = build_input_frame(
        brand=brand,
        model_name=model_name,
        vehicle_age=vehicle_age,
        km_driven=km_driven,
        seller_type=seller_type,
        fuel_type=fuel_type,
        transmission_type=transmission_type,
        mileage=mileage,
        engine=engine,
        max_power=max_power,
        seats=seats,
    )

    try:
        pred_price = predict_price(pipeline, input_df)

        st.success(f"Predicted Price: ₹{pred_price:,.0f}")

        with st.expander("Input Summary"):
            st.dataframe(input_df, use_container_width=True)

        if model_name.lower() in ["z4", "x5", "x3", "x1"] and pred_price < 1500000:
            st.warning(
                "This prediction looks unusually low for a luxury model. The dataset likely has limited examples for this car."
            )

    except Exception as e:
        st.error(f"Prediction failed: {e}")


st.markdown("---")
st.caption("Built by Parth Chavare")