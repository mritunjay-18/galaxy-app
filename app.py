import streamlit as st
import pandas as pd
import numpy as np
import joblib

try:
    package = joblib.load('galaxy_model_package.joblib')
    model = package['model']
    imputer = package['imputer']
    scaler = package['scaler']
    columns = package['columns']
except FileNotFoundError:
    st.error("Model package file not found. Make sure 'galaxy_model_package.joblib' is in the same directory.")
    st.stop()
except Exception as e:
    st.error(f"Error loading model package: {e}")
    st.stop()

st.set_page_config(page_title="Galaxy Morphology Classifier", layout="wide")
st.title("Galaxy Morphology Classifier 🌌")
st.write("This app predicts whether a galaxy is **Elliptical** or **Spiral** based on its visual features. Adjust the sliders for some of the features to see the prediction.")

col1, col2 = st.columns([1, 1])

with col1:
    st.header("Input Features")
    
    t06_odd = st.slider(
        't06_odd_a14_yes_debiased (Vote for "Is it an odd shape?")',
        min_value=0.0, max_value=1.0, value=0.1, step=0.01
    )
    
    t08_ring = st.slider(
        't08_odd_feature_a19_ring_debiased (Vote for "Does it have a ring?")',
        min_value=0.0, max_value=1.0, value=0.05, step=0.01
    )
    
    t08_lens = st.slider(
        't08_odd_feature_a20_lens_or_arc_debiased (Vote for "Lens or arc?")',
        min_value=0.0, max_value=1.0, value=0.05, step=0.01
    )
    
    t08_disturbed = st.slider(
        't08_odd_feature_a21_disturbed_debiased (Vote for "Is it disturbed?")',
        min_value=0.0, max_value=1.0, value=0.05, step=0.01
    )
    
    t09_bulge_shape = st.slider(
        't09_bulge_shape_a25_rounded_debiased (Vote for "Rounded bulge shape?")',
        min_value=0.0, max_value=1.0, value=0.1, step=0.01
    )

if st.button("Classify Galaxy", type="primary"):
    median_values = imputer.statistics_
    galaxy_data = dict(zip(columns, median_values))
    
    galaxy_data['t06_odd_a14_yes_debiased'] = t06_odd
    galaxy_data['t08_odd_feature_a19_ring_debiased'] = t08_ring
    galaxy_data['t08_odd_feature_a20_lens_or_arc_debiased'] = t08_lens
    galaxy_data['t08_odd_feature_a21_disturbed_debiased'] = t08_disturbed
    galaxy_data['t09_bulge_shape_a25_rounded_debiased'] = t09_bulge_shape

    input_df = pd.DataFrame([galaxy_data], columns=columns)
    input_imputed = imputer.transform(input_df)
    input_scaled = scaler.transform(input_imputed)
    
    prediction = model.predict(input_scaled)
    prediction_proba = model.predict_proba(input_scaled)

    with col2:
        st.header("Prediction Result")
        
        prob = prediction_proba[0][prediction[0]]
        
        if prediction[0] == 0:
            st.success("Predicted: **Elliptical**")
            st.image(
                "https://upload.wikimedia.org/wikipedia/commons/thumb/0/00/A_nearby_elliptical_galaxy_M60.jpg/640px-A_nearby_elliptical_galaxy_M60.jpg",
                caption="Example of an Elliptical Galaxy"
            )
        else:
            st.info("Predicted: **Spiral**")
            st.image(
                "https://upload.wikimedia.org/wikipedia/commons/thumb/c/c5/M101_hires_STScI-PRC2006-10a.jpg/640px-M101_hires_STScI-PRC2006-10a.jpg",
                caption="Example of a Spiral Galaxy"
            )
            
        st.write(f"Confidence: **{prob*100:.2f}%**")
        st.subheader("Raw Prediction Data:")
        st.write(f"Class: {prediction[0]}")
        st.write(f"Probabilities (0=Elliptical, 1=Spiral): {prediction_proba[0]}")
