import streamlit as st
import joblib
import medicines

st.title("Parkinson Disease Detection from Voice")

st.write("Upload voice sample to detect Parkinson disease")

# Load trained model
model = joblib.load("model/trained_model.pkl")

# Upload file
uploaded_file = st.file_uploader("Upload Voice File", type=["wav"])

if uploaded_file is not None:

    st.audio(uploaded_file)

    st.write("Analyzing voice features...")

    # Temporary sample features (for now)
    sample = [[119.992, 157.302, 74.997, 0.00784, 0.00007,
               0.00370, 0.00554, 0.01109, 0.04374, 0.426,
               0.02182, 0.03130, 0.02971, 0.06545,
               0.02211, 21.033, 0.414783, 0.815285,
               -4.813031, 0.266482, 2.301442, 0.284654]]

    prediction = model.predict(sample)

    if prediction[0] == 1:

        st.error("Parkinson Disease Detected")

        st.subheader("Suggested Medicines")

        medicines_list = [
            "Levodopa",
            "Carbidopa",
            "Pramipexole",
            "Ropinirole",
            "Selegiline"
        ]

        for med in medicines_list:
            st.write("- ", med)

    else:
        st.success("Healthy Voice Detected")