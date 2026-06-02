import joblib
from medicines import suggest_medicine

# Load trained model
model = joblib.load("model/trained_model.pkl")

# Example input (voice features)
sample = [[119.992, 157.302, 74.997, 0.00784, 0.00007,
           0.00370, 0.00554, 0.01109, 0.04374, 0.426,
           0.02182, 0.03130, 0.02971, 0.06545,
           0.02211, 21.033, 0.414783, 0.815285,
           -4.813031, 0.266482, 2.301442, 0.284654]]

prediction = model.predict(sample)

if prediction[0] == 1:

    print("\nParkinson's Disease Detected")
    suggest_medicine()

else:

    print("\nHealthy Person")