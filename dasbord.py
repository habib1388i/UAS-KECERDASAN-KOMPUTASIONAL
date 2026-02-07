import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("dataset_bantuan_sosial_ann.csv")

X = data[['Penghasilan', 'Jumlah_Tanggungan', 'Kondisi_Rumah']]
y = data['Layak_Bantuan']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ANN Model
model = MLPClassifier(
    hidden_layer_sizes=(4,),
    activation='relu',
    max_iter=1000,
    random_state=42
)

# Training
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Akurasi Model:", accuracy)

# Loss graph
plt.plot(model.loss_curve_)
plt.title("Training Loss ANN - Bantuan Sosial")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.show()
