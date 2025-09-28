from data_loader import load_data
from model import build_model
from tensorflow.keras.callbacks import ModelCheckpoint

train_csv = "../data/sign_mnist_train.csv"
test_csv = "../data/sign_mnist_test.csv"

X_train, y_train, X_test, y_test = load_data(train_csv, test_csv)

model = build_model()
model.summary()

checkpoint = ModelCheckpoint("../models/cnn_model.h5", save_best_only=True, monitor='val_accuracy', mode='max')
model.fit(X_train, y_train, epochs=10, validation_data=(X_test, y_test), callbacks=[checkpoint])
