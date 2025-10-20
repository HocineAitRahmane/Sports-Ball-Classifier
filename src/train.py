# src/train.py

import os
import matplotlib.pyplot as plt
from tensorflow.keras.callbacks import ModelCheckpoint
from data_loader import make_generators
from model import build_cnn

def plot_history(history, out_path="training_plot.png"):
    plt.figure(figsize=(12,4))

    # Accuracy
    plt.subplot(1,2,1)
    plt.plot(history.history['accuracy'], label='train_acc')
    plt.plot(history.history['val_accuracy'], label='val_acc')
    plt.title("Accuracy")
    plt.legend()

    # Loss
    plt.subplot(1,2,2)
    plt.plot(history.history['loss'], label='train_loss')
    plt.plot(history.history['val_loss'], label='val_loss')
    plt.title("Loss")
    plt.legend()

    plt.savefig(out_path)
    plt.close()

def main():
    train_gen, val_gen = make_generators()
    model = build_cnn()
    # save best only by val_accuracy
    checkpoint = ModelCheckpoint(
        filepath="./models/best_model.h5",
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1
    )
    history = model.fit(
        train_gen,
        epochs=15,
        validation_data=val_gen,
        callbacks=[checkpoint]
    )
    plot_history(history)
    print("Training complete. Best model saved to ./models/best_model.h5")
    
if __name__ == "__main__":
    main()
