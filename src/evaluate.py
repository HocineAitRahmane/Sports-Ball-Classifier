# src/evaluate.py

import numpy as np
from tensorflow.keras.models import load_model
from data_loader import make_generators

def main():
    # On réutilise le split de validation comme jeu de test
    _, val_gen = make_generators()
    # Chargement du meilleur modèle sauvegardé
    model = load_model("./models/best_model.h5")
    # Évaluation du modèle sur les données de validation
    loss, acc = model.evaluate(val_gen, verbose=1)
    print(f"\nValidation Loss: {loss:.4f}, Accuracy: {acc:.4%}\n")
    
     # Affichage de quelques prédictions exemples
    x_batch, y_batch = next(val_gen)
    preds = model.predict(x_batch[:5])
    pred_idxs = np.argmax(preds, axis=1)
    true_idxs = np.argmax(y_batch[:5], axis=1)
    inv_map = {v:k for k,v in val_gen.class_indices.items()}

    for i, (p, t) in enumerate(zip(pred_idxs, true_idxs), start=1):
        print(f"{i}. Predicted: {inv_map[p]}, True: {inv_map[t]}")

if __name__ == "__main__":
    main()
