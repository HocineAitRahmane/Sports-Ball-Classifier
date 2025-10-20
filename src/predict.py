# src/gui_predict.py

import os
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array, load_img
from config import IMG_HEIGHT, IMG_WIDTH
from data_loader import make_generators

class BallClassifierApp:
    def __init__(self, root):
        self.root = root
        root.title("Sports Ball Classifier")

        # Charger modele et mapping des classes
        self.model = load_model("./models/best_model.h5")
        _, val_gen = make_generators()
        self.inv_map = {v:k for k,v in val_gen.class_indices.items()}

        # Bouton pour ouvrir un fichier
        self.btn_open = tk.Button(root, text="Choisir une image…", command=self.open_image)
        self.btn_open.pack(pady=10)

        # Label pour afficher l'image
        self.lbl_image = tk.Label(root)
        self.lbl_image.pack()

        # Label pour afficher le résultat
        self.lbl_result = tk.Label(root, text="", font=("Arial", 14))
        self.lbl_result.pack(pady=10)

    def open_image(self):
        filetypes = [("Images JPEG", "*.jpg;*.jpeg"), ("PNG", "*.png"), ("Tous", "*.*")]
        path = filedialog.askopenfilename(title="Sélectionnez une image", filetypes=filetypes)
        if not path:
            return

        try:
            # Prétraitement identique à l'entraînement
            img = load_img(path, target_size=(IMG_HEIGHT, IMG_WIDTH))
            arr = img_to_array(img) / 255.0
            arr = np.expand_dims(arr, axis=0)

            preds = self.model.predict(arr)[0]
            idx  = np.argmax(preds)
            label = self.inv_map[idx]
            score = preds[idx] * 100

            # Afficher l'image originale (non redimensionnée) dans le GUI
            pil = Image.open(path)
            pil.thumbnail((300,300))  # Ajuster la taille d'affichage
            tk_img = ImageTk.PhotoImage(pil)
            self.lbl_image.configure(image=tk_img)
            self.lbl_image.image = tk_img

            # Afficher la prédiction
            self.lbl_result.configure(text=f"Prédiction : {label} ({score:.1f} %)")

        except Exception as e:
            messagebox.showerror("Erreur", f"Impossible de traiter l'image :\n{e}")

if __name__ == "__main__":
    # Vérifier que la fenêtre principale est lancée
    root = tk.Tk()
    app = BallClassifierApp(root)
    root.mainloop()
