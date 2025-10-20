# src/data_loader.py
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from config import DATA_DIR, IMG_HEIGHT, IMG_WIDTH, BATCH_SIZE, VALIDATION_SPLIT

def make_generators():
    #Normalisation
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=VALIDATION_SPLIT,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True
    )
    # training generator
    train_gen = train_datagen.flow_from_directory(
        DATA_DIR,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training',
        shuffle=True
    )
    # validation generator
    val_gen = train_datagen.flow_from_directory(
        DATA_DIR,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation',
        shuffle=False
    )
    return train_gen, val_gen

