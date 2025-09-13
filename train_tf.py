import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from sklearn.metrics import accuracy_score, classification_report
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt


def get_data_generators(data_dir, batch_size=32, target_size=(150, 150)):
    """
    Create data generators with augmentation for training and validation/test
    """
    # Data augmentation for training
    train_datagen = keras.preprocessing.image.ImageDataGenerator(
        rescale=1. / 255,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        brightness_range=[0.9, 1.1],
        zoom_range=0.1,
        fill_mode='nearest'
    )

    # Validation and test data (only rescaling)
    val_test_datagen = keras.preprocessing.image.ImageDataGenerator(rescale=1. / 255)

    # Train generator
    train_generator = train_datagen.flow_from_directory(
        os.path.join(data_dir, "train"),
        target_size=target_size,
        batch_size=batch_size,
        class_mode='binary',
        color_mode='grayscale',
        shuffle=True
    )

    # Validation generator
    val_generator = val_test_datagen.flow_from_directory(
        os.path.join(data_dir, "val"),
        target_size=target_size,
        batch_size=batch_size,
        class_mode='binary',
        color_mode='grayscale',
        shuffle=False
    )

    # Test generator
    test_generator = val_test_datagen.flow_from_directory(
        os.path.join(data_dir, "test"),
        target_size=target_size,
        batch_size=batch_size,
        class_mode='binary',
        color_mode='grayscale',
        shuffle=False
    )

    # Get class information
    classes = list(train_generator.class_indices.keys())
    class_counts = np.bincount(train_generator.classes)

    return train_generator, val_generator, test_generator, classes, class_counts


def build_efficient_cnn(input_shape=(150, 150, 1), num_classes=2):
    """
    Build an efficient CNN with depthwise separable convolutions
    """
    model = models.Sequential([
        # Initial conv with small filters
        layers.Conv2D(16, (3, 3), activation='relu', input_shape=input_shape),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        # Depthwise separable convolutions
        layers.SeparableConv2D(32, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        layers.SeparableConv2D(64, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        layers.SeparableConv2D(64, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.5),

        # Very small dense layers
        layers.Dense(32, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation='softmax')
    ])

    return model


def train_model(model, train_generator, val_generator, class_weights, args):
    """
    Train the model with callbacks
    """
    # Compile the model
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=args["lr"]),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    # Callbacks
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            os.path.join(args["out_dir"], "best_model.h5"),
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        keras.callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=8,
            restore_best_weights=True,
            verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1
        )
    ]

    # Train the model
    history = model.fit(
        train_generator,
        epochs=args["epochs"],
        validation_data=val_generator,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1,
        batch_size=args["batch_size"]
    )

    return history


def evaluate_model(model, test_generator, classes):
    """
    Evaluate the model on test data
    """
    # Get predictions
    test_preds = model.predict(test_generator, verbose=0)
    test_preds_classes = np.argmax(test_preds, axis=1)
    test_true_classes = test_generator.classes

    # Calculate metrics
    accuracy = accuracy_score(test_true_classes, test_preds_classes)
    report = classification_report(test_true_classes, test_preds_classes,
                                   target_names=classes)

    return accuracy, report, test_preds_classes, test_true_classes


def main():
    args = {
        "data_dir": "chest_xray",
        "out_dir": "models",
        "batch_size": 16,
        "epochs": 15,
        "lr": 1e-3
    }

    # Create output directory
    os.makedirs(args["out_dir"], exist_ok=True)

    # Get data generators with smaller image size
    train_gen, val_gen, test_gen, classes, class_counts = get_data_generators(
        args["data_dir"], args["batch_size"], target_size=(150, 150)
    )

    print("Class counts:", dict(zip(classes, class_counts)))

    # Compute class weights
    class_weights = compute_class_weight(
        'balanced',
        classes=np.unique(train_gen.classes),
        y=train_gen.classes
    )
    class_weights = dict(enumerate(class_weights))
    print("Class weights:", class_weights)


    print("Building efficient CNN model...")
    model = build_efficient_cnn(input_shape=(150, 150, 1), num_classes=len(classes))

    model.summary()

    # Calculate total parameters
    total_params = model.count_params()
    print(f"Total parameters: {total_params:,} ({total_params / 1e6:.2f}M)")

    # Train model
    print("Starting training...")
    history = train_model(model, train_gen, val_gen, class_weights, args)

    # Load best model
    best_model_path = os.path.join(args["out_dir"], "best_model.h5")
    if os.path.exists(best_model_path):
        model = keras.models.load_model(best_model_path)
        print(f"Loaded best model from {best_model_path}")

    # Evaluate on test data
    accuracy, report, preds, true_labels = evaluate_model(model, test_gen, classes)

    print(f"\nTest Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(report)

    # Save final model
    final_model_path = os.path.join(args["out_dir"], "final_model.h5")
    model.save(final_model_path)
    print(f"Final model saved to {final_model_path}")

    # Plot training history
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(args["out_dir"], 'training_history.png'))
    plt.show()


if __name__ == "__main__":
    main()