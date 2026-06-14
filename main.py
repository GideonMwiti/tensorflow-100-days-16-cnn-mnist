import os
# Suppress TensorFlow logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

def main():
    print("====================================================")
    print("Project 16: CNN for Handwritten Digit Recognition (MNIST)")
    print("Goal: Classify handwritten digits using a Convolutional Neural Network")
    print("====================================================\n")

    # 1. Load and Preprocess MNIST dataset
    print("Loading MNIST dataset...")
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

    print(f"Original train shape: {x_train.shape} | Original test shape: {x_test.shape}")

    # Scale pixel values to [0.0, 1.0] and cast to float32
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0

    # CNNs expect 4D inputs: [BatchSize, Height, Width, Channels]
    # Add a channel dimension for grayscale (1 channel)
    x_train = np.expand_dims(x_train, axis=-1)
    x_test = np.expand_dims(x_test, axis=-1)

    print(f"Processed train shape: {x_train.shape} | Processed test shape: {x_test.shape}\n")

    # 2. Build the Convolutional Neural Network (CNN)
    print("Building CNN architecture...")
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(28, 28, 1)),
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu'),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dense(10, activation='softmax')
    ])

    model.summary()

    # 3. Compile the Model
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    # Setup Early Stopping
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=3,
        restore_best_weights=True,
        verbose=1
    )

    # Custom progress logger callback
    class ProgressCallback(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            epoch_num = epoch + 1
            if epoch_num % 2 == 0 or epoch_num == 1:
                print(f"Epoch {epoch_num:2d} - "
                      f"loss: {logs['loss']:.4f} - acc: {logs['accuracy']:.4f} | "
                      f"val_loss: {logs['val_loss']:.4f} - val_acc: {logs['val_accuracy']:.4f}")

    # 4. Train the Model
    epochs = 10
    print("\nStarting CNN training with Early Stopping...")
    history = model.fit(
        x_train, y_train,
        validation_split=0.15,
        epochs=epochs,
        batch_size=128,
        verbose=0,
        callbacks=[early_stop, ProgressCallback()]
    )
    stopped_epoch = len(history.epoch)
    print(f"Training completed. Stopped at epoch: {stopped_epoch}\n")

    # 5. Evaluate on Test Set
    print("Evaluating model performance on test set...")
    eval_results = model.evaluate(x_test, y_test, verbose=0)
    print("--- CNN Model Performance ---")
    print(f"Test Loss (Crossentropy): {eval_results[0]:.4f}")
    print(f"Test Accuracy:           {eval_results[1]*100:.2f}%\n")

    # 6. Generate Predictions for Showcase
    predictions = model.predict(x_test, verbose=0)
    pred_labels = np.argmax(predictions, axis=1)

    # 7. Visualization
    print("Generating training performance and prediction curves...")
    
    # 3-Panel Layout: [Loss Curve] [Accuracy Curve] [Inference Samples]
    fig = plt.figure(figsize=(18, 6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.2])

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])

    # Plot 1: Loss curves
    ax1.plot(history.history['loss'], label='Train Loss', color='#1a73e8', linewidth=2, linestyle=':')
    ax1.plot(history.history['val_loss'], label='Val Loss', color='#d93025', linewidth=2.5)
    ax1.axvline(x=stopped_epoch-1, color='#5f6368', linestyle='--', label=f'Best Epoch ({stopped_epoch})')
    ax1.set_title('Loss Curve', fontsize=14, fontweight='bold', pad=10)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Sparse Categorical Crossentropy Loss', fontsize=12)
    ax1.grid(True, linestyle='--', alpha=0.5)
    ax1.legend(fontsize=11)

    # Plot 2: Accuracy curves
    ax2.plot(history.history['accuracy'], label='Train Accuracy', color='#1e8e3e', linewidth=2, linestyle=':')
    ax2.plot(history.history['val_accuracy'], label='Val Accuracy', color='#e37400', linewidth=2.5)
    ax2.axvline(x=stopped_epoch-1, color='#5f6368', linestyle='--', label=f'Best Epoch ({stopped_epoch})')
    ax2.set_title('Accuracy Curve', fontsize=14, fontweight='bold', pad=10)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy', fontsize=12)
    ax2.grid(True, linestyle='--', alpha=0.5)
    ax2.legend(fontsize=11)
    ax2.set_ylim(0.9, 1.01)

    # Plot 3: Showcase of 12 test predictions
    ax3.axis('off')
    ax3.set_title('CNN Sample Test Predictions', fontsize=14, fontweight='bold', pad=15)

    # Draw 3 rows by 4 columns of images
    for idx in range(12):
        r = idx // 4
        c = idx % 4
        
        inset_ax = ax3.inset_axes([c * 0.25, 1.0 - (r + 1) * 0.33, 0.22, 0.28])
        # Display image (squeeze dimension for 2D plot)
        inset_ax.imshow(x_test[idx].squeeze(), cmap='binary')
        inset_ax.axis('off')
        
        p = pred_labels[idx]
        t = y_test[idx]
        color = '#1e8e3e' if p == t else '#d93025'
        
        inset_ax.text(14, 32, f"P: {p} | T: {t}", color=color, fontsize=9, ha='center', fontweight='bold')

    plt.tight_layout()
    script_dir = os.path.dirname(os.path.abspath(__file__))
    plot_path = os.path.join(script_dir, 'cnn_mnist_results.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"Visualization saved to: {plot_path}")
    print("====================================================")

if __name__ == "__main__":
    main()
