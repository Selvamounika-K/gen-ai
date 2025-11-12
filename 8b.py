''' B) Train a classifier (e.g., CNN) using the dataset augmented with samples generated from a
VAE or GAN. Compare the performance of the classifier trained on augmented data against
one trained on the original datase
'''
(x_train2, y_train2), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
x_train2 = x_train2[..., np.newaxis]/255.0
x_test = x_test[..., np.newaxis]/255.0

# Generate synthetic data using decoder
z_new = np.random.normal(size=(1000, latent_dim))
vae_images = decoder.predict(z_new)
vae_labels = np.random.randint(0,10,1000)

# CNN Model
cnn = tf.keras.Sequential([
    layers.Conv2D(16, (3,3), activation='relu', input_shape=(28,28,1)),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(10, activation='softmax')
])
cnn.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

# Train on original data
cnn.fit(x_train2[:5000], y_train2[:5000], epochs=2, batch_size=128, verbose=1)
orig_acc = cnn.evaluate(x_test, y_test, verbose=0)[1]

# Train on augmented data
x_aug = np.concatenate([x_train2[:5000], vae_images])
y_aug = np.concatenate([y_train2[:5000], vae_labels])
cnn.fit(x_aug, y_aug, epochs=2, batch_size=128, verbose=1)
aug_acc = cnn.evaluate(x_test, y_test, verbose=0)[1]

print(f"Accuracy on Original Data: {orig_acc:.3f}")
print(f"Accuracy on VAE-Augmented Data: {aug_acc:.3f}")
