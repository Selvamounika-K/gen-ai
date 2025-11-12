'''11) A) Implement a GAN to generate target domain samples from source domain data. Train
and visualize the generated target domain samples.
'''
import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
import matplotlib.pyplot as plt

# Load MNIST (small dataset)
(X, _), (_, _) = tf.keras.datasets.mnist.load_data()
X = X.astype("float32") / 255.0
X = np.expand_dims(X, -1)  # shape (28, 28, 1)

# Generator
def build_generator():
    model = models.Sequential([
        layers.Input(shape=(100,)),
        layers.Dense(7*7*128),
        layers.LeakyReLU(0.2),
        layers.Reshape((7, 7, 128)),
        layers.Conv2DTranspose(64, 4, strides=2, padding='same'),
        layers.LeakyReLU(0.2),
        layers.Conv2DTranspose(1, 4, strides=2, padding='same', activation='sigmoid')
    ])
    return model

# Discriminator
def build_discriminator():
    model = models.Sequential([
        layers.Input(shape=(28, 28, 1)),
        layers.Conv2D(64, 4, strides=2, padding='same'),
        layers.LeakyReLU(0.2),
        layers.Conv2D(128, 4, strides=2, padding='same'),
        layers.LeakyReLU(0.2),
        layers.Flatten(),
        layers.Dense(1, activation='sigmoid')
    ])
    model.compile(loss='binary_crossentropy', optimizer='adam')
    return model

# Build & compile
D = build_discriminator()
G = build_generator()

# Combine GAN (Generator + Discriminator)
D.trainable = False
z = layers.Input(shape=(100,))
img = G(z)
validity = D(img)
GAN = models.Model(z, validity)
GAN.compile(loss='binary_crossentropy', optimizer='adam')

# Train briefly
for epoch in range(200):
    idx = np.random.randint(0, X.shape[0], 32)
    real = X[idx]
    noise = np.random.normal(0, 1, (32, 100))
    fake = G.predict(noise, verbose=0)

    # Train discriminator
    D.train_on_batch(real, np.ones((32, 1)))
    D.train_on_batch(fake, np.zeros((32, 1)))

    # Train generator
    GAN.train_on_batch(noise, np.ones((32, 1)))

# Generate samples
noise = np.random.normal(0, 1, (9, 100))
gen_imgs = G.predict(noise, verbose=0)

# Display
plt.figure(figsize=(6,6))
for i in range(9):
    plt.subplot(3,3,i+1)
    plt.imshow(gen_imgs[i,:,:,0], cmap='gray')
    plt.axis('off')
plt.show()
