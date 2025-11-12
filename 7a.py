'''7) A) Implement a simple GAN to generate synthetic data for augmentation. Use a small dataset
of images (e.g., 2-3 categories, or random shapes), train the GAN, and generate additional
samples. Visualize the generated images and analyze their quality.
'''
import tensorflow as tf, numpy as np, matplotlib.pyplot as plt
(X, _), _ = tf.keras.datasets.mnist.load_data()
X = (X / 127.5 - 1).reshape(-1, 28, 28, 1)

# --- Generator ---
G = tf.keras.Sequential([
    tf.keras.layers.Dense(128, input_dim=100, activation='relu'),
    tf.keras.layers.Dense(28*28, activation='tanh'),
    tf.keras.layers.Reshape((28,28,1))
])

# --- Discriminator ---
D = tf.keras.Sequential([
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid')
])
D.compile(loss='binary_crossentropy', optimizer='adam')
z = tf.keras.Input((100,))
D.trainable = False
GAN = tf.keras.Model(z, D(G(z)))
GAN.compile(loss='binary_crossentropy', optimizer='adam')

# --- Train GAN (few epochs) ---
for e in range(3):
    idx = np.random.randint(0, X.shape[0], 128)
    real, noise = X[idx], np.random.normal(0,1,(128,100))
    fake = G.predict(noise, verbose=0)
    D.train_on_batch(real, np.ones((128,1)))
    D.train_on_batch(fake, np.zeros((128,1)))
    GAN.train_on_batch(np.random.normal(0,1,(128,100)), np.ones((128,1)))

# --- Generate synthetic samples ---
noise = np.random.normal(0,1,(16,100))
imgs = (G.predict(noise, verbose=0) + 1) / 2
plt.figure(figsize=(4,4))
for i in range(16):
    plt.subplot(4,4,i+1)
    plt.imshow(imgs[i].squeeze(), cmap='gray'); plt.axis('off')
plt.show()
