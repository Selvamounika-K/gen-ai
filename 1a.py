import tensorflow as tf, numpy as np, matplotlib.pyplot as plt
from sklearn.datasets import make_moons

# 1. Create synthetic dataset
X, _ = make_moons(1000, noise=0.1)
X = X.astype("float32")

# 2. Build Generator
g = tf.keras.Sequential([
    tf.keras.layers.Dense(8, activation='relu', input_dim=2),
    tf.keras.layers.Dense(2)
])

# 3. Build Discriminator
d = tf.keras.Sequential([
    tf.keras.layers.Dense(8, activation='relu', input_dim=2),
    tf.keras.layers.Dense(1, activation='sigmoid')
])
d.compile(loss='binary_crossentropy', optimizer='adam')

# 4. Combine into GAN
z = tf.keras.Input((2,))
d.trainable = False
gan = tf.keras.Model(z, d(g(z)))
gan.compile(loss='binary_crossentropy', optimizer='adam')

# 5. Train GAN
for e in range(1000):
    idx = np.random.randint(0, X.shape[0], 64)
    real = X[idx]
    noise = np.random.normal(0, 1, (64, 2))
    fake = g.predict(noise, verbose=0)
    d.train_on_batch(real, np.ones((64, 1)))
    d.train_on_batch(fake, np.zeros((64, 1)))
    gan.train_on_batch(np.random.normal(0, 1, (64, 2)), np.ones((64, 1)))

# 6. Visualize real vs generated data
noise = np.random.normal(0, 1, (500, 2))
gen = g.predict(noise, verbose=0)
plt.scatter(X[:,0], X[:,1], s=5, label='Real')
plt.scatter(gen[:,0], gen[:,1], s=5, label='Generated')
plt.legend(); plt.title("Real vs Generated Data")
plt.show()
