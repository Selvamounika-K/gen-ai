'''10) A) Train a VAE on normal data. For each test instance, calculate the Euclidean distance
between its latent representation and the normal data's latent representations. Classify instances
as anomalous if the distance exceeds a threshold.
'''
import tensorflow as tf, numpy as np
from sklearn.metrics import pairwise_distances

# Dummy data
x_train = np.random.normal(0,1,(100,10))
x_test = np.vstack([np.random.normal(0,1,(10,10)), np.random.normal(3,1,(5,10))])

# Encoder & decoder
inp = tf.keras.Input(shape=(10,))
h = tf.keras.layers.Dense(8, activation='relu')(inp)
z_mean = tf.keras.layers.Dense(2)(h)
encoder = tf.keras.Model(inp, z_mean)

decoder = tf.keras.Sequential([tf.keras.layers.Input(shape=(2,)), tf.keras.layers.Dense(10)])
vae = tf.keras.Model(inp, decoder(z_mean))
vae.compile(optimizer='adam', loss='mse')
vae.fit(x_train, x_train, epochs=10, verbose=0)

# Latent embeddings
z_train, z_test = encoder.predict(x_train), encoder.predict(x_test)

# Euclidean distance check
dist = pairwise_distances(z_test, z_train).mean(axis=1)
thresh = np.mean(dist) + 2*np.std(dist)
anomalies = dist > thresh

print("Anomalies Detected:", np.sum(anomalies), "/", len(x_test))
