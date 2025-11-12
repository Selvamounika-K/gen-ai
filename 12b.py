'''B) Write a program to implement a basic Variational Autoencoder (VAE) architecture using
TensorFlow. Train the VAE model on a small set of MIDI or audio samples. Use the trained
model to generate new latent space representations'''
import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
import matplotlib.pyplot as plt

# Dummy dataset (like 64-note music vectors)
X = np.random.rand(500, 64).astype("float32")

# --- Encoder ---
inputs = layers.Input(shape=(64,))
h = layers.Dense(32, activation='relu')(inputs)
z_mean = layers.Dense(8)(h)
z_log_var = layers.Dense(8)(h)

# Reparameterization
def sampling(args):
    z_mean, z_log_var = args
    eps = tf.random.normal(shape=tf.shape(z_mean))
    return z_mean + tf.exp(0.5 * z_log_var) * eps

z = layers.Lambda(sampling)([z_mean, z_log_var])

# --- Decoder ---
decoder_input = layers.Input(shape=(8,))
d = layers.Dense(32, activation='relu')(decoder_input)
outputs = layers.Dense(64, activation='sigmoid')(d)
decoder = models.Model(decoder_input, outputs)

vae_outputs = decoder(z)
vae = models.Model(inputs, vae_outputs)

# --- Custom VAE Loss using add_metric instead of symbolic ops ---
reconstruction_loss = tf.keras.losses.binary_crossentropy(inputs, vae_outputs)
reconstruction_loss = tf.reduce_mean(reconstruction_loss) * 64
kl_loss = -0.5 * tf.reduce_mean(1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var))
vae.add_loss(reconstruction_loss + kl_loss)
vae.add_metric(reconstruction_loss, name="recon_loss")
vae.add_metric(kl_loss, name="kl_loss")
vae.compile(optimizer='adam')

vae.fit(X, epochs=15, batch_size=32, verbose=0)
print("✅ VAE training done.")
