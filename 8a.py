''' 8) A) Train a Variational Autoencoder (VAE) on a small dataset of images and generate
additional samples. Visualize the quality of the generated data and examine how well it
complements the original data distribution.
'''
import tensorflow as tf
from tensorflow.keras import layers, Model
import numpy as np
import matplotlib.pyplot as plt

# Load data
(x_train, _), _ = tf.keras.datasets.mnist.load_data()
x_train = x_train.astype("float32") / 255.0
x_train = np.expand_dims(x_train, -1)

latent_dim = 2

# Encoder
inp = layers.Input(shape=(28,28,1))
x = layers.Flatten()(inp)
x = layers.Dense(128, activation='relu')(x)
z_mean = layers.Dense(latent_dim)(x)
z_log_var = layers.Dense(latent_dim)(x)

def sample_latent(args):
    z_mean, z_log_var = args
    eps = tf.random.normal(shape=tf.shape(z_mean))
    return z_mean + tf.exp(0.5 * z_log_var) * eps

z = layers.Lambda(sample_latent)([z_mean, z_log_var])
encoder = Model(inp, [z_mean, z_log_var, z])

# Decoder
latent_in = layers.Input(shape=(latent_dim,))
x = layers.Dense(128, activation='relu')(latent_in)
x = layers.Dense(28*28, activation='sigmoid')(x)
out = layers.Reshape((28,28,1))(x)
decoder = Model(latent_in, out)

# VAE
class VAE(Model):
    def __init__(self, encoder, decoder):
        super(VAE, self).__init__()
        self.encoder = encoder
        self.decoder = decoder

    def train_step(self, data):
        with tf.GradientTape() as tape:
            z_mean, z_log_var, z = self.encoder(data)
            reconstruction = self.decoder(z)
            recon_loss = tf.reduce_mean(
                tf.reduce_sum(tf.keras.losses.binary_crossentropy(data, reconstruction), axis=(1,2))
            )
            kl_loss = -0.5 * tf.reduce_mean(1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var))
            total_loss = recon_loss + kl_loss
        grads = tape.gradient(total_loss, self.trainable_weights)
        self.optimizer.apply_gradients(zip(grads, self.trainable_weights))
        return {"loss": total_loss}

vae = VAE(encoder, decoder)
vae.compile(optimizer='adam')
vae.fit(x_train, epochs=3, batch_size=128, verbose=1)

# Generate samples
z_sample = np.random.normal(size=(10, latent_dim))
generated = decoder.predict(z_sample)

plt.figure(figsize=(10,2))
for i in range(10):
    plt.subplot(1,10,i+1)
    plt.imshow(generated[i].squeeze(), cmap='gray')
    plt.axis('off')
plt.show()
