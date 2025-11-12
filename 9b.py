'''B) Use the trained VAE to reconstruct both normal and anomalous instances from a small test
dataset. Calculate the reconstruction error for each instance and identify potential anomalies
based on high reconstruction errors. Visualize the reconstruction error for both normal
and anomalous data.'''
import tensorflow as tf, numpy as np, matplotlib.pyplot as plt

# Dummy test data: normal(0,1) and anomalous(3,1)
x_normal = np.random.normal(0,1,(50,10))
x_anom = np.random.normal(3,1,(10,10))
x_test = np.vstack([x_normal, x_anom])

# Simple VAE-like autoencoder
inp = tf.keras.Input(shape=(10,))
enc = tf.keras.layers.Dense(4, activation='relu')(inp)
dec = tf.keras.layers.Dense(10, activation='sigmoid')(enc)
ae = tf.keras.Model(inp, dec)
ae.compile(optimizer='adam', loss='mse')
ae.fit(x_normal, x_normal, epochs=20, verbose=0)

# Reconstruction & errors
recons = ae.predict(x_test)
errors = np.mean((x_test - recons)**2, axis=1)

# Visualize errors
plt.plot(errors, 'o-'); plt.axhline(y=np.mean(errors)+2*np.std(errors), color='r')
plt.title("Reconstruction Error (High = Anomaly)")
plt.show()
