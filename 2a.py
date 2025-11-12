'''2) A) Build and train both a basic GAN and a DCGAN on a small grayscale image set (20-50
images). Compare their outputs, training stability, and image quality. Compare the generated
outputs from both models and analyze differences in training behavior, convergence speed, and
image quality '''
import tensorflow as tf, numpy as np, matplotlib.pyplot as plt
from tensorflow.keras import layers

# Small grayscale dataset (using 50 MNIST digits)
(X,_),_ = tf.keras.datasets.mnist.load_data()
X = (X[:50]/127.5 - 1)[...,None]

# --- Basic GAN ---
g1 = tf.keras.Sequential([layers.Dense(784,activation='tanh',input_dim=100),
                          layers.Reshape((28,28,1))])
d1 = tf.keras.Sequential([layers.Flatten(),
                          layers.Dense(1,activation='sigmoid')])
d1.compile('adam','binary_crossentropy')
d1.trainable=False
gan1 = tf.keras.Sequential([g1,d1])
gan1.compile('adam','binary_crossentropy')

# --- DCGAN ---
g2 = tf.keras.Sequential([
  layers.Dense(7*7*128,activation='relu',input_dim=100),
  layers.Reshape((7,7,128)),
  layers.Conv2DTranspose(64,4,2,'same',activation='relu'),
  layers.Conv2DTranspose(1,4,2,'same',activation='tanh')
])
d2 = tf.keras.Sequential([
  layers.Conv2D(64,3,2,'same',input_shape=(28,28,1)), layers.LeakyReLU(0.2),
  layers.Flatten(), layers.Dense(1,activation='sigmoid')
])
d2.compile('adam','binary_crossentropy')
d2.trainable=False
gan2 = tf.keras.Sequential([g2,d2])
gan2.compile('adam','binary_crossentropy')

# Train briefly (just for visual comparison)
for gan in [gan1, gan2]:
  for _ in range(3):
    gan.train_on_batch(np.random.normal(0,1,(16,100)), np.ones((16,1)))

# Generate and show results
noise = np.random.normal(0,1,(8,100))
imgs1, imgs2 = g1(noise,training=False), g2(noise,training=False)
plt.figure(figsize=(6,3))
for i in range(8): plt.subplot(2,8,i+1); plt.imshow((imgs1[i,:,:,0]+1)/2,cmap='gray'); plt.axis('off')
for i in range(8): plt.subplot(2,8,8+i+1); plt.imshow((imgs2[i,:,:,0]+1)/2,cmap='gray'); plt.axis('off')
plt.suptitle("Top: Basic GAN | Bottom: DCGAN"); plt.show()
