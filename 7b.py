'''B) Train a simple classifier (e.g., a CNN) on a small dataset augmented with synthetic samples
from a GAN. Compare the classifier's performance (accuracy, loss) on the augmented dataset
versus the original dataset.'''
import tensorflow as tf, numpy as np

# Load small dataset
(X_train, y_train), (X_test, y_test) = tf.keras.datasets.mnist.load_data()
X_train, X_test = X_train[..., None]/255.0, X_test[..., None]/255.0

# --- Simple CNN Classifier ---
def make_cnn():
    m = tf.keras.Sequential([
        tf.keras.layers.Conv2D(16,3,activation='relu',input_shape=(28,28,1)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(10,activation='softmax')
    ])
    m.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['acc'])
    return m

# --- Assume G is the trained generator from part (A) ---
# If not available, define a simple one just to simulate augmentation
G = tf.keras.Sequential([
    tf.keras.layers.Dense(128, input_dim=100, activation='relu'),
    tf.keras.layers.Dense(28*28, activation='tanh'),
    tf.keras.layers.Reshape((28,28,1))
])

# --- Generate synthetic samples ---
noise = np.random.normal(0,1,(1000,100))
fake_imgs = (G.predict(noise, verbose=0)+1)/2
fake_labels = np.random.randint(0,10,1000)

# --- Train CNNs with and without GAN augmentation ---
cnn1, cnn2 = make_cnn(), make_cnn()
cnn1.fit(X_train[:2000], y_train[:2000], epochs=3, verbose=0)
cnn2.fit(np.concatenate([X_train[:2000],fake_imgs]), 
         np.concatenate([y_train[:2000],fake_labels]), epochs=3, verbose=0)

print("Without GAN Aug:", cnn1.evaluate(X_test[:1000], y_test[:1000], verbose=0))
print("With GAN Aug:", cnn2.evaluate(X_test[:1000], y_test[:1000], verbose=0))
