'''3) A) Implement a character-level RNN using TensorFlow. Use a small custom text file (e.g.,
a few paragraphs of Shakespeare or any user-defined string) as training data. Train the model
to predict the next character given a sequence of previous characters, and generate new text
from a seed string'''
import tensorflow as tf, numpy as np

# Small custom text
text = "hello world. this is a simple rnn demo."
chars = sorted(set(text))
c2i = {c:i for i,c in enumerate(chars)}
i2c = {i:c for c,i in c2i.items()}

seq_len = 10
X, y = [], []
for i in range(len(text)-seq_len):
  X.append([c2i[c] for c in text[i:i+seq_len]])
  y.append(c2i[text[i+seq_len]])
X, y = np.array(X), np.array(y)

# RNN model
model = tf.keras.Sequential([
  tf.keras.layers.Embedding(len(chars), 8, input_length=seq_len),
  tf.keras.layers.SimpleRNN(64),
  tf.keras.layers.Dense(len(chars), activation='softmax')
])
model.compile(loss='sparse_categorical_crossentropy', optimizer='adam')
model.fit(X, y, epochs=10, verbose=0)

# Generate text
seed = "hello wor"
for _ in range(50):
  x = np.array([[c2i[c] for c in seed[-seq_len:]]])
  pred = np.argmax(model.predict(x, verbose=0))
  seed += i2c[pred]
print("Generated Text:\n", seed)
