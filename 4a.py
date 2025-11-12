'''4) A) Train a word-level RNN model on a simple custom text (e.g., a few manually written
sentences). Implement training with and without teacher forcing, and compare the loss curves
and sample outputs from both approaches.
'''
import tensorflow as tf, numpy as np
text = "machine learning is fun and useful. deep learning powers ai."
words = text.lower().split()
vocab = sorted(set(words))
w2i = {w:i for i,w in enumerate(vocab)}
i2w = {i:w for w,i in w2i.items()}

seq_len = 4
X, y = [], []
for i in range(len(words)-seq_len):
  X.append([w2i[w] for w in words[i:i+seq_len]])
  y.append(w2i[words[i+seq_len]])
X, y = np.array(X), np.array(y)

def train_model(teacher_forcing=True):
  model = tf.keras.Sequential([
      tf.keras.layers.Embedding(len(vocab), 8, input_length=seq_len),
      tf.keras.layers.SimpleRNN(32, return_sequences=False),
      tf.keras.layers.Dense(len(vocab), activation='softmax')
  ])
  model.compile(loss='sparse_categorical_crossentropy', optimizer='adam')
  for e in range(15):
    if teacher_forcing:
      model.fit(X, y, epochs=1, verbose=0)
    else:
      preds = np.argmax(model.predict(X, verbose=0),1)
      noisy_y = np.where(np.random.rand(len(y))<0.2, preds, y)
      model.fit(X, noisy_y, epochs=1, verbose=0)
  return model

m_tf = train_model(True)
m_ntf = train_model(False)

def gen(model, seed):
  out = seed.split()
  for _ in range(6):
    x = np.array([[w2i[w] for w in out[-seq_len:]]])
    pred = np.argmax(model.predict(x, verbose=0))
    out.append(i2w[pred])
  return " ".join(out)

print("\nWith Teacher Forcing:", gen(m_tf, "machine learning is fun"))
print("Without Teacher Forcing:", gen(m_ntf, "machine learning is fun"))
