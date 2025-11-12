'''B) Build two versions of a character-level text generator: one using a vanilla RNN and the
other using LSTM. Train both models on the same small text corpus and compare the quality
and coherence of the generated outputs.'''
import tensorflow as tf, numpy as np

text = "deep learning is fun. ai is the future."
chars = sorted(set(text))
c2i = {c:i for i,c in enumerate(chars)}
i2c = {i:c for c,i in c2i.items()}
seq_len = 8
X, y = [], []
for i in range(len(text)-seq_len):
  X.append([c2i[c] for c in text[i:i+seq_len]])
  y.append(c2i[text[i+seq_len]])
X, y = np.array(X), np.array(y)

def build(model_type):
  RNN = tf.keras.layers.LSTM if model_type=='lstm' else tf.keras.layers.SimpleRNN
  m = tf.keras.Sequential([
      tf.keras.layers.Embedding(len(chars), 8, input_length=seq_len),
      RNN(64),
      tf.keras.layers.Dense(len(chars), activation='softmax')
  ])
  m.compile(loss='sparse_categorical_crossentropy', optimizer='adam')
  m.fit(X, y, epochs=8, verbose=0)
  return m

rnn = build('rnn')
lstm = build('lstm')

def gen_text(model, seed):
  for _ in range(40):
    x = np.array([[c2i[c] for c in seed[-seq_len:]]])
    pred = np.argmax(model.predict(x, verbose=0))
    seed += i2c[pred]
  return seed

print("\nRNN output:\n", gen_text(rnn, "deep lea"))
print("\nLSTM output:\n", gen_text(lstm, "deep lea"))
