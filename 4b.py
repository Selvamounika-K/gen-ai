'''B) Using a trained character-level or word-level RNN model, implement beam search decoding
(beam width = 2 or 3) and compare it with greedy decoding. Generate and evaluate sample
outputs from the same seed input using both strategies.'''

import numpy as np

# dummy softmax predictions for simplicity
probs = np.array([
  [0.6,0.3,0.1],
  [0.2,0.7,0.1],
  [0.5,0.4,0.1]
])  # each row = next-step probs over 3 words

vocab = ["a","b","c"]

# Greedy decoding
greedy = [vocab[np.argmax(p)] for p in probs]

# Beam search (width=2)
beam = [("",1.0)]
for step in probs:
  new_beam = []
  for prefix,score in beam:
    for i,p in enumerate(step):
      new_beam.append((prefix+vocab[i],score*p))
  beam = sorted(new_beam,key=lambda x:x[1],reverse=True)[:2]

print("Greedy:", "".join(greedy))
print("Beam Search:", beam[0][0])
