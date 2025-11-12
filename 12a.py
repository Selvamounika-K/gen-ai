''' 12) A) Write a program to generate novel music sequences by sampling from the latent space
of the trained VAE. Convert the generated latent vectors back into music sequences (e.g., MIDI
or simple waveforms) and play or visualize the output.

'''
import matplotlib.pyplot as plt

# Sample from latent space (8-dim)
z_samples = np.random.normal(size=(10, 8))
gen_sequences = decoder.predict(z_samples)

# Visualize as "music pattern" (heatmap)
plt.imshow(gen_sequences, aspect='auto', cmap='magma')
plt.title("Generated Music Sequences (Feature Heatmap)")
plt.xlabel("Sequence Length"); plt.ylabel("Sample Index")
plt.show()
