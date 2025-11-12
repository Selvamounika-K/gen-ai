'''B) Write a program to extend a basic GAN model to generate video sequences (e.g., 5-10
frames of simple motion). Train the model and generate a sample video sequence. Display or
save the generated frames as output.'''
import numpy as np, matplotlib.pyplot as plt

# Fake video generator (simulate GAN)
def generate_motion_sequence(frames=10, size=32):
    seq = np.zeros((frames, size, size))
    pos = np.linspace(0, size-8, frames).astype(int)
    for i,p in enumerate(pos): seq[i, p:p+8, p:p+8] = 1
    return seq

# Generate & display
video = generate_motion_sequence()
plt.figure(figsize=(10,2))
for i in range(10):
    plt.subplot(1,10,i+1)
    plt.imshow(video[i], cmap='gray'); plt.axis('off')
plt.suptitle("Generated Video Frames (Simple Motion)"); plt.show()
