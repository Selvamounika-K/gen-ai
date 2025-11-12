#Using a trained GAN on synthetic data, interpolate between two random noise vectors and
#generate samples along the path. Visualize the transition to observe how smoothly the generator
#maps the latent space to outputs
import numpy as np, matplotlib.pyplot as plt

# Pick two random latent vectors
z1, z2 = np.random.normal(0, 1, (2, 2))

# Create interpolated points
alphas = np.linspace(0, 1, 10)
z_interp = np.array([z1*(1-a)+z2*a for a in alphas])

# Generate samples using the trained generator 'g' from Part A
samples = g.predict(z_interp, verbose=0)

# Plot interpolation path
plt.scatter(samples[:,0], samples[:,1], c=range(10), cmap='plasma')
plt.title("Interpolation in Latent Space")
plt.show()
