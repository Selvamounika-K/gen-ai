''' B) Implement a PyTorch Encoder that maps a musical sequence (length L) to a latent space
(dimension D) and a reparameterize function to sample from the resulting Gaussian
distribution.
'''
import torch, torch.nn as nn

class Encoder(nn.Module):
    def __init__(self, L=50, D=16):
        super().__init__()
        self.fc1 = nn.Linear(L, 32)
        self.fc_mu = nn.Linear(32, D)
        self.fc_logvar = nn.Linear(32, D)

    def reparameterize(self, mu, logvar):
        eps = torch.randn_like(mu)
        return mu + torch.exp(0.5 * logvar) * eps

    def forward(self, x):
        h = torch.relu(self.fc1(x))
        mu, logvar = self.fc_mu(h), self.fc_logvar(h)
        z = self.reparameterize(mu, logvar)
        return z, mu, logvar

# Example
enc = Encoder()
x = torch.randn(1, 50)
z, mu, logvar = enc(x)
print("Latent vector shape:", z.shape)
