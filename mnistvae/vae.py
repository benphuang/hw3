
import torch
import torch.nn as nn


class VAE(nn.Module):
    def __init__(self,):
        super(VAE, self).__init__()

        # encoder 
        
        # decoder
     
    def encoder(self, x):

    def decoder(self, x):
        
    def reparameterization(self, mean, var):
        return z

    def forward(self, x):
        mean, logvar = self.encoder(x)
        z = self.reparameterization(mean, logvar)
        x_hat = self.decode(z)
        return x_hat, mean, logvar
    
