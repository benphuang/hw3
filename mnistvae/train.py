#add proper libraries
from pathlib import Path

from mnistvae import mnist, vae

input_dim = 784
latent_dim = 2

def loss_function(recon_x, x, mu, logvar):
    #*add 

#*you can change the hyperparameters
batch_size = 64
learning_rate = 1e-3
epochs = 50



transform = transforms.ToTensor()
train_dataset =mnist.MNIST(split="train",transform=transform)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)


model = vae.VAE(*)
optimizer = #*add

# Training loop
for epoch in range(epochs):
    for batch_idx, (data, _) in enumerate(train_loader):
        data = data.view(-1, input_dim)
        #*add
        


model_dir = Path(__file__).resolve().parent / "model"
model_dir.mkdir(parents=True, exist_ok=True)
torch.save(model.state_dict(), model_dir / "VAE.pt")

