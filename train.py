import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from model import EncoderCNN, DecoderTransformer
from utils import CocoDataset, collate_fn, Vocabulary

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Hyperparameters
embed_size = 512
num_heads = 8
num_layers = 6
batch_size = 32
num_epochs = 10
learning_rate = 1e-4

# Load Vocabulary + Dataset
vocab = Vocabulary()
train_dataset = CocoDataset("data/captions_train.json", vocab)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)

# Models
encoder = EncoderCNN(embed_size).to(device)
decoder = DecoderTransformer(embed_size, len(vocab), num_heads, num_layers).to(device)

criterion = nn.CrossEntropyLoss(ignore_index=vocab.stoi["<PAD>"])
params = list(decoder.parameters()) + list(encoder.fc.parameters()) + list(encoder.bn.parameters())
optimizer = optim.Adam(params, lr=learning_rate)

# Training Loop
for epoch in range(num_epochs):
    for i, (imgs, captions) in enumerate(train_loader):
        imgs, captions = imgs.to(device), captions.to(device)
        features = encoder(imgs)
        outputs = decoder(features, captions[:-1])  # teacher forcing
        loss = criterion(outputs.reshape(-1, outputs.shape[2]), captions[1:].reshape(-1))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if i % 100 == 0:
            print(f"Epoch [{epoch}/{num_epochs}], Step [{i}], Loss: {loss.item():.4f}")

torch.save({"encoder": encoder.state_dict(), "decoder": decoder.state_dict()}, "models/caption_model.pth")
