import nltk
import json
import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms
import os

class Vocabulary:
    def __init__(self, freq_threshold=5):
        self.itos = {0:"<PAD>", 1:"<SOS>", 2:"<EOS>", 3:"<UNK>"}
        self.stoi = {v:k for k,v in self.itos.items()}
        self.freq_threshold = freq_threshold

    def __len__(self):
        return len(self.itos)

    def tokenizer(self, text):
        return nltk.word_tokenize(text.lower())

    def build_vocab(self, sentences):
        frequencies = {}
        idx = 4
        for sentence in sentences:
            for word in self.tokenizer(sentence):
                frequencies[word] = frequencies.get(word, 0) + 1
                if frequencies[word] == self.freq_threshold:
                    self.stoi[word] = idx
                    self.itos[idx] = word
                    idx += 1

    def numericalize(self, text):
        return [
            self.stoi.get(word, self.stoi["<UNK>"]) for word in self.tokenizer(text)
        ]

class CocoDataset(Dataset):
    def __init__(self, captions_file, vocab, transform=None):
        self.data = json.load(open(captions_file, "r"))["annotations"]
        self.vocab = vocab
        self.transform = transform or transforms.Compose([
            transforms.Resize((224,224)),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        ann = self.data[idx]
        img = Image.open(os.path.join("data/images", ann["image_id"] + ".jpg")).convert("RGB")
        img = self.transform(img)
        caption = [self.vocab.stoi["<SOS>"]]
        caption += self.vocab.numericalize(ann["caption"])
        caption.append(self.vocab.stoi["<EOS>"])
        return img, torch.tensor(caption)

def collate_fn(batch):
    imgs, caps = zip(*batch)
    imgs = torch.stack(imgs, 0)
    lengths = [len(c) for c in caps]
    padded = torch.nn.utils.rnn.pad_sequence(caps, batch_first=False, padding_value=0)
    return imgs, padded
