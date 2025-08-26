from flask import Flask, request, jsonify
import torch
from model import EncoderCNN, DecoderTransformer
from utils import Vocabulary
from PIL import Image
from torchvision import transforms

app = Flask(__name__)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
checkpoint = torch.load("models/caption_model.pth", map_location=device)

vocab = Vocabulary()
encoder = EncoderCNN().to(device)
decoder = DecoderTransformer(512, len(vocab)).to(device)
encoder.load_state_dict(checkpoint["encoder"])
decoder.load_state_dict(checkpoint["decoder"])
encoder.eval()
decoder.eval()

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

def generate_caption(image, max_len=20):
    with torch.no_grad():
        feature = encoder(image.unsqueeze(0).to(device))
        caption = [vocab.stoi["<SOS>"]]
        for _ in range(max_len):
            cap_tensor = torch.tensor(caption).unsqueeze(1).to(device)
            outputs = decoder(feature, cap_tensor)
            predicted = outputs.argmax(2)[-1].item()
            caption.append(predicted)
            if predicted == vocab.stoi["<EOS>"]:
                break
        return " ".join([vocab.itos[idx] for idx in caption[1:-1]])

@app.route("/caption", methods=["POST"])
def caption_image():
    file = request.files["image"]
    image = Image.open(file).convert("RGB")
    image = transform(image)
    caption = generate_caption(image)
    return jsonify({"caption": caption})

if __name__ == "__main__":
    app.run(debug=True)
