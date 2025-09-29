import onnxruntime as ort
from PIL import Image
import numpy as np
import argparse
import torchvision.transforms as T

def load_image(path, img_size=224):
    img = Image.open(path).convert("RGB")
    transform = T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])
    return transform(img).unsqueeze(0).numpy().astype(np.float32)

def softmax(x):
    ex = np.exp(x - np.max(x))
    return ex / ex.sum(axis=-1, keepdims=True)

def predict(onnx_path, img_path, class_names, img_size=224, threshold=0.5):
    sess = ort.InferenceSession(onnx_path)
    inp = load_image(img_path, img_size)
    out = sess.run(None, {"input": inp})[0]
    probs = softmax(out)[0]
    idx = int(np.argmax(probs))
    conf = float(probs[idx])
    label = class_names[idx]
    flag_low = conf < threshold
    return label, conf, flag_low, probs

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--img", required=True)
    parser.add_argument("--labels", required=True, help="comma-separated class names")
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    classes = args.labels.split(",")
    label, conf, low, probs = predict(args.onnx, args.img, classes, args.img_size, args.threshold)
    print(f"Predicted: {label} ({conf:.3f}) LowConfidenceFlag={low}")
