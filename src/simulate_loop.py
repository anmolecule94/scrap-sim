import time
import os
import csv
from infer_onnx import predict
import argparse
from glob import glob

def simulate(args):
    images = sorted(glob(os.path.join(args.frames_dir, "*.*")))
    if not images:
        print("No images found in", args.frames_dir)
        return

    os.makedirs(os.path.dirname(args.output_csv) or ".", exist_ok=True)
    # create CSV header
    with open(args.output_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "frame", "predicted_label", "confidence", "low_conf_flag"])

    classes = args.labels.split(",")
    idx = 0
    while True:
        frame = images[idx % len(images)]
        label, conf, low_flag, _ = predict(args.onnx, frame, classes, img_size=args.img_size, threshold=args.threshold)
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{ts}] Frame: {os.path.basename(frame)} -> {label} ({conf:.3f}) LowFlag={low_flag}")
        with open(args.output_csv, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([ts, os.path.basename(frame), label, f"{conf:.4f}", low_flag])
        idx += 1
        time.sleep(args.interval)
        if args.iterations and idx >= args.iterations:
            break

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames-dir", required=True, help="folder with sample frames/images")
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--output-csv", default="../results/inference_results.csv")
    parser.add_argument("--interval", type=float, default=1.0, help="seconds between frames")
    parser.add_argument("--iterations", type=int, default=0, help="0=run until stopped")
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    simulate(args)
