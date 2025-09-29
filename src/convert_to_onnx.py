import torch
from model_utils import get_resnet18, load_checkpoint
import argparse
import os

def convert(args):
    device = torch.device("cpu")
    # load model skeleton
    model = get_resnet18(num_classes=args.num_classes, pretrained=False)
    load_checkpoint(model, args.pth_path, map_location=device)
    model.eval()

    dummy = torch.randn(1, 3, args.img_size, args.img_size, device=device)
    onnx_path = args.onnx_path
    os.makedirs(os.path.dirname(onnx_path) or ".", exist_ok=True)

    torch.onnx.export(
        model, dummy, onnx_path,
        input_names=["input"], output_names=["output"],
        opset_version=11,
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}}
    )
    print("Exported ONNX to", onnx_path)

    if args.torchscript_path:
        traced = torch.jit.trace(model.cpu(), dummy)
        traced.save(args.torchscript_path)
        print("Saved TorchScript to", args.torchscript_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pth-path", required=True)
    parser.add_argument("--num-classes", type=int, required=True)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--onnx-path", default="../models/model.onnx")
    parser.add_argument("--torchscript-path", default=None)
    args = parser.parse_args()
    convert(args)
