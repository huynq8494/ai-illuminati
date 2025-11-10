import torch
import torch.onnx
import onnxruntime as ort
import numpy as np
from torchvision import transforms
from face_alignment import align
from backbones import get_model
import sys
import os

def convert_model_to_onnx():
    """Convert PyTorch model to ONNX format"""
    # Model configuration
    model_name = "edgeface_xs_gamma_06"
    checkpoint_path = f'checkpoints/{model_name}.pt'
    onnx_path = f'checkpoints/{model_name}.onnx'

    # Load PyTorch model
    print("Loading PyTorch model...")
    model = get_model(model_name)
    model.load_state_dict(torch.load(checkpoint_path, map_location='cpu'))
    model.eval()

    # Create dummy input (typical face image size after alignment is 112x112)
    dummy_input = torch.randn(1, 3, 112, 112)

    # Export to ONNX
    print(f"Converting model to ONNX format: {onnx_path}")
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=11,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        }
    )

    print(f"Model successfully converted to {onnx_path}")
    return onnx_path

def verify_onnx_model(onnx_path, test_image_path=None):
    """Verify ONNX model produces similar results to PyTorch model"""
    model_name = "edgeface_xs_gamma_06"
    checkpoint_path = f'checkpoints/{model_name}.pt'

    # Load PyTorch model
    print("Loading PyTorch model for verification...")
    pytorch_model = get_model(model_name)
    pytorch_model.load_state_dict(torch.load(checkpoint_path, map_location='cpu'))
    pytorch_model.eval()

    # Load ONNX model
    print("Loading ONNX model...")
    ort_session = ort.InferenceSession(onnx_path)

    # Preprocessing transform
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])

    if test_image_path and os.path.exists(test_image_path):
        print(f"Testing with real image: {test_image_path}")
        # Use real image
        aligned = align.get_aligned_face(test_image_path)
        test_input = transform(aligned).unsqueeze(0)
    else:
        print("Using dummy input for verification...")
        # Use dummy input
        test_input = torch.randn(1, 3, 112, 112)

    # Get PyTorch model output
    with torch.no_grad():
        pytorch_output = pytorch_model(test_input)

    # Get ONNX model output
    onnx_input = {ort_session.get_inputs()[0].name: test_input.numpy()}
    onnx_output = ort_session.run(None, onnx_input)[0]

    # Compare outputs
    pytorch_embedding = pytorch_output.cpu().numpy()
    onnx_embedding = onnx_output

    print(f"PyTorch output shape: {pytorch_embedding.shape}")
    print(f"ONNX output shape: {onnx_embedding.shape}")

    # Calculate difference
    diff = np.abs(pytorch_embedding - onnx_embedding)
    max_diff = np.max(diff)
    mean_diff = np.mean(diff)

    print(f"Max difference: {max_diff}")
    print(f"Mean difference: {mean_diff}")

    # Check if models are equivalent
    tolerance = 1e-5
    if max_diff < tolerance:
        print("✅ ONNX model verification PASSED - outputs are equivalent!")
    else:
        print("❌ ONNX model verification FAILED - outputs differ significantly!")

    return max_diff < tolerance

def compare_with_two_images(onnx_path, img_path_1, img_path_2):
    """Compare two images using ONNX model (similar to test.py functionality)"""
    print(f"Comparing images using ONNX model...")
    print(f"Image 1: {img_path_1}")
    print(f"Image 2: {img_path_2}")

    # Load ONNX model
    ort_session = ort.InferenceSession(onnx_path)

    # Preprocessing transform
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])

    # Process first image
    aligned1 = align.get_aligned_face(img_path_1)
    input1 = transform(aligned1).unsqueeze(0)
    onnx_input1 = {ort_session.get_inputs()[0].name: input1.numpy()}
    embedding1 = ort_session.run(None, onnx_input1)[0]

    # Process second image
    aligned2 = align.get_aligned_face(img_path_2)
    input2 = transform(aligned2).unsqueeze(0)
    onnx_input2 = {ort_session.get_inputs()[0].name: input2.numpy()}
    embedding2 = ort_session.run(None, onnx_input2)[0]

    # Calculate distance
    distance = np.linalg.norm(embedding2 - embedding1)
    print(f"L2 distance between embeddings: {distance}")

    return distance

def main():
    if len(sys.argv) < 2:
        print("Usage: python my_convert2onnx.py <command> [image_path_1] [image_path_2]")
        print("Commands:")
        print("  convert - Convert PyTorch model to ONNX")
        print("  verify [model_path] [image_path] - Verify ONNX model against PyTorch model")
        print("  compare image_path_1 image_path_2 - Compare two images using ONNX model")
        return

    command = sys.argv[1]

    if command == "convert":
        onnx_path = convert_model_to_onnx()
        print(f"Conversion complete. ONNX model saved at: {onnx_path}")

    elif command == "verify":
        if len(sys.argv) > 3:
            onnx_path = sys.argv[2]
            test_image = sys.argv[3]
        else:
            onnx_path = 'checkpoints/edgeface_xs_gamma_06.onnx'
            if not os.path.exists(onnx_path):
                print(f"ONNX model not found at {onnx_path}. Please run conversion first.")
                return
            test_image = sys.argv[2] if len(sys.argv) > 2 else None

        verify_onnx_model(onnx_path, test_image)

    elif command == "compare":
        if len(sys.argv) < 4:
            print("Please provide two image paths for comparison")
            return

        onnx_path = 'checkpoints/edgeface_xs_gamma_06.onnx'
        if not os.path.exists(onnx_path):
            print(f"ONNX model not found at {onnx_path}. Please run conversion first.")
            return

        img_path_1 = sys.argv[2]
        img_path_2 = sys.argv[3]
        compare_with_two_images(onnx_path, img_path_1, img_path_2)

    else:
        print(f"Unknown command: {command}")

if __name__ == "__main__":
    main()
