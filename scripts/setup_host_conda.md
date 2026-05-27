# Host Conda Setup

Recommended environment:

```powershell
conda create -n LiteEdgeINT python=3.10.13 -y
conda activate LiteEdgeINT
python -m pip install --upgrade pip setuptools wheel
```

CPU PyTorch:

```powershell
pip install torch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 --index-url https://download.pytorch.org/whl/cpu
```

CUDA 11.8 PyTorch:

```powershell
pip install torch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 --index-url https://download.pytorch.org/whl/cu118
```

Common packages:

```powershell
pip install numpy==1.26.4 opencv-python==4.8.1.78 pillow==10.4.0 matplotlib==3.8.4 tqdm==4.66.4 scikit-learn==1.5.1 pandas==2.2.2 pyyaml==6.0.2 rich==13.7.1 click==8.1.7
pip install onnx==1.16.1 onnxsim==0.4.36 onnxruntime==1.18.1
```

CUDA ONNX Runtime test:

```powershell
pip uninstall onnxruntime -y
pip install onnxruntime-gpu==1.18.1
```

OpenVINO test:

```powershell
pip install openvino==2024.6.0
```

Verify:

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
python -c "import onnx; import onnxruntime as ort; print(ort.get_available_providers())"
```
