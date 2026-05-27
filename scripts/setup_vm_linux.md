# VM Linux Setup

The Linux VM should use system tools directly. Conda is not required.

Check the basics:

```bash
python3 --version
pip3 --version
gcc --version
g++ --version
cmake --version
gdb --version
git --version
```

If CMake is missing, install it. The VSCode CMake extension is not the same thing as system CMake.

```bash
sudo apt update
sudo apt install -y cmake build-essential gdb git
```

Full base dependencies:

```bash
sudo apt update
sudo apt install -y \
  build-essential cmake ninja-build gdb git wget curl unzip pkg-config \
  python3 python3-pip python3-dev docker.io
```

Python tools:

```bash
pip3 install --user numpy==1.26.4 onnx==1.16.1 onnxsim==0.4.36 protobuf==4.25.3 pyyaml==6.0.2 click==8.1.7 rich==13.7.1 pandas==2.2.2 matplotlib==3.8.4
```

gem5 dependencies:

```bash
sudo apt install -y \
  scons m4 zlib1g zlib1g-dev libprotobuf-dev protobuf-compiler \
  libgoogle-perftools-dev libboost-all-dev
```

Check existing external tools:

```bash
cd /path/to/gem5
./build/ARM/gem5.opt --version

cd /path/to/quant-tool
ls
cmake --version
```
