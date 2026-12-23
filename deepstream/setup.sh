#!/usr/bin/env bash
# DeepStream 9.2 for this machine's TensorRT 11 and the project's Python (.venv, 3.14), no sudo. DeepStream 9.2 ships for TensorRT 10.16 + Python 3.12.
# The SDK is unpacked in $DS_HOME (default ~/.dev/deepstream) and left as it is; what this repo rebuilds goes to deepstream/lib and comes first on the paths
# (deepstream/env.sh). Why each step is needed: README.md.   Run from the repo root:  bash deepstream/setup.sh
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
B=${DS_HOME:-$HOME/.dev/deepstream}
D=$B/opt/nvidia/deepstream/deepstream-9.2
W=$ROOT/deepstream/build
L=$ROOT/deepstream/lib
PY=$ROOT/.venv/bin/python
CUDA_VER=${CUDA_VER:-$(basename "$(readlink -f /usr/local/cuda)" | sed 's/cuda-//')}
SYS=/usr/lib/x86_64-linux-gnu
mkdir -p "$B/shim" "$W" "$L/gst-plugins"

# 1. the SDK tarball (public, 1.4 GB), unpacked as it is
if [ ! -d "$D" ]; then
    curl -L -o "$B/ds.tbz2" https://github.com/NVIDIA/DeepStream/releases/download/v9.2.0/deepstream_sdk_v9.2.0_x86_64.tbz2
    tar xjf "$B/ds.tbz2" -C "$B" && rm "$B/ds.tbz2"
fi

# 2. what install.sh does as root, as symlinks: NVIDIA's libv4l2 (the nvv4l2 decoder/encoder), and the TensorRT 10 names
#    the closed libraries were linked with (the tracker only imports three C entry points that TensorRT 11 still has)
ln -sf "$D/lib/libnvv4l2.so" "$B/shim/libv4l2.so.0"
ln -sf "$D/lib/libnvv4lconvert.so" "$B/shim/libv4lconvert.so.0"
for n in nvinfer nvinfer_plugin nvonnxparser; do ln -sf "$SYS/lib$n.so.11" "$B/shim/lib$n.so.10"; done

# 3. nvinfer rebuilt from the SDK sources: its library and the logger object it hands to TensorRT against TensorRT 11 (both hold TensorRT C++
#    objects, whose layout changed), and the library plus the GStreamer plugin with a state per camera (patch_state.py)
for lib in nvdsinfer_logger nvdsinfer; do
    rm -rf "$W/$lib" && cp -r "$D/sources/libs/$lib" "$W/$lib"
    sed -i "s|-I *\.\./\.\./\.\./includes|-I $D/sources/includes -I $D/includes|" "$W/$lib/Makefile"
done
rm -rf "$W/gst-nvinfer" && cp -r "$D/sources/gst-plugins/gst-nvinfer" "$W/gst-nvinfer"
sed -i "s|-I *\.\./\.\./\.\./includes|-I $D/sources/includes -I $D/includes|; s|-I *\.\./gst-nvdspreprocess/include|-I $D/sources/gst-plugins/gst-nvdspreprocess/include|;
        s|-I *\.\./\.\./libs/nvdsinfer|-I $W/nvdsinfer|; s|-L\$(LIB_INSTALL_DIR)|-L\$(LIB_INSTALL_DIR) -L$D/lib|" "$W/gst-nvinfer/Makefile"
python3 "$ROOT/deepstream/patch_nvdsinfer.py" "$W/nvdsinfer"
python3 "$ROOT/deepstream/patch_state.py" "$W/nvdsinfer" "$W/gst-nvinfer"
for lib in nvdsinfer_logger nvdsinfer; do
    so=lib$(echo $lib | sed 's/nvdsinfer_logger/nvds_inferlogger/; s/^nvdsinfer$/nvds_infer/').so
    make -C "$W/$lib" CUDA_VER="$CUDA_VER" LIB_INSTALL_DIR="$D/lib/" -j4 > "$W/$lib.log" 2>&1 || { tail -20 "$W/$lib.log"; exit 1; }
    cp "$W/$lib/$so" "$L/$so"
done
make -C "$W/gst-nvinfer" CUDA_VER="$CUDA_VER" LIB_INSTALL_DIR="$L/" -j4 > "$W/gst-nvinfer.log" 2>&1 || { tail -20 "$W/gst-nvinfer.log"; exit 1; }
cp "$W/gst-nvinfer/libnvdsgst_infer.so" "$L/gst-plugins/"

# 4. pyservicemaker for the project's Python: the SDK only has a cp312 wheel; pybind11 3 is the first that supports 3.14
uv pip install -q --python "$PY" pybind11 pyyaml
rm -rf "$W/pysm" && cp -r "$D/service-maker/sources/python/src" "$W/pysm"
python3 "$ROOT/deepstream/patch_pyservicemaker.py" "$W/pysm"
mkdir -p "$W/dlpack/dlpack"
curl -sL -o "$W/dlpack/dlpack/dlpack.h" https://raw.githubusercontent.com/dmlc/dlpack/v1.0/include/dlpack/dlpack.h
pyc() { "$PY" -c "import sysconfig, pybind11; $1"; }
(cd "$W/pysm" && g++ -shared -fPIC -O2 -std=c++17 -DHAVE_CONFIG_H -DHAVE_X11 -Wno-deprecated-declarations -o pyservicemaker/_pydeepstream.so bindings/main.cpp \
    -Ibindings -Ibindings/docstrings -I"$(pyc 'print(pybind11.get_include())')" -I"$W/dlpack" -I"$(pyc 'print(sysconfig.get_paths()["include"])')" \
    $(pkg-config --cflags gstreamer-1.0) -I"$D/service-maker/includes" -I"$D/sources/includes" -I"$D/includes" \
    -L"$D/lib" -L"$(pyc 'print(sysconfig.get_config_var("LIBDIR"))')" -lnvds_service_maker -lnvds_service_maker_utils -lgstreamer-1.0 -lglib-2.0 -lgobject-2.0 \
    -lpython"$(pyc 'print(sysconfig.get_python_version())')" -Wl,-rpath,"$D/lib")
SP=$(pyc 'print(sysconfig.get_paths()["purelib"])')
rm -rf "$SP/pyservicemaker" && cp -r "$W/pysm/pyservicemaker" "$SP/"

# 5. the parser for the engine's output
g++ -shared -fPIC -O2 -std=c++17 -o "$L/libnvdsparse_yolo.so" "$ROOT/deepstream/nvdsparse_yolo.cpp" -I"$D/includes" -I/usr/local/cuda/include

# 6. the smart record library of nvurisrcbin (patch_smartrecord.py): the SDK's can crash between recordings and leaves holes between them
rm -rf "$W/gst-nvdssr" && cp -r "$D/sources/libs/gst-nvdssr" "$W/gst-nvdssr"
python3 "$ROOT/deepstream/patch_smartrecord.py" "$W/gst-nvdssr"
gcc -shared -fPIC -O2 -o "$L/libnvdsgst_smartrecord.so" "$W/gst-nvdssr/gst-nvdssr.c" -I"$D/includes" -DDS_VERSION='"9.2.0"' $(pkg-config --cflags --libs gstreamer-pbutils-1.0)

# 7. check
source "$ROOT/deepstream/env.sh" && rm -f "$GST_REGISTRY"
ldd -r "$L/libnvds_infer.so" "$L/gst-plugins/libnvdsgst_infer.so" "$D/lib/libnvds_nvmultiobjecttracker.so" | grep -E "not found|undefined" && exit 1
case "$(gst-inspect-1.0 nvinfer 2> /dev/null)" in *"$L/gst-plugins/libnvdsgst_infer.so"*) ;; *) echo "nvinfer is not loaded from $L"; exit 1 ;; esac
"$PY" -c "import pyservicemaker, tensorrt, sys; print('ok: pyservicemaker on Python', sys.version.split()[0], '+ TensorRT', tensorrt.__version__)"
