#!/bin/sh
# OpenCV with only what the server needs: core and imgproc. The wheel on PyPI brings its own
# FFmpeg and OpenSSL for videos, which nothing here uses and which have known vulnerabilities.
#
#   sh build_opencv.sh FOLDER    puts one wheel into FOLDER
#
# Needs: cmake, ninja, a C++ compiler, the header files of Python and zlib, and a "python" with numpy 2 and "wheel".
set -eu
VERSION=5.0.0.93
URL=https://files.pythonhosted.org/packages/1d/99/76b7c80252aa83c1af16393454aafd125a0287101afe8deb0a6821af0e30/opencv_python_headless-$VERSION.tar.gz
SHA256=b82f9831daab90b725c7c1ee1b36cb5732c367096ac76d119e64e14eb70d5f3c

mkdir -p "$1"
OUT=$(cd "$1" && pwd)
WORK=$(mktemp -d)
cd "$WORK"
python -c 'import sys, urllib.request; urllib.request.urlretrieve(*sys.argv[1:])' "$URL" source.tar.gz
echo "$SHA256  source.tar.gz" | sha256sum -c -
tar -xzf source.tar.gz
SOURCE=$WORK/opencv_python_headless-$VERSION/opencv

cmake -S "$SOURCE" -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$WORK/other" \
    -DBUILD_LIST=core,imgproc,python3 -DBUILD_SHARED_LIBS=OFF \
    -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_opencv_apps=OFF \
    -DWITH_IPP=OFF -DWITH_FFMPEG=OFF -DWITH_GSTREAMER=OFF -DWITH_V4L=OFF -DWITH_OPENCL=OFF -DWITH_ITT=OFF \
    -DWITH_JPEG=OFF -DWITH_PNG=OFF -DWITH_TIFF=OFF -DWITH_WEBP=OFF -DWITH_OPENJPEG=OFF -DWITH_JASPER=OFF \
    -DWITH_OPENEXR=OFF -DWITH_AVIF=OFF -DWITH_PROTOBUF=OFF -DWITH_FLATBUFFERS=OFF -DWITH_LAPACK=OFF \
    -DPYTHON3_EXECUTABLE="$(command -v python)" -DOPENCV_SKIP_PYTHON_LOADER=ON \
    -DOPENCV_PYTHON3_INSTALL_PATH="$WORK/wheel"
cmake --build build --target install
# OpenCV builds its own copy of a library that it does not find. No scan sees such a copy.
if ls build/3rdparty/lib/*.a 2>/dev/null; then
    echo "Stop: OpenCV has built in the libraries above. Install their header files, or switch them off." >&2
    exit 1
fi

# The wheel has the name and the version of the one on PyPI: so pip does not bring that one,
# and a vulnerability scan finds OpenCV.
INFO=wheel/opencv_python_headless-$VERSION.dist-info
mkdir -p "$INFO/licenses"
cp "$SOURCE/LICENSE" "$INFO/licenses/"
printf 'Metadata-Version: 2.1\nName: opencv-python-headless\nVersion: %s\nSummary: OpenCV, only core and imgproc, built for shrew-server\nLicense: Apache-2.0\nRequires-Dist: numpy>=2\n' "$VERSION" > "$INFO/METADATA"
printf 'Wheel-Version: 1.0\nGenerator: build_opencv.sh\nRoot-Is-Purelib: false\nTag: %s\n' \
    "$(python -c 'import sys, sysconfig; v = "cp%d%d" % sys.version_info[:2]; print(v, v, sysconfig.get_platform().replace("-", "_").replace(".", "_"), sep="-")')" > "$INFO/WHEEL"
ls -l wheel
python -m wheel pack wheel --dest-dir "$OUT"
cd / && rm -r "$WORK"
