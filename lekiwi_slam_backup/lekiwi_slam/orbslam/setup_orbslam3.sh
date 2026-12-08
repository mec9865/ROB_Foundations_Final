#!/usr/bin/env bash
# Build Pangolin + ORB-SLAM3 on Ubuntu 20.04 / 22.04 and add our two programs
# (mono_live, mono_pipe). Safe to re-run: it skips clones that exist, re-copies our
# sources and rebuilds.
#
#   bash setup_orbslam3.sh             # builds into ~/slam_ws
#   WS=/some/dir JOBS=2 bash setup_orbslam3.sh   # JOBS=2 if the laptop has < 8 GB RAM
#
# Result:  $WS/ORB_SLAM3/Examples/Monocular/mono_live
#          $WS/ORB_SLAM3/Examples/Monocular/mono_pipe
#          $WS/ORB_SLAM3/Vocabulary/ORBvoc.txt
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS="${WS:-$HOME/slam_ws}"
JOBS="${JOBS:-$(nproc)}"

# Build with the system toolchain, not conda's. A LeRobot conda env can ship CMake 4.x,
# which failed to find the system OpenGL and rejects the old cmake_minimum_required()
# in ORB-SLAM3's Thirdparty libs. Drop every conda directory from PATH for this script.
CONDA_ROOT=""
[ -n "${CONDA_EXE:-}" ] && CONDA_ROOT="$(dirname "$(dirname "$CONDA_EXE")")"
for root in "${CONDA_PREFIX:-}" "$CONDA_ROOT"; do
  [ -n "$root" ] || continue
  PATH="$(printf '%s' "$PATH" | tr ':' '\n' | awk -v r="$root" 'index($0, r) != 1' | paste -sd: -)"
done
export PATH
unset CONDA_PREFIX CMAKE_PREFIX_PATH
export CMAKE_POLICY_VERSION_MINIMUM=3.5   # harmless on CMake 3.x; needed if CMake 4 is used
# GCC 13+ (Ubuntu 24.04) no longer pulls in <cstdint> transitively; Pangolin v0.8 relied
# on that ("'uint8_t' was not declared"). Force it into every C++ file. CMake reads CXXFLAGS
# only on a fresh configure, so a failed build dir must be deleted before re-running.
export CXXFLAGS="${CXXFLAGS:-} -include cstdint"

echo "== Installing system packages"
sudo apt-get update
sudo apt-get install -y build-essential cmake git pkg-config \
  libeigen3-dev libopencv-dev libboost-serialization-dev libboost-dev libssl-dev \
  libglew-dev libgl1-mesa-dev libgl-dev libopengl-dev libglx-dev libegl1-mesa-dev libepoxy-dev libwayland-dev libxkbcommon-dev wayland-protocols \
  python3-dev python3-pip python3-venv \
  gstreamer1.0-tools gstreamer1.0-plugins-good gstreamer1.0-plugins-base gstreamer1.0-libav v4l-utils

mkdir -p "$WS"
cd "$WS"

echo "== Pangolin v0.8"
if [ ! -d Pangolin ]; then
  git clone --branch v0.8 --depth 1 https://github.com/stevenlovegrove/Pangolin.git
fi
# A build dir configured by a different cmake (e.g. conda's) can't be reused.
if [ -f Pangolin/build/CMakeCache.txt ] && \
   { ! grep -qx "CMAKE_COMMAND:INTERNAL=$(command -v cmake)" Pangolin/build/CMakeCache.txt || \
     ! grep -q "include cstdint" Pangolin/build/CMakeCache.txt; }; then
  rm -rf Pangolin/build
fi
cmake -S Pangolin -B Pangolin/build -DCMAKE_BUILD_TYPE=Release -DBUILD_EXAMPLES=OFF -DBUILD_TESTS=OFF
cmake --build Pangolin/build -j"$JOBS"
sudo cmake --install Pangolin/build
sudo ldconfig

echo "== ORB-SLAM3"
if [ ! -d ORB_SLAM3 ]; then
  git clone https://github.com/UZ-SLAMLab/ORB_SLAM3.git
fi
cd ORB_SLAM3

# Known build fixes for newer Ubuntu / GCC. Each sed is a no-op if already applied.
sed -i 's/-std=c++11/-std=c++14/g' CMakeLists.txt
sed -i 's/find_package(OpenCV 4.4)/find_package(OpenCV 4 REQUIRED)/' CMakeLists.txt   # Ubuntu 20.04 has 4.2, 22.04 has 4.5
sed -i 's/std::pair<const KeyFrame\*, g2o::Sim3>/std::pair<KeyFrame* const, g2o::Sim3>/g' include/LoopClosing.h  # GCC 11 allocator error
sed -i 's/^make -j$/make -j'"$JOBS"'/' build.sh   # unlimited -j can run out of RAM

# Our programs.
cp "$HERE/mono_live.cc" "$HERE/mono_pipe.cc" "$HERE/lekiwi_export.h" Examples/Monocular/
if ! grep -q "lekiwi additions" CMakeLists.txt; then
  cat >> CMakeLists.txt <<'EOF'

# >>> lekiwi additions
add_executable(mono_live Examples/Monocular/mono_live.cc)
target_link_libraries(mono_live ${PROJECT_NAME})
add_executable(mono_pipe Examples/Monocular/mono_pipe.cc)
target_link_libraries(mono_pipe ${PROJECT_NAME})
set_target_properties(mono_live mono_pipe PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/Examples/Monocular)
# <<< lekiwi additions
EOF
fi

chmod +x build.sh
./build.sh

for b in Examples/Monocular/mono_live Examples/Monocular/mono_pipe Vocabulary/ORBvoc.txt; do
  if [ ! -e "$b" ]; then echo "!! missing $WS/ORB_SLAM3/$b -- check the build output above"; exit 1; fi
done
echo
echo "== Done. ORB_SLAM3_DIR=$WS/ORB_SLAM3"
echo "   Rebuild only our programs after editing them:"
echo "   cp $HERE/*.cc $HERE/*.h $WS/ORB_SLAM3/Examples/Monocular/ && make -C $WS/ORB_SLAM3/build -j$JOBS mono_live mono_pipe"
