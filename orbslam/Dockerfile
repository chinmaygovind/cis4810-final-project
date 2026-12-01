# ORB-SLAM3 (monocular, no viewer) for the REV 11 baseline. Build: docker build -t orbslam3 orbslam
# Run:   cd data/rev11/orb/may12 && docker run --rm -u $(id -u):$(id -g) -v "$PWD":/seq -w /seq orbslam3 \
#          /ORB_SLAM3/Examples/Monocular/mono_tum /ORB_SLAM3/Vocabulary/ORBvoc.txt /seq/cam.yaml /seq > orb.log   (~1 h; scored by eval_traj.orb)
FROM ubuntu:22.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake git ca-certificates \
    libeigen3-dev libopencv-dev libglew-dev libgl1-mesa-dev libboost-serialization-dev libssl-dev python3 && rm -rf /var/lib/apt/lists/*
RUN git clone --depth 1 --branch v0.8 https://github.com/stevenlovegrove/Pangolin.git /Pangolin && cd /Pangolin && \
    cmake -B build -DBUILD_EXAMPLES=OFF -DBUILD_TESTS=OFF -DBUILD_TOOLS=OFF -DBUILD_PANGOLIN_PYTHON=OFF && cmake --build build -j4 && cmake --install build
RUN git clone --depth 1 https://github.com/UZ-SLAMLab/ORB_SLAM3.git /ORB_SLAM3 && cd /ORB_SLAM3 && \
    sed -i 's/++11/++14/g' CMakeLists.txt && \
    sed -i 's/ORB_SLAM3::System::MONOCULAR,true/ORB_SLAM3::System::MONOCULAR,false/' Examples/Monocular/mono_tum.cc && \
    sed -i 's/SLAM.SaveKeyFrameTrajectoryTUM("KeyFrameTrajectory.txt");/&\n    SLAM.SaveTrajectoryEuRoC("CameraTrajectory.txt");\n    SLAM.SaveKeyFrameTrajectoryEuRoC("KeyFrameTrajectoryBiggestMap.txt");/' Examples/Monocular/mono_tum.cc && \
    sed -i 's/make -j/make -j4/' build.sh && ./build.sh
ENV LD_LIBRARY_PATH=/usr/local/lib:/ORB_SLAM3/lib:/ORB_SLAM3/Thirdparty/DBoW2/lib:/ORB_SLAM3/Thirdparty/g2o/lib
WORKDIR /ORB_SLAM3
