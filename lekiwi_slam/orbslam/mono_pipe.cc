// mono_pipe: ORB-SLAM3 (monocular) driven over stdin/stdout by a Python program.
//
// Usage:
//   mono_pipe VOCAB SETTINGS OUTDIR [viewer] [mapstream=N] [trackstream]
//     viewer        open ORB-SLAM3's Pangolin viewer
//     mapstream=N   every N frames, send the current map points (MAP line, below)
//     trackstream   every frame that tracks OK, send the points tracked IN THAT FRAME (TRK line, below)
//
// Protocol (binary in, text out):
//   stdin,  per frame:  8-byte little-endian double timestamp (seconds, strictly increasing)
//                       followed by WIDTH*HEIGHT bytes of 8-bit grayscale image (row-major).
//                       WIDTH/HEIGHT come from Camera.width/height in SETTINGS.
//   stdout: "READY <W> <H>"                         once, after the vocabulary is loaded
//           "MAP <n> x1 y1 z1 ... xn yn zn"         only with mapstream=N: every N frames, once
//                                                   points exist, BEFORE that frame's POSE line.
//                                                   All valid map points so far, world frame,
//                                                   SLAM units (same set as map_points.ply).
//           "TRK <n> x1 y1 z1 ... xn yn zn"         only with trackstream: every frame whose state is OK,
//                                                   BEFORE that frame's POSE line (after MAP, if any).
//                                                   The map points matched in THIS frame (still valid),
//                                                   world frame, SLAM units. Used to measure objects.
//           "POSE <seq> <state> <mapChanged> <nPoints> tx ty tz qw qx qy qz"   once per frame
//                                                   (camera-to-world pose, Twc)
//           "DONE <nMapPoints>"                     after stdin closes and results are saved
//
// state: -1 SYSTEM_NOT_READY, 0 NO_IMAGES_YET, 1 NOT_INITIALIZED, 2 OK, 3 RECENTLY_LOST, 4 LOST
//
// All of ORB-SLAM3's own log output is redirected to stderr, so stdout only carries the
// lines above. When stdin closes, it writes OUTDIR/map_points.ply,
// and OUTDIR/KeyFrameTrajectory.txt, then exits. (SaveTrajectoryTUM does not support
// monocular; the Python side logs every frame pose itself.)

#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>

#include <opencv2/core.hpp>

#include "System.h"
#include "lekiwi_export.h"

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "usage: mono_pipe VOCAB SETTINGS OUTDIR [viewer] [mapstream=N] [trackstream]\n";
        return 1;
    }
    const std::string vocab = argv[1], settings = argv[2], outdir = argv[3];
    bool viewer = false;
    long mapEvery = 0;  // 0 = never send MAP lines
    bool trackStream = false;  // send TRK lines (points tracked in the current frame)
    for (int i = 4; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "viewer") {
            viewer = true;
        } else if (a.rfind("mapstream=", 0) == 0) {
            mapEvery = std::max(0L, std::atol(a.c_str() + 10));
        } else if (a == "trackstream") {
            trackStream = true;
        } else {
            std::cerr << "unknown option " << a << "\n";
            return 1;
        }
    }

    cv::FileStorage fs(settings, cv::FileStorage::READ);
    if (!fs.isOpened()) { std::cerr << "cannot open settings " << settings << "\n"; return 1; }
    const int W = (int)fs["Camera.width"], H = (int)fs["Camera.height"];
    const double fx = (double)fs["Camera1.fx"];
    fs.release();
    if (W <= 0 || H <= 0 || fx <= 0) {
        std::cerr << "settings file is missing Camera.width/height or Camera1.fx is 0 -- fill in your calibration\n";
        return 1;
    }

    // Keep the real stdout for our protocol, and send everything else written to
    // std::cout / printf (ORB-SLAM3's logging) to stderr instead.
    const int protoFd = dup(STDOUT_FILENO);
    dup2(STDERR_FILENO, STDOUT_FILENO);
    FILE* proto = fdopen(protoFd, "w");
    if (!proto) { std::cerr << "fdopen failed\n"; return 1; }

    ORB_SLAM3::System SLAM(vocab, settings, ORB_SLAM3::System::MONOCULAR, viewer);
    std::fprintf(proto, "READY %d %d\n", W, H);
    std::fflush(proto);

    cv::Mat frame(H, W, CV_8UC1);
    const size_t nBytes = (size_t)W * (size_t)H;
    lekiwi::MapPointCollector cloud;
    bool everTracked = false;
    long seq = 0;
    double ts = 0.0;

    while (true) {
        if (std::fread(&ts, sizeof(double), 1, stdin) != 1) break;
        if (std::fread(frame.data, 1, nBytes, stdin) != nBytes) break;

        const Sophus::SE3f Tcw = SLAM.TrackMonocular(frame, ts);
        const int state = SLAM.GetTrackingState();
        const auto tracked = SLAM.GetTrackedMapPoints();
        size_t nPts = 0;
        for (auto* p : tracked)
            if (p) ++nPts;
        if (state == 2) {
            everTracked = true;
            cloud.add(tracked);
        }
        const int mapChanged = SLAM.MapChanged() ? 1 : 0;

        if (mapEvery > 0 && seq % mapEvery == 0 && everTracked) {
            const std::vector<Eigen::Vector3f> pts = cloud.snapshot();
            std::fprintf(proto, "MAP %zu", pts.size());
            for (const auto& v : pts) std::fprintf(proto, " %.4f %.4f %.4f", v.x(), v.y(), v.z());
            std::fputc('\n', proto);
        }

        if (trackStream && state == 2) {
            std::vector<Eigen::Vector3f> now;
            now.reserve(nPts);
            for (auto* p : tracked)
                if (p && !p->isBad()) now.push_back(p->GetWorldPos());
            std::fprintf(proto, "TRK %zu", now.size());
            for (const auto& v : now) std::fprintf(proto, " %.4f %.4f %.4f", v.x(), v.y(), v.z());
            std::fputc('\n', proto);
        }

        const Sophus::SE3f Twc = Tcw.inverse();
        const Eigen::Vector3f t = Twc.translation();
        const Eigen::Quaternionf q = Twc.unit_quaternion();
        std::fprintf(proto, "POSE %ld %d %d %zu %.6f %.6f %.6f %.6f %.6f %.6f %.6f\n", seq++, state, mapChanged,
                     nPts, t.x(), t.y(), t.z(), q.w(), q.x(), q.y(), q.z());
        std::fflush(proto);
    }

    size_t nWritten = 0;
    if (everTracked) nWritten = cloud.writePly(outdir + "/map_points.ply");
    SLAM.Shutdown();  // also saves the atlas if System.SaveAtlasToFile is set
    if (everTracked) {
        SLAM.SaveKeyFrameTrajectoryTUM(outdir + "/KeyFrameTrajectory.txt");
    }
    std::fprintf(proto, "DONE %zu\n", nWritten);
    std::fflush(proto);
    return 0;
}
