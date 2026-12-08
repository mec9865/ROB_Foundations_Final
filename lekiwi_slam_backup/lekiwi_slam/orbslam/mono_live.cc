// mono_live: run ORB-SLAM3 (monocular) on a live camera, a UDP stream, or a video file,
// with the Pangolin map viewer. Standalone test program: no Python, no robot control.
//
// Usage:
//   mono_live VOCAB SETTINGS SOURCE
//     SOURCE = 0            camera index (USB camera plugged into this laptop)
//            | udp[:5000]   MJPEG/RTP stream from the Pi (pi/stream_camera.sh)
//            | run1.mkv     a recorded video file
//            | "<gstreamer pipeline ending in appsink>"
//
// Ctrl-C (or closing the stream/file) stops it. On exit it writes
// KeyFrameTrajectory.txt and map_points.ply to the current
// directory, and the map atlas if System.SaveAtlasToFile is set in SETTINGS.

#include <algorithm>
#include <cctype>
#include <chrono>
#include <csignal>
#include <iostream>
#include <string>

#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>

#include "System.h"
#include "lekiwi_export.h"

static volatile std::sig_atomic_t g_running = 1;
static void onSigint(int) { g_running = 0; }

static bool isNumber(const std::string& s) {
    return !s.empty() && std::all_of(s.begin(), s.end(), [](unsigned char c) { return std::isdigit(c); });
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "usage: mono_live VOCAB SETTINGS SOURCE\n"
                     "  SOURCE = camera index (0) | udp[:port] | video file | gstreamer pipeline\n";
        return 1;
    }
    const std::string vocab = argv[1], settings = argv[2], src = argv[3];

    // Read the expected image size from the settings file so we can refuse mismatched frames.
    cv::FileStorage fs(settings, cv::FileStorage::READ);
    if (!fs.isOpened()) { std::cerr << "cannot open settings " << settings << "\n"; return 1; }
    const int W = (int)fs["Camera.width"], H = (int)fs["Camera.height"];
    const double fps = fs["Camera.fps"].empty() ? 30.0 : (double)fs["Camera.fps"];
    const double fx = (double)fs["Camera1.fx"];
    fs.release();
    if (W <= 0 || H <= 0 || fx <= 0) {
        std::cerr << "settings file is missing Camera.width/height or Camera1.fx is 0 -- fill in your calibration\n";
        return 1;
    }

    cv::VideoCapture cap;
    bool isFile = false;
    if (isNumber(src)) {
        cap.open(std::stoi(src), cv::CAP_V4L2);
        cap.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'));
        cap.set(cv::CAP_PROP_FRAME_WIDTH, W);
        cap.set(cv::CAP_PROP_FRAME_HEIGHT, H);
        cap.set(cv::CAP_PROP_FPS, fps);
        cap.set(cv::CAP_PROP_AUTOFOCUS, 0);  // calibration assumes fixed focus; ignored if unsupported
    } else if (src.rfind("udp", 0) == 0) {
        std::string port = "5000";
        auto colon = src.find(':');
        if (colon != std::string::npos) port = src.substr(colon + 1);
        const std::string pipe =
            "udpsrc port=" + port + " caps=\"application/x-rtp,encoding-name=JPEG,payload=26\" ! "
            "rtpjitterbuffer latency=50 ! rtpjpegdepay ! jpegdec ! videoconvert ! "
            "video/x-raw,format=BGR ! appsink drop=true max-buffers=1 sync=false";
        cap.open(pipe, cv::CAP_GSTREAMER);
    } else if (src.find("appsink") != std::string::npos) {
        cap.open(src, cv::CAP_GSTREAMER);
    } else {
        cap.open(src);
        isFile = true;
    }
    if (!cap.isOpened()) { std::cerr << "could not open source: " << src << "\n"; return 1; }

    std::signal(SIGINT, onSigint);
    ORB_SLAM3::System SLAM(vocab, settings, ORB_SLAM3::System::MONOCULAR, true);

    cv::Mat frame;
    long idx = 0;
    int emptyReads = 0;
    bool everTracked = false;
    lekiwi::MapPointCollector cloud;
    auto t0 = std::chrono::steady_clock::now();
    auto lastPrint = t0;

    while (g_running) {
        if (!cap.read(frame) || frame.empty()) {
            if (isFile || ++emptyReads > 100) break;
            continue;
        }
        emptyReads = 0;
        if (frame.cols != W || frame.rows != H) {
            std::cerr << "frame is " << frame.cols << "x" << frame.rows << " but settings say " << W << "x" << H
                      << ". Record at the calibrated resolution (or rescale fx,fy,cx,cy).\n";
            break;
        }
        const auto now = std::chrono::steady_clock::now();
        // Files: timestamps from frame index, so ORB-SLAM3 sees real motion per frame even though
        // it processes faster or slower than real time. Live: wall-clock time.
        const double t = isFile ? idx / fps : std::chrono::duration<double>(now - t0).count();
        ++idx;

        SLAM.TrackMonocular(frame, t);
        const int state = SLAM.GetTrackingState();
        if (state == 2) { everTracked = true; cloud.add(SLAM.GetTrackedMapPoints()); }

        if (std::chrono::duration<double>(now - lastPrint).count() > 1.0) {
            lastPrint = now;
            const char* names[] = {"NO_IMAGES", "NOT_INITIALIZED", "OK", "RECENTLY_LOST", "LOST", "OK_KLT"};
            std::cerr << "[mono_live] frame " << idx << "  state " << state << " ("
                      << ((state >= 0 && state <= 5) ? names[state] : "SYSTEM_NOT_READY") << ")  tracked points "
                      << SLAM.GetTrackedMapPoints().size() << "\n";
        }
    }

    if (everTracked) std::cerr << "wrote " << cloud.writePly("map_points.ply") << " points to map_points.ply\n";
    SLAM.Shutdown();  // also saves the atlas if System.SaveAtlasToFile is set
    if (everTracked) {
        SLAM.SaveKeyFrameTrajectoryTUM("KeyFrameTrajectory.txt");
        std::cerr << "saved KeyFrameTrajectory.txt\n";
    } else {
        std::cerr << "SLAM never initialized, nothing saved. Strafe sideways slowly at a textured scene.\n";
    }
    return 0;
}
