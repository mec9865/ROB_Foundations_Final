// Small helpers shared by mono_live.cc and mono_pipe.cc.
//
// ORB-SLAM3 has no public "export all map points" call, so we remember every map point
// that the tracker reports while running and write the ones that are still valid to a
// PLY point cloud at the end. Coordinates are in ORB-SLAM3 world units (arbitrary scale
// for monocular); the Python side applies the measured scale.
#pragma once

#include <fstream>
#include <string>
#include <unordered_set>
#include <vector>

#include "System.h"

namespace lekiwi {

class MapPointCollector {
public:
    void add(const std::vector<ORB_SLAM3::MapPoint*>& pts) {
        for (auto* p : pts)
            if (p) seen_.insert(p);
    }

    // Current world positions of every remembered point that is still valid. Positions are
    // re-read each call, so bundle adjustment and loop-closure corrections show up.
    std::vector<Eigen::Vector3f> snapshot() const {
        std::vector<Eigen::Vector3f> out;
        out.reserve(seen_.size());
        for (auto* p : seen_) {
            if (p->isBad()) continue;
            out.push_back(p->GetWorldPos());
        }
        return out;
    }

    // Writes valid points as ASCII PLY. Call BEFORE SLAM.Shutdown().
    // Returns the number of points written.
    size_t writePly(const std::string& path) const {
        const std::vector<Eigen::Vector3f> out = snapshot();
        std::ofstream f(path);
        f << "ply\nformat ascii 1.0\nelement vertex " << out.size()
          << "\nproperty float x\nproperty float y\nproperty float z\nend_header\n";
        for (const auto& v : out) f << v.x() << ' ' << v.y() << ' ' << v.z() << '\n';
        return out.size();
    }

private:
    std::unordered_set<ORB_SLAM3::MapPoint*> seen_;
};

}  // namespace lekiwi
