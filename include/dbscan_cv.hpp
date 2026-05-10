#pragma once

// cv::Point / cv::Point2f 用ラッパー
//
// FlatGridDBSCAN2D を使用。
// cv::Point (int x, y) → std::array<int, 2> へのコピーは 60k 点で < 1ms。
//
// 推奨パラメータ (20m×5m 空間、単位 cm):
//   epsilon = 10〜20  (車内点間距離 ~2cm の 5〜10 倍)
//   min_pts = 5〜20   (孤立ノイズ除去)

#include "dbscan_flatgrid.hpp"
#include <algorithm>
#include <limits>
#include <opencv2/core/types.hpp>

namespace dbscan {

// ── クラスタリング ──────────────────────────────────────────────────────────

// cv::Point (int) → FlatGridDBSCAN2D<int>
inline std::vector<int> fit_cv(const std::vector<cv::Point>& pts,
                                int epsilon, int min_pts) {
    std::vector<std::array<int, 2>> buf;
    buf.reserve(pts.size());
    for (const auto& p : pts)
        buf.push_back({ p.x, p.y });
    return FlatGridDBSCAN2D<int>(epsilon, min_pts).fit(buf);
}

// cv::Point2f (float) → FlatGridDBSCAN2D<float>
inline std::vector<int> fit_cv(const std::vector<cv::Point2f>& pts,
                                float epsilon, int min_pts) {
    std::vector<std::array<float, 2>> buf;
    buf.reserve(pts.size());
    for (const auto& p : pts)
        buf.push_back({ p.x, p.y });
    return FlatGridDBSCAN2D<float>(epsilon, min_pts).fit(buf);
}

// ── 結果処理ヘルパー ────────────────────────────────────────────────────────

// クラスタごとに点群を分割して返す (NOISE 点は除外)
inline std::vector<std::vector<cv::Point>>
split_by_cluster(const std::vector<cv::Point>& pts,
                 const std::vector<int>&       labels,
                 int n_clusters) {
    std::vector<std::vector<cv::Point>> result(n_clusters);
    for (int i = 0; i < static_cast<int>(pts.size()); ++i)
        if (labels[i] >= 0)
            result[labels[i]].push_back(pts[i]);
    return result;
}

// クラスタごとの軸並行バウンディングボックスを返す
inline std::vector<cv::Rect>
cluster_bounding_boxes(const std::vector<cv::Point>& pts,
                        const std::vector<int>&       labels,
                        int n_clusters) {
    constexpr int INF = std::numeric_limits<int>::max();
    std::vector<int> xmin(n_clusters,  INF), ymin(n_clusters,  INF);
    std::vector<int> xmax(n_clusters, -INF), ymax(n_clusters, -INF);

    for (int i = 0; i < static_cast<int>(pts.size()); ++i) {
        const int c = labels[i];
        if (c < 0) continue;
        xmin[c] = std::min(xmin[c], pts[i].x);
        ymin[c] = std::min(ymin[c], pts[i].y);
        xmax[c] = std::max(xmax[c], pts[i].x);
        ymax[c] = std::max(ymax[c], pts[i].y);
    }

    std::vector<cv::Rect> boxes(n_clusters);
    for (int c = 0; c < n_clusters; ++c)
        boxes[c] = cv::Rect(xmin[c], ymin[c],
                            xmax[c] - xmin[c],
                            ymax[c] - ymin[c]);
    return boxes;
}

} // namespace dbscan
