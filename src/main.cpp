#include "dbscan_flatgrid.hpp"

#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

// ─────────────────────────────────────────────
//  普通車シミュレーションデータ生成
//  20m×5m 空間 (単位 cm) に均一分布で点群を配置
// ─────────────────────────────────────────────

struct CarRect { int x0, y0, x1, y1; };

static std::vector<std::array<int, 2>>
simulate_cars(const std::vector<CarRect>& cars, int pts_per_car, unsigned seed) {
    std::mt19937 rng(seed);
    std::vector<std::array<int, 2>> pts;
    pts.reserve(cars.size() * static_cast<size_t>(pts_per_car));
    for (const auto& r : cars) {
        std::uniform_int_distribution<int> dx(r.x0, r.x1);
        std::uniform_int_distribution<int> dy(r.y0, r.y1);
        for (int i = 0; i < pts_per_car; ++i)
            pts.push_back({ dx(rng), dy(rng) });
    }
    return pts;
}

// ─────────────────────────────────────────────
//  計測
// ─────────────────────────────────────────────

template<typename F>
static double time_ms(F&& fn) {
    const auto t0 = std::chrono::high_resolution_clock::now();
    fn();
    const auto t1 = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

// ─────────────────────────────────────────────
//  main
// ─────────────────────────────────────────────

int main() {
    // 20m×5m 空間に普通車 3 台 (各 450cm×180cm、車間 200cm 以上)
    const std::vector<CarRect> cars = {
        {  100, 160,  550, 340 },
        {  750, 160, 1200, 340 },
        { 1450, 160, 1900, 340 },
    };
    const auto pts = simulate_cars(cars, 20'000, 7777);

    // eps=15cm: 車内点間距離 ~2cm の 7 倍、車間距離 200cm より十分小さい
    // minPts=10: 孤立ノイズ除去
    const int epsilon = 15;
    const int min_pts = 10;

    std::cout << "FlatGridDBSCAN2D  n=" << pts.size()
              << "  eps=" << epsilon << "cm  minPts=" << min_pts
              << "  target: <100ms (10Hz LiDAR)\n"
              << std::string(50, '-') << "\n";

    dbscan::FlatGridDBSCAN2D<int> db(epsilon, min_pts);
    std::vector<int> labels;

    db.fit(pts);  // ウォームアップ (キャッシュ充填)

    // 5 回計測して最小値 (定常状態) を採用
    double best_ms = 1e9;
    for (int r = 0; r < 5; ++r)
        best_ms = std::min(best_ms, time_ms([&] { labels = db.fit(pts); }));

    int n_clusters = 0;
    int n_noise    = 0;
    for (int l : labels) {
        if (l > n_clusters - 1) n_clusters = l + 1;
        if (l == dbscan::NOISE) ++n_noise;
    }

    std::cout << std::fixed << std::setprecision(2)
              << "Time     : " << best_ms << " ms"
              << (best_ms < 100.0 ? "  [OK]" : "  [OVER]") << "\n"
              << "Clusters : " << n_clusters << "\n"
              << "Noise    : " << n_noise << "\n\n";

    std::vector<int> sizes(n_clusters, 0);
    for (int l : labels) if (l >= 0) ++sizes[l];
    for (int c = 0; c < n_clusters; ++c)
        std::cout << "  Cluster " << c << ": " << sizes[c] << " pts\n";

    return 0;
}
