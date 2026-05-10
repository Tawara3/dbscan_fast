#pragma once

// 2D 専用フラットグリッド DBSCAN
//
// ハッシュマップの代わりに一次元配列 + prefix sum でグリッドを構築する。
// 座標を SoA (Structure of Arrays) レイアウトでセル順に格納することで
// range_query の全メモリアクセスが完全逐次になり、SIMD 自動ベクトル化が有効。
//
// T=int の epsilon 上限: eps <= 23170 (cm 単位の実用データでは問題なし)
//
// 使い方:
//   dbscan::FlatGridDBSCAN2D<int> db(15, 10);  // eps=15cm, minPts=10
//   std::vector<int> labels = db.fit(points);   // NOISE=-1, cluster>=0
//   db.fit(next_frame);                         // メモリ再利用 (ストリーミング向け)

#include <array>
#include <cmath>
#include <type_traits>
#include <vector>

namespace dbscan {

inline constexpr int NOISE = -1;

template<typename T>
class FlatGridDBSCAN2D {
public:
    using Point = std::array<T, 2>;

    explicit FlatGridDBSCAN2D(T epsilon, int min_pts)
        : m_epsilon(epsilon)
        , m_epsilon_sq(epsilon * epsilon)
        , m_min_pts(min_pts) {}

    ~FlatGridDBSCAN2D() = default;

    FlatGridDBSCAN2D(const FlatGridDBSCAN2D&)            = delete;
    FlatGridDBSCAN2D& operator=(const FlatGridDBSCAN2D&) = delete;

    FlatGridDBSCAN2D(FlatGridDBSCAN2D&&)            = default;
    FlatGridDBSCAN2D& operator=(FlatGridDBSCAN2D&&) = default;

    // ラベルを返す: NOISE(-1) またはクラスタ ID (0, 1, 2, ...)
    // 内部バッファは fit() 間で保持されるためストリーミング用途で再アロケーションなし
    std::vector<int> fit(const std::vector<Point>& points) {
        const int n = static_cast<int>(points.size());
        if (n == 0) return {};

        build_grid(points);

        constexpr int UNVISITED = -2;
        constexpr int IN_QUEUE  = -3;

        std::vector<int> labels(n, UNVISITED);
        std::vector<int> seeds;
        std::vector<int> nbr_buf;
        seeds.reserve(static_cast<size_t>(n));
        nbr_buf.reserve(std::max(64, m_min_pts * 8));
        int next_id = 0;

        for (int i = 0; i < n; ++i) {
            if (labels[i] != UNVISITED) continue;

            const T qx = points[i][0], qy = points[i][1];
            range_query(qx, qy, to_cx(qx), to_cy(qy), nbr_buf);

            if (static_cast<int>(nbr_buf.size()) < m_min_pts) {
                labels[i] = NOISE;
                continue;
            }

            const int cid = next_id++;
            labels[i] = cid;

            seeds.clear();
            for (int q : nbr_buf) {
                if (labels[q] == UNVISITED) {
                    labels[q] = IN_QUEUE;
                    seeds.push_back(q);
                } else if (labels[q] == NOISE) {
                    seeds.push_back(q);
                }
            }

            for (int si = 0; si < static_cast<int>(seeds.size()); ++si) {
                const int q = seeds[si];
                if (labels[q] >= 0) continue;
                if (labels[q] == NOISE) { labels[q] = cid; continue; }

                labels[q] = cid;
                const T rx = points[q][0], ry = points[q][1];
                range_query(rx, ry, to_cx(rx), to_cy(ry), nbr_buf);

                if (static_cast<int>(nbr_buf.size()) >= m_min_pts) {
                    for (int nb : nbr_buf) {
                        if (labels[nb] == UNVISITED) {
                            labels[nb] = IN_QUEUE;
                            seeds.push_back(nb);
                        } else if (labels[nb] == NOISE) {
                            seeds.push_back(nb);
                        }
                    }
                }
            }
        }

        return labels;
    }

private:
    T   m_epsilon;
    T   m_epsilon_sq;
    int m_min_pts;
    T   m_min_x{}, m_min_y{};
    int m_nx{}, m_ny{};

    // SoA フラット配列: セル順にソート済み
    // m_xs[k], m_ys[k] が点 k の座標、m_idx[k] が元の点インデックス
    // 近傍セル走査時に m_xs / m_ys への全アクセスが逐次になる
    std::vector<T>   m_xs;
    std::vector<T>   m_ys;
    std::vector<int> m_idx;
    std::vector<int> m_starts;  // m_starts[cell] = セル内先頭要素のオフセット

    int to_cx(T x) const noexcept {
        if constexpr (std::is_integral_v<T>)
            return static_cast<int>((x - m_min_x) / m_epsilon);
        else
            return static_cast<int>(
                std::floor(static_cast<double>(x - m_min_x) /
                           static_cast<double>(m_epsilon)));
    }
    int to_cy(T y) const noexcept {
        if constexpr (std::is_integral_v<T>)
            return static_cast<int>((y - m_min_y) / m_epsilon);
        else
            return static_cast<int>(
                std::floor(static_cast<double>(y - m_min_y) /
                           static_cast<double>(m_epsilon)));
    }

    void build_grid(const std::vector<Point>& points) {
        const int n = static_cast<int>(points.size());

        // パス 1: バウンディングボックス
        T max_x = points[0][0], max_y = points[0][1];
        m_min_x = points[0][0];  m_min_y = points[0][1];
        for (const auto& p : points) {
            if (p[0] < m_min_x) m_min_x = p[0];
            if (p[1] < m_min_y) m_min_y = p[1];
            if (p[0] > max_x)   max_x   = p[0];
            if (p[1] > max_y)   max_y   = p[1];
        }
        m_nx = to_cx(max_x) + 2;
        m_ny = to_cy(max_y) + 2;

        const int total_cells = m_nx * m_ny;

        // パス 2: 各セルの点数をカウントして prefix sum でオフセット確定
        m_starts.assign(static_cast<size_t>(total_cells) + 1, 0);
        for (const auto& p : points)
            ++m_starts[to_cy(p[1]) * m_nx + to_cx(p[0]) + 1];
        for (int i = 1; i <= total_cells; ++i)
            m_starts[i] += m_starts[i - 1];

        // パス 3: SoA フラット配列に詰め込む
        m_xs.resize(n);
        m_ys.resize(n);
        m_idx.resize(n);
        std::vector<int> write_pos(m_starts.begin(),
                                   m_starts.begin() + total_cells);
        for (int i = 0; i < n; ++i) {
            const int cell = to_cy(points[i][1]) * m_nx + to_cx(points[i][0]);
            const int pos  = write_pos[cell]++;
            m_xs[pos]  = points[i][0];
            m_ys[pos]  = points[i][1];
            m_idx[pos] = i;
        }
    }

    // ホットパス: m_xs / m_ys / m_idx への全アクセスが逐次
    // MSVC /arch:AVX2 が整数演算を SIMD 自動ベクトル化する
    void range_query(T qx, T qy, int qcx, int qcy,
                     std::vector<int>& out) const {
        out.clear();
        for (int dy = -1; dy <= 1; ++dy) {
            const int cy = qcy + dy;
            if (cy < 0 || cy >= m_ny) continue;
            for (int dx = -1; dx <= 1; ++dx) {
                const int cx = qcx + dx;
                if (cx < 0 || cx >= m_nx) continue;
                const int cell  = cy * m_nx + cx;
                const int start = m_starts[cell];
                const int end   = m_starts[cell + 1];
                for (int k = start; k < end; ++k) {
                    const T d0 = qx - m_xs[k];
                    const T d1 = qy - m_ys[k];
                    if (d0 * d0 + d1 * d1 <= m_epsilon_sq)
                        out.push_back(m_idx[k]);
                }
            }
        }
    }
};

using FlatGridDBSCAN2i = FlatGridDBSCAN2D<int>;
using FlatGridDBSCAN2f = FlatGridDBSCAN2D<float>;
using FlatGridDBSCAN2d = FlatGridDBSCAN2D<double>;

} // namespace dbscan
