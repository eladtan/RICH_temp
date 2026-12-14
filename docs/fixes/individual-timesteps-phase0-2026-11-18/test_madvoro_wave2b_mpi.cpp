// Standalone 4-rank MPI (+ 1-rank MPI_COMM_SELF) robustness & bitwise-exactness test for Wave 2B MadVoro switches:
//   - M1:  MADVORO_FLAT_LOCAL_TREE=0/1/2 (lazy myPointsTree in GetContainingCell, exact-subdivision flat octree,
//          dense uint64_t bitsets in selfIgnorePoints & SentPointsContainer)
//   - M2a: MADVORO_FLAT_ROUTING=0/1/2 (direct-partition DistributedOctTree, flat mirror + bitmask-pruned
//          getIntersectingRanks, contiguous per-owner leaf AABBs, O(1) BuffersManager)
//   - M3:  MADVORO_DELAUNAY_FAST=0/1/2 (packed Tetrahedron::isEmpty, cached big-tetra plane normals,
//          LatticePredicateScope short-circuit, Walk prev_facet skip + direct inline fast-filter predicates)
//   - M4:  MADVORO_VORONOI_FAST=0/1/2 (valid-guarded cached tetra_centers_ reuse, CleanSameLine no-alloc fast path,
//          generation-stamped neighbor deduplication in BuildVoronoi)
//   - Also cross-tests ALL=1/2 combined with MADVORO_CLOSEST_RANKS_RESTRICTED=1/2 (F1 per-owner leaf AABBs).
//
// Arms feenableexcept(FE_DIVBYZERO | FE_INVALID | FE_OVERFLOW) matching the TDE driver.
// Checks 0-ULP bitwise equality (std::memcmp == 0) of EVERY cell's GetVolume, GetCellCM, GetWidth, NearBoundary,
// GetCellFaces, GetNeighbors, EVERY face's GetArea, FaceCM, GetFaceNeighbors, BoundaryFace, GetPointsInFace,
// GetFacePoints (Voronoi vertices / tetra_centers_), all ghost/duplicate/sent rank & index tables,
// GetLastGhostIterations, and GetContainingCell (exercising lazy myPointsTree build & cache reuse).
//
// Compile & link command (after verifier builds build/intelReleaseMPI with Wave 2B MadVoro changes):
//   unset CPATH
//   export PATH=/software/x86_64/5.14.0/openmpi/4.1.6/Intel/OneApi/2024.2.1/bin:/software/x86_64/5.14.0/intel/OneApi/2024.2.1/compiler/2024.2/bin:$PATH
//   export OMPI_CXX=icpx
//   ROOT=/home/elads/RICH-ablation-integration
//   OBJ=${ROOT}/build/intelReleaseMPI/CMakeFiles/rich_intelReleaseMPI.dir
//   mpicxx -std=gnu++17 -O2 -march=core-avx2 -fp-model precise -fimf-arch-consistency=true -qopenmp -fiopenmp \
//       -DRICH_MPI -DMADVORO_WITH_MPI -DSPATIAL_DS_WITH_MPI -D__WITH_MPI -DUSE_VCL_VECTORIZATION \
//       -Wall -Wextra -Wshadow \
//       -I${ROOT}/source -I${ROOT} -I${ROOT}/source/utils -I${ROOT}/source/opt/vcl \
//       -I${ROOT}/source/3D/tessellation -I${ROOT}/source/3D/tessellation/voronoi \
//       -I${ROOT}/source/3D/tessellation/voronoi/range/finders \
//       -I${ROOT}/source/3D/tessellation/MeshDecomposer3D \
//       -I${ROOT}/source/utils/mpi_utils -I${ROOT}/source/utils/spatial_ds \
//       ${ROOT}/docs/fixes/individual-timesteps-phase0-2026-11-18/test_madvoro_wave2b_mpi.cpp \
//       ${OBJ}/3D/tessellation/Tessellation3D.cpp.o \
//       ${OBJ}/3D/elementary/Face.cpp.o \
//       ${OBJ}/misc/universal_error.cpp.o \
//       ${OBJ}/misc/utils.cpp.o \
//       ${ROOT}/build/intelReleaseMPI/dependencies/madvoro/libmadvoro.a \
//       -o ${ROOT}/docs/fixes/individual-timesteps-phase0-2026-11-18/test_madvoro_wave2b_mpi
//
// Run (4 MPI ranks):
//   mpirun -np 4 -mca btl ^openib ./test_madvoro_wave2b_mpi

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef __linux__
#include <fenv.h>
#endif

#ifndef RICH_MPI
#error "test_madvoro_wave2b_mpi.cpp requires -DRICH_MPI"
#endif

#ifndef MADVORO_WITH_MPI
#error "test_madvoro_wave2b_mpi.cpp requires -DMADVORO_WITH_MPI"
#endif

#include <mpi.h>

#include "3D/tessellation/Voronoi3D.hpp"
#include "3D/tessellation/voronoi/range/ClosestRanksMode.hpp"
#include <MeshDecomposer3D/environment/hilbert/DistributedOctEnvAgent.hpp>
#include <mpi_utils/BuffersManager.hpp>

namespace {

struct SplitMix64 {
    std::uint64_t state;
    explicit SplitMix64(std::uint64_t seed) : state(seed) {}

    std::uint64_t nextU64() {
        std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    double nextUniform01() {
        return static_cast<double>(nextU64() >> 11) * (1.0 / 9007199254740992.0);
    }

    double nextRange(double lo, double hi) {
        return lo + (hi - lo) * nextUniform01();
    }
};

std::uint64_t DoubleBits(double x) {
    std::uint64_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    return bits;
}

bool BitwiseEqualDouble(double a, double b) {
    return std::memcmp(&a, &b, sizeof(double)) == 0;
}

bool BitwiseEqualVec(Vector3D const& a, Vector3D const& b) {
    return BitwiseEqualDouble(a.x, b.x) &&
           BitwiseEqualDouble(a.y, b.y) &&
           BitwiseEqualDouble(a.z, b.z);
}

std::uint64_t SpatialHashPoint(Vector3D const& p, std::uint64_t salt) {
    std::uint64_t h = salt;
    h ^= DoubleBits(p.x) * 0x9e3779b97f4a7c15ULL;
    h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
    h ^= DoubleBits(p.y) * 0x94d049bb133111ebULL;
    h = (h ^ (h >> 27)) * 0x9e3779b97f4a7c15ULL;
    h ^= DoubleBits(p.z) * 0xbf58476d1ce4e5b9ULL;
    return h ^ (h >> 31);
}

std::string HexDouble(double x) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g (0x%016llx)",
                  x, static_cast<unsigned long long>(DoubleBits(x)));
    return std::string(buf);
}

struct SwitchConfig {
    char const* name;
    int m1;   // MADVORO_FLAT_LOCAL_TREE
    int m2a;  // MADVORO_FLAT_ROUTING
    int m3;   // MADVORO_DELAUNAY_FAST
    int m4;   // MADVORO_VORONOI_FAST
    int cr;   // MADVORO_CLOSEST_RANKS_RESTRICTED
};

void ApplySwitchConfig(SwitchConfig const& cfg) {
    MadVoro::SetFlatLocalTreeMode(cfg.m1);
    MadVoro::SetFlatRoutingMode(cfg.m2a);
    SetDistributedOctEnvFlatRoutingMode(cfg.m2a);
    MadVoro::SetDelaunayFastMode(cfg.m3);
    MadVoro::SetVoronoiFastMode(cfg.m4);
    MadVoro::SetClosestRanksRestrictedMode(cfg.cr);
}

std::vector<SwitchConfig> BuildSwitchMatrix() {
    return {
        {"M1=1",        1, 0, 0, 0, 0},
        {"M1=2",        2, 0, 0, 0, 0},
        {"M2a=1",       0, 1, 0, 0, 0},
        {"M2a=2",       0, 2, 0, 0, 0},
        {"M3=1",        0, 0, 1, 0, 0},
        {"M3=2",        0, 0, 2, 0, 0},
        {"M4=1",        0, 0, 0, 1, 0},
        {"M4=2",        0, 0, 0, 2, 0},
        {"ALL=1",       1, 1, 1, 1, 0},
        {"ALL=2",       2, 2, 2, 2, 0},
        {"ALL=1+CR=1",  1, 1, 1, 1, 1},
        {"ALL=2+CR=2",  2, 2, 2, 2, 2},
    };
}

bool GlobalAllOk(bool local_ok, MPI_Comm comm) {
    int local_v = local_ok ? 1 : 0;
    int global_v = 0;
    MPI_Allreduce(&local_v, &global_v, 1, MPI_INT, MPI_MIN, comm);
    return global_v == 1;
}

struct MeshSnapshot {
    std::size_t point_no = 0;
    std::size_t all_points_no = 0;
    std::size_t total_faces = 0;
    std::size_t ghost_iters = 0;
    std::vector<Vector3D> mesh_points;
    std::vector<Vector3D> all_points;
    std::vector<double> volumes;
    std::vector<Vector3D> cell_cms;
    std::vector<double> widths;
    std::vector<std::uint8_t> near_boundary;
    std::vector<std::vector<std::size_t>> cell_faces;
    std::vector<std::vector<std::size_t>> neighbors;
    std::vector<double> face_areas;
    std::vector<Vector3D> face_cms;
    std::vector<std::pair<std::size_t, std::size_t>> face_neighbors;
    std::vector<std::uint8_t> boundary_face;
    std::vector<std::vector<std::size_t>> points_in_face;
    std::vector<Vector3D> face_points;

    bool has_parallel_meta = false;
    std::vector<int> dup_procs;
    std::vector<std::vector<std::size_t>> dup_points;
    std::vector<std::vector<std::size_t>> dup_all_indices;
    std::vector<int> sent_procs;
    std::vector<std::vector<std::size_t>> sent_points;
    std::vector<std::size_t> self_index;
    std::vector<std::vector<std::size_t>> ghost_indices;

    std::vector<std::size_t> containing_cells;
    double local_volume_sum = 0.0;
};

bool IsFiniteVec(Vector3D const& v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

bool CaptureSnapshot(Voronoi3D const& tess,
                     std::vector<Vector3D> const& probes,
                     bool parallel_meta,
                     Vector3D const& ll,
                     Vector3D const& ur,
                     MeshSnapshot& snap,
                     std::string& err) {
    snap = MeshSnapshot{};
    snap.point_no = tess.GetPointNo();
    snap.all_points_no = tess.GetAllPointsNo();
    snap.total_faces = tess.GetTotalFacesNumber();
    snap.ghost_iters = tess.engine().GetLastGhostIterations();
    snap.mesh_points = tess.getMeshPoints();
    snap.all_points = tess.getAllPoints();

    const double box_tol = 1e-6 * std::max({ur.x - ll.x, ur.y - ll.y, ur.z - ll.z, 1.0});

    snap.volumes.resize(snap.point_no);
    snap.cell_cms.resize(snap.point_no);
    snap.widths.resize(snap.point_no);
    snap.near_boundary.resize(snap.point_no);
    snap.cell_faces.resize(snap.point_no);
    snap.neighbors.resize(snap.point_no);
    snap.local_volume_sum = 0.0;

    for (std::size_t i = 0; i < snap.point_no; ++i) {
        double const vol = tess.GetVolume(i);
        if (!std::isfinite(vol) || !(vol > 0.0)) {
            std::ostringstream oss;
            oss << "invalid cell volume at i=" << i << ": " << HexDouble(vol);
            err = oss.str();
            return false;
        }
        Vector3D const cm = tess.GetCellCM(i);
        if (!IsFiniteVec(cm) ||
            cm.x < ll.x - box_tol || cm.x > ur.x + box_tol ||
            cm.y < ll.y - box_tol || cm.y > ur.y + box_tol ||
            cm.z < ll.z - box_tol || cm.z > ur.z + box_tol) {
            std::ostringstream oss;
            oss << "invalid cell CM at i=" << i << ": (" << cm.x << "," << cm.y << "," << cm.z << ")";
            err = oss.str();
            return false;
        }
        double const w = tess.GetWidth(i);
        if (!std::isfinite(w) || !(w > 0.0)) {
            std::ostringstream oss;
            oss << "invalid cell width at i=" << i << ": " << HexDouble(w);
            err = oss.str();
            return false;
        }
        snap.volumes[i] = vol;
        snap.local_volume_sum += vol;
        snap.cell_cms[i] = cm;
        snap.widths[i] = w;
        snap.near_boundary[i] = tess.NearBoundary(i) ? 1U : 0U;

        face_vec const& cf = tess.GetCellFaces(i);
        snap.cell_faces[i].assign(cf.begin(), cf.end());
        snap.neighbors[i] = tess.GetNeighbors(i);
    }

    snap.face_areas.resize(snap.total_faces);
    snap.face_cms.resize(snap.total_faces);
    snap.face_neighbors.resize(snap.total_faces);
    snap.boundary_face.resize(snap.total_faces);
    snap.points_in_face.resize(snap.total_faces);

    for (std::size_t f = 0; f < snap.total_faces; ++f) {
        double const area = tess.GetArea(f);
        if (!std::isfinite(area) || area < 0.0) {
            std::ostringstream oss;
            oss << "invalid face area at f=" << f << ": " << HexDouble(area);
            err = oss.str();
            return false;
        }
        Vector3D const fcm = tess.FaceCM(f);
        if (!IsFiniteVec(fcm)) {
            std::ostringstream oss;
            oss << "non-finite face CM at f=" << f;
            err = oss.str();
            return false;
        }
        snap.face_areas[f] = area;
        snap.face_cms[f] = fcm;
        snap.face_neighbors[f] = tess.GetFaceNeighbors(f);
        snap.boundary_face[f] = tess.BoundaryFace(f) ? 1U : 0U;
        point_vec const& pif = tess.GetPointsInFace(f);
        snap.points_in_face[f].assign(pif.begin(), pif.end());
    }

    snap.face_points = tess.GetFacePoints();
    for (std::size_t v = 0; v < snap.face_points.size(); ++v) {
        if (!IsFiniteVec(snap.face_points[v])) {
            std::ostringstream oss;
            oss << "non-finite Voronoi vertex at v=" << v;
            err = oss.str();
            return false;
        }
    }

    snap.has_parallel_meta = parallel_meta;
    if (parallel_meta) {
        snap.dup_procs = tess.GetDuplicatedProcs();
        snap.dup_points = tess.GetDuplicatedPoints();
        snap.dup_all_indices = tess.GetDuplicatedAllPointIndices();
        snap.sent_procs = tess.GetSentProcs();
        snap.sent_points = tess.GetSentPoints();
        snap.self_index = tess.GetSelfIndex();
        snap.ghost_indices = tess.GetGhostIndeces();
    }

    // Exercise GetContainingCell TWICE when point_no > 0:
    //   Pass 1 triggers lazy myPointsTree build under M1;
    //   Pass 2 verifies cached myPointsTree returns the exact same cell indices.
    if (snap.point_no > 0 && !probes.empty()) {
        snap.containing_cells.resize(probes.size());
        for (std::size_t p = 0; p < probes.size(); ++p) {
            std::size_t const c1 = tess.GetContainingCell(probes[p]);
            if (c1 >= snap.point_no) {
                std::ostringstream oss;
                oss << "GetContainingCell out of range at probe=" << p
                    << ": got " << c1 << " >= " << snap.point_no;
                err = oss.str();
                return false;
            }
            snap.containing_cells[p] = c1;
        }
        for (std::size_t p = 0; p < probes.size(); ++p) {
            std::size_t const c2 = tess.GetContainingCell(probes[p]);
            if (c2 != snap.containing_cells[p]) {
                std::ostringstream oss;
                oss << "GetContainingCell repeat mismatch at probe=" << p
                    << ": pass1=" << snap.containing_cells[p] << " pass2=" << c2;
                err = oss.str();
                return false;
            }
        }
    }
    return true;
}

bool CompareDoubleVecBitwise(std::vector<double> const& a,
                             std::vector<double> const& b,
                             char const* label,
                             std::string& err) {
    if (a.size() != b.size()) {
        std::ostringstream oss;
        oss << label << " size mismatch: base=" << a.size() << " cand=" << b.size();
        err = oss.str();
        return false;
    }
    if (!a.empty() && std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) != 0) {
        for (std::size_t i = 0; i < a.size(); ++i) {
            if (!BitwiseEqualDouble(a[i], b[i])) {
                std::ostringstream oss;
                oss << label << "[" << i << "] bitwise mismatch: base=" << HexDouble(a[i])
                    << " cand=" << HexDouble(b[i]);
                err = oss.str();
                return false;
            }
        }
    }
    return true;
}

bool CompareVec3VecBitwise(std::vector<Vector3D> const& a,
                           std::vector<Vector3D> const& b,
                           char const* label,
                           std::string& err) {
    if (a.size() != b.size()) {
        std::ostringstream oss;
        oss << label << " size mismatch: base=" << a.size() << " cand=" << b.size();
        err = oss.str();
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (!BitwiseEqualVec(a[i], b[i])) {
            std::ostringstream oss;
            oss << label << "[" << i << "] bitwise mismatch: base=("
                << HexDouble(a[i].x) << ", " << HexDouble(a[i].y) << ", " << HexDouble(a[i].z)
                << ") cand=("
                << HexDouble(b[i].x) << ", " << HexDouble(b[i].y) << ", " << HexDouble(b[i].z) << ")";
            err = oss.str();
            return false;
        }
    }
    return true;
}

template <typename T>
bool ComparePlainVec(std::vector<T> const& a,
                     std::vector<T> const& b,
                     char const* label,
                     std::string& err) {
    if (a.size() != b.size()) {
        std::ostringstream oss;
        oss << label << " size mismatch: base=" << a.size() << " cand=" << b.size();
        err = oss.str();
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (!(a[i] == b[i])) {
            std::ostringstream oss;
            oss << label << "[" << i << "] mismatch";
            err = oss.str();
            return false;
        }
    }
    return true;
}

bool CompareNestedSizeVec(std::vector<std::vector<std::size_t>> const& a,
                          std::vector<std::vector<std::size_t>> const& b,
                          char const* label,
                          std::string& err) {
    if (a.size() != b.size()) {
        std::ostringstream oss;
        oss << label << " outer size mismatch: base=" << a.size() << " cand=" << b.size();
        err = oss.str();
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i].size() != b[i].size()) {
            std::ostringstream oss;
            oss << label << "[" << i << "] inner size mismatch: base=" << a[i].size()
                << " cand=" << b[i].size();
            err = oss.str();
            return false;
        }
        if (!a[i].empty() && std::memcmp(a[i].data(), b[i].data(), a[i].size() * sizeof(std::size_t)) != 0) {
            for (std::size_t j = 0; j < a[i].size(); ++j) {
                if (a[i][j] != b[i][j]) {
                    std::ostringstream oss;
                    oss << label << "[" << i << "][" << j << "] mismatch: base=" << a[i][j]
                        << " cand=" << b[i][j];
                    err = oss.str();
                    return false;
                }
            }
        }
    }
    return true;
}

bool ComparePeerIndexedVectors(std::vector<int> const& base_procs,
                               std::vector<std::vector<std::size_t>> const& base_lists,
                               std::vector<int> const& cand_procs,
                               std::vector<std::vector<std::size_t>> const& cand_lists,
                               bool sort_inner,
                               char const* label,
                               std::string& err) {
    if (base_procs.size() != base_lists.size() || cand_procs.size() != cand_lists.size()) {
        std::ostringstream oss;
        oss << label << " proc/list length inconsistency";
        err = oss.str();
        return false;
    }
    if (base_procs.size() != cand_procs.size()) {
        std::ostringstream oss;
        oss << label << " peer count mismatch: base=" << base_procs.size()
            << " cand=" << cand_procs.size();
        err = oss.str();
        return false;
    }
    auto buildOrdered = [&](std::vector<int> const& procs,
                            std::vector<std::vector<std::size_t>> const& lists) {
        std::vector<std::pair<int, std::vector<std::size_t>>> entries;
        entries.reserve(procs.size());
        for (std::size_t i = 0; i < procs.size(); ++i) {
            std::vector<std::size_t> vals = lists[i];
            if (sort_inner) {
                std::sort(vals.begin(), vals.end());
            }
            entries.emplace_back(procs[i], std::move(vals));
        }
        std::sort(entries.begin(), entries.end(),
                  [](auto const& lhs, auto const& rhs) { return lhs.first < rhs.first; });
        return entries;
    };
    auto const b = buildOrdered(base_procs, base_lists);
    auto const c = buildOrdered(cand_procs, cand_lists);
    for (std::size_t i = 0; i < b.size(); ++i) {
        if (b[i].first != c[i].first) {
            std::ostringstream oss;
            oss << label << " peer rank mismatch at sorted[" << i << "]: base=" << b[i].first
                << " cand=" << c[i].first;
            err = oss.str();
            return false;
        }
        if (b[i].second != c[i].second) {
            std::ostringstream oss;
            oss << label << " indices mismatch for peer rank " << b[i].first
                << ": base_n=" << b[i].second.size() << " cand_n=" << c[i].second.size();
            err = oss.str();
            return false;
        }
    }
    return true;
}

bool CompareSnapshotsBitwise(MeshSnapshot const& base,
                             MeshSnapshot const& cand,
                             std::string& err) {
    if (base.point_no != cand.point_no) {
        std::ostringstream oss;
        oss << "GetPointNo mismatch: base=" << base.point_no << " cand=" << cand.point_no;
        err = oss.str();
        return false;
    }
    if (base.all_points_no != cand.all_points_no) {
        std::ostringstream oss;
        oss << "GetAllPointsNo mismatch: base=" << base.all_points_no << " cand=" << cand.all_points_no;
        err = oss.str();
        return false;
    }
    if (base.total_faces != cand.total_faces) {
        std::ostringstream oss;
        oss << "GetTotalFacesNumber mismatch: base=" << base.total_faces << " cand=" << cand.total_faces;
        err = oss.str();
        return false;
    }
    if (base.ghost_iters != cand.ghost_iters) {
        std::ostringstream oss;
        oss << "GetLastGhostIterations mismatch: base=" << base.ghost_iters << " cand=" << cand.ghost_iters;
        err = oss.str();
        return false;
    }

    if (!CompareVec3VecBitwise(base.mesh_points, cand.mesh_points, "mesh_points", err)) return false;
    if (!CompareVec3VecBitwise(base.all_points, cand.all_points, "all_points", err)) return false;
    if (!CompareDoubleVecBitwise(base.volumes, cand.volumes, "GetVolume", err)) return false;
    if (!CompareVec3VecBitwise(base.cell_cms, cand.cell_cms, "GetCellCM", err)) return false;
    if (!CompareDoubleVecBitwise(base.widths, cand.widths, "GetWidth", err)) return false;
    if (!ComparePlainVec(base.near_boundary, cand.near_boundary, "NearBoundary", err)) return false;
    if (!CompareNestedSizeVec(base.cell_faces, cand.cell_faces, "GetCellFaces", err)) return false;
    if (!CompareNestedSizeVec(base.neighbors, cand.neighbors, "GetNeighbors", err)) return false;

    if (!CompareDoubleVecBitwise(base.face_areas, cand.face_areas, "GetArea", err)) return false;
    if (!CompareVec3VecBitwise(base.face_cms, cand.face_cms, "FaceCM", err)) return false;
    if (!ComparePlainVec(base.face_neighbors, cand.face_neighbors, "GetFaceNeighbors", err)) return false;
    if (!ComparePlainVec(base.boundary_face, cand.boundary_face, "BoundaryFace", err)) return false;
    if (!CompareNestedSizeVec(base.points_in_face, cand.points_in_face, "GetPointsInFace", err)) return false;
    if (!CompareVec3VecBitwise(base.face_points, cand.face_points, "GetFacePoints", err)) return false;

    if (base.has_parallel_meta) {
        // Peer order in duplicatedprocs_ (especially send-only peers populated from MPI_ANY_SOURCE queries
        // in SentPointsContainer) depends on asynchronous arrival timing, so compare peer-keyed ghost sets
        // canonically by peer rank (matching Voronoi3D::RecordGhostDigests's GhostSet invariant), while
        // keeping exact ordered Delaunay indices for received ghosts (Nghost_) and exact self_index_.
        if (!ComparePeerIndexedVectors(base.dup_procs, base.dup_points,
                                       cand.dup_procs, cand.dup_points,
                                       true, "GetDuplicatedPoints", err)) return false;
        if (!ComparePeerIndexedVectors(base.dup_procs, base.dup_all_indices,
                                       cand.dup_procs, cand.dup_all_indices,
                                       true, "GetDuplicatedAllPointIndices", err)) return false;
        if (!ComparePeerIndexedVectors(base.dup_procs, base.ghost_indices,
                                       cand.dup_procs, cand.ghost_indices,
                                       false, "GetGhostIndeces", err)) return false;
        if (!ComparePeerIndexedVectors(base.sent_procs, base.sent_points,
                                       cand.sent_procs, cand.sent_points,
                                       true, "GetSentPoints", err)) return false;
        if (!ComparePlainVec(base.self_index, cand.self_index, "GetSelfIndex", err)) return false;
    }

    if (!ComparePlainVec(base.containing_cells, cand.containing_cells, "GetContainingCell", err)) return false;
    return true;
}

double ClampBox(double v, double lo, double hi) {
    return std::min(hi, std::max(lo, v));
}

Vector3D DisplacePoint(Vector3D const& p,
                       Vector3D const& ll,
                       Vector3D const& ur,
                       int step,
                       double amplitude) {
    double const margin = 1e-3 * std::min({ur.x - ll.x, ur.y - ll.y, ur.z - ll.z});
    double const lx = ur.x - ll.x;
    double const ly = ur.y - ll.y;
    double const lz = ur.z - ll.z;
    double const nx = (p.x - ll.x) / lx;
    double const ny = (p.y - ll.y) / ly;
    double const nz = (p.z - ll.z) / lz;
    double const phase = 0.7 * static_cast<double>(step);
    double const dx = amplitude * lx * (0.45 * std::sin(6.283185307179586 * ny + phase)
                                      + 0.25 * std::cos(9.424777960769380 * nz - phase));
    double const dy = amplitude * ly * (0.45 * std::cos(6.283185307179586 * nz + phase)
                                      - 0.25 * std::sin(9.424777960769380 * nx + phase));
    double const dz = amplitude * lz * (0.45 * std::sin(6.283185307179586 * nx - phase)
                                      + 0.25 * std::cos(6.283185307179586 * ny + phase));
    return Vector3D(ClampBox(p.x + dx, ll.x + margin, ur.x - margin),
                    ClampBox(p.y + dy, ll.y + margin, ur.y - margin),
                    ClampBox(p.z + dz, ll.z + margin, ur.z - margin));
}

// ============================================================================
// Suite 1: 4-rank Multi-Scale + Near-Cospherical Moving 6-Step Sequence
//   - Regular grid with tiny 1e-10..1e-8 jitter + exact mini-lattice + dense
//     multi-scale core (r in [0.05, 2.0]) + sparse outer halo (r in [12, 49.5]).
//   - 6 consecutive steps on ONE persistent Voronoi3D instance:
//       0: BuildParallel (initial Hilbert balance + multi-round ghosts)
//       1: Move points -> BuildParallel (migration + flip14/23/32 + cached tetras)
//       2: BuildPartiallyParallel (dense core + ~12% scattered, suppressed exch)
//       3: BuildPartiallyParallel (rank size-1 has EMPTY indicesToBuild={})
//       4: Larger move + skewed weights -> BuildParallel (triggers Hilbert rebalance)
//       5: BuildPartiallyParallel (~40% subset right after rebalance)
// ============================================================================
std::vector<Vector3D> BuildSuite1Points(int rank, int size) {
    // Generate global deterministic multi-scale cloud, then assign slices by rank
    // so the initial distribution already has cross-rank overlap before Hilbert balance.
    std::vector<Vector3D> global_pts;
    global_pts.reserve(1600);

    // 1. Perturbed 8x8x8 regular grid in [-40, 40]^3 (near-cospherical / CleanSameLine)
    SplitMix64 rng_grid(0x51a001ULL);
    for (int ix = 0; ix < 8; ++ix) {
        for (int iy = 0; iy < 8; ++iy) {
            for (int iz = 0; iz < 8; ++iz) {
                double const gx = -35.0 + 10.0 * static_cast<double>(ix);
                double const gy = -35.0 + 10.0 * static_cast<double>(iy);
                double const gz = -35.0 + 10.0 * static_cast<double>(iz);
                double const jx = rng_grid.nextRange(-1e-9, 1e-9);
                double const jy = rng_grid.nextRange(-1e-9, 1e-9);
                double const jz = rng_grid.nextRange(-1e-9, 1e-9);
                global_pts.emplace_back(gx + jx, gy + jy, gz + jz);
            }
        }
    }

    // 2. Exact 4x4x4 Cartesian mini-lattice in [-9, 9]^3 (exact cospherical cubes -> flip44 / LatticePredicateScope)
    for (int ix = 0; ix < 4; ++ix) {
        for (int iy = 0; iy < 4; ++iy) {
            for (int iz = 0; iz < 4; ++iz) {
                double const lx = -9.0 + 6.0 * static_cast<double>(ix);
                double const ly = -9.0 + 6.0 * static_cast<double>(iy);
                double const lz = -9.0 + 6.0 * static_cast<double>(iz);
                global_pts.emplace_back(lx, ly, lz);
            }
        }
    }

    // 3. Clustered multi-scale dense core around (0, 0, 0), r in [0.05, 2.0] (~1000:1 scale ratio)
    SplitMix64 rng_core(0x51c02eULL);
    for (int i = 0; i < 480; ++i) {
        double const u = rng_core.nextUniform01();
        double const r = 0.05 * std::pow(40.0, u); // log-spaced [0.05, 2.0]
        double const cos_th = rng_core.nextRange(-1.0, 1.0);
        double const sin_th = std::sqrt(std::max(0.0, 1.0 - cos_th * cos_th));
        double const phi = rng_core.nextRange(0.0, 6.283185307179586);
        global_pts.emplace_back(r * sin_th * std::cos(phi),
                                r * sin_th * std::sin(phi),
                                r * cos_th);
    }

    // 4. Outer sparse halo in [-49.5, 49.5]^3 + points hugging box faces (multi-round ghost stress)
    SplitMix64 rng_halo(0x51ba10ULL);
    for (int i = 0; i < 448; ++i) {
        double const x = rng_halo.nextRange(-49.5, 49.5);
        double const y = rng_halo.nextRange(-49.5, 49.5);
        double const z = rng_halo.nextRange(-49.5, 49.5);
        if (std::sqrt(x * x + y * y + z * z) < 12.0) {
            // Push onto outer box shell so halo remains genuinely sparse/outer
            double const s = (i % 2 == 0) ? 49.2 : -49.2;
            int const axis = i % 3;
            global_pts.emplace_back(axis == 0 ? s : x,
                                    axis == 1 ? s : y,
                                    axis == 2 ? s : z);
        } else {
            global_pts.emplace_back(x, y, z);
        }
    }

    std::vector<Vector3D> my_pts;
    my_pts.reserve(global_pts.size() / static_cast<std::size_t>(size) + 4);
    for (std::size_t idx = 0; idx < global_pts.size(); ++idx) {
        if (static_cast<int>(idx % static_cast<std::size_t>(size)) == rank) {
            my_pts.push_back(global_pts[idx]);
        }
    }
    return my_pts;
}

std::vector<Vector3D> BuildProbes(Vector3D const& ll, Vector3D const& ur, std::uint64_t seed) {
    std::vector<Vector3D> probes;
    probes.reserve(64);
    SplitMix64 rng(seed);
    Vector3D const mid(0.5 * (ll.x + ur.x), 0.5 * (ll.y + ur.y), 0.5 * (ll.z + ur.z));
    Vector3D const span(ur.x - ll.x, ur.y - ll.y, ur.z - ll.z);
    // 8 near-corner probes
    for (int mask = 0; mask < 8; ++mask) {
        probes.emplace_back((mask & 1) ? ur.x - 1e-3 * span.x : ll.x + 1e-3 * span.x,
                            (mask & 2) ? ur.y - 1e-3 * span.y : ll.y + 1e-3 * span.y,
                            (mask & 4) ? ur.z - 1e-3 * span.z : ll.z + 1e-3 * span.z);
    }
    // 16 tight core probes
    for (int i = 0; i < 16; ++i) {
        probes.emplace_back(mid.x + rng.nextRange(-0.02, 0.02) * span.x,
                            mid.y + rng.nextRange(-0.02, 0.02) * span.y,
                            mid.z + rng.nextRange(-0.02, 0.02) * span.z);
    }
    // 40 full-box probes
    for (int i = 0; i < 40; ++i) {
        probes.emplace_back(rng.nextRange(ll.x + 1e-4 * span.x, ur.x - 1e-4 * span.x),
                            rng.nextRange(ll.y + 1e-4 * span.y, ur.y - 1e-4 * span.y),
                            rng.nextRange(ll.z + 1e-4 * span.z, ur.z - 1e-4 * span.z));
    }
    return probes;
}

bool RunSuite1Sequence(SwitchConfig const& cfg,
                       int rank,
                       int size,
                       std::vector<MeshSnapshot>& out_snaps,
                       std::size_t& max_ghost_iters_seen,
                       std::string& err) {
    Vector3D const ll(-50.0, -50.0, -50.0);
    Vector3D const ur(50.0, 50.0, 50.0);
    double const expected_box_vol = 100.0 * 100.0 * 100.0;
    std::vector<Vector3D> const probes = BuildProbes(ll, ur, 0x11112222ULL);

    ApplySwitchConfig(cfg);
    Voronoi3D tess(ll, ur);
    std::vector<Vector3D> pts = BuildSuite1Points(rank, size);
    std::vector<double> uniform_w(pts.size(), 1.0);

    out_snaps.clear();
    out_snaps.resize(6);
    max_ghost_iters_seen = 0;

    auto checkGlobalVol = [&](int step_id, double local_vol) -> bool {
        double global_vol = 0.0;
        MPI_Allreduce(&local_vol, &global_vol, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        double const rel_err = std::abs(global_vol - expected_box_vol) / expected_box_vol;
        if (!std::isfinite(global_vol) || rel_err > 1e-9) {
            std::ostringstream oss;
            oss << "Suite1 step " << step_id << " global volume mismatch: got="
                << HexDouble(global_vol) << " expected=" << expected_box_vol
                << " rel=" << rel_err;
            err = oss.str();
            return false;
        }
        return true;
    };

    // Step 0: Initial full BuildParallel
    tess.BuildParallel(pts, uniform_w, false, false);
    if (!CaptureSnapshot(tess, probes, true, ll, ur, out_snaps[0], err)) return false;
    max_ghost_iters_seen = std::max(max_ghost_iters_seen, out_snaps[0].ghost_iters);
    if (!checkGlobalVol(0, out_snaps[0].local_volume_sum)) return false;

    // Step 1: Move canonical points smoothly + BuildParallel (full migration + flips)
    std::vector<Vector3D> canonical = tess.getAllPoints();
    for (Vector3D& p : canonical) {
        p = DisplacePoint(p, ll, ur, 1, 0.035);
    }
    std::vector<double> w1(canonical.size(), 1.0);
    tess.BuildParallel(canonical, w1, false, false);
    if (!CaptureSnapshot(tess, probes, true, ll, ur, out_snaps[1], err)) return false;
    max_ghost_iters_seen = std::max(max_ghost_iters_seen, out_snaps[1].ghost_iters);
    if (!checkGlobalVol(1, out_snaps[1].local_volume_sum)) return false;

    // Step 2: Partial build (core r < 4.0 + ~12% scattered cells, suppressed rebalance & exchange)
    canonical = tess.getAllPoints();
    std::vector<double> w2(canonical.size(), 1.0);
    std::vector<std::size_t> subset2;
    for (std::size_t i = 0; i < canonical.size(); ++i) {
        double const r = std::sqrt(canonical[i].x * canonical[i].x +
                                   canonical[i].y * canonical[i].y +
                                   canonical[i].z * canonical[i].z);
        if (r < 4.0 || (SpatialHashPoint(canonical[i], 0x222ULL) % 8ULL) == 0ULL) {
            subset2.push_back(i);
        }
    }
    if (subset2.empty() && !canonical.empty()) subset2.push_back(0);
    tess.BuildPartiallyParallel(canonical, w2, subset2, true, true);
    if (!CaptureSnapshot(tess, probes, true, ll, ur, out_snaps[2], err)) return false;
    max_ghost_iters_seen = std::max(max_ghost_iters_seen, out_snaps[2].ghost_iters);

    // Step 3: Partial build with ONE RANK EMPTY (rank == size - 1 builds 0 cells!)
    std::vector<std::size_t> subset3;
    if (rank != size - 1) {
        for (std::size_t i = 0; i < canonical.size(); ++i) {
            if ((SpatialHashPoint(canonical[i], 0x333ULL) % 4ULL) == 0ULL) {
                subset3.push_back(i);
            }
        }
        if (subset3.empty() && !canonical.empty()) subset3.push_back(0);
    }
    tess.BuildPartiallyParallel(canonical, w2, subset3, true, true);
    if (!CaptureSnapshot(tess, probes, true, ll, ur, out_snaps[3], err)) return false;
    max_ghost_iters_seen = std::max(max_ghost_iters_seen, out_snaps[3].ghost_iters);

    // Step 4: Larger move + strongly non-uniform weights -> BuildParallel (triggers Hilbert rebalance!)
    std::vector<Vector3D> moved4 = canonical;
    std::vector<double> skewed_w(moved4.size(), 1.0);
    for (std::size_t i = 0; i < moved4.size(); ++i) {
        moved4[i] = DisplacePoint(moved4[i], ll, ur, 4, 0.06);
        double const r = std::sqrt(moved4[i].x * moved4[i].x +
                                   moved4[i].y * moved4[i].y +
                                   moved4[i].z * moved4[i].z);
        skewed_w[i] = (r < 6.0) ? 25.0 : ((moved4[i].x > 0.0) ? 4.0 : 1.0);
    }
    tess.BuildParallel(moved4, skewed_w, false, false);
    if (!CaptureSnapshot(tess, probes, true, ll, ur, out_snaps[4], err)) return false;
    max_ghost_iters_seen = std::max(max_ghost_iters_seen, out_snaps[4].ghost_iters);
    if (!checkGlobalVol(4, out_snaps[4].local_volume_sum)) return false;

    // Step 5: Partial build (~40% active) immediately after rebalanced BuildParallel
    canonical = tess.getAllPoints();
    std::vector<double> w5(canonical.size(), 1.0);
    std::vector<std::size_t> subset5;
    for (std::size_t i = 0; i < canonical.size(); ++i) {
        if ((SpatialHashPoint(canonical[i], 0x555ULL) % 5ULL) < 2ULL) {
            subset5.push_back(i);
        }
    }
    if (subset5.empty() && !canonical.empty()) subset5.push_back(0);
    tess.BuildPartiallyParallel(canonical, w5, subset5, true, true);
    if (!CaptureSnapshot(tess, probes, true, ll, ur, out_snaps[5], err)) return false;
    max_ghost_iters_seen = std::max(max_ghost_iters_seen, out_snaps[5].ghost_iters);

    return true;
}

// ============================================================================
// Suite 2: Exact Cospherical Lattice + Tight Micro-Cluster + Perturbation
//   - Pure dyadic 8x8x8 exact lattice (512 pts -> 100% cospherical cubes,
//     flip44, LatticePredicateScope, CleanSameLine) + 48 tightly clustered
//     points in [0.125, 0.125 + 1e-5]^3 (deep octree & near-degenerate spheres)
//     + 16 near-boundary points.
//   - Step 0: BuildParallel (exact lattice)
//   - Step 1: BuildPartiallyParallel (~50% subset incl. micro-cluster)
//   - Step 2: Tiny 1e-12 perturbation breaking cospherical ties -> BuildParallel
//             (uncertain orient3d/insphere filter + cpp_dec_float_50 fallback)
// ============================================================================
std::vector<Vector3D> BuildSuite2Points(int rank, int size) {
    std::vector<Vector3D> global_pts;
    global_pts.reserve(580);

    // Exact dyadic 8x8x8 Cartesian lattice in [0, 1]^3
    for (int ix = 0; ix < 8; ++ix) {
        for (int iy = 0; iy < 8; ++iy) {
            for (int iz = 0; iz < 8; ++iz) {
                global_pts.emplace_back((static_cast<double>(ix) + 0.5) * 0.125,
                                        (static_cast<double>(iy) + 0.5) * 0.125,
                                        (static_cast<double>(iz) + 0.5) * 0.125);
            }
        }
    }

    // Tight micro-cluster in [0.125, 0.125 + 1e-5]^3 (stresses flat octree depth & circumspheres)
    SplitMix64 rng_mc(0x52c1a5ULL);
    for (int i = 0; i < 48; ++i) {
        global_pts.emplace_back(0.125 + rng_mc.nextRange(1e-7, 1e-5),
                                0.125 + rng_mc.nextRange(1e-7, 1e-5),
                                0.125 + rng_mc.nextRange(1e-7, 1e-5));
    }

    // Near-boundary points at corners & face centers
    double const eps = 1e-4;
    for (int mask = 0; mask < 8; ++mask) {
        global_pts.emplace_back((mask & 1) ? 1.0 - eps : eps,
                                (mask & 2) ? 1.0 - eps : eps,
                                (mask & 4) ? 1.0 - eps : eps);
    }
    for (int axis = 0; axis < 3; ++axis) {
        for (int side = 0; side < 2; ++side) {
            double const c = side == 0 ? eps : (1.0 - eps);
            global_pts.emplace_back(axis == 0 ? c : 0.5,
                                    axis == 1 ? c : 0.5,
                                    axis == 2 ? c : 0.5);
        }
    }

    std::vector<Vector3D> my_pts;
    for (std::size_t idx = 0; idx < global_pts.size(); ++idx) {
        if (static_cast<int>(idx % static_cast<std::size_t>(size)) == rank) {
            my_pts.push_back(global_pts[idx]);
        }
    }
    return my_pts;
}

bool RunSuite2Sequence(SwitchConfig const& cfg,
                       int rank,
                       int size,
                       std::vector<MeshSnapshot>& out_snaps,
                       std::string& err) {
    Vector3D const ll(0.0, 0.0, 0.0);
    Vector3D const ur(1.0, 1.0, 1.0);
    std::vector<Vector3D> probes = BuildProbes(ll, ur, 0x22223333ULL);
    // Add probes right inside the micro-cluster and on exact lattice midpoints
    probes.emplace_back(0.125005, 0.125005, 0.125005);
    probes.emplace_back(0.125, 0.125, 0.125);
    probes.emplace_back(0.5, 0.5, 0.5);

    ApplySwitchConfig(cfg);
    Voronoi3D tess(ll, ur);
    std::vector<Vector3D> pts = BuildSuite2Points(rank, size);
    std::vector<double> w0(pts.size(), 1.0);

    out_snaps.clear();
    out_snaps.resize(3);

    auto checkGlobalVol = [&](int step_id, double local_vol) -> bool {
        double global_vol = 0.0;
        MPI_Allreduce(&local_vol, &global_vol, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        if (!std::isfinite(global_vol) || std::abs(global_vol - 1.0) > 1e-9) {
            std::ostringstream oss;
            oss << "Suite2 step " << step_id << " global volume mismatch: got=" << HexDouble(global_vol);
            err = oss.str();
            return false;
        }
        return true;
    };

    // Step 0: Exact lattice + micro-cluster full BuildParallel
    tess.BuildParallel(pts, w0, false, false);
    if (!CaptureSnapshot(tess, probes, true, ll, ur, out_snaps[0], err)) return false;
    if (!checkGlobalVol(0, out_snaps[0].local_volume_sum)) return false;

    // Step 1: Partial build (~50% active, always including micro-cluster points)
    std::vector<Vector3D> canonical = tess.getAllPoints();
    std::vector<double> w1(canonical.size(), 1.0);
    std::vector<std::size_t> subset1;
    for (std::size_t i = 0; i < canonical.size(); ++i) {
        bool const in_cluster = (canonical[i].x >= 0.12 && canonical[i].x <= 0.13 &&
                                 canonical[i].y >= 0.12 && canonical[i].y <= 0.13 &&
                                 canonical[i].z >= 0.12 && canonical[i].z <= 0.13);
        if (in_cluster || (SpatialHashPoint(canonical[i], 0x444ULL) & 1ULL) == 0ULL) {
            subset1.push_back(i);
        }
    }
    if (subset1.empty() && !canonical.empty()) subset1.push_back(0);
    tess.BuildPartiallyParallel(canonical, w1, subset1, true, true);
    if (!CaptureSnapshot(tess, probes, true, ll, ur, out_snaps[1], err)) return false;

    // Step 2: Tiny 1e-12 deterministic perturbation breaking cospherical ties -> BuildParallel
    std::vector<Vector3D> perturbed = canonical;
    for (Vector3D& p : perturbed) {
        std::uint64_t const h = SpatialHashPoint(p, 0x9999ULL);
        auto signedUnit = [](std::uint64_t bits) {
            return (static_cast<double>(bits & 0xfffffULL) / 524288.0) - 1.0;
        };
        p.x = ClampBox(p.x + 1e-12 * signedUnit(h), 1e-6, 1.0 - 1e-6);
        p.y = ClampBox(p.y + 1e-12 * signedUnit(h >> 20), 1e-6, 1.0 - 1e-6);
        p.z = ClampBox(p.z + 1e-12 * signedUnit(h >> 40), 1e-6, 1.0 - 1e-6);
    }
    tess.BuildParallel(perturbed, w1, false, false);
    if (!CaptureSnapshot(tess, probes, true, ll, ur, out_snaps[2], err)) return false;
    if (!checkGlobalVol(2, out_snaps[2].local_volume_sum)) return false;

    return true;
}

// ============================================================================
// Suite 3: 1-Rank / MPI_COMM_SELF Subtests
//   - 3a (ALL ranks execute local Voronoi3D::Build + BuildPartially, which runs
//         BringGhostPointsToBuild(MPI_COMM_SELF) and pre-existing UpdateCMs ->
//         SyncPartialBuildData; also runs standalone under mpirun -np 1!):
//         3 moving/partial steps across baseline + all 12 switch configs.
//   - 3b (Rank 0 ONLY -> proves ZERO MPI_COMM_WORLD collectives in M2a!):
//         DistributedOctEnvironmentAgent(MPI_COMM_SELF) + DistributedOctTree
//         getIntersectingRanks / getClosestFurthestPointsByRanks /
//         getClosestFurthestPointOfRank / onExchange across M2a = 0, 1, 2.
//   - 3c (Rank 0 ONLY -> proves ZERO MPI_COMM_WORLD collectives in M2a!):
//         BuffersManager<int>(MPI_COMM_SELF) across flatRoutingMode = 0, 1, 2,
//         draining self-receives before Destroy().
// ============================================================================
std::vector<Vector3D> BuildSuite3Points() {
    // Exact 5x5x5 lattice + 64 multi-scale clustered core + 64 perturbed outer points = 253 pts
    std::vector<Vector3D> init_pts;
    init_pts.reserve(253);
    for (int ix = 0; ix < 5; ++ix) {
        for (int iy = 0; iy < 5; ++iy) {
            for (int iz = 0; iz < 5; ++iz) {
                init_pts.emplace_back(1.0 + 2.0 * static_cast<double>(ix),
                                      1.0 + 2.0 * static_cast<double>(iy),
                                      1.0 + 2.0 * static_cast<double>(iz));
            }
        }
    }
    SplitMix64 rng(0x53c0deULL);
    for (int i = 0; i < 64; ++i) {
        init_pts.emplace_back(5.0 + rng.nextRange(-0.08, 0.08),
                              5.0 + rng.nextRange(-0.08, 0.08),
                              5.0 + rng.nextRange(-0.08, 0.08));
    }
    for (int i = 0; i < 64; ++i) {
        init_pts.emplace_back(rng.nextRange(0.05, 9.95),
                              rng.nextRange(0.05, 9.95),
                              rng.nextRange(0.05, 9.95));
    }
    return init_pts;
}

bool RunSuite3aLocalVoronoi(std::string& err) {
    Vector3D const ll(0.0, 0.0, 0.0);
    Vector3D const ur(10.0, 10.0, 10.0);
    double const expected_vol = 1000.0;
    std::vector<Vector3D> const probes = BuildProbes(ll, ur, 0x33334444ULL);
    std::vector<Vector3D> const init_pts = BuildSuite3Points();

    auto runLocal3Steps = [&](SwitchConfig const& cfg, std::vector<MeshSnapshot>& snaps) -> bool {
        ApplySwitchConfig(cfg);
        Voronoi3D tess(ll, ur);
        snaps.clear();
        snaps.resize(3);

        // Step 0: Full local Build (BringGhostPointsToBuild(MPI_COMM_SELF))
        tess.Build(init_pts);
        if (!CaptureSnapshot(tess, probes, false, ll, ur, snaps[0], err)) return false;
        if (std::abs(snaps[0].local_volume_sum - expected_vol) / expected_vol > 1e-9) {
            std::ostringstream oss;
            oss << "Suite3a step 0 volume mismatch: " << HexDouble(snaps[0].local_volume_sum);
            err = oss.str();
            return false;
        }

        // Step 1: Local BuildPartially (30% subset)
        std::vector<std::size_t> subset;
        for (std::size_t i = 0; i < init_pts.size(); ++i) {
            if ((i % 3) == 0) subset.push_back(i);
        }
        tess.BuildPartially(init_pts, subset);
        if (!CaptureSnapshot(tess, probes, false, ll, ur, snaps[1], err)) return false;

        // Step 2: Displaced local Build (checks cached tetra_centers_ invalidation + myPointsTree rebuild)
        std::vector<Vector3D> moved = init_pts;
        for (Vector3D& p : moved) {
            p = DisplacePoint(p, ll, ur, 2, 0.025);
        }
        tess.Build(moved);
        if (!CaptureSnapshot(tess, probes, false, ll, ur, snaps[2], err)) return false;
        if (std::abs(snaps[2].local_volume_sum - expected_vol) / expected_vol > 1e-9) {
            std::ostringstream oss;
            oss << "Suite3a step 2 volume mismatch: " << HexDouble(snaps[2].local_volume_sum);
            err = oss.str();
            return false;
        }
        return true;
    };

    SwitchConfig const base_cfg{"BASE", 0, 0, 0, 0, 0};
    std::vector<MeshSnapshot> base_snaps;
    if (!runLocal3Steps(base_cfg, base_snaps)) {
        err = "Suite3a BASE failed: " + err;
        return false;
    }

    for (SwitchConfig const& cfg : BuildSwitchMatrix()) {
        std::vector<MeshSnapshot> cand_snaps;
        if (!runLocal3Steps(cfg, cand_snaps)) {
            err = std::string("Suite3a ") + cfg.name + " failed: " + err;
            return false;
        }
        for (std::size_t s = 0; s < base_snaps.size(); ++s) {
            std::string diff;
            if (!CompareSnapshotsBitwise(base_snaps[s], cand_snaps[s], diff)) {
                std::ostringstream oss;
                oss << "Suite3a " << cfg.name << " step " << s << ": " << diff;
                err = oss.str();
                return false;
            }
        }
    }
    ApplySwitchConfig({"BASE", 0, 0, 0, 0, 0});
    return true;
}

bool RunSuite3bcCommSelfOnRank0(std::string& err) {
    Vector3D const ll(0.0, 0.0, 0.0);
    Vector3D const ur(10.0, 10.0, 10.0);
    std::vector<Vector3D> const probes = BuildProbes(ll, ur, 0x33334444ULL);
    std::vector<Vector3D> const init_pts = BuildSuite3Points();

    // --- 3b: DistributedOctEnvironmentAgent on MPI_COMM_SELF (commSize == 1) across M2a = 0, 1, 2 ---
    struct EnvAgentResult {
        std::vector<std::vector<int>> intersecting;
        std::vector<std::pair<double, double>> closest_dense;
        std::vector<std::pair<double, double>> closest_restricted;
    };

    auto runEnvSelf = [&](int m2a_mode, EnvAgentResult& res) -> bool {
        ApplySwitchConfig({"ENV_SELF", 0, m2a_mode, 0, 0, 0});
        DistributedOctEnvironmentAgent<Vector3D> agent(ll, ur, init_pts, nullptr, MPI_COMM_SELF);
        if (agent.GetFlatRoutingMode() != m2a_mode) {
            std::ostringstream oss;
            oss << "Suite3b agent GetFlatRoutingMode()=" << agent.GetFlatRoutingMode()
                << " expected=" << m2a_mode;
            err = oss.str();
            return false;
        }

        // Also test onExchange with moved points (triggers rebuildTree on MPI_COMM_SELF!)
        std::vector<Vector3D> moved = init_pts;
        for (Vector3D& p : moved) {
            p = DisplacePoint(p, ll, ur, 3, 0.04);
        }
        agent.onExchange(moved);

        auto const oct = agent.getOctTree();
        if (oct == nullptr) {
            err = "Suite3b null octTree";
            return false;
        }

        res.intersecting.clear();
        res.closest_dense.clear();
        res.closest_restricted.clear();
        std::array<double, 4> const radii = {0.01, 0.5, 2.5, 15.0};
        for (std::size_t i = 0; i < probes.size(); ++i) {
            double const rad = radii[i % radii.size()];
            auto ranks_set = agent.getIntersectingRanks(probes[i], rad);
            res.intersecting.emplace_back(ranks_set.begin(), ranks_set.end());

            auto dense = agent.getClosestFurthestPointsByRanks(probes[i]);
            if (dense.size() != 1) {
                err = "Suite3b dense size != 1 on MPI_COMM_SELF";
                return false;
            }
            res.closest_dense.push_back(dense[0]);

            std::size_t leaves_eval = 0;
            auto restr = oct->getClosestFurthestPointOfRank(probes[i], 0, leaves_eval);
            if (!BitwiseEqualDouble(dense[0].first, restr.first) ||
                !BitwiseEqualDouble(dense[0].second, restr.second)) {
                std::ostringstream oss;
                oss << "Suite3b mode=" << m2a_mode << " probe=" << i
                    << " dense vs restricted mismatch";
                err = oss.str();
                return false;
            }
            res.closest_restricted.push_back(restr);
        }
        return true;
    };

    EnvAgentResult env_base;
    if (!runEnvSelf(0, env_base)) return false;
    for (int m2a_mode : {1, 2}) {
        EnvAgentResult env_cand;
        if (!runEnvSelf(m2a_mode, env_cand)) return false;
        if (env_cand.intersecting != env_base.intersecting) {
            std::ostringstream oss;
            oss << "Suite3b M2a=" << m2a_mode << " getIntersectingRanks mismatch on MPI_COMM_SELF";
            err = oss.str();
            return false;
        }
        for (std::size_t i = 0; i < env_base.closest_dense.size(); ++i) {
            if (!BitwiseEqualDouble(env_base.closest_dense[i].first, env_cand.closest_dense[i].first) ||
                !BitwiseEqualDouble(env_base.closest_dense[i].second, env_cand.closest_dense[i].second) ||
                !BitwiseEqualDouble(env_base.closest_restricted[i].first, env_cand.closest_restricted[i].first) ||
                !BitwiseEqualDouble(env_base.closest_restricted[i].second, env_cand.closest_restricted[i].second)) {
                std::ostringstream oss;
                oss << "Suite3b M2a=" << m2a_mode << " closest/furthest bitwise mismatch at probe=" << i;
                err = oss.str();
                return false;
            }
        }
    }

    // --- 3c: BuffersManager<int> on MPI_COMM_SELF (commSize == 1) across flatRoutingMode = 0, 1, 2 ---
    for (int m2a_mode : {0, 1, 2}) {
        std::vector<int> received;
        auto cb = [&received](int const* vals, std::size_t count, rank_t from_rank) {
            if (from_rank != 0) {
                throw std::runtime_error("Suite3c unexpected from_rank on MPI_COMM_SELF");
            }
            received.insert(received.end(), vals, vals + count);
        };
        BuffersManager<int> bm(MPI_COMM_SELF, cb, 7700 + m2a_mode,
                               sizeof(int) * 16, sizeof(int) * 4, 2, 8,
                               std::vector<rank_t>{}, m2a_mode);
        if (bm.GetFlatRoutingMode() != m2a_mode) {
            err = "Suite3c BuffersManager GetFlatRoutingMode mismatch";
            return false;
        }
        std::vector<int> expected;
        for (int v = 1; v <= 37; ++v) {
            bm.Add(0, v * 10 + m2a_mode);
            expected.push_back(v * 10 + m2a_mode);
            bm.Receive();
            if ((v % 5) == 0) {
                bm.HandleIncomingOutcoming();
            }
        }
        bm.DispatchAll();
        // Drain self-sends before Destroy() so MPI_Issend -> CompleteSends(MPI_Waitall) never stalls on self.
        for (int spin = 0; spin < 10000 && bm.GetRecvCounter() < bm.GetSentCounter(); ++spin) {
            bm.Receive();
        }
        bm.Destroy();
        if (received != expected) {
            std::ostringstream oss;
            oss << "Suite3c BuffersManager mode=" << m2a_mode
                << " received size=" << received.size() << " expected=" << expected.size();
            err = oss.str();
            return false;
        }
    }

    // Restore defaults after Suite 3
    ApplySwitchConfig({"BASE", 0, 0, 0, 0, 0});
    return true;
}

bool ValidateInvalidModeRejection(std::string& err) {
    auto expectReject = [&](char const* name, auto setter, int bad_val) -> bool {
        try {
            setter(bad_val);
        } catch (std::invalid_argument const&) {
            return true;
        } catch (std::exception const& e) {
            std::ostringstream oss;
            oss << name << "(" << bad_val << ") threw unexpected exception: " << e.what();
            err = oss.str();
            return false;
        }
        std::ostringstream oss;
        oss << name << "(" << bad_val << ") did not throw std::invalid_argument";
        err = oss.str();
        return false;
    };

    if (!expectReject("SetFlatLocalTreeMode", MadVoro::SetFlatLocalTreeMode, -1)) return false;
    if (!expectReject("SetFlatLocalTreeMode", MadVoro::SetFlatLocalTreeMode, 3)) return false;
    if (!expectReject("SetFlatRoutingMode", MadVoro::SetFlatRoutingMode, -1)) return false;
    if (!expectReject("SetFlatRoutingMode", MadVoro::SetFlatRoutingMode, 3)) return false;
    if (!expectReject("SetDelaunayFastMode", MadVoro::SetDelaunayFastMode, -1)) return false;
    if (!expectReject("SetDelaunayFastMode", MadVoro::SetDelaunayFastMode, 3)) return false;
    if (!expectReject("SetVoronoiFastMode", MadVoro::SetVoronoiFastMode, -1)) return false;
    if (!expectReject("SetVoronoiFastMode", MadVoro::SetVoronoiFastMode, 3)) return false;
    ApplySwitchConfig({"BASE", 0, 0, 0, 0, 0});
    return true;
}

} // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int fpe_armed = 0;
#ifdef __linux__
    feclearexcept(FE_ALL_EXCEPT);
    if (feenableexcept(FE_DIVBYZERO | FE_INVALID | FE_OVERFLOW) != -1) {
        fpe_armed = 1;
    }
#endif

    int all_pass = 1;
    auto reportFailure = [&](char const* stage, std::string const& msg) {
        if (!msg.empty()) {
            std::fprintf(stderr, "[rank %d] FAIL %s: %s\n", rank, stage, msg.c_str());
            std::fflush(stderr);
        }
        all_pass = 0;
    };

    try {
        // 0. Negative switch validation
        {
            std::string err;
            bool const ok = ValidateInvalidModeRejection(err);
            if (!GlobalAllOk(ok, MPI_COMM_WORLD)) {
                reportFailure("InvalidModeRejection", err);
            } else if (rank == 0) {
                std::printf("PASS InvalidModeRejection (4 setters x {-1, 3})\n");
                std::fflush(stdout);
            }
        }

        // 1. Suite 1: Multi-rank multi-scale + near-cospherical 6-step moving/partial/empty-rank/rebalance
        if (all_pass && size >= 2) {
            SwitchConfig const base_cfg{"BASE", 0, 0, 0, 0, 0};
            std::vector<MeshSnapshot> base_snaps;
            std::size_t base_max_ghost = 0;
            std::string err;
            bool ok = RunSuite1Sequence(base_cfg, rank, size, base_snaps, base_max_ghost, err);
            if (!GlobalAllOk(ok, MPI_COMM_WORLD)) {
                reportFailure("Suite1 BASE", err);
            } else {
                std::size_t global_max_ghost = 0;
                MPI_Allreduce(&base_max_ghost, &global_max_ghost, 1, MPI_UNSIGNED_LONG, MPI_MAX, MPI_COMM_WORLD);
                if (global_max_ghost < 2) {
                    if (rank == 0) {
                        std::fprintf(stderr, "WARN Suite1 max_ghost_iters=%zu (< 2)\n", global_max_ghost);
                    }
                }
                for (SwitchConfig const& cfg : BuildSwitchMatrix()) {
                    std::vector<MeshSnapshot> cand_snaps;
                    std::size_t cand_max_ghost = 0;
                    std::string cerr;
                    bool cok = RunSuite1Sequence(cfg, rank, size, cand_snaps, cand_max_ghost, cerr);
                    if (cok) {
                        for (std::size_t s = 0; s < base_snaps.size(); ++s) {
                            std::string diff;
                            if (!CompareSnapshotsBitwise(base_snaps[s], cand_snaps[s], diff)) {
                                std::ostringstream oss;
                                oss << "step=" << s << " " << diff;
                                cerr = oss.str();
                                cok = false;
                                break;
                            }
                        }
                    }
                    if (!GlobalAllOk(cok, MPI_COMM_WORLD)) {
                        reportFailure((std::string("Suite1 ") + cfg.name).c_str(), cerr);
                        break;
                    }
                }
                if (all_pass && rank == 0) {
                    std::printf("PASS Suite1 MultiScaleMoving6Step (12 configs x 6 steps, 0-ULP bitwise, max_ghost_iters=%zu)\n",
                                global_max_ghost);
                    std::fflush(stdout);
                }
            }
        }

        // 2. Suite 2: Multi-rank exact cospherical lattice + tight micro-cluster + 1e-12 perturbation
        if (all_pass && size >= 2) {
            SwitchConfig const base_cfg{"BASE", 0, 0, 0, 0, 0};
            std::vector<MeshSnapshot> base_snaps;
            std::string err;
            bool ok = RunSuite2Sequence(base_cfg, rank, size, base_snaps, err);
            if (!GlobalAllOk(ok, MPI_COMM_WORLD)) {
                reportFailure("Suite2 BASE", err);
            } else {
                for (SwitchConfig const& cfg : BuildSwitchMatrix()) {
                    std::vector<MeshSnapshot> cand_snaps;
                    std::string cerr;
                    bool cok = RunSuite2Sequence(cfg, rank, size, cand_snaps, cerr);
                    if (cok) {
                        for (std::size_t s = 0; s < base_snaps.size(); ++s) {
                            std::string diff;
                            if (!CompareSnapshotsBitwise(base_snaps[s], cand_snaps[s], diff)) {
                                std::ostringstream oss;
                                oss << "step=" << s << " " << diff;
                                cerr = oss.str();
                                cok = false;
                                break;
                            }
                        }
                    }
                    if (!GlobalAllOk(cok, MPI_COMM_WORLD)) {
                        reportFailure((std::string("Suite2 ") + cfg.name).c_str(), cerr);
                        break;
                    }
                }
                if (all_pass && rank == 0) {
                    std::printf("PASS Suite2 DegenerateExactLatticeAndMicroCluster (12 configs x 3 steps, 0-ULP bitwise)\n");
                    std::fflush(stdout);
                }
            }
        }

        // 3a. Local Voronoi3D::Build / BuildPartially (BringGhostPointsToBuild(MPI_COMM_SELF);
        //     all ranks participate because pre-existing UpdateCMs -> SyncPartialBuildData syncs on MPI_COMM_WORLD)
        if (all_pass) {
            std::string err;
            bool const ok = RunSuite3aLocalVoronoi(err);
            if (!GlobalAllOk(ok, MPI_COMM_WORLD)) {
                reportFailure("Suite3a LocalVoronoi", err);
            } else if (rank == 0) {
                std::printf("PASS Suite3a LocalVoronoiBuild (12 configs x 3 steps, BringGhostPointsToBuild(MPI_COMM_SELF), 0-ULP bitwise)\n");
                std::fflush(stdout);
            }
        }

        // 3b & 3c. Strict 1-rank MPI_COMM_SELF subtests on rank 0 ONLY (proves 0 MPI_COMM_WORLD collectives in M2a!)
        if (all_pass) {
            std::string err;
            bool ok = true;
            if (rank == 0) {
                ok = RunSuite3bcCommSelfOnRank0(err);
            }
            MPI_Barrier(MPI_COMM_WORLD);
            if (!GlobalAllOk(ok, MPI_COMM_WORLD)) {
                reportFailure("Suite3bc CommSelfRank0", err);
            } else if (rank == 0) {
                std::printf("PASS Suite3bc CommSelfSingleRank (DistributedOctEnvAgent + BuffersManager on MPI_COMM_SELF, rank 0 only, 0 world collectives)\n");
                std::fflush(stdout);
            }
        }
    } catch (std::exception const& e) {
        std::fprintf(stderr, "[rank %d] UNCAUGHT EXCEPTION: %s\n", rank, e.what());
        std::fflush(stderr);
        all_pass = 0;
    } catch (...) {
        std::fprintf(stderr, "[rank %d] UNCAUGHT UNKNOWN EXCEPTION\n", rank);
        std::fflush(stderr);
        all_pass = 0;
    }

    int global_pass = 0;
    MPI_Allreduce(&all_pass, &global_pass, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if (rank == 0) {
        std::printf("WAVE2B_MADVORO_TEST ranks=%d fpe_armed=%d pass=%d\n", size, fpe_armed, global_pass);
        std::fflush(stdout);
    }

    MPI_Finalize();
    return global_pass ? 0 : 1;
}
