// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Domain/BlockLogicalCoordinates.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

#include "DataStructures/IdPair.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "DataStructures/Tensor/TypeAliases.hpp"
#include "Domain/Block.hpp"
#include "Domain/Domain.hpp"
#include "Domain/FunctionsOfTime/FunctionOfTime.hpp"
#include "Domain/Structure/BlockId.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Domain/Structure/Side.hpp"
#include "Utilities/Algorithm.hpp"
#include "Utilities/EqualWithinRoundoff.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/GenerateInstantiations.hpp"
#include "Utilities/Literals.hpp"
#include "Utilities/Numeric.hpp"

namespace {
// The block-logical coordinates of the point as the block's map inverse returns
// them, i.e. not yet snapped to the block's faces or checked to be in the block
template <size_t Dim, typename Fr>
std::optional<tnsr::I<double, Dim, ::Frame::BlockLogical>>
unsnapped_block_logical_coordinates(
    const tnsr::I<double, Dim, Fr>& input_point, const Block<Dim>& block,
    const double time, const domain::FunctionsOfTimeMap& functions_of_time) {
  std::optional<tnsr::I<double, Dim, ::Frame::BlockLogical>> logical_point{};
  if (block.is_time_dependent()) {
    if constexpr (std::is_same_v<Fr, ::Frame::Inertial>) {
      // Point is in the inertial frame, so we need to map to the grid
      // frame and then the logical frame.
      const auto moving_inv = block.moving_mesh_grid_to_inertial_map().inverse(
          input_point, time, functions_of_time);
      if (not moving_inv.has_value()) {
        return std::nullopt;
      }
      // logical to grid map is time-independent.
      logical_point =
          block.moving_mesh_logical_to_grid_map().inverse(moving_inv.value());
    } else if constexpr (std::is_same_v<Fr, ::Frame::Distorted>) {
      // Point is in the distorted frame, so we need to map to the grid
      // frame and then the logical frame.
      if (not block.has_distorted_frame()) {
        // Note that block.has_distorted_frame() can be different for
        // different Blocks.  However, the template parameter Frame is
        // compile-time and is the same for all Blocks.
        //
        // Explanation of the logic here:
        // 1. Recall that block_logical_coordinates loops through all the
        //    Blocks, and skips all the Blocks except for the first Block
        //    it finds that contains the point x.
        // 2. If Frame is ::Frame::Distorted but
        //    block.has_distorted_frame() is false, then this block
        //    cannot contain the point x. Therefore, we should simply
        //    skip this block.  If it turns out that no blocks contain
        //    the point x, then we will get an error later.
        //    (Note that our primary use case for ::Frame::Distorted is to
        //    find an apparent horizon in the distorted frame. In that
        //    case, only the Blocks near a horizon have a distorted frame
        //    because only those Blocks have distortion maps. Thus,
        //    the Blocks that are skipped here are those that are far
        //    from horizons).
        return std::nullopt;  // Not in this block
      }
      const auto moving_inv = block.moving_mesh_grid_to_distorted_map().inverse(
          input_point, time, functions_of_time);
      if (not moving_inv.has_value()) {
        return std::nullopt;  // Not in this block
      }
      // logical to grid map is time-independent.
      logical_point =
          block.moving_mesh_logical_to_grid_map().inverse(moving_inv.value());
    } else {
      // frame is different than ::Frame::Inertial or ::Frame::Distorted.
      // Currently 'time' is unused in this branch.
      // To make the compiler happy, need to trick it to think that
      // 'time' is used.
      (void)time;
      // Currently we only support Grid, Distorted and Inertial
      // frames in the block, so make sure Frame is
      // ::Frame::Grid. (The Inertial and Distorted cases were
      // handled above.)
      static_assert(std::is_same_v<Fr, ::Frame::Grid>,
                    "Cannot convert from given frame to Grid frame");

      // Point is in the grid frame, just map to logical frame.
      logical_point =
          block.moving_mesh_logical_to_grid_map().inverse(input_point);
    }
  } else {  // not block.is_time_dependent()
    if constexpr (std::is_same_v<Fr, ::Frame::Inertial>) {
      logical_point = block.stationary_map().inverse(input_point);
    } else {
      // If the map is time-independent, then the grid, distorted, and
      // inertial frames are the same.  So if we are in the grid
      // or distorted frames, convert to the inertial frame
      // (this conversion is just a type conversion).
      // Otherwise throw a static_assert.
      static_assert(std::is_same_v<Fr, ::Frame::Grid> or
                        std::is_same_v<Fr, ::Frame::Distorted>,
                    "Cannot convert from given frame to Inertial frame");
      tnsr::I<double, Dim, ::Frame::Inertial> x_inertial(0.0);
      for (size_t d = 0; d < Dim; ++d) {
        x_inertial.get(d) = input_point.get(d);
      }
      logical_point = block.stationary_map().inverse(x_inertial);
    }
  }

  return logical_point;
}

// Maps block-logical coordinates to the frame `Fr` with the block's maps, as
// the inverse of `unsnapped_block_logical_coordinates`
template <size_t Dim, typename Fr>
tnsr::I<double, Dim, Fr> map_block_logical_coordinates(
    const tnsr::I<double, Dim, ::Frame::BlockLogical>& logical_point,
    const Block<Dim>& block, const double time,
    const domain::FunctionsOfTimeMap& functions_of_time) {
  if (block.is_time_dependent()) {
    const auto x_grid = block.moving_mesh_logical_to_grid_map()(logical_point);
    if constexpr (std::is_same_v<Fr, ::Frame::Inertial>) {
      return block.moving_mesh_grid_to_inertial_map()(x_grid, time,
                                                      functions_of_time);
    } else if constexpr (std::is_same_v<Fr, ::Frame::Distorted>) {
      return block.moving_mesh_grid_to_distorted_map()(x_grid, time,
                                                       functions_of_time);
    } else {
      static_assert(std::is_same_v<Fr, ::Frame::Grid>,
                    "Cannot convert from Grid frame to given frame");
      (void)time;
      (void)functions_of_time;
      return x_grid;
    }
  } else {
    const auto x_inertial = block.stationary_map()(logical_point);
    tnsr::I<double, Dim, Fr> result{};
    for (size_t d = 0; d < Dim; ++d) {
      result.get(d) = x_inertial.get(d);
    }
    return result;
  }
}

// Whether the logical coordinate in dimension `d` is bounded by the block's
// faces, i.e. must lie in [-1, 1]
template <size_t Dim>
bool is_bounded(const Block<Dim>& block, const size_t d) {
  const auto topology = gsl::at(block.topologies(), d);
  return topology == domain::Topology::I1 or
         topology == domain::Topology::B1Radial or
         topology == domain::Topology::B2Radial or
         topology == domain::Topology::B3Radial;
}

// Snaps logical coordinates within roundoff of the block's faces (and center)
// to them, and returns `std::nullopt` if the point is outside the block
template <size_t Dim>
std::optional<tnsr::I<double, Dim, ::Frame::BlockLogical>> snap_to_block(
    std::optional<tnsr::I<double, Dim, ::Frame::BlockLogical>> logical_point,
    const Block<Dim>& block) {
  if (not logical_point.has_value()) {
    return std::nullopt;
  }

  for (size_t d = 0; d < Dim; ++d) {
    if (is_bounded(block, d)) {
      // Map inverses may report logical coordinates outside [-1, 1] due to
      // numerical roundoff error. In that case we clamp them to -1 or 1 so
      // that a consistent block is chosen here independent of roundoff error.
      // Without this correction, points on block boundaries where both blocks
      // report logical coordinates outside [-1, 1] by roundoff error would
      // not be assigned to any block at all, even though they lie in the
      // domain.
      if (equal_within_roundoff(logical_point->get(d), 1.0)) {
        logical_point->get(d) = 1.0;
        continue;
      }
      if (equal_within_roundoff(logical_point->get(d), -1.0)) {
        logical_point->get(d) = -1.0;
        continue;
      }
      if (abs(logical_point->get(d)) > 1.0) {
        return std::nullopt;
      }
      // Also snap the center of the block to exactly 0.0 in case it is slightly
      // off due to roundoff error. This is important for the case of a point
      // that is exactly at the center of a block, e.g. for deterministic
      // interpolation.
      if (equal_within_roundoff(logical_point->get(d), 0.)) {
        logical_point->get(d) = 0.;
      }
    }
  }

  return logical_point;
}

// Points that no block contains within roundoff of its logical coordinates
// (see `block_logical_coordinates_single_point`) may still lie in a block
// within roundoff of their coordinates in the frame `Fr`.
//
// The snapping tolerance above is fixed in logical coordinates, but roundoff
// is not: the frame coordinates carry roundoff of order `epsilon * |x|`, and
// the map inverse multiplies it by the inverse Jacobian `|dxi/dx|`, which
// scales as 1 / (block size). Around a small block far from the origin, e.g.
// the shells around the small object of a binary with a large mass ratio, grid
// points on the block's faces therefore come back with logical coordinates
// outside [-1, 1] by more than the snapping tolerance (up to ~1e-12 for shells
// of radius ~2e-3 at |x| ~ 6, where |dxi/dx| ~ 2e3), and no block contains
// them. Raising the logical tolerance would not fix this for smaller blocks,
// and would accept points far outside large blocks (a logical tolerance of
// 1e-11 is a distance of 1e-6 in an outer shell of radius 1e5).
//
// So the tolerance is applied in the frame coordinates instead: for each block
// whose map inverse returns logical coordinates outside the block by less than
// `max_logical_excess`, clamp them to [-1, 1] and accept the block if the
// clamped point maps back to the input point within roundoff in the frame
// `Fr`, i.e. within `100 epsilon (|x_d| + max_d |x_d|)` in each component. The
// clamped point is a point of the block, so a point is accepted only if it is
// that close to the block, whatever the block's size. Of all accepted blocks
// the one with the smallest ID is chosen, as for points on shared boundaries.
//
// `max_logical_excess` only limits the cost (the forward map is evaluated only
// for blocks that miss the point by little): it must exceed the logical
// excess of any point that passes the frame check, about
// `|dxi/dx| * 200 epsilon |x|`, so it admits inverse Jacobians up to ~4e6 at
// |x| ~ 6 (blocks down to ~1e-6).
constexpr double max_logical_excess = 1.e-6;

template <size_t Dim, typename Fr>
BlockLogicalCoords<Dim> locate_within_frame_roundoff(
    const tnsr::I<double, Dim, Fr>& input_point,
    std::vector<std::pair<size_t, tnsr::I<double, Dim, ::Frame::BlockLogical>>>
        candidates,
    const Domain<Dim>& domain, const double time,
    const domain::FunctionsOfTimeMap& functions_of_time) {
  std::sort(
      candidates.begin(), candidates.end(),
      [](const auto& lhs, const auto& rhs) { return lhs.first < rhs.first; });
  double scale = 0.;
  for (size_t d = 0; d < Dim; ++d) {
    scale = std::max(scale, abs(input_point.get(d)));
  }
  for (auto& [block_id, logical_point] : candidates) {
    const auto& block = domain.blocks()[block_id];
    for (size_t d = 0; d < Dim; ++d) {
      if (is_bounded(block, d)) {
        logical_point.get(d) = std::clamp(logical_point.get(d), -1., 1.);
      }
    }
    const auto mapped_point = map_block_logical_coordinates<Dim, Fr>(
        logical_point, block, time, functions_of_time);
    bool is_same_point = true;
    for (size_t d = 0; d < Dim; ++d) {
      if (not equal_within_roundoff(
              mapped_point.get(d), input_point.get(d),
              std::numeric_limits<double>::epsilon() * 100.0, scale)) {
        is_same_point = false;
        break;
      }
    }
    if (is_same_point) {
      return make_id_pair(domain::BlockId(block_id), std::move(logical_point));
    }
  }
  return std::nullopt;
}
}  // namespace

template <size_t Dim, typename Fr>
std::optional<tnsr::I<double, Dim, ::Frame::BlockLogical>>
block_logical_coordinates_single_point(
    const tnsr::I<double, Dim, Fr>& input_point, const Block<Dim>& block,
    const double time, const domain::FunctionsOfTimeMap& functions_of_time) {
  return snap_to_block(unsnapped_block_logical_coordinates(
                           input_point, block, time, functions_of_time),
                       block);
}

template <size_t Dim, typename Fr>
BlockLogicalCoords<Dim> block_logical_coordinates_single_point(
    const tnsr::I<double, Dim, Fr>& input_point, const Domain<Dim>& domain,
    const double time, const domain::FunctionsOfTimeMap& functions_of_time,
    const std::optional<gsl::not_null<std::vector<size_t>*>> block_order) {
  // Check which block this point is in. Each point will be in one
  // and only one block, unless it is on a shared boundary.  In that
  // case, choose the matching block with the smallest block_id (also when a
  // block_order is provided, see below).
  if (block_order.has_value() and block_order.value()->empty()) {
    // If the block order is empty, fill it with the list of blocks in the
    // domain
    block_order.value()->resize(domain.blocks().size());
    alg::iota(*block_order.value(), 0_st);
  }
  const size_t num_blocks = block_order.has_value()
                                ? block_order.value()->size()
                                : domain.blocks().size();
  ASSERT(num_blocks <= domain.blocks().size(),
         "The block order has more entries than the domain has blocks.");
  // Blocks that miss the point by little more than roundoff, see
  // `locate_within_frame_roundoff`
  std::vector<std::pair<size_t, tnsr::I<double, Dim, ::Frame::BlockLogical>>>
      near_misses{};
  for (size_t i = 0; i < num_blocks; ++i) {
    size_t block_id = block_order.has_value() ? (*block_order.value())[i] : i;
    ASSERT(block_id < domain.blocks().size(),
           "Block ID " << block_id << " is out of bounds.");
    auto x_logical_unsnapped = unsnapped_block_logical_coordinates(
        input_point, domain.blocks()[block_id], time, functions_of_time);
    if (x_logical_unsnapped.has_value()) {
      double excess = 0.;
      for (size_t d = 0; d < Dim; ++d) {
        if (is_bounded(domain.blocks()[block_id], d)) {
          excess = std::max(excess, abs(x_logical_unsnapped->get(d)) - 1.);
        }
      }
      if (excess > 0. and excess < max_logical_excess) {
        near_misses.emplace_back(block_id, *x_logical_unsnapped);
      }
    }
    auto x_logical = snap_to_block(std::move(x_logical_unsnapped),
                                   domain.blocks()[block_id]);
    if (x_logical.has_value()) {
      // A point on a shared block boundary must be assigned to the block with
      // the smallest ID, independent of the block order. Otherwise the result
      // depends on the order in which points are processed (through the updates
      // to the block order below), which makes interpolation nondeterministic
      // because fields can be discontinuous across block boundaries. So if the
      // point is on a face of this block (points within roundoff of a face were
      // snapped to it above), check the blocks with smaller IDs first.
      // A point on a single face can only be shared with the neighbors across
      // that face (none if it's an external boundary), so we only check those.
      // Points on edges or corners can also be shared with blocks that aren't
      // face neighbors, so we check all blocks with smaller IDs.
      size_t num_faces = 0;
      std::optional<Direction<Dim>> face{};
      for (size_t d = 0; d < Dim; ++d) {
        if (abs(x_logical->get(d)) == 1.0) {
          ++num_faces;
          face = Direction<Dim>(
              d, x_logical->get(d) > 0.0 ? Side::Upper : Side::Lower);
        }
      }
      if (block_order.has_value() and block_id > 0 and num_faces > 0) {
        const auto& neighbors = domain.blocks()[block_id].neighbors();
        for (size_t lower_block_id = 0; lower_block_id < block_id;
             ++lower_block_id) {
          if (num_faces == 1 and
              not(neighbors.contains(*face) and
                  neighbors.at(*face).ids().contains(lower_block_id))) {
            continue;
          }
          // Respect a block order that is restricted to a subset of blocks
          if (num_blocks < domain.blocks().size() and
              not alg::found(*block_order.value(), lower_block_id)) {
            continue;
          }
          auto x_logical_in_lower_block =
              block_logical_coordinates_single_point(
                  input_point, domain.blocks()[lower_block_id], time,
                  functions_of_time);
          if (x_logical_in_lower_block.has_value()) {
            block_id = lower_block_id;
            x_logical = std::move(x_logical_in_lower_block);
            break;
          }
        }
      }
      const auto& block = domain.blocks()[block_id];
      if (block_order.has_value()) {
        // Push this block to the front of the priority order
        auto& order = *block_order.value();
        const auto found = std::find(order.begin(), order.end(), block_id);
        if (found != order.end()) {
          order.erase(found);
          order.insert(order.begin(), block_id);
        }
      }
      return make_id_pair(domain::BlockId(block.id()),
                          std::move(x_logical.value()));
    }
  }
  if (near_misses.empty()) {
    return std::nullopt;
  }
  return locate_within_frame_roundoff(input_point, std::move(near_misses),
                                      domain, time, functions_of_time);
}

template <size_t Dim, typename Fr>
std::vector<BlockLogicalCoords<Dim>> block_logical_coordinates(
    const Domain<Dim>& domain, const tnsr::I<DataVector, Dim, Fr>& x,
    const double time, const domain::FunctionsOfTimeMap& functions_of_time,
    const std::optional<gsl::not_null<std::vector<size_t>*>> block_order) {
  const size_t num_pts = get<0>(x).size();
  std::vector<BlockLogicalCoords<Dim>> block_coord_holders(num_pts);
  for (size_t s = 0; s < num_pts; ++s) {
    tnsr::I<double, Dim, Fr> x_frame(0.0);
    for (size_t d = 0; d < Dim; ++d) {
      x_frame.get(d) = x.get(d)[s];
    }
    block_coord_holders[s] = block_logical_coordinates_single_point(
        x_frame, domain, time, functions_of_time, block_order);
  }
  return block_coord_holders;
}

// Explicit instantiations
#define DIM(data) BOOST_PP_TUPLE_ELEM(0, data)
#define FRAME(data) BOOST_PP_TUPLE_ELEM(1, data)

#define INSTANTIATE(_, data)                                                   \
  template std::optional<tnsr::I<double, DIM(data), ::Frame::BlockLogical>>    \
  block_logical_coordinates_single_point(                                      \
      const tnsr::I<double, DIM(data), FRAME(data)>& input_point,              \
      const Block<DIM(data)>& block, const double time,                        \
      const domain::FunctionsOfTimeMap& functions_of_time);                    \
  template BlockLogicalCoords<DIM(data)>                                       \
  block_logical_coordinates_single_point(                                      \
      const tnsr::I<double, DIM(data), FRAME(data)>& input_point,              \
      const Domain<DIM(data)>& domain, const double time,                      \
      const domain::FunctionsOfTimeMap& functions_of_time,                     \
      std::optional<gsl::not_null<std::vector<size_t>*>> block_order);         \
  template std::vector<BlockLogicalCoords<DIM(data)>>                          \
  block_logical_coordinates(                                                   \
      const Domain<DIM(data)>& domain,                                         \
      const tnsr::I<DataVector, DIM(data), FRAME(data)>& x, const double time, \
      const domain::FunctionsOfTimeMap& functions_of_time,                     \
      std::optional<gsl::not_null<std::vector<size_t>*>> block_order);

GENERATE_INSTANTIATIONS(INSTANTIATE, (1, 2, 3),
                        (::Frame::Grid, ::Frame::Distorted, ::Frame::Inertial))

#undef FRAME
#undef DIM
#undef INSTANTIATE
