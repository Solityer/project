#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include "algebra/field.hpp"
#include "crypto/kzg.hpp"

namespace gatzk::protocol
{
    struct FixedMappingRow
    {
        std::size_t query;
        std::size_t source;
    };

    struct FixedMapping
    {
        std::size_t query_column;
        std::size_t source_column;
        std::span<const FixedMappingRow> rows;
    };

    struct ReverseSumResidual
    {
        algebra::FieldElement terminal;
        algebra::FieldElement step;
    };

    // One contribution per native-domain row. The reserved last row has no contribution.
    std::vector<algebra::FieldElement> build_reverse_sum(std::span<const algebra::FieldElement> contributions);
    ReverseSumResidual reverse_sum_residual(const algebra::FieldElement &at_end, const algebra::FieldElement &state,
                                           const algebra::FieldElement &next_state, const algebra::FieldElement &contribution);

    crypto::Commitment reverse_sum_endpoint(std::span<const crypto::Commitment> states, const algebra::FieldElement &expected,
                                            const crypto::G1Point &generator, const std::string &label, bool prover_material);

    // Columns are indexed by the public relation layout and have their native domain capacities.
    // Rows within a relation determine the exponents of r in their declared order.
    std::vector<std::vector<algebra::FieldElement>> fixed_mapping_weights(std::span<const std::size_t> column_capacity,
                                                                        std::span<const FixedMapping> relations,
                                                                        const algebra::FieldElement &r, const algebra::FieldElement &chi);
    algebra::FieldElement target_segment_residual(const algebra::FieldElement &active, const algebra::FieldElement &at_start,
                                                  const algebra::FieldElement &value, const algebra::FieldElement &previous_value);
}
