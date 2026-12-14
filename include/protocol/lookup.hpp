#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include "algebra/field.hpp"

namespace gatzk::protocol
{

    struct LogUpInverseColumns
    {
        std::vector<algebra::FieldElement> table;
        std::vector<algebra::FieldElement> query;
    };

    struct LogUpRoundColumns
    {
        LogUpInverseColumns inverses;

        std::vector<algebra::FieldElement> accumulator;

        double inverse_ms = 0.0;

        double accumulator_ms = 0.0;
    };

    struct IndexedViewActivePrefixWitness
    {
        std::vector<algebra::FieldElement> inverses;
        std::vector<algebra::FieldElement> accumulator;
    };

    struct StaticLookupQueryColumn
    {
        std::span<const algebra::FieldElement> compressed;
        std::span<const algebra::FieldElement> valid;
    };

    struct StaticLookupQueryValue
    {
        algebra::FieldElement compressed;
        algebra::FieldElement valid;
    };

    struct StaticLookupGroupWitness
    {
        std::vector<algebra::FieldElement> product_inverse;
        std::vector<algebra::FieldElement> contribution;
    };

    struct StaticLookupGroupEvaluation
    {
        algebra::FieldElement inverse_residual;
        algebra::FieldElement contribution;
    };

    StaticLookupGroupWitness build_static_lookup_group(std::span<const StaticLookupQueryColumn> group, const algebra::FieldElement &beta);
    StaticLookupGroupEvaluation evaluate_static_lookup_group(std::span<const StaticLookupQueryValue> group,
                                                            const algebra::FieldElement &beta, const algebra::FieldElement &product_inverse);
    std::vector<algebra::FieldElement> build_static_lookup_state(std::size_t domain_size, std::span<const StaticLookupGroupWitness> groups,
                                                               std::span<const algebra::FieldElement> multiplicity = {},
                                                               std::span<const algebra::FieldElement> table_inverse = {});

    IndexedViewActivePrefixWitness build_indexed_view_active_prefix_witness(const std::vector<algebra::FieldElement> &tuples, std::size_t active_length,
                                                                            const algebra::FieldElement &active_multiplicity,
                                                                            const algebra::FieldElement &beta);

    LogUpInverseColumns build_logup_inverse_columns(const std::vector<algebra::FieldElement> &table, const std::vector<algebra::FieldElement> &query,
                                                    const std::vector<algebra::FieldElement> &q_table, const std::vector<algebra::FieldElement> &q_query,
                                                    const algebra::FieldElement &beta);

    LogUpRoundColumns build_logup_round_columns(const std::vector<algebra::FieldElement> &table, const std::vector<algebra::FieldElement> &query,
                                                const std::vector<algebra::FieldElement> &multiplicity, const std::vector<algebra::FieldElement> &q_table,
                                                const std::vector<algebra::FieldElement> &q_query, const algebra::FieldElement &beta, std::size_t active_count);

    std::vector<algebra::FieldElement> build_logup_accumulator_from_inverse_columns_with_active_count(const std::vector<algebra::FieldElement> &table_inverse,
                                                                                                      const std::vector<algebra::FieldElement> &query_inverse,
                                                                                                      const std::vector<algebra::FieldElement> &multiplicity,
                                                                                                      const std::vector<algebra::FieldElement> &q_table,
                                                                                                      const std::vector<algebra::FieldElement> &q_query,
                                                                                                      std::size_t active_count);

    std::vector<algebra::FieldElement> build_active_prefix_inverse_column(const std::vector<algebra::FieldElement> &values, std::size_t active_length,
                                                                          const algebra::FieldElement &beta);

    std::vector<algebra::FieldElement> build_selector(std::size_t valid_length, std::size_t domain_size);

}
