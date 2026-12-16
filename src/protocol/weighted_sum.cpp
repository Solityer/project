#include "protocol/weighted_sum.hpp"

#include <limits>
#include <stdexcept>

namespace gatzk::protocol
{
    using algebra::FieldElement;

    std::vector<FieldElement> build_reverse_sum(std::span<const FieldElement> contributions)
    {
        if (contributions.empty() || !contributions.back().is_zero())
            throw std::invalid_argument("reverse sum requires a reserved terminal row with zero contribution");
        std::vector<FieldElement> state(contributions.size(), FieldElement::zero());
        for (std::size_t row = state.size() - 1; row != 0; --row)
            state[row - 1] = state[row] + contributions[row - 1];
        return state;
    }

    ReverseSumResidual reverse_sum_residual(const FieldElement &at_end, const FieldElement &state,
                                           const FieldElement &next_state, const FieldElement &contribution)
    {
        return {at_end * state, (FieldElement::one() - at_end) * (state - next_state - contribution)};
    }

    crypto::Commitment reverse_sum_endpoint(std::span<const crypto::Commitment> states, const FieldElement &expected,
                                            const crypto::G1Point &generator, const std::string &label, bool prover_material)
    {
        if (states.empty() || label.empty())
            throw std::invalid_argument("reverse sum endpoint has no registered states");
        auto point = crypto::g1_neg(crypto::g1_mul(generator, expected));
        std::vector<FieldElement> coefficients;
        if (prover_material)
            coefficients.push_back(-expected);
        for (const auto &state : states)
        {
            point = crypto::g1_add(point, state.point);
            if (!prover_material)
                continue;
            const auto &poly = state.opening_polynomial;
            if (!poly || !poly->domain || poly->basis != algebra::PolynomialBasis::Evaluation || !poly->is_zero_domain_blinded() ||
                poly->zero_domain_blinder.size() > std::numeric_limits<std::size_t>::max() - poly->domain->size)
                throw std::invalid_argument("reverse sum endpoint is missing valid masked state opening material");
            const auto length = poly->domain->size + poly->zero_domain_blinder.size();
            const auto material = algebra::materialize_blinded_coefficients(*poly, length - 1);
            if (coefficients.size() < length)
                coefficients.resize(length);
            for (std::size_t i = 0; i < length; ++i)
                coefficients[i] += material[i];
        }
        if (!prover_material)
            return {label, point, nullptr};
        auto polynomial = algebra::Polynomial::from_coefficients(label, std::move(coefficients));
        return {label, point, std::make_shared<algebra::Polynomial>(std::move(polynomial))};
    }

    std::vector<std::vector<FieldElement>> fixed_mapping_weights(std::span<const std::size_t> column_capacity,
                                                                std::span<const FixedMapping> relations, const FieldElement &r,
                                                                const FieldElement &chi)
    {
        if (chi.is_zero())
            throw std::invalid_argument("fixed mapping batch challenge must be nonzero");
        std::vector<std::vector<FieldElement>> weights(column_capacity.size());
        auto relation_weight = FieldElement::one();
        for (const auto &relation : relations)
        {
            if (relation.rows.empty())
                throw std::invalid_argument("fixed mapping relationship must contain at least one row");
            const auto prepare = [&](std::size_t column) -> std::vector<FieldElement> &
            {
                if (column >= column_capacity.size() || column_capacity[column] < 2)
                    throw std::invalid_argument("fixed mapping relation has an invalid column domain");
                auto &values = weights[column];
                if (values.empty())
                    values.resize(column_capacity[column], FieldElement::zero());
                return values;
            };
            auto &query = prepare(relation.query_column);
            auto &source = prepare(relation.source_column);
            std::vector<bool> seen_query_row(query.size() - 1, false);
            auto row_weight = relation_weight;
            for (const auto &row : relation.rows)
            {
                if (row.query >= query.size() - 1 || row.source >= source.size() - 1 || seen_query_row[row.query])
                    throw std::invalid_argument("fixed mapping has a duplicate query or an out-of-bounds row");
                seen_query_row[row.query] = true;
                query[row.query] += row_weight;
                source[row.source] -= row_weight;
                row_weight *= r;
            }
            relation_weight *= chi;
        }
        return weights;
    }

    FieldElement target_segment_residual(const FieldElement &active, const FieldElement &at_start,
                                         const FieldElement &value, const FieldElement &previous_value)
    {
        return active * (FieldElement::one() - at_start) * (value - previous_value);
    }
}
