#include "protocol/crpc.hpp"
#include "protocol/weighted_sum.hpp"

#include <algorithm>
#include <array>
#include <limits>

#include <openssl/rand.h>

namespace gatzk::protocol
{
    namespace
    {
        using algebra::FieldElement;
        using algebra::Polynomial;

        std::size_t checked_add(std::size_t lhs, std::size_t rhs)
        {
            if (rhs > std::numeric_limits<std::size_t>::max() - lhs)
                throw std::overflow_error("CRPC coefficient shape overflows");
            return lhs + rhs;
        }

        std::size_t checked_mul(std::size_t lhs, std::size_t rhs)
        {
            if (lhs != 0 && rhs > std::numeric_limits<std::size_t>::max() / lhs)
                throw std::overflow_error("CRPC matrix shape overflows");
            return lhs * rhs;
        }

        std::size_t basis_size(const CrpcLayout &layout)
        {
            return checked_add(checked_mul(layout.inner, layout.public_left ? 1 : 2), 1);
        }

        template <typename Visit>
        void visit_basis_tail_weights(const CrpcLayout &layout, const FieldElement &gamma, const FieldElement &chi, Visit visit)
        {
            const auto high = gamma.pow(layout.semantic_length());
            const auto left = layout.public_left ? std::size_t{0} : layout.inner;
            const auto count = basis_size(layout);
            auto weight_at_tail = high;
            for (std::size_t object = 0; object < count; ++object)
            {
                const auto length = object < left ? layout.left_tail : object + 1 == count ? layout.output_tail : layout.right_tail;
                auto weight = weight_at_tail;
                for (std::size_t j = 0; j < length; ++j)
                {
                    visit(object, j, weight);
                    weight *= gamma;
                }
                weight_at_tail *= chi;
            }
        }

        std::vector<FieldElement> sample_tail(std::size_t length)
        {
            std::vector<FieldElement> tail(length);
            std::array<std::uint8_t, 32> bytes{};
            mcl::Vint candidate;
            for (auto &coefficient : tail)
            {
                do
                {
                    if (RAND_bytes(bytes.data(), static_cast<int>(bytes.size())) != 1)
                        throw std::runtime_error("CSPRNG failed while sampling a CRPC tail");
                    bytes.back() &= 0x7f;
                    candidate.setArray(bytes.data(), bytes.size());
                } while (candidate >= mcl::Fr::getOp().mp);
                coefficient = FieldElement::from_little_endian_mod(bytes.data(), bytes.size());
            }
            return tail;
        }

        void subtract_product(std::vector<FieldElement> &destination, std::size_t offset, std::span<const FieldElement> semantic,
                              std::size_t stride, std::span<const FieldElement> tail)
        {
            if (tail.empty()) return;
            for (std::size_t i = 0; i < semantic.size(); ++i)
            {
                if (semantic[i].is_zero()) continue;
                auto *slot = destination.data() + offset + i * stride;
                for (std::size_t j = 0; j < tail.size(); ++j)
                    slot[j] -= semantic[i] * tail[j];
            }
        }

        crypto::Commitment commit_coefficient(const CrpcCoefficient &object, std::size_t stride, std::size_t m,
                                               const std::string &name, const crypto::KZGProverKey &key,
                                               std::vector<crypto::G1Point> &bases, std::vector<FieldElement> &scalars)
        {
            bases.clear();
            scalars.clear();
            for (std::size_t i = 0; i < object.semantic.size(); ++i)
            {
                if (object.semantic[i].is_zero()) continue;
                bases.push_back((*key.powers_g1)[i * stride]);
                scalars.push_back(object.semantic[i]);
            }
            for (std::size_t i = 0; i < object.tail.size(); ++i)
            {
                if (object.tail[i].is_zero()) continue;
                bases.push_back((*key.powers_g1)[m + i]);
                scalars.push_back(object.tail[i]);
            }
            return {name, bases.empty() ? crypto::g1_zero() : crypto::g1_multi_scalar_mul(bases, scalars), nullptr};
        }

        crypto::G1Point fold_commitments(std::span<const crypto::Commitment> commitments, const FieldElement &scale)
        {
            std::vector<crypto::G1Point> points;
            std::vector<FieldElement> powers;
            points.reserve(commitments.size());
            powers.reserve(commitments.size());
            auto power = FieldElement::one();
            for (const auto &commitment : commitments)
            {
                points.push_back(commitment.point);
                powers.push_back(power);
                power *= scale;
            }
            return crypto::g1_multi_scalar_mul(points, powers);
        }

        std::vector<FieldElement> fold_basis(const CrpcWitness &witness, const FieldElement &scale)
        {
            const auto &layout = witness.layout;
            const auto m = layout.semantic_length();
            const auto mask_length = std::max({layout.left_tail, layout.right_tail, layout.output_tail});
            std::vector<FieldElement> coefficients(m + mask_length);
            auto weight = FieldElement::one();
            const auto append = [&](const CrpcCoefficient &object, std::size_t stride)
            {
                for (std::size_t i = 0; i < object.semantic.size(); ++i)
                    coefficients[i * stride] += weight * object.semantic[i];
                for (std::size_t i = 0; i < object.tail.size(); ++i)
                    coefficients[m + i] += weight * object.tail[i];
                weight *= scale;
            };
            if (!layout.public_left)
                for (const auto &object : witness.left) append(object, layout.columns);
            for (const auto &object : witness.right) append(object, 1);
            append(witness.output, 1);
            return coefficients;
        }
    }

    std::size_t CrpcLayout::semantic_length() const
    {
        if (rows == 0 || inner == 0 || columns == 0 || (public_left ? left_tail != 0 : left_tail < 3) || right_tail < 3 ||
            output_tail < 3 || correction_tail < 2)
            throw std::invalid_argument("CRPC shape or minimum independent observation budget is invalid");
        return checked_mul(rows, columns);
    }

    std::size_t CrpcLayout::correction_length() const
    {
        const auto m = semantic_length();
        const auto left_length = public_left ? m - columns + 1 : checked_add(m, left_tail);
        const auto right_length = checked_add(m, right_tail);
        const auto product_length = checked_add(left_length, right_length - 1);
        return std::max({std::size_t{1}, output_tail, product_length - m});
    }

    std::size_t CrpcLayout::coefficient_capacity() const
    {
        return std::max(checked_add(semantic_length(), std::max({left_tail, right_tail, output_tail})),
                        checked_add(correction_length(), correction_tail));
    }

    CrpcWitness commit_crpc(const CrpcLayout &layout, std::string_view label, std::span<const FieldElement> left,
                            std::span<const FieldElement> right, std::span<const FieldElement> output, const crypto::KZGKeyPair &key)
    {
        const auto m = layout.semantic_length();
        const auto q_length = layout.correction_length();
        const auto capacity = layout.coefficient_capacity();
        if (left.size() != checked_mul(layout.rows, layout.inner) || right.size() != checked_mul(layout.inner, layout.columns) || output.size() != m)
            throw std::invalid_argument("CRPC matrix input does not match its registered shape");
        if (label.empty() || !key.pk.powers_g1 || key.pk.powers_g1->size() < capacity || key.pk.degree_bound < capacity - 1)
            throw std::invalid_argument("CRPC label or SRS coefficient capacity is invalid");

        CrpcWitness witness{layout, {}, {}, {{output.begin(), output.end()}, sample_tail(layout.output_tail)}, {}};
        if (!layout.public_left) witness.left.resize(layout.inner);
        witness.right.resize(layout.inner);
        witness.commitments.reserve(checked_add(basis_size(layout), 2));
        std::vector<FieldElement> correction(q_length);
        std::copy(witness.output.tail.begin(), witness.output.tail.end(), correction.begin());
        CrpcCoefficient public_column;
        for (std::size_t t = 0; t < layout.inner; ++t)
        {
            auto &f = layout.public_left ? public_column : witness.left[t];
            auto &g = witness.right[t];
            f.semantic.clear();
            f.semantic.reserve(layout.rows);
            for (std::size_t i = 0; i < layout.rows; ++i)
                f.semantic.push_back(left[i * layout.inner + t]);
            const auto row = right.subspan(t * layout.columns, layout.columns);
            g.semantic.assign(row.begin(), row.end());
            if (!layout.public_left) f.tail = sample_tail(layout.left_tail);
            g.tail = sample_tail(layout.right_tail);
            // C16: cross terms use only the allowed semantic support and the short tails.
            subtract_product(correction, 0, f.semantic, layout.columns, g.tail);
            subtract_product(correction, 0, g.semantic, 1, f.tail);
            subtract_product(correction, m, f.tail, 1, g.tail);
        }

        std::vector<crypto::G1Point> points;
        std::vector<FieldElement> scalars;
        const std::string prefix(label);
        if (!layout.public_left)
            for (std::size_t t = 0; t < layout.inner; ++t)
                witness.commitments.push_back(commit_coefficient(witness.left[t], layout.columns, m, prefix + "/f/" + std::to_string(t), key.pk, points, scalars));
        for (std::size_t t = 0; t < layout.inner; ++t)
            witness.commitments.push_back(commit_coefficient(witness.right[t], 1, m, prefix + "/g/" + std::to_string(t), key.pk, points, scalars));
        witness.commitments.push_back(commit_coefficient(witness.output, 1, m, prefix + "/c", key.pk, points, scalars));
        auto mask = sample_tail(layout.correction_tail);
        correction.insert(correction.end(), mask.begin(), mask.end());
        std::vector<std::pair<std::string, Polynomial>> quotient_polynomials;
        quotient_polynomials.emplace_back(prefix + "/Q", Polynomial::from_coefficients(prefix + "/Q", std::move(correction)));
        quotient_polynomials.emplace_back(prefix + "/r_Q", Polynomial::from_coefficients(prefix + "/r_Q", std::move(mask)));
        auto quotient_commitments = crypto::KZG::commit_owned_batch(std::move(quotient_polynomials), key);
        for (auto &commitment : quotient_commitments)
            witness.commitments.push_back(std::move(commitment));
        return witness;
    }

    std::vector<crypto::Commitment> commit_crpc_tail_views(const CrpcWitness &witness, const std::shared_ptr<algebra::RootOfUnityDomain> &domain,
                                                           std::size_t mask_length, const std::string &label, const crypto::KZGKeyPair &key)
    {
        if (!domain || domain->size < 2 || mask_length < 2 || label.empty())
            throw std::invalid_argument("CRPC tail-view domain or observation budget is invalid");
        const auto capacity = domain->size - 1;
        std::vector<std::pair<std::string, Polynomial>> blocks;
        std::vector<FieldElement> block;
        const auto flush = [&] {
            const auto name = label + "/" + std::to_string(blocks.size());
            auto polynomial = Polynomial::from_evaluations(name, std::move(block), domain);
            polynomial.set_zero_domain_blinder(sample_tail(mask_length));
            blocks.emplace_back(name, std::move(polynomial));
            block.clear();
        };
        const auto append = [&](const CrpcCoefficient &object) {
            for (const auto &value : object.tail)
            {
                block.push_back(value);
                if (block.size() == capacity) flush();
            }
        };
        for (const auto &object : witness.left) append(object);
        for (const auto &object : witness.right) append(object);
        append(witness.output);
        if (!block.empty()) flush();
        return crypto::KZG::commit_owned_batch(std::move(blocks), key);
    }

    std::vector<FieldElement> evaluate_crpc(const CrpcWitness &witness, const FieldElement &gamma)
    {
        if (gamma.is_zero()) throw std::invalid_argument("CRPC challenge must be nonzero");
        const auto &layout = witness.layout;
        const auto high = gamma.pow(layout.semantic_length());
        const auto stride = gamma.pow(layout.columns);
        std::vector<FieldElement> values;
        values.reserve(witness.commitments.size());
        const auto append = [&](const CrpcCoefficient &object, const FieldElement &base)
        { values.push_back(algebra::horner(object.semantic, base) + high * algebra::horner(object.tail, gamma)); };
        if (!layout.public_left)
            for (const auto &object : witness.left) append(object, stride);
        for (const auto &object : witness.right) append(object, gamma);
        append(witness.output, gamma);
        values.push_back(witness.commitments[basis_size(layout)].opening_polynomial->evaluate(gamma));
        values.push_back(witness.commitments.back().opening_polynomial->evaluate(gamma));
        return values;
    }

    bool verify_crpc_identity(const CrpcLayout &layout, const FieldElement &gamma, std::span<const FieldElement> claims,
                              std::span<const FieldElement> public_left)
    {
        const auto m = layout.semantic_length();
        const auto c = basis_size(layout) - 1;
        if (gamma.is_zero() || claims.size() != checked_add(c, 3) ||
            public_left.size() != (layout.public_left ? checked_mul(layout.rows, layout.inner) : 0))
            return false;

        auto product = FieldElement::zero();
        if (layout.public_left)
        {
            std::vector<FieldElement> left_values(layout.inner);
            const auto stride = gamma.pow(layout.columns);
            for (std::size_t i = layout.rows; i-- > 0;)
                for (std::size_t t = 0; t < layout.inner; ++t)
                    left_values[t] = left_values[t] * stride + public_left[i * layout.inner + t];
            for (std::size_t t = 0; t < layout.inner; ++t)
                product += left_values[t] * claims[t];
        }
        else
        {
            for (std::size_t t = 0; t < layout.inner; ++t)
                product += claims[t] * claims[layout.inner + t];
        }
        const auto high = gamma.pow(m);
        return (claims[c] - product - high * (claims[c + 1] - gamma.pow(layout.correction_length()) * claims[c + 2])).is_zero();
    }

    void crpc_basis_contributions(const CrpcLayout &layout, const FieldElement &gamma, const FieldElement &chi,
                                  const CrpcBasisContribution &contribute)
    {
        if (gamma.is_zero() || chi.is_zero()) throw std::invalid_argument("CRPC basis challenges must be nonzero");
        layout.semantic_length();
        const auto stride = gamma.pow(layout.columns);
        auto coefficient_weight = FieldElement::one();
        if (!layout.public_left)
        {
            for (std::size_t t = 0; t < layout.inner; ++t)
            {
                auto weight = coefficient_weight;
                for (std::size_t i = 0; i < layout.rows; ++i)
                {
                    contribute(CrpcSource::Left, i, t, weight);
                    weight *= stride;
                }
                coefficient_weight *= chi;
            }
        }
        for (std::size_t t = 0; t < layout.inner; ++t)
        {
            auto weight = coefficient_weight;
            for (std::size_t j = 0; j < layout.columns; ++j)
            {
                contribute(CrpcSource::Right, t, j, weight);
                weight *= gamma;
            }
            coefficient_weight *= chi;
        }
        auto weight = coefficient_weight;
        for (std::size_t i = 0; i < layout.rows; ++i)
            for (std::size_t j = 0; j < layout.columns; ++j)
            {
                contribute(CrpcSource::Output, i, j, weight);
                weight *= gamma;
            }
        visit_basis_tail_weights(layout, gamma, chi, [&](std::size_t object, std::size_t j, const FieldElement &tail_weight)
        { contribute(CrpcSource::Tail, object, j, tail_weight); });
    }

    std::vector<crypto::Commitment> commit_crpc_basis_states(const CrpcLayout &layout, const CrpcBasisSources &sources,
                                                             const FieldElement &gamma, const FieldElement &chi,
                                                             std::size_t mask_length, const std::string &label, const crypto::KZGKeyPair &key)
    {
        layout.semantic_length();
        if (mask_length < 4 || label.empty() || sources.left.size() != (layout.public_left ? 0 : layout.inner) ||
            sources.right.size() != layout.columns || sources.output.size() != layout.columns || sources.tail_blocks.empty())
            throw std::invalid_argument("CRPC basis source counts or state observation budget do not match the public layout");

        struct DomainTerms
        {
            std::shared_ptr<algebra::RootOfUnityDomain> domain;
            std::vector<FieldElement> weighted;
        };
        struct View
        {
            const Polynomial *polynomial;
            std::size_t domain_index;
        };
        std::vector<DomainTerms> terms;
        const auto view = [&](const crypto::Commitment &commitment, std::size_t active) -> View
        {
            const auto &poly = commitment.opening_polynomial;
            if (!poly || poly->basis != algebra::PolynomialBasis::Evaluation || !poly->domain || poly->domain->size <= active ||
                poly->size() < active || !poly->is_zero_domain_blinded())
                throw std::invalid_argument("CRPC basis source is not a masked native-domain column with a reserved row: " + commitment.name);
            const auto &domain = poly->domain;
            for (std::size_t i = 0; i < terms.size(); ++i)
            {
                const auto &existing = terms[i].domain;
                if (domain->name != existing->name) continue;
                if (domain->size != existing->size || domain->omega != existing->omega)
                    throw std::invalid_argument("CRPC basis source uses inconsistent native domain parameters: " + domain->name);
                return {poly.get(), i};
            }
            terms.push_back({domain, std::vector<FieldElement>(domain->size)});
            return {poly.get(), terms.size() - 1};
        };
        std::vector<View> left, right, output, tails;
        for (const auto &column : sources.left) left.push_back(view(column, layout.rows));
        for (const auto &column : sources.right) right.push_back(view(column, layout.inner));
        for (const auto &column : sources.output) output.push_back(view(column, layout.rows));
        const auto &first_tail = sources.tail_blocks.front().opening_polynomial;
        if (!first_tail || !first_tail->domain || first_tail->domain->size < 2)
            throw std::invalid_argument("CRPC basis has no valid packed tail domain");
        const auto capacity = first_tail->domain->size - 1;
        const auto tail_count = checked_add(checked_mul(layout.inner, checked_add(layout.left_tail, layout.right_tail)), layout.output_tail);
        if (sources.tail_blocks.size() != 1 + (tail_count - 1) / capacity)
            throw std::invalid_argument("CRPC basis tail block count does not match the public packing");
        for (std::size_t i = 0; i < sources.tail_blocks.size(); ++i)
        {
            const auto block = view(sources.tail_blocks[i], std::min(capacity, tail_count - i * capacity));
            if (block.polynomial->domain->name != first_tail->domain->name)
                throw std::invalid_argument("CRPC basis tails must all use the same registered domain");
            tails.push_back(block);
        }

        const auto add = [&](const View &source, std::size_t row, const FieldElement &weight)
        { terms[source.domain_index].weighted[row] += source.polynomial->value_at(row) * weight; };
        std::size_t tail_cursor = 0;
        crpc_basis_contributions(layout, gamma, chi, [&](CrpcSource source, std::size_t row, std::size_t column, const FieldElement &weight)
        {
            switch (source)
            {
            case CrpcSource::Left: add(left[column], row, weight); break;
            case CrpcSource::Right: add(right[column], row, weight); break;
            case CrpcSource::Output: add(output[column], row, weight); break;
            case CrpcSource::Tail:
                add(tails[tail_cursor / capacity], tail_cursor % capacity, weight);
                ++tail_cursor;
                break;
            }
        });
        std::vector<std::pair<std::string, Polynomial>> states;
        states.reserve(terms.size());
        for (const auto &group : terms)
        {
            const auto name = label + "/" + group.domain->name;
            auto state = Polynomial::from_evaluations(name, build_reverse_sum(group.weighted), group.domain);
            state.set_zero_domain_blinder(sample_tail(mask_length));
            states.emplace_back(name, std::move(state));
        }
        return crypto::KZG::commit_owned_batch(std::move(states), key);
    }

    ReverseSumResidual evaluate_crpc_basis_residual(const CrpcLayout &layout, const CrpcBasisSourceDomains &domains,
                                                   const algebra::RootOfUnityDomain &domain, const FieldElement &gamma,
                                                   const FieldElement &chi, const FieldElement &point, const FieldElement &state,
                                                   const FieldElement &next_state, const CrpcBasisColumnEvaluation &source_at_point)
    {
        layout.semantic_length();
        if (gamma.is_zero() || chi.is_zero() || domains.left.size() != (layout.public_left ? 0 : layout.inner) ||
            domains.right.size() != layout.columns || domains.output.size() != layout.columns ||
            domains.tail_domain.empty() || domains.tail_domain_size < 2)
            throw std::invalid_argument("CRPC public basis-domain plan does not match the statement layout");
        const auto matches = [&](std::span<const std::string> sources)
        {
            return std::find(sources.begin(), sources.end(), domain.name) != sources.end();
        };
        const bool left = matches(domains.left);
        const bool right = matches(domains.right);
        const bool output = matches(domains.output);
        const bool tail = domains.tail_domain == domain.name;
        if ((!left && !right && !output && !tail) || domain.size < 2 ||
            ((left || output) && layout.rows >= domain.size) || (right && layout.inner >= domain.size) ||
            (tail && domains.tail_domain_size != domain.size) || domain.zero_polynomial_eval(point).is_zero())
            throw std::invalid_argument("CRPC basis domain does not reserve a final row for these source columns");

        const auto lagrange = domain.barycentric_weights(point);
        const auto prefix_weight = [&](std::size_t length, const FieldElement &ratio)
        {
            auto value = FieldElement::zero();
            auto power = FieldElement::one();
            for (std::size_t row = 0; row < length; ++row)
            {
                value += lagrange[row] * power;
                power *= ratio;
            }
            return value;
        };
        auto contribution = FieldElement::zero();
        const auto add_columns = [&](std::span<const std::string> source_domains, CrpcSource kind, FieldElement weight,
                                     const FieldElement &ratio)
        {
            for (std::size_t column = 0; column < source_domains.size(); ++column)
            {
                if (source_domains[column] == domain.name)
                    contribution += weight * source_at_point(kind, column);
                weight *= ratio;
            }
        };
        const auto right_start = chi.pow(domains.left.size());
        if (left || output)
        {
            const auto row_weight = prefix_weight(layout.rows, gamma.pow(layout.columns));
            if (left)
                add_columns(domains.left, CrpcSource::Left, row_weight, chi);
            if (output)
                add_columns(domains.output, CrpcSource::Output, row_weight * right_start * chi.pow(layout.inner), gamma);
        }
        if (right)
            add_columns(domains.right, CrpcSource::Right, right_start * prefix_weight(layout.inner, chi), gamma);

        if (tail)
        {
            auto block_weight = FieldElement::zero();
            std::size_t cursor = 0;
            const auto capacity = domain.size - 1;
            visit_basis_tail_weights(layout, gamma, chi, [&](std::size_t, std::size_t, const FieldElement &weight)
            {
                block_weight += lagrange[cursor % capacity] * weight;
                ++cursor;
                if (cursor % capacity == 0)
                {
                    contribution += block_weight * source_at_point(CrpcSource::Tail, cursor / capacity - 1);
                    block_weight = FieldElement::zero();
                }
            });
            if (cursor % capacity != 0)
                contribution += block_weight * source_at_point(CrpcSource::Tail, cursor / capacity);
        }
        return reverse_sum_residual(lagrange.back(), state, next_state, contribution);
    }

    crypto::Commitment crpc_basis_endpoint(std::span<const crypto::Commitment> states, const FieldElement &basis_value,
                                          const crypto::G1Point &generator, const std::string &label, bool prover_material)
    {
        if (states.empty() || label.empty()) throw std::invalid_argument("CRPC basis endpoint has no registered states");
        auto point = crypto::g1_neg(crypto::g1_mul(generator, basis_value));
        std::vector<FieldElement> coefficients;
        if (prover_material) coefficients.push_back(FieldElement::zero() - basis_value);
        for (const auto &state : states)
        {
            point = crypto::g1_add(point, state.point);
            if (!prover_material) continue;
            const auto &poly = state.opening_polynomial;
            if (!poly || !poly->domain || poly->basis != algebra::PolynomialBasis::Evaluation || !poly->is_zero_domain_blinded())
                throw std::invalid_argument("CRPC basis endpoint is missing masked state opening material");
            const auto length = checked_add(poly->domain->size, poly->zero_domain_blinder.size());
            const auto material = algebra::materialize_blinded_coefficients(*poly, length - 1);
            if (coefficients.size() < length) coefficients.resize(length);
            for (std::size_t i = 0; i < length; ++i) coefficients[i] += material[i];
        }
        if (!prover_material) return {label, point, nullptr};
        // One is inside every working domain; coefficient form avoids domain-point division in KZG.
        return {label, point, std::make_shared<Polynomial>(Polynomial::from_coefficients(label, std::move(coefficients)))};
    }

    crypto::Commitment crpc_basis_commitment(const CrpcLayout &layout, std::span<const crypto::Commitment> commitments,
                                            const FieldElement &chi, const std::string &label)
    {
        layout.semantic_length();
        const auto count = basis_size(layout);
        if (chi.is_zero() || commitments.size() != checked_add(count, 2))
            throw std::invalid_argument("CRPC basis commitment layout does not match the statement");
        return {label, fold_commitments(commitments.first(count), chi), nullptr};
    }

    crypto::Commitment crpc_basis_polynomial(const CrpcWitness &witness, const FieldElement &chi, const std::string &label)
    {
        auto combined = crpc_basis_commitment(witness.layout, witness.commitments, chi, label);
        combined.opening_polynomial = std::make_shared<Polynomial>(Polynomial::from_coefficients(label, fold_basis(witness, chi)));
        return combined;
    }

    crypto::Commitment fold_crpc_opening(const CrpcWitness &witness, const FieldElement &rho, const std::string &label)
    {
        if (rho.is_zero()) throw std::invalid_argument("CRPC opening batching challenge must be nonzero");
        auto coefficients = fold_basis(witness, rho);
        auto weight = rho.pow(basis_size(witness.layout));
        for (const auto &commitment : std::span(witness.commitments).last(2))
        {
            const auto &source = commitment.opening_polynomial->values();
            if (coefficients.size() < source.size()) coefficients.resize(source.size());
            for (std::size_t i = 0; i < source.size(); ++i)
                coefficients[i] += weight * source[i];
            weight *= rho;
        }
        return {label, fold_commitments(witness.commitments, rho),
                std::make_shared<Polynomial>(Polynomial::from_coefficients(label, std::move(coefficients)))};
    }

    bool verify_crpc_opening(const CrpcLayout &layout, const std::vector<crypto::Commitment> &commitments, const FieldElement &gamma,
                             const std::vector<FieldElement> &claims, const FieldElement &rho, const crypto::G1Point &opening,
                             const crypto::KZGVerifierKey &key, std::span<const FieldElement> public_left)
    {
        return !rho.is_zero() && commitments.size() == claims.size() && verify_crpc_identity(layout, gamma, claims, public_left) &&
               crypto::KZG::verify_point_group(commitments, gamma, claims, rho, opening, key);
    }
}
