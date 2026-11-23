#include "protocol/common.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace gatzk::supplementary
{
    namespace
    {
        using Field = algebra::FieldElement;
        using BuildContext = mechanism::internal::ProofBuildContext;
        using VerifyContext = mechanism::internal::ProofVerifyContext;

        constexpr std::size_t kFeatureWidth = 8;
        constexpr std::size_t kSourceColumns = kFeatureWidth + 1;
        constexpr std::uint64_t kFiatShamirQueryBudgetMax = 1U << 20U;
        constexpr std::string_view kScalarModulusDecimal = "52435875175126190479447740508185965837690552500527637822603658699938581184513";
        constexpr std::string_view kConservativeFieldDenominator =
            "28948022309329048855892746252171976963317496166410141009864396001978282409984"; // 2^254

        using Wide = unsigned __int128;

        std::uint64_t checked_add(std::uint64_t a, std::uint64_t b, const char *what)
        {
            if (b > std::numeric_limits<std::uint64_t>::max() - a)
                throw std::runtime_error(std::string("supplementary lookup ") + what + " overflows uint64");
            return a + b;
        }

        std::uint64_t checked_mul(std::uint64_t a, std::uint64_t b, const char *what)
        {
            if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a)
                throw std::runtime_error(std::string("supplementary lookup ") + what + " overflows uint64");
            return a * b;
        }

        std::string uint128_decimal(Wide value)
        {
            if (value == 0)
                return "0";
            std::string digits;
            while (value != 0)
            {
                const auto remainder = static_cast<unsigned>(value % 10U);
                digits.push_back(static_cast<char>('0' + remainder));
                value /= 10U;
            }
            std::reverse(digits.begin(), digits.end());
            return digits;
        }

        std::string uint192_decimal(std::array<std::uint64_t, 3> limbs)
        {
            if (limbs[0] == 0 && limbs[1] == 0 && limbs[2] == 0)
                return "0";
            std::string digits;
            while (limbs[0] != 0 || limbs[1] != 0 || limbs[2] != 0)
            {
                Wide remainder = 0;
                for (std::size_t i = limbs.size(); i-- > 0;)
                {
                    const auto current = (remainder << 64U) | limbs[i];
                    limbs[i] = static_cast<std::uint64_t>(current / 10U);
                    remainder = current % 10U;
                }
                digits.push_back(static_cast<char>('0' + static_cast<unsigned>(remainder)));
            }
            std::reverse(digits.begin(), digits.end());
            return digits;
        }

        std::string subtract_small_decimal(std::string value, std::uint64_t amount)
        {
            for (std::size_t i = value.size(); i-- > 0 && amount != 0;)
            {
                const auto sub = static_cast<unsigned>(amount % 10U);
                amount /= 10U;
                auto digit = static_cast<unsigned>(value[i] - '0');
                if (digit < sub)
                {
                    digit += 10U;
                    ++amount;
                }
                value[i] = static_cast<char>('0' + (digit - sub));
            }
            if (amount != 0)
                throw std::runtime_error("decimal subtraction underflow in supplementary lookup security ledger");
            const auto first = value.find_first_not_of('0');
            return first == std::string::npos ? "0" : value.substr(first);
        }

        bool decimal_greater(std::string_view lhs, std::string_view rhs)
        {
            return lhs.size() != rhs.size() ? lhs.size() > rhs.size() : lhs > rhs;
        }

        std::string checked_scalar_modulus_decimal()
        {
            algebra::ensure_mcl_field_ready();
            const auto modulus = mcl::Fr::getOp().mp.getStr(10);
            if (modulus != kScalarModulusDecimal)
                throw std::runtime_error("supplementary lookup ledger BLS12-381 scalar modulus differs from its reviewed constant");
            return modulus;
        }

        bool limbs_less_equal(const std::array<std::uint64_t, 3> &lhs, const std::array<std::uint64_t, 3> &rhs)
        {
            for (std::size_t i = lhs.size(); i-- > 0;)
            {
                if (lhs[i] < rhs[i])
                    return true;
                if (lhs[i] > rhs[i])
                    return false;
            }
            return true;
        }

        struct SourcePair
        {
            std::string node;
            std::string edge;
        };

        std::string node_column(std::size_t logical_column)
        {
            // The native observation registry accepts ff/H_node/<lane> and
            // ff/H_edge/<lane>. Reserve lane 8 for the source attention score;
            // lanes 0..7 remain the eight projected H' coordinates.
            const auto native_lane = logical_column == 0 ? kFeatureWidth : logical_column - 1;
            return "ff/H_node/" + std::to_string(native_lane);
        }

        std::string edge_column(std::size_t logical_column)
        {
            const auto native_lane = logical_column == 0 ? kFeatureWidth : logical_column - 1;
            return "ff/H_edge/" + std::to_string(native_lane);
        }

        std::vector<SourcePair> source_pairs()
        {
            std::vector<SourcePair> out;
            out.reserve(kSourceColumns);
            for (std::size_t column = 0; column < kSourceColumns; ++column)
                out.push_back(SourcePair{node_column(column), edge_column(column)});
            return out;
        }

        std::vector<std::string> flattened_sources(Scheme scheme)
        {
            std::vector<std::string> out;
            if (scheme == Scheme::FeatureFolding)
            {
                for (std::size_t column = 0; column < kSourceColumns; ++column)
                    out.push_back(node_column(column));
                out.push_back(edge_column(0));
                return out;
            }
            for (const auto &pair : source_pairs())
            {
                out.push_back(pair.node);
                out.push_back(pair.edge);
            }
            return out;
        }

        void validate_shape(const mechanism::PublicStatement &statement, const mechanism::internal::RealMechanismInput *input)
        {
            if (statement.mechanism != mechanism::Mechanism::FeatureFolding || statement.width != kFeatureWidth ||
                statement.nodes == 0 || statement.edges < statement.nodes || statement.graphs == 0 ||
                statement.node_domain_size <= statement.nodes || statement.edge_domain_size <= statement.edges)
                throw std::runtime_error("supplementary multi-column lookup requires a d=8 real Feature Folding statement");
            if (input == nullptr)
                throw std::runtime_error("supplementary lookup proof requires the canonical real mechanism witness");
            const auto &w = input->witness;
            if (input->dataset != statement.dataset_id || w.width != kFeatureWidth || w.node_count != statement.nodes ||
                w.edge_count != statement.edges || w.node_ptr != statement.node_ptr || w.edge_ptr != statement.edge_ptr ||
                w.h_prime.size() != statement.nodes || w.e_src.size() != statement.nodes ||
                w.edge_src_indices.size() != statement.edges || w.edge_dst_indices.size() != statement.edges)
                throw std::runtime_error("supplementary lookup witness does not match the complete public statement");
            for (std::size_t edge = 0; edge < statement.edges; ++edge)
                if (w.edge_src_indices[edge] != statement.topology[edge].src || w.edge_dst_indices[edge] != statement.topology[edge].dst)
                    throw std::runtime_error("supplementary lookup witness edge topology differs from the statement");
        }

        std::vector<Field> source_values(const BuildContext &context, std::size_t logical_column, bool edge_side)
        {
            const auto &w = context.real_input->witness;
            const auto active_rows = edge_side ? w.edge_count : w.node_count;
            std::vector<Field> values(edge_side ? context.statement.edge_domain_size : context.statement.node_domain_size, Field::zero());
            if (logical_column == 0)
            {
                if (edge_side)
                {
                    for (std::size_t edge = 0; edge < w.edge_count; ++edge)
                        values[edge] = w.e_src.at(w.edge_src_indices[edge]);
                }
                else
                    std::copy(w.e_src.begin(), w.e_src.end(), values.begin());
            }
            else
            {
                const auto feature = logical_column - 1;
                if (edge_side)
                {
                    for (std::size_t edge = 0; edge < w.edge_count; ++edge)
                        values[edge] = w.h_prime.at(w.edge_src_indices[edge]).at(feature);
                }
                else
                {
                    for (std::size_t node = 0; node < w.node_count; ++node)
                        values[node] = w.h_prime.at(node).at(feature);
                }
            }
            if (active_rows > values.size())
                throw std::runtime_error("supplementary lookup source column exceeds its physical domain");
            return values;
        }

        std::vector<Field> public_node_ids(const mechanism::PublicStatement &statement)
        {
            std::vector<Field> out(statement.node_domain_size, Field::zero());
            for (std::size_t node = 0; node < statement.nodes; ++node)
                out[node] = Field(static_cast<std::uint64_t>(node));
            return out;
        }

        std::vector<Field> public_edge_sources(const mechanism::PublicStatement &statement)
        {
            std::vector<Field> out(statement.edge_domain_size, Field::zero());
            for (std::size_t edge = 0; edge < statement.edges; ++edge)
                out[edge] = Field(statement.topology[edge].src);
            return out;
        }

        std::vector<Field> source_multiplicity(const mechanism::PublicStatement &statement)
        {
            std::vector<Field> out(statement.node_domain_size, Field::zero());
            for (const auto &edge : statement.topology)
                out.at(static_cast<std::size_t>(edge.src)) += Field::one();
            return out;
        }

        std::shared_ptr<algebra::RootOfUnityDomain> node_domain(const mechanism::PublicStatement &statement)
        {
            return algebra::RootOfUnityDomain::create(statement.node_domain, statement.node_domain_size);
        }

        std::shared_ptr<algebra::RootOfUnityDomain> edge_domain(const mechanism::PublicStatement &statement)
        {
            return algebra::RootOfUnityDomain::create(statement.edge_domain, statement.edge_domain_size);
        }

        void commit_all_sources(BuildContext &context, Scheme scheme)
        {
            const auto nd = node_domain(context.statement);
            const auto ed = edge_domain(context.statement);
            validate_shape(context.statement, context.real_input);
            if (scheme == Scheme::FeatureFolding)
            {
                for (std::size_t column = 0; column < kSourceColumns; ++column)
                    mechanism::internal::commit_masked_evaluations(context, node_column(column), source_values(context, column, false), nd, 8);
                mechanism::internal::commit_masked_evaluations(context, edge_column(0), source_values(context, 0, true), ed, 8);
                return;
            }
            for (std::size_t column = 0; column < kSourceColumns; ++column)
            {
                mechanism::internal::commit_masked_evaluations(context, node_column(column), source_values(context, column, false), nd, 8);
                mechanism::internal::commit_masked_evaluations(context, edge_column(column), source_values(context, column, true), ed, 8);
            }
        }

        algebra::Polynomial tuple_polynomial(BuildContext &context, const std::string &label, bool edge_side,
                                             const std::vector<std::pair<std::string, Field>> &source_terms,
                                             const std::vector<Field> &public_index)
        {
            const auto domain = edge_side ? edge_domain(context.statement) : node_domain(context.statement);
            if (public_index.size() != domain->size)
                throw std::runtime_error("supplementary tuple public-index vector has the wrong physical domain");
            std::vector<Field> values = public_index;
            std::vector<Field> mask(8, Field::zero());
            for (const auto &[source_label, scalar] : source_terms)
            {
                const auto source = context.objects.find(source_label);
                if (source == context.objects.end() || source->second.opening_polynomial == nullptr)
                    throw std::runtime_error("supplementary tuple is missing a committed source column: " + source_label);
                const auto &polynomial = *source->second.opening_polynomial;
                if (polynomial.basis != algebra::PolynomialBasis::Evaluation || polynomial.domain == nullptr ||
                    polynomial.domain->size != domain->size || polynomial.values().size() != domain->size ||
                    polynomial.zero_domain_blinder.size() != mask.size())
                    throw std::runtime_error("supplementary tuple source has an invalid domain or rank-eight mask: " + source_label);
                for (std::size_t row = 0; row < values.size(); ++row)
                    values[row] += scalar * polynomial.value_at(row);
                for (std::size_t i = 0; i < mask.size(); ++i)
                    mask[i] += scalar * polynomial.zero_domain_blinder[i];
            }
            auto out = algebra::Polynomial::from_evaluations(label, std::move(values), domain);
            out.set_zero_domain_blinder(std::move(mask));
            return out;
        }

        std::vector<std::pair<std::string, Field>> terms_for(const std::vector<std::string> &labels,
                                                              const std::vector<Field> &powers, bool edge_side)
        {
            if (labels.size() != powers.size())
                throw std::runtime_error("supplementary tuple term/power inventory mismatch");
            std::vector<std::pair<std::string, Field>> terms;
            terms.reserve(labels.size());
            for (std::size_t i = 0; i < labels.size(); ++i)
                terms.emplace_back(labels[i], powers[i]);
            (void)edge_side;
            return terms;
        }

        std::vector<Field> powers(const Field &eta, std::size_t count)
        {
            std::vector<Field> out;
            out.reserve(count);
            Field value = Field::one();
            for (std::size_t i = 0; i < count; ++i)
            {
                out.push_back(value);
                value *= eta;
            }
            return out;
        }

        Field evaluate_public(const std::vector<Field> &values, const std::shared_ptr<algebra::RootOfUnityDomain> &domain,
                              const Field &point, const std::string &label)
        {
            return algebra::Polynomial::from_evaluations(label, values, domain).evaluate(point);
        }

        void prove_route(BuildContext &context, Scheme scheme, const std::string &stem,
                         const std::vector<std::string> &node_labels, const std::vector<std::string> &edge_labels,
                         const std::vector<Field> &tuple_powers)
        {
            const auto eta = context.transcript.challenge_excluding(stem + "/eta", [](const Field &value) { return value.is_zero(); });
            auto actual_powers = tuple_powers;
            Field power = Field::one();
            for (auto &value : actual_powers)
            {
                value = power;
                power *= eta;
            }
            auto table = tuple_polynomial(context, stem + "/Table", false,
                                          terms_for(node_labels, actual_powers, false), public_node_ids(context.statement));
            auto query = tuple_polynomial(context, stem + "/Query", true,
                                          terms_for(edge_labels, actual_powers, true), public_edge_sources(context.statement));
            const auto table_values = table.values();
            const auto query_values = query.values();
            mechanism::internal::commit_polynomial(context, stem + "/Table", std::move(table));
            mechanism::internal::commit_polynomial(context, stem + "/Query", std::move(query));
            const auto extras = [&]()
            {
                std::vector<std::string> out = node_labels;
                out.insert(out.end(), edge_labels.begin(), edge_labels.end());
                return out;
            }();
            const auto zeta = mechanism::internal::prove_route_argument(
                context, stem, table_values, query_values, source_multiplicity(context.statement), context.statement.nodes,
                context.statement.edges, node_domain(context.statement), edge_domain(context.statement), extras);

            const auto expected_table = evaluate_public(public_node_ids(context.statement), node_domain(context.statement), zeta,
                                                        "supplementary_public_node_ids");
            const auto expected_query = evaluate_public(public_edge_sources(context.statement), edge_domain(context.statement), zeta,
                                                        "supplementary_public_edge_src");
            auto node_value = Field::zero();
            auto edge_value = Field::zero();
            Field tuple_power = Field::one();
            for (std::size_t i = 0; i < node_labels.size(); ++i)
            {
                node_value += tuple_power * context.objects.at(node_labels[i]).opening_polynomial->evaluate(zeta);
                edge_value += tuple_power * context.objects.at(edge_labels[i]).opening_polynomial->evaluate(zeta);
                tuple_power *= eta;
            }
            if (context.objects.at(stem + "/Table").opening_polynomial->evaluate(zeta) != expected_table + node_value ||
                context.objects.at(stem + "/Query").opening_polynomial->evaluate(zeta) != expected_query + edge_value)
                throw std::runtime_error("supplementary tuple prover failed source-index/score/feature binding");
            (void)scheme;
        }

        void release_completed_route_material(BuildContext &context, const std::string &stem)
        {
            const auto commitments = mechanism::internal::route_commitment_labels(stem);
            const auto group_labels = mechanism::internal::route_opening_group_labels(stem);
            std::vector<const mechanism::OpeningGroup *> groups;
            groups.reserve(group_labels.size());
            for (const auto &group_label : group_labels)
            {
                const auto &group = mechanism::internal::required_opening_group(context.proof, group_label);
                if (group.label != group_label || group.commitment_labels.empty() ||
                    group.commitment_labels.size() != group.values.size())
                    throw std::runtime_error("supplementary route cleanup found an incomplete opening group: " + group_label);
                groups.push_back(&group);
            }

            for (const auto &label : commitments)
            {
                (void)mechanism::internal::required_commitment(context.proof, label);
                const auto object = context.objects.find(label);
                if (object == context.objects.end() || object->second.opening_polynomial == nullptr)
                    throw std::runtime_error("supplementary route cleanup found missing opening material: " + label);
                const bool is_opened = std::any_of(groups.begin(), groups.end(), [&](const auto *group)
                {
                    return std::find(group->commitment_labels.begin(), group->commitment_labels.end(), label) !=
                           group->commitment_labels.end();
                });
                if (!is_opened)
                    throw std::runtime_error("supplementary route cleanup found a commitment without a completed opening: " + label);
            }

            for (const auto &label : commitments)
                context.objects.erase(label);
        }

        bool verify_route(VerifyContext &context, const std::string &stem,
                          const std::vector<std::string> &node_labels, const std::vector<std::string> &edge_labels)
        {
            const auto eta = context.transcript.challenge_excluding(stem + "/eta", [](const Field &value) { return value.is_zero(); });
            for (const auto &label : {stem + "/Table", stem + "/Query"})
            {
                const auto &record = mechanism::internal::required_commitment(context.proof, label);
                context.transcript.absorb_commitment(label, record.point);
                context.objects.emplace(label, crypto::Commitment{label, record.point, nullptr});
            }
            std::vector<std::string> extras = node_labels;
            extras.insert(extras.end(), edge_labels.begin(), edge_labels.end());
            Field zeta = Field::zero();
            if (!mechanism::internal::verify_route_argument(context, stem, source_multiplicity(context.statement),
                    context.statement.nodes, context.statement.edges, node_domain(context.statement), edge_domain(context.statement), extras, &zeta))
                return false;
            const auto &group = mechanism::internal::required_opening_group(context.proof, stem + "/zeta");
            const auto table = mechanism::internal::required_opening_value(group, stem + "/Table");
            const auto query = mechanism::internal::required_opening_value(group, stem + "/Query");
            auto node_tuple = Field::zero();
            auto edge_tuple = Field::zero();
            Field power = Field::one();
            for (const auto &label : node_labels)
            {
                node_tuple += power * mechanism::internal::required_opening_value(group, label);
                power *= eta;
            }
            power = Field::one();
            for (const auto &label : edge_labels)
            {
                edge_tuple += power * mechanism::internal::required_opening_value(group, label);
                power *= eta;
            }
            return table == evaluate_public(public_node_ids(context.statement), node_domain(context.statement), zeta,
                                             "supplementary_public_node_ids") + node_tuple &&
                   query == evaluate_public(public_edge_sources(context.statement), edge_domain(context.statement), zeta,
                                             "supplementary_public_edge_src") + edge_tuple;
        }

        bool verify_fold_point(const mechanism::MechanismProof &proof, const std::string &derived,
                               const std::vector<std::pair<std::string, Field>> &terms)
        {
            std::vector<crypto::G1Point> points;
            std::vector<Field> scalars;
            points.reserve(terms.size());
            scalars.reserve(terms.size());
            for (const auto &[label, scalar] : terms)
            {
                points.push_back(mechanism::internal::required_commitment(proof, label).point);
                scalars.push_back(scalar);
            }
            return crypto::g1_multi_scalar_mul(points, scalars) == mechanism::internal::required_commitment(proof, derived).point;
        }

        std::vector<std::pair<std::string, Field>> fold_terms(const Field &xi, bool edge_side)
        {
            std::vector<std::pair<std::string, Field>> out;
            out.reserve(kFeatureWidth);
            Field power = Field::one();
            for (std::size_t lane = 0; lane < kFeatureWidth; ++lane)
            {
                out.emplace_back(edge_side ? edge_column(lane + 1) : node_column(lane + 1), power);
                power *= xi;
            }
            return out;
        }

        std::vector<Field> fold_edge_witness(const BuildContext &context, const Field &xi)
        {
            const auto &w = context.real_input->witness;
            std::vector<Field> out(context.statement.edge_domain_size, Field::zero());
            Field power = Field::one();
            std::vector<Field> lane_powers;
            lane_powers.reserve(kFeatureWidth);
            for (std::size_t lane = 0; lane < kFeatureWidth; ++lane)
            {
                lane_powers.push_back(power);
                power *= xi;
            }
            for (std::size_t edge = 0; edge < w.edge_count; ++edge)
            {
                const auto src = w.edge_src_indices[edge];
                for (std::size_t lane = 0; lane < kFeatureWidth; ++lane)
                    out[edge] += lane_powers[lane] * w.h_prime.at(src).at(lane);
            }
            return out;
        }

        std::vector<std::string> route_stems(Scheme scheme)
        {
            if (scheme == Scheme::DirectLookup)
            {
                std::vector<std::string> out;
                for (std::size_t column = 0; column < kSourceColumns; ++column)
                    out.push_back("ff/route/supplementary/direct/" + std::to_string(column));
                return out;
            }
            if (scheme == Scheme::MultiColumnLookup)
                return {"ff/route/supplementary/multicolumn"};
            if (scheme == Scheme::FeatureFolding)
                return {"ff/route/supplementary/folded"};
            throw std::runtime_error("scheme is not part of the supplementary lookup experiment");
        }

        std::vector<std::string> route_node_labels(Scheme scheme, std::size_t route_index)
        {
            if (scheme == Scheme::DirectLookup)
                return {node_column(route_index)};
            if (scheme == Scheme::MultiColumnLookup)
                return {node_column(0), node_column(1), node_column(2), node_column(3), node_column(4),
                        node_column(5), node_column(6), node_column(7), node_column(8)};
            if (scheme == Scheme::FeatureFolding)
                return {node_column(0), "ff/H_star_node"};
            throw std::runtime_error("scheme is not part of the supplementary lookup experiment");
        }

        std::vector<std::string> route_edge_labels(Scheme scheme, std::size_t route_index)
        {
            if (scheme == Scheme::DirectLookup)
                return {edge_column(route_index)};
            if (scheme == Scheme::MultiColumnLookup)
                return {edge_column(0), edge_column(1), edge_column(2), edge_column(3), edge_column(4),
                        edge_column(5), edge_column(6), edge_column(7), edge_column(8)};
            if (scheme == Scheme::FeatureFolding)
                return {edge_column(0), "ff/H_star_edge"};
            throw std::runtime_error("scheme is not part of the supplementary lookup experiment");
        }

        std::vector<Field> one_and_powers(const Field &eta, std::size_t count)
        {
            return powers(eta, count);
        }

        void absorb_source_commitments(VerifyContext &context, Scheme scheme)
        {
            for (const auto &label : flattened_sources(scheme))
            {
                const auto &record = mechanism::internal::required_commitment(context.proof, label);
                context.transcript.absorb_commitment(label, record.point);
                context.objects.emplace(label, crypto::Commitment{label, record.point, nullptr});
            }
        }
    }

    void prove_exp2(BuildContext &context, Scheme scheme)
    {
        validate_shape(context.statement, context.real_input);
        if (scheme != Scheme::DirectLookup && scheme != Scheme::MultiColumnLookup && scheme != Scheme::FeatureFolding)
            throw std::runtime_error("invalid scheme for supplementary lookup experiment");
        commit_all_sources(context, scheme);

        if (scheme == Scheme::FeatureFolding)
        {
            const auto xi = context.transcript.challenge_excluding("ff/supplementary/width_fold_xi",
                                                                    [](const Field &value) { return value.is_zero(); });
            const auto node_terms = fold_terms(xi, false);
            mechanism::internal::derive_linear_commitment(context, "ff/H_star_node", node_terms);
            mechanism::internal::commit_masked_evaluations(context, "ff/H_star_edge", fold_edge_witness(context, xi),
                                                            edge_domain(context.statement), 8);
            const auto node_labels = route_node_labels(scheme, 0);
            const auto edge_labels = route_edge_labels(scheme, 0);
            auto tuple_powers = one_and_powers(Field::one(), node_labels.size());
            prove_route(context, scheme, route_stems(scheme).front(), node_labels, edge_labels, tuple_powers);
            return;
        }

        const auto stems = route_stems(scheme);
        for (std::size_t route = 0; route < stems.size(); ++route)
        {
            const auto node_labels = route_node_labels(scheme, route);
            const auto edge_labels = route_edge_labels(scheme, route);
            auto tuple_powers = one_and_powers(Field::one(), node_labels.size());
            prove_route(context, scheme, stems[route], node_labels, edge_labels, tuple_powers);
            if (scheme == Scheme::DirectLookup)
                release_completed_route_material(context, stems[route]);
        }
    }

    bool verify_exp2(VerifyContext &context, Scheme scheme)
    {
        if (context.statement.mechanism != mechanism::Mechanism::FeatureFolding || context.statement.width != kFeatureWidth ||
            (scheme != Scheme::DirectLookup && scheme != Scheme::MultiColumnLookup && scheme != Scheme::FeatureFolding))
            return false;
        absorb_source_commitments(context, scheme);
        if (scheme == Scheme::FeatureFolding)
        {
            const auto xi = context.transcript.challenge_excluding("ff/supplementary/width_fold_xi",
                                                                    [](const Field &value) { return value.is_zero(); });
            const auto node_terms = fold_terms(xi, false);
            if (!verify_fold_point(context.proof, "ff/H_star_node", node_terms))
                return false;
            for (const auto *label : {"ff/H_star_node", "ff/H_star_edge"})
            {
                const auto &record = mechanism::internal::required_commitment(context.proof, label);
                context.transcript.absorb_commitment(label, record.point);
                context.objects.emplace(label, crypto::Commitment{label, record.point, nullptr});
            }
        }
        const auto stems = route_stems(scheme);
        for (std::size_t route = 0; route < stems.size(); ++route)
            if (!verify_route(context, stems[route], route_node_labels(scheme, route), route_edge_labels(scheme, route)))
                return false;
        return true;
    }

    std::vector<std::string> exp2_commitment_labels(const mechanism::PublicStatement &statement, Scheme scheme)
    {
        if (statement.mechanism != mechanism::Mechanism::FeatureFolding || statement.width != kFeatureWidth)
            throw std::runtime_error("supplementary lookup inventory requires a d=8 Feature Folding statement");
        if (scheme != Scheme::DirectLookup && scheme != Scheme::MultiColumnLookup && scheme != Scheme::FeatureFolding)
            throw std::runtime_error("unknown supplementary lookup commitment inventory");
        auto labels = flattened_sources(scheme);
        if (scheme == Scheme::FeatureFolding)
        {
            labels.push_back("ff/H_star_node");
            labels.push_back("ff/H_star_edge");
        }
        for (const auto &stem : route_stems(scheme))
        {
            const auto route = mechanism::internal::route_commitment_labels(stem);
            labels.insert(labels.end(), route.begin(), route.end());
        }
        return labels;
    }

    std::vector<std::string> exp2_opening_group_labels(const mechanism::PublicStatement &statement, Scheme scheme)
    {
        if (statement.mechanism != mechanism::Mechanism::FeatureFolding || statement.width != kFeatureWidth)
            throw std::runtime_error("supplementary lookup inventory requires a d=8 Feature Folding statement");
        std::vector<std::string> labels;
        for (const auto &stem : route_stems(scheme))
        {
            const auto route = mechanism::internal::route_opening_group_labels(stem);
            labels.insert(labels.end(), route.begin(), route.end());
        }
        return labels;
    }

    Exp2Profile exp2_profile(const mechanism::PublicStatement &statement, Scheme scheme)
    {
        if (statement.mechanism != mechanism::Mechanism::FeatureFolding || statement.width != kFeatureWidth)
            throw std::runtime_error("supplementary lookup profile requires a d=8 Feature Folding statement");
        if (scheme != Scheme::DirectLookup && scheme != Scheme::MultiColumnLookup && scheme != Scheme::FeatureFolding)
            throw std::runtime_error("unknown supplementary lookup profile");

        Exp2Profile profile;
        const auto stems = route_stems(scheme);
        profile.route_count = stems.size();
        profile.tuple_width = scheme == Scheme::DirectLookup ? 2 : (scheme == Scheme::MultiColumnLookup ? 10 : 3);
        profile.source_commitment_count = scheme == Scheme::FeatureFolding ? 10 : 18;
        profile.edge_feature_witnesses_per_edge = scheme == Scheme::FeatureFolding ? 1 : kFeatureWidth;
        profile.auxiliary_commitment_count = exp2_commitment_labels(statement, scheme).size() - profile.source_commitment_count;

        const auto n = static_cast<std::uint64_t>(statement.node_domain_size);
        const auto e = static_cast<std::uint64_t>(statement.edge_domain_size);
        const auto srs = static_cast<std::uint64_t>(statement.parent_srs_degree_bound);
        const auto route_count = static_cast<std::uint64_t>(profile.route_count);
        if (n == 0 || e == 0 || srs == 0 || profile.route_count == 0 || profile.tuple_width < 2)
            throw std::runtime_error("supplementary lookup ledger is missing a domain, SRS bound, or route");
        const auto twice_srs = checked_mul(2, srs, "tuple identity degree");
        const auto domains_sum = checked_add(n, e, "domain-size sum");
        const auto pair_left = (domains_sum & 1U) == 0 ? domains_sum / 2 : domains_sum;
        const auto pair_right = (domains_sum & 1U) == 0 ? domains_sum - 1 : (domains_sum - 1) / 2;
        const auto unequal_tuple_pairs = checked_mul(pair_left, pair_right, "eta pair count");
        profile.eta_compression_numerator = checked_mul(
            checked_mul(route_count, unequal_tuple_pairs, "eta compression numerator"),
            static_cast<std::uint64_t>(profile.tuple_width - 1), "eta compression numerator");
        profile.tuple_identity_numerator = checked_mul(
            route_count, checked_add(checked_add(twice_srs, n, "tuple identity degree"), e, "tuple identity degree"),
            "tuple identity numerator");
        const auto active_tuple_count = checked_add(static_cast<std::uint64_t>(statement.nodes),
                                                    static_cast<std::uint64_t>(statement.edges), "active tuple count");
        profile.logup_denominator_numerator = checked_mul(route_count, active_tuple_count, "LogUp denominator numerator");
        const auto route_identity_degrees = checked_add(
            checked_add(checked_add(twice_srs, n, "route identity degree"), checked_add(twice_srs, e, "route identity degree"),
                        "route identity degree"),
            checked_add(checked_add(srs, checked_mul(2, n, "route identity degree"), "route identity degree"),
                        checked_add(srs, e, "route identity degree"), "route identity degree"),
            "route identity degree");
        profile.quotient_identity_numerator = checked_mul(route_count, route_identity_degrees, "quotient identity numerator");
        profile.terminal_crpc_numerator = checked_mul(route_count, srs, "terminal CRPC numerator");
        profile.width_fold_numerator = scheme == Scheme::FeatureFolding ? kFeatureWidth - 1 : 0;
        profile.quotient_crs_numerator = checked_mul(
            route_count, checked_add(checked_mul(2, checked_add(n, 8, "node quotient CRS degree"), "node quotient CRS degree"),
                                     checked_mul(2, checked_add(e, 8, "edge quotient CRS degree"), "edge quotient CRS degree"),
                                     "quotient CRS numerator"), "quotient CRS numerator");

        const auto route_inverse_node_degree = checked_add(checked_add(twice_srs, n, "node inverse identity degree"), 0,
                                                          "node inverse identity degree");
        const auto route_inverse_edge_degree = checked_add(twice_srs, e, "edge inverse identity degree");
        const auto route_acc_node_degree = checked_add(srs, checked_mul(2, n, "node accumulator identity degree"),
                                                       "node accumulator identity degree");
        const auto route_acc_edge_degree = checked_add(srs, e, "edge accumulator identity degree");
        profile.max_field_identity_degree = std::max({route_inverse_node_degree, route_inverse_edge_degree,
                                                       route_acc_node_degree, route_acc_edge_degree,
                                                       profile.tuple_identity_numerator / route_count, srs});
        const auto route_inverse_node_quotient = checked_add(checked_mul(2, n, "node inverse quotient degree"), 13,
                                                             "node inverse quotient degree");
        const auto route_inverse_edge_quotient = checked_add(checked_mul(2, e, "edge inverse quotient degree"), 13,
                                                             "edge inverse quotient degree");
        const auto route_acc_node_quotient = checked_add(checked_mul(2, n, "node accumulator quotient degree"), 7,
                                                         "node accumulator quotient degree");
        const auto route_acc_edge_quotient = checked_add(checked_mul(2, e, "edge accumulator quotient degree"), 7,
                                                         "edge accumulator quotient degree");
        const auto max_quotient_degree = std::max({route_inverse_node_quotient, route_inverse_edge_quotient,
                                                   route_acc_node_quotient, route_acc_edge_quotient});
        profile.max_field_excluded_roots = std::max(checked_add(max_quotient_degree, 1, "excluded-root bound"),
                                                    checked_add(domains_sum, 1, "excluded-root bound"));

        if (scheme == Scheme::FeatureFolding)
            profile.challenge_labels.push_back("ff/supplementary/width_fold_xi");
        const auto base_current_members = [](const std::string &stem)
        {
            std::vector<std::string> members{
                stem + "/Table", stem + "/Query", stem + "/J_node", stem + "/J_edge", stem + "/R_node", stem + "/R_edge",
                stem + "/Q_inv_node", mechanism::internal::quotient_mask_label(stem + "/Q_inv_node"),
                stem + "/Q_inv_edge", mechanism::internal::quotient_mask_label(stem + "/Q_inv_edge"),
                stem + "/Q_acc_node", mechanism::internal::quotient_mask_label(stem + "/Q_acc_node"),
                stem + "/Q_acc_edge", mechanism::internal::quotient_mask_label(stem + "/Q_acc_edge")};
            return members;
        };
        for (std::size_t route = 0; route < stems.size(); ++route)
        {
            const auto &stem = stems[route];
            auto extras = route_node_labels(scheme, route);
            const auto edge_extras = route_edge_labels(scheme, route);
            extras.insert(extras.end(), edge_extras.begin(), edge_extras.end());
            auto current_members = base_current_members(stem);
            current_members.insert(current_members.end(), extras.begin(), extras.end());
            const auto groups = mechanism::internal::route_opening_group_labels(stem);
            profile.opening_groups.push_back(SupplementaryOpeningGroup{
                groups.at(0), current_members, static_cast<std::uint64_t>(current_members.size() - 1)});
            profile.opening_groups.push_back(SupplementaryOpeningGroup{groups.at(1), {stem + "/R_node"}, 0});
            profile.opening_groups.push_back(SupplementaryOpeningGroup{groups.at(2), {stem + "/R_edge"}, 0});
            profile.opening_groups.push_back(SupplementaryOpeningGroup{groups.at(3), {stem + "/R_edge_shifted"}, 0});
            profile.opening_groups.push_back(SupplementaryOpeningGroup{groups.at(4), {stem + "/R_edge"}, 0});
            profile.opening_groups.push_back(SupplementaryOpeningGroup{groups.at(5), {stem + "/terminal_virtual"}, 0});

            profile.challenge_labels.push_back(stem + "/eta");
            profile.challenge_labels.push_back(stem + "/beta");
            profile.challenge_labels.push_back(stem + "/zeta");
            profile.challenge_labels.push_back("mechanism_open_fold:v3:" + groups.at(0));
            profile.challenge_labels.push_back("mechanism_open_fold:v3:" + groups.at(1));
            profile.challenge_labels.push_back("mechanism_open_fold:v3:" + groups.at(2));
            profile.challenge_labels.push_back(stem + "/terminal_y");
            profile.challenge_labels.push_back("mechanism_open_fold:v3:" + groups.at(3));
            profile.challenge_labels.push_back("mechanism_open_fold:v3:" + groups.at(4));
            profile.challenge_labels.push_back("mechanism_open_fold:v3:" + groups.at(5));
        }
        for (const auto &group : profile.opening_groups)
            profile.opening_fold_numerator += group.fold_degree;

        profile.fiat_shamir_query_budget_max = kFiatShamirQueryBudgetMax;
        profile.kzg_point_group_games = static_cast<std::uint64_t>(profile.opening_groups.size());
        profile.registry_assumption_terms = 1;
        profile.random_oracle_assumption_terms = 1;
        profile.total_128bit_assumption_terms = checked_add(
            checked_add(profile.kzg_point_group_games, profile.random_oracle_assumption_terms, "128-bit assumption terms"),
            profile.registry_assumption_terms, "128-bit assumption terms");

        const std::array<std::uint64_t, 7> field_components{
            profile.eta_compression_numerator,
            profile.tuple_identity_numerator,
            profile.logup_denominator_numerator,
            profile.quotient_identity_numerator,
            profile.terminal_crpc_numerator,
            profile.opening_fold_numerator,
            profile.width_fold_numerator};
        std::uint64_t unamplified = 0;
        for (const auto component : field_components)
            unamplified = checked_add(unamplified, component, "unamplified field numerator");
        profile.field_unamplified_numerator = unamplified;

        const Wide max_wide = ~static_cast<Wide>(0);
        const Wide field_error = static_cast<Wide>(unamplified) * kFiatShamirQueryBudgetMax;
        const Wide crs_error = static_cast<Wide>(profile.quotient_crs_numerator) * kFiatShamirQueryBudgetMax;
        if (crs_error > max_wide - field_error)
            throw std::runtime_error("supplementary lookup amplified field and CRS errors overflow 128-bit arithmetic");
        const Wide amplified_field_and_crs = field_error + crs_error;
        const auto total_limbs = std::array<std::uint64_t, 3>{
            static_cast<std::uint64_t>(amplified_field_and_crs),
            static_cast<std::uint64_t>(amplified_field_and_crs >> 64U),
            profile.total_128bit_assumption_terms};
        const std::array<std::uint64_t, 3> target_limbs{0, 0, 64}; // 2^(254-120) = 2^134
        profile.field_error_numerator_decimal = uint128_decimal(field_error);
        profile.crs_error_numerator_decimal = uint128_decimal(crs_error);
        profile.total_error_numerator_decimal = uint192_decimal(total_limbs);
        profile.target_error_numerator_decimal = uint192_decimal(target_limbs);

        profile.scalar_modulus_decimal = checked_scalar_modulus_decimal();
        const auto max_domain = std::max(n, e);
        profile.crs_denominator_decimal = subtract_small_decimal(
            profile.scalar_modulus_decimal, checked_add(max_domain, 1, "CRS denominator exclusion"));
        profile.field_denominator_decimal = subtract_small_decimal(
            profile.scalar_modulus_decimal, profile.max_field_identity_degree);
        profile.meets_target = limbs_less_equal(total_limbs, target_limbs) &&
                               decimal_greater(profile.crs_denominator_decimal, kConservativeFieldDenominator) &&
                               decimal_greater(profile.field_denominator_decimal, kConservativeFieldDenominator) &&
                               profile.challenge_labels.size() <= kFiatShamirQueryBudgetMax &&
                               profile.required_kzg_assumption_bits >= 128 &&
                               profile.required_fiat_shamir_assumption_bits >= 128 &&
                               profile.computational_assumption_bits >= 128;
        if (!profile.meets_target)
            throw std::runtime_error("supplementary lookup numerical security ledger does not meet the 120-bit target");
        return profile;
    }
}
