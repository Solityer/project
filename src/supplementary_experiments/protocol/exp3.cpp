#include "protocol/exp3.hpp"

#include "gatzk/algebra/vector_ops.hpp"
#include "gatzk/crypto/kzg.hpp"
#include "gatzk/protocol/psq.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace gatzk::supplementary
{
    namespace
    {
        using namespace mechanism;
        using namespace mechanism::internal;
        using FieldElement = algebra::FieldElement;
        using Coefficients = std::vector<FieldElement>;

        constexpr const char *kU = "sn/U_edge";
        constexpr const char *kVStar = "sn/V_star_edge";
        constexpr const char *kSum = "sn/Sum_node";
        constexpr const char *kHaggStar = "sn/Hagg_star_node";

        struct RawWitness
        {
            std::vector<FieldElement> u;
            std::vector<std::vector<FieldElement>> v;
            std::vector<FieldElement> sum;
            std::vector<std::vector<FieldElement>> hagg;
        };

        struct Channel
        {
            std::string name;
            std::string weight_label;
            std::vector<FieldElement> weights;
            std::string target_label;
            std::vector<FieldElement> targets;
        };

        struct PsqLabels
        {
            std::string state;
            std::string quotient_step;
            std::string quotient_terminal;
            std::string target_edge;
        };

        std::string v_label(std::size_t lane)
        {
            return "sn/V_edge/" + std::to_string(lane);
        }

        std::string hagg_label(std::size_t lane)
        {
            return "sn/Hagg_node/" + std::to_string(lane);
        }

        std::string psq_prefix(const std::string &channel)
        {
            return "sn/psq/" + channel;
        }

        std::string route_prefix(const std::string &channel)
        {
            return "sn/route/" + channel;
        }

        std::string target_edge_label(const std::string &channel)
        {
            return "sn/target_edge/" + channel;
        }

        PsqLabels psq_labels(const std::string &channel)
        {
            const auto prefix = psq_prefix(channel);
            return PsqLabels{prefix + "/state", prefix + "/Q_step", prefix + "/Q_group_terminal", target_edge_label(channel)};
        }

        void require(bool condition, const std::string &message)
        {
            if (!condition)
                throw std::runtime_error(message);
        }

        void validate_topology(const PublicStatement &s)
        {
            require(s.mechanism == Mechanism::SharedNeighborhood, "EXP3 received a non-neighborhood statement");
            require(s.source_layer == 0 && s.source_head == 0 && s.formal_head_width == 8 && s.width == 8,
                    "EXP3 requires layer 0, head 0, and the full formal width d=8");
            require(s.nodes > 0 && s.edges >= s.nodes && s.graphs > 0 && s.graphs <= s.nodes &&
                        s.node_domain_size > s.nodes && s.edge_domain_size > s.edges,
                    "EXP3 statement has an illegal workload shape");
            require(s.node_ptr.size() == s.graphs + 1 && s.edge_ptr.size() == s.graphs + 1 && s.topology.size() == s.edges,
                    "EXP3 graph pointer/topology shape mismatch");
            require(s.node_ptr.front() == 0 && s.node_ptr.back() == s.nodes && s.edge_ptr.front() == 0 && s.edge_ptr.back() == s.edges,
                    "EXP3 graph pointers have invalid endpoints");
            std::vector<std::size_t> indegree(s.nodes, 0);
            std::vector<bool> self_edge(s.nodes, false);
            for (std::size_t graph = 0; graph < s.graphs; ++graph)
            {
                require(s.node_ptr[graph] < s.node_ptr[graph + 1] && s.node_ptr[graph + 1] <= s.nodes &&
                            s.edge_ptr[graph] < s.edge_ptr[graph + 1] && s.edge_ptr[graph + 1] <= s.edges,
                        "EXP3 graph pointer range is empty or out of bounds");
                for (std::size_t edge = s.edge_ptr[graph]; edge < s.edge_ptr[graph + 1]; ++edge)
                    require(s.topology[edge].graph == graph, "EXP3 edge pointer disagrees with the public graph id");
            }
            std::tuple<std::uint64_t, std::uint64_t> previous{};
            for (std::size_t index = 0; index < s.topology.size(); ++index)
            {
                const auto &edge = s.topology[index];
                require(edge.graph < s.graphs && edge.src >= s.node_ptr[edge.graph] && edge.src < s.node_ptr[edge.graph + 1] &&
                            edge.dst >= s.node_ptr[edge.graph] && edge.dst < s.node_ptr[edge.graph + 1],
                        "EXP3 topology contains a cross-graph or out-of-range edge");
                const auto current = std::make_tuple(edge.graph, edge.dst);
                require(index == 0 || previous <= current, "EXP3 topology is not ordered by graph and destination");
                previous = current;
                ++indegree[static_cast<std::size_t>(edge.dst)];
                if (edge.src == edge.dst)
                    self_edge[static_cast<std::size_t>(edge.dst)] = true;
            }
            for (std::size_t node = 0; node < s.nodes; ++node)
            {
                require(indegree[node] != 0, "EXP3 leaves a target with zero in-degree");
                require(self_edge[node], "EXP3 positive in-degree target lacks its required self-edge");
            }
        }

        std::vector<FieldElement> pad_to_domain(const std::vector<FieldElement> &values, std::size_t size)
        {
            if (values.size() > size)
                throw std::runtime_error("EXP3 witness exceeds its authenticated evaluation domain");
            auto result = values;
            result.resize(size, FieldElement::zero());
            return result;
        }

        RawWitness make_raw_witness(const ProofBuildContext &context)
        {
            const auto &s = context.statement;
            RawWitness out;
            out.v.assign(s.width, std::vector<FieldElement>(s.edges, FieldElement::zero()));
            out.hagg.assign(s.width, std::vector<FieldElement>(s.nodes, FieldElement::zero()));
            if (context.real_input != nullptr)
            {
                const auto &w = context.real_input->witness;
                require(w.width == 8 && w.node_count == s.nodes && w.edge_count == s.edges &&
                            w.node_ptr == s.node_ptr && w.edge_ptr == s.edge_ptr,
                        "EXP3 real input does not match the formal width-8 statement");
                require(w.u.size() == s.edges && w.sum.size() == s.nodes && w.weighted_edge_features.size() == s.edges &&
                            w.aggregate_pre_activation.size() == s.nodes,
                        "EXP3 real input has an incomplete attention or aggregate witness");
                for (std::size_t edge = 0; edge < s.edges; ++edge)
                {
                    require(w.edge_src_indices.at(edge) == s.topology[edge].src && w.edge_dst_indices.at(edge) == s.topology[edge].dst,
                            "EXP3 real input topology differs from the public statement");
                    require(w.weighted_edge_features[edge].size() == s.width,
                            "EXP3 real edge feature has an invalid width");
                    for (std::size_t lane = 0; lane < s.width; ++lane)
                        out.v[lane][edge] = w.weighted_edge_features[edge][lane];
                }
                for (std::size_t node = 0; node < s.nodes; ++node)
                {
                    require(w.aggregate_pre_activation[node].size() == s.width,
                            "EXP3 real aggregate target has an invalid width");
                    for (std::size_t lane = 0; lane < s.width; ++lane)
                        out.hagg[lane][node] = w.aggregate_pre_activation[node][lane];
                }
                out.u = w.u;
                out.sum = w.sum;
                return out;
            }

            out.u = derive_witness_fields(context.witness_seed, kU, s.edges);
            out.sum.assign(s.nodes, FieldElement::zero());
            for (std::size_t lane = 0; lane < s.width; ++lane)
                out.v[lane] = derive_witness_fields(context.witness_seed, v_label(lane), s.edges);
            for (std::size_t edge_index = 0; edge_index < s.edges; ++edge_index)
            {
                const auto dst = static_cast<std::size_t>(s.topology[edge_index].dst);
                out.sum[dst] += out.u[edge_index];
                for (std::size_t lane = 0; lane < s.width; ++lane)
                    out.hagg[lane][dst] += out.v[lane][edge_index];
            }
            return out;
        }

        void commit_raw_witness(ProofBuildContext &context, const RawWitness &raw)
        {
            const auto &s = context.statement;
            const auto edge_domain = algebra::RootOfUnityDomain::create(s.edge_domain, s.edge_domain_size);
            const auto node_domain = algebra::RootOfUnityDomain::create(s.node_domain, s.node_domain_size);
            commit_masked_evaluations(context, kU, pad_to_domain(raw.u, s.edge_domain_size), edge_domain, 8);
            for (std::size_t lane = 0; lane < s.width; ++lane)
                commit_masked_evaluations(context, v_label(lane), pad_to_domain(raw.v[lane], s.edge_domain_size), edge_domain, 8);
            commit_masked_evaluations(context, kSum, pad_to_domain(raw.sum, s.node_domain_size), node_domain, 8);
            for (std::size_t lane = 0; lane < s.width; ++lane)
                commit_masked_evaluations(context, hagg_label(lane), pad_to_domain(raw.hagg[lane], s.node_domain_size), node_domain, 8);
        }

        bool verify_linear_commitment(const MechanismProof &proof, const std::string &derived_label,
                                      const std::vector<std::pair<std::string, FieldElement>> &terms)
        {
            std::vector<crypto::G1Point> points;
            std::vector<FieldElement> scalars;
            points.reserve(terms.size());
            scalars.reserve(terms.size());
            for (const auto &[label, scalar] : terms)
            {
                points.push_back(required_commitment(proof, label).point);
                scalars.push_back(scalar);
            }
            return crypto::g1_multi_scalar_mul(points, scalars) == required_commitment(proof, derived_label).point;
        }

        void absorb_recorded_commitment(ProofVerifyContext &context, const std::string &label)
        {
            const auto &record = required_commitment(context.proof, label);
            context.transcript.absorb_commitment(label, record.point);
            context.objects.emplace(label, Commitment{label, record.point, nullptr});
        }

        void require_linear_mask_lineage(const ProofBuildContext &context, const std::string &derived_label,
                                         const std::vector<std::pair<std::string, FieldElement>> &terms)
        {
            const auto derived = context.objects.find(derived_label);
            require(derived != context.objects.end() && derived->second.opening_polynomial != nullptr,
                    "EXP3 derived commitment is missing its opening polynomial");
            std::vector<FieldElement> expected_mask;
            for (const auto &[source_label, scalar] : terms)
            {
                const auto source = context.objects.find(source_label);
                require(source != context.objects.end() && source->second.opening_polynomial != nullptr,
                        "EXP3 linear source is missing its opening polynomial");
                const auto &source_poly = *source->second.opening_polynomial;
                const auto &derived_poly = *derived->second.opening_polynomial;
                require(source_poly.basis == algebra::PolynomialBasis::Evaluation && derived_poly.basis == source_poly.basis &&
                            source_poly.domain != nullptr && derived_poly.domain != nullptr &&
                            source_poly.domain->name == derived_poly.domain->name && source_poly.domain->size == derived_poly.domain->size,
                        "EXP3 linear commitment mixed incompatible polynomial domains");
                if (expected_mask.size() < source_poly.zero_domain_blinder.size())
                    expected_mask.resize(source_poly.zero_domain_blinder.size(), FieldElement::zero());
                for (std::size_t i = 0; i < source_poly.zero_domain_blinder.size(); ++i)
                    expected_mask[i] += scalar * source_poly.zero_domain_blinder[i];
            }
            require(expected_mask.size() == 8 && derived->second.opening_polynomial->zero_domain_blinder == expected_mask,
                    "EXP3 linear commitment did not preserve its complete rank-8 mask lineage");
        }

        std::vector<FieldElement> group_start_selector(const PublicStatement &s)
        {
            std::vector<FieldElement> starts(s.edge_domain_size, FieldElement::zero());
            for (std::size_t edge = 0; edge < s.edges; ++edge)
                if (edge == 0 || s.topology[edge - 1].graph != s.topology[edge].graph ||
                    s.topology[edge - 1].dst != s.topology[edge].dst)
                    starts[edge] = FieldElement::one();
            return starts;
        }

        std::vector<FieldElement> group_end_selector(const PublicStatement &s, const std::vector<FieldElement> &starts)
        {
            std::vector<FieldElement> ends(s.edge_domain_size, FieldElement::zero());
            for (std::size_t edge = 0; edge < s.edges; ++edge)
                if (edge + 1 == s.edges || !starts[edge + 1].is_zero())
                    ends[edge] = FieldElement::one();
            return ends;
        }

        std::vector<FieldElement> valid_edge_selector(const PublicStatement &s)
        {
            std::vector<FieldElement> valid(s.edge_domain_size, FieldElement::zero());
            std::fill(valid.begin(), valid.begin() + static_cast<std::ptrdiff_t>(s.edges), FieldElement::one());
            return valid;
        }

        std::vector<FieldElement> edge_target_values(const PublicStatement &s, const std::vector<FieldElement> &node_targets)
        {
            std::vector<FieldElement> values(s.edges, FieldElement::zero());
            for (std::size_t edge = 0; edge < s.edges; ++edge)
                values[edge] = node_targets.at(static_cast<std::size_t>(s.topology[edge].dst));
            return values;
        }

        Coefficients materialize(const Polynomial &polynomial)
        {
            if (polynomial.basis == algebra::PolynomialBasis::Coefficient)
                return polynomial.values();
            require(polynomial.domain != nullptr, "EXP3 polynomial has no evaluation domain");
            const auto degree = polynomial.domain->size + polynomial.zero_domain_blinder.size() - 1;
            return algebra::materialize_blinded_coefficients(polynomial, degree);
        }

        Coefficients add_poly(const Coefficients &lhs, const Coefficients &rhs)
        {
            Coefficients out(std::max(lhs.size(), rhs.size()), FieldElement::zero());
            for (std::size_t i = 0; i < out.size(); ++i)
            {
                if (i < lhs.size())
                    out[i] += lhs[i];
                if (i < rhs.size())
                    out[i] += rhs[i];
            }
            return out;
        }

        Coefficients sub_poly(const Coefficients &lhs, const Coefficients &rhs)
        {
            Coefficients out(std::max(lhs.size(), rhs.size()), FieldElement::zero());
            for (std::size_t i = 0; i < out.size(); ++i)
            {
                if (i < lhs.size())
                    out[i] += lhs[i];
                if (i < rhs.size())
                    out[i] -= rhs[i];
            }
            return out;
        }

        Coefficients mul_poly(const Coefficients &lhs, const Coefficients &rhs)
        {
            if (lhs.empty() || rhs.empty())
                return {};
            if (lhs.size() > std::numeric_limits<std::size_t>::max() - rhs.size() + 1)
                throw std::runtime_error("EXP3 quotient convolution size overflow");
            const auto product_size = lhs.size() + rhs.size() - 1;
            std::size_t ntt_size = 1;
            while (ntt_size < product_size)
            {
                if (ntt_size > std::numeric_limits<std::size_t>::max() / 2)
                    throw std::runtime_error("EXP3 quotient NTT size overflow");
                ntt_size *= 2;
            }
            Coefficients left(ntt_size, FieldElement::zero());
            Coefficients right(ntt_size, FieldElement::zero());
            std::copy(lhs.begin(), lhs.end(), left.begin());
            std::copy(rhs.begin(), rhs.end(), right.begin());
            algebra::ntt_in_place(FieldElement::mutable_native_array_data(left.data()), ntt_size);
            algebra::ntt_in_place(FieldElement::mutable_native_array_data(right.data()), ntt_size);
            for (std::size_t i = 0; i < ntt_size; ++i)
                left[i] *= right[i];
            algebra::intt_in_place(FieldElement::mutable_native_array_data(left.data()), ntt_size);
            left.resize(product_size);
            return left;
        }

        Coefficients rotate_poly(const Coefficients &source, const FieldElement &omega)
        {
            Coefficients out(source.size(), FieldElement::zero());
            auto power = FieldElement::one();
            for (std::size_t i = 0; i < source.size(); ++i)
            {
                out[i] = source[i] * power;
                power *= omega;
            }
            return out;
        }

        Polynomial selector_polynomial(const std::string &label, const std::vector<FieldElement> &values,
                                       const std::shared_ptr<algebra::RootOfUnityDomain> &domain)
        {
            return Polynomial::from_evaluations(label, values, domain);
        }

        void commit_psq(ProofBuildContext &context, const Channel &channel, const std::vector<FieldElement> &starts,
                        const std::vector<FieldElement> &ends)
        {
            const auto &s = context.statement;
            const auto edge_domain = algebra::RootOfUnityDomain::create(s.edge_domain, s.edge_domain_size);
            const auto labels = psq_labels(channel.name);
            auto full_weight = pad_to_domain(channel.weights, s.edge_domain_size);
            const auto state_values = protocol::build_group_prefix_state(full_weight, starts);
            const auto edge_targets = edge_target_values(s, channel.targets);
            commit_masked_evaluations(context, labels.target_edge, pad_to_domain(edge_targets, s.edge_domain_size), edge_domain, 8);
            commit_masked_evaluations(context, labels.state, state_values, edge_domain, 8);

            const auto valid = valid_edge_selector(s);
            const auto valid_poly = materialize(selector_polynomial("exp3/selector/valid", valid, edge_domain));
            const auto start_poly = materialize(selector_polynomial("exp3/selector/start", starts, edge_domain));
            const auto end_poly = materialize(selector_polynomial("exp3/selector/end", ends, edge_domain));
            const auto state_poly = materialize(*context.objects.at(labels.state).opening_polynomial);
            const auto weight_poly = materialize(*context.objects.at(channel.weight_label).opening_polynomial);
            const auto target_poly = materialize(*context.objects.at(labels.target_edge).opening_polynomial);
            const auto omega = edge_domain->omega;
            const auto state_next = rotate_poly(state_poly, omega);
            const auto valid_next = rotate_poly(valid_poly, omega);
            const auto start_next = rotate_poly(start_poly, omega);
            const auto weight_next = rotate_poly(weight_poly, omega);
            const auto one_minus_valid = sub_poly({FieldElement::one()}, valid_next);
            const auto one_minus_start = sub_poly({FieldElement::one()}, start_next);
            const auto grouped_weight = add_poly(mul_poly(start_next, weight_next),
                                                 mul_poly(one_minus_start, add_poly(state_poly, weight_next)));
            const auto recurrence_rhs = add_poly(mul_poly(one_minus_valid, state_poly), mul_poly(valid_next, grouped_weight));
            const auto recurrence_residual = sub_poly(state_next, recurrence_rhs);
            auto q_step = quotient_by_domain_vanishing(
                Polynomial::from_coefficients(labels.quotient_step, recurrence_residual), s.edge_domain_size, labels.quotient_step);
            const auto terminal_residual = mul_poly(end_poly, sub_poly(state_poly, target_poly));
            auto q_terminal = quotient_by_domain_vanishing(
                Polynomial::from_coefficients(labels.quotient_terminal, terminal_residual), s.edge_domain_size, labels.quotient_terminal);
            commit_quotient_with_mask(context, labels.quotient_step, std::move(q_step), s.edge_domain_size);
            commit_quotient_with_mask(context, labels.quotient_terminal, std::move(q_terminal), s.edge_domain_size);
        }

        std::vector<FieldElement> node_multiplicities(const PublicStatement &s)
        {
            std::vector<FieldElement> multiplicity(s.node_domain_size, FieldElement::zero());
            for (const auto &edge : s.topology)
                multiplicity.at(static_cast<std::size_t>(edge.dst)) += FieldElement::one();
            return multiplicity;
        }

        std::vector<FieldElement> route_table_values(const PublicStatement &s, const std::vector<FieldElement> &targets,
                                                     const FieldElement &eta)
        {
            require(targets.size() == s.nodes, "EXP3 node route target has an invalid length");
            std::vector<FieldElement> values(s.node_domain_size, FieldElement::zero());
            for (std::size_t node = 0; node < s.nodes; ++node)
                values[node] = FieldElement(static_cast<std::uint64_t>(node)) + eta * targets[node];
            return values;
        }

        std::vector<FieldElement> route_query_values(const PublicStatement &s, const std::vector<FieldElement> &targets,
                                                     const FieldElement &eta)
        {
            require(targets.size() == s.edges, "EXP3 edge route target has an invalid length");
            std::vector<FieldElement> values(s.edge_domain_size, FieldElement::zero());
            for (std::size_t edge = 0; edge < s.edges; ++edge)
                values[edge] = FieldElement(s.topology[edge].dst) + eta * targets[edge];
            return values;
        }

        void prove_route(ProofBuildContext &context, const Channel &channel, const std::vector<FieldElement> &multiplicity)
        {
            const auto &s = context.statement;
            const auto node_domain = algebra::RootOfUnityDomain::create(s.node_domain, s.node_domain_size);
            const auto edge_domain = algebra::RootOfUnityDomain::create(s.edge_domain, s.edge_domain_size);
            const auto stem = route_prefix(channel.name);
            const auto eta = context.transcript.challenge_excluding(stem + "/eta", [](const FieldElement &x) { return x.is_zero(); });
            const auto target_edges = edge_target_values(s, channel.targets);
            const auto table_values = route_table_values(s, channel.targets, eta);
            const auto query_values = route_query_values(s, target_edges, eta);
            const auto table_label = stem + "/Table";
            const auto query_label = stem + "/Query";

            auto table_polynomial = Polynomial::from_evaluations(table_label, table_values, node_domain);
            const auto &node_source = context.objects.at(channel.target_label).opening_polynomial;
            require(node_source != nullptr && node_source->zero_domain_blinder.size() == 8,
                    "EXP3 node target lacks its rank-8 privacy mask");
            if (!node_source->zero_domain_blinder.empty())
            {
                auto tuple_mask = node_source->zero_domain_blinder;
                for (auto &coefficient : tuple_mask)
                    coefficient *= eta;
                table_polynomial.set_zero_domain_blinder(std::move(tuple_mask));
            }
            commit_polynomial(context, table_label, std::move(table_polynomial));

            auto query_polynomial = Polynomial::from_evaluations(query_label, query_values, edge_domain);
            const auto &edge_source = context.objects.at(target_edge_label(channel.name)).opening_polynomial;
            require(edge_source != nullptr && edge_source->zero_domain_blinder.size() == 8,
                    "EXP3 edge target lacks its rank-8 privacy mask");
            if (!edge_source->zero_domain_blinder.empty())
            {
                auto tuple_mask = edge_source->zero_domain_blinder;
                for (auto &coefficient : tuple_mask)
                    coefficient *= eta;
                query_polynomial.set_zero_domain_blinder(std::move(tuple_mask));
            }
            commit_polynomial(context, query_label, std::move(query_polynomial));
            prove_route_argument(context, stem, table_values, query_values, multiplicity, s.nodes, s.edges,
                                 node_domain, edge_domain, {channel.target_label, target_edge_label(channel.name)});
        }

        std::vector<FieldElement> point_group_values(const ProofBuildContext &context, const std::vector<std::string> &labels,
                                                     const FieldElement &point)
        {
            std::vector<FieldElement> values;
            values.reserve(labels.size());
            for (const auto &label : labels)
            {
                const auto it = context.objects.find(label);
                require(it != context.objects.end() && it->second.opening_polynomial != nullptr,
                        "EXP3 opening source is missing: " + label);
                values.push_back(it->second.opening_polynomial->evaluate(point));
            }
            return values;
        }

        void prove_independent_batched(ProofBuildContext &context)
        {
            const auto &s = context.statement;
            validate_topology(s);
            const auto raw = make_raw_witness(context);
            commit_raw_witness(context, raw);

            const auto xi = context.transcript.challenge_excluding("sn/width_fold_xi", [](const FieldElement &x) { return x.is_zero(); });
            FieldElement xi_power = FieldElement::one();
            std::vector<std::pair<std::string, FieldElement>> edge_terms;
            std::vector<std::pair<std::string, FieldElement>> node_terms;
            edge_terms.reserve(s.width);
            node_terms.reserve(s.width);
            for (std::size_t lane = 0; lane < s.width; ++lane)
            {
                edge_terms.emplace_back(v_label(lane), xi_power);
                node_terms.emplace_back(hagg_label(lane), xi_power);
                xi_power *= xi;
            }
            derive_linear_commitment(context, kVStar, edge_terms);
            derive_linear_commitment(context, kHaggStar, node_terms);
            require_linear_mask_lineage(context, kVStar, edge_terms);
            require_linear_mask_lineage(context, kHaggStar, node_terms);

            std::vector<FieldElement> folded_edges(s.edges, FieldElement::zero());
            std::vector<FieldElement> folded_targets(s.nodes, FieldElement::zero());
            xi_power = FieldElement::one();
            for (std::size_t lane = 0; lane < s.width; ++lane)
            {
                for (std::size_t edge = 0; edge < s.edges; ++edge)
                    folded_edges[edge] += xi_power * raw.v[lane][edge];
                for (std::size_t node = 0; node < s.nodes; ++node)
                    folded_targets[node] += xi_power * raw.hagg[lane][node];
                xi_power *= xi;
            }

            const std::vector<Channel> channels{
                Channel{"den", kU, raw.u, kSum, raw.sum},
                Channel{"agg", kVStar, std::move(folded_edges), kHaggStar, std::move(folded_targets)},
            };
            const auto starts = group_start_selector(s);
            const auto ends = group_end_selector(s, starts);
            const auto multiplicity = node_multiplicities(s);

            // Emit each channel in the same strict order consumed by the verifier. The common
            // batching point is still sampled only after both channels' PSQ commitments exist.
            for (const auto &channel : channels)
            {
                commit_psq(context, channel, starts, ends);
                prove_route(context, channel, multiplicity);
            }

            const auto edge_domain = algebra::RootOfUnityDomain::create(s.edge_domain, s.edge_domain_size);
            const auto zeta = context.transcript.challenge_excluding(
                "sn/psq/independent_batched/zeta",
                [&](const FieldElement &x) { return x.is_zero() || edge_domain->zero_polynomial_eval(x).is_zero(); });
            const auto den = psq_labels("den");
            const auto agg = psq_labels("agg");
            const std::vector<std::string> batched_step_labels{
                den.state, kU, den.quotient_step, quotient_mask_label(den.quotient_step),
                agg.state, kVStar, agg.quotient_step, quotient_mask_label(agg.quotient_step),
            };
            add_opening_group(context, "sn/psq/independent_batched/open/step", batched_step_labels,
                              point_group_values(context, batched_step_labels, zeta), zeta);

            for (const auto &channel : channels)
            {
                const auto labels = psq_labels(channel.name);
                const auto next = zeta * edge_domain->omega;
                const auto next_labels = psq_prefix(channel.name) + "/open/step_next";
                const std::vector<std::string> next_commitments{labels.state, channel.weight_label};
                add_opening_group(context, next_labels, next_commitments,
                                  point_group_values(context, next_commitments, next), next);

                const auto terminal_point = context.transcript.challenge_excluding(
                    psq_prefix(channel.name) + "/terminal_point",
                    [&](const FieldElement &x) { return x.is_zero() || edge_domain->zero_polynomial_eval(x).is_zero(); });
                const auto terminal_group = psq_prefix(channel.name) + "/open/group_terminal";
                const std::vector<std::string> terminal_labels{
                    labels.state, labels.target_edge, labels.quotient_terminal, quotient_mask_label(labels.quotient_terminal),
                };
                add_opening_group(context, terminal_group, terminal_labels,
                                  point_group_values(context, terminal_labels, terminal_point), terminal_point);
            }
        }

        Polynomial public_selector(const std::vector<FieldElement> &selector,
                                   const std::shared_ptr<algebra::RootOfUnityDomain> &domain, const std::string &label)
        {
            return Polynomial::from_evaluations(label, selector, domain);
        }

        Polynomial public_node_ids(const PublicStatement &s, const std::shared_ptr<algebra::RootOfUnityDomain> &domain)
        {
            std::vector<FieldElement> ids(s.node_domain_size, FieldElement::zero());
            for (std::size_t node = 0; node < s.nodes; ++node)
                ids[node] = FieldElement(static_cast<std::uint64_t>(node));
            return Polynomial::from_evaluations("exp3/public/node_id", std::move(ids), domain);
        }

        Polynomial public_edge_dst(const PublicStatement &s, const std::shared_ptr<algebra::RootOfUnityDomain> &domain)
        {
            std::vector<FieldElement> dst(s.edge_domain_size, FieldElement::zero());
            for (std::size_t edge = 0; edge < s.edges; ++edge)
                dst[edge] = FieldElement(s.topology[edge].dst);
            return Polynomial::from_evaluations("exp3/public/edge_dst", std::move(dst), domain);
        }

        bool check_route_tuple(const ProofVerifyContext &context, const std::string &stem, const std::string &node_target_label,
                               const std::string &edge_target_label, const FieldElement &eta,
                               const Polynomial &node_ids, const Polynomial &edge_dst)
        {
            const auto group = required_opening_group(context.proof, stem + "/zeta");
            const auto table = required_opening_value(group, stem + "/Table");
            const auto query = required_opening_value(group, stem + "/Query");
            const auto node_target = required_opening_value(group, node_target_label);
            const auto edge_target = required_opening_value(group, edge_target_label);
            const auto zeta = context.transcript.issued_challenges().at(stem + "/zeta");
            return table == node_ids.evaluate(zeta) + eta * node_target && query == edge_dst.evaluate(zeta) + eta * edge_target;
        }

        bool verify_route(ProofVerifyContext &context, const Channel &channel, const std::vector<FieldElement> &multiplicity,
                          const Polynomial &node_ids, const Polynomial &edge_dst)
        {
            const auto &s = context.statement;
            const auto node_domain = algebra::RootOfUnityDomain::create(s.node_domain, s.node_domain_size);
            const auto edge_domain = algebra::RootOfUnityDomain::create(s.edge_domain, s.edge_domain_size);
            const auto stem = route_prefix(channel.name);
            const auto eta = context.transcript.challenge_excluding(stem + "/eta", [](const FieldElement &x) { return x.is_zero(); });
            absorb_recorded_commitment(context, stem + "/Table");
            absorb_recorded_commitment(context, stem + "/Query");
            if (!verify_route_argument(context, stem, multiplicity, s.nodes, s.edges, node_domain, edge_domain,
                                       {channel.target_label, target_edge_label(channel.name)}))
                return false;
            return check_route_tuple(context, stem, channel.target_label, target_edge_label(channel.name), eta, node_ids, edge_dst);
        }

        bool verify_psq_route_commitments(ProofVerifyContext &context, const Channel &channel,
                                          const std::vector<FieldElement> &multiplicity,
                                          const Polynomial &node_ids, const Polynomial &edge_dst)
        {
            const auto labels = psq_labels(channel.name);
            for (const auto &label : {labels.target_edge, labels.state, labels.quotient_step, quotient_mask_label(labels.quotient_step),
                                      labels.quotient_terminal, quotient_mask_label(labels.quotient_terminal)})
                absorb_recorded_commitment(context, label);
            return verify_route(context, channel, multiplicity, node_ids, edge_dst);
        }

        bool verify_independent_batched(ProofVerifyContext &context)
        {
            const auto &s = context.statement;
            validate_topology(s);
            for (const auto &label : {std::string(kU)})
                absorb_recorded_commitment(context, label);
            for (std::size_t lane = 0; lane < s.width; ++lane)
                absorb_recorded_commitment(context, v_label(lane));
            absorb_recorded_commitment(context, kSum);
            for (std::size_t lane = 0; lane < s.width; ++lane)
                absorb_recorded_commitment(context, hagg_label(lane));

            const auto xi = context.transcript.challenge_excluding("sn/width_fold_xi", [](const FieldElement &x) { return x.is_zero(); });
            FieldElement xi_power = FieldElement::one();
            std::vector<std::pair<std::string, FieldElement>> edge_terms;
            std::vector<std::pair<std::string, FieldElement>> node_terms;
            for (std::size_t lane = 0; lane < s.width; ++lane)
            {
                edge_terms.emplace_back(v_label(lane), xi_power);
                node_terms.emplace_back(hagg_label(lane), xi_power);
                xi_power *= xi;
            }
            if (!verify_linear_commitment(context.proof, kVStar, edge_terms) ||
                !verify_linear_commitment(context.proof, kHaggStar, node_terms))
                return false;
            absorb_recorded_commitment(context, kVStar);
            absorb_recorded_commitment(context, kHaggStar);

            const std::vector<Channel> channels{
                Channel{"den", kU, {}, kSum, {}},
                Channel{"agg", kVStar, {}, kHaggStar, {}},
            };
            const auto multiplicity = node_multiplicities(s);
            const auto node_domain = algebra::RootOfUnityDomain::create(s.node_domain, s.node_domain_size);
            const auto edge_domain = algebra::RootOfUnityDomain::create(s.edge_domain, s.edge_domain_size);
            const auto node_ids = public_node_ids(s, node_domain);
            const auto edge_dst = public_edge_dst(s, edge_domain);
            for (const auto &channel : channels)
                if (!verify_psq_route_commitments(context, channel, multiplicity, node_ids, edge_dst))
                    return false;

            const auto starts = group_start_selector(s);
            const auto ends = group_end_selector(s, starts);
            const auto valid = valid_edge_selector(s);
            const auto valid_poly = public_selector(valid, edge_domain, "exp3/selector/valid");
            const auto start_poly = public_selector(starts, edge_domain, "exp3/selector/start");
            const auto end_poly = public_selector(ends, edge_domain, "exp3/selector/end");
            const auto zeta = context.transcript.challenge_excluding(
                "sn/psq/independent_batched/zeta",
                [&](const FieldElement &x) { return x.is_zero() || edge_domain->zero_polynomial_eval(x).is_zero(); });
            const auto den = psq_labels("den");
            const auto agg = psq_labels("agg");
            const std::vector<std::string> batched_labels{
                den.state, kU, den.quotient_step, quotient_mask_label(den.quotient_step),
                agg.state, kVStar, agg.quotient_step, quotient_mask_label(agg.quotient_step),
            };
            if (!verify_opening_group(context, "sn/psq/independent_batched/open/step", batched_labels, zeta))
                return false;
            const auto batch = required_opening_group(context.proof, "sn/psq/independent_batched/open/step");

            for (const auto &channel : channels)
            {
                const auto labels = psq_labels(channel.name);
                const auto next = zeta * edge_domain->omega;
                const auto next_group_label = psq_prefix(channel.name) + "/open/step_next";
                const std::vector<std::string> next_labels{labels.state, channel.weight_label};
                if (!verify_opening_group(context, next_group_label, next_labels, next))
                    return false;
                const auto &next_group = required_opening_group(context.proof, next_group_label);

                const std::string current_state_label = labels.state;
                const std::string current_weight_label = channel.weight_label;
                const std::string current_q_label = labels.quotient_step;
                const std::string current_mask_label = quotient_mask_label(labels.quotient_step);
                const auto state = required_opening_value(batch, current_state_label);
                const auto weight = required_opening_value(batch, current_weight_label);
                const auto quotient = required_opening_value(batch, current_q_label);
                const auto quotient_mask = required_opening_value(batch, current_mask_label);
                (void)weight; // The current-point weight claim is retained in the native batch opening; recurrence uses weight(zeta*omega).
                const auto state_next = required_opening_value(next_group, labels.state);
                const auto weight_next = required_opening_value(next_group, channel.weight_label);
                const auto q_valid_next = valid_poly.evaluate(next);
                const auto q_new_next = start_poly.evaluate(next);
                const auto grouped_next = q_new_next * weight_next + (FieldElement::one() - q_new_next) * (state + weight_next);
                const auto expected_next = (FieldElement::one() - q_valid_next) * state + q_valid_next * grouped_next;
                const auto step_vanishing = edge_domain->zero_polynomial_eval(zeta);
                if (step_vanishing * (quotient - step_vanishing * quotient_mask) != state_next - expected_next)
                    return false;

                const auto terminal_point = context.transcript.challenge_excluding(
                    psq_prefix(channel.name) + "/terminal_point",
                    [&](const FieldElement &x) { return x.is_zero() || edge_domain->zero_polynomial_eval(x).is_zero(); });
                const auto terminal_label = psq_prefix(channel.name) + "/open/group_terminal";
                const auto &terminal_group = required_opening_group(context.proof, terminal_label);
                const std::vector<std::string> terminal_labels{
                    labels.state, labels.target_edge, labels.quotient_terminal, quotient_mask_label(labels.quotient_terminal),
                };
                if (!verify_opening_group(context, terminal_label, terminal_labels, terminal_point))
                    return false;
                const auto terminal_state = required_opening_value(terminal_group, labels.state);
                const auto target = required_opening_value(terminal_group, labels.target_edge);
                const auto terminal_quotient = required_opening_value(terminal_group, labels.quotient_terminal);
                const auto terminal_mask = required_opening_value(terminal_group, quotient_mask_label(labels.quotient_terminal));
                const auto q_end = end_poly.evaluate(terminal_point);
                const auto terminal_vanishing = edge_domain->zero_polynomial_eval(terminal_point);
                if (terminal_vanishing * (terminal_quotient - terminal_vanishing * terminal_mask) !=
                    q_end * (terminal_state - target))
                    return false;
            }
            return true;
        }

        void require_scheme_variant(const PublicStatement &statement, Scheme scheme)
        {
            const bool original = scheme == Scheme::SharedNeighborhood;
            require(scheme == Scheme::IndependentVerification || scheme == Scheme::IndependentBatchedKzg || original,
                    "EXP3 received a lookup scheme");
            require(statement.variant == (original ? Variant::Original : Variant::Control),
                    "EXP3 proof statement variant does not match its selected scheme");
        }
    }

    void prove_exp3(mechanism::internal::ProofBuildContext &context, Scheme scheme)
    {
        require_scheme_variant(context.statement, scheme);
        if (scheme == Scheme::IndependentBatchedKzg)
            prove_independent_batched(context);
        else
            mechanism::internal::prove_shared_neighborhood(context);
    }

    bool verify_exp3(mechanism::internal::ProofVerifyContext &context, Scheme scheme)
    {
        require_scheme_variant(context.statement, scheme);
        if (scheme == Scheme::IndependentBatchedKzg)
            return verify_independent_batched(context);
        return mechanism::internal::verify_shared_neighborhood(context);
    }
}
